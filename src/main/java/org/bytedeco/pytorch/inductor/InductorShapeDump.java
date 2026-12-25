/*
 * ★ 探针 4：把图的**全部**「形状相关节点」dump 出来，供两次 trace 对比 ★
 *
 * ★ 为什么必须分两次进程跑 ★
 * 第一次 trace 时 RoPE 表是在图里**现算**的（arange → mul → cos/sin），
 * 第二次 trace 时 Java 侧已经有缓存的表（直接复用 Tensor），
 * 于是图里少了 ~39 个节点 —— 这是 tracing 的人为产物，不是模型差异。
 * 要公平对比 P=8 vs P=16，必须**两个独立进程**各 trace 一次。
 *
 * 用法：
 *   java ... InductorShapeDump <modelDir> <pastLen> > /tmp/shape_8.txt
 *   java ... InductorShapeDump <modelDir> 16       > /tmp/shape_16.txt
 *   diff /tmp/shape_8.txt /tmp/shape_16.txt
 */
package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public final class InductorShapeDump {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        int pastLen = args.length > 1 ? Integer.parseInt(args[1]) : 8;

        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        model.eval();
        PretrainedConfig cfg = bundle.config();
        final int L = cfg.numHiddenLayers();
        final int NH = cfg.numAttentionHeads();
        final int HD = cfg.headDim() > 0 ? cfg.headDim()
                : (int) (cfg.hiddenSize() / Math.max(1, NH));
        ModuleAsHelper.remember(model);
        Module typed = ModuleAsHelper.recoverTyped(model);
        final Module target = typed;

        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        Tensor[] exInputs = new Tensor[1 + 2 * L];
        exInputs[0] = torch.tensor(new long[][]{{0L}}).to(dev, torch.kLong());
        for (int i = 0; i < L; i++) {
            exInputs[1 + i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
            exInputs[1 + L + i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
        }
        TensorVector tvInputs = new TensorVector();
        for (Tensor t : exInputs) tvInputs.push_back(t);

        List<String> argNames = new ArrayList<>();
        argNames.add("input_ids");
        for (int i = 0; i < L; i++) argNames.add("past_key_" + i);
        for (int i = 0; i < L; i++) argNames.add("past_value_" + i);
        org.bytedeco.pytorch.StringVector names = new org.bytedeco.pytorch.StringVector();
        for (String s : argNames) names.push_back(s);

        final int L2 = L;
        final long pLen2 = pastLen;
        ModuleMultiForwardFunction fn = new ModuleMultiForwardFunction() {
            @Override public Tensor call(Module m, TensorVector ins) {
                Tensor ids = ins.get(0);
                Tensor[] pk = new Tensor[L2];
                Tensor[] pv = new Tensor[L2];
                for (int i = 0; i < L2; i++) {
                    pk[i] = ins.get(1 + i);
                    pv[i] = ins.get(1 + L2 + i);
                }
                org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                        ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) target)
                                .forwardCached(ids, pLen2, pk, pv);
                return r.logits();
            }
        };

        Graph graph = torch.trace_nn_module_multi_for_java(model, tvInputs, fn, names);
        List<JitNode> nodes = JavaGraphWalker.collectReachable(graph);
        System.out.println("# nodes = " + nodes.size());

        int idx = 0;
        for (JitNode n : nodes) {
            String kind = n.kind().toQualString().getString();

            // ---- ListConstruct：完整展开 int 列表 ----
            if (kind.contains("ListConstruct")) {
                ValueArrayRef ins = n.inputs();
                List<String> parts = new ArrayList<>();
                boolean allInt = true;
                for (int i = 0; i < ins.size(); i++) {
                    Value v = ins.get(i);
                    Long cv = producerConstValue(v);
                    if (cv == null) {
                        allInt = false;
                        parts.add("?");
                    } else {
                        parts.add(String.valueOf(cv));
                    }
                }
                if (allInt) {
                    System.out.printf("%05d %s shape=[%s]%n", idx, kind,
                            String.join(",", parts));
                    idx++;
                    continue;
                }
            }

            // ---- 其它节点：kind + 常量参数 ----
            List<String> cs = new ArrayList<>();
            ValueArrayRef ins = n.inputs();
            for (int i = 0; i < ins.size(); i++) {
                Value v = ins.get(i);
                Long cv = producerConstValue(v);
                cs.add(cv == null ? "?" : String.valueOf(cv));
            }
            System.out.printf("%05d %s(%s)%n", idx, kind, String.join(",", cs));
            idx++;
        }
    }

    private static Long producerConstValue(Value v) {
        if (v == null || v.isNull()) return null;
        JitNode p = v.node();
        if (p == null || p.isNull()) return null;
        if (!p.kind().toQualString().getString().contains("prim::Constant")) return null;
        return constIntValue(p);
    }

    private static Long constIntValue(JitNode n) {
        try {
            if (!n.hasAttributeS("value")) return null;
            org.bytedeco.pytorch.c10.Symbol sym =
                    org.bytedeco.pytorch.c10.Symbol.attr("value");
            org.bytedeco.pytorch.global.torch.JitAttributeKind k = n.kindOfS("value");
            if (k == null) return null;
            String ks = k.toString();
            if (ks.equals("i")) return n.i(sym);
            if (ks.equals("ival")) {
                org.bytedeco.pytorch.IValue iv = n.ival(sym);
                if (iv != null && !iv.isNull() && iv.isInt()) return iv.toInt();
            }
        } catch (Throwable ignore) {
            // ignore
        }
        return null;
    }
}
