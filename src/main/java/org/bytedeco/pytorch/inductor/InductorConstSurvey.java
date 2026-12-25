/*
 * ★ 探针：dump 图里所有 prim::Constant 的值 + 与「8」相关的节点 ★
 *
 * 目的：找出 RoPE 位置偏移（= 8）在图里是怎么表达的，
 * 才能把它改写成运行期表达式 aten::size(past_key_0, 2)。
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

public final class InductorConstSurvey {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");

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
        final int pastLen = 8;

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
        System.out.println("trace 完成");

        List<JitNode> nodes = JavaGraphWalker.collectReachable(graph);
        System.out.println("节点数 = " + nodes.size());

        // ---- 1. 所有 prim::Constant 的整数值分布 ----
        java.util.Map<Long, Integer> constHist = new java.util.TreeMap<>();
        int constTotal = 0;
        for (JitNode n : nodes) {
            if (!n.kind().toQualString().getString().contains("prim::Constant")) continue;
            constTotal++;
            Long v = constIntValue(n);
            if (v != null) constHist.merge(v, 1, Integer::sum);
        }
        System.out.println("prim::Constant 总数 = " + constTotal);
        System.out.println("整数值分布 (top 20):");
        int i = 0;
        for (java.util.Map.Entry<Long, Integer> e : constHist.entrySet()) {
            if (i++ >= 20) break;
            System.out.printf("  value=%-8d 个数=%d%n", e.getKey(), e.getValue());
        }

        // ---- 2. 用到 pastLen=8 的节点（slice / narrow / view / cat 等）----
        System.out.println("=== 引用常量 8 的节点（前 30）===");
        int shown = 0;
        for (JitNode n : nodes) {
            List<Long> vals = constInputsOf(n);
            if (!vals.contains(8L)) continue;
            if (shown++ >= 30) break;
            System.out.printf("  %-32s ins=%s%n",
                    n.kind().toQualString().getString(),
                    vals);
        }

        // ---- 3. 所有 slice / narrow / view 节点一览 ----
        System.out.println("=== slice / narrow / view / unsqueeze 节点（前 40）===");
        shown = 0;
        for (JitNode n : nodes) {
            String k = n.kind().toQualString().getString();
            if (!(k.contains("slice") || k.contains("narrow") || k.contains("view")
                    || k.contains("reshape") || k.contains("expand"))) continue;
            if (shown++ >= 40) break;
            System.out.printf("  %-30s ins=%s consts=%s%n", k,
                    n.inputs().size(), constInputsOf(n));
        }
        System.out.println("[完成]");
    }

    /** 节点的整型常量输入（沿 prim::Constant 追溯）。 */
    private static List<Long> constInputsOf(JitNode n) {
        List<Long> out = new ArrayList<>();
        ValueArrayRef ins = n.inputs();
        for (int i = 0; i < ins.size(); i++) {
            Value v = ins.get(i);
            if (v == null || v.isNull()) continue;
            JitNode p = v.node();
            if (p == null || p.isNull()) continue;
            if (!p.kind().toQualString().getString().contains("prim::Constant")) continue;
            Long cv = constIntValue(p);
            if (cv != null) out.add(cv);
        }
        return out;
    }

    private static Long constIntValue(JitNode n) {
        try {
            if (!n.hasAttributeS("value")) {
                return null;
            }
            org.bytedeco.pytorch.c10.Symbol sym =
                    org.bytedeco.pytorch.c10.Symbol.attr("value");
            org.bytedeco.pytorch.global.torch.JitAttributeKind k =
                    n.kindOfS("value");
            if (k == null) {
                return null;
            }
            String ks = k.toString();
            if (ks.equals("i")) {
                return n.i(sym);
            }
            if (ks.equals("ival")) {
                org.bytedeco.pytorch.IValue iv = n.ival(sym);
                if (iv != null && !iv.isNull() && iv.isInt()) {
                    return iv.toInt();
                }
            }
        } catch (Throwable ignore) {
            // ignore
        }
        return null;
    }
}
