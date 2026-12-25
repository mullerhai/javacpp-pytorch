/*
 * 图结构转储：把 TorchScript 图里每个 aten 节点的
 *   kind + 每个输入的 type + 输入节点的 kind
 * 全部打印出来。
 *
 * 目的：为 codegen 的参数构造（尤其是 list / shape / None 参数）
 * 拿到**真实**数据，而不是猜。
 */
package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;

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
import java.util.TreeMap;
import java.util.TreeSet;

public final class GraphDump {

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
        final int HD = cfg.headDim() > 0 ? cfg.headDim() : 128;
        ModuleAsHelper.remember(model);
        Module typed = ModuleAsHelper.recoverTyped(model);
        final Module target = typed;

        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        final int pastLen = 8;
        Tensor[] ex = new Tensor[1 + 2 * L];
        ex[0] = torch.tensor(new long[][]{{0L}}).to(dev, torch.kLong());
        for (int i = 0; i < L; i++) {
            ex[1 + i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
            ex[1 + L + i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
        }
        TensorVector tv = new TensorVector();
        for (Tensor t : ex) tv.push_back(t);

        List<String> argNames = new ArrayList<>();
        argNames.add("input_ids");
        for (int i = 0; i < L; i++) argNames.add("past_key_" + i);
        for (int i = 0; i < L; i++) argNames.add("past_value_" + i);
        org.bytedeco.pytorch.StringVector names = new org.bytedeco.pytorch.StringVector();
        for (String s : argNames) names.push_back(s);

        ModuleMultiForwardFunction fn = new ModuleMultiForwardFunction() {
            @Override public Tensor call(Module m, TensorVector ins) {
                Tensor ids = ins.get(0);
                Tensor[] pk = new Tensor[L];
                Tensor[] pv = new Tensor[L];
                for (int i = 0; i < L; i++) {
                    pk[i] = ins.get(1 + i);
                    pv[i] = ins.get(1 + L + i);
                }
                org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                        ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) target)
                                .forwardCached(ids, pastLen, pk, pv);
                return r.logits();
            }
        };

        Graph g = torch.trace_nn_module_multi_for_java(model, tv, fn, names);
        List<JitNode> nodes = JavaGraphWalker.collectReachable(g);

        // 汇总：每个 kind 记录「输入槽位签名」
        TreeMap<String, TreeSet<String>> sigs = new TreeMap<>();
        TreeMap<String, Integer> counts = new TreeMap<>();
        for (JitNode n : nodes) {
            if (n == null || n.isNull()) continue;
            String kind = JavaGraphWalker.kindOf(n);
            if (!kind.startsWith("aten::")) continue;
            counts.merge(kind, 1, Integer::sum);
            StringBuilder sb = new StringBuilder();
            ValueArrayRef ins = n.inputs();
            for (int i = 0; i < ins.size(); i++) {
                Value v = ins.get(i);
                String tn = InductorGraphCapture.typeName(v);
                String src = "graph-input";
                try {
                    JitNode pn = v.node();
                    if (pn != null && !pn.isNull()) {
                        src = JavaGraphWalker.kindOf(pn);
                    }
                } catch (Throwable t) {
                    src = "?";
                }
                sb.append(i).append(':').append(tn).append('<').append(src)
                  .append('>').append("  ");
            }
            sigs.computeIfAbsent(kind, k -> new TreeSet<>()).add(sb.toString());
        }

        System.out.println("=== aten 节点 kind 统计 ===");
        for (var e : counts.entrySet()) {
            System.out.printf("%-52s %d%n", e.getKey(), e.getValue());
        }
        System.out.println();
        System.out.println("=== 每个 kind 的输入槽位签名 ===");
        for (var e : sigs.entrySet()) {
            for (String s : e.getValue()) {
                System.out.println(e.getKey() + "\n    " + s);
            }
        }
        System.out.println();
        System.out.println("=== schema overload 名（权威来源）===");
        TreeMap<String, TreeSet<String>> ovs = new TreeMap<>();
        for (JitNode n : nodes) {
            if (n == null || n.isNull()) continue;
            String kind = JavaGraphWalker.kindOf(n);
            if (!kind.startsWith("aten::")) continue;
            String ov = JavaGraphWalker.overloadName(n);
            ovs.computeIfAbsent(kind, k -> new TreeSet<>()).add(
                ov.isEmpty() ? "<空>" : ov);
        }
        for (var e : ovs.entrySet()) {
            System.out.printf("  %-40s overload=%s%n", e.getKey(), e.getValue());
        }
    }
}
