package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.data.JavaGraphWalker;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;

/**
 * 诊断：用纯 Java 反向回溯遍历器统计 Qwen3 KV-cache 图的算子。
 */
public final class InductorOpSurvey {

    public static void main(String[] args) throws Exception {
        java.nio.file.Path modelDir = java.nio.file.Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");

        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "cpu";
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        model.eval();
        PretrainedConfig cfg = bundle.config();
        int nLayer = cfg.numHiddenLayers();
        int nHeads = cfg.numAttentionHeads();
        int headDim = cfg.headDim() > 0 ? cfg.headDim()
                : (int) (cfg.hiddenSize() / Math.max(1, nHeads));
        System.out.printf("层数=%d heads=%d headDim=%d%n", nLayer, nHeads, headDim);

        Device dev = new Device(torch.DeviceType.CPU);
        int pastLen = 8;
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        Tensor[] exInputs = new Tensor[1 + 2 * nLayer];
        exInputs[0] = torch.tensor(new long[][]{{0L}}).to(dev, torch.kLong());
        for (int i = 0; i < nLayer; i++) {
            exInputs[1 + i] = torch.zeros(new long[]{1, nHeads, pastLen, headDim}, kvOpts);
            exInputs[1 + nLayer + i] = torch.zeros(new long[]{1, nHeads, pastLen, headDim}, kvOpts);
        }

        ModuleAsHelper.remember(model);
        final Module typed = ModuleAsHelper.recoverTyped(model);
        final Module target = (typed != null && !typed.isNull()) ? typed : model;
        final int L = nLayer;
        final int PL = pastLen;

        ModuleMultiForwardFunction fn = new ModuleMultiForwardFunction() {
            @Override public Tensor call(Module m, TensorVector ins) {
                Tensor ids = ins.get(0);
                Tensor[] pk = new Tensor[L];
                Tensor[] pv = new Tensor[L];
                for (int i = 0; i < L; i++) {
                    pk[i] = ins.get(1 + i);
                    pv[i] = ins.get(1 + L + i);
                }
                CachedForwardResult r =
                        ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) target)
                                .forwardCached(ids, PL, pk, pv);
                return r.logits();
            }
        };
        org.bytedeco.pytorch.StringVector names = new org.bytedeco.pytorch.StringVector();
        names.push_back("input_ids");
        for (int i = 0; i < nLayer; i++) names.push_back("past_key_" + i);
        for (int i = 0; i < nLayer; i++) names.push_back("past_value_" + i);

        TensorVector tv = new TensorVector();
        for (Tensor t : exInputs) tv.push_back(t);

        System.out.println("trace 中…");
        Graph graph = torch.trace_nn_module_multi_for_java(model, tv, fn, names);
        System.out.println("trace 完成");

        // ---- 用纯 Java 回溯遍历器统计 ----
        long t0 = System.currentTimeMillis();
        List<JitNode> nodes = JavaGraphWalker.collectReachable(graph);
        System.out.printf("回溯遍历耗时 %.2f s, 节点数 = %d%n",
                (System.currentTimeMillis() - t0) / 1000.0, nodes.size());

        Map<String, Integer> all = new LinkedHashMap<>();
        Map<String, Integer> aten = new LinkedHashMap<>();
        for (JitNode n : nodes) {
            String k = JavaGraphWalker.kindOf(n);
            all.merge(k, 1, Integer::sum);
            if (k.startsWith("aten::")) {
                aten.merge(k, 1, Integer::sum);
            }
        }

        System.out.println("\n==== 全部节点 kind ====");
        all.entrySet().stream().sorted((a, b) -> b.getValue() - a.getValue())
                .forEach(e -> System.out.printf("  %-42s %d%n", e.getKey(), e.getValue()));

        System.out.println("\n==== aten 算子 ====");
        aten.entrySet().stream().sorted((a, b) -> b.getValue() - a.getValue())
                .forEach(e -> System.out.printf("  %-42s %d%n", e.getKey(), e.getValue()));
        System.out.println("\naten 去重种类: " + aten.size());

        System.out.println("\n图输出个数: " + graph.outputs().size());
        for (int i = 0; i < Math.min(graph.outputs().size(), 3); i++) {
            System.out.println("  out[" + i + "] type="
                    + JavaGraphWalker.outputTypeKind(graph.outputs().get(i)));
        }
    }
}
