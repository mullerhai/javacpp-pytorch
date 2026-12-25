package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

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
 * 诊断：打印 Qwen3 图里每个 aten 算子的 schema（参数名 + 类型），
 * 以及每个参数在图里实际是什么（张量 / 标量 / 列表）。
 *
 * <p>用途：为 Java Inductor 的 codegen 写出精确的参数映射规则。
 */
public final class InductorSchemaDump {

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

        List<JitNode> nodes = JavaGraphWalker.collectReachable(graph);

        // 每个 aten kind 取一个样本节点，打印 schema 与参数实际类型
        Set<String> seen = new LinkedHashSet<>();
        for (JitNode n : nodes) {
            String k = JavaGraphWalker.kindOf(n);
            if (!k.startsWith("aten::") || !seen.add(k)) {
                continue;
            }
            System.out.println("\n===== " + k + " =====");
            org.bytedeco.pytorch.c10.FunctionSchema fs = n.maybeSchema();
            if (fs != null && !fs.isNull()) {
                System.out.println("  schema: " + fs.toString());
                org.bytedeco.pytorch.ArgumentVector av = fs.arguments();
                for (int i = 0; i < av.size(); i++) {
                    org.bytedeco.pytorch.c10.Argument a = av.get(i);
                    System.out.println("    arg[" + i + "] name=" + a.name().getString()
                            + " type=" + a.type().get().toString()
                            + " hasDefault=" + (a.default_value() != null && !a.default_value().isNull()));
                }
            } else {
                System.out.println("  schema: <none>");
            }
            // 图里实际的输入
            org.bytedeco.pytorch.jit.ValueArrayRef ins = n.inputs();
            for (int i = 0; i < ins.size(); i++) {
                org.bytedeco.pytorch.jit.Value v = ins.get(i);
                String t = JavaGraphWalker.outputTypeKind(v);
                String extra = "";
                if (JavaGraphWalker.inputIsScalar(n, i)) {
                    extra = " scalar=" + JavaGraphWalker.inputInt(n, i);
                } else if (JavaGraphWalker.inputIsList(n, i)) {
                    extra = " listSize=" + JavaGraphWalker.listSize(n, i);
                }
                System.out.println("    in[" + i + "] type=" + t + extra);
            }
        }
    }
}
