package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.javacpp.Pointer;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.LongVectorOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorType;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.Type;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.data.JavaGraphWalker;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;

/**
 * 探针：检查 traced 图里 value 的类型是否带静态 shape（用指针重解释做 TensorType 下转）。
 */
public final class InductorShapeProbe {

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

        // ---- 探针 1: TensorType 指针重解释 ----
        System.out.println("\n=== 探针: 节点的输出类型 ===");
        int n = 0;
        for (JitNode node : JavaGraphWalker.collectReachable(graph)) {
            String k = JavaGraphWalker.kindOf(node);
            if (!k.startsWith("aten::")) {
                continue;
            }
            org.bytedeco.pytorch.jit.ValueArrayRef outs = node.outputs();
            for (int i = 0; i < outs.size(); i++) {
                Value v = outs.get(i);
                if (v == null || v.isNull()) {
                    continue;
                }
                Type.TypePtr tp = v.type();
                if (tp == null || tp.isNull()) {
                    continue;
                }
                Type t = tp.get();
                if (!"TensorType".equals(t.kind().name())) {
                    continue;
                }
                // 指针重解释：c10::Type → c10::TensorType（两者都无数据成员，地址一致）
                TensorType tt = new TensorType(new Pointer(t));
                LongVectorOptional cs = tt.sizes().concrete_sizes();
                String shp;
                if (cs != null && !cs.isNull() && cs.has_value()) {
                    org.bytedeco.pytorch.LongVector lv = cs.get();
                    StringBuilder sb = new StringBuilder();
                    for (int q = 0; q < lv.size(); q++) {
                        sb.append(lv.get(q)).append(' ');
                    }
                    shp = sb.toString().trim();
                } else {
                    shp = "<dynamic>";
                }
                if (n < 15) {
                    System.out.println("  " + k + " -> [" + shp + "]");
                }
                n++;
            }
            if (n > 400) {
                break;
            }
        }
        System.out.println("  ... 共检查 " + n + " 个张量输出");

        // ---- 探针 2: 常量节点的形状 ----
        System.out.println("\n=== 探针: 常量张量 ===");
        int cn = 0;
        for (JitNode node : JavaGraphWalker.collectReachable(graph)) {
            if (!"prim::Constant".equals(JavaGraphWalker.kindOf(node))) {
                continue;
            }
            try {
                Tensor ct = node.t(org.bytedeco.pytorch.c10.Symbol.attr("value"));
                if (ct == null || ct.isNull() || !ct.defined()) {
                    continue;
                }
                if (cn < 5) {
                    StringBuilder sb = new StringBuilder();
                    for (int d = 0; d < ct.dim(); d++) {
                        sb.append(ct.size(d)).append(' ');
                    }
                    System.out.println("  常量 shape=[" + sb.toString().trim() + "] dtype="
                            + ct.scalar_type());
                }
                cn++;
            } catch (Throwable e) {
                // 非张量常量
            }
        }
        System.out.println("  张量常量数 = " + cn);
    }
}
