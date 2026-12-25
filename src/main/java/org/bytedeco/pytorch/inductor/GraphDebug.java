/* 调试：检查 trace 出来的图结构（输入 / 常量 / 节点类型）。 */
package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.StringVector;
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

public final class GraphDebug {

    public static void main(String[] args) throws Exception {
        Path0 p = new Path0();
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromDirectory(java.nio.file.Path.of(p.dir), lopt);
        Module model = bundle.model();
        model.eval();
        PretrainedConfig cfg = bundle.config();
        final int L = cfg.numHiddenLayers();
        final int NH = cfg.numAttentionHeads();
        final int HD = cfg.headDim() > 0 ? cfg.headDim() : 128;
        ModuleAsHelper.remember(model);
        Module typed = ModuleAsHelper.recoverTyped(model);
        final Module target = typed != null && !typed.isNull() ? typed : model;

        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        int pastLen = 8;
        Tensor[] ex = new Tensor[1 + 2 * L];
        ex[0] = torch.tensor(new long[][]{{0L}}).to(dev, torch.kLong());
        for (int i = 0; i < L; i++) {
            ex[1 + i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
            ex[1 + L + i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
        }
        TensorVector tv = new TensorVector();
        for (Tensor t : ex) tv.push_back(t);

        StringVector names = new StringVector();
        names.push_back("input_ids");
        for (int i = 0; i < L; i++) names.push_back("past_key_" + i);
        for (int i = 0; i < L; i++) names.push_back("past_value_" + i);

        final Module targetMod = target;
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
                return ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) targetMod)
                        .forwardCached(ids, pLen2, pk, pv).logits();
            }
        };
        Graph g = torch.trace_nn_module_multi_for_java(model, tv, fn, names);

        // ---- 图输入 ----
        ValueArrayRef ins = g.inputs();
        System.out.println("=== 图输入: " + ins.size() + " ===");
        for (int i = 0; i < ins.size(); i++) {
            Value v = ins.get(i);
            System.out.printf("  [%d] type=%s debugName=%s%n",
                    i, InductorGraphCapture.typeName(v),
                    safeName(v));
        }

        // ---- 图输出 ----
        ValueArrayRef outs = g.outputs();
        System.out.println("=== 图输出: " + outs.size() + " ===");
        for (int i = 0; i < outs.size(); i++) {
            Value v = outs.get(i);
            System.out.printf("  [%d] type=%s node=%s%n",
                    i, InductorGraphCapture.typeName(v),
                    v.node() == null || v.node().isNull() ? "null"
                            : JavaGraphWalker.kindOf(v.node()));
        }

        // ---- 节点统计（按 kind）----
        java.util.Map<String, Integer> hist = new java.util.TreeMap<>();
        for (JitNode n : JavaGraphWalker.collectReachable(g)) {
            hist.merge(JavaGraphWalker.kindOf(n), 1, Integer::sum);
        }
        System.out.println("=== 可达节点 " + sum(hist) + " 种 " + hist.size() + " ===");
        for (java.util.Map.Entry<String, Integer> e : hist.entrySet()) {
            System.out.printf("  %-40s %d%n", e.getKey(), e.getValue());
        }

        // ---- 常量节点样本 ----
        System.out.println("=== prim::Constant 样本 ===");
        int c = 0;
        for (JitNode n : JavaGraphWalker.collectReachable(g)) {
            if (!JavaGraphWalker.kindOf(n).equals("prim::Constant")) continue;
            Value o = n.outputs().size() > 0 ? n.outputs().get(0) : null;
            if (o == null) continue;
            String tn = InductorGraphCapture.typeName(o);
            if (c < 8) {
                System.out.printf("  [%d] type=%s use=%s%n", c, tn);
            }
            c++;
        }
        System.out.println("  常量节点总数: " + c);
    }

    static int sum(java.util.Map<String, Integer> m) {
        int s = 0;
        for (int v : m.values()) s += v;
        return s;
    }

    static String safeName(Value v) {
        try {
            org.bytedeco.javacpp.BytePointer bp = v.debugName();
            return bp == null ? "?" : bp.getString();
        } catch (Throwable t) {
            return "?";
        }
    }

    static class Path0 {
        String dir = "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
    }
}
