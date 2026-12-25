/*
 * ★ 探针 6：dump 编译图里所有 cat 节点的「列表元素来源」★
 *
 * 目的：确认 trace 图里的 cat 到底是
 *   cat(pastK_graph_input, newK_internal)   ← 我们要的
 *   还是
 *   cat(newK_internal, newK2_internal)      ← 不是我们要的
 *
 * ★ 关键怀疑点 ★
 * eager 的 forwardCached 走的是「预分配 buffer」快路径
 * （ModelingAttention: preallocated = capacity > positionOffset），
 * 那个路径**根本不用 cat**！用的是 copy_ + narrow。
 *
 * 而 trace 时我们传的是 pastLen == positionOffset 的普通张量
 * （不是预分配 buffer），所以走的是 cat 分支 —— 但要确认。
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

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

public final class InductorCatProbe {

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
        org.bytedeco.pytorch.nn.ModuleMultiForwardFunction fn =
                new org.bytedeco.pytorch.nn.ModuleMultiForwardFunction() {
                    @Override public Tensor call(Module m, TensorVector ins) {
                        Tensor ids = ins.get(0);
                        Tensor[] pk = new Tensor[L2];
                        Tensor[] pv = new Tensor[L2];
                        for (int i = 0; i < L2; i++) {
                            pk[i] = ins.get(1 + i);
                            pv[i] = ins.get(1 + L2 + i);
                        }
                        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                                ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) typed)
                                        .forwardCached(ids, pLen2, pk, pv);
                        return r.logits();
                    }
                };

        Graph graph = torch.trace_nn_module_multi_for_java(model, tvInputs, fn, names);

        // 图输入的 value 地址
        Set<Long> inputAddrs = new LinkedHashSet<>();
        ValueArrayRef gi = graph.inputs();
        for (int i = 0; i < gi.size(); i++) {
            Value v = gi.get(i);
            if (v != null && !v.isNull()) inputAddrs.add(v.unique());
        }
        System.out.println("图输入数 = " + inputAddrs.size());

        List<JitNode> nodes = JavaGraphWalker.collectReachable(graph);
        int nCat = 0, nCatWithInput = 0;
        int nCopy = 0, nNarrow = 0;
        System.out.println("=== 所有 cat / copy_ / narrow 节点 ===");
        for (JitNode n : nodes) {
            String kind = n.kind().toQualString().getString();
            if (kind.contains("aten::copy_")) {
                nCopy++;
                continue;
            }
            if (kind.contains("aten::narrow")) {
                nNarrow++;
                continue;
            }
            if (!kind.contains("aten::cat")) {
                continue;
            }
            nCat++;
            Value listVal = n.inputs().get(0);
            if (listVal == null || listVal.isNull()) continue;
            JitNode ln = listVal.node();
            if (ln == null || ln.isNull()) continue;
            ValueArrayRef elems = ln.inputs();
            List<String> desc = new ArrayList<>();
            for (int i = 0; i < elems.size(); i++) {
                Value e = elems.get(i);
                String tag = inputAddrs.contains(e.unique()) ? "GRAPH_INPUT" : "internal";
                desc.add(tag + "(" + describe(e) + ")");
            }
            boolean hasInput = desc.stream().anyMatch(d -> d.startsWith("GRAPH_INPUT"));
            if (hasInput) nCatWithInput++;
            if (nCat <= 6 || hasInput) {
                System.out.printf("  cat#%d dim=%s elems=%s%s%n", nCat,
                        dimOf(n), desc, hasInput ? "  ← 含图输入" : "");
            }
        }
        System.out.println("=== 汇总 ===");
        System.out.println("  cat 总数 = " + nCat + "（含图输入的 " + nCatWithInput + "）");
        System.out.println("  copy_ 数 = " + nCopy);
        System.out.println("  narrow 数 = " + nNarrow);
    }

    private static String dimOf(JitNode n) {
        try {
            ValueArrayRef ins = n.inputs();
            if (ins.size() < 2) return "?";
            Value v = ins.get(1);
            JitNode p = v.node();
            if (p == null || p.isNull()) return "?";
            if (!p.hasAttributeS("value")) return "?";
            org.bytedeco.pytorch.c10.Symbol sym = org.bytedeco.pytorch.c10.Symbol.attr("value");
            if ("i".equals(p.kindOfS("value").toString())) return String.valueOf(p.i(sym));
        } catch (Throwable ignore) { }
        return "?";
    }

    private static String describe(Value v) {
        if (v == null || v.isNull()) return "null";
        try {
            JitNode p = v.node();
            if (p == null || p.isNull()) return "no-node";
            return p.kind().toQualString().getString().replace("aten::", "")
                    .replace("prim::", "");
        } catch (Throwable t) {
            return "?";
        }
    }
}
