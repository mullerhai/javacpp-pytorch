/*
 * ★ 探针 3：trace 两次（pastLen=8 vs pastLen=16），diff 图 ★
 *
 * 目的：精确定位「哪些常量随历史长度变化」。
 *   - 只在 pastLen=16 时出现的常量/shape → 必须在运行期动态化
 *   - 两次都一样的 → 模型常量（nKvHeads=8、headDim=128…），不用动
 *
 * 这是最可靠的判定方法：不靠猜 shape 的语义，直接看图在两个
 * pastLen 下的差异。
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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class InductorGraphDiff {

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

        Map<Integer, List<String>> sigsByPast = new LinkedHashMap<>();
        for (int P : new int[]{8, 16}) {
            List<String> sigs = traceSigs(model, target, L, NH, HD, dev, kvOpts, P);
            sigsByPast.put(P, sigs);
            System.out.println("pastLen=" + P + " 节点签名数 = " + sigs.size());
        }

        List<String> a = sigsByPast.get(8);
        List<String> b = sigsByPast.get(16);

        // ---- 差异 ----
        Map<String, Integer> cntA = countBy(a);
        Map<String, Integer> cntB = countBy(b);

        System.out.println("=== 只在 pastLen=8 出现（模型常量 / 或 8 特有）===");
        printDiff(cntA, cntB);

        System.out.println("=== 只在 pastLen=16 出现（随长度变化 → 需动态化）===");
        printDiff(cntB, cntA);

        System.out.println("[完成]");
    }

    private static void printDiff(Map<String, Integer> x, Map<String, Integer> y) {
        List<Map.Entry<String, Integer>> es = new ArrayList<>(x.entrySet());
        es.sort((p, q) -> q.getValue() - p.getValue());
        int shown = 0;
        for (Map.Entry<String, Integer> e : es) {
            int diff = e.getValue() - y.getOrDefault(e.getKey(), 0);
            if (diff <= 0) continue;
            if (shown++ >= 40) break;
            System.out.printf("  %-72s x%d%n", e.getKey(), diff);
        }
    }

    private static Map<String, Integer> countBy(List<String> sigs) {
        Map<String, Integer> m = new LinkedHashMap<>();
        for (String s : sigs) m.merge(s, 1, Integer::sum);
        return m;
    }

    /** trace 一次，把每个节点渲染成「kind + 常量参数」的签名。 */
    private static List<String> traceSigs(Module model, Module target, int L,
                                          int NH, int HD, Device dev,
                                          TensorOptions kvOpts, int pastLen) {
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

        List<String> sigs = new ArrayList<>();
        for (JitNode n : nodes) {
            sigs.add(render(n));
        }
        return sigs;
    }

    /** 把节点渲染成「kind(arg常量列表)」的签名。 */
    private static String render(JitNode n) {
        String kind = n.kind().toQualString().getString();
        List<String> cs = new ArrayList<>();
        ValueArrayRef ins = n.inputs();
        for (int i = 0; i < ins.size(); i++) {
            Value v = ins.get(i);
            if (v == null || v.isNull()) continue;
            JitNode p = v.node();
            if (p == null || p.isNull()) continue;
            if (!p.kind().toQualString().getString().contains("prim::Constant")) continue;
            Long cv = constIntValue(p);
            cs.add(cv == null ? "?" : String.valueOf(cv));
        }
        return kind + "(" + String.join(",", cs) + ")";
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
