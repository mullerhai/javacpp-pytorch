/*
 * ★ 探针 2：区分「随历史长度变化的常量」与「模型常量」 ★
 *
 * 背景：
 *   常量 8 在图里出现 224 次，但含义不止一种：
 *     - nKvHeads = 8        ← 模型常量，**不能**动
 *     - positionOffset = 8  ← RoPE 表的 narrow 起点，**必须**动态化
 *     - pastLen = 8         ← 某些 view/reshape 的 shape，**必须**动态化
 *
 * 判定方法（不靠猜）：
 *   看这个常量节点的**消费者**是谁。
 *     - 消费者是 aten::narrow(self, dim=0, start=8, len=1)
 *       且 self 来自 arange/exp/cos/sin 计算链 → RoPE 表行选择 → 动态化
 *     - 消费者是 aten::view/reshape 且 shape 含 8 → 需要判断这个 shape
 *       是「past 张量的形状」还是「模型常量」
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
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public final class InductorConstTrace {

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
        List<JitNode> nodes = JavaGraphWalker.collectReachable(graph);

        // 建立 value -> 消费者列表
        Map<Long, List<JitNode>> consumers = new HashMap<>();
        for (JitNode n : nodes) {
            ValueArrayRef ins = n.inputs();
            for (int i = 0; i < ins.size(); i++) {
                Value v = ins.get(i);
                if (v == null || v.isNull()) continue;
                consumers.computeIfAbsent(v.unique(), k -> new ArrayList<>()).add(n);
            }
        }

        // ---- 1. 枚举所有 int 常量 = 8 的节点，打印其消费者 ----
        System.out.println("=== 常量 8 的消费者签名 ===");
        Map<String, Integer> sigHist = new HashMap<>();
        for (JitNode n : nodes) {
            if (!n.kind().toQualString().getString().contains("prim::Constant")) continue;
            Long cv = constIntValue(n);
            if (cv == null || cv != 8L) continue;
            List<JitNode> cons = consumers.get(n.outputs().get(0).unique());
            List<String> sigs = new ArrayList<>();
            if (cons == null) {
                sigs.add("<无消费者>");
            } else {
                for (JitNode c : cons) {
                    String k = c.kind().toQualString().getString();
                    List<Long> cvals = constInputsOf(c);
                    // 去掉这个 8 本身，看其它常量
                    List<Long> others = new ArrayList<>();
                    for (Long x : cvals) if (x != 8L) others.add(x);
                    sigs.add(k + others);
                }
            }
            for (String s : sigs) {
                sigHist.merge(s, 1, Integer::sum);
            }
        }
        List<Map.Entry<String, Integer>> es = new ArrayList<>(sigHist.entrySet());
        es.sort((a, b) -> b.getValue() - a.getValue());
        for (Map.Entry<String, Integer> e : es) {
            System.out.printf("  %-58s %d%n", e.getKey(), e.getValue());
        }

        // ---- 2. 追踪 narrow(rope_table, 0, 8, 1) 的源头 ----
        //
        // 找出所有 aten::narrow 且 (dim=0, start=8, len=1) 的节点，
        // 沿 self 回溯到源头（看是不是 arange/cos/sin 计算链）。
        System.out.println("=== narrow(dim=0,start=8,len=1) 的 self 来源链 ===");
        int shown = 0;
        for (JitNode n : nodes) {
            if (!n.kind().toQualString().getString().contains("aten::narrow")) continue;
            List<Long> cvals = constInputsOf(n);
            if (!cvals.contains(0L) || !cvals.contains(8L)) continue;
            Value self = n.inputs().get(0);
            System.out.printf("  narrow ins=%s  self 来源链: ", cvals);
            System.out.println(chain(self, 8));
            if (++shown >= 3) break;
        }

        // ---- 3. shape ListConstruct 里的 8 ----
        System.out.println("=== ListConstruct shape 含 8 的形状及其消费者 ===");
        Map<String, Integer> shapeHist = new HashMap<>();
        for (JitNode n : nodes) {
            if (!n.kind().toQualString().getString().contains("ListConstruct")) continue;
            ValueArrayRef ins = n.inputs();
            List<Long> vals = new ArrayList<>();
            boolean allInt = true;
            for (int i = 0; i < ins.size(); i++) {
                Value v = ins.get(i);
                Long cv = producerConstValue(v);
                if (cv == null) { allInt = false; break; }
                vals.add(cv);
            }
            if (!allInt || !vals.contains(8L)) continue;
            List<JitNode> cons = consumers.get(n.outputs().get(0).unique());
            StringBuilder sb = new StringBuilder();
            sb.append("shape=").append(vals).append(" -> ");
            if (cons == null) {
                sb.append("<无>");
            } else {
                for (JitNode c : cons) {
                    sb.append(c.kind().toQualString().getString()).append(' ');
                }
            }
            shapeHist.merge(sb.toString(), 1, Integer::sum);
        }
        for (Map.Entry<String, Integer> e : shapeHist.entrySet()) {
            System.out.printf("  %-70s %d%n", e.getKey(), e.getValue());
        }
        System.out.println("[完成]");
    }

    /** 沿 value 的 producer 回溯，打印一条短链。 */
    private static String chain(Value v, int depth) {
        if (v == null || v.isNull() || depth <= 0) return "<end>";
        JitNode p = v.node();
        if (p == null || p.isNull()) return "<param>";
        String k = p.kind().toQualString().getString();
        if (k.contains("prim::Constant")) {
            Long cv = constIntValue(p);
            return "Const(" + cv + ")";
        }
        if (k.contains("prim::Param")) return "Param";
        // 找第一个非 constant 输入
        ValueArrayRef ins = p.inputs();
        for (int i = 0; i < ins.size(); i++) {
            Value iv = ins.get(i);
            if (iv == null || iv.isNull()) continue;
            JitNode ip = iv.node();
            if (ip == null || ip.isNull()) continue;
            String ik = ip.kind().toQualString().getString();
            if (ik.contains("prim::Constant")) continue;
            return k + " <- " + chain(iv, depth - 1);
        }
        return k;
    }

    private static Long producerConstValue(Value v) {
        if (v == null || v.isNull()) return null;
        JitNode p = v.node();
        if (p == null || p.isNull()) return null;
        if (!p.kind().toQualString().getString().contains("prim::Constant")) return null;
        return constIntValue(p);
    }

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
