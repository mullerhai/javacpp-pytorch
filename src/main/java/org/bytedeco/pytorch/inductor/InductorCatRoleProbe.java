/*
 * ★ 探针 7：判定 56 个「含图输入的 cat」分别是 K 还是 V ★
 *
 * 背景：编译图的输出顺序必须严格是
 *   [0]        logits
 *   [1..28]    presentK_0 .. presentK_27
 *   [29..56]   presentV_0 .. presentV_27
 *
 * 但图里 cat 节点的自然顺序是**按层交错**的：
 *   K0, V0, K1, V1, ...
 * （因为每层的 attention 先 cat K 再 cat V）
 *
 * 所以必须把 K 和 V 分开重排。
 *
 * 判定 K / V 的方法：看 cat 输出的消费者
 *   - K 的 cat 输出 → aten::t（转置）→ 再进 SDPA 的 key 位
 *   - V 的 cat 输出 → 直接进 SDPA 的 value 位（不转置）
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

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

public final class InductorCatRoleProbe {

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

        Set<Long> inputAddrs = new LinkedHashSet<>();
        ValueArrayRef gi = graph.inputs();
        for (int i = 0; i < gi.size(); i++) {
            Value v = gi.get(i);
            if (v != null && !v.isNull()) inputAddrs.add(v.unique());
        }

        List<JitNode> nodes = JavaGraphWalker.collectReachable(graph);

        // value unique → 消费者节点
        Map<Long, List<JitNode>> consumers = new LinkedHashMap<>();
        for (JitNode n : nodes) {
            ValueArrayRef ins = n.inputs();
            for (int i = 0; i < ins.size(); i++) {
                Value v = ins.get(i);
                if (v == null || v.isNull()) continue;
                consumers.computeIfAbsent(v.unique(), k -> new ArrayList<>()).add(n);
            }
        }

        // 找出所有「含图输入的 cat」
        List<Value> catOuts = new ArrayList<>();
        List<JitNode> catNodes = new ArrayList<>();
        for (JitNode n : nodes) {
            String kind = n.kind().toQualString().getString();
            if (!kind.contains("aten::cat")) continue;
            Value listVal = n.inputs().get(0);
            if (listVal == null || listVal.isNull()) continue;
            JitNode ln = listVal.node();
            if (ln == null || ln.isNull()) continue;
            if (!ln.kind().toQualString().getString().contains("ListConstruct")) continue;
            ValueArrayRef elems = ln.inputs();
            if (elems.size() < 2) continue;
            boolean hasInput = false;
            for (int i = 0; i < elems.size(); i++) {
                if (inputAddrs.contains(elems.get(i).unique())) hasInput = true;
            }
            if (!hasInput) continue;
            catOuts.add(n.outputs().get(0));
            catNodes.add(n);
        }

        System.out.println("含图输入的 cat 数 = " + catOuts.size());

        // 对每个 cat，看它进了 SDPA 的第几个槽位（1=key, 2=value）
        Map<Long, String> catRole = new LinkedHashMap<>();
        for (JitNode n : nodes) {
            String kind = n.kind().toQualString().getString();
            if (!kind.contains("scaled_dot_product_attention")) continue;
            ValueArrayRef ins = n.inputs();
            for (int i = 0; i < ins.size(); i++) {
                Value v = ins.get(i);
                if (v == null || v.isNull()) continue;
                // 顺着 producer 链回溯到 cat（可能隔了几层 view/permute）
                Value cur = v;
                for (int d = 0; d < 4 && cur != null && !cur.isNull(); d++) {
                    JitNode p = cur.node();
                    if (p == null || p.isNull()) break;
                    String pk = p.kind().toQualString().getString();
                    if (pk.contains("aten::cat")) {
                        String role = (i == 1) ? "K" : (i == 2) ? "V" : ("slot" + i);
                        catRole.put(cur.unique(), role);
                        break;
                    }
                    if (p.inputs().size() == 0) break;
                    cur = p.inputs().get(0);
                }
            }
        }

        int nK = 0, nV = 0;
        List<String> roles = new ArrayList<>();
        for (int i = 0; i < catOuts.size(); i++) {
            Value out = catOuts.get(i);
            String role = catRole.get(out.unique());
            if (role == null) role = "??";
            roles.add(role);
            if ("K".equals(role)) nK++;
            else if ("V".equals(role)) nV++;
            if (i < 12) {
                System.out.printf("  cat[%d] -> %s%n", i, role);
            }
        }
        System.out.println("统计: K=" + nK + " V=" + nV);

        System.out.print("角色序列(全部): ");
        for (String r : roles) {
            System.out.print("K".equals(r) ? "K" : ("V".equals(r) ? "V" : "?"));
        }
        System.out.println();

        System.out.println("=== SDPA 节点（前 3 个）===");
        int sdpaCount = 0;
        for (JitNode n : nodes) {
            String kind = n.kind().toQualString().getString();
            if (!kind.contains("scaled_dot_product_attention")) continue;
            sdpaCount++;
            if (sdpaCount > 3) continue;
            ValueArrayRef ins = n.inputs();
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < ins.size(); i++) {
                Value v = ins.get(i);
                JitNode p = v == null || v.isNull() ? null : v.node();
                String pk = p == null || p.isNull() ? "null"
                        : p.kind().toQualString().getString()
                            .replace("aten::", "").replace("prim::", "");
                sb.append(i).append(":").append(pk).append("  ");
            }
            System.out.printf("  sdpa#%d %s%n", sdpaCount, sb);
        }
    }
}
