/*
 * ★ KV cache「present K/V 提升为图输出」★
 *
 * ============================ 为什么需要 ============================
 *
 * 解码图（decode graph）的输入是：
 *   input_ids[1], past_key_0..L-1, past_value_0..L-1   （共 1 + 2L = 57 个）
 *
 * 输出必须包含：
 *   logits[1], present_key_0..L-1, present_value_0..L-1 （共 1 + 2L = 57 个）
 *
 * 否则没法做增量解码 —— 算完这一步的新 K/V 拿不回来，
 * 下一步就没法把历史喂回去。
 *
 * ============================ present K/V 在图里长什么样 ============================
 *
 * eager 的 attention 里（ModelingAttention.forwardCached）：
 *   if (pastLen > 0) {
 *       k = cat(pastK, k, dim=2);      ← 历史 + 新算的，拼在长度维
 *       v = cat(pastV, v, dim=2);
 *   }
 *
 * 所以 present K/V = **cat 的输出**（「完整历史 + 新算的」）。
 *
 * ★★★ 为什么不是 cat 的第 2 个元素 ★★★
 * eager 的 forwardCached 返回的 newK 是「只有新算的 1 个 token」
 * （ModelingAttention 里 `newK = k` 是在 cat **之前**赋值的），
 * 所以 eager 侧调用方要自己维护增长的 cache。
 * 而编译图把整条 cat 链都留在图里了，cat 的输出天然是增长的
 * （长度 P → P+1），正好是下一步要喂的 past。
 *
 * ============================ ★ 输出顺序 ★ ============================
 *
 * 图里 cat 节点的**自然顺序是按层交错的**：
 *   K0, V0, K1, V1, K2, V2, ...
 * （每层的 attention 先 cat K 再 cat V）
 *
 * 而编译图的输出顺序必须严格是：
 *   [0]      logits
 *   [1..L]    presentK_0 .. presentK_{L-1}
 *   [L+1..2L] presentV_0 .. presentV_{L-1}
 *
 * ★ 所以这里必须**按层重排** ★
 * 之前没重排，K/V 交错输出，而 Java 侧按 K-all-then-V-all 读，
 * → 所有层的历史全错位 → 输出是乱码（实测：5 个不同问题输出完全相同）。
 *
 * ============================ 怎么判定 K 还是 V ============================
 *
 * ★ 不能靠「下游有没有 aten::t」★
 * 因为 Qwen3 走的是**融合 SDPA**（fusedSdpa），
 * K 和 V 都**直接**连到 SDPA，不经转置。实测 56 个 cat 全部「直连 sdpa」。
 *
 * ★ 正确判据：SDPA 的参数槽位 ★
 *   aten::scaled_dot_product_attention(query, key, value, ...)
 *                              槽位0    槽位1   槽位2
 *   → 槽位 1 = key = K，槽位 2 = value = V
 *
 * ★ 怎么定层号 ★
 * SDPA 节点在图里的**拓扑顺序就是层序**（第 i 个 SDPA = 第 i 层）。
 * 顺着 SDPA 的 key/value 槽位回溯 4 层就能找到对应的 cat。
 *
 * ============================ 与 JavaKvCacheGraph 的区别 ============================
 *
 * libtorch 那条路（JavaKvCacheGraph.promotePresentKv）是在 **JIT 图**
 * 上做（g.registerOutput + prim::TupleConstruct），然后交给
 * export_graph_to_pt2_flat —— 那条路已经被 libtorch 的 Python 序列化器
 * 卡死（python_print.cpp:272 INTERNAL ASSERT FAILED）。
 *
 * 而纯 Java Inductor 这条路是**自己生成 C++**，不走 Python 序列化器，
 * 所以只要把 present K/V 登记成 IR 的图输出即可 ——
 * codegen 会自动生成对应的 output_handles[i]。
 */
package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

public final class InductorKvOutputs {

    private InductorKvOutputs() { }

    /** 找到的 present K/V。 */
    public static final class Result {
        /**
         * present K/V 的 value 列表，**已按 K0..K{L-1}, V0..V{L-1} 排好序**。
         *
         * <p>长度 = 2 * numLayers。</p>
         */
        public final List<Value> presents = new ArrayList<>();
        /** 找到的 cat 节点数。 */
        public int catNodes = 0;
        /** 识别出的层数。 */
        public int numLayers = 0;
        /** 说明。 */
        public String note = "";
    }

    /**
     * 在图里找出所有 present K/V，并**按 K-all-then-V-all 排好序**。
     *
     * @param graph  JIT 图
     * @return 结果
     */
    public static Result find(Graph graph) {
        Result r = new Result();
        try {
            return findInternal(graph, r);
        } catch (Throwable t) {
            r.note = "异常: " + t;
            return r;
        }
    }

    private static Result findInternal(Graph graph, Result r) {
        // ---- 1. 图输入的 value 地址 ----
        Set<Long> inputAddrs = new LinkedHashSet<>();
        ValueArrayRef ins = graph.inputs();
        for (int i = 0; i < ins.size(); i++) {
            Value v = ins.get(i);
            if (v != null && !v.isNull()) {
                inputAddrs.add(v.unique());
            }
        }

        // ---- 2. 按拓扑序遍历节点 ----
        List<JitNode> nodes = JavaGraphWalker.collectReachable(graph);

        // ---- 3. 找出所有「含图输入的 cat」（= 拼接 past 的那些）----
        List<Value> catOuts = new ArrayList<>();
        Set<Long> catOutAddrs = new LinkedHashSet<>();
        for (JitNode n : nodes) {
            String kind = n.kind().toQualString().getString();
            if (!kind.contains("aten::cat")) {
                continue;
            }
            Value listVal = n.inputs().get(0);
            if (listVal == null || listVal.isNull()) {
                continue;
            }
            JitNode ln = listVal.node();
            if (ln == null || ln.isNull()) {
                continue;
            }
            if (!ln.kind().toQualString().getString().contains("ListConstruct")) {
                continue;
            }
            // ★ prim::ListConstruct 的**输入**才是列表元素 ★
            ValueArrayRef elems = ln.inputs();
            if (elems.size() < 2) {
                continue;
            }
            // 判据：第 1 个元素是图输入（= pastK/pastV）
            Value first = elems.get(0);
            if (first == null || first.isNull()
                    || !inputAddrs.contains(first.unique())) {
                continue;
            }
            Value out = n.outputs().size() > 0 ? n.outputs().get(0) : null;
            if (out == null || out.isNull()) {
                continue;
            }
            r.catNodes++;
            catOuts.add(out);
            catOutAddrs.add(out.unique());
        }

        if (catOuts.isEmpty()) {
            r.note = "没找到含图输入的 cat";
            return r;
        }

        // ---- 4. 按 SDPA 槽位判定 K / V，并定层号 ----
        //
        // SDPA 节点的拓扑顺序 = 层序。
        // 槽位 1 = key（K），槽位 2 = value（V）。
        List<Value> layerK = new ArrayList<>();
        List<Value> layerV = new ArrayList<>();
        int sdpaSeen = 0;

        for (JitNode n : nodes) {
            String kind = n.kind().toQualString().getString();
            if (!kind.contains("scaled_dot_product_attention")) {
                continue;
            }
            sdpaSeen++;
            ValueArrayRef sdpaIns = n.inputs();
            Value kCat = backtrackCat(sdpaIns.size() > 1 ? sdpaIns.get(1) : null,
                    catOutAddrs);
            Value vCat = backtrackCat(sdpaIns.size() > 2 ? sdpaIns.get(2) : null,
                    catOutAddrs);
            if (kCat != null) {
                layerK.add(kCat);
            }
            if (vCat != null) {
                layerV.add(vCat);
            }
        }

        // ---- 5. 组装输出顺序：K0..K{L-1}, V0..V{L-1} ----
        //
        // 优先用 SDPA 推导出的层序（可靠）；
        // 如果 SDPA 路径没走通（比如非融合 SDPA），退回到
        // 「按 cat 出现顺序 + 奇偶交替」的模式。
        if (!layerK.isEmpty() && layerK.size() == layerV.size()) {
            r.presents.addAll(layerK);
            r.presents.addAll(layerV);
            r.numLayers = layerK.size();
            r.note = "按 SDPA 槽位排好序: " + r.numLayers + " 层 (K"
                    + layerK.size() + " + V" + layerV.size() + ")";
            return r;
        }

        // 兜底：cat 出现顺序是 K,V,K,V,...（实测 Qwen3 就是这个顺序）
        List<Value> ks = new ArrayList<>();
        List<Value> vs = new ArrayList<>();
        for (int i = 0; i < catOuts.size(); i++) {
            if (i % 2 == 0) {
                ks.add(catOuts.get(i));
            } else {
                vs.add(catOuts.get(i));
            }
        }
        r.presents.addAll(ks);
        r.presents.addAll(vs);
        r.numLayers = ks.size();
        r.note = "按出现顺序奇偶分组(兜底): " + r.numLayers + " 层, SDPA 推导失败";
        return r;
    }

    /**
     * 从一个 value 沿 producer 链回溯，找到最近的「cat 输出」。
     *
     * @param v        起点
     * @param catAddrs 所有 cat 输出的地址集合
     * @return 找到的 cat 输出（没找到返回 null）
     */
    private static Value backtrackCat(Value v, Set<Long> catAddrs) {
        Value cur = v;
        // 回溯深度 6：cat → (可能 view/permute/unsqueeze) → SDPA 槽位
        for (int d = 0; d < 6 && cur != null && !cur.isNull(); d++) {
            JitNode p = cur.node();
            if (p == null || p.isNull()) {
                break;
            }
            if (catAddrs.contains(cur.unique())) {
                return cur;
            }
            ValueArrayRef pin = p.inputs();
            if (pin.size() == 0) {
                break;
            }
            cur = pin.get(0);
        }
        return null;
    }
}
