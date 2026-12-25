/*
 * ★ 动态位置 / 动态缓存长度重写 ★
 *
 * ============================ 为什么需要 ============================
 *
 * KV cache 解码图的 trace 是
 *   forwardCached(ids, positionOffset = P, pastLen = P)
 *
 * 于是图里有两个「随解码步数变化」的量被**烘焙成了常量**：
 *
 *   ① RoPE 表的行选择起点
 *      aten::narrow(rope_cos, 0, positionOffset, 1)
 *      aten::narrow(rope_sin, 0, positionOffset, 1)
 *      —— 每解码一步，positionOffset 要 +1。烘焙成常量 = 编译产物
 *         只能用于「固定历史长度」的推理。
 *
 *   ② 某些 view / reshape 的 shape 里的 pastLen 维
 *      aten::view(x, [1, 1, pastLen, 128])
 *
 * 实测（InductorPositionProbe）：
 *   P=8    pt2 vs eager(offset=8) : maxdiff = 0.000e+00  ✓
 *   P=16   pt2 vs eager(offset=16): maxdiff = 2.273e+00  ✗
 *   P=24   pt2 vs eager(offset=24): maxdiff = 6.875e-01  ✗
 * → argmax 稳定正确，但 logits 数值随历史长度漂移。
 *
 * ============================ 怎么定位 ============================
 *
 * ★ 不能靠「常量值 == P」来判断 ★
 * 因为同一个值 P 可能表示：
 *   - positionOffset（必须动态化）
 *   - nKvHeads（模型常量，**不能**动）
 *   - headDim / hidden_size（模型常量，不能动）
 *
 * 实测 Qwen3-0.6B（nKvHeads=8，trace pastLen=8，两者恰好都是 8）：
 *   常量 8 的消费者有 3 类：
 *     aten::narrow[0, 1]             x112   ← positionOffset，要动
 *     prim::ListConstruct[1,1,128]  x56    ← view shape，要动
 *     prim::ListConstruct[1,2,1,128] x56   ← expand shape，是 nKvHeads，不能动
 *
 * ============================ 判定方法 ============================
 *
 * 用**两次不同 pastLen 的 trace 做 diff**（两个独立进程，避免
 * RoPE 表缓存造成的人为差异）。实测结果是：
 *
 *   112 aten::narrow(?,0,8,1)     ← 只在 P=8 出现
 *   112 aten::narrow(?,0,16,1)    ← 只在 P=16 出现
 *   （其余 5700+ 节点签名完全一致）
 *
 * → **唯一随长度变化的就是 narrow 的 start 参数**。
 *   其余 shape（[1,1,8,128] 等）里的 8 是 nKvHeads，不是 pastLen，
 *   两次 trace 都一样，**不需要动**。
 *
 * ★ 判定规则（不依赖具体数值）★
 *   一个 aten::narrow 节点是「RoPE 表行选择」当且仅当：
 *     1) narrow 的 dim == 0
 *     2) narrow 的 len == 1（只取一行）
 *     3) self 的 producer 链能回溯到 aten::arange → aten::cos/sin
 *
 *   规则 3 是最强的判据：RoPE 表的 cos/sin 一定源自 arange。
 *   而「view shape 里的 pastLen」根本不是 narrow，不会被误伤。
 *
 * ============================ 改写方案 ============================
 *
 * 把 narrow 的 start（编译期常量 P）换成**运行期表达式**：
 *
 *   运行期位置 = past KV 张量的第 2 维长度
 *
 * 具体做法：
 *   1. 在 IR 里造一个新的「运行期 int」值 runtimePastLen，
 *      它绑定到图输入 past_key_0 的长度。
 *   2. 所有 RoPE narrow 的 start 参数改成引用 runtimePastLen。
 *
 * C++ 侧生成：
 *   int64_t runtimePastLen = 0;
 *   ...
 *   runtimePastLen = (*reinterpret_cast<at::Tensor*>(
 *       input_handles[1]))->size(2);      // past_key_0 的长度
 *   ...
 *   aoti_torch_mps_narrow(rope_cos, 0, runtimePastLen, 1, &out_);
 *
 * 这样编译产物就能做真正的增量解码：每步喂不同长度的 KV，
 * RoPE 自动取对应的行。
 */
package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.autograd.*;

import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * KV cache 解码图的「动态位置 / 动态缓存长度」重写器。
 *
 * <p>在 {@link InductorGraphCapture} 捕获完节点之后调用，
 * 把 RoPE 表行选择的常量起点换成运行期值。</p>
 */
public final class InductorDynamicRewrite {

    private InductorDynamicRewrite() { }

    /** 重写统计。 */
    public static final class Stats {
        /** 被改写的 narrow 节点数。 */
        public int rewrittenNarrows = 0;
        /** 识别出的 RoPE 表 narrow 节点数（改写前的候选数）。 */
        public int ropeNarrows = 0;
        /** 运行期长度变量的 IR 名。 */
        public String runtimeVarName = "";
        /** 绑定的图输入下标（past_key_0）。 */
        public int sourceInputIndex = -1;
        /** 是否成功。 */
        public boolean ok = false;
        /** 失败原因。 */
        public String reason = "";
    }

    /**
     * 重写 IR：把 RoPE 表行选择的常量起点换成运行期值。
     *
     * @param ir             已捕获的 IR
     * @param nodeIndexByValueId  value id → 节点下标（用于回溯 producer 链）
     * @return 重写统计
     */
    public static Stats rewrite(InductorIr.Graph ir,
                                Map<Long, Integer> nodeIndexByValueId) {
        Stats st = new Stats();
        try {
            return rewriteInternal(ir, nodeIndexByValueId, st);
        } catch (Throwable t) {
            st.ok = false;
            st.reason = "重写异常: " + t;
            return st;
        }
    }

    private static Stats rewriteInternal(InductorIr.Graph ir,
                                         Map<Long, Integer> nodeIndexByValueId,
                                         Stats st) {
        // ---- 1. 找出所有「RoPE 表行选择」的 narrow ----
        //
        // 判据：dim == 0 && len == 1 && self 源自 arange→cos/sin。
        List<InductorIr.Node> ropeNarrows = new ArrayList<>();
        for (InductorIr.Node n : ir.nodes) {
            if (!isNarrow(n)) {
                continue;
            }
            if (!ropeRowSelect(n, nodeIndexByValueId)) {
                continue;
            }
            ropeNarrows.add(n);
        }
        st.ropeNarrows = ropeNarrows.size();

        if (ropeNarrows.isEmpty()) {
            st.ok = false;
            st.reason = "图里没有找到 RoPE 表行选择节点（narrow(dim=0, len=1, self 源自 arange)）";
            return st;
        }

        // ---- 2. 找到「长度来源」：第一个 past KV 图输入 ----
        //
        // 图输入顺序是：input_ids, past_key_0..L-1, past_value_0..L-1。
        // past_key_0 的第 2 维（长度维）就是我们要的运行期长度。
        int srcIdx = -1;
        for (int i = 1; i < ir.inputs.size(); i++) {
            InductorIr.Buffer b = ir.inputs.get(i);
            if (b.value == null) {
                continue;
            }
            // past KV 的形状是 [1, nHeads, pastLen, headDim]（4 维）
            if (b.value.shape != null && b.value.shape.length == 4) {
                srcIdx = i;
                break;
            }
        }
        if (srcIdx < 0) {
            st.ok = false;
            st.reason = "找不到 past KV 图输入（4 维的 [1, H, P, D]）";
            return st;
        }
        st.sourceInputIndex = srcIdx;

        // ---- 3. 造「运行期 int」值 ----
        //
        // 它不是任何节点的输出，而是**绑定到图输入**的运行期标量。
        // C++ 侧生成：
        //   int64_t runtime_past_len = 0;
        //   runtime_past_len = (*reinterpret_cast<at::Tensor*>(
        //       input_handles[srcIdx]))->size(2);
        InductorIr.Value rt = ir.newValue(InductorIr.Value.Kind.RUNTIME_INT);
        rt.name = "runtimePastLen";
        rt.runtimeIntVar = "runtime_past_len";
        rt.runtimeIntSourceInput = srcIdx;
        rt.runtimeIntSourceDim = 2;
        rt.isGraphInput = false;

        // ---- 4. 改写所有 RoPE narrow 的 start 参数 ----
        //
        // narrow 的参数布局：aten::narrow(Tensor self, int dim, int start, int length)
        // → inputs[1]=dim, inputs[2]=start, inputs[3]=length
        int rewritten = 0;
        for (InductorIr.Node n : ropeNarrows) {
            if (n.inputs.size() < 4) {
                continue;
            }
            InductorIr.Value start = n.inputs.get(2);
            if (start == null || start.kind != InductorIr.Value.Kind.INT) {
                continue;
            }
            // ★ 不能直接改 start.kind ★
            // Value.kind 是 final（同一个 prim::Constant 的值可能被多个
            // 消费者共享）。正确做法是**新建**一个 RUNTIME_INT 值，
            // 替换掉这个 narrow 的第 2 个输入。
            InductorIr.Value rtStart = ir.newValue(InductorIr.Value.Kind.RUNTIME_INT);
            rtStart.name = "runtimePos" + ir.nextValueId();
            rtStart.runtimeIntVar = rt.runtimeIntVar;
            rtStart.runtimeIntSourceInput = srcIdx;
            rtStart.runtimeIntSourceDim = 2;
            n.inputs.set(2, rtStart);
            rewritten++;
        }
        st.rewrittenNarrows = rewritten;
        st.runtimeVarName = rt.runtimeIntVar;

        // ---- 5. 把这个值登记到 IR（codegen 会读它）----
        ir.runtimeInts.add(rt);

        st.ok = true;
        return st;
    }

    /** 是不是 aten::narrow。 */
    private static boolean isNarrow(InductorIr.Node n) {
        if (n == null) {
            return false;
        }
        String k = n.kind == null ? "" : n.kind;
        return k.startsWith("aten::narrow");
    }

    /**
     * 判断这个 narrow 是不是「RoPE 表的行选择」。
     *
     * <p>判据（三条都要满足）：</p>
     * <ol>
     *   <li>dim == 0（沿表的长轴取）</li>
     *   <li>length == 1（只取一行）</li>
     *   <li>self 的 producer 链回溯到 {@code aten::arange}
     *       （RoPE 表的 cos/sin 一定源自 arange 的频率索引）</li>
     * </ol>
     *
     * <p>第 3 条是最强判据 —— 它与「常量值恰好等于 tracePastLen」无关，
     * 所以不会把模型常量（nKvHeads / headDim）误判成位置偏移。</p>
     */
    private static boolean ropeRowSelect(InductorIr.Node n,
                                         Map<Long, Integer> nodeIndexByValueId) {
        // dim / start / length 都是 int 常量
        if (n.inputs.size() < 4) {
            return false;
        }
        InductorIr.Value dim = n.inputs.get(1);
        InductorIr.Value len = n.inputs.get(3);
        if (dim == null || len == null) {
            return false;
        }
        if (dim.kind != InductorIr.Value.Kind.INT || dim.intConst != 0) {
            return false;
        }
        if (len.kind != InductorIr.Value.Kind.INT || len.intConst != 1) {
            return false;
        }
        // self 必须是张量
        InductorIr.Value self = n.inputs.get(0);
        if (self == null || !self.isTensor()) {
            return false;
        }
        // 沿 producer 链回溯，看能不能到 arange
        return reachesArange(self, nodeIndexByValueId, 0);
    }

    /**
     * 从一个 value 沿 producer 链回溯，看能不能到达 {@code aten::arange}。
     *
     * <p>RoPE 表的构造链（实测）：
     * <pre>
     *   aten::to &lt;- aten::cos &lt;- aten::mul &lt;- aten::unsqueeze &lt;- aten::arange
     *   aten::to &lt;- aten::sin &lt;- aten::mul &lt;- aten::unsqueeze &lt;- aten::arange
     * </pre>
     * 所以深度 8 足够。</p>
     */
    private static boolean reachesArange(InductorIr.Value v,
                                         Map<Long, Integer> nodeIndexByValueId,
                                         int depth) {
        if (v == null || depth > 8) {
            return false;
        }
        InductorIr.Node prod = v.producer;
        if (prod == null) {
            return false;
        }
        String k = prod.kind == null ? "" : prod.kind;
        if (k.startsWith("aten::arange")) {
            return true;
        }
        // 只回溯「逐元素」的那条链：mul / cos / sin / to / unsqueeze / div / exp / neg
        for (InductorIr.Value in : prod.inputs) {
            if (reachesArange(in, nodeIndexByValueId, depth + 1)) {
                return true;
            }
        }
        return false;
    }
}
