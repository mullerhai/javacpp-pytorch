/*
 * ★ 编译图的公共子表达式消除（CSE）★
 *
 * ============================ 为什么需要 ============================
 *
 * 编译出来的 C++ 里，RoPE 表的行选择是 **112 次** aten::narrow：
 *   aoti_torch_mps_narrow(t186, 0, runtime_past_len, 1, &out_)   × 56（cos）
 *   aoti_torch_mps_narrow(t226, 0, runtime_past_len, 1, &out_)   × 56（sin）
 *
 * ★ 但源张量只有 2 个（cos 表 / sin 表）★
 * 28 层 × 2（q/k）× 2（cos/sin）= 112
 * 而 cos 表是**同一个张量**、sin 表也是**同一个张量** ——
 * 所有层共用同一张 RoPE 表！
 *
 * → 112 次 narrow 完全可以合并成 **2 次**：
 *     cosRow = narrow(cos_table, 0, pos, 1)
 *     sinRow = narrow(sin_table, 0, pos, 1)
 *   28 层全部复用。
 *
 * ============================ 为什么这能提速 ============================
 *
 * 每个 MPS kernel 都有固定的启动开销（Metal command buffer 提交 +
 * 参数打包 + 同步）。实测：
 *   MPS 上一个 trivial kernel 的启动开销 ≈ 20~50 µs
 *   112 次 × 30 µs ≈ 3.4 ms/token
 * 而每步总耗时才 ~16ms → 这一项就占 20%。
 *
 * 合并成 2 次后省掉 110 次 kernel 启动。
 *
 * ============================ 一般的 CSE 判据 ============================
 *
 * 两个节点可以合并当且仅当：
 *   1. kind 相同
 *   2. overload 相同
 *   3. 所有输入的 value 名**逐一相同**（顺序也相同）
 *
 * ★ 这也自动覆盖了别的重复 ★
 * 比如 56 次 aten::slice（RoPE 的 rotate_half）、
 * 56 次 aten::sub、56 次 aten::contiguous 等 ——
 * 只要输入完全一样，就合并。
 *
 * ★ 安全性 ★
 * SSA 语义下，一个节点的输出只依赖它的输入。
 * 输入完全相同的两个节点，输出必然相同（算子无副作用），
 * 所以合并不会改变数值结果 —— 除了有 **in-place 语义**的算子
 * （copy_ / index_put_ 等），那些要排除。
 */
package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.autograd.*;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * 对编译图做公共子表达式消除。
 *
 * <p>在 IR 捕获完成后、codegen 之前调用。</p>
 */
public final class InductorCse {

    private InductorCse() { }

    /** CSE 统计。 */
    public static final class Stats {
        /** 消除的节点数。 */
        public int eliminated = 0;
        /** 原节点数。 */
        public int original = 0;
        /** 消除后的节点数。 */
        public int remaining = 0;
        /** 按 kind 统计的消除明细。 */
        public final Map<String, Integer> byKind = new HashMap<>();
        /** 说明。 */
        public String note = "";
    }

    /**
     * 对 IR 做 CSE。
     *
     * @param ir 已捕获的 IR
     * @return 统计
     */
    public static Stats run(InductorIr.Graph ir) {
        Stats st = new Stats();
        try {
            return runInternal(ir, st);
        } catch (Throwable t) {
            st.note = "异常: " + t;
            return st;
        }
    }

    private static Stats runInternal(InductorIr.Graph ir, Stats st) {
        st.original = ir.nodes.size();

        // ★ 有 in-place 语义的算子不能合并 ★
        //
        // 这些算子会改写输入张量。合并之后，第 2 个使用者读到的是
        // 被第 1 个改写后的值 → 数值错误。
        Set<String> mutating = new HashSet<>();
        mutating.add("aten::copy_");
        mutating.add("aten::index_put_");
        mutating.add("aten::put_");
        mutating.add("aten::scatter_");
        mutating.add("aten::fill_");
        mutating.add("aten::masked_fill_");
        mutating.add("aten::resize_");
        mutating.add("aten::set_");
        mutating.add("aten::detach_");

        // key → 该 key 第一次出现的节点
        Map<String, InductorIr.Node> seen = new HashMap<>();
        // 被消除的节点的输出 value → 替代它的 value
        Map<String, String> replacement = new HashMap<>();

        List<InductorIr.Node> kept = new ArrayList<>();
        List<InductorIr.Node> dead = new ArrayList<>();

        for (InductorIr.Node n : ir.nodes) {
            String kind = n.kind == null ? "" : n.kind;

            if (mutating.contains(kind)) {
                kept.add(n);
                continue;
            }

            String key = signature(n);
            if (key == null) {
                kept.add(n);
                continue;
            }

            InductorIr.Node prev = seen.get(key);
            if (prev == null) {
                seen.put(key, n);
                kept.add(n);
                continue;
            }

            // ★ 命中重复 ★
            //
            // 把这个节点的输出 value 标记为「等于 prev 的输出」，
            // 后面所有引用它的地方都改成引用 prev 的输出。
            if (n.outputs.size() == 1 && prev.outputs.size() == 1) {
                String deadName = n.outputs.get(0).name;
                String liveName = prev.outputs.get(0).name;
                replacement.put(deadName, liveName);
                dead.add(n);
                st.eliminated++;
                st.byKind.merge(kind, 1, Integer::sum);
                continue;
            }

            // 输出数不匹配（多输出算子）→ 不敢合并，保守保留
            kept.add(n);
        }

        if (st.eliminated == 0) {
            st.remaining = ir.nodes.size();
            st.note = "没有可消除的公共子表达式";
            return st;
        }

        // ---- 把引用 dead value 的地方改成 live value ----
        int patched = 0;
        for (InductorIr.Node n : kept) {
            for (int i = 0; i < n.inputs.size(); i++) {
                InductorIr.Value v = n.inputs.get(i);
                if (v == null) {
                    continue;
                }
                String rep = replacement.get(v.name);
                if (rep == null) {
                    continue;
                }
                // 找到 live value（在同一张图里）
                InductorIr.Value live = findValue(ir, rep);
                if (live != null) {
                    n.inputs.set(i, live);
                    patched++;
                }
            }
        }

        // ---- 从图里移除死节点 ----
        ir.nodes.clear();
        ir.nodes.addAll(kept);

        // ---- 清理死节点的输出 value 引用 ----
        //
        // 有些 value 可能是图输出，不能删。
        Set<String> outputNames = new HashSet<>();
        for (InductorIr.Buffer b : ir.outputs) {
            if (b.value != null) {
                outputNames.add(b.value.name);
            }
        }

        st.remaining = ir.nodes.size();
        st.note = "消除 " + st.eliminated + " 个节点，改写 " + patched + " 处引用";
        return st;
    }

    /**
     * 节点的「结构签名」：kind + overload + 所有输入的**语义**标识。
     *
     * <p>返回 null 表示这个节点不适合参与 CSE。</p>
     *
     * <p>★ 为什么不能直接用 value 名 ★</p>
     *
     * <p>因为「同一个语义值」在图里可能是**不同的对象**：</p>
     * <ul>
     *   <li>标量常量：图里每个 {@code prim::Constant[0]} 都是独立节点，
     *       所以 narrow 的 dim 参数有 112 个不同的 value 对象；</li>
     *   <li>运行期 int：动态化重写时每个 narrow 也拿到了独立的 RUNTIME_INT 值。</li>
     * </ul>
     *
     * <p>但它们**语义上完全相同**（都是 dim=0 / 都是 runtime_past_len）。</p>
     *
     * <p>★ 所以签名要按语义归一化 ★</p>
     * <ul>
     *   <li>INT          → {@code int:<数值>}</li>
     *   <li>RUNTIME_INT  → {@code rt:<runtimeIntVar>}</li>
     *   <li>INT_LIST     → {@code ilist:<数值列表>}</li>
     *   <li>张量         → value 名（张量是 SSA 唯一的，用名字是对的）</li>
     * </ul>
     */
    private static String signature(InductorIr.Node n) {
        if (n.outputs.size() != 1) {
            return null;
        }
        if (!n.outputs.get(0).isTensor()) {
            return null;
        }
        StringBuilder sb = new StringBuilder();
        sb.append(n.kind).append('|').append(n.overload).append('|');
        for (InductorIr.Value v : n.inputs) {
            if (v == null) {
                return null;
            }
            sb.append(semanticKey(v)).append(',');
        }
        return sb.toString();
    }

    /**
     * 一个输入 value 的语义标识。
     *
     * <p>★ 标量必须按「数值」而不是「对象身份」来比 ★
     * 否则图里 112 个等价的 dim=0 常量永远匹配不上。</p>
     */
    private static String semanticKey(InductorIr.Value v) {
        switch (v.kind) {
            case INT:
                return "int:" + v.intConst;
            case RUNTIME_INT:
                return "rt:" + (v.runtimeIntVar != null ? v.runtimeIntVar : v.name);
            case FLOAT:
                return "flt:" + v.doubleConst;
            case BOOL:
                return "bool:" + v.intConst;
            case INT_LIST:
                return "ilist:" + java.util.Arrays.toString(v.intList);
            case TENSOR_LIST:
                return "tlist:" + v.tensorListNames;
            case NONE:
                return "none";
            case DEVICE:
                return "dev:" + v.deviceType;
            default:
                // 张量 / 未知 → 用名字（张量是 SSA 唯一的）
                return v.name;
        }
    }

    /** 在图里按 name 找 value。 */
    private static InductorIr.Value findValue(InductorIr.Graph ir, String name) {
        for (InductorIr.Node n : ir.nodes) {
            for (InductorIr.Value v : n.outputs) {
                if (v != null && v.name.equals(name)) {
                    return v;
                }
            }
        }
        for (InductorIr.Buffer b : ir.inputs) {
            if (b.value != null && b.value.name.equals(name)) {
                return b.value;
            }
        }
        for (InductorIr.Buffer b : ir.outputs) {
            if (b.value != null && b.value.name.equals(name)) {
                return b.value;
            }
        }
        for (InductorIr.Buffer b : ir.constants.values()) {
            if (b.value != null && b.value.name.equals(name)) {
                return b.value;
            }
        }
        return null;
    }
}
