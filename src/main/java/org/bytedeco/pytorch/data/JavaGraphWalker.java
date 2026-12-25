package org.bytedeco.pytorch.data;

import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.*;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.c10.Symbol;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;

/**
 * 纯 Java 的 TorchScript 图遍历器。
 *
 * <p><b>为什么不能直接用 graph_node_list 迭代器</b>：JavaCPP 对
 * {@code graph_node_list_iterator} 的绑定有缺陷 —— {@code increment()} 的
 * {@code @ByRef} 重载在 Java 侧不生效（每次调用都返回一个新对象，底层指针
 * 不变），导致 {@code address()} 恒定、遍历永远不结束（实测 CPU 打满、
 * 堆内存耗尽）。{@code front()} + {@code node.next()} 同样会绕回自身。
 *
 * <p><b>本类的做法</b>：从图输出出发，沿 {@code value.node()} 反向回溯，
 * 用「已访问集合」去重。这样得到的是**依赖序**（一个节点的所有生产者在它之前），
 * 正是 codegen 需要的拓扑顺序，而且完全在 Java 侧完成，不需要重新编译原生库。
 */
public final class JavaGraphWalker {

    private JavaGraphWalker() { }

    /**
     * 从图输出反向回溯，收集所有可达节点。
     *
     * @return 节点列表，顺序为「依赖优先」（生产者在消费者之前）。
     */
    public static List<JitNode> collectReachable(Graph graph) {
        List<JitNode> ordered = new ArrayList<>();
        Set<Long> visited = new HashSet<>();

        // 从输出开始反向回溯
        ValueArrayRef outs = graph.outputs();
        for (int i = 0; i < outs.size(); i++) {
            Value v = outs.get(i);
            if (v != null && !v.isNull()) {
                walkBack(v, visited, ordered);
            }
        }

        // 图输入也可能有 producer（prim::Param），一并处理
        ValueArrayRef ins = graph.inputs();
        for (int i = 0; i < ins.size(); i++) {
            Value v = ins.get(i);
            if (v != null && !v.isNull()) {
                walkBack(v, visited, ordered);
            }
        }

        return ordered;
    }

    /**
     * 反向回溯：先处理输入（生产者），再把自己加进结果。
     *
     * <p>用「后序」的方式保证生产者在消费者之前。
     */
    private static void walkBack(Value v, Set<Long> visited, List<JitNode> ordered) {
        if (v == null || v.isNull()) {
            return;
        }
        JitNode node = v.node();
        if (node == null || node.isNull()) {
            return;
        }
        long addr = node.address();
        if (visited.contains(addr)) {
            return;
        }
        visited.add(addr);

        // 先递归处理输入（生产者）
        ValueArrayRef ins = node.inputs();
        for (int i = 0; i < ins.size(); i++) {
            Value in = ins.get(i);
            if (in != null && !in.isNull()) {
                walkBack(in, visited, ordered);
            }
        }

        ordered.add(node);
    }

    /** 节点 kind 全名，例如 {@code aten::mm}。 */
    public static String kindOf(JitNode node) {
        try {
            return node.kind().toQualString().getString();
        } catch (Throwable e) {
            return "";
        }
    }

    /** 节点 kind 的短名（去掉命名空间），例如 {@code mm}。 */
    public static String shortKind(JitNode node) {
        String k = kindOf(node);
        int i = k.lastIndexOf("::");
        return i < 0 ? k : k.substring(i + 2);
    }

    /**
     * 节点的 schema 名（不含 overload），例如 {@code mm}。
     *
     * dispatcher 兜底路径需要这个（{@code aoti_torch_call_dispatcher("aten::mm", "", stack)}）。
     */
    public static String schemaName(JitNode node) {
        try {
            org.bytedeco.pytorch.c10.FunctionSchema fs = node.maybeSchema();
            if (fs != null && !fs.isNull()) {
                return fs.name().getString();
            }
        } catch (Throwable e) {
            // ignore
        }
        return shortKind(node);
    }

    /** 节点的 overload 名（空串 = 默认 overload）。 */
    public static String overloadName(JitNode node) {
        try {
            org.bytedeco.pytorch.c10.FunctionSchema fs = node.maybeSchema();
            if (fs != null && !fs.isNull()) {
                return fs.overload_name().getString();
            }
        } catch (Throwable e) {
            // ignore
        }
        return "";
    }

    /** 节点的输入是否标量（int / double / bool）。 */
    public static boolean inputIsScalar(JitNode node, int idx) {
        try {
            Value v = node.inputs().get(idx);
            if (v == null || v.isNull()) {
                return false;
            }
            String t = outputTypeKind(v);
            return "IntType".equals(t) || "FloatType".equals(t) || "BoolType".equals(t);
        } catch (Throwable e) {
            return false;
        }
    }

    /** 节点的第 idx 个输入的整数值。 */
    public static long inputInt(JitNode node, int idx) {
        try {
            Value v = node.inputs().get(idx);
            IValue iv = nodeInputIValue(node, idx);
            if (iv != null && !iv.isNull() && iv.isInt()) {
                return iv.toInt();
            }
        } catch (Throwable e) {
            // ignore
        }
        return 0;
    }

    /** 节点的第 idx 个输入的浮点值。 */
    public static double inputDouble(JitNode node, int idx) {
        try {
            Value v = node.inputs().get(idx);
            IValue iv = nodeInputIValue(node, idx);
            if (iv != null && !iv.isNull()) {
                if (iv.isDouble()) {
                    return iv.toDouble();
                }
                if (iv.isInt()) {
                    return iv.toInt();
                }
            }
        } catch (Throwable e) {
            // ignore
        }
        return 0.0;
    }

    /**
     * 读取节点第 idx 个输入的 IValue（仅对标量常量有意义）。
     *
     * <p>标量输入在图里来自 {@code prim::Constant} 节点，
     * 通过该节点的 {@code ival("value")} 取出。
     */
    public static IValue nodeInputIValue(JitNode node, int idx) {
        try {
            Value v = node.inputs().get(idx);
            if (v == null || v.isNull()) {
                return null;
            }
            JitNode prod = v.node();
            if (prod == null || prod.isNull()) {
                return null;
            }
            if (!"prim::Constant".equals(kindOf(prod))) {
                return null;
            }
            return prod.ival(Symbol.attr("value"));
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * 节点的第 idx 个输入是不是 list（aten::cat 的输入是 prim::ListConstruct）。
     */
    public static boolean inputIsList(JitNode node, int idx) {
        try {
            Value v = node.inputs().get(idx);
            if (v == null || v.isNull()) {
                return false;
            }
            JitNode prod = v.node();
            if (prod == null || prod.isNull()) {
                return false;
            }
            String k = kindOf(prod);
            return k.contains("ListConstruct") || k.contains("TupleConstruct")
                    || k.equals("prim::Constant");
        } catch (Throwable e) {
            return false;
        }
    }

    /** list 输入的元素个数。 */
    public static int listSize(JitNode node, int idx) {
        try {
            Value v = node.inputs().get(idx);
            JitNode prod = v.node();
            if (prod == null || prod.isNull()) {
                return 0;
            }
            if (kindOf(prod).equals("prim::Constant")) {
                IValue iv = prod.ival(Symbol.attr("value"));
                if (iv != null && !iv.isNull() && iv.isTuple()) {
                    return (int) iv.toTupleRef().elements().size();
                }
                return 0;
            }
            return (int) prod.inputs().size();
        } catch (Throwable e) {
            return 0;
        }
    }

    /** list 输入的第 i 个元素。 */
    public static Value listElement(JitNode node, int idx, int i) {
        try {
            Value v = node.inputs().get(idx);
            JitNode prod = v.node();
            if (prod == null || prod.isNull()) {
                return null;
            }
            if (kindOf(prod).equals("prim::Constant")) {
                IValue iv = prod.ival(Symbol.attr("value"));
                if (iv != null && !iv.isNull() && iv.isTuple()) {
                    auto_elems(iv, i);
                }
                return null;
            }
            if (i >= 0 && i < prod.inputs().size()) {
                return prod.inputs().get(i);
            }
        } catch (Throwable e) {
            // ignore
        }
        return null;
    }

    private static void auto_elems(IValue iv, int i) {
        // 占位：常量 tuple 的元素在 capture 阶段单独处理
    }

    /** 输出类型 kind 名。 */
    public static String outputTypeKind(Value v) {
        try {
            if (v == null || v.isNull()) {
                return "UnknownType";
            }
            org.bytedeco.pytorch.Type.TypePtr tp = v.type();
            if (tp == null || tp.isNull()) {
                return "UnknownType";
            }
            org.bytedeco.pytorch.global.torch.TypeKind k = tp.get().kind();
            if (k == null) {
                return "UnknownType";
            }
            String n = k.name();
            return n == null ? "UnknownType" : n;        } catch (Throwable e) {
            return "UnknownType";
        }
    }
}
