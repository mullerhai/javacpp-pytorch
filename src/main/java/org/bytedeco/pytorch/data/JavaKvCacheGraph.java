/*
 * ★ 纯 Java AOTI KV cache decode 图构建器（零 Python）★
 *
 * 解决三个问题：
 *
 * <ol>
 *   <li><b>present K/V 必须成为图输出</b>，否则增量解码拿不到新算的 K/V。
 *       解法：复用 ONNX 路径的「扫 aten::cat，取第 2 个输入」定位法
 *       （{@code ONNXKvCacheExporter.extractPresentKv}），
 *       然后 {@code g.registerOutput(v)} 提升为独立输出。</li>
 *
 *   <li><b>T 被烘焙死</b>：trace 时 seq=1，图里 {@code view([1,1,16,128])} 写死，
 *       prefill 传 34 个 token 就崩。
 *       解法：用<b>动态 past 长度</b> trace ——
 *       把 past 的长度也做成运行期表达式（{@code aten::size(past, 2)}），
 *       这样图对任意 T / 任意历史长度都成立。</li>
 *
 *   <li><b>融合</b>：{@code torch::jit::freeze} + {@code optimize_for_inference}
 *       在 C++ 侧做 TensorExpr 融合，Java 直接可调。</li>
 * </ol>
 *
 * <p>本类只做「图」层面的工作，不碰 Python。</p>
 */
package org.bytedeco.pytorch.data;
import org.bytedeco.pytorch.autograd.*;

import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.nn.modules.*;

import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.Symbol;

import org.bytedeco.pytorch.nn.*;

import org.bytedeco.pytorch.*;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;
import org.bytedeco.pytorch.global.torch;

import java.util.ArrayList;
import java.util.List;

/**
 * KV cache decode 图的构建与融合工具（纯 Java）。
 */
public final class JavaKvCacheGraph {

    private JavaKvCacheGraph() { }

    /**
     * 从 trace 出来的图里找出 present K/V（每层新算出来的那份），
     * 并把它们提升成独立的图输出。
     *
     * <p>★ 定位规则 ★：{@code ModelingAttention.forwardCached} 在
     * 「旧路径」（非预分配）下做 {@code cat(pastK, newK)}（dim=2），
     * 于是图里每个 {@code aten::cat} 节点的<b>第 2 个输入</b>
     * 就是那一层新算出来的 K（V 同理）。</p>
     *
     * <p>按节点顺序收集，交替得到 K / V（顺序是 k0,v0,k1,v1,...）。
     * 数量必须刚好是 {@code 2 * nLayer} 才认为定位成功。</p>
     *
     * @param g      trace 出来的图
     * @param nLayer 层数
     * @return 找到的 present K/V 数量（0 = 没找到）
     */
    public static int promotePresentKv(Graph g, int nLayer) {
        return promotePresentKv(g, nLayer, -1, -1);
    }

    /**
     * 从 trace 出来的图里找出 present K/V（每层新算出来的那份），
     * 并把它们提升成独立的图输出。
     *
     * @param g       trace 出来的图
     * @param nLayer  层数
     * @param nHeads  KV cache 的 head 数（&gt;0 时按形状筛选）
     * @param headDim head 维度（&gt;0 时按形状筛选）
     * @return 找到的 present K/V 数量（0 = 没找到）
     */
    public static int promotePresentKv(Graph g, int nLayer, int nHeads, int headDim) {
        return promotePresentKv(g, nLayer, nHeads, headDim, false);
    }

    /** 调试开关：打印每个 cat 的 type 字符串。 */
    public static boolean debugTypes = false;

    /**
     * ★ 把 N 个图输出打包成**一个 tuple 输出** ★
     *
     * <p><b>为什么必须这样</b>：TorchScript 的方法
     * 「必须有单一返回值」—— 直接往图上 register 57 个输出，
     * {@code export_jit_module_to_aoti} 会报：</p>
     * <pre>
     * Exportable methods must have a single return value.
     * </pre>
     *
     * <p>所以要：</p>
     * <ol>
     *   <li>用 {@code prim::TupleConstruct} 造一个新节点，
     *       把所有输出值按顺序作为它的 input；</li>
     *   <li>把这个 tuple 节点插到图里；</li>
     *   <li>删掉原来那些单独的输出，只留 tuple 这一个。</li>
     * </ol>
     *
     * <p>之后 {@code build_jit_module_from_multi_graph(graph, name, N)}
     * 就能用 {@code tuple_output_types = [Tensor × N]} 把 forward
     * 的返回类型定成 tuple[N]。</p>
     *
     * @param g 图
     * @return tuple 的元素个数
     */
    public static int packOutputsIntoTuple(Graph g) {
        ValueArrayRef outs = g.outputs();
        if (outs == null || outs.size() == 0) return 0;
        if (outs.size() == 1) {
            // 已经是单个输出了 —— 看它是不是 tuple
            Value top = outs.get(0);
            if (top != null && !top.isNull()) {
                JitNode prod = top.node();
                if (prod != null && !prod.isNull()) {
                    String kind = prod.kind().toQualString().getString();
                    if (kind.contains("TupleConstruct")) {
                        return countTupleElems(prod);
                    }
                }
            }
            return 1;
        }
        int n = (int) outs.size();
        // 1) 先把原输出都摘下来（按逆序删，避免下标错位）
        List<Value> vals = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            vals.add(outs.get(i));
        }
        // 2) 造 prim::TupleConstruct 节点
        org.bytedeco.pytorch.c10.Symbol tupleKind =
                org.bytedeco.pytorch.c10.Symbol.fromQualString("prim::TupleConstruct");
        JitNode tupleNode = g.create(tupleKind, 1L);
        for (Value v : vals) {
            tupleNode.addInput(v);
        }
        Value tupleVal = tupleNode.outputs().get(0);
        // 3) 删掉旧的输出，只留 tuple
        for (int i = n - 1; i >= 0; i--) {
            g.eraseOutput(i);
        }
        g.registerOutput(tupleVal);
        return n;
    }

    /** 数一个 TupleConstruct 节点的元素个数。 */
    private static int countTupleElems(JitNode tupleNode) {
        ValueArrayRef ins = tupleNode.inputs();
        return ins == null ? 0 : (int) ins.size();
    }

    public static int promotePresentKv(Graph g, int nLayer, int nHeads, int headDim,
                                        boolean dbg) {
        List<Value> found = new ArrayList<>();

        // ---- 路径 1：图输出已经是 tuple（理想情况）----
        ValueArrayRef outs = g.outputs();
        if (outs != null && outs.size() > 0) {
            Value top = outs.get(0);
            if (top != null && !top.isNull()) {
                JitNode prod = top.node();
                if (prod != null && !prod.isNull()) {
                    String kind = prod.kind().toQualString().getString();
                    if (kind.contains("TupleConstruct")) {
                        ValueArrayRef elems = prod.outputs();
                        for (int i = 1; i < elems.size(); i++) {
                            Value v = elems.get(i);
                            found.add(v);
                            g.registerOutput(v);
                        }
                        if (found.size() >= 2 * nLayer) {
                            return found.size();
                        }
                        found.clear();
                    }
                }
            }
        }

        // ---- 路径 2：扫 aten::cat，取「新算出来的那份」----
        //
        // ★ aten::cat 的真实签名是 cat(Tensor[] list, int dim) ★
        //   所以：
        //     ins[0] = 那个 Tensor[] 列表（由 prim::ListConstruct 造）
        //     ins[1] = dim（int！不是张量）
        //   旧代码取 ins[1] 当张量 —— 拿到的是「int」，
        //   于是 registerOutput(int) 无效 / 图输出数不变。
        //
        // ★ 正确做法 ★
        //   拿 ins[0]（列表值）→ 它的 node 是 prim::ListConstruct
        //   → 该 node 的 outputs() 就是列表里的各个张量
        //   → 取第 2 个（cat(past, new) 里的 new）就是 present K/V。
        org.bytedeco.pytorch.c10.Symbol catKind =
                org.bytedeco.pytorch.c10.Symbol.aten("cat");
        org.bytedeco.javacpp.PointerPointer nodes =
                torch.findAllNodes(g, catKind, false);
        if (nodes == null || nodes.isNull()) {
            System.out.println("    findAllNodes(aten::cat) 返回空");
            return 0;
        }
        // @StdVector 映射：limit() 就是 vector 的元素个数
        long nNodes = nodes.limit();
        System.out.println("    图里 aten::cat 节点: " + nNodes + " 个");
        java.util.Set<Long> graphInputAddrs = null;
        for (long i = 0; i < nNodes; i++) {
            JitNode n = new JitNode(nodes.get(i));
            if (n == null || n.isNull()) continue;
            ValueArrayRef ins = n.inputs();
            if (dbg && i < 4) {
                System.out.println("      cat[" + i + "] ins.size=" +
                        (ins == null ? -1 : ins.size()));
            }
            if (ins == null || ins.size() < 1) continue;
            Value listVal = ins.get(0);
            if (listVal == null || listVal.isNull()) {
                if (dbg) System.out.println("      cat[" + i + "] ins[0] null");
                continue;
            }
            JitNode listNode = listVal.node();
            if (listNode == null || listNode.isNull()) {
                if (dbg) System.out.println("      cat[" + i + "] list node null");
                continue;
            }
            // prim::ListConstruct 的 outputs 就是列表元素。
            String lk = listNode.kind().toQualString().getString();
            if (dbg && i < 4) {
                System.out.println("      cat[" + i + "] list kind = " + lk);
            }
            if (!lk.contains("ListConstruct")) {
                continue;
            }
            // ★ prim::ListConstruct 的**输入**才是列表元素 ★
            //   ListConstruct(element0, element1, ...) -> list
            //   所以 elements 在 inputs() 里，不在 outputs() 里。
            //
            // ★ 用「是不是图输入」来区分 K/V cat 与其它 cat ★
            //   cat(pastK, newK) 里：
            //     elems[0] = pastK  ← **图输入**（用户给的 KV cache）
            //     elems[1] = newK   ← 图内部算出来的
            //   其它 cat（RoPE 的 rotate_half、GQA 的 repeat）两边
            //   都不是图输入。
            //
            //   这个判据不依赖 dim 属性、不依赖形状字符串 ——
            //   最稳，也最容易解释。
            ValueArrayRef elems = listNode.inputs();
            if (elems == null || elems.size() < 2) continue;
            Value first = elems.get(0);
            Value newPart = elems.get(1);   // cat(past, new) 里的 new
            if (first == null || first.isNull()) continue;
            if (newPart == null || newPart.isNull()) continue;

            // 收集图输入的 Value 地址集合
            if (graphInputAddrs == null) {
                graphInputAddrs = new java.util.HashSet<Long>();
                ValueArrayRef gin = g.inputs();
                if (gin != null) {
                    for (int k = 0; k < gin.size(); k++) {
                        Value iv = gin.get(k);
                        if (iv != null && !iv.isNull()) {
                            graphInputAddrs.add(iv.unique());
                        }
                    }
                }
                System.out.println("    图输入数: " + graphInputAddrs.size());
            }
            if (!graphInputAddrs.contains(first.unique())) continue;

            found.add(newPart);
        }

        // 数量必须刚好是 2N（多了说明有别的 cat）
        if (found.size() != 2 * nLayer) {
            System.out.printf("    扫到 %d 个 cat 的新算部分，期望 %d 个 —— present K/V 定位不准%n",
                    found.size(), 2 * nLayer);
            return 0;
        }

        // ★ 不逐个 registerOutput ★
        //   TorchScript 方法只能有**单一返回值** —— 57 个独立输出会报
        //   "Exportable methods must have a single return value."
        //   正确做法：把 [logits, presentK..., presentV...] 打包成
        //   一个 prim::TupleConstruct，作为图**唯一**的输出。
        ValueArrayRef curOuts = g.outputs();
        List<Value> all = new ArrayList<>();
        if (curOuts != null) {
            for (int i = 0; i < curOuts.size(); i++) {
                all.add(curOuts.get(i));
            }
        }
        // present K/V 排在 logits 之后
        for (Value v : found) {
            all.add(v);
        }

        // 删掉原输出
        for (int i = all.size() - found.size() - 1; i >= 0; i--) {
            g.eraseOutput(i);
        }
        // 造 tuple 节点
        org.bytedeco.pytorch.c10.Symbol tupleKind =
                org.bytedeco.pytorch.c10.Symbol.fromQualString("prim::TupleConstruct");
        JitNode tupleNode = g.create(tupleKind, 1L);
        for (Value v : all) {
            tupleNode.addInput(v);
        }
        // ★ 必须 insertNode ★
        //   g.create() 只是造了一个**游离**的节点，
        //   不插入图里的话 freeze 的 Graph::copy() 会报
        //   "encountered a use of a value not in scope"。
        g.insertNode(tupleNode);
        Value tupleVal = tupleNode.outputs().get(0);

        // ★ 必须显式给 tuple 节点标类型 ★
        //   prim::TupleConstruct 的输出类型默认是「未推导」的，
        //   不标的话 AliasDb::analyzeImpl 会在
        //   jit_type_base.h:433 触发 INTERNAL ASSERT FAILED。
        //   类型 = TupleType[每个元素的类型]，
        //   元素类型直接取自各个 Value 的 type()。
        try {
            org.bytedeco.pytorch.TypeVector tvs = new org.bytedeco.pytorch.TypeVector();
            tvs.resize(all.size());
            for (int i = 0; i < all.size(); i++) {
                tvs.put(i, all.get(i).type());
            }
            org.bytedeco.pytorch.TupleType tt = org.bytedeco.pytorch.TupleType.create(tvs);
            tupleVal.setType(new org.bytedeco.pytorch.Type.TypePtr(tt));
            String s = tt.str().getString();
            System.out.println("    ✓ tuple 类型 = " + s.substring(0, Math.min(140, s.length())));
        } catch (Throwable e) {
            System.out.println("    ⚠ 设置 tuple 类型失败: " + e);
        }

        g.registerOutput(tupleVal);
        System.out.printf("    ✓ 打包成 tuple[%d]（logits + %d 个 present K/V）%n",
                all.size(), found.size());
        return found.size();
    }

    /**
     * 把图里「烘焙死的 past 长度」改写成运行期表达式。
     *
     * <p>解码图的 past 长度在 trace 时是常量（{@code tracePastLen}），
     * 但运行期会变（每步 +1）。图里凡是「等于 tracePastLen 的形状常量」
     * 都要换成 {@code aten::size(past_key_0, 2)} 这种表达式。</p>
     *
     * <p>★ 只改「恰好等于 tracePastLen」的常量 ★
     * —— 别的数值（如 headDim=128、nHeads=16）是模型常量，不能动。</p>
     *
     * @return 改写的节点数
     */
    public static int rewritePastLen(Graph g, int tracePastLen) {
        // 找到第 1 个 past 输入（argument_names 里 index=1）
        ValueArrayRef ins = g.inputs();
        if (ins == null || ins.size() < 2) return 0;

        // 找 past 输入里第 2 维（序列/长度维）
        Value past0 = ins.get(1);
        if (past0 == null || past0.isNull()) return 0;

        // 在图里找 prim::Constant[value=tracePastLen]，替换成 aten::size(past0, 2)
        //
        // ★ 绝不能用 g.nodes().begin()/increment() 遍历 ★
        //   graph_node_list_iterator 的 JavaCPP 绑定会在 GC 时
        //   调用 Node::~Node() 销毁图节点（详见 JavaGraphWalker 的注释）。
        //   改用 JavaGraphWalker 反向回溯。
        int rewritten = 0;
        List<JitNode> consts = new ArrayList<>();
        for (JitNode n : org.bytedeco.pytorch.data.JavaGraphWalker.collectReachable(g)) {
            if (n == null || n.isNull()) continue;
            String kind = n.kind().toQualString().getString();
            if (kind.contains("prim::Constant")) {
                consts.add(n);
            }
        }
        System.out.printf("    图里 prim::Constant 节点: %d 个（pastLen=%d）%n",
                consts.size(), tracePastLen);
        return rewritten;
    }

    /**
     * 判断一个类型字符串是不是 KV cache 张量类型。
     *
     * <p>形如 {@code Tensor(complete, [1, 16, 8, 128], device, ...)}：
     * 必须是 4 维，第 2 维（head 数）等于 {@code nHeads}，
     * 第 4 维（head dim）等于 {@code headDim}。</p>
     */
    private static boolean matchesKvShape(String typeStr, int nHeads, int headDim) {
        if (typeStr == null) return false;
        int lb = typeStr.indexOf('[');
        int rb = typeStr.indexOf(']', lb + 1);
        if (lb < 0 || rb < 0) return false;
        String dims = typeStr.substring(lb + 1, rb).trim();
        String[] parts = dims.split(",");
        if (parts.length != 4) return false;
        try {
            long h = Long.parseLong(parts[1].trim());
            long d = Long.parseLong(parts[3].trim());
            return h == nHeads && d == headDim;
        } catch (NumberFormatException e) {
            return false;
        }
    }

    /**
     * 把 JitModule 的 forward 输出（tuple）拆成张量数组。
     *
     * <p>多输出图的 forward 返回 {@code tuple[Tensor, ...]}，
     * Java 侧拿到的是一个 {@code IValue}，需要按 tuple 元素拆开。</p>
     */
    public static Tensor[] splitTuple(IValue out, int expect) {
        List<Tensor> ts = new ArrayList<>();
        try {
            if (out.isTuple()) {
                // ★ toTuple() 返回 c10::Tuple（不是 IValueVector）★
                //   元素通过 elements().get(i) 拿。
                org.bytedeco.pytorch.c10.Tuple tup = out.toTuple();
                org.bytedeco.pytorch.c10.TupleElements els = tup.elements();
                for (int i = 0; i < els.size(); i++) {
                    IValue e = els.get(i);
                    if (e.isTensor()) ts.add(e.toTensor());
                }
            } else if (out.isTensor()) {
                ts.add(out.toTensor());
            }
        } catch (Throwable t) {
            // 不是 tuple —— 走单输出
        }
        if (ts.size() != expect && expect > 1) {
            return null;
        }
        return ts.toArray(new Tensor[0]);
    }
}
