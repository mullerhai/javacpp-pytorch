/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.onnx;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;
import org.bytedeco.pytorch.autograd.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;

/**
 * ATen 常量的统一读取器。
 *
 * <h2>为什么需要它</h2>
 *
 * <p>ATen 图里的常量有<b>四种</b>载体，语义完全不同：</p>
 * <table border="1">
 *   <caption>ATen 常量的四种载体</caption>
 *   <tr><th>载体</th><th>例子</th><th>读法</th></tr>
 *   <tr><td>Tensor 属性</td>
 *       <td>{@code prim::Constant[value=<Tensor>]}</td>
 *       <td>{@code n.t(attr("value"))}</td></tr>
 *   <tr><td>int 属性</td>
 *       <td>{@code prim::Constant[value=1]}</td>
 *       <td>{@code n.i(attr("value"))}</td></tr>
 *   <tr><td>float 属性</td>
 *       <td>{@code prim::Constant[value=0.5]}</td>
 *       <td>{@code n.f(attr("value"))}</td></tr>
 *   <tr><td>IValue 属性</td>
 *       <td>{@code prim::Constant[value=<int[]>}</td>
 *       <td>{@code n.ival(attr("value"))} → {@link org.bytedeco.pytorch.IValue}</td></tr>
 * </table>
 *
 * <p><b>最容易踩的坑</b>：int / float / bool 常量<b>不是张量</b>。
 * 早期版本只用 {@code n.t(...)} 读常量，读不到 int 常量，于是
 * 「取某一维长度」「softmax 的 axis」「sum 的 axes」这些参数全部丢失，
 * 翻译出来的节点引用了不存在的输入，ONNX Runtime 报
 * {@code Node input 'unk_1' is not a graph input, initializer}。</p>
 *
 * <p>所以这里把四种载体统一抽象成一个 {@link Const} 对象，
 * 调用方不再关心常量到底是哪种形态。</p>
 *
 * @see Translator
 */
final class AtenConst {

    /** 常量的语义类型。 */
    enum Kind {
        /** 没有读到常量。 */
        NONE,
        /** 张量常量。 */
        TENSOR,
        /** 整型常量。 */
        INT,
        /** 浮点常量。 */
        FLOAT,
        /** 布尔常量。 */
        BOOL,
        /** 整型列表（{@code int[]}）。 */
        INT_LIST,
        /** 浮点列表（{@code double[]}）。 */
        DOUBLE_LIST,
        /** 字符串常量。 */
        STRING
    }

    /** 常量值。 */
    final Kind kind;
    /** 张量常量（非 {@link Kind#TENSOR} 时为 null）。 */
    final Tensor tensor;
    /** 标量值（INT / FLOAT / BOOL）。 */
    final double scalar;
    /** 列表值（INT_LIST / DOUBLE_LIST）。 */
    final double[] list;

    private AtenConst(Kind kind, Tensor tensor, double scalar, double[] list) {
        this.kind = kind;
        this.tensor = tensor;
        this.scalar = scalar;
        this.list = list;
    }

    /** 「没有常量」。 */
    static AtenConst none() {
        return new AtenConst(Kind.NONE, null, 0, null);
    }

    /** 整型常量。 */
    static AtenConst ofInt(long v) {
        return new AtenConst(Kind.INT, null, v, null);
    }

    /** 浮点常量。 */
    static AtenConst ofFloat(double v) {
        return new AtenConst(Kind.FLOAT, null, v, null);
    }

    /** 布尔常量。 */
    static AtenConst ofBool(boolean v) {
        return new AtenConst(Kind.BOOL, null, v ? 1 : 0, null);
    }

    /** 整型列表常量。 */
    static AtenConst ofIntList(long[] v) {
        double[] d = new double[v.length];
        for (int i = 0; i < v.length; i++) {
            d[i] = v[i];
        }
        return new AtenConst(Kind.INT_LIST, null, 0, d);
    }

    /** 浮点列表常量。 */
    static AtenConst ofDoubleList(double[] v) {
        return new AtenConst(Kind.DOUBLE_LIST, null, 0, v);
    }

    /** 张量常量。 */
    static AtenConst ofTensor(Tensor t) {
        return new AtenConst(Kind.TENSOR, t, 0, null);
    }

    /** 读到了常量吗？ */
    boolean isPresent() {
        return kind != Kind.NONE;
    }

    /** 是整型（或整型列表）吗？ */
    boolean isIntLike() {
        return kind == Kind.INT || kind == Kind.INT_LIST;
    }

    /** 是不是「一个数」（标量或单元素列表）？ */
    boolean isScalarLike() {
        if (kind == Kind.INT || kind == Kind.FLOAT || kind == Kind.BOOL) {
            return true;
        }
        return list != null && list.length == 1;
    }

    /** 取单个数值（标量或单元素列表）。 */
    double asDouble() {
        if (isScalarLike()) {
            return list != null && list.length == 1 ? list[0] : scalar;
        }
        return 0;
    }

    /** 取整数值。 */
    long asLong() {
        return (long) asDouble();
    }

    /** 取整型列表（INT_LIST 直接取，其它按单元素处理）。 */
    long[] asIntList() {
        if (kind == Kind.INT_LIST && list != null) {
            long[] out = new long[list.length];
            for (int i = 0; i < list.length; i++) {
                out[i] = (long) list[i];
            }
            return out;
        }
        if (kind == Kind.INT) {
            return new long[]{(long) scalar};
        }
        return null;
    }

    /** 取浮点列表（DOUBLE_LIST 直接取，其它按单元素处理）。 */
    double[] asDoubleList() {
        if (kind == Kind.DOUBLE_LIST && list != null) {
            return list;
        }
        if (kind == Kind.FLOAT) {
            return new double[]{scalar};
        }
        return null;
    }

    /** 常量的语义类型。 */
    Kind kind() {
        return kind;
    }

    /**
     * 从一个 ATen Value 读常量。
     *
     * @param v ATen Value
     * @return 常量；读不到返回 {@link #none()}
     */
    static AtenConst read(Value v) {
        if (v == null || v.isNull()) {
            return none();
        }
        try {
            JitNode n = v.node();
            if (n == null || n.isNull()) {
                return none();
            }
            if (!n.hasAttributeS("value")) {
                return none();
            }
            org.bytedeco.pytorch.c10.Symbol sym =
                    org.bytedeco.pytorch.c10.Symbol.attr("value");
            org.bytedeco.pytorch.global.torch.JitAttributeKind k = n.kindOfS("value");
            String kindName = k == null ? "" : k.toString();
            switch (kindName) {
                case "t": {
                    Tensor t = n.t(sym);
                    if (t != null && t.defined()) {
                        return ofTensor(t);
                    }
                    return none();
                }
                case "i": {
                    return ofInt(n.i(sym));
                }
                case "f": {
                    return ofFloat(n.f(sym));
                }
                case "is": {
                    org.bytedeco.pytorch.LongVector v2 = n.is(sym);
                    if (v2 == null || v2.isNull()) {
                        return none();
                    }
                    long[] out = new long[(int) v2.size()];
                    for (int i = 0; i < out.length; i++) {
                        out[i] = v2.get(i);
                    }
                    return ofIntList(out);
                }
                case "fs": {
                    org.bytedeco.pytorch.DoubleVector v2 = n.fs(sym);
                    if (v2 == null || v2.isNull()) {
                        return none();
                    }
                    double[] out = new double[(int) v2.size()];
                    for (int i = 0; i < out.length; i++) {
                        out[i] = v2.get(i);
                    }
                    return ofDoubleList(out);
                }
                case "s": {
                    return none();
                }
                case "ival": {
                    return readIValue(n.ival(sym));
                }
                default:
                    return none();
            }
        } catch (Throwable e) {
            return none();
        }
    }

    /**
     * 读 IValue 形态的常量。
     *
     * <p>这一路覆盖了 {@code int[]} / {@code double[]} / {@code bool} /
     * {@code Tensor[]} 等 —— TorchScript 把「列表常量」统一存成 IValue。</p>
     */
    private static AtenConst readIValue(org.bytedeco.pytorch.IValue iv) {
        if (iv == null || iv.isNull()) {
            return none();
        }
        try {
            if (iv.isInt()) {
                return ofInt(iv.toInt());
            }
            if (iv.isDouble()) {
                return ofFloat(iv.toDouble());
            }
            if (iv.isBool()) {
                return ofBool(iv.toBool());
            }
            if (iv.isIntList()) {
                org.bytedeco.pytorch.LongVector v = iv.toIntVector();
                if (v != null && !v.isNull()) {
                    long[] out = new long[(int) v.size()];
                    for (int i = 0; i < out.length; i++) {
                        out[i] = v.get(i);
                    }
                    return ofIntList(out);
                }
                return none();
            }
            if (iv.isDoubleList()) {
                org.bytedeco.pytorch.DoubleVector v = iv.toDoubleVector();
                if (v != null && !v.isNull()) {
                    double[] out = new double[(int) v.size()];
                    for (int i = 0; i < out.length; i++) {
                        out[i] = v.get(i);
                    }
                    return ofDoubleList(out);
                }
                return none();
            }
            if (iv.isTensor()) {
                Tensor t = iv.toTensor();
                if (t != null && t.defined()) {
                    return ofTensor(t);
                }
                return none();
            }
        } catch (Throwable e) {
            return none();
        }
        return none();
    }

    /**
     * 从一个 ATen 节点的某个输入读常量。
     *
     * @param node       ATen 节点
     * @param inputIndex 输入下标
     * @return 常量；读不到返回 {@link #none()}
     */
    static AtenConst readInput(JitNode node, int inputIndex) {
        try {
            ValueArrayRef ins = node.inputs();
            if (inputIndex >= ins.size()) {
                return none();
            }
            return read(ins.get(inputIndex));
        } catch (Throwable e) {
            return none();
        }
    }
}
