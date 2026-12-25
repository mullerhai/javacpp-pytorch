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
import org.bytedeco.pytorch.autograd.*;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.onnx.schema.ONNXOpSchema;

import java.util.ArrayList;
import java.util.List;

/**
 * ATen 节点的<b>语义展开</b>：把一个 ATen 节点翻译成一到多个 ONNX 节点。
 *
 * <h2>为什么不能「一个 ATen 算子对应一个 ONNX 算子」</h2>
 *
 * <p>ATen 与 ONNX 的算子不是一一对应的。差异有三类：</p>
 * <ol>
 *   <li><b>参数位置不同</b>：ATen 把 {@code dim} / {@code axes} / {@code alpha}
 *       作为<b>位置参数</b>（第 2、3 个输入），ONNX 早期把它们当<b>属性</b>，
 *       opset 13 之后又改回<b>输入</b>（{@code axes} 是一个 int64 张量）。</li>
 *   <li><b>参数被拆成多个输入</b>：ONNX 的 {@code Slice} 要
 *       {@code (data, starts, ends, axes, steps)} 五个输入，
 *       ATen 的 {@code slice} 只有 {@code (self, dim, start, end, step)} 五个，
 *       但语义对应关系要重新拼。</li>
 *   <li><b>语义不同</b>：{@code aten::squeeze} 是「<b>如果</b>该维是 1
 *       才降维」，ONNX 的 {@code Squeeze} 是「<b>无条件</b>降维」，
 *       遇到尺寸不为 1 的维直接报错。</li>
 * </ol>
 *
 * <p>本类把上述差异集中在一处，每种差异一个方法，
 * 语义与 C++ 的 {@code onnx_aten_converter.h} 保持一致。</p>
 *
 * <h2>与 {@link Translator} 的关系</h2>
 *
 * <p>{@link Translator} 负责「图的遍历、拓扑序、命名、protobuf 编码」，
 * 本类负责「单个 ATen 节点该翻译成什么」。</p>
 *
 * @see Translator
 * @see AtenConst
 */
final class AtenExpander {

    private final Translator t;

    AtenExpander(Translator t) {
        this.t = t;
    }

    // =================================================================
    // 主入口
    // =================================================================

    /**
     * 展开一个 ATen 节点。
     *
     * @param node   ATen 节点
     * @param atenOp ATen 算子名（不含 {@code aten::} 前缀）
     * @param schema 目标 ONNX 算子的 schema（用于查属性名与输入个数）
     * @return 是否成功展开
     */
    boolean expand(JitNode node, String atenOp, ONNXOpSchema schema) {
        switch (atenOp) {
            // ---- 需要多个输入才能表达语义的算子 --------------------------
            case "sum":
            case "mean":
            case "prod":
            case "amax":
            case "amin":
                return expandReduction(node, atenOp, schema);
            case "softmax":
            case "log_softmax":
                return expandSoftmax(node, atenOp, schema);
            case "squeeze":
            case "unsqueeze":
                return expandSqueezeUnsqueeze(node, atenOp, schema);
            case "reshape":
            case "view":
            case "flatten":
                return expandReshape(node, atenOp, schema);
            case "cat":
            case "concat":
                return expandConcat(node, atenOp, schema);
            case "transpose":
            case "permute":
                return expandTranspose(node, atenOp, schema);
            case "clamp":
            case "clamp_min":
            case "clamp_max":
                return expandClamp(node, atenOp, schema);
            case "embedding":
                return expandEmbedding(node, schema);
            case "to":
            case "to_copy":
            case "_to_copy":
                return expandCast(node, schema);
            case "slice":
            case "narrow":
                return expandSlice(node, atenOp, schema);
            case "select":
                return expandSelect(node, schema);
            case "index":
                return expandIndex(node, schema);
            case "dropout":
                return expandDropout(node, schema);
            case "zeros":
            case "ones":
            case "full":
            case "empty":
            case "new_zeros":
            case "new_empty":
            case "new_ones":
            case "new_full":
            case "zeros_like":
            case "ones_like":
            case "full_like":
                return expandConstantOfShape(node, atenOp, schema);
            case "gru":
            case "lstm":
            case "rnn":
                return expandRnn(node, atenOp, schema);
            case "pow":
                return expandPow(node, schema);
            case "expand":
            case "expand_copy":
                return expandExpand(node, schema);
            case "arange":
                return expandArange(node, schema);
            default:
                return false;
        }
    }

    // =================================================================
    // Arange：start / limit / delta
    // =================================================================

    /**
     * {@code aten::arange} → ONNX {@code Range}。
     *
     * <p><b>★ 为什么必须展开 ★</b>：ONNX 的 {@code Range(start, limit, delta)}
     * 要求三个输入都是<b>标量</b>（0 维，shape 为空）——
     * ONNX Runtime 的形状推断报：</p>
     *
     * <pre>
     * Node (Range_5198) Op (Range) [ShapeInferenceError]
     * Input to 'Range' op should be scalars (Tensor with only one element and shape empty)
     * </pre>
     *
     * <p>而翻译器的通用常量通路（{@code writeScalarConstant}）写出来的是
     * <b>shape=[1]</b> 的张量 —— 对 {@code Clip} / {@code Pow} 这类算子
     * 没问题，但对 {@code Range} 会被拒。</p>
     *
     * <p>所以这里专门读出 start / limit / delta 三个整数值，
     * 用 {@link Translator#makeInt64Scalar} 造出 <b>0-D</b> 的 int64 常量。</p>
     *
     * <p>ATen 的 arange 有 1~3 个位置参数：
     * {@code arange(end)} / {@code arange(start, end)} /
     * {@code arange(start, end, step)}。缺省 start=0、step=1。</p>
     */
    private boolean expandArange(JitNode node, ONNXOpSchema schema) {
        long[] args = new long[]{0, 0, 1};
        boolean[] present = new boolean[]{false, false, false};
        // ATen: arange(start, end, step) —— 位置参数从 0 开始
        // 注意：有的图是 arange(end) 单参数形式（start 隐含 0）。
        int nArgs = (int) t.numInputs(node);
        if (nArgs >= 1) {
            AtenConst c0 = AtenConst.readInput(node, 0);
            if (c0.isPresent() && c0.isScalarLike()) {
                // 区分 arange(end) 与 arange(start, end)：
                // 只有 1 个参数时它是 end。
                if (nArgs == 1) {
                    args[1] = c0.asLong();
                    present[1] = true;
                } else {
                    args[0] = c0.asLong();
                    present[0] = true;
                }
            }
        }
        if (nArgs >= 2) {
            AtenConst c1 = AtenConst.readInput(node, 1);
            if (c1.isPresent() && c1.isScalarLike()) {
                args[1] = c1.asLong();
                present[1] = true;
            }
        }
        if (nArgs >= 3) {
            AtenConst c2 = AtenConst.readInput(node, 2);
            if (c2.isPresent() && c2.isScalarLike()) {
                args[2] = c2.asLong();
                present[2] = true;
            }
        }
        // start 和 end 必须都拿到，否则退回默认翻译（会失败但保留告警）
        if (!present[1]) {
            return false;
        }
        if (!present[0]) {
            args[0] = 0;
        }
        List<String> ins = new ArrayList<>();
        ins.add(t.makeInt64Scalar(args[0]));
        ins.add(t.makeInt64Scalar(args[1]));
        ins.add(t.makeInt64Scalar(args[2]));
        // ONNX 的 Range 输出恒为 int64，而 ATen 的 arange 输出类型
        // 取决于参数（默认是 float32）。类型不一致时 ORT 报：
        //   Type (tensor(float16)) of output arg (out_0_5198) of node
        //   (Range_5198) does not match expected type (tensor(int64))
        //
        // 所以在后面补一个 Cast，把 int64 转回 **ATen 原本的输出类型**。
        //
        // ★ 注意：不能套用导出目标的 dtype ★
        // arange 的输出类型是模型自己定的（Qwen3 的位置编码里就是
        // fp32），不是「权重目标 dtype」。强行转成 fp16 会与
        // value_info 声明的类型不符，ORT 又报：
        //   Type (tensor(float)) of output arg (out_0_5205) of node
        //   (Cast_5205) does not match expected type (tensor(float16))
        //
        // 混合精度由 Translator.unifyInputTypes 在下游统一处理
        // （PyTorch eager 也是这么做的：fp16 遇 fp32 提升到 fp32）。
        int outType = t.elemTypeOfNodeOutput(node, 0);
        boolean needsCast = outType != org.bytedeco.onnx.TensorProto.INT64;
        if (needsCast) {
            String rangeOut = t.emitTemp("Range", ins, new ArrayList<byte[]>());
            if (rangeOut == null) {
                return false;
            }
            List<byte[]> attrs = new ArrayList<>();
            attrs.add(ONNXProtoEncoder.encodeIntAttribute("to", outType));
            List<String> castIns = new ArrayList<>();
            castIns.add(rangeOut);
            return t.emitSimple("Cast", node, castIns, attrs);
        }
        return t.emitSimple("Range", node, ins, new ArrayList<byte[]>());
    }

    // =================================================================
    // Expand：把张量广播到目标形状
    // =================================================================

    /**
     * {@code aten::expand} → ONNX {@code Expand}。
     *
     * <p><b>★ 为什么必须展开 ★</b><br>
     * ATen：{@code expand(self, size[], implicit=False)} —— 目标形状是
     * <b>int 列表</b>（来自 {@code prim::ListConstruct}）。<br>
     * ONNX：{@code Expand(input, shape)} —— {@code shape} 是<b>张量</b>输入。
     *
     * <p>如果不展开：{@code prim::ListConstruct} 被翻译器跳过（ONNX 里
     * 多输出算子不需要拆包），于是 {@code Expand} 的第 2 个输入找不到来源
     * → 占位成 {@code unk_1} → ONNX Runtime 报
     * {@code Node input 'unk_1' is not a graph input...}。</p>
     *
     * <p>展开方式：把 int 列表物化成 INT64 张量常量，接给 ONNX Expand。</p>
     */
    private boolean expandExpand(JitNode node, ONNXOpSchema schema) {
        String inName = t.nameOfInput(node, 0);
        if (inName == null) {
            return false;
        }
        long[] size = t.readIntList(node, 1);
        if (size == null || size.length == 0) {
            return false;
        }
        String shapeName = t.makeInt64Tensor(size);
        if (shapeName == null) {
            return false;
        }
        List<String> ins = new ArrayList<>();
        ins.add(inName);
        ins.add(shapeName);
        return t.emitSimple("Expand", node, ins, new ArrayList<byte[]>());
    }

    /**
     * 展开「需要分解成多个标准 ONNX 算子」的 ATen 节点。
     *
     * <p><b>★ 必须在 schema 查询之前调用 ★</b><br>
     * 这类 ATen 算子在 ONNX 标准算子集（{@code ai.onnx}）里<b>没有</b>
     * 对应算子，所以查 schema 必然失败。它们必须先被分解成真正存在的
     * 标准算子（Sqrt / Reciprocal / Sigmoid / Mul / ...）。</p>
     *
     * <p>目前覆盖：</p>
     * <table border="1">
     *   <caption>分解式展开</caption>
     *   <tr><th>ATen</th><th>ONNX 分解</th></tr>
     *   <tr><td>{@code rsqrt}</td><td>{@code Reciprocal(Sqrt(x))}</td></tr>
     *   <tr><td>{@code silu}</td><td>{@code x * Sigmoid(x)}</td></tr>
     * </table>
     *
     * @return 是否成功展开（不是这类算子时返回 false）
     */
    boolean expandDecomposed(JitNode node, String atenOp) {
        switch (atenOp) {
            case "rsqrt":
                return expandRsqrt(node);
            case "silu":
            case "silu_":
                return expandSilu(node);
            default:
                return false;
        }
    }

    // =================================================================
    // Rsqrt：1 / sqrt(x)
    // =================================================================

    /**
     * {@code aten::rsqrt} → ONNX。
     *
     * <p><b>★ 为什么必须展开 ★</b>：ONNX 标准算子集（{@code ai.onnx}）
     * <b>没有</b> {@code Rsqrt} 算子 —— 它只有 {@code Sqrt}。
     * 直接映射到 "Rsqrt" 会导致：
     * <pre>
     * ONNX 算子 Rsqrt 在 opset 18 下无官方形态，跳过
     * 算子 Mul 的输入 #1 没有来源，已占位
     * </pre>
     * 最后 ONNX Runtime 报
     * {@code Invalid model. Node input 'unk_1' is not a graph input...}。</p>
     *
     * <p>展开成 {@code Reciprocal(Sqrt(x))} —— 两个算子都是标准算子。</p>
     */
    private boolean expandRsqrt(JitNode node) {
        String xName = t.nameOfInput(node, 0);
        if (xName == null) {
            return false;
        }
        List<String> ins = new ArrayList<>();
        ins.add(xName);
        String sqrtOut = t.emitTemp("Sqrt", ins, new ArrayList<byte[]>());
        if (sqrtOut == null) {
            return false;
        }
        List<String> ins2 = new ArrayList<>();
        ins2.add(sqrtOut);
        String recipOut = t.emitTemp("Reciprocal", ins2, new ArrayList<byte[]>());
        if (recipOut == null) {
            return false;
        }
        return t.emitAs("Identity", node, recipOut, new ArrayList<byte[]>());
    }

    // =================================================================
    // Silu：x * sigmoid(x)
    // =================================================================

    /**
     * {@code aten::silu} → ONNX。
     *
     * <p><b>★ 为什么必须展开 ★</b>：ONNX 标准算子集<b>没有</b>
     * {@code Silu}（它是 opset 20+ 的 {@code com.microsoft} 扩展算子，
     * 不是 {@code ai.onnx}）。映射到 "Silu" 会让节点被跳过，
     * 下游 {@code Mul} 拿不到输入 → {@code unk_1}。</p>
     *
     * <p>展开成 {@code x * Sigmoid(x)} —— 与 PyTorch 的
     * {@code silu(x) = x * sigmoid(x)} 完全等价。</p>
     */
    private boolean expandSilu(JitNode node) {
        String xName = t.nameOfInput(node, 0);
        if (xName == null) {
            return false;
        }
        List<String> ins = new ArrayList<>();
        ins.add(xName);
        String sigmoidOut = t.emitTemp("Sigmoid", ins, new ArrayList<byte[]>());
        if (sigmoidOut == null) {
            return false;
        }
        List<String> mulIns = new ArrayList<>();
        mulIns.add(xName);
        mulIns.add(sigmoidOut);
        String mulOut = t.emitTemp("Mul", mulIns, new ArrayList<byte[]>());
        if (mulOut == null) {
            return false;
        }
        return t.emitAs("Identity", node, mulOut, new ArrayList<byte[]>());
    }

    // =================================================================
    // 归约：sum / mean / prod / amax / amin
    // =================================================================

    /**
     * 归约算子。
     *
     * <p>ATen：{@code sum(self, dim[], keepdim)} —— dim 是 int 列表，
     * keepdim 是 bool，<b>都是位置参数</b>。</p>
     *
     * <p>ONNX（opset 13+）：{@code ReduceSum(data, axes)} ——
     * axes 是 <b>int64 张量输入</b>，keepdim 是<b>属性</b>。</p>
     *
     * <p>所以要：把 ATen 的 dim 列表物化成 int64 张量当作 axes 输入，
     * 把 keepdim 搬成属性。</p>
     */
    private boolean expandReduction(JitNode node, String atenOp,
                                    ONNXOpSchema schema) {
        String onnxOp = reductionOpOf(atenOp);
        if (onnxOp == null) {
            return false;
        }
        String dataName = t.nameOfInput(node, 0);
        if (dataName == null) {
            return false;
        }

        // ---- axes：ATen 的 dim（int 列表）→ int64 张量 -------------------
        //
        // ★ dim 是 **ListConstruct**（int[]），不是标量常量 ★
        //
        // 只用 AtenConst.readInput 读会拿到 none()（ListConstruct 不是常量），
        // 于是 axes 变成 null → ONNX ReduceSum 不给 axes = 归约**所有**维，
        // 输出变成 0-D 标量，下游 Unsqueeze 的 axis 越界
        // （"Unexpected axis value: 1. Expected range [-1, 1)"）。
        long[] axes = t.readIntList(node, 1);
        if (axes == null) {
            AtenConst dimConst = AtenConst.readInput(node, 1);
            if (dimConst.isPresent()) {
                axes = dimConst.asIntList();
                if (axes == null && dimConst.isScalarLike()) {
                    axes = new long[]{dimConst.asLong()};
                }
            }
        }
        // ATen 的 dim 为空列表 = 全部维度（等价于 ONNX 不给 axes）。
        if (axes != null && axes.length == 0) {
            axes = null;
        }

        // ---- keepdim：位置参数 → 属性 ----------------------------------
        boolean keepdim = true;
        AtenConst keepConst = AtenConst.readInput(node, 2);
        if (keepConst.isPresent() && keepConst.isScalarLike()) {
            keepdim = keepConst.asDouble() != 0;
        } else if (AtenConst.readInput(node, 3).isPresent()) {
            // 有些重载把 dtype 放在 keepdim 之后
            AtenConst k2 = AtenConst.readInput(node, 3);
            if (k2.isScalarLike() && (k2.kind == AtenConst.Kind.BOOL)) {
                keepdim = k2.asDouble() != 0;
            }
        }

        List<String> ins = new ArrayList<>();
        ins.add(dataName);
        if (axes != null && schema.getMaxInputs() >= 2) {
            ins.add(t.makeInt64Tensor(axes));
        }

        List<byte[]> attrs = new ArrayList<>();
        if (schema.hasAttribute("keepdims")) {
            attrs.add(ONNXProtoEncoder.encodeIntAttribute("keepdims", keepdim ? 1 : 0));
        }
        // noop_with_empty_axes：axes 为空时的行为。
        //   0 = 归约所有维（ONNX 默认语义）
        //   1 = 不归约（原样输出）
        if (axes == null && schema.hasAttribute("noop_with_empty_axes")) {
            attrs.add(ONNXProtoEncoder.encodeIntAttribute("noop_with_empty_axes", 0));
        }

        return t.emitSimple(onnxOp, node, ins, attrs);
    }

    /** ATen 归约算子 → ONNX 算子名。 */
    private static String reductionOpOf(String atenOp) {
        switch (atenOp) {
            case "sum":    return "ReduceSum";
            case "mean":   return "ReduceMean";
            case "prod":   return "ReduceProd";
            case "amax":   return "ReduceMax";
            case "amin":   return "ReduceMin";
            default:       return null;
        }
    }

    // =================================================================
    // Softmax
    // =================================================================

    /**
     * softmax / log_softmax。
     *
     * <p>ATen：{@code softmax(self, dim, dtype)} —— dim 是 int 位置参数。</p>
     * <p>ONNX：{@code Softmax(input)} + {@code axis} 属性。</p>
     */
    private boolean expandSoftmax(JitNode node, String atenOp,
                                  ONNXOpSchema schema) {
        String dataName = t.nameOfInput(node, 0);
        if (dataName == null) {
            return false;
        }
        int axis = -1;
        AtenConst dimConst = AtenConst.readInput(node, 1);
        if (dimConst.isPresent() && dimConst.isScalarLike()) {
            axis = (int) dimConst.asLong();
        }
        List<byte[]> attrs = new ArrayList<>();
        if (schema.hasAttribute("axis")) {
            attrs.add(ONNXProtoEncoder.encodeIntAttribute("axis", axis));
        }
        String onnxOp = atenOp.equals("softmax") ? "Softmax" : "LogSoftmax";
        return t.emitSimple(onnxOp, node, java.util.Collections.singletonList(dataName), attrs);
    }

    // =================================================================
    // Squeeze / Unsqueeze
    // =================================================================

    /**
     * squeeze / unsqueeze。
     *
     * <p>ATen：{@code squeeze(self, dim)} —— dim 是 int 位置参数（可为负）。</p>
     * <p>ONNX（opset 13+）：{@code Squeeze(data, axes)} / {@code Unsqueeze(data, axes)}
     * —— axes 是 int64 张量输入。</p>
     *
     * <p><b>负数维</b>：ATen 允许 {@code dim = -1}，ONNX 不接受负数 axes。
     * 需要按输入的 rank 归一化。</p>
     *
     * <h3>★ ATen squeeze 与 ONNX Squeeze 语义不同 ★</h3>
     *
     * <p>ATen 的 {@code squeeze(x, dim)} 是<b>条件降维</b>：
     * 只有该维尺寸<b>正好是 1</b> 才降维，否则<b>原样返回</b>。</p>
     *
     * <p>而 ONNX 的 {@code Squeeze} 是<b>无条件降维</b>：
     * axes 指向的维尺寸不是 1 时，ONNX Runtime 直接拒绝加载模型：</p>
     *
     * <pre>
     * Node (Squeeze_82) Op (Squeeze) [ShapeInferenceError]
     *     Dimension of input 1 must be 1 instead of 8
     * </pre>
     *
     * <p>traced 图里这种「no-op squeeze」非常常见
     * （例如 {@code x.squeeze(1)} 而 x 的第 1 维是 8）。</p>
     *
     * <p>处理方式（与 C++ 通路 {@code onnx_aten_converter.h} 一致）：</p>
     * <ul>
     *   <li>逐维判断：尺寸 == 1 → 要降维；尺寸 != 1 → 要保留；</li>
     *   <li>全部要降 → {@code Squeeze(axes)}；</li>
     *   <li>全部要保留 → {@code Identity}（输出与输入同形）；</li>
     *   <li>部分要降 → 逐维 {@code Squeeze}（一次一维，避免某维尺寸不为 1
     *       直接失败），再用 {@code Unsqueeze} 把保留的维补回原位。</li>
     * </ul>
     */
    private boolean expandSqueezeUnsqueeze(JitNode node, String atenOp,
                                           ONNXOpSchema schema) {
        String dataName = t.nameOfInput(node, 0);
        if (dataName == null) {
            return false;
        }
        boolean unsqueeze = atenOp.equals("unsqueeze");

        long[] axes = null;
        AtenConst dimConst = AtenConst.readInput(node, 1);
        if (dimConst.isPresent()) {
            axes = dimConst.asIntList();
            if (axes == null && dimConst.isScalarLike()) {
                axes = new long[]{dimConst.asLong()};
            }
        }
        // unsqueeze 没有 dim 时，ONNX 要求必须有 axes（opset 13+）。
        if (axes == null) {
            if (unsqueeze) {
                // 没有 dim 信息 → 无法翻译
                t.warn("aten::unsqueeze 缺少 dim，无法翻译");
                return false;
            }
            // squeeze 不给 dim = 压缩所有尺寸为 1 的维。
            // ONNX Squeeze 的 axes 为空就是「压缩所有 1 维」，
            // 但 ONNX 要求 axes 输入存在与否视版本而定。
            if (schema.getMaxInputs() >= 2) {
                // 用空张量表示「全部」
                return t.emitSimple("Squeeze", node,
                        java.util.Arrays.asList(dataName, t.makeInt64Tensor(new long[0])),
                        new ArrayList<byte[]>());
            }
            return t.emitSimple("Squeeze", node,
                    java.util.Collections.singletonList(dataName), new ArrayList<byte[]>());
        }

        // ---- 负数维归一化 ----------------------------------------------
        long[] sizes = t.sizesOfInput(node, 0);
        int rank = t.rankOfInput(node, 0);
        long[] norm = new long[axes.length];
        int outRank = unsqueeze ? rank + 1 : rank;
        for (int i = 0; i < axes.length; i++) {
            long a = axes[i];
            if (a < 0) {
                a += outRank;
            }
            norm[i] = a;
        }

        // ---- unsqueeze：一定是加维，直接发 ----------------------------
        if (unsqueeze) {
            List<String> ins = new ArrayList<>();
            ins.add(dataName);
            if (schema.getMaxInputs() >= 2) {
                ins.add(t.makeInt64Tensor(norm));
            }
            return t.emitSimple("Unsqueeze", node, ins, new ArrayList<byte[]>());
        }

        // ---- squeeze：条件降维 ----------------------------------------
        // 读不到具体尺寸（动态形状）时退回「直接 Squeeze」——
        // 此时无法判断哪些维尺寸为 1，只能按 ONNX 语义硬降。
        if (sizes == null || rank <= 0) {
            List<String> ins = new ArrayList<>();
            ins.add(dataName);
            if (schema.getMaxInputs() >= 2) {
                ins.add(t.makeInt64Tensor(norm));
            }
            return t.emitSimple("Squeeze", node, ins, new ArrayList<byte[]>());
        }

        // 区分「要降的维」和「要保留的维」。
        java.util.List<Long> toSqueeze = new ArrayList<>();
        java.util.List<Long> toKeep = new ArrayList<>();
        for (long a : norm) {
            if (a < 0 || a >= sizes.length) {
                // 越界 → 保留（ATen 会忽略非法 dim）
                continue;
            }
            if (sizes[(int) a] == 1L) {
                toSqueeze.add(a);
            } else {
                toKeep.add(a);
            }
        }
        // axes 为空时（aten::squeeze(x)）= 压缩所有尺寸为 1 的维。
        if (norm.length == 0) {
            toSqueeze.clear();
            toKeep.clear();
            for (int i = 0; i < sizes.length; i++) {
                if (sizes[i] == 1L) {
                    toSqueeze.add((long) i);
                }
            }
        }

        // 没有任何维被压缩 → 输出与输入同形 → Identity
        if (toSqueeze.isEmpty()) {
            return t.emitSimple("Identity", node,
                    java.util.Collections.singletonList(dataName), new ArrayList<byte[]>());
        }

        // 逐维降维：一次只降一维，避免一次传多个 axes 时
        // 某个维尺寸不为 1 直接失败。
        String cur = dataName;
        for (Long a : toSqueeze) {
            String sq = t.emitTemp("Squeeze",
                    java.util.Arrays.asList(cur, t.makeInt64Tensor(new long[]{a})),
                    new ArrayList<byte[]>());
            if (sq == null) {
                return false;
            }
            cur = sq;
        }
        // 补回被「保留」的维（它们的实际尺寸不是 1，ATen 没有降它们）。
        // 降维后位置前移 —— 插入位置按「插入后的最终位置」计算。
        if (!toKeep.isEmpty()) {
            java.util.List<Long> sortedKeep = new ArrayList<>(toKeep);
            java.util.Collections.sort(sortedKeep);
            long[] restoreAxes = new long[sortedKeep.size()];
            long added = 0;
            for (int i = 0; i < sortedKeep.size(); i++) {
                restoreAxes[i] = sortedKeep.get(i) + added;
                added++;
            }
            String us = t.emitTemp("Unsqueeze",
                    java.util.Arrays.asList(cur, t.makeInt64Tensor(restoreAxes)),
                    new ArrayList<byte[]>());
            if (us == null) {
                return false;
            }
            cur = us;
        }
        // 把最终结果挂到 ATen 节点的输出上
        return t.emitAs("Identity", node, cur, new ArrayList<byte[]>());
    }

    // =================================================================
    // Reshape / view / flatten
    // =================================================================

    /**
     * reshape / view / flatten。
     *
     * <p>ATen：{@code reshape(self, shape)} —— shape 是 {@code int[]}，
     * 在图里表现为 {@code prim::ListConstruct} 的输出。</p>
     *
     * <p>ONNX：{@code Reshape(data, shape)} —— shape 是 int64 张量输入。</p>
     *
     * <p><b>关键</b>：ATen 的 shape 是「列表」，不是张量。必须把
     * ListConstruct 的每个元素（都是 int 常量）收集起来，
     * 拼成一个 int64 张量当 shape 输入。</p>
     */
    private boolean expandReshape(JitNode node, String atenOp,
                                  ONNXOpSchema schema) {
        String dataName = t.nameOfInput(node, 0);
        if (dataName == null) {
            return false;
        }
        long[] shape = t.readIntList(node, 1);
        if (shape == null) {
            // 有可能 shape 就在第 1 个输入里（已经是张量）
            AtenConst c = AtenConst.readInput(node, 1);
            if (c.kind == AtenConst.Kind.TENSOR && c.tensor != null) {
                shape = t.intListFromTensor(c.tensor);
            }
        }
        if (shape == null) {
            t.warn("aten::" + atenOp + " 的 shape 不是常量列表，无法翻译");
            return false;
        }
        // ★ 把 shape 里的 -1 换成具体值 ★
        //
        // ONNX 的 Reshape 支持 -1（推断维），但 ONNX Runtime 的**形状推断**
        // 在上游维数是动态的时候无法解析 -1，会把结果维留成 1 或未知，
        // 下游 Concat 就报：
        //   "Can't merge shape info. Both inferred and declared dimension
        //    have values but they differ. Inferred=1 Declared=4"
        //
        // traced 图里的尺寸都是具体的（trace 时 batch 是定值），
        // 所以这里直接按输入的具体尺寸把 -1 算出来，写成确定值。
        shape = resolveMinusOne(shape, t.sizesOfInput(node, 0));
        List<String> ins = new ArrayList<>();
        ins.add(dataName);
        ins.add(t.makeInt64Tensor(shape));
        return t.emitSimple("Reshape", node, ins, new ArrayList<byte[]>());
    }

    /**
     * 把 Reshape / view 的 shape 里的 {@code -1} 解析成具体值。
     *
     * <p>ONNX 的 Reshape 支持 {@code -1}（推断维），但 ONNX Runtime 的
     * <b>形状推断</b>在输入维数是动态的时候无法解析它，会把结果维
     * 留成 1 或未知，下游 Concat 就会报：</p>
     *
     * <pre>
     * Can't merge shape info. Both inferred and declared dimension have
     * values but they differ. Inferred=1 Declared=4
     * </pre>
     *
     * <p>traced 图里的尺寸都是具体的（trace 时 batch 是定值），
     * 所以这里按输入的具体尺寸把 {@code -1} 算出来，写成确定值。</p>
     *
     * @param shape    原始 shape（可能含 -1）
     * @param inSizes  输入的具体尺寸；取不到时原样返回
     * @return 解析后的 shape
     */
    private static long[] resolveMinusOne(long[] shape, long[] inSizes) {
        if (shape == null || inSizes == null) {
            return shape;
        }
        int minusAt = -1;
        long known = 1;
        for (int i = 0; i < shape.length; i++) {
            if (shape[i] < 0) {
                if (minusAt >= 0) {
                    return shape;   // 多个 -1，交给 ORT 处理
                }
                minusAt = i;
            } else {
                known *= shape[i];
            }
        }
        if (minusAt < 0) {
            return shape;
        }
        long total = 1;
        for (long d : inSizes) {
            total *= d;
        }
        if (known <= 0 || total % known != 0) {
            return shape;   // 推不出来，原样返回
        }
        long[] out = shape.clone();
        out[minusAt] = total / known;
        return out;
    }

    // =================================================================
    // Concat
    // =================================================================

    /**
     * cat / concat。
     *
     * <p>ATen：{@code cat(tensors[], dim)} —— 第 1 个输入是
     * {@code prim::ListConstruct}（张量列表），第 2 个输入是 int dim。</p>
     *
     * <p>ONNX：{@code Concat(inputs..., axis=attr)}。</p>
     *
     * <p>所以要把 ListConstruct 拆开，把每个张量作为独立的 ONNX 输入。</p>
     */
    private boolean expandConcat(JitNode node, String atenOp,
                                 ONNXOpSchema schema) {
        List<String> tensors = t.readTensorList(node, 0);
        if (tensors == null || tensors.isEmpty()) {
            t.warn("aten::" + atenOp + " 的输入列表无法解析");
            return false;
        }
        int axis = 0;
        AtenConst dimConst = AtenConst.readInput(node, 1);
        if (dimConst.isPresent() && dimConst.isScalarLike()) {
            axis = (int) dimConst.asLong();
        }
        List<byte[]> attrs = new ArrayList<>();
        if (schema.hasAttribute("axis")) {
            attrs.add(ONNXProtoEncoder.encodeIntAttribute("axis", axis));
        }
        return t.emitSimple("Concat", node, tensors, attrs);
    }

    // =================================================================
    // Transpose / permute
    // =================================================================

    /**
     * transpose / permute。
     *
     * <p>ATen：{@code transpose(self, dim0, dim1)} —— 两个 int 位置参数；
     * {@code permute(self, dims[])} —— 一个 int 列表。</p>
     *
     * <p>ONNX：{@code Transpose(data)} + {@code perm} 属性。</p>
     */
    private boolean expandTranspose(JitNode node, String atenOp,
                                    ONNXOpSchema schema) {
        String dataName = t.nameOfInput(node, 0);
        if (dataName == null) {
            return false;
        }
        long[] perm = null;
        if (atenOp.equals("permute")) {
            perm = t.readIntList(node, 1);
        } else {
            // transpose(self, dim0, dim1)
            long d0 = 0;
            long d1 = 1;
            AtenConst c0 = AtenConst.readInput(node, 1);
            AtenConst c1 = AtenConst.readInput(node, 2);
            if (c0.isPresent() && c0.isScalarLike()) {
                d0 = c0.asLong();
            }
            if (c1.isPresent() && c1.isScalarLike()) {
                d1 = c1.asLong();
            }
            int rank = Math.max(t.rankOfInput(node, 0), 2);
            if (d0 < 0) {
                d0 += rank;
            }
            if (d1 < 0) {
                d1 += rank;
            }
            perm = new long[rank];
            for (int i = 0; i < rank; i++) {
                perm[i] = i;
            }
            if (d0 < rank && d1 < rank) {
                perm[(int) d0] = d1;
                perm[(int) d1] = d0;
            }
        }
        if (perm == null) {
            return false;
        }
        List<byte[]> attrs = new ArrayList<>();
        if (schema.hasAttribute("perm")) {
            attrs.add(ONNXProtoEncoder.encodeIntsAttribute("perm", perm));
        }
        return t.emitSimple("Transpose", node,
                java.util.Collections.singletonList(dataName), attrs);
    }

    // =================================================================
    // Clip
    // =================================================================

    /**
     * clamp / clamp_min / clamp_max。
     *
     * <p>ATen：{@code clamp(self, min, max)} —— min/max 是标量位置参数。</p>
     *
     * <p>ONNX（opset 13+）：{@code Clip(input, min, max)} ——
     * min/max 是<b>同类型张量输入</b>（不是属性）。</p>
     *
     * <p><b>类型必须与输入一致</b>：ONNX 要求 Clip 的三个输入同类型，
     * 否则报 "Type parameter (T) of Optype (Clip) bound to different types"。</p>
     */
    private boolean expandClamp(JitNode node, String atenOp,
                                ONNXOpSchema schema) {
        String dataName = t.nameOfInput(node, 0);
        if (dataName == null) {
            return false;
        }
        int dataType = t.elemTypeOfInput(node, 0);

        List<String> ins = new ArrayList<>();
        ins.add(dataName);

        AtenConst minC = AtenConst.readInput(node, 1);
        AtenConst maxC = AtenConst.readInput(node, 2);
        boolean hasMin = minC.isPresent() && minC.kind != AtenConst.Kind.NONE;
        boolean hasMax = maxC.isPresent() && maxC.kind != AtenConst.Kind.NONE;
        if (atenOp.equals("clamp_min")) {
            hasMax = false;
        }
        if (atenOp.equals("clamp_max")) {
            hasMin = false;
            maxC = minC;
            minC = AtenConst.none();
        }

        if (hasMin) {
            ins.add(t.makeScalarTensor(minC.asDouble(), dataType));
        }
        if (hasMax) {
            ins.add(t.makeScalarTensor(maxC.asDouble(), dataType));
        }
        return t.emitSimple("Clip", node, ins, new ArrayList<byte[]>());
    }

    // =================================================================
    // Embedding
    // =================================================================

    /**
     * embedding。
     *
     * <p>ATen：{@code embedding(weight, indices, padding_idx, scale_grad_by_freq, sparse)}</p>
     *
     * <p>ONNX：{@code Gather(data, indices)} + {@code axis} 属性（默认 0）。</p>
     *
     * <p>ATen 的 weight 就是 ONNX 的 data（axis=0 查表），语义一致。</p>
     */
    private boolean expandEmbedding(JitNode node, ONNXOpSchema schema) {
        String weightName = t.nameOfInput(node, 0);
        String idxName = t.nameOfInput(node, 1);
        if (weightName == null || idxName == null) {
            return false;
        }
        List<byte[]> attrs = new ArrayList<>();
        if (schema.hasAttribute("axis")) {
            attrs.add(ONNXProtoEncoder.encodeIntAttribute("axis", 0));
        }
        return t.emitSimple("Gather", node,
                java.util.Arrays.asList(weightName, idxName), attrs);
    }

    // =================================================================
    // Cast（aten::to）
    // =================================================================

    /**
     * to / to_copy / _to_copy。
     *
     * <p>ATen 的 dtype 是<b>位置参数</b>，而且落在哪个位置取决于命中哪个重载
     * （{@code to.dtype} / {@code to.device} / {@code to.other}）。
     * 所以要在第 1..3 个输入里找「第一个合法的 ScalarType 整数常量」。</p>
     *
     * <p>ONNX：{@code Cast(input)} + {@code to} 属性（ONNX 的 elem_type 编号）。</p>
     *
     * <p><b>dtype 编号换算</b>：ATen 的 {@code at::ScalarType} 与 ONNX 的
     * {@code TensorProto.DataType} 编号<b>不一样</b>：
     * ATen 的 kByte=0, kChar=1, kShort=2, kInt=3, kLong=4, kHalf=5, kFloat=6,
     * kDouble=7, kComplexDouble=8, kComplexFloat=9, kBool=10, kQInt8=11 …</p>
     */
    private boolean expandCast(JitNode node, ONNXOpSchema schema) {
        String dataName = t.nameOfInput(node, 0);
        if (dataName == null) {
            return false;
        }
        // 找目标 dtype：第 1..3 个输入里第一个合法的 ScalarType 整数常量
        int atenDtype = -1;
        for (int i = 1; i <= 3 && i < node.inputs().size(); i++) {
            AtenConst c = AtenConst.readInput(node, i);
            if (c.kind != AtenConst.Kind.INT) {
                continue;
            }
            long v = c.asLong();
            // at::ScalarType 合法范围 0..17
            if (v < 0 || v > 17) {
                continue;
            }
            atenDtype = (int) v;
            break;
        }
        if (atenDtype < 0) {
            // 没有显式 dtype → 原样返回（Identity）
            return t.emitSimple("Identity", node,
                    java.util.Collections.singletonList(dataName), new ArrayList<byte[]>());
        }
        // ★ 显式 cast 保持原本的 dtype ★
        //
        // 模型里显式转 fp32 的地方（比如 RMSNorm 内部用 fp32 算方差）
        // 必须保持 fp32 —— fp16 的上限是 65504，方差在 fp16 下
        // 很容易溢出成 Inf。
        int onnxDtype = t.keepExplicitCast(atenScalarTypeToOnnx(atenDtype));
        List<byte[]> attrs = new ArrayList<>();
        if (schema.hasAttribute("to")) {
            attrs.add(ONNXProtoEncoder.encodeIntAttribute("to", onnxDtype));
        }
        return t.emitSimple("Cast", node,
                java.util.Collections.singletonList(dataName), attrs);
    }

    /**
     * ATen {@code at::ScalarType} → ONNX {@code TensorProto.DataType}。
     *
     * <p>两套编号完全不同，必须查表：</p>
     * <table border="1">
     *   <tr><th>ATen</th><th>值</th><th>ONNX</th><th>值</th></tr>
     *   <tr><td>kByte</td><td>0</td><td>UINT8</td><td>2</td></tr>
     *   <tr><td>kChar</td><td>1</td><td>INT8</td><td>3</td></tr>
     *   <tr><td>kShort</td><td>2</td><td>INT16</td><td>5</td></tr>
     *   <tr><td>kInt</td><td>3</td><td>INT32</td><td>6</td></tr>
     *   <tr><td>kLong</td><td>4</td><td>INT64</td><td>7</td></tr>
     *   <tr><td>kHalf</td><td>5</td><td>FLOAT16</td><td>10</td></tr>
     *   <tr><td>kFloat</td><td>6</td><td>FLOAT</td><td>1</td></tr>
     *   <tr><td>kDouble</td><td>7</td><td>DOUBLE</td><td>11</td></tr>
     *   <tr><td>kBool</td><td>10</td><td>BOOL</td><td>9</td></tr>
     *   <tr><td>kBFloat16</td><td>15</td><td>BFLOAT16</td><td>16</td></tr>
     * </table>
     */
    static int atenScalarTypeToOnnx(int atenDtype) {
        switch (atenDtype) {
            case 0:  return org.bytedeco.onnx.TensorProto.UINT8;
            case 1:  return org.bytedeco.onnx.TensorProto.INT8;
            case 2:  return org.bytedeco.onnx.TensorProto.INT16;
            case 3:  return org.bytedeco.onnx.TensorProto.INT32;
            case 4:  return org.bytedeco.onnx.TensorProto.INT64;
            case 5:  return org.bytedeco.onnx.TensorProto.FLOAT16;
            case 6:  return org.bytedeco.onnx.TensorProto.FLOAT;
            case 7:  return org.bytedeco.onnx.TensorProto.DOUBLE;
            case 10: return org.bytedeco.onnx.TensorProto.BOOL;
            case 15: return org.bytedeco.onnx.TensorProto.BFLOAT16;
            // ---- FP8（c10::ScalarType 的值 23 / 24 / 25 / 26）----
            case 23: return org.bytedeco.onnx.TensorProto.FLOAT8E5M2;
            case 24: return org.bytedeco.onnx.TensorProto.FLOAT8E4M3FN;
            case 25: return org.bytedeco.onnx.TensorProto.FLOAT8E5M2FNUZ;
            case 26: return org.bytedeco.onnx.TensorProto.FLOAT8E4M3FNUZ;
            default: return org.bytedeco.onnx.TensorProto.FLOAT;
        }
    }

    // =================================================================
    // Slice / narrow
    // =================================================================

    /**
     * slice / narrow。
     *
     * <p>ONNX（opset 13+）：{@code Slice(data, starts, ends, axes, steps)}
     * —— 四个 int64 张量输入 + 一个 int64 张量 steps。</p>
     *
     * <p>ATen {@code narrow(self, dim, start, length)}：
     * end = start + length。</p>
     *
     * <p>ATen {@code slice(self, dim, start, end, step)}。</p>
     */
    private boolean expandSlice(JitNode node, String atenOp,
                                ONNXOpSchema schema) {
        String dataName = t.nameOfInput(node, 0);
        if (dataName == null) {
            return false;
        }
        long dim = 0;
        long start = 0;
        long end = 0;
        long step = 1;
        boolean hasStart = false;
        boolean hasEnd = false;

        if (atenOp.equals("narrow")) {
            // narrow(self, dim, start, length)
            AtenConst d = AtenConst.readInput(node, 1);
            AtenConst s = AtenConst.readInput(node, 2);
            AtenConst l = AtenConst.readInput(node, 3);
            if (!d.isPresent() || !s.isPresent() || !l.isPresent()) {
                return false;
            }
            dim = d.asLong();
            start = s.asLong();
            long len = l.asLong();
            end = start + len;
            hasStart = hasEnd = true;
        } else {
            // slice(self, dim, start, end, step)
            AtenConst d = AtenConst.readInput(node, 1);
            AtenConst s = AtenConst.readInput(node, 2);
            AtenConst e = AtenConst.readInput(node, 3);
            AtenConst st = AtenConst.readInput(node, 4);
            if (!d.isPresent()) {
                return false;
            }
            dim = d.asLong();
            if (s.isPresent()) {
                start = s.asLong();
                hasStart = true;
            }
            if (e.isPresent()) {
                end = e.asLong();
                hasEnd = true;
            }
            if (st.isPresent() && st.isScalarLike()) {
                step = st.asLong();
            }
        }
        if (!hasStart && !hasEnd) {
            return false;
        }
        if (!hasStart) {
            start = Long.MIN_VALUE / 2;
        }
        if (!hasEnd) {
            end = Long.MAX_VALUE / 2;
        }
        // 负数维归一化
        int rank = Math.max(t.rankOfInput(node, 0), 1);
        if (dim < 0) {
            dim += rank;
        }
        if (dim < 0) {
            return false;
        }
        List<String> ins = new ArrayList<>();
        ins.add(dataName);
        ins.add(t.makeInt64Tensor(new long[]{start}));
        ins.add(t.makeInt64Tensor(new long[]{end}));
        if (schema.getMaxInputs() >= 4) {
            ins.add(t.makeInt64Tensor(new long[]{dim}));
        }
        if (schema.getMaxInputs() >= 5) {
            ins.add(t.makeInt64Tensor(new long[]{step}));
        }
        return t.emitSimple("Slice", node, ins, new ArrayList<byte[]>());
    }

    // =================================================================
    // dropout
    // =================================================================

    /**
     * {@code aten::dropout(input, p, train)}。
     *
     * <p>ONNX 没有 dropout 算子。</p>
     *
     * <ul>
     *   <li>{@code train = false}（eval 模式）→ {@code Identity}
     *       —— dropout 不生效，数值完全一致；</li>
     *   <li>{@code train = true} → 无法用确定性图表达，
     *       按 C++ 通路的做法直接报错。</li>
     * </ul>
     */
    private boolean expandDropout(JitNode node, ONNXOpSchema schema) {
        String dataName = t.nameOfInput(node, 0);
        if (dataName == null) {
            return false;
        }
        AtenConst train = AtenConst.readInput(node, 2);
        if (train.isPresent() && train.isScalarLike() && train.asDouble() != 0) {
            t.warn("aten::dropout 处于训练模式，无法导出为确定性 ONNX 图");
            return false;
        }
        return t.emitSimple("Identity", node,
                java.util.Collections.singletonList(dataName), new ArrayList<byte[]>());
    }

    // =================================================================
    // select / index
    // =================================================================

    /**
     * {@code aten::select(self, dim, index)}。
     *
     * <p>ATen 的 select <b>会降维</b>（去掉被选中的那一维）。</p>
     *
     * <p>而 ONNX 的 {@code Gather}：用 <b>1-D 索引</b>时<b>不降维</b>，
     * 用 <b>0-D 标量索引</b>时才自动降维。</p>
     *
     * <p>所以这里必须用 <b>0-D 标量索引</b>，<b>不能</b>再补 Squeeze：</p>
     * <ul>
     *   <li>1-D 索引 + Squeeze：若该维尺寸不是 1，ORT 报
     *       {@code Dimension of input 2 must be 1 instead of 8}；</li>
     *   <li>0-D 标量索引：输出 rank 自动少 1，与 aten::select 一致。</li>
     * </ul>
     *
     * <p>另外 ONNX 的 Gather 的 {@code axis} 是<b>属性</b>，
     * 不是第 3 个输入 —— 塞成输入会报
     * {@code has input size 3 not in range [min=2, max=2]}。</p>
     */
    private boolean expandSelect(JitNode node, ONNXOpSchema schema) {
        String dataName = t.nameOfInput(node, 0);
        if (dataName == null) {
            return false;
        }
        AtenConst d = AtenConst.readInput(node, 1);
        AtenConst idx = AtenConst.readInput(node, 2);
        if (!d.isPresent() || !idx.isPresent() || !idx.isScalarLike()) {
            return false;
        }
        long dim = d.asLong();
        int rank = Math.max(t.rankOfInput(node, 0), 1);
        if (dim < 0) {
            dim += rank;
        }
        List<byte[]> attrs = new ArrayList<>();
        if (schema.hasAttribute("axis")) {
            attrs.add(ONNXProtoEncoder.encodeIntAttribute("axis", (int) dim));
        }
        // 0-D 标量索引 → Gather 输出自动降维
        return t.emitSimple("Gather", node,
                java.util.Arrays.asList(dataName,
                        t.makeInt64Scalar(idx.asLong())),
                attrs);
    }

    /**
     * {@code aten::index(self, indices)} —— 高级索引。
     *
     * <p>ATen 的 index 结果与 self <b>同 rank</b>，语义上不等价于 select。</p>
     *
     * <p>ONNX 没有直接对应的算子，这里用 {@code GatherND} 近似
     * （索引指向最后一维时 GatherND 与 index 等价）。</p>
     *
     * <p><b>indices 是 Tensor[]（列表）</b>，在 traced 图里表现为
     * {@code prim::ListConstruct} 的输出 —— 必须从 ListConstruct 的
     * 元素里取，而不是从节点输入直接取。</p>
     */
    private boolean expandIndex(JitNode node, ONNXOpSchema schema) {
        String dataName = t.nameOfInput(node, 0);
        if (dataName == null) {
            return false;
        }
        // indices 是 ListConstruct → 取它的元素
        java.util.List<String> idxNames = t.readTensorList(node, 1);
        if (idxNames == null || idxNames.isEmpty()) {
            // 取不到就退化成 Identity（保持形状，至少不崩）
            return t.emitSimple("Identity", node,
                    java.util.Collections.singletonList(dataName),
                    new ArrayList<byte[]>());
        }
        if (idxNames.size() == 1) {
            // 单个索引 → GatherND 需要 indices 是 [rank, k] 的二维张量。
            // 这里用 Gather（1-D 索引）会改变 rank，所以改用 Unsqueeze
            // 把索引升到二维后再 GatherND。
            String idxName = t.emitTemp("Unsqueeze",
                    java.util.Arrays.asList(idxNames.get(0),
                            t.makeInt64Tensor(new long[]{1})),
                    new ArrayList<byte[]>());
            if (idxName == null) {
                return false;
            }
            return t.emitSimple("GatherND", node,
                    java.util.Arrays.asList(dataName, idxName),
                    new ArrayList<byte[]>());
        }
        // 多个索引 → 拼成二维张量 [k, len]
        java.util.List<String> rows = new ArrayList<>();
        for (String n : idxNames) {
            String c = t.emitTemp("Cast", java.util.Collections.singletonList(n),
                    java.util.Collections.singletonList(
                            ONNXProtoEncoder.encodeIntAttribute("to",
                                    org.bytedeco.onnx.TensorProto.INT64)));
            if (c == null) {
                return false;
            }
            // 每个索引升成 [1, len]
            String u = t.emitTemp("Unsqueeze",
                    java.util.Arrays.asList(c, t.makeInt64Tensor(new long[]{0})),
                    new ArrayList<byte[]>());
            if (u == null) {
                return false;
            }
            rows.add(u);
        }
        String idx2d = t.emitTemp("Concat", new ArrayList<String>(rows),
                java.util.Collections.singletonList(
                        ONNXProtoEncoder.encodeIntAttribute("axis", 0)));
        if (idx2d == null) {
            return false;
        }
        return t.emitSimple("GatherND", node,
                java.util.Arrays.asList(dataName, idx2d),
                new ArrayList<byte[]>());
    }

    // =================================================================
    // ConstantOfShape
    // =================================================================

    /**
     * zeros / ones / full / empty。
     *
     * <p>ATen：{@code zeros(size[], ...)} —— 第 1 个输入是 ListConstruct。</p>
     *
     * <p>ONNX：{@code ConstantOfShape(input)} + {@code value} 属性
     * （一个 1 元素张量，指定填充值）。</p>
     */
    private boolean expandConstantOfShape(JitNode node, String atenOp,
                                          ONNXOpSchema schema) {
        // ★★ *_like 变体的第 1 个输入是「被参照的张量」，不是 size 列表 ★★
        //
        // aten::zeros_like(x) / ones_like(x) / full_like(x, v) ——
        // 形状来自 x，填充值来自第 2 个参数。
        boolean isLike = atenOp.endsWith("_like");
        long[] size;
        if (isLike) {
            size = t.shapeOfInput(node, 0);
            if (size == null || size.length == 0) {
                t.addWarning("常量算子 " + atenOp + " 读不到参照张量的形状");
                return false;
            }
        } else {
            size = t.readIntList(node, 0);
            if (size == null) {
                t.addWarning("常量算子 " + atenOp + " 读不到 size 列表");
                return false;
            }
        }
        // 填充值
        int elemType = org.bytedeco.onnx.TensorProto.FLOAT;
        double fill = 0;
        if (atenOp.equals("ones") || atenOp.equals("new_ones")
                || atenOp.equals("ones_like")) {
            fill = 1;
        } else if (atenOp.equals("full") || atenOp.equals("new_full")
                || atenOp.equals("full_like")) {
            AtenConst c = AtenConst.readInput(node, 1);
            if (c.isPresent()) {
                fill = c.asDouble();
            }
        }
        // dtype 参数的位置（zeros(size, dtype) / full(size, v, dtype)）
        int dtypeArgIdx = (atenOp.equals("full") || atenOp.equals("new_full")) ? 2 : 1;
        AtenConst dt = AtenConst.readInput(node, dtypeArgIdx);
        if (dt.kind == AtenConst.Kind.INT) {
            elemType = atenScalarTypeToOnnx((int) dt.asLong());
        }
        // ★ 输出类型必须跟 ATen 节点的输出一致 ★
        //
        // ONNX 的 ConstantOfShape（opset ≤ 18）的输出**恒为** tensor(float)，
        // 不看 value 属性的 dtype。
        //
        // 所以：
        //   * ATen 输出是 fp32 → 直接用 ConstantOfShape，不要 Cast；
        //   * ATen 输出是 fp16 → ConstantOfShape(fp32) 再 Cast 到 fp16。
        //
        // 之前踩的坑（两个方向都踩过）：
        //   1) 不 Cast → ORT 报 "Type (tensor(float)) of output arg
        //      (out_0_5427) of node (ConstantOfShape_5427) does not match
        //      expected type (tensor(float16))"；
        //   2) 无脑 Cast 到导出目标 dtype → 但 ATen 输出本来就是 fp32，
        //      Cast 之后变成 fp16，value_info 说 fp32 又对不上：
        //      "Type (tensor(float)) of output arg (out_0_5428) of node
        //      (Cast_5428) does not match expected type (tensor(float16))"。
        int nodeOutType = t.elemTypeOfNodeOutput(node, 0);
        int elemTypeFinal = org.bytedeco.onnx.TensorProto.FLOAT;
        if (nodeOutType != org.bytedeco.onnx.TensorProto.FLOAT
                && org.bytedeco.pytorch.onnx.Translator.isFloatOnnxType(nodeOutType)) {
            elemTypeFinal = nodeOutType;
        }
        List<byte[]> attrs = new ArrayList<>();
        // ★★ ConstantOfShape 在 opset ≤ 18 的输出恒为 tensor(float) ★★
        //
        // ONNX 的 ConstantOfShape 有两个版本：
        //   * ConstantOfShape-9  (opset 9~18)：value 是 **float 属性**，
        //     输出类型**恒为** tensor(float)；
        //   * ConstantOfShape-19 (opset 19+) ：value 是 **tensor 属性**，
        //     输出类型由 value 的 dtype 决定。
        //
        // 我们用的是 opset 18（对齐 Python torch.onnx.export 的默认值），
        // 所以输出只能是 fp32 —— 哪怕 value 写成 float16，
        // ORT 仍然按 float32 处理：
        //   Type (tensor(float)) of output arg (out_0_5427) of node
        //   (ConstantOfShape_5427) does not match expected type (tensor(float16))
        //
        // 解决办法（与 Python 导出器一致）：先 ConstantOfShape 出 fp32，
        // 再插一个 Cast 转成目标 dtype。
        boolean needsCast = elemTypeFinal != org.bytedeco.onnx.TensorProto.FLOAT;
        int constType = org.bytedeco.onnx.TensorProto.FLOAT;
        byte[] tensor = ONNXProtoEncoder.encodeTensor("value", constType,
                new long[]{1}, t.scalarBytes(fill, constType));
        attrs.add(ONNXProtoEncoder.encodeTensorAttribute("value", tensor));

        List<String> ins = new ArrayList<>();
        ins.add(t.makeInt64Tensor(size));
        if (!needsCast) {
            return t.emitSimple("ConstantOfShape", node, ins, attrs);
        }
        // ConstantOfShape → fp32，再 Cast → 目标 dtype
        String cosOut = t.emitTemp("ConstantOfShape", ins, attrs);
        if (cosOut == null) {
            return false;
        }
        List<byte[]> castAttrs = new ArrayList<>();
        castAttrs.add(ONNXProtoEncoder.encodeIntAttribute("to", elemTypeFinal));
        List<String> castIns = new ArrayList<>();
        castIns.add(cosOut);
        return t.emitSimple("Cast", node, castIns, castAttrs);
    }

    // =================================================================
    // Pow
    // =================================================================

    /**
     * pow。
     *
     * <p>ATen：{@code pow(self, exponent)} —— exponent 是标量位置参数
     * （int 或 float）。</p>
     *
     * <p>ONNX：{@code Pow(X, Y)} —— Y 是<b>张量</b>输入。</p>
     *
     * <p>所以要把标量指数物化成同类型张量。</p>
     */
    private boolean expandPow(JitNode node, ONNXOpSchema schema) {
        String baseName = t.nameOfInput(node, 0);
        if (baseName == null) {
            return false;
        }
        AtenConst exp = AtenConst.readInput(node, 1);
        if (!exp.isPresent() || !exp.isScalarLike()) {
            return false;
        }
        int dataType = t.elemTypeOfInput(node, 0);
        // 指数是整数时用整数张量，否则用浮点
        int expType = (exp.kind == AtenConst.Kind.INT) ? dataType : dataType;
        List<String> ins = new ArrayList<>();
        ins.add(baseName);
        ins.add(t.makeScalarTensor(exp.asDouble(), expType));
        return t.emitSimple("Pow", node, ins, new ArrayList<byte[]>());
    }

    // =================================================================
    // RNN（GRU / LSTM / RNN）
    // =================================================================

    /**
     * gru / lstm / rnn。
     *
     * <p><b>ONNX 与 ATen 的权重布局完全不同</b>：</p>
     * <pre>
     *   ONNX GRU:  W[num_dir, 3*hidden, input]   R[num_dir, 3*hidden, hidden]
     *              B[num_dir, 6*hidden]
     *   ATen GRU: params = [w_ih[3*hidden, input], w_hh[3*hidden, hidden],
     *                        b_ih[3*hidden], b_hh[3*hidden]]   (每层)
     * </pre>
     *
     * <p><b>门的顺序也不同</b>：</p>
     * <ul>
     *   <li>GRU：ATen 是 {@code [r, z, n]}，ONNX 是 {@code [z, r, n]}</li>
     *   <li>LSTM：ATen 是 {@code [i, f, g, o]}，ONNX 是 {@code [i, o, f, c(=g)]}</li>
     *   <li>RNN：无门</li>
     * </ul>
     *
     * <p>所以要：把 ATen 的扁平 params 列表拆成 w_ih / w_hh / b_ih / b_hh，
     * 按 ONNX 的门顺序重排，再拼成 W / R / B 三个初始化器。</p>
     *
     * <p><b>只支持单层、单向</b>（多层 / 双向会明确报错）。</p>
     */
    private boolean expandRnn(JitNode node, String atenOp,
                              ONNXOpSchema schema) {
        String xName = t.nameOfInput(node, 0);
        if (xName == null) {
            return false;
        }
        // params 是 ListConstruct
        List<String> params = t.readTensorList(node, 2);
        if (params == null || params.size() < 2) {
            t.warn("aten::" + atenOp + " 的 params 列表无法解析");
            return false;
        }
        boolean hasBiases = true;
        long numLayers = 1;
        AtenConst hb = AtenConst.readInput(node, 3);
        if (hb.isPresent() && hb.isScalarLike()) {
            hasBiases = hb.asDouble() != 0;
        }
        AtenConst nl = AtenConst.readInput(node, 4);
        if (nl.isPresent() && nl.isScalarLike()) {
            numLayers = nl.asLong();
        }
        if (numLayers != 1) {
            t.warn("aten::" + atenOp + " 只支持单层（当前 " + numLayers + " 层）");
            return false;
        }
        int perLayer = hasBiases ? 4 : 2;
        if (params.size() < perLayer) {
            t.warn("aten::" + atenOp + " 的 params 数量不足");
            return false;
        }

        // 找到 w_ih / w_hh：params 里前两个是 w_ih、w_hh
        String wIhName = params.get(0);
        String wHhName = params.get(1);
        Tensor wIh = t.tensorOfInitializer(wIhName);
        Tensor wHh = t.tensorOfInitializer(wHhName);
        if (wIh == null || wHh == null) {
            t.warn("aten::" + atenOp + " 的 w_ih / w_hh 读不到");
            return false;
        }
        long[] wIhShape = wIh.shape();
        if (wIhShape.length != 2) {
            t.warn("aten::" + atenOp + " 的 w_ih 不是 2 维");
            return false;
        }
        int gates = atenOp.equals("lstm") ? 4 : (atenOp.equals("gru") ? 3 : 1);
        // ★ w_ih 的形状是 [gates*hidden, input]，
        //   所以 hidden = gates*hidden / gates —— 不能直接用 w_ihShape[0]！
        //
        // 用错的话 hidden_size 属性会变成 gates*hidden（例如 GRU 的 3*8=24），
        // ORT 推出来的 Y_h 是 [num_dir, batch, 24]，与实际 [1,4,8] 不符，
        // 下游 Concat 报 "Inferred=3 Declared=4"。
        int hidden = (int) (wIhShape[0] / gates);
        if (hidden <= 0) {
            t.warn("aten::" + atenOp + " 的 w_ih 尺寸异常: " + wIhShape[0]);
            return false;
        }

        // ---- 门重排 --------------------------------------------------
        long[] gatePerm;
        if (atenOp.equals("lstm")) {
            gatePerm = new long[]{0, 3, 1, 2};   // [i,f,g,o] -> [i,o,f,g]
        } else if (atenOp.equals("gru")) {
            gatePerm = new long[]{1, 0, 2};      // [r,z,n] -> [z,r,n]
        } else {
            gatePerm = new long[]{0};
        }

        // w_ih: [gates*hidden, input] -> W: [1, gates*hidden, input]
        //
        // ★ ONNX 的 W / R 必须是 **3 维** [num_directions, gates*hidden, input] ★
        //   （ORT 的 ValidateCommonRnnInputs 会检查 W_shape.NumDimensions() != 3）
        Tensor w = permuteGates(wIh, gatePerm, hidden).unsqueeze(0);
        // w_hh: [gates*hidden, hidden] -> R: [1, gates*hidden, hidden]
        Tensor r = permuteGates(wHh, gatePerm, hidden).unsqueeze(0);

        // ---- 输入布局：ATen [batch, seq, input] → ONNX [seq, batch, input] ----
        //
        // ★ batch_first=true 时 ATen 是 [batch, seq, input]，
        //   而 ONNX 的 X 是 [seq, batch, input] —— 必须 Transpose(perm=[1,0,2])，
        //   否则 ORT 报 "First input tensor must have rank 3"（维度对不上）。
        boolean batchFirst = false;
        AtenConst bf = AtenConst.readInput(node, 8);
        if (bf.isPresent() && bf.isScalarLike()) {
            batchFirst = bf.asDouble() != 0;
        }
        String xIn = xName;
        long[] xShape = t.sizesOfInput(node, 0);
        if (batchFirst) {
            String tr = t.emitTemp("Transpose",
                    java.util.Collections.singletonList(xName),
                    java.util.Collections.singletonList(
                            ONNXProtoEncoder.encodeIntsAttribute("perm",
                                    new long[]{1, 0, 2})));
            if (tr == null) {
                return false;
            }
            xIn = tr;
            // ★ 合成节点的形状也要声明，否则 ORT 推不出下游维度，
            //   报 "First input tensor must have rank 3"。
            long[] trShape = Translator.permutedShape(xShape, new long[]{1, 0, 2});
            if (trShape != null) {
                t.recordTempShape(tr, trShape,
                        org.bytedeco.onnx.TensorProto.FLOAT);
            }
        }

        // ---- sequence_lens ----------------------------------------------
        //
        // ONNX GRU-14 的 sequence_lens 类型约束是 **T1 = tensor(int32)**
        // （用 int64 ORT 直接拒收整张图：
        //  "Type 'tensor(int64)' of input parameter (243) of operator (GRU) is invalid"）。
        //
        // 另外 ORT 校验：shape 必须是 [batch_size]，且每个值在 [0, seq_length] 内。
        // ATen 的 gru 不支持变长序列（所有样本都是满长），
        // 所以每个样本的 sequence_lens 都等于 X 的 seq 维长度。
        String seqLens = t.buildSequenceLens(xIn);

        List<String> ins = new ArrayList<>();
        ins.add(xIn);
        ins.add(t.makeInitializer("rnn_W", w));
        ins.add(t.makeInitializer("rnn_R", r));
        // ---- B（可选）：[num_dir, 2*gates*hidden] ------------------------
        String biasName = null;
        if (hasBiases && params.size() >= 4) {
            Tensor bIh = t.tensorOfInitializer(params.get(2));
            Tensor bHh = t.tensorOfInitializer(params.get(3));
            if (bIh != null && bHh != null) {
                Tensor bg = permuteGates(bIh, gatePerm, hidden);
                Tensor bh = permuteGates(bHh, gatePerm, hidden);
                // B = concat(bg, bh) -> [2*gates*hidden]，再补 num_dir 维
                Tensor bb = concatTensors(java.util.Arrays.asList(bg, bh)).unsqueeze(0);
                biasName = t.makeInitializer("rnn_B", bb);
            }
        }
        // ★ B 的槽位是**位置相关**的：即使没有 B，也必须用空字符串占位，
        //   否则后面的 sequence_lens 会被当成 B。
        //   （ONNX 的可选中间输入用 "" 跳过。）
        if (schema.getMaxInputs() >= 4) {
            ins.add(biasName != null ? biasName : "");
        }
        // sequence_lens 必须在 B 之后、initial_h 之前
        if (seqLens != null && schema.getMaxInputs() >= 5) {
            ins.add(seqLens);
        }
        // ---- initial_h -------------------------------------------------
        //
        // ONNX 的 initial_h 是 [num_dir, batch, hidden]，
        // ATen 的 hx 是 [num_layers*num_dir, batch, hidden] —— 单层单向时一致。
        //
        // 不传 initial_h 的话 ONNX 从全零开始，数值与 PyTorch 差一大截
        // （LSTUR 的 Fusion.INI 路径就是靠 h0 初始化 GRU 的）。
        String hxName = t.nameOfInput(node, 1);
        if (hxName != null && schema.getMaxInputs() >= 6) {
            // LSTM 的 hx 最后一维是 [h | c] 拼在一起的，要劈成两半
            if (atenOp.equals("lstm")) {
                long hidden2 = 2L * hidden;
                String hPart = t.emitTemp("Slice",
                        java.util.Arrays.asList(hxName,
                                t.makeInt64Tensor(new long[]{0}),
                                t.makeInt64Tensor(new long[]{hidden}),
                                t.makeInt64Tensor(new long[]{-1})),
                        new ArrayList<byte[]>());
                String cPart = t.emitTemp("Slice",
                        java.util.Arrays.asList(hxName,
                                t.makeInt64Tensor(new long[]{hidden}),
                                t.makeInt64Tensor(new long[]{hidden2}),
                                t.makeInt64Tensor(new long[]{-1})),
                        new ArrayList<byte[]>());
                if (hPart == null || cPart == null) {
                    return false;
                }
                ins.add(hPart);
                if (schema.getMaxInputs() >= 7) {
                    ins.add(cPart);
                }
            } else {
                ins.add(hxName);
            }
        }

        List<byte[]> attrs = new ArrayList<>();
        if (schema.hasAttribute("hidden_size")) {
            attrs.add(ONNXProtoEncoder.encodeIntAttribute("hidden_size", hidden));
        }
        if (schema.hasAttribute("direction")) {
            attrs.add(ONNXProtoEncoder.encodeStringAttribute("direction", "forward"));
        }
        if (schema.hasAttribute("linear_before_reset") && atenOp.equals("gru")) {
            attrs.add(ONNXProtoEncoder.encodeIntAttribute("linear_before_reset", 1));
        }
        // ATen 的算子名 -> ONNX 的算子名
        String onnxOp;
        if (atenOp.equals("gru")) {
            onnxOp = "GRU";
        } else if (atenOp.equals("lstm")) {
            onnxOp = "LSTM";
        } else if (atenOp.equals("rnn")) {
            onnxOp = "RNN";
        } else {
            return false;
        }

        // ---- 输出：Y（序列）+ Y_h（最终隐状态） --------------------------
        //
        // ATen 的 gru 有 2 个输出：Y[batch, seq, hidden] 与 h_n[num_layers, batch, hidden]。
        // ONNX 的 GRU 有 2 个输出：Y[seq, num_dir, batch, hidden] 与 Y_h[num_dir, batch, hidden]。
        //
        // batch_first=true 时要把 Y 转回 [batch, seq, hidden]。
        // （多层 RNN 是链式的，转置只能在最后一层做 —— 这里只支持单层。）
        ValueArrayRef outs = node.outputs();
        if (outs.size() < 2) {
            // 只有一个输出 —— 用通用的发节点方式
            return t.emitSimple(onnxOp, node, ins, attrs);
        }
        String yName = t.uniqueName("rnn_Y_" + t.getTempCounter());
        String yhName = t.uniqueName("rnn_Yh_" + t.getTempCounter());
        t.emitMultiOutput(onnxOp, node, ins, attrs, yName, yhName);

        // ★★ opset 14 起 RNN 系算子的 Y 输出多了一个「方向维」 ★★
        //
        //   opset ≤ 13 : Y[seq, batch, hidden]                （3 维）
        //   opset ≥ 14 : Y[seq, num_dir, batch, hidden]       （4 维）
        //
        // 我们默认导出 opset 17，所以必须按 4 维处理：
        //   1) Y 的 value_info 要写成 [seq, 1, batch, hidden]
        //   2) 转回 ATen 布局（batch_first）的 perm 是 [2, 0, 1, 3]
        //      （seq,num_dir,batch,hidden -> batch,seq,num_dir,hidden），
        //      再 Squeeze 掉 num_dir 得到 ATen 的 [batch, seq, hidden]
        //
        // 否则下一层 RNN 的输入会是 4 维张量，ORT 直接报
        //   "First input tensor must have rank 3"。
        boolean yIs4d = t.opsetVersion() >= 14;

        long[] xOnnxShape = xShape;
        if (batchFirst && xOnnxShape != null) {
            xOnnxShape = Translator.permutedShape(xOnnxShape, new long[]{1, 0, 2});
        }
        long[] hxShape = t.sizesOfInput(node, 1);
        // X 是 ONNX 布局 [seq, batch, input]
        long batch = (xOnnxShape != null && xOnnxShape.length == 3) ? xOnnxShape[1]
                : (hxShape != null && hxShape.length == 3 ? hxShape[1] : -1L);
        long seq = (xOnnxShape != null && xOnnxShape.length == 3) ? xOnnxShape[0] : -1L;

        // Y 的形状
        long[] yShape = null;
        if (xOnnxShape != null && xOnnxShape.length == 3) {
            yShape = yIs4d
                    ? new long[]{seq, 1L, batch, hidden}
                    : new long[]{seq, batch, hidden};
            t.recordTempShape(yName, yShape, org.bytedeco.onnx.TensorProto.FLOAT);
        }
        if (batch > 0) {
            t.recordTempShape(yhName, new long[]{1L, batch, hidden},
                    org.bytedeco.onnx.TensorProto.FLOAT);
        }

        // Y 转回 ATen 布局
        //
        // ATen 的 Y 是 [batch, seq, hidden]（batch_first=true）或
        //          [seq, batch, hidden]（batch_first=false）
        // ONNX opset≥14 的 Y 是 [seq, num_dir, batch, hidden]
        //
        // 转置只能换维度、不能删维度，所以要多接一个 Squeeze 把
        // num_dir（单向时恒为 1）去掉。
        if (batchFirst) {
            // (seq, num_dir, batch, hidden) -> (batch, seq, num_dir, hidden)
            long[] perm = yIs4d ? new long[]{2, 0, 1, 3} : new long[]{1, 0, 2};
            String tr = t.emitTemp("Transpose",
                    java.util.Collections.singletonList(yName),
                    java.util.Collections.singletonList(
                            ONNXProtoEncoder.encodeIntsAttribute("perm", perm)));
            if (tr == null) {
                return false;
            }
            if (yShape != null) {
                t.recordTempShape(tr, Translator.permutedShape(yShape, perm),
                        org.bytedeco.onnx.TensorProto.FLOAT);
            }
            if (!yIs4d) {
                t.bindNodeOutput(node, 0, tr);
            } else {
                // 再把 num_dir 维去掉：Squeeze(axis=2)
                String sq = t.emitTemp("Squeeze",
                        java.util.Arrays.asList(tr,
                                t.makeInt64Tensor(new long[]{2})),
                        new ArrayList<byte[]>());
                if (sq == null) {
                    return false;
                }
                long[] sqShape = null;
                if (yShape != null) {
                    long[] permuted = Translator.permutedShape(yShape, perm);
                    if (permuted != null && permuted.length == 4) {
                        sqShape = new long[]{permuted[0], permuted[1], permuted[3]};
                    }
                }
                t.recordTempShape(sq, sqShape, org.bytedeco.onnx.TensorProto.FLOAT);
                t.bindNodeOutput(node, 0, sq);
            }
        } else if (yIs4d) {
            // ATen 是 [seq, batch, hidden]，ONNX 是 [seq, num_dir, batch, hidden]
            // -> Squeeze(axis=1) 去掉 num_dir
            String sq = t.emitTemp("Squeeze",
                    java.util.Arrays.asList(yName,
                            t.makeInt64Tensor(new long[]{1})),
                    new ArrayList<byte[]>());
            if (sq == null) {
                return false;
            }
            if (yShape != null && yShape.length == 4) {
                t.recordTempShape(sq, new long[]{yShape[0], yShape[2], yShape[3]},
                        org.bytedeco.onnx.TensorProto.FLOAT);
            }
            t.bindNodeOutput(node, 0, sq);
        } else {
            t.bindNodeOutput(node, 0, yName);
        }
        // Y_h：ONNX 是 [num_dir=1, batch, hidden]，
        // ATen 的 h_n 是 [num_layers=1, batch, hidden] —— 单层时一致。
        t.bindNodeOutput(node, 1, yhName);
        return true;
    }
    /**
     * 按门顺序重排 RNN 权重。
     *
     * <p>ATen 的 {@code w_ih} 布局是 {@code [gate0*hidden, ..., gateN*hidden, input]}，
     * 要重排成 ONNX 的 {@code [g0, g1, ..., gN]} 顺序。</p>
     *
     * <p>用 {@code narrow} + {@code cat} 实现（不手工搬内存）：</p>
     * <pre>
     *   out = cat([ w.narrow(0, perm[0]*h, h), w.narrow(0, perm[1]*h, h), ... ], 0)
     * </pre>
     */
    private Tensor permuteGates(Tensor src, long[] gatePerm, int hidden) {
        long[] shape = src.shape();
        int rows = (int) shape[0];
        java.util.List<org.bytedeco.pytorch.Tensor> parts = new java.util.ArrayList<>();
        for (long g : gatePerm) {
            int start = (int) (g * hidden);
            if (start >= rows) {
                continue;
            }
            int len = Math.min(hidden, rows - start);
            parts.add(src.narrow(0, start, len).contiguous());
        }
        if (parts.isEmpty()) {
            return src;
        }
        if (parts.size() == 1) {
            return parts.get(0);
        }
        return concatTensors(parts);
    }

    /**
     * 沿第 0 维拼接若干张量。
     *
     * <p>{@code torch.cat} 的 JavaCPP 绑定要 {@code TensorVector}，
     * 不能直接传 {@code List<Tensor>}。</p>
     *
     * @param parts 待拼接的张量
     * @return 拼接结果
     */
    private static Tensor concatTensors(List<Tensor> parts) {
        org.bytedeco.pytorch.TensorVector tv =
                new org.bytedeco.pytorch.TensorVector();
        for (Tensor p : parts) {
            tv.push_back(p.contiguous());
        }
        return org.bytedeco.pytorch.global.torch.cat(tv, 0);
    }
}
