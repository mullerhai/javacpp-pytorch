package org.bytedeco.pytorch.recommend;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.onnx.AttributeProto;
import org.bytedeco.onnx.GraphProto;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;
import org.bytedeco.onnx.TensorProto;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * ONNX 导出图修补器。
 *
 * <h2>为什么需要这一层</h2>
 *
 * <p>libtorch 自带的 ONNX 导出器（{@code torch::onnx::convert_aten_to_onnx}）
 * 有若干已知缺陷，会产出<b>违反 ONNX 规范</b>或<b>类型自相矛盾</b>的图，
 * 导致 onnxruntime 直接拒绝加载：</p>
 *
 * <table border="1">
 *   <caption>已知缺陷与修复</caption>
 *   <tr><th>缺陷</th><th>症状</th><th>修复</th></tr>
 *   <tr>
 *     <td>Conv 的 {@code pads} 属性只写 2 个元素</td>
 *     <td>{@code Attribute pads has incorrect size}</td>
 *     <td>补成 4 元素 {@code [b1,b2,e1,e2]}</td>
 *   </tr>
 * </table>
 *
 * <p>由于这些缺陷都发生在「图已经生成之后」，在 Java 侧用 ONNX protobuf
 * 直接改写模型文件是唯一可靠的修法。</p>
 */
public final class OnnxGraphFixer {

    private OnnxGraphFixer() { }

    /**
     * 读取 ONNX 模型文件、应用全部已知修补、再写回。
     *
     * @param onnxFile ONNX 模型文件
     * @throws IOException 读写失败
     */
    public static void fix(File onnxFile) throws IOException {
        if (onnxFile == null || !onnxFile.isFile()) return;
        try {
            Loader.load(org.bytedeco.onnx.presets.onnx.class);
        } catch (Throwable ignored) {
            // onnx preset 加载失败时跳过修补（不阻断主流程）
            return;
        }

        byte[] raw = Files.readAllBytes(onnxFile.toPath());
        ModelProto model = new ModelProto();
        try {
            model.ParseFromString(new BytePointer(raw));
        } catch (Throwable t) {
            return;
        }
        if (!model.has_graph()) return;

        int patched = patchGraph(model.mutable_graph());
        if (patched == 0) return;

        try {
            BytePointer out = model.SerializeAsString();
            byte[] bytes = new byte[(int) out.capacity()];
            out.get(bytes);
            Files.write(onnxFile.toPath(), bytes);
            System.out.println("[ONNX 修补] " + onnxFile.getName() + " 修正 " + patched + " 处");
        } catch (Throwable t) {
            // 修补失败保留原文件，避免把模型弄坏
            System.out.println("[ONNX 修补] " + onnxFile.getName() + " 失败: " + t.getMessage());
        }
    }

    /** 对图做修补，返回修正处数。 */
    static int patchGraph(GraphProto graph) {
        int n = 0;
        n += fixSpatialAttrs(graph);
        n += fixCastToInt64(graph);
        return n;
    }

    /**
     * 修正卷积 / 池化类算子的空间属性长度。
     *
     * <p>ONNX 规范要求：</p>
     * <ul>
     *   <li>{@code kernel_shape} / {@code strides} / {@code dilations}：长度 = 空间维数</li>
     *   <li>{@code pads}：长度 = 2 * 空间维数（顺序 {@code [b1,b2,e1,e2]}）</li>
     * </ul>
     *
     * <p>libtorch 的导出器把这些属性照搬 PyTorch 的 2 元素写法，
     * 导致 onnxruntime 加载时报
     * {@code Attribute pads has incorrect size} /
     * {@code Attribute dilations has incorrect size}。</p>
     */
    static int fixSpatialAttrs(GraphProto graph) {
        int fixed = 0;
        for (int i = 0; i < graph.node_size(); i++) {
            NodeProto node = graph.mutable_node(i);
            String op = node.op_type().getString();
            if (!"Conv".equals(op) && !"ConvTranspose".equals(op)
                    && !"MaxPool".equals(op) && !"AveragePool".equals(op)) {
                continue;
            }
            int spatial = spatialRank(graph, node);
            if (spatial <= 0) continue;

            for (int a = 0; a < node.attribute_size(); a++) {
                AttributeProto attr = node.mutable_attribute(a);
                String name = attr.name().getString();
                int factor = spatialFactor(op, name);
                if (factor == 0) continue;
                int want = spatial * factor;
                int have = attr.ints_size();
                if (have == want) continue;

                long[] old = new long[have];
                for (int k = 0; k < have; k++) old[k] = attr.ints(k);

                long[] fixedVals = new long[want];
                if (have == 0) {
                    // 缺省值：pads/dilations = 0，strides = 1
                    long defv = ("strides".equals(name)) ? 1L : 0L;
                    java.util.Arrays.fill(fixedVals, defv);
                } else if (have == spatial) {
                    // PyTorch 顺序 [b1, e1, b2, e2] -> ONNX 顺序 [b1, b2, e1, e2]
                    for (int k = 0; k < spatial; k++) {
                        fixedVals[k * 2] = old[k];
                        fixedVals[k * 2 + 1] = old[k];
                    }
                } else {
                    // 长度对不上：保留原有值并补齐
                    System.arraycopy(old, 0, fixedVals, 0, Math.min(old.length, want));
                }
                attr.clear_ints();
                for (long v : fixedVals) attr.add_ints(v);
                fixed++;
            }
        }
        return fixed;
    }

    /** 属性长度相对空间维数的倍数；0 表示该属性无需处理。 */
    static int spatialFactor(String op, String attrName) {
        if ("pads".equals(attrName)) return 2;
        if ("kernel_shape".equals(attrName)) return 1;
        if ("strides".equals(attrName)) return 1;
        if ("dilations".equals(attrName)) return 1;
        if ("output_padding".equals(attrName)) return 1;
        return 0;
    }

    /**
     * 推断 Conv / 池化节点的空间维数。
     *
     * <p>优先用 {@code kernel_shape} 的长度；拿不到时用 {@code pads} 现有长度
     * 的一半；再拿不到就用输入张量的 rank - 2。</p>
     */
    static int spatialRank(GraphProto graph, NodeProto node) {
        for (int a = 0; a < node.attribute_size(); a++) {
            AttributeProto attr = node.mutable_attribute(a);
            String name = attr.name().getString();
            if ("kernel_shape".equals(name)) {
                int n = attr.ints_size();
                if (n > 0) return n;
            }
        }
        for (int a = 0; a < node.attribute_size(); a++) {
            AttributeProto attr = node.mutable_attribute(a);
            if ("pads".equals(attr.name().getString())) {
                int n = attr.ints_size();
                if (n == 4) return 2;
                if (n == 6) return 3;
                if (n == 2) return 1;
            }
        }
        for (int a = 0; a < node.attribute_size(); a++) {
            AttributeProto attr = node.mutable_attribute(a);
            if ("dilations".equals(attr.name().getString())) {
                int n = attr.ints_size();
                if (n == 2) return 2;
                if (n == 3) return 3;
            }
        }
        return 0;
    }

    /**
     * 移除「类型不匹配」的 Cast 节点。
     *
     * <p>libtorch 导出器在处理 {@code aten::eq} / {@code aten::ge} 等
     * 比较算子时，会强行在一侧插入 {@code Cast(to=INT32)}，而另一侧仍是
     * float，产出 {@code Equal(int32, float)} 这种 ONNX 规范不允许的节点，
     * onnxruntime 加载时报
     * {@code Type Error: Type parameter (T) of Optype (Equal) ... inconsistent type}。</p>
     *
     * <p>修复思路：对比较类算子，如果两个输入中一个是 Cast(INT32) 节点
     * 的输出、另一个是 float 张量，就把这个 Cast 去掉（直接连原张量）。
     * 由于比较算子的语义在 float 上与 int32 上对 0/1 值一致，结果不变。</p>
     */
    static int fixCastToInt64(GraphProto graph) {
        int fixed = 0;
        for (int i = 0; i < graph.node_size(); i++) {
            NodeProto node = graph.mutable_node(i);
            String op = node.op_type().getString();
            if (!"Equal".equals(op) && !"Greater".equals(op) && !"Less".equals(op)
                    && !"GreaterOrEqual".equals(op) && !"LessOrEqual".equals(op)) {
                continue;
            }
            if (node.input_size() < 2) continue;

            // 判断两侧是否「整型 / 非整型」不一致。
            // libtorch 导出器在比较 float 张量时会把其中一侧 Cast 成 INT32，
            // 另一侧却保持 float，产出 Equal(int32, float) 这种规范不允许的节点；
            // 而且这个 Cast 是「截断取整」，会改变比较语义（数值也对不上）。
            boolean intSide0 = isIntTyped(graph, node.input(0).getString());
            boolean intSide1 = isIntTyped(graph, node.input(1).getString());
            if (intSide0 == intSide1) {
                // 两侧类型一致（都是 int 或都是 float），无需处理
                continue;
            }
            // 找出被强行转成整型的那一侧，绕过它的 Cast，让两侧都用 float
            int castIdx = intSide0 ? 0 : 1;
            NodeProto producer = producerOf(graph, node.input(castIdx).getString());
            if (producer == null || !"Cast".equals(producer.op_type().getString())) continue;
            if (producer.input_size() == 0) continue;
            node.set_input(castIdx, producer.input(0).getString());
            fixed++;
        }
        return fixed;
    }

    /**
     * 判断某个张量的类型是否为整型。
     *
     * <p>判定依据：产出该张量的节点若是 {@code Constant}（整型常量）
     * 或 {@code Cast}（目标为 INT32 / INT64），则认为它是整型。</p>
     */
    static boolean isIntTyped(GraphProto graph, String tensorName) {
        if (tensorName == null || tensorName.isEmpty()) return false;
        NodeProto producer = producerOf(graph, tensorName);
        if (producer == null) return false;
        String op = producer.op_type().getString();
        if ("Constant".equals(op)) {
            for (int a = 0; a < producer.attribute_size(); a++) {
                AttributeProto attr = producer.mutable_attribute(a);
                if (!"value".equals(attr.name().getString())) continue;
                TensorProto tp = attr.t();
                if (tp == null) return false;
                int dt = tp.data_type();
                // 6 = INT32, 7 = INT64
                return dt == 6 || dt == 7;
            }
            return false;
        }
        if ("Cast".equals(op)) {
            for (int a = 0; a < producer.attribute_size(); a++) {
                AttributeProto attr = producer.mutable_attribute(a);
                if ("to".equals(attr.name().getString())) {
                    long to = attr.i();
                    return to == 6 || to == 7;
                }
            }
        }
        return false;
    }

    /** 找出产出指定张量名的节点。 */
    static NodeProto producerOf(GraphProto graph, String tensorName) {
        if (tensorName == null || tensorName.isEmpty()) return null;
        for (int i = 0; i < graph.node_size(); i++) {
            NodeProto node = graph.node(i);
            for (int o = 0; o < node.output_size(); o++) {
                if (tensorName.equals(node.output(o).getString())) {
                    return node;
                }
            }
        }
        return null;
    }
}
