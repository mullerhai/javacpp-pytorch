package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.onnx.GraphProto;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;
import org.bytedeco.onnx.TensorProto;
import org.bytedeco.onnx.ValueInfoProto;

/**
 * 诊断工具：把 ONNX 模型文件里的节点/初始化器打印出来。
 *
 * <p>用途：定位 ONNX Runtime 拒绝加载模型的原因
 * （例如 {@code Squeeze} 的 axes 输入类型不对、
 * {@code MatMul} 两输入 rank 不匹配等）。</p>
 */
public final class OnnxModelDump {

    private OnnxModelDump() { }

    private static String str(BytePointer p) {
        return p == null ? "" : p.getString();
    }

    public static void main(String[] args) throws Exception {
        String path = args.length > 0 ? args[0] : "/tmp/onnx_dual/matching_DSSM.java.onnx";
        String only = args.length > 1 ? args[1] : null;

        byte[] bytes = java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(path));
        ModelProto m = new ModelProto();
        if (!m.ParseFromArray(new BytePointer(bytes), bytes.length)) {
            System.out.println("解析失败");
            return;
        }
        GraphProto g = m.graph();
        System.out.println("模型: " + path);
        System.out.println("节点数: " + g.node_size()
                + "  初始化器: " + g.initializer_size()
                + "  图输入: " + g.input_size()
                + "  图输出: " + g.output_size());
        System.out.println();
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto n = g.node(i);
            if (only != null && !str(n.op_type()).equals(only)) {
                continue;
            }
            System.out.println(str(n.op_type()) + " [" + str(n.name()) + "]");
            for (int k = 0; k < n.input_size(); k++) {
                String s = str(n.input(k));
                boolean found = false;
                for (int j = 0; j < g.initializer_size(); j++) {
                    TensorProto tp = g.initializer(j);
                    if (str(tp.name()).equals(s)) {
                        StringBuilder sb = new StringBuilder();
                        for (int d = 0; d < tp.dims_size(); d++) {
                            sb.append(tp.dims(d)).append(' ');
                        }
                        System.out.println("    in[" + k + "] init " + s
                                + " dims=[" + sb.toString().trim() + "]"
                                + " dtype=" + tp.data_type());
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    for (int j = 0; j < g.input_size(); j++) {
                        ValueInfoProto vi = g.input(j);
                        if (str(vi.name()).equals(s)) {
                            System.out.println("    in[" + k + "] graphInput " + s
                                    + " type=" + vi.type().toString().replace("\n", " "));
                            found = true;
                            break;
                        }
                    }
                }
                if (!found) {
                    System.out.println("    in[" + k + "] ?? 未解析 " + s);
                }
            }
            for (int k = 0; k < n.output_size(); k++) {
                System.out.println("    out[" + k + "] " + str(n.output(k)));
            }
        }
    }
}
