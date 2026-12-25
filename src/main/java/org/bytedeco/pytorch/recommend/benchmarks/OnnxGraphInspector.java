package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.onnx.AttributeProto;
import org.bytedeco.onnx.Dimension;
import org.bytedeco.onnx.GraphProto;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;
import org.bytedeco.onnx.TensorProto;

import java.nio.file.Files;
import java.nio.file.Paths;

/**
 * 诊断工具：读取 .onnx 文件并打印节点 / 输入 / 初始化器的元素类型与形状。
 *
 * <p>用途：定位 ONNX 图里 elem_type 或 rank 不匹配的问题
 * （例如 GRU 的 W 必须是 3 维、sequence_lens 必须是 int32）。</p>
 */
public final class OnnxGraphInspector {

    private OnnxGraphInspector() { }

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.onnx.presets.onnx.class);
        String file = args.length > 0 ? args[0] : "/tmp/java_export.onnx";
        byte[] bytes = Files.readAllBytes(Paths.get(file));
        BytePointer buf = new BytePointer(bytes.length);
        buf.put(bytes, 0, bytes.length);

        ModelProto model = new ModelProto();
        model.ParseFromArray(buf, bytes.length);

        GraphProto g = model.graph();
        java.util.Map<String, Integer> initTypes = new java.util.HashMap<>();
        java.util.Map<String, long[]> initShapes = new java.util.HashMap<>();
        java.util.Map<String, String> initVals = new java.util.HashMap<>();
        for (int i = 0; i < g.initializer_size(); i++) {
            TensorProto t = g.initializer(i);
            initTypes.put(t.name().getString(), t.data_type());
            long[] dims = new long[t.dims_size()];
            for (int d = 0; d < dims.length; d++) dims[d] = t.dims(d);
            initShapes.put(t.name().getString(), dims);
            if (t.data_type() == 7) {
                StringBuilder vs = new StringBuilder();
                if (t.int64_data_size() > 0) {
                    for (int d = 0; d < t.int64_data_size(); d++) {
                        if (d > 0) vs.append(",");
                        vs.append(t.int64_data(d));
                    }
                } else {
                    org.bytedeco.javacpp.BytePointer raw = t.raw_data();
                    if (raw != null) {
                        java.nio.ByteBuffer bb = java.nio.ByteBuffer
                                .wrap(raw.getStringBytes()).order(java.nio.ByteOrder.LITTLE_ENDIAN);
                        for (int d = 0; d + 8 <= bb.capacity(); d += 8) {
                            if (d > 0) vs.append(",");
                            vs.append(bb.getLong(d));
                        }
                    }
                }
                initVals.put(t.name().getString(), vs.toString());
            }
        }

        System.out.println("ir_version = " + model.ir_version());
        for (int i = 0; i < model.opset_import_size(); i++) {
            org.bytedeco.onnx.OperatorSetIdProto o = model.opset_import(i);
            org.bytedeco.javacpp.BytePointer dm = o.domain();
            System.out.println("opset domain=[" + (dm == null ? "" : dm.getString()) + "] version=" + o.version());
        }
        // 打印初始化器里的 int64 常量值
        for (int i = 0; i < g.initializer_size(); i++) {
            TensorProto t = g.initializer(i);
            if (t.data_type() != 7) continue;
            long[] dims = new long[t.dims_size()];
            for (int d = 0; d < dims.length; d++) dims[d] = t.dims(d);
            StringBuilder vs = new StringBuilder();
            if (t.int64_data_size() > 0) {
                for (int d = 0; d < t.int64_data_size(); d++) {
                    if (d > 0) vs.append(",");
                    vs.append(t.int64_data(d));
                }
            } else {
                org.bytedeco.javacpp.BytePointer raw = t.raw_data();
                if (raw != null) {
                    java.nio.ByteBuffer bb = java.nio.ByteBuffer
                            .wrap(raw.getStringBytes()).order(java.nio.ByteOrder.LITTLE_ENDIAN);
                    for (int d = 0; d + 8 <= bb.capacity(); d += 8) {
                        if (d > 0) vs.append(",");
                        vs.append(bb.getLong(d));
                    }
                }
            }
            StringBuilder ds = new StringBuilder();
            for (int d = 0; d < dims.length; d++) { if (d>0) ds.append(","); ds.append(dims[d]); }
            System.out.println("INIT " + t.name().getString() + " = [" + vs + "] shape=[" + ds + "]");
        }
        System.out.println("节点数 = " + g.node_size()
                + " / 初始化器 = " + g.initializer_size()
                + " / value_info = " + g.value_info_size());
        for (int i = 0; i < g.value_info_size(); i++) {
            org.bytedeco.onnx.ValueInfoProto vi = g.value_info(i);
            org.bytedeco.onnx.TypeProto tp = vi.type();
            String nm = vi.name().getString();
            StringBuilder vs = new StringBuilder();
            if (tp.has_tensor_type()) {
                org.bytedeco.onnx.TypeProto_Tensor tt = tp.tensor_type();
                vs.append(typeName(tt.elem_type())).append(" shape=");
                for (int d = 0; d < tt.shape().dim_size(); d++) {
                    Dimension dim = tt.shape().dim(d);
                    vs.append(dim.has_dim_value() ? String.valueOf(dim.dim_value())
                            : (dim.has_dim_param() ? dim.dim_param().getString() : "?"));
                    vs.append(",");
                }
            }
            System.out.println("VI " + nm + " : " + vs);
        }
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto n = g.node(i);
            StringBuilder sb = new StringBuilder();
            sb.append(String.format("%3d %-16s", i, n.op_type().getString()));
            sb.append(" in=[");
            for (int k = 0; k < n.input_size(); k++) {
                if (k > 0) sb.append(", ");
                org.bytedeco.javacpp.BytePointer ip = n.input(k);
                String in = (ip == null) ? "" : ip.getString();
                sb.append(in.isEmpty() ? "<empty>" : in);
                if (!in.isEmpty() && initTypes.containsKey(in)) {
                    sb.append(":").append(typeName(initTypes.get(in)))
                      .append(rankStr(initShapes.get(in)));
                    String v = initVals.get(in);
                    if (v != null && !v.isEmpty()) sb.append("=").append(v);
                }
            }
            sb.append("] out=[");
            for (int k = 0; k < n.output_size(); k++) {
                if (k > 0) sb.append(", ");
                org.bytedeco.javacpp.BytePointer op = n.output(k);
                sb.append(op == null ? "<null>" : op.getString());
            }
            sb.append("]");
            if ("Constant".equals(n.op_type().getString()) && n.attribute_size() > 0) {
                AttributeProto a = n.attribute(0);
                if (a.has_t()) {
                    TensorProto tp = a.t();
                    StringBuilder ds = new StringBuilder();
                    for (int d = 0; d < tp.dims_size(); d++) {
                        if (d > 0) ds.append(",");
                        ds.append(tp.dims(d));
                    }
                    sb.append(" TENSOR=").append(typeName(tp.data_type()))
                      .append("(").append(ds).append(")");
                }
            }
            String attrs = attrsOf(n);
            if (!attrs.isEmpty()) sb.append(" ").append(attrs);
            System.out.println(sb);
        }
    }

    private static String attrsOf(NodeProto n) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < n.attribute_size(); i++) {
            AttributeProto a = n.attribute(i);
            sb.append(a.name().getString()).append("=");
            sb.append(a.has_i() ? String.valueOf(a.i())
                    : a.has_f() ? String.valueOf(a.f())
                    : a.has_s() ? a.s().getString()
                    : a.ints_size() > 0 ? intsOf(a)
                    : a.floats_size() > 0 ? floatsOf(a)
                    : a.has_t() ? "tensor"
                    : "?");
            sb.append(" ");
        }
        return sb.toString().trim();
    }

    private static String intsOf(AttributeProto a) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < a.ints_size(); i++) {
            if (i > 0) sb.append(",");
            sb.append(a.ints(i));
        }
        return sb.append("]").toString();
    }

    private static String floatsOf(AttributeProto a) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < a.floats_size(); i++) {
            if (i > 0) sb.append(",");
            sb.append(a.floats(i));
        }
        return sb.append("]").toString();
    }

    private static String rankStr(long[] dims) {
        if (dims == null || dims.length == 0) return "";
        StringBuilder sb = new StringBuilder("(");
        for (int i = 0; i < dims.length; i++) {
            if (i > 0) sb.append(",");
            sb.append(dims[i]);
        }
        return sb.append(")").toString();
    }

    static String typeName(int t) {
        switch (t) {
            case 1:  return "f32";
            case 2:  return "u8";
            case 3:  return "i8";
            case 4:  return "u16";
            case 5:  return "i16";
            case 6:  return "i32";
            case 7:  return "i64";
            case 8:  return "str";
            case 9:  return "bool";
            case 10: return "f16";
            case 11: return "bf16";
            default: return "t" + t;
        }
    }
}
