import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;

/**
 * 探查 javacpp onnx preset 里 protobuf 字符串字段 / repeated string 的正确写法。
 */
public class OnnxProtoStringProbe2 {

    static void t(String label, Runnable r) {
        try {
            r.run();
            System.out.println("[OK]   " + label);
        } catch (Throwable e) {
            System.out.println("[FAIL] " + label + " -> " + e);
        }
    }

    public static void main(String[] args) {
        // ---- 1. repeated string: add_input(String) ----
        t("NodeProto.add_input(String) 往返", () -> {
            NodeProto n = new NodeProto();
            n.add_input("hello");
            System.out.println("       input(0) = " + (n.input(0) == null ? "null" : n.input(0).getString()));
        });

        // ---- 2. set_allocated + 读回 ----
        t("set_allocated_op_type + op_type()", () -> {
            NodeProto n = new NodeProto();
            n.set_allocated_op_type(new BytePointer("Relu"));
            BytePointer p = n.op_type();
            System.out.println("       op_type = " + (p == null ? "null" : p.getString()));
        });

        // ---- 3. release_* 后 putString ----
        t("release_op_type + putString", () -> {
            NodeProto n = new NodeProto();
            BytePointer p = n.release_op_type();
            System.out.println("       release 返回 = " + (p == null ? "null" : "非 null"));
            if (p != null) {
                p.putString("Relu2");
                System.out.println("       op_type = " + n.op_type().getString());
            }
        });

        // ---- 4. mutable_* 返回 null ? ----
        t("mutable_op_type 非空检查", () -> {
            NodeProto n = new NodeProto();
            BytePointer p = n.mutable_op_type();
            System.out.println("       mutable_op_type = " + (p == null ? "null" : "非 null"));
            if (p != null) {
                p.putString("Relu3");
                System.out.println("       op_type = " + n.op_type().getString());
            }
        });

        // ---- 5. ModelProto producer_name ----
        t("ModelProto.mutable_producer_name", () -> {
            ModelProto m = new ModelProto();
            BytePointer p = m.mutable_producer_name();
            System.out.println("       = " + (p == null ? "null" : "非 null"));
        });

        t("ModelProto.release_producer_name", () -> {
            ModelProto m = new ModelProto();
            BytePointer p = m.release_producer_name();
            System.out.println("       = " + (p == null ? "null" : "非 null"));
            if (p != null) {
                p.putString("prod");
                System.out.println("       producer_name = " + m.producer_name().getString());
            }
        });

        // ---- 6. 序列化往返 ----
        t("序列化 + 校验字节", () -> {
            NodeProto n = new NodeProto();
            n.add_input("x");
            n.add_output("y");
            ModelProto m = new ModelProto();
            m.set_ir_version(8);
            m.mutable_graph().add_node();
            BytePointer out = new BytePointer((long) 1 << 16);
            boolean ok = m.SerializeToString(out);
            System.out.println("       SerializeToString = " + ok);
        });
    }
}
