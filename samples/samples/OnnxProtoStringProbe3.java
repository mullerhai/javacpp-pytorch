import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.BytePointerVector;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;
import org.bytedeco.onnx.TensorProto;

/**
 * 探查 protobuf singular string 字段的正确写法。
 */
public class OnnxProtoStringProbe3 {

    public static void main(String[] args) {
        // ---- A. 先 add 一个 repeated string, 看 singular 是否变非 null ----
        System.out.println("=== A: NodeProto input ===");
        NodeProto n1 = new NodeProto();
        n1.add_input("x");
        System.out.println("op_type (add_input 后) = " + nn(n1.op_type()));

        // ---- B. 用 BytePointerVector 持有 native 字符串 ----
        System.out.println("\n=== B: native 字符串 ===");
        BytePointerVector v = new BytePointerVector(1);
        v.put(0, new BytePointer("Relu"));
        NodeProto n2 = new NodeProto();
        n2.set_allocated_op_type(v.get(0));
        System.out.println("op_type = " + nn(n2.op_type()));

        // ---- C. TensorProto name ----
        System.out.println("\n=== C: TensorProto ===");
        TensorProto tp = new TensorProto();
        BytePointerVector v2 = new BytePointerVector(1);
        v2.put(0, new BytePointer("weight"));
        tp.set_allocated_name(v2.get(0));
        System.out.println("name = " + nn(tp.name()));

        // ---- D. ModelProto producer_name ----
        System.out.println("\n=== D: ModelProto ===");
        ModelProto m = new ModelProto();
        BytePointerVector v3 = new BytePointerVector(1);
        v3.put(0, new BytePointer("javacpp"));
        m.set_allocated_producer_name(v3.get(0));
        System.out.println("producer_name = " + nn(m.producer_name()));
    }

    static String nn(BytePointer p) {
        return p == null ? "null" : "'" + p.getString() + "'";
    }
}
