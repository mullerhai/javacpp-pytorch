import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;

/**
 * 探查 javacpp onnx preset 里 protobuf 字符串字段的正确写法。
 */
public class OnnxProtoStringProbe {

    public static void main(String[] args) {
        ModelProto m = new ModelProto();
        System.out.println("has_producer_name (初始) = " + m.has_producer_name());
        System.out.println("mutable_producer_name (初始) = " + m.mutable_producer_name());

        // 试 set_allocated
        try {
            m.set_allocated_producer_name(new BytePointer("hello"));
            System.out.println("set_allocated 后 has = " + m.has_producer_name());
            System.out.println("producer_name = " + m.producer_name().getString());
        } catch (Throwable t) {
            System.out.println("set_allocated 抛错: " + t);
        }

        // 试 mutable + putString
        try {
            BytePointer p = m.mutable_producer_name();
            System.out.println("mutable 非空? " + (p != null));
            if (p != null) {
                p.putString("world");
                System.out.println("putString 后 producer_name = " + m.producer_name().getString());
            }
        } catch (Throwable t) {
            System.out.println("mutable 抛错: " + t);
        }

        // 试 NodeProto
        NodeProto n = new NodeProto();
        System.out.println("\nNodeProto.mutable_op_type (初始) = " + n.mutable_op_type());
        try {
            n.set_allocated_op_type(new BytePointer("Relu"));
            System.out.println("op_type = " + n.op_type().getString());
        } catch (Throwable t) {
            System.out.println("set_allocated op_type 抛错: " + t);
        }
    }
}
