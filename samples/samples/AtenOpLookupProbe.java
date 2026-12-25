import org.bytedeco.pytorch.c10.Symbol;
import org.bytedeco.pytorch.jit.OperatorVector;

import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * 探针：查 ATen 注册表里是否存在某个算子，以及它有哪些 overload。
 */
public class AtenOpLookupProbe {

    public static void main(String[] args) {
        for (String name : args) {
            OperatorVector ops = getAllOperatorsFor(Symbol.aten(name));
            if (ops.size() == 0) {
                System.out.println("MISSING  " + name);
                continue;
            }
            StringBuilder sb = new StringBuilder();
            sb.append("OK       ").append(name).append("  overloads=[");
            for (int i = 0; i < ops.size(); i++) {
                if (i > 0) sb.append(", ");
                org.bytedeco.javacpp.BytePointer ov =
                        ops.get(i).schema().overload_name();
                sb.append(ov == null ? "" : ov.getString());
            }
            sb.append("]");
            System.out.println(sb);
        }
    }
}
