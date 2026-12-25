import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.pytorch.c10.Symbol;
import org.bytedeco.pytorch.jit.OperatorVector;

import java.io.PrintWriter;

import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * 探针：导出 ATen 全量算子名（含 overload），供 ONNX→ATen 映射选型。
 */
public class AtenOpDumpProbe {

    public static void main(String[] args) throws Exception {
        OperatorVector all = getAllOperators();
        try (PrintWriter w = new PrintWriter(args.length > 0 ? args[0]
                : "/tmp/aten_ops.txt", "UTF-8")) {
            for (int i = 0; i < all.size(); i++) {
                String n = all.get(i).schema().name().getString();
                BytePointer ov = all.get(i).schema().overload_name();
                w.println(n + (ov == null ? "" : "." + ov.getString()));
            }
        }
        System.out.println("[导出] ATen 算子总数 = " + all.size());
    }
}
