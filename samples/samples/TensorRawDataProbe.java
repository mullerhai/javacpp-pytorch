import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.pytorch.Tensor;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * 探查读取张量原始字节的安全姿势。
 */
public class TensorRawDataProbe {

    static void t(String label, Runnable r) {
        long t0 = System.currentTimeMillis();
        try {
            r.run();
            System.out.println("[OK]   " + label + "  (" + (System.currentTimeMillis() - t0) + " ms)");
        } catch (Throwable e) {
            System.out.println("[FAIL] " + label + " -> " + e);
        }
    }

    public static void main(String[] args) {
        Tensor a = randn(new long[]{2, 3});

        t("data_ptr_char 直接", () -> {
            BytePointer p = a.data_ptr_char();
            System.out.println("       p[0] = " + p.get(0));
        });

        t("contiguous() 持有 + data_ptr_char", () -> {
            Tensor c = a.contiguous();
            BytePointer p = c.data_ptr_char();
            System.out.println("       p[0] = " + p.get(0));
        });

        t("contiguous().cpu() 链 + data_ptr_char", () -> {
            Tensor c = a.contiguous().cpu();
            BytePointer p = c.data_ptr_char();
            System.out.println("       p[0] = " + p.get(0));
        });

        t("cpu() 持有 + data_ptr_char", () -> {
            Tensor c = a.cpu();
            BytePointer p = c.data_ptr_char();
            System.out.println("       p[0] = " + p.get(0));
        });

        t("storage().data()", () -> {
            org.bytedeco.pytorch.Storage st = a.storage();
            Object d = st.data();
            System.out.println("       data = " + d);
        });

        t("to(kFloat) + data_ptr_float", () -> {
            Tensor f = a.to(kFloat());
            org.bytedeco.javacpp.FloatPointer p = f.data_ptr_float();
            System.out.println("       p[0] = " + p.get(0));
        });
    }
}
