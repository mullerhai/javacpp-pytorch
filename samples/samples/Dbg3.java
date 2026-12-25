import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.global.torch;
import java.nio.file.*;
import java.util.*;
import java.util.zip.*;

import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;

public class Dbg3 {
    static void dump(String p) throws Exception {
        System.out.println("=== " + p + " ===");
        try (ZipFile zf = new ZipFile(p)) {
            Enumeration<? extends ZipEntry> en = zf.entries();
            while (en.hasMoreElements()) {
                ZipEntry e = en.nextElement();
                System.out.println("   " + e.getName() + "  size=" + e.getSize());
            }
        }
    }
    public static void main(String[] a) throws Exception {
        Path work = Files.createTempDirectory("dbg3-");
        SequentialImpl seq = new SequentialImpl();
        seq.push_back(new LinearImpl(8, 16));
        seq.push_back(new ReLUImpl());
        seq.push_back(new LinearImpl(16, 4));
        seq.eval();
        Tensor dummy = torch.randn(new long[]{1, 8});

        Path aot = work.resolve("model_aot.ptm");
        org.bytedeco.pytorch.aot.AOTExporter.export(seq, new Tensor[]{dummy},
                new org.bytedeco.pytorch.aot.AOTExporter.Options(), aot.toFile());
        dump(aot.toString());

        Path np = work.resolve("model_native.pt");
        org.bytedeco.pytorch.loader.ModelLoader.saveNativePt(seq, np.toFile());
        dump(np.toString());

        Path jit = work.resolve("model_ts.pt");
        org.bytedeco.pytorch.jit.JitModule jm = org.bytedeco.pytorch.onnx.ONNXExporter.script(seq, new Tensor[]{dummy}, "T");
        jm.save(jit.toString());
        jm.close();
        dump(jit.toString());
    }
}
