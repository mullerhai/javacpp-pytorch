import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.onnx.*;
import java.nio.file.*;
import java.util.*;

import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;

public class Dbg4 {
    public static void main(String[] a) throws Exception {
        SequentialImpl seq = new SequentialImpl();
        seq.push_back(new LinearImpl(8, 16));
        seq.push_back(new ReLUImpl());
        seq.push_back(new LinearImpl(16, 4));
        seq.eval();
        Tensor dummy = torch.randn(new long[]{1, 8});

        // 1) ONNX with explicit input name
        try {
            ExportOptions o = new ExportOptions();
            o.inputNames("input");
            byte[] b = ONNXExporter.export(seq, new Tensor[]{dummy}, o);
            System.out.println("ONNX with inputNames -> OK, bytes=" + b.length);
        } catch (Throwable t) {
            System.out.println("ONNX with inputNames -> FAIL: " + t.getMessage());
        }
        // 2) ONNX without
        try {
            byte[] b = ONNXExporter.export(seq, new Tensor[]{dummy}, new ExportOptions());
            System.out.println("ONNX default -> OK, bytes=" + b.length);
        } catch (Throwable t) {
            System.out.println("ONNX default -> FAIL: " + t.getMessage());
        }
        // 3) ModulePrinter on Sequential
        try {
            System.out.println("ModulePrinter: " + org.bytedeco.pytorch.nn.ModulePrinter.format(seq));
        } catch (Throwable t) {
            System.out.println("ModulePrinter FAIL: " + t);
        }
        // 4) native pt structure
        Path np = Files.createTempFile("m", ".pt");
        org.bytedeco.pytorch.loader.ModelLoader.saveNativePt(seq, np.toFile());
        org.bytedeco.pytorch.data.pt.NativePT.NativeModel nm =
                org.bytedeco.pytorch.data.pt.NativePT.load(np.toFile());
        System.out.println("NativeModel root class=" + (nm.root == null ? "null" : nm.root.className)
                + " modules=" + (nm.root == null ? 0 : nm.root.modules.size()));
        if (nm.root != null) {
            nm.root.modules.forEach((k, v) -> System.out.println("   child " + k + " class=" + v.className
                    + " params=" + v.parameters.keySet() + " mods=" + v.modules.size()));
        }
    }
}
