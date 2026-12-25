import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.global.torch;
import java.nio.file.*;
import java.util.*;

import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.distributed.*;

public class Dbg {
    public static void main(String[] a) throws Exception {
        Path work = Files.createTempDirectory("dbg-");
        SequentialImpl seq = new SequentialImpl();
        seq.push_back(new LinearImpl(8, 16));
        seq.push_back(new ReLUImpl());
        seq.push_back(new LinearImpl(16, 4));
        seq.eval();

        Path dir = work.resolve("model_st");
        Files.createDirectories(dir);
        org.bytedeco.pytorch.export.SafeTensorsExporter.export(seq, dir.toFile(), "TestModel", null);
        System.out.println("=== config.json ===");
        System.out.println(Files.readString(dir.resolve("config.json")));
        System.out.println("=== files ===");
        Files.list(dir).forEach(p -> System.out.println("  " + p.getFileName()));

        Module m = org.bytedeco.pytorch.export.ModelStructureReconstructor.reconstruct(dir.toFile());
        System.out.println("=== reconstructed: " + m.getClass() + " ===");
        System.out.println(m);
        try {
            Tensor in = torch.randn(new long[]{1, 8});
            Tensor out = org.bytedeco.pytorch.distributed.ModuleForward.of(m).apply(m, in);
            long[] sz = new long[(int) out.sizes().size()];
            for (int i = 0; i < sz.length; i++) sz[i] = out.sizes().get(i);
            System.out.println("forward OK: " + Arrays.toString(sz));
        } catch (Throwable t) {
            System.out.println("forward FAILED: " + t);
            t.printStackTrace();
        }
    }
}
