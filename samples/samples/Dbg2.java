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

public class Dbg2 {
    public static void main(String[] a) throws Exception {
        SequentialImpl seq = new SequentialImpl();
        seq.push_back(new LinearImpl(8, 16));
        seq.push_back(new ReLUImpl());
        seq.push_back(new LinearImpl(16, 4));
        seq.eval();

        Map<String, String> meta = org.bytedeco.pytorch.data.serialize.StateDictModuleBuilder.extractStructureMeta(seq);
        System.out.println("module_structure = " + meta);
        System.out.println("encoded = " + org.bytedeco.pytorch.data.serialize.StateDictModuleBuilder.encodeStructureMeta(meta));
        Map<String, Object> attrs = org.bytedeco.pytorch.export.HfModelConfig.buildConfig(seq,
                new LinkedHashMap<>(), "test", "TestModel", null);
        System.out.println("=== buildConfig keys ===");
        attrs.keySet().forEach(k -> System.out.println("  " + k + " = " + String.valueOf(attrs.get(k)).substring(0, Math.min(200, String.valueOf(attrs.get(k)).length()))));
    }
}
