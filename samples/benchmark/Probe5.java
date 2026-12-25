/*
 * Decompiled with CFR 0.152.
 * 
 * Could not load the following classes:
 *  org.bytedeco.javacpp.Loader
 */
import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Map;
import java.util.TreeSet;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.export.GGUFExporter;
import org.bytedeco.pytorch.export.HfModelConfig;
import org.bytedeco.pytorch.export.ModelStructureReconstructor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.presets.torch;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.models.ranking.AutoInt;

public class Probe5 {
    public static void main(String[] stringArray) throws Exception {
        Loader.load(torch.class);
        DeviceSupport.setDevice(DeviceSupport.parseDeviceType("cpu"));
        ArrayList<SparseFeature> arrayList = new ArrayList<SparseFeature>();
        for (int i = 0; i < 4; ++i) {
            arrayList.add(new SparseFeature("f" + i, 64L, 8));
        }
        AutoInt autoInt = new AutoInt(arrayList, Collections.emptyList(), 2, 1, new long[]{32L, 16L}, 0.0f, true, "cpu");
        File file = new File("/tmp/probe5");
        HfModelConfig.export(autoInt, file, "autoint", "AutoInt", null, 0L, null, null);
        Module module = ModelStructureReconstructor.reconstruct(file);
        System.out.println("report=" + String.valueOf(ModelStructureReconstructor.lastReport()));
        Map<String, Tensor> map = GGUFExporter.collectNamedParameters(autoInt);
        Map<String, Tensor> map2 = GGUFExporter.collectNamedParameters(module);
        TreeSet<String> treeSet = new TreeSet<String>();
        treeSet.addAll(map.keySet());
        treeSet.addAll(map2.keySet());
        for (String string : treeSet) {
            String string2 = map.containsKey(string) ? Arrays.toString(map.get(string).shape()) : "-";
            String string3 = map2.containsKey(string) ? Arrays.toString(map2.get(string).shape()) : "-";
            System.out.println((string2.equals(string3) ? "  " : "!!") + string + "  orig=" + string2 + "  recon=" + string3);
        }
    }
}
