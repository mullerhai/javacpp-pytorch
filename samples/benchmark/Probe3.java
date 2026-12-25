/*
 * Decompiled with CFR 0.152.
 * 
 * Could not load the following classes:
 *  org.bytedeco.javacpp.Loader
 */
import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Map;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.export.GGUFExporter;
import org.bytedeco.pytorch.export.HfModelConfig;
import org.bytedeco.pytorch.export.ModelStructureReconstructor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.presets.torch;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.models.ranking.DeepFM;

public class Probe3 {
    public static void main(String[] stringArray) throws Exception {
        Loader.load(torch.class);
        DeviceSupport.setDevice(DeviceSupport.parseDeviceType("cpu"));
        ArrayList<SparseFeature> arrayList = new ArrayList<SparseFeature>();
        for (int i = 0; i < 4; ++i) {
            arrayList.add(new SparseFeature("f" + i, 64L, 8));
        }
        DeepFM deepFM = new DeepFM(arrayList, arrayList, 8, new long[]{32L, 16L}, 0.0f, "cpu");
        File file = new File("/tmp/probe3");
        HfModelConfig.export(deepFM, file, "deepfm", "DeepFM", null, 0L, null, null);
        Map<String, Object> map = HfModelConfig.readConfig(file);
        System.out.println("model_class=" + String.valueOf(map.get("model_class")));
        System.out.println("model_args=" + String.valueOf(map.get("model_args")));
        Module module = ModelStructureReconstructor.reconstruct(file);
        System.out.println("report=" + String.valueOf(ModelStructureReconstructor.lastReport()));
        System.out.println("recon class=" + ((Object)((Object)module)).getClass().getSimpleName());
        Map<String, Tensor> map2 = GGUFExporter.collectNamedParameters(deepFM);
        Map<String, Tensor> map3 = GGUFExporter.collectNamedParameters(module);
        System.out.println("--- orig params (" + map2.size() + ")");
        map2.forEach((string, tensor) -> System.out.println("  " + string + " " + Arrays.toString(tensor.shape())));
        System.out.println("--- recon params (" + map3.size() + ")");
        map3.forEach((string, tensor) -> System.out.println("  " + string + " " + Arrays.toString(tensor.shape())));
    }
}
