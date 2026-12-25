/*
 * Decompiled with CFR 0.152.
 * 
 * Could not load the following classes:
 *  org.bytedeco.javacpp.Loader
 */
import java.util.List;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict;
import org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDictItem;
import org.bytedeco.pytorch.presets.torch;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.models.ranking.DeepFM;

import org.bytedeco.pytorch.nn.modules.container.*;

public class Probe2 {
    public static void main(String[] stringArray) throws Exception {
        Loader.load(torch.class);
        List<SparseFeature> list = List.of(new SparseFeature("f0", 64L, 8));
        DeepFM deepFM = new DeepFM(list, list, 8, new long[]{32L, 16L}, 0.0f, "cpu");
        StringSharedModuleDict stringSharedModuleDict = deepFM.named_children();
        for (long i = 0L; i < stringSharedModuleDict.size(); ++i) {
            StringSharedModuleDictItem stringSharedModuleDictItem = stringSharedModuleDict.get((int)i);
            Module module = stringSharedModuleDictItem.value();
            Module module2 = ModuleAsHelper.recover(module);
            System.out.println(stringSharedModuleDictItem.key().getString() + " raw=" + ((Object)((Object)module)).getClass().getSimpleName() + "@" + module.address() + " recovered=" + ((Object)((Object)module2)).getClass().getSimpleName() + "@" + module2.address());
        }
        System.out.println("registry:");
        System.out.println(ModuleAsHelper.debugRegistry());
    }
}
