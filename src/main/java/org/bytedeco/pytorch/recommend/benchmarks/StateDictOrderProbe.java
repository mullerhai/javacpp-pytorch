package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;

/** 检查 state_dict 键顺序是否稳定（导出错配的根源）。 */
public final class StateDictOrderProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        for (int round = 0; round < 4; round++) {
            System.out.println("########## round " + round + " ##########");
            List<Feature> feats = new ArrayList<>();
            for (int i = 0; i < 4; i++) {
                feats.add(new SparseFeature("f" + i, 100, 8));
            }
            org.bytedeco.pytorch.recommend.models.multi_task.MMOE mmoe =
                    new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                            feats, List.of("classification", "classification"), 2,
                            java.util.Collections.emptyMap(),
                            java.util.Collections.emptyList(), "cpu");

            System.out.println("--- state_dict 键序 ---");
            org.bytedeco.pytorch.StringTensorUMap sd = mmoe.state_dict();
            org.bytedeco.pytorch.StringTensorUMap.Iterator it = sd.begin();
            while (!it.equals(sd.end())) {
                System.out.println("  " + it.first().getString());
                it.increment();
            }

            System.out.println("--- children() 顺序 ---");
            for (Module c : mmoe.children().get()) {
                System.out.println("  " + c.name_().get() + " addr=" + c.address());
            }
        }
    }
}
