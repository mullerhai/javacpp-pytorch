package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;

/** 检查 named_parameters 是否出现重复键（同一权重两条路径）。 */
public final class NamedParamsProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        List<Feature> feats = new ArrayList<>();
        for (int i = 0; i < 4; i++) feats.add(new SparseFeature("f" + i, 100, 8));

        org.bytedeco.pytorch.recommend.models.multi_task.MMOE mmoe =
                new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                        feats, List.of("classification", "classification"), 2,
                        java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");

        System.out.println("=== named_parameters(recurse=true) ===");
        StringTensorDict d = mmoe.named_parameters(true);
        System.out.println("  size = " + d.size());
        Map<String, Integer> seen = new LinkedHashMap<>();
        List<String> keys = new ArrayList<>();
        for (long i = 0; i < d.size(); i++) {
            StringTensorDictItem item = d.get(i);
            String k = item.key().getString();
            keys.add(k);
            seen.merge(k, 1, Integer::sum);
        }
        for (Map.Entry<String, Integer> e : seen.entrySet()) {
            System.out.println("  " + e.getKey() + "  x" + e.getValue()
                    + (e.getValue() > 1 ? "   <<< 重复!" : ""));
        }
        System.out.println("  唯一键数 = " + seen.size() + " / 总条数 = " + keys.size());
    }
}
