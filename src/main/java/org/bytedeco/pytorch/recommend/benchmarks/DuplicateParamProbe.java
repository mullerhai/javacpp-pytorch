package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.Tensor;

/**
 * 通用探针：扫描所有推荐模型，检测 named_parameters 里
 * 「同一个张量（同一 data_ptr）出现在多个 key」的情况 —— 即重复注册。
 */
public final class DuplicateParamProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        Map<String, org.bytedeco.pytorch.nn.Module> models =
                new java.util.LinkedHashMap<>();
        int n = 4;
        List<org.bytedeco.pytorch.recommend.basic.features.Feature> feats = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            feats.add(new org.bytedeco.pytorch.recommend.basic.features.SparseFeature("f" + i, 100, 8));
        }
        java.util.List<String> tasks = java.util.List.of("classification", "classification");

        try {
            models.put("MMOE", new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                    feats, tasks, 2, java.util.Collections.emptyMap(),
                    java.util.Collections.emptyList(), "cpu"));
        } catch (Throwable t) { System.out.println("MMOE 构建失败 " + t); }

        try {
            models.put("PLE", new org.bytedeco.pytorch.recommend.models.multi_task.PLE(
                    feats, tasks, 1, 1, 1, java.util.Collections.emptyMap(),
                    java.util.Collections.emptyList(), "cpu"));
        } catch (Throwable t) { System.out.println("PLE 构建失败 " + t); }

        try {
            models.put("AITM", new org.bytedeco.pytorch.recommend.models.multi_task.AITM(
                    feats, 2, Map.of("dims", List.of(32L, 16L), "dropout", 0.0f),
                    List.of(Map.of("dims", List.of(16L), "dropout", 0.0f),
                            Map.of("dims", List.of(16L), "dropout", 0.0f)), "cpu"));
        } catch (Throwable t) { System.out.println("AITM 构建失败 " + t); }

        for (Map.Entry<String, org.bytedeco.pytorch.nn.Module> e : models.entrySet()) {
            check(e.getKey(), e.getValue());
        }
    }

    static void check(String name, org.bytedeco.pytorch.nn.Module m) {
        System.out.println("===== " + name + " =====");
        Map<Long, List<String>> byPtr = new LinkedHashMap<>();
        try {
            StringTensorDict d = m.named_parameters(true);
            for (long i = 0; i < d.size(); i++) {
                StringTensorDictItem item = d.get(i);
                String k = item.key().getString();
                Tensor v = item.value();
                long ptr = 0;
                try {
                    ptr = v.data_ptr().address();
                } catch (Throwable ignored) { }
                byPtr.computeIfAbsent(ptr, k2 -> new ArrayList<>()).add(k);
            }
        } catch (Throwable t) {
            System.out.println("  named_parameters 失败: " + t);
            return;
        }
        int dupGroups = 0;
        for (Map.Entry<Long, List<String>> e : byPtr.entrySet()) {
            if (e.getValue().size() > 1) {
                dupGroups++;
                System.out.println("  重复张量 (ptr=" + e.getKey() + ") 出现 "
                        + e.getValue().size() + " 次:");
                for (String k : e.getValue()) System.out.println("      " + k);
            }
        }
        System.out.println("  参数总条目=" + byPtr.values().stream().mapToInt(List::size).sum()
                + " 唯一张量=" + byPtr.size() + " 重复组=" + dupGroups);
    }
}
