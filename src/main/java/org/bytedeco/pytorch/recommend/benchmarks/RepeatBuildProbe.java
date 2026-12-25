package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.models.multi_task.AITM;

/**
 * 决定性实验：连续构建多个 AITM，看 named_parameters 的 key 是否稳定。
 *
 * <p>如果 key 随构建次数变化，说明 ModuleAsHelper 的地址注册表在污染
 * named_parameters 的递归遍历（注册表里的陈旧条目被当成子模块遍历到）。</p>
 */
public final class RepeatBuildProbe {

    static final int VOCAB = 100;
    static final int EMB = 8;
    static final int BATCH = 4;

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        String[] reference = null;
        for (int round = 1; round <= 5; round++) {
            AITM m = build();
            String[] ks = keys(m);
            System.out.println("第 " + round + " 轮: 参数数=" + ks.length);
            if (reference == null) {
                reference = ks;
                System.out.println("  基准 key（前 6 个）:");
                for (int i = 0; i < Math.min(6, ks.length); i++) {
                    System.out.println("    " + ks[i]);
                }
            } else {
                int diff = 0;
                for (int i = 0; i < Math.min(reference.length, ks.length); i++) {
                    if (!reference[i].equals(ks[i])) {
                        System.out.println("  [" + i + "] 变了: " + reference[i] + "  ->  " + ks[i]);
                        diff++;
                        if (diff >= 8) break;
                    }
                }
                if (diff == 0) {
                    System.out.println("  与基准完全一致 ✅");
                }
            }

            // 前向一次，看会不会尺寸错乱
            try {
                Tensor o = m.forward(inputs());
                System.out.println("  前向 -> " + Arrays.toString(o.shape()));
            } catch (Throwable t) {
                System.out.println("  前向失败: " + firstLine(t));
            }
        }
    }

    static AITM build() {
        List<Feature> feats = new ArrayList<>();
        for (int i = 0; i < 4; i++) {
            feats.add(new SparseFeature("f" + i, VOCAB, EMB));
        }
        return new AITM(feats, 2,
                Map.of("dims", List.of(32L, 16L), "dropout", 0.0f),
                List.of(Map.of("dims", List.of(16L), "dropout", 0.0f),
                        Map.of("dims", List.of(16L), "dropout", 0.0f)),
                "cpu");
    }

    static Map<String, Tensor> inputs() {
        List<Feature> feats = new ArrayList<>();
        for (int i = 0; i < 4; i++) {
            feats.add(new SparseFeature("f" + i, VOCAB, EMB));
        }
        Map<String, Tensor> x = new LinkedHashMap<>();
        for (Feature f : feats) {
            x.put(f.name(), org.bytedeco.pytorch.global.torch.randint(VOCAB,
                    new long[]{BATCH},
                    new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long))));
        }
        return x;
    }

    static String[] keys(org.bytedeco.pytorch.nn.Module m) {
        List<String> out = new ArrayList<>();
        org.bytedeco.pytorch.StringVector ks = m.named_parameters().keys();
        for (int i = 0; i < ks.size(); i++) {
            out.add(ks.get(i).getString());
        }
        return out.toArray(new String[0]);
    }

    static String firstLine(Throwable t) {
        String m = t.getMessage();
        if (m == null) return t.toString();
        int i = m.indexOf("\n");
        return i > 0 ? m.substring(0, i) : m;
    }
}
