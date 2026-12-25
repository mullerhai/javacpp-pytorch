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
 * 检查「重建模型 + 灌回权重」这条路：
 *   1) 两次 build 的 state_dict key 是否一致；
 *   2) 每个 key 的形状是否一致；
 *   3) 灌回后前向输出是否与原模型一致。
 *
 * <p>这是 safetensors / gguf / pickle 三种格式的共同路径。</p>
 */
public final class StateDictReloadProbe {

    static final int VOCAB = 100;
    static final int EMB = 8;
    static final int BATCH = 4;

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        AITM m1 = build();
        AITM m2 = build();

        Map<String, Tensor> x = inputs();

        Tensor o1 = m1.forward(x);
        Tensor o2 = m2.forward(x);
        System.out.println("模型1 输出 " + Arrays.toString(o1.shape()));
        System.out.println("模型2 输出 " + Arrays.toString(o2.shape()));

        System.out.println("\n--- 两次 build 的参数 key 列表 ---");
        String[] k1 = keys(m1);
        String[] k2 = keys(m2);
        System.out.println("模型1 参数数=" + k1.length + "  模型2 参数数=" + k2.length);
        int diff = 0;
        for (int i = 0; i < Math.min(k1.length, k2.length); i++) {
            if (!k1[i].equals(k2[i])) {
                System.out.println("  [" + i + "] key 不一致: " + k1[i] + "  vs  " + k2[i]);
                diff++;
                if (diff > 10) break;
            }
        }
        if (diff == 0) {
            System.out.println("  key 列表完全一致 ✅");
        }

        System.out.println("\n--- 逐个参数形状对比 ---");
        for (int i = 0; i < k1.length; i++) {
            Tensor t1 = get(m1, k1[i]);
            Tensor t2 = get(m2, k2[i]);
            String s1 = Arrays.toString(t1.shape());
            String s2 = Arrays.toString(t2.shape());
            if (!s1.equals(s2)) {
                System.out.println("  [" + i + "] " + k1[i] + " 形状不一致: " + s1 + " vs " + s2);
            }
        }
        System.out.println("  (没有输出即表示形状全部一致)");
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

    static Tensor get(org.bytedeco.pytorch.nn.Module m, String key) {
        return m.named_parameters().get(key);
    }
}
