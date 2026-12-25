package org.bytedeco.pytorch.recommend.benchmarks;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.export.SafeTensorsExporter;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.models.multi_task.AITM;

/**
 * 端到端验证 safetensors 这条路：
 *   导出 -> 重新 build -> 灌回 -> 前向 -> 与原模型输出比对。
 *
 * <p>这是 safetensors / gguf / pickle 三种格式共用的路径。</p>
 */
public final class SafeTensorsRoundTripProbe {

    static final int VOCAB = 100;
    static final int EMB = 8;
    static final int BATCH = 4;

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        AITM m1 = build();
        Map<String, Tensor> x = inputs();

        Tensor expected = m1.forward(x);
        System.out.println("原模型输出 " + Arrays.toString(expected.shape()));
        File dir = new File("/tmp/st_probe");
        dir.mkdirs();
        SafeTensorsExporter.export(m1, dir);
        System.out.println("已导出到 " + dir);

        // 检查导出的文件里有哪些 key
        Map<String, Tensor> exported =
                org.bytedeco.pytorch.data.safetensors.SafeTensors.loadAsTensors(
                        new File(dir, "model.safetensors"), false);
        System.out.println("导出文件里的张量数=" + exported.size());
        int i = 0;
        for (Map.Entry<String, Tensor> e : exported.entrySet()) {
            if (i++ < 6) {
                System.out.println("  " + e.getKey() + " " + Arrays.toString(e.getValue().shape()));
            }
        }

        // 重新 build 并灌回
        AITM m2 = build();
        int n = SafeTensorsExporter.load(m2, dir);
        System.out.println("灌回参数数=" + n);

        // 逐个 key 比对数值
        System.out.println("\n--- 灌回后逐参数数值比对 ---");
        Map<String, Tensor> p1 = org.bytedeco.pytorch.data.safetensors.SafeTensors.collectNamedParameters(m1);
        Map<String, Tensor> p2 = org.bytedeco.pytorch.data.safetensors.SafeTensors.collectNamedParameters(m2);
        System.out.println("原模型参数数=" + p1.size() + " 新模型参数数=" + p2.size());
        int bad = 0;
        for (Map.Entry<String, Tensor> e : p1.entrySet()) {
            Tensor a = e.getValue();
            Tensor b = p2.get(e.getKey());
            if (b == null) {
                System.out.println("  缺失: " + e.getKey());
                bad++;
                continue;
            }
            if (!Arrays.equals(a.shape(), b.shape())) {
                System.out.println("  形状不同 " + e.getKey()
                        + " " + Arrays.toString(a.shape()) + " vs " + Arrays.toString(b.shape()));
                bad++;
                continue;
            }
            float d = a.sub(b).abs().max().item().toFloat();
            if (d > 1e-6f) {
                System.out.println("  数值不同 " + e.getKey() + " 最大差=" + d);
                bad++;
            }
        }
        System.out.println(bad == 0 ? "  全部参数一致 ✅" : "  有 " + bad + " 个参数不一致 ❌");

        Tensor got = m2.forward(x);
        System.out.println("\n回读后输出 " + Arrays.toString(got.shape()));
        System.out.println("与原模型 allclose = "
                + org.bytedeco.pytorch.global.torch.allclose(got, expected, 1e-4, 1e-5, true));

        // 再验证：同一个模型、同一个输入，连跑两次是否一致（检查前向确定性）
        Tensor again = m1.forward(x);
        System.out.println("原模型连跑两次 allclose = "
                + org.bytedeco.pytorch.global.torch.allclose(again, expected, 1e-4, 1e-5, true));
        System.out.println("两次最大差 = "
                + again.sub(expected).abs().max().item().toFloat());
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
}
