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

/** 直接探针 AITM 前向，定位维度错乱的具体位置。 */
public final class AITMForwardTraceProbe {

    static final int VOCAB = 100;
    static final int EMB = 8;
    static final int BATCH = 4;

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        List<Feature> feats = new ArrayList<>();
        for (int i = 0; i < 4; i++) {
            feats.add(new SparseFeature("f" + i, VOCAB, EMB));
        }

        AITM m = new AITM(feats, 2,
                Map.of("dims", List.of(32L, 16L), "dropout", 0.0f),
                List.of(Map.of("dims", List.of(16L), "dropout", 0.0f),
                        Map.of("dims", List.of(16L), "dropout", 0.0f)),
                "cpu");

        Map<String, Tensor> x = new LinkedHashMap<>();
        for (Feature f : feats) {
            x.put(f.name(), org.bytedeco.pytorch.global.torch.randint(VOCAB,
                    new long[]{BATCH},
                    new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long))));
        }

        try {
            Tensor out = m.forward(x);
            System.out.println("AITM.forward -> " + Arrays.toString(out.shape()));
        } catch (Throwable t) {
            System.out.println("AITM.forward 失败: " + firstLine(t));
            Throwable c = t.getCause();
            while (c != null) {
                System.out.println("  cause: " + firstLine(c));
                c = c.getCause();
            }
        }

        System.out.println("\n--- named_parameters ---");
        try {
            for (String k : m.named_parameters().keys().toString().split(",")) {
                System.out.println("  " + k);
            }
        } catch (Throwable t) {
            System.out.println("  失败: " + firstLine(t));
        }
    }

    static String firstLine(Throwable t) {
        String m = t.getMessage();
        if (m == null) return t.toString();
        int i = m.indexOf("\n");
        return i > 0 ? m.substring(0, i) : m;
    }
}
