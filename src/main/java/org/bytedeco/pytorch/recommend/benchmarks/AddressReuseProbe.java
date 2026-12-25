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
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.models.multi_task.MMOE;
import org.bytedeco.pytorch.recommend.models.multi_task.PLE;

/**
 * 决定性验证：注册表的「地址复用」假设。
 *
 * <p>做法：反复建/放 MMOE 与 PLE，统计每次 {@code recover} 拿到的 Java 类型
 * 与「期望类型」是否一致。若地址复用导致拿到别的模型�� peer，
 * 类型就会串（MLP 拿到 PredictionLayer 等），且维度随之错乱。</p>
 */
public final class AddressReuseProbe {

    static final int VOCAB = 100;
    static final int EMB = 8;
    static final int BATCH = 4;

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        for (int round = 1; round <= 8; round++) {
            System.out.println("########## round " + round + " ##########");
            try {
                MMOE m = buildMmoe();
                Tensor o = m.forward(inputs());
                System.out.println("  MMOE 输出 " + Arrays.toString(o.shape()) + " (应为 [4,2])");
            } catch (Throwable t) {
                System.out.println("  MMOE 失败: " + firstLine(t));
            }
            try {
                PLE p = buildPle();
                Tensor o = p.forward(inputs());
                System.out.println("  PLE  输出 " + Arrays.toString(o.shape()) + " (应为 [4,2])");
            } catch (Throwable t) {
                System.out.println("  PLE  失败: " + firstLine(t));
            }
            System.gc();
        }

        System.out.println("\n=== 最终注册表（统计 addr=0 的死条目）===");
        String reg = ModuleAsHelper.debugRegistry();
        String[] lines = reg.split("\n");
        int dead = 0, alive = 0;
        for (String line : lines) {
            if (line.contains("addr=0 ")) dead++; else alive++;
        }
        System.out.println("  总条目=" + lines.length + "  死条目(addr=0)=" + dead + "  活条目=" + alive);
    }

    static MMOE buildMmoe() {
        return new MMOE(feats(), List.of("classification", "classification"), 2,
                java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");
    }

    static PLE buildPle() {
        return new PLE(feats(), List.of("classification", "classification"), 1, 1, 1,
                java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");
    }

    static List<Feature> feats() {
        List<Feature> l = new ArrayList<>();
        for (int i = 0; i < 4; i++) l.add(new SparseFeature("f" + i, VOCAB, EMB));
        return l;
    }

    static Map<String, Tensor> inputs() {
        Map<String, Tensor> x = new LinkedHashMap<>();
        for (Feature f : feats()) {
            x.put(f.name(), org.bytedeco.pytorch.global.torch.randint(VOCAB,
                    new long[]{BATCH},
                    new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long))));
        }
        return x;
    }

    static String firstLine(Throwable t) {
        String m = t.getMessage();
        if (m == null) return t.toString();
        int i = m.indexOf("\n");
        return i > 0 ? m.substring(0, i) : m;
    }
}
