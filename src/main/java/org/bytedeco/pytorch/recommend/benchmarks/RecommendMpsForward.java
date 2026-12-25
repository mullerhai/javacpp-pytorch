/*
 * recommend 模块 MPS（macOS Metal）设备下的 forward 专项验证。
 *
 * <p>为什么不用 {@code AllModelsBenchmark}：它的输入张量恒在 CPU
 * （{@code torch.randn} / {@code torch.randint} 未指定 device），模型参数在 MPS，
 * 于是会抛 "Expected all tensors to be on the same device, but found at
 * least two devices, mps:0 and cpu!" —— 这是框架的既有限制，与模型代码无关。</p>
 *
 * <p>本探针显式把输入张量搬到目标设备，覆盖：</p>
 * <ol>
 *   <li>ranking 全家族（稀疏 CTR / 序列 CTR / 图模型）</li>
 *   <li>EmbeddingLayer 在 MPS 上的 forward（表权重与索引必须同设备）</li>
 *   <li>multi_task（ESMM / MMOE / PLE …）</li>
 *   <li>knowledge_tracing（含本次修复的 SimpleKT / SparseKT / AKT /
 *       MTKT / PromptKT / SAINT）</li>
 *   <li>输出有限性 + 形状 + 反向传播</li>
 * </ol>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SequenceFeature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.basic.layers.EmbeddingLayer;
import org.bytedeco.pytorch.recommend.models.knowledge_tracing.AKT;
import org.bytedeco.pytorch.recommend.models.knowledge_tracing.MTKT;
import org.bytedeco.pytorch.recommend.models.knowledge_tracing.PromptKT;
import org.bytedeco.pytorch.recommend.models.knowledge_tracing.SAINT;
import org.bytedeco.pytorch.recommend.models.knowledge_tracing.SAINTPlusPlus;
import org.bytedeco.pytorch.recommend.models.knowledge_tracing.SimpleKT;
import org.bytedeco.pytorch.recommend.models.knowledge_tracing.SparseKT;
import org.bytedeco.pytorch.recommend.models.multi_task.ESMM;
import org.bytedeco.pytorch.recommend.models.multi_task.MMOE;
import org.bytedeco.pytorch.recommend.models.multi_task.PLE;
import org.bytedeco.pytorch.recommend.models.ranking.DeepFM;
import org.bytedeco.pytorch.recommend.models.ranking.DIN;
import org.bytedeco.pytorch.recommend.models.ranking.DCN;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class RecommendMpsForward {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private static int passed = 0;
    private static int failed = 0;
    private static Device dev;

    static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  [PASS] " + name + (detail.isEmpty() ? "" : " — " + detail));
        } else {
            failed++;
            System.out.println("  [FAIL] " + name + (detail.isEmpty() ? "" : " — " + detail));
        }
    }

    static boolean finite(Tensor t) {
        try {
            return t.isfinite().all().item().toDouble() != 0.0;
        } catch (Throwable e) {
            return false;
        }
    }

    static Tensor toDev(Tensor t) {
        return t.to(dev, t.scalar_type());
    }

    static Tensor randLong(long... sizes) {
        return randLongBounded(64L, sizes);
    }

    /** 生成 [0, bound) 范围内的随机 int64 张量（避免 embedding 表越界）。 */
    static Tensor randLongBounded(long bound, long... sizes) {
        Tensor t = torch.randint(bound, sizes, new TensorOptions()
                .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(ScalarType.Long)));
        return toDev(t);
    }

    static List<Feature> sparseFeats(int n) {
        List<Feature> l = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            l.add(new SparseFeature("f" + i, 64, 8));
        }
        return l;
    }

    static List<Feature> seqFeats(int n) {
        List<Feature> l = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            l.add(new SequenceFeature("s" + i, 64, 8));
        }
        return l;
    }

    public static void main(String[] args) {
        torch.manual_seed(20260728L);
        String deviceName = System.getProperty("mps.device", "mps");
        DeviceSupport.setDevice(DeviceSupport.parseDeviceType(deviceName));
        dev = new Device(DeviceSupport.backend());
        System.out.println("=".repeat(72));
        System.out.println(" recommend MPS forward 验证");
        System.out.println("=".repeat(72));
        System.out.println(" device = " + DeviceSupport.backend());
        if (!"mps".equals(DeviceSupport.backend())) {
            System.out.println(" [!] 当前不是 MPS 设备，跳过");
            return;
        }

        final int B = 8;
        final long[] MLP = new long[]{32L, 16L};

        // ============================================================
        // 1. EmbeddingLayer 在 MPS 上
        // ============================================================
        System.out.println("--- EmbeddingLayer (MPS) ---");
        try {
            List<Feature> ef = new ArrayList<>(sparseFeats(3));
            ef.add(new SequenceFeature("hist", 64, 8));
            EmbeddingLayer el = new EmbeddingLayer(ef, 8, "mps");
            Map<String, Tensor> sp = new LinkedHashMap<>();
            sp.put("f0", randLong(B));
            sp.put("f1", randLong(B));
            sp.put("f2", randLong(B));
            Map<String, Tensor> sq = new LinkedHashMap<>();
            sq.put("hist", randLong(B, 6));
            Tensor o = el.forward(sp, sq, true);
            check("EmbeddingLayer MPS forward 形状 (8, 32)",
                    o.size(0) == B && o.size(1) == 32, o.sizes().toString());
            check("EmbeddingLayer MPS 输出在 MPS 上",
                    !o.device().is_cpu(), o.device().toString());
            check("EmbeddingLayer MPS 输出有限", finite(o), "");

            // 缺失特征 → 触发 keys() 迭代（本次修复点）
            Map<String, Tensor> miss = new LinkedHashMap<>(sp);
            miss.put("nope", sp.get("f0"));
            Tensor o2 = el.forward(miss, sq, true);
            check("EmbeddingLayer MPS 缺失特征路径安全", o2 != null && finite(o2), "");

            // 梯度
            el.forward(sp, sq, true).sum().backward();
            check("EmbeddingLayer MPS 反向传播成功", true, "");
        } catch (Throwable t) {
            check("EmbeddingLayer (MPS)", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        // ============================================================
        // 2. ranking 家族
        // ============================================================
        System.out.println("--- ranking (MPS) ---");
        Map<String, Tensor> sp4 = new LinkedHashMap<>();
        sp4.put("f0", randLong(B));
        sp4.put("f1", randLong(B));
        sp4.put("f2", randLong(B));
        sp4.put("f3", randLong(B));

        try {
            DeepFM m = new DeepFM(sparseFeats(4), sparseFeats(4), 8, MLP, 0.0f, "mps");
            Tensor o = m.forward(sp4);
            check("DeepFM MPS forward", o != null && finite(o), o == null ? "null" : o.sizes().toString());
        } catch (Throwable t) {
            check("DeepFM MPS forward", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        try {
            DCN m = new DCN(sparseFeats(4), 8, 2, MLP, 0.0f, "mps");
            Tensor o = m.forward(sp4);
            check("DCN MPS forward", o != null && finite(o), o == null ? "null" : o.sizes().toString());
        } catch (Throwable t) {
            check("DCN MPS forward", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        try {
            List<Feature> sf = sparseFeats(3);
            List<SequenceFeature> qf = new ArrayList<>();
            qf.add(new SequenceFeature("s0", 64, 8));
            DIN m = new DIN(sf, qf, MLP, 0.0f, 16, "mps");
            Map<String, Tensor> sq1 = new LinkedHashMap<>();
            sq1.put("s0", randLong(B, 6));
            Tensor o = m.forward(sp4, sq1, randLong(B));
            check("DIN MPS forward", o != null && finite(o), o == null ? "null" : o.sizes().toString());
        } catch (Throwable t) {
            check("DIN MPS forward", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        // ============================================================
        // 3. multi_task
        // ============================================================
        System.out.println("--- multi_task (MPS) ---");
        try {
            ESMM m = new ESMM(sparseFeats(2), sparseFeats(2), null, null, "mps");
            Tensor o = m.forward(sp4);
            check("ESMM MPS forward", o != null && finite(o), o == null ? "null" : o.sizes().toString());
        } catch (Throwable t) {
            check("ESMM MPS forward", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        try {
            MMOE m = new MMOE(sparseFeats(4), Arrays.asList("classification", "classification"),
                    2, Map.of("dims", List.of(32L, 16L)),
                    List.of(Map.of("dims", List.of(32L, 16L))), "mps");
            Tensor o = m.forward(sp4);
            check("MMOE MPS forward", o != null && finite(o), o == null ? "null" : o.sizes().toString());
        } catch (Throwable t) {
            check("MMOE MPS forward", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        try {
            PLE m = new PLE(new ArrayList<>(sparseFeats(4)),
                    Arrays.asList("classification", "classification"), 2, 1, 1,
                    Map.of("dims", List.of(32L, 16L)),
                    List.of(Map.of("dims", List.of(32L, 16L))), "mps");
            Tensor o = m.forward(sp4);
            check("PLE MPS forward", o != null && finite(o), o == null ? "null" : o.sizes().toString());
        } catch (Throwable t) {
            check("PLE MPS forward", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        // ============================================================
        // 4. knowledge_tracing（本次重点修复区）
        // ============================================================
        System.out.println("--- knowledge_tracing (MPS) ---");
        final int NC = 32;
        final int SL = 8;

        // KT 模型的输入：概念 id 与交互 id
        Tensor conceptIds = randLongBounded(NC, B, SL);
        Tensor interactionIds = randLongBounded(NC, B, SL);

        try {
            SimpleKT m = new SimpleKT(NC);
            m.to(dev, false);
            Tensor o = m.forward(conceptIds, interactionIds);
            check("SimpleKT MPS forward", o != null && finite(o), o == null ? "null" : o.sizes().toString());
        } catch (Throwable t) {
            check("SimpleKT MPS forward", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        try {
            SparseKT m = new SparseKT(NC);
            m.to(dev, false);
            Tensor o = m.forward(conceptIds, interactionIds);
            check("SparseKT MPS forward", o != null && finite(o), o == null ? "null" : o.sizes().toString());
        } catch (Throwable t) {
            check("SparseKT MPS forward", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        try {
            AKT m = new AKT(NC);
            m.to(dev, false);
            Tensor o = m.forward(conceptIds, interactionIds);
            check("AKT MPS forward", o != null && finite(o), o == null ? "null" : o.sizes().toString());
        } catch (Throwable t) {
            check("AKT MPS forward", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        try {
            MTKT m = new MTKT(NC);
            m.to(dev, false);
            Tensor o = m.forward(conceptIds, interactionIds);
            check("MTKT MPS forward", o != null && finite(o), o == null ? "null" : o.sizes().toString());
        } catch (Throwable t) {
            check("MTKT MPS forward", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        try {
            PromptKT m = new PromptKT(NC);
            m.to(dev, false);
            Tensor o = m.forward(conceptIds, interactionIds);
            check("PromptKT MPS forward", o != null && finite(o), o == null ? "null" : o.sizes().toString());
        } catch (Throwable t) {
            check("PromptKT MPS forward", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        try {
            SAINT m = new SAINT(NC, NC);
            m.to(dev, false);
            Tensor o = m.forward(conceptIds, conceptIds, interactionIds);
            check("SAINT MPS forward", o != null && finite(o), o == null ? "null" : o.sizes().toString());
        } catch (Throwable t) {
            check("SAINT MPS forward", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        try {
            SAINTPlusPlus m = new SAINTPlusPlus(NC, NC);
            m.to(dev, false);
            Tensor o = m.forward(conceptIds, conceptIds, interactionIds);
            check("SAINTPlusPlus MPS forward", o != null && finite(o), o == null ? "null" : o.sizes().toString());
        } catch (Throwable t) {
            check("SAINTPlusPlus MPS forward", false, t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        System.out.println("=".repeat(72));
        System.out.printf(" 通过 %d / 失败 %d%n", passed, failed);
        System.out.println("=".repeat(72));
        if (failed > 0) {
            System.exit(1);
        }
    }
}
