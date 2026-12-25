package org.bytedeco.pytorch.recommend.benchmarks;

import java.lang.reflect.Field;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.basic.layers.MLP;

/** 逐步打印 MMOE 每个 expert 的分派与形状，定位「32 而非 128」的来源。 */
public final class MMOEDispatchProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        for (int round = 0; round < 6; round++) {
            System.out.println("########## round " + round + " ##########");
            try {
                run();
            } catch (Throwable t) {
                System.out.println("  !! 失败: " + t);
                StackTraceElement[] st = t.getStackTrace();
                for (int i = 0; i < Math.min(6, st.length); i++) {
                    System.out.println("     at " + st[i]);
                }
            }
        }
    }

    @SuppressWarnings("unchecked")
    static void run() throws Exception {
        List<Feature> feats = new java.util.ArrayList<>();
        for (int i = 0; i < 4; i++) {
            feats.add(new SparseFeature("f" + i, 100, 8));
        }
        org.bytedeco.pytorch.recommend.models.multi_task.MMOE mmoe =
                new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                        feats, List.of("classification", "classification"), 2,
                        java.util.Collections.emptyMap(),
                        java.util.Collections.emptyList(), "cpu");

        // ---- 1) 检查 MMOE 自身的 experts 字段 ----
        Field ef = mmoe.getClass().getDeclaredField("experts");
        ef.setAccessible(true);
        ModuleListImpl experts = (ModuleListImpl) ef.get(mmoe);
        System.out.println("  experts.size=" + experts.size());

        // ---- 2) 拿到 embedX ----
        Field embF = mmoe.getClass().getDeclaredField("embedding");
        embF.setAccessible(true);
        Object embedding = embF.get(mmoe);

        Map<String, Tensor> x = new LinkedHashMap<>();
        for (int i = 0; i < feats.size(); i++) {
            x.put("f" + i, org.bytedeco.pytorch.global.torch.randint(
                    10L, new long[]{4},
                    new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long))));
        }

        // embedding.forward(x, emptyMap, true)
        java.lang.reflect.Method embFwd = embedding.getClass()
                .getMethod("forward", Map.class, Map.class, boolean.class);
        Tensor embedX = (Tensor) embFwd.invoke(embedding, x,
                java.util.Collections.emptyMap(), true);
        System.out.println("  embedX shape=" + Arrays.toString(embedX.shape()));

        // ---- 3) 逐个 expert 打印分派结果 ----
        for (int ei = 0; ei < experts.size(); ei++) {
            Module raw = experts.get(ei);
            Module rec = ModuleAsHelper.recover(raw);
            Module recT = ModuleAsHelper.recoverTyped(raw);
            System.out.println("  expert[" + ei + "] raw=" + raw.getClass().getSimpleName()
                    + " addr=" + raw.address()
                    + " id=" + raw.moduleObjectId()
                    + " | recover=" + rec.getClass().getSimpleName()
                    + " | recoverTyped=" + recT.getClass().getSimpleName());
            if (rec instanceof MLP) {
                MLP mlp = (MLP) rec;
                System.out.println("      MLP 是同一个 Java 对象? " + (mlp == rec));
                // 打印 MLP 内部 sequential 的子层
                Field sf = MLP.class.getDeclaredField("sequential");
                sf.setAccessible(true);
                Module seq = (Module) sf.get(mlp);
                System.out.println("      sequential addr=" + seq.address()
                        + " id=" + seq.moduleObjectId()
                        + " children=" + seq.children().size());
                for (int ci = 0; ci < seq.children().size(); ci++) {
                    Module child = seq.children().get(ci);
                    Module ct = ModuleAsHelper.recoverTyped(child);
                    System.out.println("        child[" + ci + "] raw="
                            + child.getClass().getSimpleName()
                            + " addr=" + child.address()
                            + " -> " + ct.getClass().getSimpleName()
                            + " addr=" + ct.address());
                }
            }
            try {
                Tensor out = raw.forward(embedX);
                System.out.println("      raw.forward(embedX) = " + Arrays.toString(out.shape())
                        + "   (应为 [4,128])");
            } catch (Throwable t) {
                System.out.println("      raw.forward FAILED: " + t);
            }
        }
    }
}
