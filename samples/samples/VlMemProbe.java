/*
 * 精确定位 MPS 上第二次前向崩溃的位置。
 *
 * 用法：
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VlMemProbe [checkpoint目录]
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.AutoModelForMultimodalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration;

import java.nio.file.Path;

/**
 * ★ 逐步诊断 MPS 上的多模态推理内存。
 *
 * <p>每一步都打印进程 RSS 和被 pin 的文件映射数，
 * 这样能看出是哪一步把 16GB 撑爆的。</p>
 */
public class VlMemProbe {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0]
                : System.getProperty("user.home") + "/.cache/huggingface/hub/"
                + "models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/dl-1794152916676");

        System.out.println("=== Qwen2.5-VL MPS 内存逐步诊断 ===");
        System.out.println("模型目录: " + dir);
        step("加载前");

        AutoModelForMultimodalLM.LoadOptions opts = new AutoModelForMultimodalLM.LoadOptions();
        opts.strict = false;
        opts.device = "mps";

        long t0 = System.currentTimeMillis();
        AutoModelForMultimodalLM.Bundle bundle = AutoModelForMultimodalLM.fromDirectory(dir, opts);
        System.out.println("加载耗时 = " + (System.currentTimeMillis() - t0) + " 毫秒");
        step("加载后");

        QwenVLForConditionalGeneration vl = (QwenVLForConditionalGeneration) bundle.model();

        long[] ids = new long[70];
        for (int i = 0; i < ids.length; i++) ids[i] = i;
        Tensor idsT = org.bytedeco.pytorch.global.torch.tensor(ids).reshape(new long[]{1, 70});

        System.out.println("\n--- 第 1 次前向：带图 ---");
        int imgSize = 224;
        float[] px = new float[3 * imgSize * imgSize];
        for (int i = 0; i < px.length; i++) px[i] = (i % 255) / 255f;
        Tensor img = org.bytedeco.pytorch.llm.vllm.multimodal.encoders.ImagePreprocess
                .fromFloatArray(px, 3, imgSize, imgSize);
        var out = bundle.processor().process(
                org.bytedeco.pytorch.llm.transformers.processor.Processor.ProcessingInput
                        .ofImages("<|vision_start|><|image_pad|><|vision_end|>你好",
                                java.util.List.of(img)));
        step("处理器完成");

        long t1 = System.currentTimeMillis();
        Tensor lg1 = vl.forwardNoGrad(idsT, null, out.pixelValues(), out.imageGridTHW());
        System.out.println("第 1 次前向 ok，耗时 " + (System.currentTimeMillis() - t1) + " 毫秒"
                + "  logits=" + java.util.Arrays.toString(lg1.shape()));
        step("第 1 次前向后");

        System.out.println("\n--- 关闭 logits 并清理 MPS 缓存 ---");
        lg1.close();
        try {
            org.bytedeco.pytorch.global.torch.emptyCache();
        } catch (Throwable t) {
            System.out.println("emptyCache 失败: " + t);
        }
        step("清理后");

        System.out.println("\n--- 第 2 次前向：纯文本 ---");
        long t2 = System.currentTimeMillis();
        Tensor lg2 = vl.forwardNoGrad(idsT, null, null, null);
        System.out.println("第 2 次前向 ok，耗时 " + (System.currentTimeMillis() - t2) + " 毫秒"
                + "  logits=" + java.util.Arrays.toString(lg2.shape()));
        step("第 2 次前向后");
        lg2.close();

        System.out.println("\n--- 第 3 次前向：带图（复用缓存路径）---");
        long t3 = System.currentTimeMillis();
        Tensor lg3 = vl.forwardNoGrad(idsT, null, out.pixelValues(), out.imageGridTHW());
        System.out.println("第 3 次前向 ok，耗时 " + (System.currentTimeMillis() - t3) + " 毫秒");
        step("第 3 次前向后");
        lg3.close();

        System.out.println("\n=== 诊断完成 ===");
    }

    static void step(String label) {
        System.out.printf("  [%s] RSS=%s MiB  被 pin 的映射=%d%n",
                label, rss(), pinCount());
    }

    static int pinCount() {
        try {
            return org.bytedeco.pytorch.data.safetensors.SafeTensors.pinnedMapCount();
        } catch (Throwable t) {
            return -1;
        }
    }

    static String rss() {
        try {
            Process p = new ProcessBuilder("ps", "-o", "rss=", "-p",
                    String.valueOf(ProcessHandle.current().pid())).start();
            java.io.BufferedReader r = new java.io.BufferedReader(
                    new java.io.InputStreamReader(p.getInputStream()));
            String line = r.readLine();
            if (line != null) return String.valueOf(Long.parseLong(line.trim()) / 1024);
        } catch (Exception ignored) {
        }
        return "?";
    }
}
