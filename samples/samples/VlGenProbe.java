/*
 * 单独验证 E 阶段：端到端多模态生成（KV 缓存路径）。
 *
 * 用法：
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VlGenProbe [checkpoint目录]
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.AutoModelForMultimodalLM;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;

import java.nio.file.Path;
import java.util.List;

/**
 * ★ 只跑生成，不跑前面的验证步骤 —— 排除额外内存占用的干扰。
 */
public class VlGenProbe {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0]
                : System.getProperty("user.home") + "/.cache/huggingface/hub/"
                + "models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/dl-1794152916676");

        System.out.println("=== Qwen2.5-VL MPS 端到端生成 ===");
        System.out.println("模型目录: " + dir);

        AutoModelForMultimodalLM.LoadOptions opts = new AutoModelForMultimodalLM.LoadOptions();
        opts.strict = false;
        opts.device = "mps";

        long t0 = System.currentTimeMillis();
        AutoModelForMultimodalLM.Bundle bundle = AutoModelForMultimodalLM.fromDirectory(dir, opts);
        System.out.println("加载耗时 = " + (System.currentTimeMillis() - t0) + " 毫秒");
        System.out.flush();

        int imgSize = 224;
        float[] px = new float[3 * imgSize * imgSize];
        for (int i = 0; i < px.length; i++) px[i] = (i % 255) / 255f;
        Tensor img = org.bytedeco.pytorch.llm.vllm.multimodal.encoders.ImagePreprocess
                .fromFloatArray(px, 3, imgSize, imgSize);

        GenerationConfig g = GenerationConfig.builder().maxNewTokens(16).doSample(false).build();

        System.out.println("--- 开始生成 ---");
        System.out.flush();
        long t1 = System.currentTimeMillis();
        String text = bundle.generateMultimodal(
                "<|vision_start|><|image_pad|><|vision_end|>描述这张图片。",
                List.of(img), g);
        long ms = System.currentTimeMillis() - t1;

        System.out.println("--- 生成完成 (" + ms + " 毫秒) ---");
        System.out.println("输出: " + text);
        System.out.flush();
    }
}
