/*
 * GGUF 产物诊断：加载 .gguf、跑一次前向、打印内存占用与真实报错。
 *
 * 关注点：
 *   1. 权重是懒加载还是整份解出来
 *   2. 前向是否成功
 *   3. 峰值堆占用
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.llm.llamacpp.GgufModelLoader;
import org.bytedeco.pytorch.llm.llamacpp.LlamaKvCache;
import org.bytedeco.pytorch.llm.llamacpp.LlamaModel;
import org.bytedeco.pytorch.llm.llamacpp.model.LlamaTransformer;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

public final class GgufDiagnose {

    public static void main(String[] args) throws Exception {
        Path gguf = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/gengguf/Qwen__Qwen3-0.6B/model.gguf");
        System.out.println("gguf = " + gguf + " exists=" + Files.exists(gguf)
                + " size=" + (Files.exists(gguf) ? Files.size(gguf) : 0));

        long t0 = System.currentTimeMillis();
        LlamaModel lm = GgufModelLoader.load(gguf.toFile(), true)
                .floatCacheBudget(128L * 1024L * 1024L);
        System.out.println("加载完成 " + (System.currentTimeMillis() - t0) + "ms");
        System.out.println("hparams: nEmbd=" + lm.hparams().nEmbd()
                + " nLayer=" + lm.hparams().nLayer()
                + " nHead=" + lm.hparams().nHead()
                + " nHeadKv=" + lm.hparams().nHeadKv()
                + " nFF=" + lm.hparams().nFF()
                + " nVocab=" + lm.hparams().nVocab()
                + " arch=" + lm.hparams().architecture());
        System.out.println("张量数 = " + lm.tensorCount());
        System.out.println("堆: used=" + (Runtime.getRuntime().totalMemory()
                - Runtime.getRuntime().freeMemory()) / 1024 / 1024 + "MB");

        // 看几个关键张量的名字
        int shown = 0;
        for (var e : lm.tensors().entrySet()) {
            if (shown++ < 12) {
                System.out.println("  tensor: " + e.getKey()
                        + " shape=" + Arrays.toString(e.getValue().shape)
                        + " ggmlType=" + e.getValue().ggmlType
                        + " nBytes=" + e.getValue().nBytes);
            }
        }

        System.out.println();
        System.out.println("=== 前向 ===");
        LlamaTransformer tr = new LlamaTransformer(lm, 2048)
                .cacheBudget(128L * 1024L * 1024L);
        LlamaKvCache kv = new LlamaKvCache(lm.hparams(), 2048);
        int[] ids = {106582, 31935, 81668};
        try {
            float[] logits = null;
            for (int i = 0; i < ids.length; i++) {
                logits = tr.logits(ids[i], i, kv);
                System.out.println("  step " + i + " logits[0..4]="
                        + Arrays.toString(Arrays.copyOf(logits, 5))
                        + " 堆=" + (Runtime.getRuntime().totalMemory()
                            - Runtime.getRuntime().freeMemory()) / 1024 / 1024 + "MB");
            }
            System.out.println("  ✓ 前向成功, logits 长度=" + logits.length);
            System.out.println("  权重缓存=" + tr.cacheBytes() / 1024 / 1024
                    + "MB, 反量化缓存=" + lm.floatCacheBytes() / 1024 / 1024 + "MB");
        } catch (Throwable t) {
            System.out.println("  ✗ 前向失败: " + t);
            Throwable c = t;
            while (c != null) {
                System.out.println("    cause: " + c.getClass().getName()
                        + " : " + c.getMessage());
                c = c.getCause();
            }
        }
    }
}
