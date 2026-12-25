package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

/**
 * 判定：真实模型解码是<b>带宽受限</b>还是<b>算子受限</b>？
 *
 * <p>方法：改变「每 token 读的字节数」，看耗时如何变化。
 * 如果把权重从 bf16 换成 fp16（字节数相同）时间不变，
 * 把上下文长度拉长（KV 读取变多）时间线性增长 ⇒ 就是带宽受限。</p>
 *
 * <p>同时测 fp16 vs bf16（PyTorch MPS 上两者的 GEMV kernel 不同，
 * 实测 fp16 有时更快）。</p>
 */
public class BandwidthBoundProof {

    public static void main(String[] args) throws Exception {
        String dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";

        System.out.println("=== 真实模型：带宽受限判定 ===");

        for (String dt : new String[]{"bf16", "fp16"}) {
            System.out.println();
            System.out.println("  --- " + dt + " ---");
            org.bytedeco.pytorch.global.torch.ScalarType dtype =
                    dt.equals("fp16") ? torch.kHalf() : torch.kBFloat16();

            org.bytedeco.pytorch.llm.loading.ModelLoader loader =
                    org.bytedeco.pytorch.llm.loading.ModelLoader.forBackend("native",
                            java.nio.file.Path.of(dir), "mps");
            org.bytedeco.pytorch.llm.loading.ModelLoader.LoadedModel loaded = loader.load();
            try {
                var model = (org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM)
                        loaded.model();
                int cacheHeads = org.bytedeco.pytorch.llm.loading.ModelLoader
                        .resolveKvCacheHeads(model, loaded.config());

                // 不同上下文长度 → 每 token 读的 KV 字节数不同
                for (int ctx : new int[]{64, 256, 1024, 4096}) {
                    var kv = new org.bytedeco.pytorch.llm.kvcache.DenseKvCache(
                            loaded.config().numHiddenLayers(), cacheHeads,
                            loaded.config().headDim(), ctx + 64,
                            loaded.device(), dtype);

                    Tensor one = torch.tensor(new long[][]{{6}})
                            .to(loaded.device(), torch.kLong());
                    long pos = ctx;
                    // warmup + 推进到 ctx
                    for (int i = 0; i < 3; i++) {
                        model.forwardCached(one, pos, kv.rawKViews(), kv.rawVViews());
                        kv.advance(1);
                        pos++;
                    }
                    torch.synchronizeDevice((byte) 0);

                    int iters = 30;
                    long t0 = System.nanoTime();
                    for (int i = 0; i < iters; i++) {
                        var r = model.forwardCached(one, pos, kv.rawKViews(), kv.rawVViews());
                        kv.advance(1);
                        pos++;
                        r.logits().argmax(new org.bytedeco.pytorch.LongOptional(-1L), false)
                                .item().toLong();
                    }
                    torch.synchronizeDevice((byte) 0);
                    double ms = (System.nanoTime() - t0) / 1e6 / iters;

                    // 估算每 token 读取量
                    long nonEmbed = 337_600_000L;
                    long weightBytes = nonEmbed * (dt.equals("fp16") ? 2 : 2);
                    long kvBytes = (long) loaded.config().numHiddenLayers()
                            * cacheHeads * ctx * loaded.config().headDim() * 2 * 2;
                    long totalBytes = weightBytes + kvBytes;
                    System.out.printf("    ctx=%5d  %6.2f ms/step  读 ~%5.0f MB  →  %5.1f GB/s  (%.0f tok/s)%n",
                            ctx, ms, totalBytes / 1e6, totalBytes / (ms / 1000.0) / 1e9,
                            1000 / ms);
                }
            } finally {
                loaded.close();
            }
        }
    }
}
