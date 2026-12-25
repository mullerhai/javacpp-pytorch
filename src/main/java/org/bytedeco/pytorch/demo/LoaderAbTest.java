package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.global.torch;

/**
 * A/B：<b>同一个模型、同一段 forward 循环</b>，只换加载器（native vs vllm）。
 *
 * <p>目的：定位「native 比 vllm 慢 2.6 倍」到底是加载器的副作用，
 * 还是 bench 循环的差异。</p>
 *
 * <p>关键：两个加载器建出来的模型<b>结构完全相同</b>（同一个
 * {@code AutoModelForCausalLM.fromLocal}），唯一差别是后端资源
 * （native = DenseKvCache(2048)，vllm = CacheEngine/BlockPool）。</p>
 */
public class LoaderAbTest {

    public static void main(String[] args) throws Exception {
        String dir = "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";

        System.out.println("=== 加载器 A/B（相同模型 + 相同 forward 循环）===");

        for (String backend : new String[]{"native", "vllm", "sglang", "strata", "tensorfold"}) {
            ModelLoader loader = ModelLoader.forBackend(backend, java.nio.file.Path.of(dir), "mps");
            ModelLoader.LoadedModel loaded = loader.load();
            try {
                var model = (org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM)
                        loaded.model();

                // 统一的 KV cache（几何由 resolveKvCacheHeads 决定）
                int cacheHeads = ModelLoader.resolveKvCacheHeads(model, loaded.config());
                var kv = new org.bytedeco.pytorch.llm.kvcache.DenseKvCache(
                        loaded.config().numHiddenLayers(), cacheHeads,
                        loaded.config().headDim(), 560, loaded.device(), torch.kBFloat16());

                double prefill = 0, decode = 0;
                {
                    org.bytedeco.pytorch.Device dev = loaded.device();
                    Tensor ids = torch.tensor(new long[][]{{1, 2, 3, 4, 5}})
                            .to(dev, torch.kLong());
                    // prefill
                    for (int i = 0; i < 3; i++) {
                        model.forwardCached(ids, 0, null, null);
                        torch.synchronizeDevice((byte) 0);
                    }
                    long t0 = System.nanoTime();
                    for (int i = 0; i < 5; i++) {
                        model.forwardCached(ids, 0, null, null);
                        torch.synchronizeDevice((byte) 0);
                    }
                    prefill = (System.nanoTime() - t0) / 1e6 / 5;
                }
                {
                    // decode：走 KV cache 路径
                    long pos = 5;
                    Tensor one = torch.tensor(new long[][]{{6}})
                            .to(loaded.device(), torch.kLong());
                    for (int i = 0; i < 5; i++) {
                        var r = model.forwardCached(one, pos, kv.rawKViews(), kv.rawVViews());
                        kv.advance(1);
                        pos++;
                        r.logits().argmax(new org.bytedeco.pytorch.LongOptional(-1L), false)
                                .item().toLong();
                        torch.synchronizeDevice((byte) 0);
                    }
                    int iters = 20;
                    long t0 = System.nanoTime();
                    for (int i = 0; i < iters; i++) {
                        var r = model.forwardCached(one, pos, kv.rawKViews(), kv.rawVViews());
                        kv.advance(1);
                        pos++;
                        r.logits().argmax(new org.bytedeco.pytorch.LongOptional(-1L), false)
                                .item().toLong();
                        torch.synchronizeDevice((byte) 0);
                    }
                    decode = (System.nanoTime() - t0) / 1e6 / iters;
                }

                System.out.printf("  %-11s prefill %6.2f ms | decode %6.2f ms/step (%.1f tok/s)%n",
                        backend, prefill, decode, 1000 / decode);
            } finally {
                loaded.close();
            }
        }
    }
}
