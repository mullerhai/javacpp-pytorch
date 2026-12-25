package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.global.torch;

/**
 * 逐 step 计时：int8 vs bf16，同一个生成循环。
 *
 * <p>目的是定位 int8 慢在哪一步：prefill？decode？argmax？</p>
 */
public class Int8StepTiming {

    public static void main(String[] args) throws Exception {
        String[] dirs = {"/Volumes/helen/tools/models/Qwen__Qwen3-0.6B",
                "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8",
                "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int4"};

        for (String dir : dirs) {
            String tag = dir.contains("int8") ? "int8" : dir.contains("int4") ? "int4" : "bf16";
            System.out.println();
            System.out.println("=== " + tag + " ===");
            ModelLoader loader = ModelLoader.forBackend("native", java.nio.file.Path.of(dir), "mps");
            ModelLoader.LoadedModel loaded = loader.load();
            try {
                var model = (org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM)
                        loaded.model();
                int cacheHeads = ModelLoader.resolveKvCacheHeads(model, loaded.config());
                var kv = new org.bytedeco.pytorch.llm.kvcache.DenseKvCache(
                        loaded.config().numHiddenLayers(), cacheHeads,
                        loaded.config().headDim(), 560, loaded.device(), torch.kBFloat16());

                // prompt: 32 token
                long[] ids = new long[32];
                for (int i = 0; i < 32; i++) ids[i] = 1000 + i;
                Tensor prompt = torch.tensor(new long[][]{ids})
                        .to(loaded.device(), torch.kLong());
                Tensor one = torch.tensor(new long[][]{{9999}})
                        .to(loaded.device(), torch.kLong());

                // ---- prefill ----
                long t0 = System.nanoTime();
                var r0 = model.forwardCached(prompt, 0, null, null);
                torch.synchronizeDevice((byte) 0);
                double prefillMs = (System.nanoTime() - t0) / 1e6;

                // ---- decode 逐步计时 ----
                long pos = 32;
                kv.ensureCapacity(1);
                for (int i = 0; i < 40; i++) {
                    long ta = System.nanoTime();
                    var r = model.forwardCached(one, pos, kv.rawKViews(), kv.rawVViews());
                    torch.synchronizeDevice((byte) 0);
                    long tb = System.nanoTime();
                    kv.advance(1);
                    pos++;
                    int next = (int) r.logits().select(0, 0).select(0, 0)
                            .argmax(new org.bytedeco.pytorch.LongOptional(-1L), false)
                            .item().toLong();
                    long tc = System.nanoTime();
                    if (i < 3 || i % 10 == 0 || i == 39) {
                        System.out.printf("    step %2d: forward %7.2f ms | argmax %6.2f ms%n",
                                i, (tb - ta) / 1e6, (tc - tb) / 1e6);
                    }
                }
                System.out.printf("    prefill: %.2f ms (32 tok)%n", prefillMs);
            } finally {
                loaded.close();
            }
        }
    }
}
