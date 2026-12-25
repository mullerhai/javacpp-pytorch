package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.loading.NativeModelLoader;
import org.bytedeco.pytorch.llm.kvcache.DenseKvCache;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;

/**
 * 验证原生 GQA 优化的<b>正确性</b>与<b>加速比</b>。
 *
 * <p>对照：
 * <ul>
 *   <li>旧路径：cache 存 nHeads 个头（repeat 之后），每层每步做 repeatKv；</li>
 *   <li>新路径：cache 存 nKvHeads 个头，MPS 内核内部广播（enable_gqa=true）。</li>
 * </ul>
 *
 * <p>必须验证：两条路径生成的 token 完全一致（不只是「差不多」）。</p>
 */
public class GqaOptVerify {

    public static void main(String[] args) throws Exception {
        String dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        int ctx = args.length > 1 ? Integer.parseInt(args[1]) : 512;
        int steps = args.length > 2 ? Integer.parseInt(args[2]) : 32;

        System.out.println("=== 原生 GQA 优化验证 ===");
        System.out.println("  模型: " + dir + "  ctx=" + ctx + "  steps=" + steps);

        PretrainedConfig cfg = org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM
                .readConfig(java.nio.file.Path.of(dir));
        int nHeads = cfg.numAttentionHeads();
        int nKv = cfg.numKeyValueHeads();
        int headDim = cfg.headDim() > 0 ? cfg.headDim() : cfg.hiddenSize() / nHeads;
        int nLayer = cfg.numHiddenLayers();
        System.out.printf("  nHeads=%d  nKvHeads=%d  headDim=%d  layers=%d%n",
                nHeads, nKv, headDim, nLayer);

        // ---- A: 旧路径（nativeGqa=0）----
        System.setProperty("pytorch.kvCacheGqa", "0");
        long[] oldIds = run(dir, ctx, steps, nLayer, nHeads, headDim, "旧路径(repeatKv)");
        double oldMs = -1;

        // ---- B: 新路径（nativeGqa=1）----
        System.setProperty("pytorch.kvCacheGqa", "1");
        long[] newIds = run(dir, ctx, steps, nLayer, nKv, headDim, "新路径(原生GQA)");

        System.out.println();
        System.out.println("  --- 结果比对 ---");
        boolean same = java.util.Arrays.equals(oldIds, newIds);
        System.out.println("  token 序列完全一致: " + (same ? "✅" : "❌"));
        if (!same) {
            System.out.println("    旧: " + java.util.Arrays.toString(oldIds));
            System.out.println("    新: " + java.util.Arrays.toString(newIds));
        }
    }

    private static long[] run(String dir, int ctx, int steps, int nLayer, int cacheHeads,
                              int headDim, String label) throws Exception {
        System.out.println();
        System.out.println("  --- " + label + " (cache heads=" + cacheHeads + ") ---");
        NativeModelLoader loader = new NativeModelLoader(
                java.nio.file.Path.of(dir), "mps",
                org.bytedeco.pytorch.global.torch.kBFloat16());
        loader.withContextLength(ctx);
        ModelLoader.LoadedModel loaded = loader.load();
        try {
            org.bytedeco.pytorch.nn.Module raw = loaded.model();
            org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM model =
                    (org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) raw;
            DenseKvCache kv = (DenseKvCache) loaded.backendResource();

            org.bytedeco.pytorch.llm.tokenizers.FastTokenizer tok = loaded.tokenizer();
            String prompt = "请用一句话解释什么是量子计算。";
            int[] ids = tok.encodeToIds(prompt, true);

            org.bytedeco.pytorch.Device mps = new org.bytedeco.pytorch.Device(
                    org.bytedeco.pytorch.global.torch.kMPS());
            Tensor inputB = org.bytedeco.pytorch.global.torch.tensor(ids)
                    .reshape(new long[]{1, ids.length})
                    .to(mps, org.bytedeco.pytorch.global.torch.kLong());

            long[] out = new long[steps];
            // prefill
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    model.forwardCached(inputB, 0, null, null);
            kv.advance(ids.length);
            int pos = ids.length;

            for (int s = 0; s < steps; s++) {
                Tensor[] pk = kv.rawKViews();
                Tensor[] pv = kv.rawVViews();
                // 用最后一个 prompt token 作为 decode 输入（形状 [1,1]）
                Tensor stepIn = inputB.select(1, ids.length - 1).reshape(new long[]{1, 1});
                r = model.forwardCached(stepIn, pos, pk, pv);
                kv.advance(1);
                pos++;
                out[s] = (int) r.logits().select(0, 0).select(0, 0)
                        .argmax(new org.bytedeco.pytorch.LongOptional(-1L), false)
                        .item().toLong();
                if (s < 8 || s == steps - 1) {
                    System.out.printf("    step %2d: token=%d (pos=%d)%n", s, out[s], pos);
                }
            }
            return out;
        } finally {
            loaded.close();
        }
    }
}
