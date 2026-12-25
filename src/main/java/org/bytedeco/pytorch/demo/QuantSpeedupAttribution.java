package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.loading.NativeModelLoader;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;

/**
 * 对比 BF16 与 INT8/INT4 模型在 MPS 上的真实解码性能，并给出详细归因。
 *
 * <p>用来回答用户的问题：「量化后为什么没有提速？」</p>
 */
public class QuantSpeedupAttribution {

    public static void main(String[] args) throws Exception {
        String base = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        String int8 = args.length > 1 ? args[1]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8";
        String int4 = args.length > 2 ? args[2]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int4";

        System.out.println("=== 量化提速归因 (MPS) ===");

        run("BF16", base);
        run("INT8", int8);
        run("INT4", int4);
    }

    private static void run(String label, String dir) throws Exception {
        System.out.println();
        System.out.println("---------- " + label + " (" + dir + ") ----------");
        long t0 = System.nanoTime();
        NativeModelLoader loader = new NativeModelLoader(
                java.nio.file.Path.of(dir), "mps",
                org.bytedeco.pytorch.global.torch.kBFloat16());
        ModelLoader.LoadedModel m = loader.load();
        long loadMs = (System.nanoTime() - t0) / 1000000L;
        System.out.printf("  加载耗时: %d ms%n", loadMs);
        System.out.println("  " + m.stats());

        Qwen3ForCausalLM model = (Qwen3ForCausalLM) m.model();
        FastTokenizer tok = m.tokenizer();

        int[] ids = tok.encodeToIds("<|im_start|>user\n用一句话解释什么是量子计算。<|im_end|>\n<|im_start|>assistant\n", false);
        System.out.printf("  prompt tokens = %d%n", ids.length);

        // 预热
        for (int i = 0; i < 5; i++) {
            ModelLoader.LoadedModel mm = null;
            decodeOne(model, ids);
        }

        int N = 30;
        long t1 = System.nanoTime();
        for (int i = 0; i < N; i++) decodeOne(model, ids);
        org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0);
        double ms = (System.nanoTime() - t1) / 1e6 / N;
        System.out.printf("  解码: %.3f ms/token  →  %.1f tok/s%n", ms, 1000 / ms);

        m.close();
    }

    /** 跑一次完整生成（prefill + 若干 decode），返回耗时。 */
    private static void decodeOne(Qwen3ForCausalLM model, int[] ids) {
        org.bytedeco.pytorch.llm.kvcache.DenseKvCache kv =
                new org.bytedeco.pytorch.llm.kvcache.DenseKvCache(
                        28, 16, 128, 2048,
                        new Device(org.bytedeco.pytorch.global.torch.kMPS()),
                        org.bytedeco.pytorch.global.torch.kBFloat16());
        try {
            org.bytedeco.pytorch.Tensor idT = org.bytedeco.pytorch.global.torch.tensor(ids);
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    model.forwardCached(idT, 0, kv.rawKViews(), kv.rawVViews());
            kv.advance(ids.length);
            // 再解几个 token
            for (int step = 0; step < 8; step++) {
                org.bytedeco.pytorch.Tensor next =
                        r.logits().select(0, 0).select(0, r.logits().size(1) - 1).argmax();
                org.bytedeco.pytorch.Tensor nextUns = next.unsqueeze(0).unsqueeze(0);
                r = model.forwardCached(nextUns, kv.position(),
                        kv.rawKViews(), kv.rawVViews());
                kv.advance(1);
            }
        } finally {
            kv.close();
        }
    }
}
