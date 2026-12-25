/*
 * GGUF ↔ eager 逐 token 对齐诊断。
 *
 * <p>目的：把「前向算错」和「KV cache 增量解码算错」区分开。</p>
 *
 * <p>做法：
 *   1. 用同一段 prompt，两边都算，逐位置比 logits 的 cosine / top1；
 *   2. eager 用整段前向（一次性），GGUF 用 KV cache 逐 token 增量 ——
 *      两者应该逐位置一致。如果第 0 个位置就不一致 → 前向有问题；
 *      如果前几个一致、后面漂移 → KV cache 有问题。</p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.llamacpp.GgufModelLoader;
import org.bytedeco.pytorch.llm.llamacpp.LlamaKvCache;
import org.bytedeco.pytorch.llm.llamacpp.LlamaModel;
import org.bytedeco.pytorch.llm.llamacpp.model.LlamaTransformer;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

public final class GgufAlignDebug {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of("/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path ggufFile = Path.of("/Volumes/helen/tools/gengguf/Qwen__Qwen3-0.6B/model.gguf");
        boolean useChat = args.length == 0 || !"--raw".equals(args[0]);

        FastTokenizer tok = FastTokenizer.fromDirectory(modelDir);
        ChatTemplate ct = ChatTemplate.detect(modelDir, null);
        if (ct != null) ct.disableThinking(true);

        String q = "什么是通货膨胀？";
        String prompt = (ct != null && useChat)
                ? ct.applyPrompt(List.of(Map.of("role", "user", "content", q)), true)
                : q;
        int[] ids = tok.encode(prompt, false).ids();
        System.out.println("prompt len=" + ids.length + " (chat=" + useChat + ")");

        // ---------- eager 整段前向 ----------
        var lopt = new org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM.LoadOptions();
        lopt.device = "cpu";
        var bundle = org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM
                .fromDirectory(modelDir, lopt);
        var model = bundle.model();
        model.eval();
        Tensor t = org.bytedeco.pytorch.global.torch.tensor(ids)
                .reshape(new long[]{1, ids.length})
                .to(new org.bytedeco.pytorch.Device(
                        org.bytedeco.pytorch.global.torch.DeviceType.CPU),
                        org.bytedeco.pytorch.global.torch.ScalarType.Long);
        Tensor eLogits = model.forward(t);
        float[][] eager = new float[ids.length][];
        for (int i = 0; i < ids.length; i++) {
            Tensor row = eLogits.select(1, i).select(0, 0)
                    .to(org.bytedeco.pytorch.global.torch.ScalarType.Float).contiguous();
            eager[i] = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(row);
        }
        System.out.println("eager top1 last = " + argmax(eager[ids.length - 1]));

        // ---------- GGUF 逐 token 增量 ----------
        LlamaModel lm = GgufModelLoader.load(ggufFile.toFile(), true)
                .floatCacheBudget(48L * 1024L * 1024L);
        int nCtx = 512;
        LlamaTransformer tr = new LlamaTransformer(lm, nCtx).cacheBudget(48L * 1024L * 1024L);
        LlamaKvCache kv = new LlamaKvCache(lm.hparams(), nCtx);

        System.out.println("pos  cosine   ggufTop1  eagerTop1  match");
        double[] cos = new double[ids.length];
        for (int i = 0; i < ids.length; i++) {
            float[] g = tr.logits(ids[i], i, kv);
            cos[i] = cosine(g, eager[i]);
            int gt = argmax(g), et = argmax(eager[i]);
            System.out.printf("  %2d  %.5f  %8d  %9d  %s%n",
                    i, cos[i], gt, et, gt == et ? "✓" : "✗");
        }
        System.out.printf("mean cosine = %.5f%n", mean(cos));

        // ---------- 从最后一个位置贪心生成 12 个 token ----------
        System.out.println("\n--- greedy from GGUF ---");
        float[] lg = tr.logits(ids[ids.length - 1], ids.length - 1,
                new LlamaKvCache(lm.hparams(), nCtx));
        StringBuilder sb = new StringBuilder();
        for (int step = 0; step < 12; step++) {
            int next = argmax(lg);
            sb.append(next).append(' ');
            lg = tr.logits(next, ids.length + step, kv);
        }
        System.out.println("ids = " + sb);
    }

    private static double mean(double[] a) {
        double s = 0;
        for (double x : a) s += x;
        return s / a.length;
    }

    private static int argmax(float[] a) {
        int b = 0;
        for (int i = 1; i < a.length; i++) if (a[i] > a[b]) b = i;
        return b;
    }

    private static double cosine(float[] a, float[] b) {
        int n = Math.min(a.length, b.length);
        double d = 0, na = 0, nb = 0;
        for (int i = 0; i < n; i++) {
            d += (double) a[i] * b[i];
            na += (double) a[i] * a[i];
            nb += (double) b[i] * b[i];
        }
        if (na == 0 || nb == 0) return 0;
        return d / (Math.sqrt(na) * Math.sqrt(nb));
    }
}
