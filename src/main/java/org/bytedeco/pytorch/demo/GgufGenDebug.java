/*
 * GGUF 生成调试：把原始 token / 文本 / logits 全部打出来。
 *
 * 用途：定位「生成文本为空」的问题 —— 是模型算错（token 全是
 * 同一个 id）还是 decode 有问题。
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.llm.llamacpp.GgufModelLoader;
import org.bytedeco.pytorch.llm.llamacpp.LlamaKvCache;
import org.bytedeco.pytorch.llm.llamacpp.LlamaModel;
import org.bytedeco.pytorch.llm.llamacpp.model.LlamaTransformer;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public final class GgufGenDebug {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of("/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path ggufFile = Path.of("/Volumes/helen/tools/gengguf/Qwen__Qwen3-0.6B/model.gguf");

        FastTokenizer tok = FastTokenizer.fromDirectory(modelDir);
        ChatTemplate ct = ChatTemplate.detect(modelDir, null);
        if (ct != null) ct.disableThinking(true);

        LlamaModel lm = GgufModelLoader.load(ggufFile.toFile(), true)
                .floatCacheBudget(48L * 1024L * 1024L);
        System.out.println("arch=" + lm.hparams().architecture()
                + " nEmbd=" + lm.hparams().nEmbd()
                + " nHead=" + lm.hparams().nHead()
                + " nHeadKv=" + lm.hparams().nHeadKv()
                + " headDim=" + lm.hparams().headDim()
                + " nLayer=" + lm.hparams().nLayer()
                + " nVocab=" + lm.hparams().nVocab()
                + " nRot=" + lm.hparams().nRot());

        String q = "什么是通货膨胀？";
        String prompt = ct != null
                ? ct.applyPrompt(List.of(Map.of("role", "user", "content", q)), true)
                : q;
        int[] ids = tok.encode(prompt, false).ids();
        System.out.println("prompt len=" + ids.length);

        int nCtx = 512;
        LlamaTransformer tr = new LlamaTransformer(lm, nCtx).cacheBudget(48L * 1024L * 1024L);
        LlamaKvCache kv = new LlamaKvCache(lm.hparams(), nCtx);

        float[] logits = null;
        for (int p = 0; p < ids.length; p++) {
            logits = tr.logits(ids[p], p, kv);
        }
        System.out.println("prefill done, logits=" + (logits == null ? "null" : logits.length));

        List<Integer> gen = new ArrayList<>();
        int pos = ids.length;
        for (int step = 0; step < 16; step++) {
            int best = 0;
            for (int i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
            gen.add(best);
            System.out.println("  step " + step + " -> " + best
                    + " logit=" + String.format("%.4f", logits[best]));
            logits = tr.logits(best, pos++, kv);
        }
        int[] arr = gen.stream().mapToInt(Integer::intValue).toArray();
        System.out.println("token ids = " + java.util.Arrays.toString(arr));
        System.out.println("decoded    = [" + tok.decode(arr, true) + "]");
        System.out.println("decoded(sk) = [" + tok.decode(arr, false) + "]");
    }
}
