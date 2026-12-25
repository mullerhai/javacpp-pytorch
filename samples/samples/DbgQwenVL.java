package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForMultimodalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

/** 诊断：分词器 / chat 模板 / 模型前向 哪一环出问题。 */
public class DbgQwenVL {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : "models/Qwen_Qwen2.5-VL-3B-Instruct");
        String device = args.length > 1 ? args[1] : "mps";
        String prompt = "用一句话介绍一下你自己，然后说明你能做什么。";

        FastTokenizer tok = FastTokenizer.fromDirectory(dir);
        System.out.println("vocabSize=" + tok.vocabSize());

        // 1) 纯分词器 round-trip
        String[] probes = {"你好，世界", "Hello, world!", "用一句话介绍一下你自己。", "391", "def is_palindrome(s):"};
        for (String p : probes) {
            var enc = tok.encode(p, false);
            String back = tok.decode(enc.ids(), false);
            System.out.println("  ENC [" + p + "] -> " + enc.ids().length + " ids, decode=[" + back + "]");
            System.out.println("       tokens=" + tok.convertIdsToTokens(enc.ids()));
        }

        // 2) chat 模板
        String chat = tok.chatTemplate() != null ? tok.chatTemplate() : null;
        System.out.println("specials: vision_start=" + tok.tokenToId("<|vision_start|>")
                + " image_pad=" + tok.tokenToId("<|image_pad|>")
                + " vision_end=" + tok.tokenToId("<|vision_end|>")
                + " video_pad=" + tok.tokenToId("<|video_pad|>")
                + " im_end=" + tok.tokenToId("<|im_end|>")
                + " eos=" + tok.tokenToId("<|endoftext|>"));

        AutoModelForMultimodalLM.LoadOptions opts = new AutoModelForMultimodalLM.LoadOptions();
        opts.strict = false;
        opts.device = device;
        opts.bindMode = org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.BindMode.ZERO_COPY;
        long t0 = System.currentTimeMillis();
        AutoModelForMultimodalLM.Bundle bundle = AutoModelForMultimodalLM.fromDirectory(dir, opts);
        System.out.println("load = " + (System.currentTimeMillis() - t0) / 1000.0 + " s");

        String rendered = bundle.chatTemplate().applyMultimodal(
                List.of(Map.of("role", "user", "content", prompt)), true);
        System.out.println("CHAT TEMPLATE:\n" + rendered);

        var enc = tok.encode(rendered, false);
        System.out.println("chat ids len=" + enc.ids().length + " first10="
                + java.util.Arrays.toString(java.util.Arrays.copyOf(enc.ids(), 10)));

        QwenVLForConditionalGeneration vl = (QwenVLForConditionalGeneration) bundle.model();
        Tensor ids = org.bytedeco.pytorch.global.torch.tensor(
                new long[][]{toLong(enc.ids())});
        long t1 = System.currentTimeMillis();
        Tensor logits = vl.forward(ids, null, null, null);
        System.out.println("forward = " + (System.currentTimeMillis() - t1) + " ms shape="
                + java.util.Arrays.toString(logits.shape()));

        // 3) 手写 greedy 24 步（与 Python 对照）
        int[] seq = enc.ids();
        StringBuilder sb = new StringBuilder();
        for (int step = 0; step < 24; step++) {
            long[][] cur = new long[][]{toLong(seq)};
            Tensor lg = vl.forward(org.bytedeco.pytorch.global.torch.tensor(cur), null, null, null);
            long V = lg.size(lg.dim() - 1);
            Tensor flat = org.bytedeco.pytorch.global.torch.flatten(lg);
            long pos = (long) seq.length * V - 1;
            int best = 0;
            double bestV = -Double.MAX_VALUE;
            for (int v = 0; v < V; v++) {
                double val = flat.get(pos + v).item_double();
                if (val > bestV) { bestV = val; best = v; }
            }
            sb.append(tok.idToToken(best)).append("|");
            int[] next = new int[seq.length + 1];
            System.arraycopy(seq, 0, next, 0, seq.length);
            next[seq.length] = best;
            seq = next;
            if (best == 151645) break;
        }
        System.out.println("GREEDY TOKENS: " + sb);
        System.out.println("DECODED: " + tok.decode(java.util.Arrays.copyOfRange(seq, enc.ids().length, seq.length), false));
    }

    static long[] toLong(int[] a) {
        long[] r = new long[a.length];
        for (int i = 0; i < a.length; i++) r[i] = a[i];
        return r;
    }
}
