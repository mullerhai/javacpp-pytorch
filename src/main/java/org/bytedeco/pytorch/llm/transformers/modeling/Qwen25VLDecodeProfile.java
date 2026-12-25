package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.llm.omni.Qwen25VLCachedEngine;
import org.bytedeco.pytorch.llm.omni.SsdDraftModel;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;

import java.nio.file.Path;
import java.util.List;
import java.util.Random;

/**
 * A micro-benchmark of the cached decode path, with a per-stage breakdown.
 */
public final class Qwen25VLDecodeProfile {
    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        var tok = org.bytedeco.pytorch.llm.tokenizers.FastTokenizer.fromDirectory(dir);
        var proc = Qwen2_5_VLProcessor.qwen2_5_vl();

        String prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                + "<|im_start|>user\n简单介绍一下人工智能的未来。<|im_end|>\n"
                + "<|im_start|>assistant\n";
        int[] ids = tok.encodeToIds(prompt, false);
        System.out.println("prompt tokens = " + ids.length);

        int N = 100;

        // ---------------- plain KV cache ----------------
        {
            var engine = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 8192, 128);
            long t0 = System.currentTimeMillis();
            var s = engine.createSession(ids, List.of());
            long tPrefill = System.currentTimeMillis() - t0;
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < N; i++) {
                int t = engine.decodeNext(s);
                sb.append(tok.decode(new int[]{t}));
            }
            long ms = System.currentTimeMillis() - t0;
            System.out.printf("PLAIN : prefill=%dms total=%dms  %.2f tok/s%n",
                    tPrefill, ms, N * 1000.0 / ms);
            System.out.println("  [" + sb.toString().replace("\n", "\\n") + "]");
            engine.close();
        }

        // ---------------- per-step timing, growing context ----------------
        {
            var engine = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 8192, 128);
            var s = engine.createSession(ids, List.of());
            long[] marks = {10, 20, 40, 60, 80, 100};
            int mi = 0;
            long last = System.currentTimeMillis();
            int lastN = 0;
            for (int i = 0; i < N; i++) {
                engine.decodeNext(s);
                if (mi < marks.length && i + 1 == marks[mi]) {
                    long now = System.currentTimeMillis();
                    System.out.printf("  ctx=%3d : %5.1f ms/token%n",
                            marks[mi], (now - last) / (double) (marks[mi] - lastN));
                    last = now;
                    lastN = (int) marks[mi];
                    mi++;
                }
            }
            engine.close();
        }

        // ---------------- SSD ----------------
        {
            var engine = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 8192, 128);
            var draft = new SsdDraftModel(model, dev, 2, 16, 128, 16, 8192);
            long t0 = System.currentTimeMillis();
            var s = engine.createSession(ids, List.of());
            int rounds = 0;
            while (s.producedTokens.size() < N && rounds < 500) {
                int n = engine.decodeSpeculative(s, draft, 4, new Random(42));
                rounds++;
                if (n <= 0) break;
            }
            long ms = System.currentTimeMillis() - t0;
            System.out.printf("SSD   : total=%dms  %.2f tok/s  rounds=%d  tokens/round=%.2f%n",
                    ms, s.producedTokens.size() * 1000.0 / ms, rounds,
                    s.producedTokens.size() / (double) rounds);
            engine.close();
        }
    }
}
