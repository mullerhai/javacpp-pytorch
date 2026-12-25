package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.llm.omni.Qwen25VLCachedEngine;
import org.bytedeco.pytorch.llm.omni.SsdDraftModel;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;

import java.nio.file.Path;
import java.util.List;
import java.util.Random;

/**
 * Compare the plain KV-cache decode against SSD (self-speculative) decode,
 * sweeping the draft depth and the speculation width.
 *
 * <p>The two must produce IDENTICAL text under greedy sampling — that is the
 * correctness criterion for speculative decoding. The SSD path is only
 * acceptable if it is both correct and faster.</p>
 */
public class Qwen25VLssdBenchmark {
    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        var tok = org.bytedeco.pytorch.llm.tokenizers.FastTokenizer.fromDirectory(dir);
        var proc = Qwen2_5_VLProcessor.qwen2_5_vl();

        int[] textIds = tok.encodeToIds("中国的首都是哪里？", false);
        int N = 24;

        // ================= A: plain KV cache =================
        var engine = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 8192, 128);
        StringBuilder a = new StringBuilder();
        long t0 = System.currentTimeMillis();
        var s1 = engine.createSession(textIds, List.of());
        for (int i = 0; i < N; i++) {
            int tokId = engine.decodeNext(s1);
            a.append(tok.decode(new int[]{tokId}));
        }
        long msA = System.currentTimeMillis() - t0;
        System.out.println("A (kv cache) : [" + a + "]");
        System.out.printf("  time=%dms  %.2f tok/s%n", msA, N * 1000.0 / msA);
        System.out.println();

        // ================= B: SSD sweep =================
        int[] depths = {2, 4, 8, 12, 20};
        int[] widths = {2, 4, 6};
        for (int numDraftLayers : depths) {
            for (int k : widths) {
                var engine2 = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 8192, 128);
                var draft = new SsdDraftModel(model, dev, numDraftLayers, 16, 128, 16, 8192);
                long t1 = System.currentTimeMillis();
                var s2 = engine2.createSession(textIds, List.of());
                int rounds = 0;
                while (s2.producedTokens.size() < N && rounds < 200) {
                    int n = engine2.decodeSpeculative(s2, draft, k, new Random(42));
                    rounds++;
                    if (n <= 0) break;
                }
                long msB = System.currentTimeMillis() - t1;
                StringBuilder b = new StringBuilder();
                for (int t : s2.producedTokens) b.append(tok.decode(new int[]{t}));
                boolean match = a.toString().equals(b.toString());
                System.out.printf("SSD N=%2d k=%d : %dms  %.2f tok/s  %.2fx  tokens/round=%.2f  match=%s%n",
                        numDraftLayers, k, msB, s2.producedTokens.size() * 1000.0 / msB,
                        (double) msA / msB, s2.producedTokens.size() / (double) rounds, match);
                if (!match) {
                    System.out.println("   A=[" + a + "]");
                    System.out.println("   B=[" + b + "]");
                }
            }
        }
    }
}
