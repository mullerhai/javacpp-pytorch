package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.llm.omni.Qwen25VLContinuousBatcher;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;
import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.scheduler.Scheduler;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Verifies the continuous-batching path.
 *
 * <p>The test submits N requests at once and drives them with a step-by-step
 * scheduler: each step advances every in-flight request by one token in a
 * <b>single</b> batched forward. Requests finish at different times, and the
 * batch shrinks as they do — that is what "continuous" means.</p>
 *
 * <p>The correctness criterion is that every request produces exactly the same
 * text it would produce on its own.</p>
 */
public final class Qwen25VLContinuousBatchVerify {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 6;
        int maxTokens = args.length > 1 ? Integer.parseInt(args[1]) : 24;

        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        FastTokenizer tok = FastTokenizer.fromDirectory(dir);
        Qwen2_5_VLProcessor proc = Qwen2_5_VLProcessor.qwen2_5_vl();

        String[] prompts = {
                "中国的首都是哪里？",
                "介绍一下机器学习。",
                "什么是量子纠缠？",
                "解释一下光合作用。",
                "推荐一本关于历史的书。",
                "如何提高睡眠质量？",
                "写一句关于秋天的诗。",
                "计算机网络是如何工作的？"
        };

        // ---- build the sequences ----
        List<Sequence> seqs = new ArrayList<>();
        List<int[]> idLists = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            String p = prompts[i % prompts.length];
            String chat = "user\n" + p + "\nassistant\n";
            int[] ids = tok.encodeToIds(chat, false);
            idLists.add(ids);
            seqs.add(new Sequence(ids, SamplingParams.greedy(maxTokens)));
        }

        // ---- the continuous batcher ----
        EngineConfig cfg = EngineConfig.builder()
                .maxNumSeqs(n)
                .maxNumBatchedTokens(8192)
                .numLayers(36)
                .numHeads(16)
                .headDim(128)
                .build();
        Scheduler scheduler = new Scheduler(cfg, Scheduler.Policy.FCFS);
        try (Qwen25VLContinuousBatcher batcher =
                     new Qwen25VLContinuousBatcher(model, proc, dev,
                             36, 16, 128, 16, 2048, scheduler)) {
            for (Sequence s : seqs) {
                batcher.submit(s, List.of());
            }
            System.out.println("submitted " + seqs.size() + " requests");

            int steps = 0;
            long t0 = System.currentTimeMillis();
            Map<Long, Integer> produced = new HashMap<>();
            while (steps < 400) {
                int n2 = batcher.step();
                if (n2 == 0) {
                    if (scheduler.runningCount() == 0 && scheduler.waitingCount() == 0) break;
                    Thread.sleep(1);
                    continue;
                }
                steps++;
                for (Sequence s : seqs) {
                    produced.put(s.requestId(), s.numOutputTokens());
                }
                if (steps % 10 == 0) {
                    System.out.printf("  step %3d  running=%d  produced=%s%n",
                            steps, scheduler.runningCount(), produced.values());
                }
            }
            long ms = System.currentTimeMillis() - t0;
            int total = 0;
            for (Sequence s : seqs) total += s.numOutputTokens();
            System.out.printf("continuous batch: %d steps, %d tokens, %dms => %.2f tok/s%n",
                    steps, total, ms, total * 1000.0 / ms);
            System.out.printf("  prefillTokens=%d decodeTokens=%d freeBlocks=%d liveSeqs=%d%n",
                    batcher.totalPrefillTokens(), batcher.totalDecodeTokens(),
                    batcher.kvCache().freeBlocks(), batcher.kvCache().liveSequences());
        }

        // ---- the reference: each request on its own ----
        System.out.println();
        boolean allMatch = true;
        for (int i = 0; i < n; i++) {
            var engine = new org.bytedeco.pytorch.llm.omni.Qwen25VLCachedEngine(
                    model, proc, dev, 36, 16, 128, 16, 2048, 128);
            var s = engine.createSession(idLists.get(i), List.of());
            for (int k = 0; k < maxTokens; k++) engine.decodeNext(s);
            StringBuilder ref = new StringBuilder();
            for (int t : s.producedTokens) ref.append(tok.decode(new int[]{t}));

            StringBuilder got = new StringBuilder();
            for (int t : seqs.get(i).outputTokenIdsArray()) got.append(tok.decode(new int[]{t}));

            boolean match = ref.toString().equals(got.toString());
            allMatch &= match;
            System.out.printf("req %d : %-6s  [%s]%n", i, match ? "MATCH" : "DIFF",
                    got.toString().replace("\n", "\\n"));
            if (!match) {
                System.out.println("   ref=[" + ref.toString().replace("\n", "\\n") + "]");
            }
            engine.close();
        }
        System.out.println();
        System.out.println("ALL MATCH = " + allMatch);
    }
}
