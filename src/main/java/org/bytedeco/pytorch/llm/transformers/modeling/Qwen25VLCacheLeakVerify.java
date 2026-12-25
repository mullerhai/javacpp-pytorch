package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.llm.omni.Qwen25VLCachedEngine;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;

import java.nio.file.Path;
import java.util.List;

/**
 * Verifies that the KV cache does not leak across multi-turn conversations.
 *
 * <p>The bug this guards against: the prefix cache's {@code fork} increments
 * the refcount of every shared block, but the source sequence was never
 * released — so every turn of every conversation leaked a full copy of the
 * growing history. After ~20 conversations the MPS allocator hit its 20 GiB
 * limit and the process died with "MPS backend out of memory".</p>
 */
public final class Qwen25VLCacheLeakVerify {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        int conversations = args.length > 0 ? Integer.parseInt(args[0]) : 10;
        int turns = args.length > 1 ? Integer.parseInt(args[1]) : 5;
        int tokens = args.length > 2 ? Integer.parseInt(args[2]) : 24;

        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        FastTokenizer tok = FastTokenizer.fromDirectory(dir);
        Qwen2_5_VLProcessor proc = Qwen2_5_VLProcessor.qwen2_5_vl();

        var engine = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 2048, 256);

        System.out.printf("%-8s %-10s %-10s %-12s%n",
                "conv", "liveSeqs", "freeBlocks", "usedBlocks");
        for (int c = 0; c < conversations; c++) {
            StringBuilder chat = new StringBuilder(
                    "<|im_start|>user\n主题 " + c + "：介绍一下这个主题。<|im_end|>\n"
                    + "<|im_start|>assistant\n");
            for (int t = 0; t < turns; t++) {
                chat.append("<|im_start|>user\n继续第 ").append(t + 1)
                        .append(" 个问题。<|im_end|>\n<|im_start|>assistant\n");
                int[] ids = tok.encodeToIds(chat.toString(), false);
                var s = engine.createSession(ids, List.of());
                for (int k = 0; k < tokens; k++) engine.decodeNext(s);
                chat.append("<|im_end|>\n");
            }
            System.out.printf("%-8d %-10d %-10d %-12d%n",
                    c + 1, engine.kvCache().liveSequences(),
                    engine.kvCache().freeBlocks(),
                    engine.kvCache().maxBlocks() - engine.kvCache().freeBlocks());
            System.out.flush();
        }
        System.out.println("SURVIVED " + conversations + " conversations x " + turns + " turns");
    }
}
