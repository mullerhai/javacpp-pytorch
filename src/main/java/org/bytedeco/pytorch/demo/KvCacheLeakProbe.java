package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.kvcache.PagedKvCache;
import org.bytedeco.pytorch.global.torch;

/**
 * KV cache 块回收探针。
 *
 * <p>模拟「连续 110 轮不同提问」：每轮写 40 个 token（3 个块），
 * 然后释放序列。检查 free block 数是否<b>稳定</b>（不单调下降）。</p>
 *
 * <p>关键：前缀树的作用是缓存「可复用的前缀」。如果每轮提问的前缀都不同，
 * 树里会攒下 N 个叶子，每个叶子占着块 —— 如果树没有上限，
 * 块就永远回收不了 → "KV cache OOM: no free blocks"。</p>
 */
public final class KvCacheLeakProbe {
    public static void main(String[] args) throws Exception {
        int layers = 24, heads = 2, headDim = 64, blockSize = 16, maxBlocks = 64;
        PagedKvCache cache = new PagedKvCache(layers, heads, headDim, blockSize, maxBlocks,
                new org.bytedeco.pytorch.TensorOptions(torch.kFloat()));
        System.out.println("初始 free=" + cache.freeBlocks() + "/" + maxBlocks);

        int rounds = args.length > 0 ? Integer.parseInt(args[0]) : 40;
        int minFree = maxBlocks;
        for (int round = 0; round < rounds; round++) {
            long seq = cache.createSequence();
            // ★ 每轮**不同的** token 前缀 ★（真实场景：110 个不同问题）
            for (int t = 0; t < 40; t++) {
                int tok = 1000 + round * 100 + t;
                cache.append(seq, tok, kv(layers, heads, headDim), kv(layers, heads, headDim));
            }
            cache.releaseSequence(seq);
            int free = cache.freeBlocks();
            minFree = Math.min(minFree, free);
            if (round % 10 == 0 || round == rounds - 1) {
                System.out.println("  round " + round + " free=" + free
                        + " live=" + cache.liveSequences()
                        + " evict=" + cache.evictCount.sum()
                        + " alloc=" + cache.allocCount.sum());
            }
        }
        int free = cache.freeBlocks();
        System.out.println("结束 free=" + free + "/" + maxBlocks + "  最低=" + minFree);
        if (minFree < maxBlocks / 4) {
            System.out.println("✗ 泄漏：最低只剩 " + minFree + " 个可用块（cache 共 " + maxBlocks + "）");
            System.exit(1);
        }
        System.out.println("✓ 无泄漏：可用块稳定在 " + minFree + " 以上");
    }

    /** 每个 layer 一个 [1, heads, headDim] 的零张量。 */
    private static Tensor[] kv(int layers, int heads, int headDim) {
        Tensor[] out = new Tensor[layers];
        for (int i = 0; i < layers; i++) {
            out[i] = torch.zeros(new long[]{1, heads, headDim},
                    new org.bytedeco.pytorch.TensorOptions(torch.kFloat()));
        }
        return out;
    }
}
