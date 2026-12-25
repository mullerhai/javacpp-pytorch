/*
 * Ported from torchSa: torchrec/metrics/RankingMetrics.scala
 *
 * Ranking / CTR evaluation metrics on CPU from score/label arrays.
 * Includes a streaming Accumulator with primitive float buffers (no boxing)
 * so epoch-level micro-AUC does not cause progressive GC slowdown.
 */
package org.bytedeco.pytorch.recommend.basic.metrics;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.recommend.TensorHelpers;

import java.util.Arrays;

public final class RankingMetrics {

    private RankingMetrics() {}

    /** Binary log-loss (mean). scores are probabilities in (0,1). */
    public static double logLoss(float[] scores, float[] labels) {
        return logLoss(scores, labels, 1e-7f, -1);
    }

    public static double logLoss(float[] scores, float[] labels, float eps, int n) {
        int m = n >= 0
                ? Math.min(n, Math.min(scores.length, labels.length))
                : Math.min(scores.length, labels.length);
        if (m == 0) return 0.0;
        double s = 0.0;
        for (int i = 0; i < m; i++) {
            double p = Math.min(1.0 - eps, Math.max(eps, scores[i]));
            double y = labels[i];
            s += -(y * Math.log(p) + (1.0 - y) * Math.log(1.0 - p));
        }
        return s / m;
    }

    /** Accuracy at threshold 0.5. */
    public static double accuracy(float[] scores, float[] labels) {
        return accuracy(scores, labels, 0.5f, -1);
    }

    public static double accuracy(float[] scores, float[] labels, float thr, int n) {
        int m = n >= 0
                ? Math.min(n, Math.min(scores.length, labels.length))
                : Math.min(scores.length, labels.length);
        if (m == 0) return 0.0;
        int correct = 0;
        for (int i = 0; i < m; i++) {
            float pred = scores[i] >= thr ? 1.0f : 0.0f;
            if (pred == labels[i]) correct++;
        }
        return (double) correct / m;
    }

    /**
     * ROC-AUC via Mann–Whitney (average ranks for ties).
     * Returns 0.5 when only one class is present.
     */
    public static double auc(float[] scores, float[] labels) {
        return auc(scores, labels, -1);
    }

    public static double auc(float[] scores, float[] labels, int n) {
        int m = n >= 0
                ? Math.min(n, Math.min(scores.length, labels.length))
                : Math.min(scores.length, labels.length);
        if (m == 0) return 0.5;

        // ★ 修复：Integer[] 装箱排序 -> primitive long[] 编码排序 ★
        //
        // 早期实现：
        //     Integer[] order = new Integer[m];
        //     Arrays.sort(order, Comparator.comparingDouble(i -> scores[i]));
        //
        // 问题（百万样本量级下非常致命）：
        //   1. new Integer[m] 为每个元素分配一个 Integer 对象 —— 100 万样本就是
        //      100 万次对象分配 + 100 万次指针数组写入，GC 压力巨大；
        //   2. Comparator.comparingDouble 每次比较都要做一次自动装箱拆箱
        //      (double -> Double -> double)，比较次数 O(n log n) ≈ 2000 万次，
        //      意味着 2000 万次装箱对象分配；
        //   3. 装箱 Integer 只缓存 -128..127，样本量一大缓存完全失效。
        //
        // 现在改为「把 (排序键, 原始下标) 编码进一个 long[]」：
        //   高 32 位 = order-preserving int(排序键)
        //   低 32 位 = 原始下标
        // 然后交给 Arrays.sort(long[]) —— 这是 JDK 的双轴快排，
        // 纯 primitive、无装箱、无比较器、无对象分配。
        //
        // order-preserving int 的构造（float -> 单调递增的可比较 int）：
        //
        //   IEEE754 单精度 float 的位模式（32 bit）在正数区间单调递增，
        //   在负数区间单调递减。要把整个 float 域映射到"单调递增的 int 域"，
        //   标准做法是：
        //
        //       key = bits >= 0 ? (bits | 0x80000000) : (~bits)
        //
        //   解释：
        //     - 正数：原 bit 模式最高位为 0，置 1 后落在 [0x80000000, 0xFFFFFFFF]，
        //             float 越大 -> 尾数越大 -> key 越大。✔
        //     - 负数：float 越负 -> 尾数有效位越大；取反 (~bits) 把
        //             "尾数越大"变成"key 越小"，即更负的 float -> key 更小。✔
        //             且负数的 key 落在 [0x00000000, 0x7FFFFFFF]，
        //             全部小于正数的 key。✔
        //
        //   这样 key 的 int 序 == float 的序，可直接用 Arrays.sort(long[])。
        //
        // ★ 关键修正：key 必须构造为「有符号保序」的 32 位值 ★
        //
        //   上面的无符号 ukey ∈ [0, 0xFFFFFFFF]，其中
        //     - 负数 float 落在 [0x00000000, 0x7FFFFFFF]
        //     - 正数 float 落在 [0x80000000, 0xFFFFFFFF]
        //   若直接 `((long) ukey << 32)`：
        //     - ukey < 0x80000000 时 long 为正
        //     - ukey >= 0x80000000 时 long 为负（bit63 被置上）
        //   而 Arrays.sort(long[]) 是**有符号**比较，
        //   于是所有"正数 float"被排到了所有"负数 float"之前 —— 顺序完全颠倒！
        //
        //   解决办法：把 ukey 平移回「有符号保序」的 int 区间：
        //
        //       key = ukey - 0x80000000
        //
        //   于是
        //     - 负数 float → key ∈ [-0x80000000, -1]（负数，排在前面 ✓）
        //     - 正数 float → key ∈ [0, 0x7FFFFFFF]（非负，排在后面 ✓）
        //   且各自区间内部顺序保持不变。
        //
        //   此时 `((long) key << 32)` 会**符号扩展**：
        //     - key >= 0 → long 高 32 位为 0 → long 为正
        //     - key <  0 → long 高 32 位全 1 → long 为负
        //   long 的有符号比较优先看高 32 位，
        //   于是整体顺序 == key 的有符号顺序 == float 的真实顺序 ✓
        //
        //   低 32 位放原始下标（恒非负），用于在排序后取回样本、
        //   识别并列（ties），且不影响主键的相对顺序。
        long[] packed = new long[m];
        for (int i = 0; i < m; i++) {
            int bits = Float.floatToIntBits(scores[i]);
            // ★ -0.0 归一化成 +0.0 ★
            //   Float.floatToIntBits(-0.0f) == 0x80000000，会被当成"负数"分支，
            //   得到一个比 +0.0 更小的 key；但在 Java 里 -0.0 == 0.0，
            //   下方的并列（ties）判定用 `scores[idx] != v`，两者被视为相等。
            //   若 key 不同，它们会被排到不同位置 → 并列分组错误 → AUC 偏差。
            if (bits == 0x80000000) bits = 0;
            long ukey = (bits >= 0)
                    ? (((long) bits) | 0x80000000L)          // [0x80000000, 0xFFFFFFFF]
                    : (((long) (~bits)) & 0xFFFFFFFFL);      // [0x00000000, 0x7FFFFFFF]
            int key = (int) (ukey - 0x80000000L);            // 有符号保序
            packed[i] = (((long) key) << 32) | (i & 0xFFFFFFFFL);
        }
        Arrays.sort(packed);

        long pos = 0L;
        long neg = 0L;
        double rankSumPos = 0.0;
        int i = 0;
        while (i < m) {
            int j = i;
            // 用原始下标取回分数，识别并列（ties）
            int idx0 = (int) (packed[i] & 0xFFFFFFFFL);
            float v = scores[idx0];
            while (j < m) {
                int idx = (int) (packed[j] & 0xFFFFFFFFL);
                if (scores[idx] != v) break;
                j++;
            }
            double avgRank = (i + 1 + j) / 2.0; // 1-based ranks
            for (int k = i; k < j; k++) {
                int idx = (int) (packed[k] & 0xFFFFFFFFL);
                if (labels[idx] > 0.5f) {
                    pos++;
                    rankSumPos += avgRank;
                } else {
                    neg++;
                }
            }
            i = j;
        }
        if (pos == 0 || neg == 0) return 0.5;
        return (rankSumPos - pos * (pos + 1) / 2.0) / ((double) pos * neg);
    }

    /** Copy a float tensor (any device/shape) to a flat JVM float[]. */
    public static float[] toFloatArray(Tensor t) {
        Tensor cpu = t.detach().to(ScalarType.Float).cpu().contiguous();
        return TensorHelpers.toFloatArray(cpu);
    }

    /**
     * Copy a float tensor into an existing destination buffer starting at {@code destOff}.
     * Returns number of elements written.
     */
    public static int copyFloatArray(Tensor t, float[] dest, int destOff) {
        Tensor cpu = t.detach().to(ScalarType.Float).cpu().contiguous();
        float[] tmp = TensorHelpers.toFloatArray(cpu);
        int n = tmp.length;
        if (n <= 0) return 0;
        if (destOff + n > dest.length) {
            throw new IllegalArgumentException(
                    "copyFloatArray overflow: destOff=" + destOff + " n=" + n
                            + " dest.length=" + dest.length);
        }
        System.arraycopy(tmp, 0, dest, destOff, n);
        return n;
    }

    public static final class BatchMetrics {
        public final double logloss;
        public final double auc;
        public final double accuracy;
        public final int n;

        public BatchMetrics(double logloss, double auc, double accuracy, int n) {
            this.logloss = logloss;
            this.auc = auc;
            this.accuracy = accuracy;
            this.n = n;
        }
    }

    public static BatchMetrics fromLogits(Tensor logits, Tensor labels) {
        float[] s = toFloatArray(logits.detach().sigmoid().reshape(-1L));
        float[] y = toFloatArray(labels.reshape(-1L));
        int n = Math.min(s.length, y.length);
        return new BatchMetrics(logLoss(s, y, 1e-7f, n), auc(s, y, n), accuracy(s, y, 0.5f, n), n);
    }

    /**
     * Streaming accumulator for epoch-level micro-AUC / mean BCE / accuracy.
     * Primitive float buffers — no boxing, geometric growth, optional capacity hint.
     */
    public static final class Accumulator {
        private float[] scores;
        private float[] labels;
        private int size;
        private double lossSum;
        private int lossN;

        public Accumulator() {
            this(4096);
        }

        public Accumulator(int initialCapacity) {
            int cap = Math.max(64, initialCapacity);
            this.scores = new float[cap];
            this.labels = new float[cap];
            this.size = 0;
            this.lossSum = 0.0;
            this.lossN = 0;
        }

        public void ensureCapacity(int extra) {
            int need = size + Math.max(0, extra);
            if (need > scores.length) growTo(need);
        }

        private void growTo(int minCap) {
            int cap = Math.max(scores.length, 64);
            while (cap < minCap) {
                long next = (long) cap * 2L;
                if (next >= Integer.MAX_VALUE) {
                    cap = minCap;
                    break;
                }
                cap = (int) next;
            }
            if (cap < minCap) cap = minCap;
            float[] ns = new float[cap];
            float[] nl = new float[cap];
            if (size > 0) {
                System.arraycopy(scores, 0, ns, 0, size);
                System.arraycopy(labels, 0, nl, 0, size);
            }
            scores = ns;
            labels = nl;
        }

        private void ensureRoom(int extra) {
            int need = size + extra;
            if (need > scores.length) growTo(need);
        }

        /**
         * Append batch logits/labels and accumulate weighted BCE.
         * Sigmoid on device, then one CPU pull for scores and one for labels.
         */
        public void update(Tensor logits, Tensor labelTensor, double bceLossValue, int batchSize) {
            Tensor probT = logits.detach().sigmoid().reshape(-1L);
            Tensor labT = labelTensor.detach().reshape(-1L);
            int nS = (int) probT.__dispatch_numel();
            int nY = (int) labT.__dispatch_numel();
            int n = Math.min(nS, nY);
            if (n > 0) {
                ensureRoom(n);
                Tensor probN = nS == n ? probT : probT.narrow(0, 0, n);
                Tensor labN = nY == n ? labT : labT.narrow(0, 0, n);
                copyFloatArray(probN, scores, size);
                copyFloatArray(labN, labels, size);
                size += n;
            }
            lossSum += bceLossValue * batchSize;
            lossN += batchSize;
        }

        /** Track running BCE only — no score/label storage, O(1). */
        public void updateLossOnly(double bceLossValue, int batchSize) {
            lossSum += bceLossValue * batchSize;
            lossN += batchSize;
        }

        public int sampleCount() { return size; }
        public int lossCount() { return lossN; }

        public void clear() {
            size = 0;
            lossSum = 0.0;
            lossN = 0;
            // keep capacity for next epoch
        }

        /** (logloss, auc, accuracy, n) — O(n log n) for AUC, call once per epoch. */
        public double[] result() {
            int n = size;
            double logloss = lossN > 0 ? lossSum / lossN : logLoss(scores, labels, 1e-7f, n);
            if (n == 0) {
                return new double[]{logloss, 0.5, 0.0, 0.0};
            }
            return new double[]{logloss, auc(scores, labels, n), accuracy(scores, labels, 0.5f, n), n};
        }
    }
}
