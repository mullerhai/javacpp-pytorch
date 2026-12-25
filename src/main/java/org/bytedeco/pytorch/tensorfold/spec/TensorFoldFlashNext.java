/*
 * TensorFold 1:1 企业级复刻 —— FlashNext 自适应推测解码。
 *
 * 1:1 对齐上游 zig/src/families/flashnext/drafts.zig::DepthRule / copyDrafts。
 *
 * <p><b>上游核心思想</b>：</p>
 * <ul>
 *   <li><b>自适应深度</b>（{@code DepthRule}）—— 用「草稿命中率」的移动平均
 *       动态调整每轮的草稿宽度：命中率高就加宽（3 → 6 → 8），
 *       命中率低就收窄（8 → 6 → 3）。这让投机解码在「散文」和「代码」
 *       两类负载下都能拿到接近最优的加速比。</li>
 *   <li><b>n-gram 草稿</b>（{@code copyDrafts}）—— 在 token 历史里找
 *       「最长重复后缀」之前的那次匹配，把它后面的 token 直接抄成草稿。
 *       对代码/结构化文本命中率极高。</li>
 * </ul>
 *
 * <p><b>双 Mac 加速模式</b>（{@code pair}）：只走偶数窗口，
 * 因为奇数窗口的最后一行会让一台 Mac 多算一整行专家。</p>
 */
package org.bytedeco.pytorch.tensorfold.spec;

import java.util.Arrays;

/**
 * TensorFold FlashNext 推测解码器（1:1 对齐上游 {@code flashnext/drafts.zig}）。
 */
public final class TensorFoldFlashNext {

    /** 单机模式下允许的最大草稿深度。 */
    public static final int MAX_DEPTH_SINGLE = 8;
    /** 双机模式下的深度档位。 */
    public static final int MAX_DEPTH_PAIR = 7;

    /**
     * 自适应深度规则（对齐上游 {@code DepthRule}）。
     *
     * <p>上游的档位切换逻辑：</p>
     * <pre>{@code
     * rate = 0.7 * rate + 0.3 * (landed / depth)      // 移动平均
     * // 单机：
     * depth==3 && rate > 0.80  → 6
     * depth==6 && rate > 0.74  → 8
     * depth==8 && rate < 0.62  → 6
     * depth==6 && rate < 0.65  → 3
     * // 双机：
     * depth==3 && rate > 0.95  → 7
     * depth==7 && rate < 0.80  → 3
     * }</pre>
     */
    public static final class DepthRule {
        /** 命中率的移动平均。 */
        private double rate = 0.6d;
        /** 当前草稿深度。 */
        private int depth = 3;
        /** 双机加速模式（只走偶数窗口）。 */
        private final boolean pair;

        public DepthRule() { this(false); }

        public DepthRule(boolean pair) {
            this.pair = pair;
            if (pair) this.depth = 3;
        }

        /** 当前应使用的草稿深度（对齐上游 {@code pick}）。 */
        public int pick() { return depth; }

        /**
         * 用本轮的「草稿数 / 命中数」更新深度（对齐上游 {@code update}）。
         *
         * @param depth  本轮提供的草稿数
         * @param landed 本轮被采纳的草稿数
         */
        public void update(int depth, int landed) {
            double landedRatio = depth <= 0 ? 0.0d : (double) landed / (double) depth;
            rate = 0.7d * rate + 0.3d * landedRatio;
            if (pair) {
                if (this.depth == 3 && rate > 0.95d) this.depth = 7;
                else if (this.depth == 7 && rate < 0.80d) this.depth = 3;
                return;
            }
            if (this.depth == 3 && rate > 0.80d) {
                this.depth = 6;
            } else if (this.depth == 6 && rate > 0.74d) {
                this.depth = 8;
            } else if (this.depth == 8 && rate < 0.62d) {
                this.depth = 6;
            } else if (this.depth == 6 && rate < 0.65d) {
                this.depth = 3;
            }
        }

        public double rate() { return rate; }
        public boolean isPair() { return pair; }
    }

    private TensorFoldFlashNext() {}

    /**
     * 从 token 历史里抄草稿（对齐上游 {@code copyDrafts}）。
     *
     * <p>算法：找历史中最长的重复后缀（长度 {@code min..8}），
     * 定位它上一次出现的位置，把紧随其后的 token 抄成草稿。</p>
     *
     * @param hist token 历史（最后一个元素是刚生成的 token）
     * @param min  允许的最短后缀长度
     * @param out  草稿输出缓冲区
     * @return 抄出的草稿数（0 表示没找到可复用的模式）
     */
    public static int copyDrafts(int[] hist, int min, int[] out) {
        int n = hist.length;
        if (n < min + 1) return 0;
        int len = Math.min(8, n - 1);
        while (len >= min) {
            int suffixStart = n - len;
            int end = n - 1;
            while (end >= len) {
                boolean match = true;
                for (int i = 0; i < len; i++) {
                    if (hist[end - len + i] != hist[suffixStart + i]) { match = false; break; }
                }
                if (match) {
                    int k = Math.min(out.length, n - end);
                    System.arraycopy(hist, end, out, 0, k);
                    return k;
                }
                end--;
            }
            len--;
        }
        return 0;
    }

    /**
     * 推测解码的一轮结果。
     */
    public static final class Round {
        /** 被采纳的草稿 token（连续前缀）。 */
        public final int[] accepted;
        /** 采纳后的目标模型采样 token。 */
        public final int resampled;
        /** 目标模型的前向次数（本轮恒为 1）。 */
        public final int targetForwards;
        /** 草稿总数。 */
        public final int draftCount;

        Round(int[] accepted, int resampled, int targetForwards, int draftCount) {
            this.accepted = accepted;
            this.resampled = resampled;
            this.targetForwards = targetForwards;
            this.draftCount = draftCount;
        }

        /** 本轮产出的 token 总数（采纳数 + 1 个重采样）。 */
        public int producedTokens() { return accepted.length + 1; }

        /** 命中率。 */
        public double acceptanceRate() {
            return draftCount == 0 ? 0.0d : (double) accepted.length / (double) draftCount;
        }

        @Override
        public String toString() {
            return "FlashNext.Round{草稿=" + draftCount + "，采纳=" + accepted.length
                    + "（" + String.format("%.1f%%", acceptanceRate() * 100)
                    + "），重采样=" + resampled + "，目标前向=" + targetForwards + '}';
        }
    }

    /**
     * 推测解码器：草稿 → 目标模型单次并行验证 → 连续前缀采纳 → 目标 logits 重采样。
     *
     * <p>验证采用「一次 forward 覆盖 K 个草稿位置」的方式
     * （上游 {@code cuda_lanes_verify} 的语义），
     * 因此本轮无论采纳多少个 token，目标模型只前向一次。</p>
     */
    public static final class Decoder {
        private final DepthRule depthRule;
        private final int[] draftBuffer = new int[MAX_DEPTH_SINGLE + 4];
        private final int[] acceptedBuffer = new int[MAX_DEPTH_SINGLE + 4];

        public Decoder() { this(new DepthRule()); }

        public Decoder(DepthRule depthRule) {
            this.depthRule = depthRule;
        }

        public DepthRule depthRule() { return depthRule; }

        /**
         * 执行一轮推测解码。
         *
         * @param draftTokens 草稿 token（长度 ≤ 深度规则给出的宽度）
         * @param verifier   验证器：给定草稿，返回「连续正确前缀长度」与「重采样 token」
         * @return 本轮结果
         */
        public Round run(int[] draftTokens, Verifier verifier) {
            int depth = depthRule.pick();
            int n = Math.min(draftTokens.length, depth);
            if (n <= 0) {
                int resampled = verifier.verifyEmpty();
                depthRule.update(0, 0);
                return new Round(new int[0], resampled, 1, 0);
            }
            int landed = verifier.verify(draftTokens, n);
            landed = Math.max(0, Math.min(landed, n));
            System.arraycopy(draftTokens, 0, acceptedBuffer, 0, landed);
            int[] accepted = Arrays.copyOf(acceptedBuffer, landed);
            int resampled = verifier.resample(accepted);
            depthRule.update(n, landed);
            return new Round(accepted, resampled, 1, n);
        }
    }

    /**
     * 验证器接口（对齐上游的目标模型并行验证）。
     */
    public interface Verifier {
        /**
         * 验证草稿，返回连续被采纳的前缀长度。
         *
         * @param draftTokens 草稿 token
         * @param count       草稿个数
         */
        int verify(int[] draftTokens, int count);

        /** 无草稿时的普通采样。 */
        int verifyEmpty();

        /** 用目标模型的 logits 重采样（接受数已知）。 */
        int resample(int[] accepted);
    }
}
