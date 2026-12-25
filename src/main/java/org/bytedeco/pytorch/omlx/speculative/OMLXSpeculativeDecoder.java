/*
 * oMLX 1:1 企业级复刻 —— 投机解码（Speculative Decoding）。
 *
 * 1:1 对齐上游 omlx/speculative/ 与 omlx/speculative/dflash/。
 *
 * <p><b>投机解码原理</b>：</p>
 * <pre>
 *   1. 草稿模型（draft model，通常小 10 倍）快速生成 K 个草稿 token；
 *   2. 目标模型（target model）一次性并行验证这 K 个 token；
 *   3. 接受其中连续正确的前缀（第一个不匹配处截断），
 *      拒绝的位置用目标模型在该位置的 logits 重新采样 1 个 token；
 *   4. 一次前向产出 1..K+1 个 token —— 大幅降低每 token 的显存带宽开销。
 * </pre>
 *
 * <p>这正是 Apple Silicon 上「显存带宽受限」场景的关键优化：
 * 一次前向搬一次权重 vs K+1 次前向搬 K+1 次权重。</p>
 *
 * <p>上游 oMLX 的实现特色：</p>
 * <ul>
 *   <li>{@code dflash} —— 草稿模型的实现（一个小的自回归模型）；</li>
 *   <li>{@code vlm_mtp} —— 多模态的 Multi-Token Prediction 草稿；</li>
 *   <li>{@code processing_sampler} —— 接受/拒绝判定与重采样逻辑。</li>
 * </ul>
 */
package org.bytedeco.pytorch.omlx.speculative;
import org.bytedeco.pytorch.jit.*;

import java.util.Random;

/**
 * 投机解码器（1:1 对齐上游 {@code omlx/speculative}）。
 *
 * <p>用法：</p>
 * <pre>{@code
 * OMLXSpeculativeDecoder dec = new OMLXSpeculativeDecoder(draftModel, targetModel, 4);
 * int[] result = dec.decode(contextTokens, maxNewTokens);
 * }</pre>
 */
public final class OMLXSpeculativeDecoder {

    /** 草稿模型接口 —— 负责快速产出草稿 token。 */
    public interface DraftModel {
        /**
         * 基于当前上下文生成 {@code numDraftTokens} 个草稿 token。
         *
         * @param context  当前上下文（token 序列）
         * @param count    要生成的草稿 token 数
         * @return 草稿 token 数组（长度可能小于 count）
         */
        int[] draft(int[] context, int count);
    }

    /** 目标模型接口 —— 负责批量验证。 */
    public interface TargetModel {
        /**
         * 批量验证：给定上下文与 K 个候选 token，返回每个位置的「是否正确」。
         *
         * @param context   当前上下文
         * @param candidates 候选 token 数组（长度 K）
         * @param acceptOut 长度 K 的数组，输出每个候选是否被接受
         * @return 目标模型在「被拒绝位置」的 logits（用于重采样）
         */
        float[] verify(int[] context, int[] candidates, boolean[] acceptOut);

        /** 目标模型的词表大小。 */
        int vocabSize();
    }

    /** 草稿步数（上游 {@code speculative_num_steps}）。 */
    private final int numSteps;
    /** 每步草稿 token 数（上游 {@code speculative_num_draft_tokens}）。 */
    private final int numDraftTokens;
    /** 草稿模型。 */
    private final DraftModel draftModel;
    /** 目标模型。 */
    private final TargetModel targetModel;
    /** 随机数（重采样用）。 */
    private final Random random;
    /** 空候选数组（复用，避免每次分配）。 */
    private static final int[] EMPTY_CANDIDATES = new int[0];
    /** 空接受标记数组（复用）。 */
    private static final boolean[] EMPTY_ACCEPT = new boolean[0];

    private long draftedTokens;
    private long acceptedTokens;
    private long forwardCalls;
    private long targetForwardCalls;

    public OMLXSpeculativeDecoder(DraftModel draftModel, TargetModel targetModel,
                                   int numSteps, int numDraftTokens) {
        if (draftModel == null || targetModel == null) {
            throw new IllegalArgumentException("草稿模型与目标模型不能为 null");
        }
        this.draftModel = draftModel;
        this.targetModel = targetModel;
        this.numSteps = Math.max(1, numSteps);
        this.numDraftTokens = Math.max(1, numDraftTokens);
        this.random = new Random(1234);
    }

    /**
     * 投机解码生成。
     *
     * @param context    初始上下文
     * @param maxNewTokens 最多生成多少 token
     * @return 生成的 token 数组
     */
    public int[] decode(int[] context, int maxNewTokens) {
        int[] ctx = context == null ? new int[0] : context.clone();
        int[] out = new int[maxNewTokens];
        int produced = 0;
        while (produced < maxNewTokens) {
            int budget = Math.min(maxNewTokens - produced, numSteps * numDraftTokens);
            if (budget <= 0) break;

            // ---- 1. 草稿 ----
            int[] draft = draftModel.draft(ctx, budget);
            draftedTokens += draft.length;
            if (draft.length == 0) {
                // 草稿模型没产出 → 退化为普通解码（目标模型直接给 logits）
                float[] single = targetModel.verify(ctx, EMPTY_CANDIDATES, EMPTY_ACCEPT);
                targetForwardCalls++;
                if (single == null || single.length == 0) break;
                int tok = argmax(single);
                out[produced++] = tok;
                ctx = append(ctx, tok);
                continue;
            }

            // ---- 2. 目标模型批量验证 ----
            boolean[] accept = new boolean[draft.length];
            float[] fallbackLogits = targetModel.verify(ctx, draft, accept);
            forwardCalls++;
            targetForwardCalls++;

            // ---- 3. 接受连续正确的前缀 ----
            int accepted = 0;
            for (int i = 0; i < draft.length && accepted < budget; i++) {
                if (!accept[i]) break;
                out[produced++] = draft[i];
                ctx = append(ctx, draft[i]);
                acceptedTokens++;
                accepted++;
            }

            // ---- 4. 拒绝位置用目标模型重新采样 1 个 token ----
            if (produced < maxNewTokens && fallbackLogits != null && fallbackLogits.length > 0) {
                out[produced++] = sample(fallbackLogits);
                ctx = append(ctx, out[produced - 1]);
            }
        }
        int[] result = new int[produced];
        System.arraycopy(out, 0, result, 0, produced);
        return result;
    }

    /** 追加一个 token 到上下文。 */
    private static int[] append(int[] ctx, int token) {
        int[] n = new int[ctx.length + 1];
        System.arraycopy(ctx, 0, n, 0, ctx.length);
        n[ctx.length] = token;
        return n;
    }

    /** 贪心取最大值下标。 */
    private static int argmax(float[] logits) {
        int best = 0;
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }

    /** 按 softmax 概率采样（对齐上游的处理采样器）。 */
    private int sample(float[] logits) {
        if (logits.length == 0) return 0;
        float max = Float.NEGATIVE_INFINITY;
        for (float v : logits) max = Math.max(max, v);
        double sum = 0;
        double[] probs = new double[logits.length];
        for (int i = 0; i < logits.length; i++) {
            probs[i] = Math.exp(logits[i] - max);
            sum += probs[i];
        }
        if (sum <= 0) return argmax(logits);
        double r = random.nextDouble() * sum;
        double acc = 0;
        for (int i = 0; i < probs.length; i++) {
            acc += probs[i];
            if (r <= acc) return i;
        }
        return probs.length - 1;
    }

    // ---- 统计 -------------------------------------------------------------

    /** 草稿 token 总数。 */
    public long draftedTokens() { return draftedTokens; }
    /** 被接受的草稿 token 总数。 */
    public long acceptedTokens() { return acceptedTokens; }
    /** 目标模型前向次数。 */
    public long targetForwardCalls() { return targetForwardCalls; }

    /** 草稿接受率（0..1）—— 投机解码效率的核心指标。 */
    public double acceptanceRate() {
        return draftedTokens == 0 ? 0.0 : (double) acceptedTokens / draftedTokens;
    }

    /** 加速比（理论上限 = 接受率 × 草稿数）。 */
    public double speedupFactor() {
        return acceptanceRate() * numDraftTokens;
    }

    @Override
    public String toString() {
        return "OMLXSpeculativeDecoder{draft=" + draftedTokens
                + ", accepted=" + acceptedTokens
                + ", 接受率=" + String.format("%.1f%%", acceptanceRate() * 100)
                + ", 加速比=" + String.format("%.2fx", speedupFactor()) + '}';
    }
}
