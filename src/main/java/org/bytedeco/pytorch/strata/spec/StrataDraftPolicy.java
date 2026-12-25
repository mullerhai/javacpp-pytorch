/*
 * Strata 1:1 企业级复刻 —— 投机解码草稿策略（DraftPolicy）。
 *
 * 1:1 对齐上游 include/strata/spec/draft_policy.hpp + src/spec/draft_policy.cpp。
 *
 * <p><b>上游核心思想</b>：每一轮验证前，先决定「验证窗口的大小」与
 * 「草稿来源是 MTP 还是 lookup（后缀 n-gram）」。判据不是命中率本身，
 * 而是「<b>每毫秒预期提交的 token 数</b>」：</p>
 * <pre>{@code
 * MTP     E = 该窗口尺寸历史平均提交的 token 数（EMA），成本 = 该尺寸的实测轮次耗时
 * lookup  E(k) = 1 + q + q^2 + ... + q^k   （q = 匹配长度相近的 lookup 草稿接受率）
 *         成本 = k + 1 个 token 的轮次耗时
 * }</pre>
 * <p>只有当 lookup 的 E/成本 比 MTP 高出 {@code margin} 时才切到 lookup。</p>
 *
 * <p><b>关键工程细节</b>：</p>
 * <ul>
 *   <li>未实测的窗口尺寸，用「先验形状 + 已测尺寸按出现次数加权外推」估计成本；</li>
 *   <li>首次使用某尺寸时要捕获它的计算图 → 这一轮的耗时不代表真实成本
 *       （{@code clamp_sample} 把它压到已知值的 2 倍以内）；</li>
 *   <li>长期未测量的尺寸会被「重新试探」（{@code stale}），避免一次卡顿永久淘汰某尺寸；</li>
 *   <li>成本按上下文长度分 3 桶（&lt;6K / &lt;24K / 更长）—— attention 在长上下文更贵。</li>
 * </ul>
 */
package org.bytedeco.pytorch.strata.spec;

/**
 * Strata 投机解码草稿策略（1:1 对齐上游 {@code DraftPolicy}）。
 */
public final class StrataDraftPolicy {

    /** 上游 {@code kMaxT = 16}。 */
    public static final int MAX_T = 16;
    /** 上游 {@code kBuckets = 4}（按匹配长度分桶）。 */
    public static final int BUCKETS = 4;
    /** 上游 {@code kCtxBuckets = 3}（按上下文长度分桶）。 */
    public static final int CTX_BUCKETS = 3;

    /** 上游 {@code kShape}：窗口尺寸 → 成本形状（相对 1 个 token）。 */
    private static final double[] SHAPE = {
            0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6,
            4.0, 4.4, 4.8, 5.2, 5.6, 6.0, 6.4, 6.8};
    /** 上游 {@code kCostAlpha = 0.1}：轮次耗时的 EMA 权重。 */
    private static final double COST_ALPHA = 0.1d;
    /** 上游 {@code kTokAlpha = 0.05}：MTP 窗口产出 token 数的 EMA 权重。 */
    private static final double TOK_ALPHA = 0.05d;
    /** 上游 {@code kDecay = 0.97}：lookup 计数的衰减。 */
    private static final double DECAY = 0.97d;
    /** 上游 {@code kPriorQ}：各匹配长度桶的先验接受率。 */
    private static final double[] PRIOR_Q = {0.75d, 0.88d, 0.93d, 0.96d};
    /** 上游 {@code kPriorN = 4.0}：先验的等效观测数。 */
    private static final double PRIOR_N = 4.0d;
    /** 上游 {@code kProbes = 3}：某尺寸在被猜测成本否决前最多试探的次数。 */
    private static final int PROBES = 3;
    /** 上游 {@code kStaleRounds = 300.0}：多久没测量算「陈旧」。 */
    private static final double STALE_ROUNDS = 300.0d;

    /** 策略选择结果（对齐上游 {@code Pick}）。 */
    public static final class Pick {
        /** 是否使用 lookup（后缀草稿）而非 MTP。 */
        public final boolean lookup;
        /** 窗口尺寸（1 + 草稿数）。 */
        public final int t;

        Pick(boolean lookup, int t) {
            this.lookup = lookup;
            this.t = t;
        }

        @Override
        public String toString() {
            return "Pick{" + (lookup ? "lookup" : "MTP") + ", t=" + t + '}';
        }
    }

    private final int maxT;
    private final double margin;

    /** 允许的窗口尺寸位掩码（bit t = 尺寸 t）。 */
    private int sizes = ~0;
    /** 成本表：上下文桶 × 窗口尺寸。 */
    private final double[][] cost = new double[CTX_BUCKETS][MAX_T + 1];
    /** 成本表的样本数。 */
    private final double[][] costN = new double[CTX_BUCKETS][MAX_T + 1];
    /** 各尺寸最后被测量的轮次。 */
    private final double[][] last = new double[CTX_BUCKETS][MAX_T + 1];
    /** 当前上下文桶。 */
    private int bk = 0;
    /** MTP 窗口尺寸 → 平均提交 token 数（EMA）。 */
    private final double[] mtpTok = new double[MAX_T + 1];
    /** MTP 窗口尺寸 → 样本数。 */
    private final double[] mtpN = new double[MAX_T + 1];
    /** lookup 草稿被接受数（按匹配长度分桶，衰减计数）。 */
    private final double[] ok = new double[BUCKETS];
    /** lookup 窗口被提前截断数（按匹配长度分桶，衰减计数）。 */
    private final double[] bad = new double[BUCKETS];
    /** 已观测的轮次总数。 */
    private double rounds;

    public StrataDraftPolicy(int maxT, double margin) {
        this.maxT = Math.min(Math.max(maxT, 1), MAX_T);
        this.margin = margin;
    }

    public StrataDraftPolicy(int maxT) { this(maxT, 0.03d); }

    // ------------------------------------------------------------------
    // 窗口尺寸约束
    // ------------------------------------------------------------------

    /** 设置允许的窗口尺寸位掩码（bit t = 尺寸 t；bit 1 永远保留）。 */
    public void setSizes(int mask) { this.sizes = mask | 2; }

    /** 禁用某个尺寸（它的 window graph 装不下）。 */
    public void disable(int t) {
        if (t > 1 && t <= MAX_T) sizes &= ~(1 << t);
    }

    /** 某尺寸是否允许。 */
    public boolean allowed(int t) { return t >= 1 && t <= maxT && ((sizes >>> t) & 1) != 0; }

    /** ≤ t 的最大允许尺寸（都没有则返回 1）。 */
    public int fit(int t) {
        for (int x = Math.min(t, maxT); x > 1; x--) {
            if (allowed(x)) return x;
        }
        return 1;
    }

    public int maxT() { return maxT; }
    public int sizes() { return sizes; }

    // ------------------------------------------------------------------
    // 成本模型
    // ------------------------------------------------------------------

    /** 匹配长度 → 桶号（对齐上游 {@code bucket}）。 */
    static int bucket(int match) {
        return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
    }

    /** 某匹配长度下 lookup 草稿的当前接受率 q（对齐上游 {@code lookup_rate}）。 */
    public double lookupRate(int match) {
        int b = bucket(match);
        return (ok[b] + PRIOR_N * PRIOR_Q[b]) / (ok[b] + bad[b] + PRIOR_N);
    }

    /** 某窗口尺寸的轮次成本（毫秒）—— 实测值或按先验形状外推（对齐上游 {@code cost_ms}）。 */
    public double costMs(int t) {
        t = Math.min(Math.max(t, 1), MAX_T);
        if (cost[bk][t] > 0) return cost[bk][t];
        // 从已测尺寸外推，按出现次数加权
        double num = 0.0d, den = 0.0d;
        for (int u = 1; u <= MAX_T; u++) {
            if (costN[bk][u] > 0) {
                double w = Math.min(costN[bk][u], 20.0d);
                num += w * cost[bk][u] * SHAPE[t] / SHAPE[u];
                den += w;
            }
        }
        return den > 0 ? num / den : SHAPE[t];
    }

    /** MTP 窗口尺寸 t 的平均提交 token 数（EMA）。 */
    public double mtpTokens(int t) {
        if (t < 1 || t > MAX_T || mtpN[t] == 0) return 1.0d;
        return mtpTok[t];
    }

    /** 某尺寸是否长期未测量（对齐上游 {@code stale}）。 */
    public boolean stale(int t) {
        if (t < 1 || t > MAX_T) return false;
        if (costN[bk][t] == 0) return false;
        return rounds - last[bk][t] > STALE_ROUNDS;
    }

    /**
     * 上下文位置 → 成本桶（对齐上游 {@code set_context}）。
     *
     * <p>上游：{@code < 6K → 0}、{@code < 24K → 1}、{@code 更长 → 2}。</p>
     */
    public void setContext(long pos) {
        int nb = pos < 6000 ? 0 : pos < 24000 ? 1 : 2;
        if (nb == bk) return;
        boolean has = false;
        for (int t = 1; t <= MAX_T; t++) has |= costN[nb][t] > 0;
        if (!has) {
            // 该长度还没数据 → 取最近的、有数据的桶作为先验
            for (int d = 1; d < CTX_BUCKETS && !has; d++) {
                for (int src : new int[]{nb - d, nb + d}) {
                    if (src < 0 || src >= CTX_BUCKETS || has) continue;
                    for (int t = 1; t <= MAX_T; t++) {
                        if (costN[src][t] > 0) {
                            cost[nb][t] = cost[src][t];
                            costN[nb][t] = costN[src][t];
                        }
                    }
                    boolean any = false;
                    for (int t = 1; t <= MAX_T; t++) any |= costN[nb][t] > 0;
                    has = any;
                    if (has) break;
                }
            }
        }
        bk = nb;
    }

    /** 播种成本表（对齐上游 {@code seed_costs}）。 */
    public void seedCosts(double[] ms, int n, double weight, int bucket) {
        int b = Math.min(Math.max(bucket, 0), CTX_BUCKETS - 1);
        for (int t = 1; t <= Math.min(n, MAX_T); t++) {
            if (ms[t - 1] > 0.0d && costN[b][t] == 0) {
                cost[b][t] = ms[t - 1];
                costN[b][t] = weight;
            }
        }
    }

    // ------------------------------------------------------------------
    // 策略选择
    // ------------------------------------------------------------------

    /**
     * 选择本轮的窗口（对齐上游 {@code choose}）。
     *
     * @param tMtp     MTP 提供的窗口尺寸
     * @param lookupK  lookup 草稿的长度（0 = 没有）
     * @param match    lookup 的匹配长度
     */
    public Pick choose(int tMtp, int lookupK, int match) {
        Pick p = new Pick(false, Math.min(Math.max(tMtp, 1), maxT));
        if (lookupK <= 0) return p;

        double base = mtpTokens(p.t) / costMs(p.t);
        double q = lookupRate(match);
        double e = 1.0d, qi = 1.0d, best = 0.0d;
        int bestT = 0;
        for (int k = 1; k <= Math.min(lookupK, maxT - 1); k++) {
            qi *= q;
            e += qi;
            if (!allowed(k + 1)) continue;
            double r = e / costMs(k + 1);
            if (r > best) { best = r; bestT = k + 1; }
        }
        int tFull = fit(Math.min(lookupK, maxT - 1) + 1);
        if (bestT > 0 && best > base * (1.0d + margin)) {
            boolean useLookup = true;
            int useT = bestT;
            // 更宽的尺寸成本陈旧 → 重新测量，避免一次慢把某尺寸永久淘汰
            if (bestT < tFull && q >= 0.85d && stale(tFull)) useT = tFull;
            return new Pick(useLookup, useT);
        }
        // 猜测的成本会让策略永远不去测某个尺寸：
        // 前几次「有把握的 lookup」需要未测量的尺寸时，先试探它
        if (tFull > p.t && tFull > 1 && q >= 0.85d && stale(tFull)) {
            return new Pick(true, tFull);
        }
        return p;
    }

    /**
     * 观测一轮的结果（对齐上游 {@code observe}）。
     *
     * @param lookup   是否用了 lookup
     * @param t        窗口尺寸
     * @param accepted 采纳的草稿数
     * @param match    lookup 的匹配长度
     * @param roundMs  本轮耗时（毫秒）
     */
    public void observe(boolean lookup, int t, int accepted, int match, double roundMs) {
        t = Math.min(Math.max(t, 1), MAX_T);
        if (roundMs > 0) {
            roundMs = clampSample(t, roundMs);
            double alpha = Math.max(COST_ALPHA, 1.0d / (costN[bk][t] + 1.0d));
            cost[bk][t] = costN[bk][t] > 0
                    ? (1.0d - alpha) * cost[bk][t] + alpha * roundMs
                    : roundMs;
            costN[bk][t] += 1.0d;
            last[bk][t] = rounds;
        }
        rounds += 1.0d;
        if (lookup) {
            int b = bucket(match);
            ok[b] = DECAY * ok[b] + accepted;
            bad[b] = DECAY * bad[b] + (accepted < t - 1 ? 1.0d : 0.0d);
        } else {
            double got = accepted + 1.0d;
            mtpTok[t] = mtpN[t] > 0 ? (1.0d - TOK_ALPHA) * mtpTok[t] + TOK_ALPHA * got : got;
            mtpN[t] += 1.0d;
        }
    }

    /**
     * 样本钳制（对齐上游 {@code clamp_sample}）。
     *
     * <p>首次使用某尺寸时要捕获它的计算图 → 那一轮的耗时不代表真实成本，
     * 压到「已知值的 2 倍」以内，避免一次图捕获把某尺寸永久淘汰。</p>
     */
    private double clampSample(int t, double ms) {
        double known = costMs(t);
        if (costN[bk][t] == 0) {
            for (int u = 1; u <= MAX_T; u++) {
                if (costN[bk][u] > 0) return known;
            }
            return ms;
        }
        return Math.min(ms, 2.0d * known);
    }

    /** 成本表文本（对齐上游 {@code cost_table_text}）。 */
    public String costTableText() {
        StringBuilder sb = new StringBuilder();
        for (int t = 1; t <= MAX_T; t++) {
            if (costN[bk][t] <= 0) continue;
            if (sb.length() > 0) sb.append(' ');
            sb.append('T').append(t).append(':')
              .append(String.format("%.1f", cost[bk][t]))
              .append("(n=").append((long) costN[bk][t]).append(')');
        }
        return sb.toString();
    }

    public double rounds() { return rounds; }
    public int contextBucket() { return bk; }
}
