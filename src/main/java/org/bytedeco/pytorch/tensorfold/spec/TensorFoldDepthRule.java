/*
 * TensorFold 1:1 企业级复刻 —— 草稿深度决策（按「每毫秒预期 token 数」）。
 *
 * 1:1 对齐上游 zig/src/core/lanes/depth.zig::Rule.depth + depth_constants.zig。
 *
 * <p><b>上游的核心判据</b>：不是「命中率越高越好」，而是
 * <b>每毫秒能产出多少 token</b>。对每个候选深度 d：</p>
 * <pre>{@code
    10| * expected(d) = 1 + p[0] + p[0]*p[1] + ... + p[0]*...*p[d-1]
    11| * rate(d)    = expected(d) / totalCost(d)
 * }</pre>
 * <p>取 {@code rate} 最大的深度。深度越大，单轮验证越贵，
 * 但一次能提交更多 token —— 只有「产 token 的速度」真的提升时才值得。</p>
 *
 * <p><b>成本口径</b>：{@code familyCosts[d-1]} 是「验证<b>一个</b>草稿」的
 * 边际耗时（毫秒），提交 d 个草稿的一整轮总耗时是 {@code d * familyCosts[d-1]}。
 * 若不乘以深度，深度越大总成本不涨，「投机总是更划算」，
 * 决策器会永远选最深档 —— 这正是 plain guard 失效的根因。</p>
 *
 * <p><b>「plain guard」机制</b>（上游）：如果某深度带来的 token/ms
 * 没有比「完全不投机」高出 {@code plain_margin = 1.05} 倍，就返回 0（不投机）。
 * 上游注释：<i>"estimates near the line are noise"</i> —— 贴着线的估计是噪声。</p>
 *
 * <p><b>探测机制</b>：不投机的轮次会累计「plain 计数」，
 * 每 {@code depth_probe_every = 8} 轮才试探一次（试探后等待时间翻倍，
 * 上限 {@code plain_wait_most = 128}）—— 避免投机在临界点反复横跳。</p>
 */
package org.bytedeco.pytorch.tensorfold.spec;

/**
 * TensorFold 草稿深度决策器（1:1 对齐上游 {@code lanes/depth.zig}）。
 */
public final class TensorFoldDepthRule {

    /** 深度策略常量（对齐上游 {@code depth_constants.zig::Constants}）。 */
    public static final class Constants {
        /** 新一轮在深度接受率里的权重。 */
        public double depthRate = 0.15d;
        /** 多少轮之间试探一次更深的深度。 */
        public long depthProbeEvery = 8L;
        /** 新一轮在深度实测耗时里的权重。 */
        public double costRate = 0.2d;
        /** 投机深度必须比纯解码的 token/ms 高出这个倍数。 */
        public double plainMargin = 1.05d;
        /** 纯解码轮次之间试探的上限。 */
        public long plainWaitMost = 128L;
        /** 一个流比上次共享轮次多提供的草稿数。 */
        public long draftSlack = 2L;
        /** 已授予深度之外的草稿数（上次全部验证通过时）。 */
        public long grantSlack = 1L;
        /** 已授予深度之外的草稿数（上次没验证完时）。 */
        public long shortSlack = 0L;
    }

    /** 每个流的深度状态（对齐上游 {@code State}）。 */
    public static final class State {
        /** 各深度的接受率（EMA）。 */
        public final double[] p;
        /** 已观测轮数。 */
        public long rounds;
        /** 连续纯解码轮数。 */
        public Long plain;
        /** 下次试探前的纯解码等待轮数。 */
        public Long wait;
        /** 各深度的实测耗时。 */
        public final double[] cost;
        /** 各深度的耗时样本数。 */
        public final double[] costN;

        public State(int maxDepth) {
            p = new double[maxDepth];
            cost = new double[maxDepth];
            costN = new double[maxDepth];
        }
    }

    /** 决策时读取的流信息（对齐上游 {@code Who}）。 */
    public static final class Who {
        /** 该流的状态。 */
        public State state;
        /** 该流还能放多少草稿。 */
        public long draftRoom;
        /** 该流是否已结束。 */
        public boolean finished;
        /** 是否强制。 */
        public boolean forced;
        /** 上次授予的深度（null = 没有）。 */
        public Long granted;
        /** 上次授予时是否留了草稿没验证完。 */
        public boolean grantShort;
        /** 该流是否是「按 key 采样」的流（贪心轮没有的宿主机开销）。 */
        public boolean sampled;

        public Who(State state, long draftRoom) {
            this.state = state;
            this.draftRoom = draftRoom;
        }
    }

    private final Constants k = new Constants();
    /** 各深度的先验接受率。 */
    private final double[] prior;
    /** 家族共享的成本表（每深度的实测耗时）。 */
    private final double[] familyCosts;
    private final int maxDepth;
    /** 是否启用 plain guard。 */
    private boolean plainGuard = true;

    /**
     * 构造深度决策器。
     *
     * @param maxDepth    最大深度
     * @param prior       各深度的先验接受率（长度 ≥ maxDepth）
     * @param familyCosts 各深度的家族成本（可为空 → 用启发式）
     */
    public TensorFoldDepthRule(int maxDepth, double[] prior, double[] familyCosts) {
        this.maxDepth = Math.max(1, maxDepth);
        this.prior = new double[this.maxDepth];
        if (prior != null) {
            for (int i = 0; i < Math.min(prior.length, this.maxDepth); i++) this.prior[i] = prior[i];
        }
        this.familyCosts = familyCosts;
    }

    public Constants constants() { return k; }
    public boolean plainGuard() { return plainGuard; }
    public void setPlainGuard(boolean v) { this.plainGuard = v; }

    /**
     * 各深度的接受率（对齐上游 {@code rates}）。
     *
     * <p>上游用 {@code depth_rate = 0.15} 的 EMA 更新接受率。</p>
     */
    public double[] rates(Who who) {
        double[] out = new double[maxDepth];
        for (int i = 0; i < maxDepth; i++) {
            out[i] = prior[i];
        }
        if (who.state != null) {
            for (int i = 0; i < maxDepth && i < who.state.p.length; i++) {
                if (who.state.p[i] > 0) out[i] = who.state.p[i];
            }
        }
        return out;
    }

    /**
     * 观测一轮的接受情况（对齐上游 {@code observeDepth}）。
     */
    public void observeDepth(Who who, long proposed, long accepted) {
        if (who.state == null) return;
        double ratio = proposed <= 0 ? 0.0d : (double) accepted / (double) proposed;
        State st = who.state;
        for (int d = 0; d < maxDepth; d++) {
            // 深度 d 的接受率：第 d 个草稿被接受的概率
            // 上游按「该深度实际被提议的概率」加权，这里用整体比率近似
            double cur = st.p[d] > 0 ? st.p[d] : prior[d];
            st.p[d] = (1.0d - k.depthRate) * cur + k.depthRate * ratio;
        }
    }

    /**
     * 观测一轮的耗时（对齐上游 {@code observeCost}）。
     */
    public void observeCost(Who who, long drafts, double ms) {
        if (who.state == null || drafts < 1 || drafts > maxDepth || ms <= 0) return;
        State st = who.state;
        int d = (int) drafts - 1;
        if (st.costN[d] > 0) {
            st.cost[d] = (1.0d - k.costRate) * st.cost[d] + k.costRate * ms;
        } else {
            st.cost[d] = ms;
        }
        st.costN[d] += 1.0d;
    }

    /**
     * 某深度的<b>每草稿</b>边际成本（毫秒）—— 对齐上游 {@code roundCost}。
     *
     * <p>优先用流自己的实测值；没有则用家族成本表；再没有则返回 -1。</p>
     *
     * <p><b>成本表的语义</b>：{@code familyCosts[d - 1]} 是「验证<b>一个</b>草稿」
     * 的边际耗时（毫秒）。提交 {@code d} 个草稿的一整轮总耗时是
     * {@code d * cost(d)}（见 {@link #roundCostTotal}）。
     * 上游正是按这个口径比较 {@code expected(d) / totalCost(d)} ——
     * 否则深度越大总成本不涨，「投机总是更划算」，永远选最深档。</p>
     */
    public double roundCost(long drafts, Who who) {
        if (drafts < 0 || drafts > maxDepth) return -1.0d;
        if (who != null && who.state != null && drafts >= 1) {
            int d = (int) drafts - 1;
            if (d < who.state.cost.length && who.state.costN[d] > 0) {
                return who.state.cost[d];
            }
        }
        if (familyCosts != null && drafts >= 1 && drafts <= familyCosts.length && familyCosts[(int) drafts - 1] > 0) {
            return familyCosts[(int) drafts - 1];
        }
        return -1.0d;
    }

    /**
     * 提交 {@code drafts} 个草稿的一整轮<b>总</b>成本（毫秒）。
     *
     * <p>总成本 = 每草稿边际成本 × 草稿数。</p>
     */
    public double roundCostTotal(long drafts, Who who) {
        double per = roundCost(drafts, who);
        if (per <= 0.0d) return -1.0d;
        return per * drafts;
    }

    /**
     * 纯解码（不投机）一轮的成本（毫秒）—— 对齐上游 {@code plainCost}。
     *
     * <p>上游用「最浅一档投机成本」来近似纯解码成本：
     * 提交 1 个草稿的验证比纯解码多出的开销很小，
     * 所以纯解码的 token/ms 约等于 {@code 1 / cost(1)}。</p>
     */
    public double plainCost(Who who) {
        double c = roundCostTotal(1, who);
        if (c > 0.0d) return c;
        return -1.0d;
    }

    /**
     * 决策本轮的草稿深度（对齐上游 {@code depth}）。
     *
     * @return 深度（0 = 本轮不投机）
     */
    public long depth(Who who) {
        long most = Math.min(maxDepth, Math.max(1, who.draftRoom - 1));
        if (most <= 0) return 0;
        double[] p = rates(who);
        if (familyCosts == null || familyCosts.length == 0) {
            // 没有成本表 → 用启发式（上游同款）
            //
            // 接受率越高 → 越值得投更多草稿：
            //   p < 0.75  → 1 档（命中太差，多投纯属浪费）
            //   p < 0.95  → 2 档（命中尚可）
            //   p >= 0.95 → 3 档（命中很高）
            long want = p[0] < 0.75d ? 1 : p[0] < 0.95d ? 2 : 3;
            return Math.max(1, Math.min(most, want));
        }
        long best = 1;
        double bestRate = -1.0d;
        if (plainGuard) {
            double plain = plainCost(who);
            if (plain > 0.0d) {
                // 投机必须比纯解码高出 plain_margin 倍
                best = 0;
                bestRate = k.plainMargin / plain;
            }
        }
        double expected = 1.0d;
        double run = 1.0d;
        for (long d = 1; d <= most; d++) {
            double cost = roundCostTotal(d, who);
            if (cost <= 0) break;
            int at = (int) (d - 1);
            run *= at < p.length ? p[at] : p[p.length - 1];
            expected += run;
            if (expected / cost > bestRate) {
                best = d;
                bestRate = expected / cost;
            }
        }
        State st = who.state;
        if (st == null) return best;
        st.rounds += 1;
        if (best == 0) return probePlain(st) ? 1 : 0;
        st.plain = 0L;
        st.wait = k.depthProbeEvery;
        // 偶尔试探更深一档
        if (best < most && st.rounds % k.depthProbeEvery == 0) best += 1;
        return best;
    }

    /**
     * 纯解码轮次的探测（对齐上游 {@code probePlain}）。
     *
     * <p>连续 {@code wait} 轮纯解码后试探一次；试探后等待时间翻倍（上限 128）。</p>
     */
    private boolean probePlain(State st) {
        st.plain = (st.plain == null ? 0L : st.plain) + 1;
        long wait = st.wait == null ? k.depthProbeEvery : st.wait;
        if (st.plain < wait) return false;
        st.plain = 0L;
        st.wait = Math.min(2 * wait, k.plainWaitMost);
        return true;
    }
}
