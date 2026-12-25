package org.bytedeco.pytorch.llm.serving;

import org.bytedeco.pytorch.Tensor;

import java.util.ArrayList;
import java.util.List;

/**
 * KV 缓存条目的显式生命周期管理。
 *
 * <p><b>为什么必须显式释放</b></p>
 *
 * <p><b>曾经的坑（sglang 单独跑就吃掉 7.1GB 显存）</b></p>
 *
 * <p>{@code pastKeyValues} 里的每一层都是一个 KV 条目，而 {@code k} / {@code v}
 * 是 JavaCPP 的 {@link Tensor} —— <b>持有设备显存，必须显式 {@code close()}</b>。</p>
 *
 * <p>我们的 runner 每一步 decode 都会拿到一份<b>新的、累计的</b> KV：
 * <pre>
 *   states(rid) = out.pastKeyValues   // ← 新的完整副本
 * </pre>
 *
 * <p>旧的 KV 条目<b>没人 close</b> —— 于是每一步 decode 都在<b>泄漏一份完整历史 KV</b>：</p>
 *
 * <pre>
 *   每 token 每请求：16 层 × 2 (K,V) × 2 kv头 × 96 维 × 4B = 24KB
 *   8 个并发 × 32 步 ≈ 6MB/请求 …… 累加起来直接吃满 8GB 显卡
 * </pre>
 *
 * <p>实测：sglang 单独跑，显存从 2.2GB 一路涨到 <b>7.1GB</b>，
 * 紧接着跑的后端必然 {@code CUDA out of memory}。</p>
 *
 * <p><b>怎么修</b>：替换 KV 之前，先把<b>旧的</b>关掉。
 * （注意：不能关<b>新</b>的那份 —— 下一轮还要用。）</p>
 */
public final class KvLifecycle {

    private KvLifecycle() { }

    /**
     * 单个 KV 条目（K / V 张量对）。
     */
    public static final class Entry {
        private final Tensor k;
        private final Tensor v;

        public Entry(Tensor k, Tensor v) {
            this.k = k;
            this.v = v;
        }

        public Tensor k() { return k; }
        public Tensor v() { return v; }

        /** 是否已释放。 */
        public boolean isClosed() {
            return (k == null || k.isNull()) && (v == null || v.isNull());
        }

        /**
         * 显式关闭这一条 KV，释放设备显存。
         *
         * <p>幂等：重复调用安全。</p>
         */
        public void close() {
            closeQuietly(k);
            closeQuietly(v);
        }
    }

    /**
     * 关闭一个 KV 条目（可能为 {@code null}）。
     */
    public static void closeQuietly(Entry entry) {
        if (entry != null) entry.close();
    }

    /**
     * 关闭一个张量（可能为 {@code null}），吞掉所有异常。
     */
    public static void closeQuietly(Tensor t) {
        if (t == null || t.isNull()) return;
        try {
            t.close();
        } catch (Throwable ignored) { }
    }

    /**
     * 释放一整组 KV（每层一个条目）。
     *
     * @param past 旧的 KV 序列；可为 {@code null}。
     */
    public static void release(List<Entry> past) {
        if (past == null) return;
        for (Entry e : past) closeQuietly(e);
    }

    /**
     * <b>用新的一组替换旧的一组，并释放旧的一组</b>。
     *
     * <p>这是最容易出错的地方：直接把 {@code select} / {@code narrow} 得到的
     * <b>视图</b>交给调用方会导致致命问题，见
     * {@link #cloneIndependent} 的说明。</p>
     *
     * @param oldPast 旧 KV（会被关闭）。
     * @param newPast 新 KV。
     */
    public static void replace(List<Entry> oldPast, List<Entry> newPast) {
        release(oldPast);
    }

    /**
     * <b>把视图克隆成独立存储</b>。
     *
     * <p><b>为什么必须 clone</b></p>
     *
     * <p>{@code select} / {@code narrow} 返回的是<b>视图</b> —— 它们<b>共享同一块底层存储</b>。
     * 批量前向输出的 KV 是 {@code [B, S, H, D]}，每个请求的切片只是它的一个 view。</p>
     *
     * <p>如果直接把 view 交给调用方存进状态：</p>
     * <ol>
     *   <li>16 个请求各自持有一份指向<b>同一个</b> {@code [16, S, H, D]} 的视图 ——
     *       显存上只占一份（这个还好），但<b>释放时机</b>完全错乱：
     *       任何一个请求 {@code release} 都会 {@code close()} 掉<b>所有 16 个请求共用的</b>
     *       那块存储；</li>
     *   <li>更致命的是 —— 批量输出本身在函数返回后<b>没人关</b>
     *       （只是把 view 交给了调用方），于是每一步 decode 都<b>泄漏一整份
     *       {@code [B, S, H, D]}</b>。64 步下来显存直接爆 → {@code CUDA out of memory}。</li>
     * </ol>
     *
     * <p><b>所以</b>：每个请求的 KV 必须 {@code clone} 成<b>独立存储</b>；
     * 批量输出在分发完后<b>立刻关掉</b>。</p>
     *
     * <p><b>代价</b>：多一次拷贝（每个请求 S×H×D 个 float）——
     * 相比一次前向的算力开销可以忽略，换来的是显存可控。</p>
     *
     * @param view 视图张量（{@code select} / {@code narrow} 的结果）。
     * @return 独立存储的张量；入参为 {@code null} 时返回 {@code null}。
     */
    public static Tensor cloneIndependent(Tensor view) {
        if (view == null || view.isNull()) return null;
        return view.clone();
    }

    /**
     * 计算 KV 的历史长度。
     *
     * <p><b>需要知道注意力头数</b>才能判定长度在哪一维 ——
     * 用 {@link #pastLen(List, int)} 传入 {@code nHeads}（推荐）。</p>
     *
     * <p>不带头数的版本用启发式（见 {@link #layoutOf}），仅在头数未知时使用。</p>
     *
     * @param past KV 序列。
     * @return 历史长度；空序列返回 0。
     */
    public static int pastLen(List<Entry> past) {
        if (past == null || past.isEmpty()) return 0;
        Entry first = past.get(0);
        if (first == null || first.k() == null || first.k().isNull()) return 0;
        long[] shape = first.k().shape();
        if (shape.length < 3) return 0;
        // 3 维 [B, T, D] → 长度在 dim 1
        if (shape.length == 3) return (int) shape[1];
        // 4 维：按布局判定
        return (layoutOf(past) == Layout.HEADS_FIRST) ? (int) shape[2] : (int) shape[1];
    }

    /**
     * 计算 KV 的历史长度（<b>已知头数</b>的精确版本）。
     *
     * <p>已知 {@code nHeads} 时布局判定是<b>确定的</b>：
     * {@code shape[1] == nHeads} → {@link Layout#HEADS_FIRST}，
     * 否则 {@code shape[2] == nHeads} → {@link Layout#TIME_FIRST}。</p>
     *
     * @param past   KV 序列。
     * @param nHeads 注意力头数；{@code <= 0} 表示未知（走启发式）。
     * @return 历史长度；空序列返回 0。
     */
    public static int pastLen(List<Entry> past, int nHeads) {
        if (past == null || past.isEmpty()) return 0;
        Entry first = past.get(0);
        if (first == null || first.k() == null || first.k().isNull()) return 0;
        long[] shape = first.k().shape();
        if (shape.length < 3) return 0;
        if (shape.length == 3) return (int) shape[1];
        if (nHeads > 0) {
            if (shape[1] == nHeads) return (int) shape[2];
            if (shape[2] == nHeads) return (int) shape[1];
        }
        return (layoutOf(past) == Layout.HEADS_FIRST) ? (int) shape[2] : (int) shape[1];
    }

    /**
     * KV 张量的布局。
     */
    public enum Layout {
        /** {@code [B, nHeads, T, headDim]} —— 引擎标准（vLLM / SGLang / MiniCausalLM）。 */
        HEADS_FIRST,
        /** {@code [B, T, nHeads, headDim]} —— 早期 / 手工构造的布局。 */
        TIME_FIRST
    }

    /**
     * 判断一组 KV 的布局。
     *
     * <p><b>启发式</b>：注意力头数一般<b>不大于</b>历史长度 —— 头数是模型结构
     * （4/8/12/16…），而历史长度是运行时增长到几十上百的。
     * 所以 <b>dim 1 明显小于 dim 2</b> 时判为 {@link Layout#HEADS_FIRST}。</p>
     *
     * <p><b>局限</b>：当历史长度还很小（{@code T <= nHeads}）时无法区分。
     * 这种情况下应该用 {@link #pastLen(List, int)} 传入已知头数。</p>
     *
     * @param past KV 序列。
     * @return 布局；空序列按 {@link Layout#HEADS_FIRST} 处理。
     */
    public static Layout layoutOf(List<Entry> past) {
        if (past == null || past.isEmpty()) return Layout.HEADS_FIRST;
        Entry first = past.get(0);
        if (first == null || first.k() == null || first.k().isNull()) return Layout.HEADS_FIRST;
        long[] shape = first.k().shape();
        if (shape.length < 4) return Layout.HEADS_FIRST;
        long d1 = shape[1];
        long d2 = shape[2];
        // dim1 == dim2 → 头数 == 长度，两种布局等价
        if (d1 == d2) return Layout.HEADS_FIRST;
        return (d1 < d2) ? Layout.HEADS_FIRST : Layout.TIME_FIRST;
    }

    /**
     * 判断一组 KV 的布局（<b>已知头数</b>的精确版本）。
     *
     * @param past   KV 序列。
     * @param nHeads 注意力头数；{@code <= 0} 表示未知（走启发式）。
     * @return 布局。
     */
    public static Layout layoutOf(List<Entry> past, int nHeads) {
        if (past == null || past.isEmpty()) return Layout.HEADS_FIRST;
        Entry first = past.get(0);
        if (first == null || first.k() == null || first.k().isNull()) return Layout.HEADS_FIRST;
        long[] shape = first.k().shape();
        if (shape.length < 4) return Layout.HEADS_FIRST;
        if (nHeads > 0) {
            if (shape[1] == nHeads) return Layout.HEADS_FIRST;
            if (shape[2] == nHeads) return Layout.TIME_FIRST;
        }
        return layoutOf(past);
    }

    /**
     * 把一组 KV 包装成条目列表（不复制数据）。
     *
     * @param ks 每层的 K 张量。
     * @param vs 每层的 V 张量。
     * @return 条目列表。
     */
    public static List<Entry> wrap(List<Tensor> ks, List<Tensor> vs) {
        List<Entry> out = new ArrayList<>();
        int n = Math.min(ks.size(), vs.size());
        for (int i = 0; i < n; i++) {
            out.add(new Entry(ks.get(i), vs.get(i)));
        }
        return out;
    }
}
