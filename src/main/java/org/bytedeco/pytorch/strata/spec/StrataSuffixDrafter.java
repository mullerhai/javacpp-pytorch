/*
 * Strata 1:1 企业级复刻 —— 后缀草稿器（SuffixDrafter / prompt lookup）。
 *
 * 1:1 对齐上游 include/strata/spec/suffix_drafter.hpp + src/spec/suffix_drafter.cpp。
 *
 * <p><b>上游算法</b>：一个 4 路（{@code WAYS = 4}）开放寻址哈希表，
 * key 是「最近 3 个 token」的混合哈希；每个槽保留最近 4 个出现位置。</p>
 * <ol>
 *   <li><b>索引</b>：每追加一个 token，就用「以它结尾的 trigram」算 key 入表；</li>
 *   <li><b>提议</b>：用当前结尾的 trigram 查表 → 拿到最近 4 个匹配位置 →
 *       逐个向前比对求最长匹配长度 → 取最长者 → 把它后面的 token 抄成草稿。</li>
 * </ol>
 *
 * <p><b>为什么高效</b>：哈希表大小是「名义容量 × 2」→ 负载率 ≤ 0.5，
 * 查找平均 1.5 次探测；比 llama.cpp 的线性扫描快一个数量级。</p>
 *
 * <p><b>哈希函数</b>（上游 {@code mix}）：MurmurHash3 的 finalizer 变体，
 * 逐字节复刻以保证与上游行为一致。</p>
 */
package org.bytedeco.pytorch.strata.spec;

import java.util.Arrays;

/**
 * Strata 后缀草稿器（1:1 对齐上游 {@code SuffixDrafter}）。
 */
public final class StrataSuffixDrafter {

    /** 上游 {@code WAYS = 4}：每个槽保留的最近位置数。 */
    public static final int WAYS = 4;

    private final int minMatch;
    private final int maxMatch;

    /** 哈希表（开放寻址，容量是 2 的幂）。 */
    private final long[] tableKeys;
    /** 每个槽的位置数组（长度 WAYS）。 */
    private final int[][] tablePos;
    /** 每个槽的有效位置数。 */
    private final int[] tableN;
    /** 表掩码（capacity - 1）。 */
    private final int mask;

    /** token 历史。 */
    private int[] hist;
    private int histSize;

    /** 上次提议的匹配长度。 */
    private int lastMatch;

    /**
     * 构造后缀草稿器。
     *
     * @param minMatch       最短匹配长度（上游至少 3）
     * @param maxMatch       最长匹配长度
     * @param capacityTokens 名义容量（哈希表大小 = 2× 名义容量，向上取 2 的幂）
     */
    public StrataSuffixDrafter(int minMatch, int maxMatch, int capacityTokens) {
        this.minMatch = Math.max(3, minMatch);
        this.maxMatch = Math.max(minMatch, maxMatch);
        int cap = 1;
        while (cap < capacityTokens * 2) cap <<= 1;
        this.mask = cap - 1;
        this.tableKeys = new long[cap];
        this.tablePos = new int[cap][WAYS];
        this.tableN = new int[cap];
        this.hist = new int[Math.max(16, capacityTokens)];
    }

    public StrataSuffixDrafter() { this(3, 32, 1 << 16); }

    /** 重置（对齐上游 {@code reset}）。 */
    public void reset() {
        Arrays.fill(tableKeys, 0L);
        for (int[] p : tablePos) Arrays.fill(p, 0);
        Arrays.fill(tableN, 0);
        histSize = 0;
        lastMatch = 0;
    }

    /** 上游 {@code mix} —— MurmurHash3 finalizer 变体。 */
    private static long mix(long x) {
        x ^= x >>> 33;
        x *= 0xff51afd7ed558ccdL;
        x ^= x >>> 33;
        x *= 0xc4ceb9fe1a85ec53L;
        return x ^ (x >>> 33);
    }

    /**
     * 以位置 {@code end} 结尾的 trigram 的 key（对齐上游 {@code key_at}）。
     *
     * <p>{@code mix(a * GOLDEN ^ mix(b + CONST) ^ (c << 1)) | 1} —— 或 1 保证不为 0
     * （0 是「空槽」的标记）。</p>
     */
    private long keyAt(int end) {
        long a = hist[end - 2] & 0xFFFFFFFFL;
        long b = hist[end - 1] & 0xFFFFFFFFL;
        long c = hist[end] & 0xFFFFFFFFL;
        return mix(a * 0x9E3779B97F4A7C15L ^ mix(b + 0x632BE59BD9B4E019L) ^ (c << 1)) | 1L;
    }

    /** 查找槽位；{@code insert=true} 时空槽会被占用。 */
    private int findSlot(long key, boolean insert) {
        int i = (int) (key & mask);
        for (int probes = 0; probes <= mask; i = (i + 1) & mask, probes++) {
            if (tableKeys[i] == key) return i;
            if (tableKeys[i] == 0L) {
                if (!insert) return -1;
                tableKeys[i] = key;
                return i;
            }
        }
        return -1;   // 表满：历史超出了容量
    }

    /**
     * 追加 token 到历史并索引（对齐上游 {@code append}）。
     */
    public void append(int[] tokens) {
        for (int t : tokens) append(t);
    }

    /** 追加单个 token。 */
    public void append(int token) {
        if (histSize >= hist.length) {
            hist = Arrays.copyOf(hist, hist.length * 2);
        }
        hist[histSize++] = token;
        int end = histSize - 1;
        if (end < 2) return;
        int slot = findSlot(keyAt(end), true);
        if (slot < 0) return;
        for (int w = WAYS - 1; w > 0; w--) tablePos[slot][w] = tablePos[slot][w - 1];
        tablePos[slot][0] = end;
        if (tableN[slot] < WAYS) tableN[slot]++;
    }

    /**
     * 提议草稿（对齐上游 {@code propose}）。
     *
     * @param maxK 最多提议几个 token
     * @param out  输出缓冲区
     * @return 提议出的 token 数（0 = 没有可复用的模式）
     */
    public int propose(int maxK, int[] out) {
        lastMatch = 0;
        int n = histSize;
        if (n < 4 || maxK <= 0) return 0;
        int cur = n - 1;
        int slot = findSlot(keyAt(cur), false);
        if (slot < 0) return 0;

        int bestEnd = 0;
        int bestLen = 0;
        for (int w = 0; w < tableN[slot]; w++) {
            int p = tablePos[slot][w];
            if (p >= cur) continue;                 // 当前位置自身
            int len = 0;
            while (len < maxMatch && len <= p && hist[p - len] == hist[cur - len]) len++;
            if (len > bestLen) { bestLen = len; bestEnd = p; }   // 最近优先 → 平局取更新的
        }
        if (bestLen < minMatch) return 0;
        lastMatch = bestLen;
        int k = 0;
        // 续写可能撞进当前后缀（周期性文本）；读到 cur 是合法的
        for (int q = bestEnd + 1; q <= cur && k < maxK; q++) out[k++] = hist[q];
        return k;
    }

    /**
     * 在追加了额外 token 的前提下提议（对齐上游 {@code propose_after}）。
     *
     * <p>上游说明：索引里只有历史的三元组，额外 token 不入索引，
     * 只是临时形成后缀。</p>
     */
    public int proposeAfter(int[] extra, int maxK, int[] out) {
        if (extra == null || extra.length == 0) return propose(maxK, out);
        int n0 = histSize;
        ensureCapacity(n0 + extra.length);
        for (int t : extra) hist[histSize++] = t;
        int k = propose(maxK, out);
        histSize = n0;
        return k;
    }

    private void ensureCapacity(int need) {
        if (need <= hist.length) return;
        hist = Arrays.copyOf(hist, Math.max(need, hist.length * 2));
    }

    /** 上次提议的匹配长度（对齐上游 {@code last_match}）。 */
    public int lastMatch() { return lastMatch; }

    /** 历史长度。 */
    public int size() { return histSize; }

    /** 历史 token 的快照。 */
    public int[] history() { return Arrays.copyOf(hist, histSize); }

    public int minMatch() { return minMatch; }
    public int maxMatch() { return maxMatch; }
}
