/*
 * Strata 1:1 企业级复刻 —— 专家驻留层（Expert Residency Tier）。
 *
 * 1:1 对齐上游 include/strata/core/expert_cache.hpp 的「静态驻留计划」思想。
 *
 * <p><b>上游的问题陈述（照抄其 WHY 段落的核心）</b>：</p>
 * <blockquote>
 * 专家池是引擎最大的单项开销：实测<b>每 token 663.6 MB 的专家字节</b>，
 * 在 40 GB/s 下是 <b>16.2 ms</b>，而一个 token 总共约 53 ms；
 * CPU 侧只有 1.055 ms 能被流水掩盖 —— <b>96% 的 CPU 工作是暴露的</b>，
 * 因为残余链是严格串行的。
 * </blockquote>
 *
 * <p><b>上游的解法</b>：把一部分专家放进 VRAM，让 GPU 直接算它们，
 * CPU 只读未命中的部分。因此需要一个「(层, 专家) → 槽位」的常驻表。</p>
 *
 * <p><b>上游的关键设计决策（1:1 复刻）</b>：</p>
 * <ol>
 *   <li><b>不是「首次缺失填充」</b> —— 上游实测 compulsory-miss 策略
 *       的命中率只有 {@code h = 0.4864}；改成<b>按路由频率排序的静态驻留计划</b>后
 *       达到 {@code h = 0.6447}（十折留一法），差距约 4 ms 的排空时间。</li>
 *   <li><b>频率表来自 profile 文件</b> —— 一个 prompt 上构建的 profile
 *       可以在另一个 prompt 上打分，这是唯一能知道它是否可迁移的办法。</li>
 *   <li><b>槽位索引就是内核需要的</b> —— 不存布尔掩码再推导，
 *       因为「两处用不同的方式重新推导同一张表」是 bug 温床。</li>
 * </ol>
 */
package org.bytedeco.pytorch.strata.cache;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Strata 专家驻留层（1:1 对齐上游 {@code expert_cache.hpp} 的常驻计划）。
 */
public final class StrataExpertResidency implements AutoCloseable {

    /** 「不在驻留集」的标记（对齐上游 {@code kNotResident}）。 */
    public static final int NOT_RESIDENT = -1;

    /** 计划文件魔数（上游 {@code "STRP"}）。 */
    private static final int PROFILE_MAGIC = 0x53545250;

    /** 一条 (层, 专家) 记录。 */
    public static final class Entry implements Comparable<Entry> {
        /** 层号。 */
        public final int layer;
        /** 专家号。 */
        public final int expert;

        public Entry(int layer, int expert) {
            this.layer = layer;
            this.expert = expert;
        }

        @Override
        public int compareTo(Entry o) {
            int c = Integer.compare(layer, o.layer);
            return c != 0 ? c : Integer.compare(expert, o.expert);
        }

        @Override
        public boolean equals(Object o) {
            if (!(o instanceof Entry)) return false;
            Entry e = (Entry) o;
            return layer == e.layer && expert == e.expert;
        }

        @Override
        public int hashCode() { return layer * 31 + expert; }

        @Override
        public String toString() { return "(L" + layer + ",E" + expert + ")"; }
    }

    private final int numLayers;
    private final int numExperts;
    private final int slots;
    /** (层, 专家) → 槽位；-1 = 不驻留。 */
    private final int[] residency;
    /** 槽位 → (层, 专家)。 */
    private final Entry[] slotOwner;
    /** 路由频率表（可选，用于自适应层的热度统计）。 */
    private final long[] heat;

    private long hits;
    private long misses;

    /**
     * 构造驻留层。
     *
     * @param numLayers 层数
     * @param numExperts 每层的专家数
     * @param slots     驻留槽位数
     */
    public StrataExpertResidency(int numLayers, int numExperts, int slots) {
        this.numLayers = Math.max(1, numLayers);
        this.numExperts = Math.max(1, numExperts);
        this.slots = Math.max(0, slots);
        this.residency = new int[this.numLayers * this.numExperts];
        Arrays.fill(this.residency, NOT_RESIDENT);
        this.slotOwner = new Entry[this.slots];
        this.heat = new long[this.numLayers * this.numExperts];
    }

    /**
     * 用「按频率排序的驻留计划」填充（对齐上游 {@code read_expert_profile}）。
     *
     * @param ranked 按路由频率降序排好的 (层, 专家) 列表
     */
    public void applyPlan(List<Entry> ranked) {
        Arrays.fill(residency, NOT_RESIDENT);
        Arrays.fill(slotOwner, null);
        int n = Math.min(ranked.size(), slots);
        for (int i = 0; i < n; i++) {
            Entry e = ranked.get(i);
            int idx = e.layer * numExperts + e.expert;
            if (idx < 0 || idx >= residency.length) continue;
            residency[idx] = i;
            slotOwner[i] = e;
        }
    }

    /**
     * 从「频率表」构造驻留计划（对齐上游 {@code make_profile.py} 的行为）。
     *
     * <p>按频率降序取前 {@code slots} 个 (层, 专家)。</p>
     *
     * @param frequency 频率表，长度 = numLayers * numExperts，索引 = layer * numExperts + expert
     */
    public void applyFrequencyPlan(long[] frequency) {
        List<Entry> all = new ArrayList<>(frequency.length);
        for (int l = 0; l < numLayers; l++) {
            for (int e = 0; e < numExperts; e++) {
                all.add(new Entry(l, e));
            }
        }
        all.sort((a, b) -> {
            long fa = frequency[a.layer * numExperts + a.expert];
            long fb = frequency[b.layer * numExperts + b.expert];
            if (fa != fb) return Long.compare(fb, fa);   // 降序
            return a.compareTo(b);                        // 平局按 (层, 专家)
        });
        applyPlan(all);
    }

    /** 某 (层, 专家) 的槽位；不在驻留集返回 {@link #NOT_RESIDENT}。 */
    public int slotOf(int layer, int expert) {
        if (layer < 0 || layer >= numLayers || expert < 0 || expert >= numExperts) return NOT_RESIDENT;
        int idx = layer * numExperts + expert;
        int s = residency[idx];
        if (s >= 0) hits++; else misses++;
        return s;
    }

    /** 查询但不计入统计。 */
    public int peekSlot(int layer, int expert) {
        if (layer < 0 || layer >= numLayers || expert < 0 || expert >= numExperts) return NOT_RESIDENT;
        return residency[layer * numExperts + expert];
    }

    /** 槽位对应的 (层, 专家)。 */
    public Entry ownerOf(int slot) {
        return slot < 0 || slot >= slotOwner.length ? null : slotOwner[slot];
    }

    /** 记录一次路由（用于自适应层的热度统计）。 */
    public void recordRoute(int layer, int expert) {
        if (layer < 0 || layer >= numLayers || expert < 0 || expert >= numExperts) return;
        heat[layer * numExperts + expert]++;
    }

    /** 热度统计（对齐上游 {@code heat}）。 */
    public long heat(int layer, int expert) {
        if (layer < 0 || layer >= numLayers || expert < 0 || expert >= numExperts) return 0;
        return heat[layer * numExperts + expert];
    }

    /**
     * 命中率 h（上游的核心指标：分子是「全部专家都驻留」的 (层, token) 对比例）。
     *
     * <p>上游测得：静态频率计划 h = 0.6447，compulsory-miss 只有 0.4864。</p>
     *
     * @param topK 每 token 取前 K 个专家
     * @param routes 路由轨迹（每项是 [层, 专家] 对）
     */
    public double hitRatio(int topK, int[][] routes) {
        if (routes == null || routes.length == 0) return 0.0d;
        long total = 0;
        long full = 0;
        for (int[] route : routes) {
            int layer = route[0];
            boolean allResident = true;
            for (int i = 0; i < topK && i < route.length - 1; i++) {
                if (peekSlot(layer, route[i + 1]) == NOT_RESIDENT) {
                    allResident = false;
                    break;
                }
            }
            total++;
            if (allResident) full++;
        }
        return total == 0 ? 0.0d : (double) full / (double) total;
    }

    public long hits() { return hits; }
    public long misses() { return misses; }
    public double hitRate() {
        long t = hits + misses;
        return t == 0 ? 0.0d : (double) hits / (double) t;
    }
    public int slots() { return slots; }
    public int numLayers() { return numLayers; }
    public int numExperts() { return numExperts; }

    /** 驻留表快照（调试用）。 */
    public Map<String, Integer> residencySnapshot() {
        Map<String, Integer> m = new HashMap<>();
        for (int l = 0; l < numLayers; l++) {
            for (int e = 0; e < numExperts; e++) {
                int s = residency[l * numExperts + e];
                if (s != NOT_RESIDENT) m.put("L" + l + "E" + e, s);
            }
        }
        return m;
    }

    /**
     * 序列化驻留计划（对齐上游 {@code profile.bin} 的 {@code STRP} 格式）。
     *
     * <p>格式：{@code "STRP" | version(4) | n_layers(4) | n_expert(4) | slots(4) | n_ranked(4)
     * | n_ranked × (layer(4), expert(4))}。</p>
     */
    public byte[] serializeProfile() {
        int nRanked = 0;
        for (int s = 0; s < slotOwner.length; s++) {
            if (slotOwner[s] != null) nRanked++;
        }
        java.nio.ByteBuffer buf = java.nio.ByteBuffer
                .allocate(20 + nRanked * 8)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        buf.putInt(PROFILE_MAGIC);
        buf.putInt(1);              // version
        buf.putInt(numLayers);
        buf.putInt(numExperts);
        buf.putInt(slots);
        buf.putInt(nRanked);
        for (int s = 0; s < slotOwner.length; s++) {
            Entry e = slotOwner[s];
            if (e == null) continue;
            buf.putInt(e.layer);
            buf.putInt(e.expert);
        }
        return buf.array();
    }

    /**
     * 读取驻留计划（对齐上游 {@code read_expert_profile}）。
     *
     * @return 成功时返回 true，并把计划装进本对象
     */
    public boolean readProfile(byte[] data, String errOut) {
        java.nio.ByteBuffer buf = java.nio.ByteBuffer.wrap(data).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        if (buf.remaining() < 20) {
            if (errOut != null) errOut = "profile 太短";
            return false;
        }
        int magic = buf.getInt();
        if (magic != PROFILE_MAGIC) {
            if (errOut != null) errOut = "profile 魔数不匹配: 0x" + Integer.toHexString(magic);
            return false;
        }
        int version = buf.getInt();
        int nLayers = buf.getInt();
        int nExperts = buf.getInt();
        int nSlots = buf.getInt();
        int nRanked = buf.getInt();
        if (nLayers != numLayers || nExperts != numExperts) {
            if (errOut != null) errOut = "profile 形状不匹配: 模型 " + numLayers + "x" + numExperts
                    + "，profile " + nLayers + "x" + nExperts;
            return false;
        }
        List<Entry> ranked = new ArrayList<>(nRanked);
        for (int i = 0; i < nRanked; i++) {
            ranked.add(new Entry(buf.getInt(), buf.getInt()));
        }
        applyPlan(ranked);
        return true;
    }

    @Override
    public void close() {
        Arrays.fill(residency, NOT_RESIDENT);
        Arrays.fill(slotOwner, null);
        Arrays.fill(heat, 0L);
    }
}
