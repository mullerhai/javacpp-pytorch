package org.bytedeco.pytorch.llm.kvcache;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.LongAdder;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Production-oriented paged KV cache for autoregressive transformers
 * (vLLM / PagedAttention style).
 *
 * <ul>
 *   <li>Fixed-size physical blocks: {@code [2, blockSize, numHeads, headDim]} (K/V).</li>
 *   <li>Per-sequence block tables with copy-on-write on shared writes.</li>
 *   <li>Prefix radix tree over token ids; tree holds its own refcount so
 *       completed-block prefixes survive sequence release until LRU eviction.</li>
 *   <li>Watermark-driven prune of unreferenced prefix leaves.</li>
 *   <li>Optional device placement for block storage.</li>
 * </ul>
 *
 * <p>Canonical type lives here; also re-exported as
 * {@link org.bytedeco.pytorch.llm.PagedKvCache}.
 */
public class PagedKvCache implements AutoCloseable {

    private final int numLayers;
    private final int numHeads;
    private final int headDim;
    private final int blockSize;
    private final int maxBlocks;
    private final TensorOptions blockOptions;

    private final Tensor[][] pool;       // [layer][blockId] -> [2, blockSize, H, D]
    // ★ 每层一份 free list / refCount ★
    //   块的**存储**是 pool[layer][blockId] —— 同一个 blockId 在不同层是
    //   **不同的存储**。如果所有层共用一个 free list，blockId 会被某一层
    //   独占，实际容量就变成 maxBlocks / numLayers。
    //   28 层 × 256 块 → 每层只有 9 个块 = 147 个 token 就 OOM，
    //   实测 vLLM 后端在第 2 条问答就抛 "KV cache OOM"。
    //   每层各有一份 free list 才是正确的语义（vLLM 也是每层一个 block pool）。
    private final ArrayDeque<Integer>[] freeList;   // [layer] -> 可用 blockId
    private final int[][] refCount;                // [layer][blockId]
    private final boolean[][] inFreeList;           // [layer][blockId]
    private final long[][] lastUseNs;               // [layer][blockId]
    private final Map<Long, Seq> sequences = new HashMap<>();
    private final PrefixNode prefixRoot = new PrefixNode(-1);
    private long nextSeqId = 1;
    /** 前缀树里持有块的叶子节点数。 */
    private int prefixLeafCount = 0;
    /** 单调递增的 LRU 序号（比 System.nanoTime 更适合做排序）。 */
    private long lruCounter = 0;
    private final ReentrantLock lock = new ReentrantLock();
    private final Condition freeNotEmpty;
    private boolean closed = false;

    private final double lowWatermark;
    private final double highWatermark;

    public final LongAdder allocCount = new LongAdder();
    public final LongAdder evictCount = new LongAdder();
    public final LongAdder cowCount = new LongAdder();
    public final LongAdder prefixHitTokens = new LongAdder();
    public final LongAdder appendCount = new LongAdder();
    public final LongAdder gatherCount = new LongAdder();
    public final LongAdder spanAppendCount = new LongAdder();

    public PagedKvCache(int numLayers, int numHeads, int headDim, int blockSize, int maxBlocks) {
        this(numLayers, numHeads, headDim, blockSize, maxBlocks, (Device) null);
    }

    public PagedKvCache(int numLayers, int numHeads, int headDim, int blockSize, int maxBlocks,
                        Device device) {
        this(numLayers, numHeads, headDim, blockSize, maxBlocks, device, 0.10, 0.20);
    }

    /**
     * Constructor with an explicit {@link TensorOptions} — lets the caller pick
     * the cache dtype (bf16 for a bf16 model) and the device.
     *
     * <p>The dtype matters: a float32 cache for a bf16 model doubles the
     * memory footprint and forces a dtype cast on every {@link #gather}.</p>
     */
    public PagedKvCache(int numLayers, int numHeads, int headDim, int blockSize, int maxBlocks,
                        TensorOptions opts) {
        this(numLayers, numHeads, headDim, blockSize, maxBlocks, opts, 0.10, 0.20);
    }

    public PagedKvCache(int numLayers, int numHeads, int headDim, int blockSize, int maxBlocks,
                        Device device, double lowWatermark, double highWatermark) {
        this(numLayers, numHeads, headDim, blockSize, maxBlocks,
                device == null ? null
                        : new TensorOptions(torch.kFloat())
                                .device(new org.bytedeco.pytorch.DeviceOptional(device)),
                lowWatermark, highWatermark);
    }

    /**
     * Constructor with an explicit {@link TensorOptions} — lets the caller pick
     * the cache dtype (bf16 for a bf16 model) and the device.
     *
     * <p>The dtype matters: a float32 cache for a bf16 model doubles the
     * memory footprint and forces a dtype cast on every {@link #gather}.</p>
     */
    public PagedKvCache(int numLayers, int numHeads, int headDim, int blockSize, int maxBlocks,
                        TensorOptions opts, double lowWatermark, double highWatermark) {
        if (numLayers <= 0 || numHeads <= 0 || headDim <= 0 || blockSize <= 0 || maxBlocks <= 0) {
            throw new IllegalArgumentException("all size params must be > 0");
        }
        if (lowWatermark < 0 || highWatermark < lowWatermark || highWatermark > 1) {
            throw new IllegalArgumentException("invalid watermarks");
        }
        this.numLayers = numLayers;
        this.numHeads = numHeads;
        this.headDim = headDim;
        this.blockSize = blockSize;
        this.maxBlocks = maxBlocks;
        this.lowWatermark = lowWatermark;
        this.highWatermark = highWatermark;

        this.blockOptions = opts != null ? opts : new TensorOptions(torch.kFloat());
        this.pool = new Tensor[numLayers][maxBlocks];
        this.freeList = new ArrayDeque[numLayers];
        this.refCount = new int[numLayers][maxBlocks];
        this.inFreeList = new boolean[numLayers][maxBlocks];
        this.lastUseNs = new long[numLayers][maxBlocks];
        this.freeNotEmpty = lock.newCondition();
        this.closed = false;
        this.nextSeqId = 1L;
        long now = System.nanoTime();
        for (int layer = 0; layer < numLayers; layer++) {
            ArrayDeque<Integer> fl = new ArrayDeque<>();
            for (int i = 0; i < maxBlocks; i++) {
                fl.addLast(i);
                inFreeList[layer][i] = true;
                refCount[layer][i] = 0;
                lastUseNs[layer][i] = now;
                pool[layer][i] = null; // allocated on first use via ensureBlockStorage
            }
            freeList[layer] = fl;
        }
    }

    public int blockSize() { return blockSize; }
    /** 调试用：暴露 cache 的 TensorOptions（能看出 dtype / device）。 */
    public String blockOptions() {
        return blockOptions == null ? "null"
                : ("dtype=" + blockOptions.dtype() + " device=" + blockOptions.device());
    }
    public int numLayers() { return numLayers; }
    public int numHeads() { return numHeads; }
    public int headDim() { return headDim; }
    public int maxBlocks() { return maxBlocks; }

    public int freeBlocks() {
        lock.lock();
        try {
            // 每层一份 free list —— 可用容量取各层的最小值。
            int min = Integer.MAX_VALUE;
            for (int l = 0; l < numLayers; l++) min = Math.min(min, freeList[l].size());
            return min == Integer.MAX_VALUE ? 0 : min;
        }
        finally { lock.unlock(); }
    }

    public int liveSequences() {
        lock.lock();
        try { return sequences.size(); }
        finally { lock.unlock(); }
    }

    public long createSequence() {
        lock.lock();
        try {
            ensureOpen();
            long id = nextSeqId++;
            sequences.put(id, new Seq(numLayers));
            return id;
        } finally { lock.unlock(); }
    }

    /** Copy-on-write fork: shares blocks until either side writes. */
    public long fork(long seqId) {
        lock.lock();
        try {
            ensureOpen();
            Seq src = require(seqId);
            Seq dst = new Seq(numLayers);
            dst.tokens.addAll(src.tokens);
            dst.length = src.length;
            for (int layer = 0; layer < numLayers; layer++) {
                for (int b : src.blocks[layer]) {
                    refCount[layer][b]++;
                    touch(layer, b);
                    dst.blocks[layer].add(b);
                }
            }
            long id = nextSeqId++;
            sequences.put(id, dst);
            return id;
        } finally { lock.unlock(); }
    }

    public void releaseSequence(long seqId) {
        lock.lock();
        try {
            releaseSequenceLocked(seqId);
        } finally { lock.unlock(); }
    }

    /**
     * Release a sequence's block references.
     *
     * <p>Must be called with the lock held. Split out from
     * {@link #releaseSequence} so that the internal callers (which already
     * hold the lock) do not have to re-enter it.</p>
     */
    private void releaseSequenceLocked(long seqId) {
        Seq st = sequences.remove(seqId);
        if (st == null) return;
        for (int layer = 0; layer < numLayers; layer++) {
            for (int b : st.blocks[layer]) releaseRef(layer, b);
        }
        maybePrunePrefix();
    }

    /**
     * Truncate a sequence back to {@code newLength} tokens.
     *
     * <p>投机解码需要这个操作：draft 模型提出 $k$ 个候选，target 模型验证后
     * 可能只接受前 $j$ 个（$j < k$）。被拒绝的那部分 token 的 KV 是无效的，
     * 必须从 cache 里回滚 —— 否则下一次 forward 会基于错误的历史计算，
     * 产生静默的数值错误。</p>
     *
     * <p>实现：把超出 {@code newLength} 的块释放回 free list，
     * 截断最后一个部分填充的块（只保留前 {@code newLength % blockSize} 个位置）。</p>
     *
     * @param seqId     序列 id
     * @param newLength 新的长度（必须 &le; 当前长度）
     */
    public void truncate(long seqId, int newLength) {
        lock.lock();
        try {
            ensureOpen();
            Seq st = require(seqId);
            if (newLength < 0) throw new IllegalArgumentException("newLength must be >= 0");
            if (newLength >= st.length) return;   // 无需截断

            int newBlocks = (newLength + blockSize - 1) / blockSize;

            // 释放多余的整块
            for (int layer = 0; layer < numLayers; layer++) {
                List<Integer> table = st.blocks[layer];
                while (table.size() > newBlocks) {
                    int b = table.remove(table.size() - 1);
                    releaseRef(layer, b);
                }
            }

            // 截断最后一个部分填充块的内容（保留前 newLength % blockSize 个 token）
            int keep = newLength % blockSize;
            if (keep != 0 && newBlocks > 0) {
                for (int layer = 0; layer < numLayers; layer++) {
                    List<Integer> table = st.blocks[layer];
                    if (table.isEmpty()) continue;
                    int b = table.get(table.size() - 1);
                    Tensor slot = pool[layer][b];
                    if (keep < blockSize) {
                        // 把 [keep, blockSize) 的位置清零 —— 这些位置的 KV 已失效
                        slot.select(0, 0).narrow(0, keep, blockSize - keep).zero_();
                        slot.select(0, 1).narrow(0, keep, blockSize - keep).zero_();
                    }
                }
            }

            // 回退 token 列表
            while (st.tokens.size() > newLength) {
                st.tokens.remove(st.tokens.size() - 1);
            }
            st.length = newLength;
            // ★ The radix tree still holds the tokens beyond the truncation
            //   point. The incremental walk must therefore restart from the
            //   beginning, otherwise it would resume at a stale offset and
            //   index the wrong tree path.
            st.indexedTokens = 0;
        } finally { lock.unlock(); }
    }

    /**
     * Append one token K/V for all layers.
     * Each {@code kLayers[i]} / {@code vLayers[i]} is {@code [numHeads, headDim]}
     * or {@code [1, numHeads, headDim]}.
     */
    public void append(long seqId, int tokenId, Tensor[] kLayers, Tensor[] vLayers) {
        Objects.requireNonNull(kLayers);
        Objects.requireNonNull(vLayers);
        if (kLayers.length != numLayers || vLayers.length != numLayers) {
            throw new IllegalArgumentException("layer count mismatch");
        }
        lock.lock();
        try {
            ensureOpen();
            Seq st = require(seqId);
            int pos = st.length % blockSize;
            if (pos == 0) {
                for (int layer = 0; layer < numLayers; layer++) {
                    st.blocks[layer].add(allocBlock(layer));
                }
            }
            for (int layer = 0; layer < numLayers; layer++) {
                List<Integer> table = st.blocks[layer];
                int idx = table.size() - 1;
                int b = cowIfNeeded(layer, table.get(idx), table, idx);
                Tensor slot = pool[layer][b];
                Tensor k = squeezeKV(kLayers[layer]);
                Tensor v = squeezeKV(vLayers[layer]);
                Tensor kDst = slot.select(0,0).select(0,pos);
                Tensor vDst = slot.select(0,1).select(0,pos);
                try { kDst.copy_(k); vDst.copy_(v); } finally { kDst.close(); vDst.close(); }
                touch(layer, b);
            }
            st.tokens.add(tokenId);
            st.length++;
            long __t0 = System.nanoTime();
            indexPrefix(st);
            long __t1 = System.nanoTime();
            if (System.getProperty("pytorch.debugKv") != null && st.length % 16 == 0) {
                System.err.println("[KV] len=" + st.length + " indexPrefix=" + (__t1 - __t0) / 1000000.0 + "ms");
            }
            appendCount.increment();
        } finally { lock.unlock(); }
    }

    /**
     * Append a span of {@code T} tokens for all layers (prefill).
     * {@code kLayers[i]}/{@code vLayers[i]}: {@code [T,H,D]} or {@code [1,T,H,D]}.
     * 按块边界分段 copy_；整块跨度时零逐-token 开销（对标 SGLang/TensorRT-LLM 批量 slot 写）。
     */
    public void appendSpan(long seqId, int[] tokenIds, Tensor[] kLayers, Tensor[] vLayers) {
        Objects.requireNonNull(tokenIds); Objects.requireNonNull(kLayers); Objects.requireNonNull(vLayers);
        if (kLayers.length != numLayers || vLayers.length != numLayers) throw new IllegalArgumentException("layer count mismatch");
        int t = tokenIds.length;
        if (t == 0) return;
        lock.lock();
        try {
            ensureOpen();
            Seq st = require(seqId);
            int start = st.length;
            int needBlocks = (start + t + blockSize - 1) / blockSize;
            for (int layer = 0; layer < numLayers; layer++) {
                while (st.blocks[layer].size() < needBlocks) st.blocks[layer].add(allocBlock(layer));
            }
            for (int layer = 0; layer < numLayers; layer++) {
                Tensor ks = squeezeSpanIn(kLayers[layer]); Tensor vs = squeezeSpanIn(vLayers[layer]);
                if (ks.size(0) != t || vs.size(0) != t) throw new IllegalArgumentException("span T mismatch layer " + layer);
                int done = 0;
                while (done < t) {
                    int abs = start + done;
                    int idx = abs / blockSize; int pos = abs % blockSize;
                    int take = Math.min(blockSize - pos, t - done);
                    int b = cowIfNeeded(layer, st.blocks[layer].get(idx), st.blocks[layer], idx);
                    Tensor slot = pool[layer][b];
                    Tensor kDst = slot.select(0,0).narrow(0,pos,take);
                    Tensor vDst = slot.select(0,1).narrow(0,pos,take);
                    Tensor kSrc = ks.narrow(0,done,take); Tensor vSrc = vs.narrow(0,done,take);
                    try { kDst.copy_(kSrc); vDst.copy_(vSrc); } finally { kDst.close(); vDst.close(); kSrc.close(); vSrc.close(); }
                    touch(layer,b); done += take;
                }
                if (ks != kLayers[layer] && kLayers[layer].dim()==4) ks.close();
                if (vs != vLayers[layer] && vLayers[layer].dim()==4) vs.close();
            }
            for (int tok : tokenIds) st.tokens.add(tok);
            st.length += t;
            spanAppendCount.add(t);
            // index completed blocks into prefix tree (incremental)
            while (st.length >= blockSize && st.indexedTokens + blockSize <= st.length) {
                int before = st.indexedTokens;
                indexPrefix(st);
                if (st.indexedTokens == before) break;
                // indexPrefix indexes one block per call based on length%blockSize; advance manually for multi-block spans
                if (st.length % blockSize != 0) break;
            }
        } finally { lock.unlock(); }
    }
    private static Tensor squeezeSpanIn(Tensor t) {
        if (t.dim()==3) return t;
        if (t.dim()==4 && t.size(0)==1) return t.squeeze(0);
        throw new IllegalArgumentException("span K/V must be [T,H,D] or [1,T,H,D], got dim="+t.dim());
    }

    /** Returns {@code {K, V}} each shaped {@code [T, numHeads, headDim]}. */
    public Tensor[] gather(long seqId, int layer) {
        lock.lock();
        try {
            ensureOpen();
            Seq st = require(seqId);
            if (layer < 0 || layer >= numLayers) throw new IllegalArgumentException("layer");
            if (st.length == 0) {
                // Prefer long[] overload — LongArrayRef(long[], long) does not reliably
                // pin the shape for torch.zeros and can yield garbage sizes / overflow.
                // Also allocate K and V separately so they are independent storages.
                Tensor ek = torch.zeros(new long[]{0, numHeads, headDim}, blockOptions);
                Tensor ev = torch.zeros(new long[]{0, numHeads, headDim}, blockOptions);
                return new Tensor[]{ek, ev};
            }
            List<Integer> table = st.blocks[layer];
            int nBlocks = table.size();
            // ★ NOTE: do NOT return the raw block views here.
            //
            // `slot.select(0, 0).narrow(...)` is a *strided view* of the block
            // tensor, not a contiguous tensor. Feeding a non-contiguous tensor
            // to the MPS kernels forces a hidden copy on every downstream op
            // — measured as a 2x slowdown versus materialising it once here.
            // The `cat` below produces a contiguous tensor, which is what the
            // attention kernels want.
            Tensor k = torch.empty(new long[]{st.length, numHeads, headDim}, blockOptions, new org.bytedeco.pytorch.MemoryFormatOptional());
            Tensor v = torch.empty(new long[]{st.length, numHeads, headDim}, blockOptions, new org.bytedeco.pytorch.MemoryFormatOptional());
            int remaining = st.length; int done = 0;
            for (int b : table) {
                int take = Math.min(blockSize, remaining);
                ensureBlockStorage(layer, b);
                Tensor slot = pool[layer][b];
                Tensor kSrc = slot.select(0,0).narrow(0,0,take);
                Tensor vSrc = slot.select(0,1).narrow(0,0,take);
                Tensor kDst = k.narrow(0,done,take); Tensor vDst = v.narrow(0,done,take);
                try { kDst.copy_(kSrc); vDst.copy_(vSrc); } finally { kSrc.close(); vSrc.close(); kDst.close(); vDst.close(); }
                touch(layer, b); remaining -= take; done += take;
            }
            gatherCount.increment();
            return new Tensor[]{k, v};
        } finally { lock.unlock(); }
    }

    /**
     * Match a token prefix against the radix tree. On hit, creates a new
     * sequence that reuses shared physical blocks for all layers when available.
     */
    public PrefixHit matchPrefix(int[] tokens) {
        lock.lock();
        try {
            ensureOpen();
            PrefixNode node = prefixRoot;
            int matched = 0;
            PrefixNode best = null;
            int bestMatched = 0;
            for (int tok : tokens) {
                PrefixNode n = node.children.get(tok);
                if (n == null) break;
                node = n;
                matched++;
                if (node.hasBlock) {
                    best = node;
                    bestMatched = matched;
                }
            }
            if (best == null || !best.hasBlock) {
                return new PrefixHit(0, -1L);
            }

            Seq st = new Seq(numLayers);
            for (int i = 0; i < bestMatched; i++) st.tokens.add(tokens[i]);
            st.length = bestMatched;

            // ★ 每个节点持有一个块 → 沿路径收集所有祖先节点的块 ★
            //   （这些块就是这条前缀的全部 KV）
            java.util.ArrayDeque<PrefixNode> path = new java.util.ArrayDeque<>();
            PrefixNode cur = prefixRoot;
            for (int i = 0; i < bestMatched; i++) {
                cur = cur.children.get(tokens[i]);
                if (cur == null) break;
                if (cur.hasBlock) path.addLast(cur);
            }
            for (PrefixNode pn : path) {
                for (int layer = 0; layer < numLayers; layer++) {
                    int b = pn.blockByLayer[layer];
                    if (b < 0) continue;
                    retainFromFree(layer, b);
                    st.blocks[layer].add(b);
                }
            }
            // 各层的块数可能不同（理论上不会），补齐到同一长度
            int nBlocks = 0;
            for (PrefixNode pn : path) nBlocks++;
            for (int layer = 0; layer < numLayers; layer++) {
                while (st.blocks[layer].size() < nBlocks) {
                    st.blocks[layer].add(allocBlock(layer));
                }
            }

            long id = nextSeqId++;
            sequences.put(id, st);
            prefixHitTokens.add(bestMatched);
            return new PrefixHit(bestMatched, id);
        } finally { lock.unlock(); }
    }

    public int sequenceLength(long seqId) {
        lock.lock();
        try { return require(seqId).length; }
        finally { lock.unlock(); }
    }

    /**
     * Reuse the K/V of an <b>existing live sequence</b> as a prefix for a new one.
     *
     * <p>The radix tree only indexes <b>complete blocks</b>, so a prompt shorter
     * than {@code blockSize} (or one that diverges mid-block) never hits the
     * tree. This method covers that gap: it finds a live sequence whose token
     * list starts with the requested tokens and forks it, so the shared
     * prefix's K/V is reused instead of being recomputed.</p>
     *
     * <p>This is what makes short multi-turn conversations fast: the whole
     * conversation history is a prefix of the next request.</p>
     *
     * @param tokens the requested prefix
     * @return the number of tokens reused, and the forked sequence id
     *         ({@code -1} when nothing could be reused)
     */
    public PrefixHit matchLivePrefix(int[] tokens) {
        lock.lock();
        try {
            ensureOpen();
            if (tokens.length == 0) return new PrefixHit(0, -1L);

            int bestLen = 0;
            long bestSeq = -1L;
            for (Map.Entry<Long, Seq> e : sequences.entrySet()) {
                Seq st = e.getValue();
                int n = Math.min(st.length, tokens.length);
                int i = 0;
                while (i < n && st.tokens.get(i).intValue() == tokens[i]) i++;
                if (i > bestLen) {
                    bestLen = i;
                    bestSeq = e.getKey();
                }
            }
            if (bestLen == 0 || bestSeq < 0) {
                return new PrefixHit(0, -1L);
            }
            // Fork the sequence: the new one shares the physical blocks.
            long forked = fork(bestSeq);
            truncate(forked, bestLen);

            // ★ Release the source sequence.
            //
            // `fork` increments the refcount of every shared block so the data
            // survives the source's release. If the source is NOT released,
            // every block keeps an extra reference — and since the blocks are
            // only returned to the free list when their refcount drops to
            // zero, the cache would leak the whole prefix on every turn.
            //
            // With a 5-turn conversation that leaked 5 copies of the growing
            // history; after 20 conversations the MPS allocator hit its
            // 20 GiB limit ("MPS backend out of memory").
            //
            // The blocks stay alive because the forked sequence holds its own
            // reference to them.
            releaseSequenceLocked(bestSeq);

            prefixHitTokens.add(bestLen);
            return new PrefixHit(bestLen, forked);
        } finally { lock.unlock(); }
    }

    public List<Integer> blockTable(long seqId, int layer) {
        lock.lock();
        try {
            return new ArrayList<>(require(seqId).blocks[layer]);
        } finally { lock.unlock(); }
    }

    /** Force prune until free ratio reaches high watermark. */
    public int prune() {
        lock.lock();
        try {
            return pruneUnlocked(targetFreeBlocks());
        } finally { lock.unlock(); }
    }

    @Override
    public void close() {
        lock.lock();
        try {
            if (closed) return;
            closed = true;
            sequences.clear();
            clearPrefix(prefixRoot);
            for (int layer = 0; layer < numLayers; layer++) {
                for (int b = 0; b < maxBlocks; b++) {
                    if (pool[layer][b] != null) {
                        try { pool[layer][b].close(); } catch (Throwable ignored) {}
                        pool[layer][b] = null;
                    }
                    refCount[layer][b] = 0;
                    inFreeList[layer][b] = true;
                }
                freeList[layer].clear();
                for (int i = 0; i < maxBlocks; i++) freeList[layer].addLast(i);
            }
            freeNotEmpty.signalAll();
        } finally { lock.unlock(); }
    }

    // ---- internals ----------------------------------------------------------

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("cache closed");
    }

    private Seq require(long id) {
        Seq st = sequences.get(id);
        if (st == null) throw new IllegalArgumentException("unknown sequence " + id);
        return st;
    }

    private void touch(int layer, int b) {
        lastUseNs[layer][b] = System.nanoTime();
    }

    private int targetFreeBlocks() {
        return (int) Math.ceil(highWatermark * maxBlocks);
    }

    private int allocBlock(int layer) {
        ArrayDeque<Integer> fl = freeList[layer];
        if (fl.isEmpty()) {
            pruneUnlocked(Math.max(1, targetFreeBlocks()));
        }
        if (fl.isEmpty()) {
            throw new IllegalStateException("KV cache OOM: no free blocks after eviction"
                    + " (layer=" + layer + "/" + numLayers + ")");
        }
        int b = fl.removeFirst();
        inFreeList[layer][b] = false;
        refCount[layer][b] = 1;
        touch(layer, b);
        // ★ Only the requesting layer's storage is materialised here.
        //
        // A block id belongs to exactly one (sequence, layer) pair, and the
        // storage is allocated lazily on first use. The old code allocated
        // AND zeroed the storage of all 36 layers for every block — 72 MPS
        // operations per block, i.e. 72 per 16 tokens, and the measured cost
        // was ~900 ms per 10 tokens.
        //
        // The zeroing is unnecessary: the sequence length only counts slots
        // that have been written, so the stale content of a recycled block is
        // never observable.
        ensureBlockStorage(layer, b);
        allocCount.increment();
        return b;
    }

    private void ensureBlockStorage(int layer, int b) {
        if (pool[layer][b] == null) {
            pool[layer][b] = torch.zeros(new long[]{2, blockSize, numHeads, headDim}, blockOptions);
        }
    }

    /** Drop one sequence/tree ref; return to free list at zero. */
    private void releaseRef(int layer, int b) {
        if (b < 0 || b >= maxBlocks) return;
        refCount[layer][b]--;
        if (refCount[layer][b] <= 0) {
            refCount[layer][b] = 0;
            if (!inFreeList[layer][b]) {
                freeList[layer].addLast(b);
                inFreeList[layer][b] = true;
                freeNotEmpty.signal();
            }
        }
    }

    /** Take a block that may currently be only tree-held (refCount >= 1 from tree). */
    private void retainFromFree(int layer, int b) {
        if (inFreeList[layer][b]) {
            // should not happen if tree holds a ref — defensive
            freeList[layer].remove((Integer) b);
            inFreeList[layer][b] = false;
            refCount[layer][b] = 1;
        } else {
            refCount[layer][b]++;
        }
        touch(layer, b);
    }

    private int cowIfNeeded(int layer, int blockId, List<Integer> table, int index) {
        if (refCount[layer][blockId] <= 1) return blockId;
        int nb = allocBlock(layer);
        pool[layer][nb].copy_(pool[layer][blockId]);
        releaseRef(layer, blockId);
        table.set(index, nb);
        cowCount.increment();
        return nb;
    }

    private static Tensor squeezeKV(Tensor t) {
        if (t.dim() == 3) return t.squeeze(0);
        if (t.dim() == 2) return t;
        throw new IllegalArgumentException("K/V must be [H,D] or [1,H,D]");
    }

    /**
     * When a sequence completes a full block, publish it into the prefix tree
     * and give the tree its own refcount so the data survives sequence release.
     */
    private void indexPrefix(Seq st) {
        if (st.length == 0 || st.length % blockSize != 0) return;
        int k = st.length / blockSize - 1;          // 刚填满的块（0 基）
        int depth = (k + 1) * blockSize;            // 该节点在树里的深度（token 数）

        // 走到该深度的节点（沿途创建缺失的节点）
        PrefixNode node = prefixRoot;
        for (int i = st.indexedTokens; i < depth; i++) {
            int tok = st.tokens.get(i);
            PrefixNode n = node.children.get(tok);
            if (n == null) {
                n = new PrefixNode(tok);
                node.children.put(tok, n);
            }
            node = n;
        }
        if (st.blocks[0].isEmpty() || st.blocks[0].size() <= k) return;

        // 若该节点已持有块（同一前缀被重复索引），先释放旧引用
        //
        // ★ 这里必须先释放「旧块」的引用 ★
        //   同一个前缀被第二次索引时，节点上挂的是**上一轮**的块 id。
        //   如果不先 dropTreeRefs，新块拿到 +1，而旧块的那份树引用
        //   **永远不会释放** —— 旧块的 refCount 停在 1（只剩树引用），
        //   isTreeOnly 判 true 但 prune 时 dropTreeRefs 又把它减到 0，
        //   看似回收；问题是同一节点被反复覆盖，
        //   **每次覆盖都泄漏上一个块**。
        dropTreeRefs(node);

        // ★ 该节点只持有**这一个**块 ★
        node.blockByLayer = new int[numLayers];
        for (int layer = 0; layer < numLayers; layer++) {
            List<Integer> bl = st.blocks[layer];
            if (bl.size() <= k) { node.blockByLayer[layer] = -1; continue; }
            int b = bl.get(k);
            node.blockByLayer[layer] = b;
            refCount[layer][b]++;   // tree holds a ref
            touch(layer, b);
        }
        node.hasBlock = true;
        node.lruKey = ++lruCounter;
        st.indexedTokens = depth;
        prefixLeafCount++;
        // ★ 树不能无限长 ★ —— 每个叶子占着一个块
        trimPrefixTree();
    }
    private void dropTreeRefs(PrefixNode node) {
        boolean had = node.hasBlock;
        if (node.blockByLayer != null) {
            for (int layer = 0; layer < node.blockByLayer.length; layer++) {
                int b = node.blockByLayer[layer];
                if (b >= 0) releaseRef(layer, b);
            }
        }
        node.blockByLayer = null;
        node.hasBlock = false;
        node.sharedBlocks = null;
        node.sharedBlocksAllLayers = null;
        if (had && prefixLeafCount > 0) prefixLeafCount--;
    }

    private void clearPrefix(PrefixNode node) {
        for (PrefixNode child : node.children.values()) {
            clearPrefix(child);
        }
        dropTreeRefs(node);
        node.children.clear();
    }

    private void maybePrunePrefix() {
        int min = Integer.MAX_VALUE;
        for (int l = 0; l < numLayers; l++) min = Math.min(min, freeList[l].size());
        double freeRatio = (min == Integer.MAX_VALUE ? 0 : min) / (double) maxBlocks;
        if (freeRatio < lowWatermark) {
            pruneUnlocked(targetFreeBlocks());
        }
    }

    /**
     * ★ 前缀树的叶子数量上限 ★
     *
     * <p>前缀树的作用是<b>复用相同前缀的 KV</b>（多轮对话 / 相同 system prompt）。
     * 但每个叶子节点都<b>持有整条路径上的所有块</b> —— 也就是它占着
     * {@code 路径长度} 个块不放。</p>
     *
     * <p>实测：64 个块的 cache，连续 30 轮不同的提问（每轮 3 块），
     * 树里攒了 30 个叶子 × 3 块 = 90 个块的引用
     * —— <b>比整个 cache 还大</b>。于是 free 永远回不到满，
     * 到第 40 轮左右就 "KV cache OOM"。</p>
     *
     * <p>所以必须给树设上限：叶子数超过上限时，按 LRU 淘汰最老的叶子。
     * 上限取 {@code maxBlocks / 每叶平均块数} 量级 —— 更简单的做法是
     * 直接按「树的叶子数 &times; 平均块数 ≤ maxBlocks / 2」来卡。</p>
     */
    private int maxPrefixLeaves() {
        return Math.max(1, maxBlocks / 4);
    }

    /** 树里当前有多少个持有块的叶子节点。 */
    private int countPrefixLeaves() {
        return prefixLeafCount;
    }

    /**
     * 淘汰最老的叶子节点（直到叶子数回到上限内）。
     *
     * <p>必须调用 pruneUnlocked 的同一套逻辑：释放叶子的块引用后，
     * 块的 refCount 归零 → 回到 free list。</p>
     */
    private void trimPrefixTree() {
        while (prefixLeafCount > maxPrefixLeaves()) {
            oldestHolder[0] = null;
            findOldestLeaf(prefixRoot, oldestHolder);
            PrefixNode oldest = oldestHolder[0];
            if (oldest == null) break;
            dropTreeRefs(oldest);
            evictCount.increment();
        }
    }

    /** 递归找 lruKey 最小的持有块的节点。 */
    private final PrefixNode[] oldestHolder = new PrefixNode[1];

    private void findOldestLeaf(PrefixNode node, PrefixNode[] out) {
        if (node.hasBlock || node.sharedBlocksAllLayers != null || node.sharedBlocks != null) {
            if (out[0] == null || node.lruKey < out[0].lruKey) out[0] = node;
        }
        for (PrefixNode c : node.children.values()) {
            findOldestLeaf(c, out);
        }
    }

    /**
     * Evict prefix-tree-only blocks (refCount will drop to free when tree refs released)
     * preferring LRU nodes. A node is evictable when no live sequence holds its blocks
     * beyond the tree's own refs — approximated as: after releasing tree refs, blocks
     * would be free. We only evict nodes where every block has refCount == treeRefs.
     */
    private int pruneUnlocked(int wantFree) {
        int minFree = minFreeBlocks();
        if (minFree >= wantFree) return 0;
        List<PrefixNode> candidates = new ArrayList<>();
        collectEvictable(prefixRoot, candidates);
        candidates.sort((a, b) -> Long.compare(a.lruKey, b.lruKey));

        int before = minFree;
        for (PrefixNode node : candidates) {
            if (minFreeBlocks() >= wantFree) break;
            if (!isTreeOnly(node)) continue;
            dropTreeRefs(node);
            evictCount.increment();
        }
        int freed = minFreeBlocks() - before;
        if (freed > 0) freeNotEmpty.signalAll();
        return freed;
    }

    /** 各层 free list 里最少的可用块数。 */
    private int minFreeBlocks() {
        int min = Integer.MAX_VALUE;
        for (int l = 0; l < numLayers; l++) min = Math.min(min, freeList[l].size());
        return min == Integer.MAX_VALUE ? 0 : min;
    }

    private boolean isTreeOnly(PrefixNode node) {
        if (!node.hasBlock) return false;
        // Tree holds exactly one ref per block listed; if refCount == 1 for all, only tree holds them.
        if (node.blockByLayer != null) {
            for (int layer = 0; layer < node.blockByLayer.length; layer++) {
                int b = node.blockByLayer[layer];
                if (b >= 0 && refCount[layer][b] != 1) return false;
            }
            return true;
        }
        if (node.sharedBlocksAllLayers != null) {
            for (int layer = 0; layer < node.sharedBlocksAllLayers.size(); layer++) {
                List<Integer> layerBlocks = node.sharedBlocksAllLayers.get(layer);
                if (layerBlocks == null) continue;
                for (int b : layerBlocks) {
                    if (refCount[layer][b] != 1) return false;
                }
            }
            return true;
        }
        if (node.sharedBlocks != null) {
            for (int b : node.sharedBlocks) {
                if (refCount[0][b] != 1) return false;
            }
            return true;
        }
        return false;
    }

    private void collectEvictable(PrefixNode node, List<PrefixNode> out) {
        if (node.hasBlock || node.sharedBlocks != null || node.sharedBlocksAllLayers != null) {
            out.add(node);
        }
        for (PrefixNode child : node.children.values()) {
            collectEvictable(child, out);
        }
    }

    private static final class Seq {
        final List<Integer> tokens = new ArrayList<>();
        final List<Integer>[] blocks;
        int length = 0;
        /**
         * How many of the tokens are already present in the radix tree.
         *
         * <p>The tree path only ever grows (the tokens are appended, never
         * changed), so the incremental walk can resume from here instead of
         * re-walking the whole token list on every block boundary.</p>
         */
        int indexedTokens = 0;

        @SuppressWarnings("unchecked")
        Seq(int numLayers) {
            blocks = (List<Integer>[]) new List<?>[numLayers];
            for (int i = 0; i < numLayers; i++) blocks[i] = new ArrayList<>();
            this.length = 0;
        }
    }

    private static final class PrefixNode {
        final int token;
        final Map<Integer, PrefixNode> children = new HashMap<>();
        /** ★ 该节点持有的**唯一一个**块（每层一个）★ */
        int[] blockByLayer = null;
        boolean hasBlock = false;
        List<Integer> sharedBlocks = null;
        List<List<Integer>> sharedBlocksAllLayers = null;
        long lruKey = 0L;

        PrefixNode(int token) {
            this.token = token;
            this.sharedBlocks = null;
            this.sharedBlocksAllLayers = null;
            this.lruKey = 0L;
        }
    }

    public static final class PrefixHit {
        public final int matchedTokens;
        public final long sequenceId;

        public PrefixHit(int matchedTokens, long sequenceId) {
            this.matchedTokens = matchedTokens;
            this.sequenceId = sequenceId;
        }

        @Override
        public String toString() {
            return "PrefixHit{matched=" + matchedTokens + ", seq=" + sequenceId + "}";
        }
    }
}
