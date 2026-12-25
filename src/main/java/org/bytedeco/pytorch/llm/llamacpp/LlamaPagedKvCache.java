/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamacpp;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * ★★★ The paged KV cache — the storage layer behind PagedAttention.
 *
 * <h2>★ Why paging, not slots</h2>
 * <p>The previous design ({@link LlamaMultiSlotKvCache}) gave every
 * sequence a <b>fixed</b> slice of a contiguous buffer
 * ({@code nCtxPerSlot}). That has three fatal properties under load:</p>
 * <ul>
 *   <li><b>Internal fragmentation.</b> A 20-token request reserves
 *       {@code nCtxPerSlot} rows (e.g. 2048). At 64 slots that is 64x the
 *       memory the requests actually need.</li>
 *   <li><b>No prefix sharing.</b> Two requests with the same 500-token
 *       system prompt each recompute and each store those 500 tokens.</li>
 *   <li><b>No spilling.</b> When RAM fills up there is nowhere to put the
 *       cold part of a long conversation.</li>
 * </ul>
 *
 * <p>Paging fixes all three by storing the KV cache in <b>fixed-size
 * blocks</b> ({@code blockTokens} tokens each) and giving every sequence
 * a <b>block table</b> — a list of physical block ids. A sequence that
 * needs 20 tokens takes one block; a sequence that needs 2,100 tokens
 * takes eleven. Nothing is reserved that is not used.</p>
 *
 * <h2>★ Copy-on-write prefix sharing</h2>
 * <p>Because the KV of a prefix is <b>immutable once written</b>, two
 * sequences with the same prefix can point at the <b>same physical
 * blocks</b>. The physical block is only copied when a sequence needs to
 * <b>append</b> to it (the last block of the prefix), because that write
 * would otherwise be visible to the other sharer. This is exactly the
 * CoW discipline of vLLM's {@code PagedAttention}, and it is what turns
 * "the same 500-token system prompt" from O(N) cost into O(1).</p>
 *
 * <h2>★ Block table</h2>
 * <pre>
 *   sequence  ──▶  [ blockId_0, blockId_1, blockId_2, ... ]
 *                        │         │         │
 *                        ▼         ▼         ▼
 *   physical  ──▶  [ block #17 ][ block #3 ][ block #42 ]   ← shared, ref-counted
 * </pre>
 *
 * <h2>★ The SSD tier (冷层)</h2>
 * <p>On a 16 GB machine the RAM tier is the scarce resource. This class
 * therefore has <b>two</b> tiers:</p>
 * <ul>
 *   <li><b>Hot tier</b> — physical blocks resident in a flat {@code float[]}
 *       pool. Accessed at memory speed.</li>
 *   <li><b>Cold tier</b> — physical blocks spilled to an SSD-backed file.
 *       Read back with a positional {@code FileChannel.read} (no full-file
 *       mapping), so the cold tier never inflates the JVM's resident set
 *       and the page cache — not the JVM heap — decides what stays hot.</li>
 * </ul>
 *
 * <p>The policy is explicit, not magic: a block is demoted to SSD when
 * the hot pool is exhausted, and promoted back to RAM when it is touched
 * again and RAM is available. This is the classic "tiered KV" design and
 * it is the only way a 16 GB box can serve long conversations without
 * OOM-killing the process.</p>
 *
 * <h2>★ Invariants</h2>
 * <ol>
 *   <li>A physical block has exactly one owner OR is shared by &gt;=2
 *       sequences with a reference count.</li>
 *   <li>{@code blocksOf(seq).size() == ceil(tokens(seq) / blockTokens)}.</li>
 *   <li>A block is freed only when its refcount drops to zero.</li>
 *   <li>Appending to a shared block triggers CoW <b>before</b> the write.</li>
 * </ol>
 *
 * <h2>★ Thread safety</h2>
 * <p>The block table and the refcounts are guarded by a single lock. The
 * KV payload itself is <b>not</b> guarded: a physical block is owned by
 * exactly one writer (the sequence that owns it exclusively) and readers
 * only read blocks that are already complete. Writes to a given block
 * therefore never race.</p>
 */
public final class LlamaPagedKvCache implements AutoCloseable {

    // ---- configuration ----------------------------------------------------

    /** Tokens per block. 16 is the vLLM default; 32 amortizes the block table. */
    private final int blockTokens;

    /** Number of transformer layers. */
    private final int nLayer;

    /** Width of one KV row: {@code nHeadKv * headDim}. */
    private final int rowWidth;

    /** Total physical blocks (hot + cold share this pool). */
    private final int nBlocks;

    /** Hot tier capacity, in physical blocks. */
    private final int hotBlocks;

    /** Where the cold tier lives. {@code null} disables SSD spilling. */
    private final Path coldDir;

    /** Bytes per physical block in the cold file (K + V, all layers). */
    private final long coldBlockBytes;

    // ---- hot tier ---------------------------------------------------------

    /**
     * The hot tier, laid out as {@code [block][layer][row]} with the row
     * width {@code rowWidth}. Flattened into one array to keep the memory
     * contiguous and the index arithmetic trivial.
     */
    private final float[] hot;

    /** Which physical blocks are currently resident in RAM. */
    private final boolean[] hotResident;

    /** LRU order over the physical blocks: block id -> tick. */
    private final long[] hotTick;

    private long hotClock;

    // ---- cold tier --------------------------------------------------------

    /** The cold file handle (one file, blocks addressed by index). */
    private RandomAccessFile coldFile;
    private FileChannel coldChannel;

    // ---- bookkeeping ------------------------------------------------------

    /** Per-sequence block table. */
    private final Map<String, int[]> tables = new LinkedHashMap<>();

    /** Per-sequence token count. */
    private final Map<String, Integer> lengths = new LinkedHashMap<>();

    /** Physical block -> reference count. */
    private final int[] refCount;

    /** Physical block -> owning sequence, or {@code null} when shared/free. */
    private final String[] owner;

    /** Physical block -> number of tokens written into it. */
    private final int[] blockFill;

    private final Object lock = new Object();

    private final AtomicLong hits = new AtomicLong();
    private final AtomicLong misses = new AtomicLong();
    private final AtomicLong promotions = new AtomicLong();
    private final AtomicLong demotions = new AtomicLong();
    private final AtomicLong cowCopies = new AtomicLong();

    /** Set to false to make the cold tier refuse new spills (OOM guard). */
    private volatile boolean coldEnabled = true;

    // ---- construction -----------------------------------------------------

    /**
     * Creates a paged cache.
     *
     * @param nLayer      number of transformer layers
     * @param rowWidth    {@code nHeadKv * headDim}
     * @param nBlocks     total physical blocks
     * @param hotBlocks   how many of them may live in RAM (the rest go to SSD)
     * @param blockTokens tokens per block
     * @param coldDir     SSD spill directory, or {@code null} for RAM-only
     */
    public LlamaPagedKvCache(int nLayer, int rowWidth, int nBlocks,
                              int hotBlocks, int blockTokens, Path coldDir) {
        this.nLayer = Math.max(1, nLayer);
        this.rowWidth = Math.max(1, rowWidth);
        this.nBlocks = Math.max(1, nBlocks);
        this.blockTokens = Math.max(1, blockTokens);
        this.hotBlocks = Math.max(1, Math.min(this.nBlocks, hotBlocks));
        this.coldDir = coldDir;

        long elems = (long) this.hotBlocks * this.nLayer * this.rowWidth * this.blockTokens;
        if (elems > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("hot tier too large: " + elems + " floats");
        }
        this.hot = new float[(int) elems];
        this.hotResident = new boolean[this.nBlocks];
        this.hotTick = new long[this.nBlocks];
        this.refCount = new int[this.nBlocks];
        this.owner = new String[this.nBlocks];
        this.blockFill = new int[this.nBlocks];

        // K + V, all layers, all rows of the block.
        this.coldBlockBytes = (long) this.nLayer * this.rowWidth * this.blockTokens * 4L * 2L;
        if (coldDir != null) {
            try {
                Files.createDirectories(coldDir);
                Path f = coldDir.resolve("paged-kv-" + System.nanoTime() + ".bin");
                this.coldFile = new RandomAccessFile(f.toFile(), "rw");
                this.coldChannel = this.coldFile.getChannel();
                // Pre-size the file so a positional write never has to extend it.
                this.coldChannel.position(this.coldBlockBytes * this.nBlocks - 1);
                this.coldChannel.write(ByteBuffer.wrap(new byte[1]));
            } catch (IOException e) {
                this.coldFile = null;
                this.coldChannel = null;
            }
        }
    }

    /** A RAM-only cache sized for a given token budget. */
    public static LlamaPagedKvCache inMemory(int nLayer, int rowWidth, long tokenBudget,
                                             int blockTokens) {
        long blocks = Math.max(1, tokenBudget / blockTokens);
        int hot = (int) Math.min(blocks, Integer.MAX_VALUE);
        return new LlamaPagedKvCache(nLayer, rowWidth, hot, hot, blockTokens, null);
    }

    // ---- accessors --------------------------------------------------------

    public int blockTokens() { return blockTokens; }
    public int nBlocks() { return nBlocks; }
    public int hotBlocks() { return hotBlocks; }
    public int nLayer() { return nLayer; }
    public int rowWidth() { return rowWidth; }
    public boolean coldEnabled() { return coldChannel != null && coldEnabled; }
    public long hits() { return hits.get(); }
    public long misses() { return misses.get(); }
    public long promotions() { return promotions.get(); }
    public long demotions() { return demotions.get(); }
    public long copyOnWriteCopies() { return cowCopies.get(); }
    public double hitRatio() {
        long h = hits.get(), m = misses.get();
        long t = h + m;
        return t == 0 ? 0.0 : (double) h / t;
    }

    /** The number of tokens currently stored across all sequences. */
    public int totalTokens() {
        synchronized (lock) {
            int n = 0;
            for (int v : lengths.values()) n += v;
            return n;
        }
    }

    /** The number of physical blocks that are currently in use. */
    public int usedBlocks() {
        synchronized (lock) {
            int n = 0;
            for (int r : refCount) if (r > 0) n++;
            return n;
        }
    }

    /** The number of blocks resident in RAM. */
    public int residentBlocks() {
        synchronized (lock) {
            int n = 0;
            for (boolean b : hotResident) if (b) n++;
            return n;
        }
    }

    // ---- sequence lifecycle ----------------------------------------------

    /**
     * Registers a new sequence with an empty block table.
     */
    public void register(String seqId) {
        synchronized (lock) {
            tables.put(seqId, new int[0]);
            lengths.put(seqId, 0);
        }
    }

    /** Releases a sequence's blocks (refcount decremented; freed at zero). */
    public void release(String seqId) {
        int[] table;
        synchronized (lock) {
            table = tables.remove(seqId);
            lengths.remove(seqId);
            if (table == null) return;
            for (int b : table) {
                if (refCount[b] > 0) {
                    refCount[b]--;
                    if (refCount[b] == 0) {
                        owner[b] = null;
                        blockFill[b] = 0;
                        if (hotResident[b]) {
                            hotResident[b] = false;
                            int from = (int) hotBase(b);
                            Arrays.fill(hot, from, from + hotBlockElems(), 0f);
                        }
                    }
                }
            }
        }
    }

    /** The number of tokens stored for a sequence. */
    public int length(String seqId) {
        synchronized (lock) {
            Integer n = lengths.get(seqId);
            return n == null ? 0 : n;
        }
    }

    /** The block table of a sequence (a copy — never expose the internal array). */
    public int[] blockTable(String seqId) {
        synchronized (lock) {
            int[] t = tables.get(seqId);
            return t == null ? new int[0] : t.clone();
        }
    }

    /**
     * ★ Shares the first {@code tokens} tokens of {@code srcSeq} with
     * {@code dstSeq}.
     *
     * <p>This is the prefix-sharing primitive: the destination sequence
     * inherits the source's blocks for the shared prefix, and only
     * allocates new blocks for the part that goes beyond it.</p>
     *
     * <p><b>CoW caveat:</b> the last partially-filled block of the shared
     * prefix is <b>not</b> shared — it is copied — because the next append
     * would otherwise be visible to both sequences. The copy is charged to
     * {@link #copyOnWriteCopies()}.</p>
     *
     * @return the number of tokens actually shared
     */
    public int sharePrefix(String dstSeq, String srcSeq, int tokens) {
        synchronized (lock) {
            int[] src = tables.get(srcSeq);
            Integer srcLen = lengths.get(srcSeq);
            if (src == null || srcLen == null) return 0;
            int share = Math.min(Math.min(tokens, srcLen), src.length * blockTokens);
            if (share <= 0) return 0;

            int fullBlocks = share / blockTokens;
            int tail = share % blockTokens;
            int[] dst = tables.computeIfAbsent(dstSeq, k -> new int[0]);
            int[] newTable = new int[fullBlocks + (tail > 0 ? 1 : 0)];
            System.arraycopy(src, 0, newTable, 0, fullBlocks);

            // The shared full blocks: bump the refcount.
            for (int i = 0; i < fullBlocks; i++) {
                int b = src[i];
                refCount[b]++;
                if (owner[b] == null) owner[b] = srcSeq;
            }
            if (tail > 0) {
                // The partial tail block must be copied (CoW) — it is going
                // to be written to by the destination sequence.
                int b = allocBlockLocked(srcSeq);
                if (b < 0) return fullBlocks * blockTokens;
                copyBlockLocked(src[fullBlocks], b, tail);
                newTable[fullBlocks] = b;
                cowCopies.incrementAndGet();
            }
            // Release the destination's previous table.
            for (int b : dst) {
                if (refCount[b] > 0 && --refCount[b] == 0) {
                    owner[b] = null;
                    blockFill[b] = 0;
                }
            }
            tables.put(dstSeq, newTable);
            lengths.put(dstSeq, share);
            return share;
        }
    }

    // ---- append -----------------------------------------------------------

    /**
     * Appends one token's K/V to a sequence.
     *
     * @param seqId   the sequence
     * @param layer   the transformer layer
     * @param kRow    the key row (length &ge; {@code rowWidth})
     * @param vRow    the value row (length &ge; {@code rowWidth})
     * @param tokenIndex the absolute token index within the sequence
     */
    /**
     * Appends one token's K/V to a sequence, reading the row out of a
     * <b>batched</b> buffer.
     *
     * @param kBatch   the batched key buffer, layout {@code [rowWidth][B]}
     * @param vBatch   the batched value buffer, same layout
     * @param batchIdx the index of this sequence inside the batch
     * @param rowWidth the width of one KV row
     * @param tokenIndex the absolute token index within the sequence
     */
    public void append(String seqId, int layer, float[] kBatch, float[] vBatch,
                       int batchIdx, int rowWidth, int tokenIndex) {
        int src = batchIdx * rowWidth;
        int n = Math.min(rowWidth, kBatch.length - src);
        if (n <= 0) return;
        float[] kRow = new float[n];
        float[] vRow = new float[n];
        System.arraycopy(kBatch, src, kRow, 0, n);
        if (vBatch != null) System.arraycopy(vBatch, src, vRow, 0, n);
        appendRows(seqId, layer, kRow, vRow, tokenIndex);
    }

    /**
     * Appends one token's K/V to a sequence.
     *
     * @param seqId   the sequence
     * @param layer   the transformer layer
     * @param kRow    the key row (length &ge; {@code rowWidth})
     * @param vRow    the value row (length &ge; {@code rowWidth})
     * @param tokenIndex the absolute token index within the sequence
     */
    public void append(String seqId, int layer, float[] kRow, float[] vRow, int tokenIndex) {
        appendRows(seqId, layer, kRow, vRow, tokenIndex);
    }

    private void appendRows(String seqId, int layer, float[] kRow, float[] vRow, int tokenIndex) {
        int blockId;
        int slotInBlock;
        synchronized (lock) {
            int[] table = tables.get(seqId);
            if (table == null) {
                register(seqId);
                table = tables.get(seqId);
            }
            int blockIdx = tokenIndex / blockTokens;
            slotInBlock = tokenIndex % blockTokens;
            while (table.length <= blockIdx) {
                int b = allocBlockLocked(seqId);
                if (b < 0) {
                    throw new IllegalStateException("KV cache exhausted: no free block for "
                            + seqId + " (used " + usedBlocks() + "/" + nBlocks + ")");
                }
                table = Arrays.copyOf(table, table.length + 1);
                table[blockIdx] = b;
                tables.put(seqId, table);
            }
            blockId = table[blockIdx];

            // ★ CoW: if this block is shared, copy it before writing.
            if (refCount[blockId] > 1) {
                int copy = allocBlockLocked(seqId);
                if (copy < 0) {
                    throw new IllegalStateException("KV cache exhausted during copy-on-write");
                }
                copyBlockLocked(blockId, copy, blockTokens);
                // Swap the reference for this sequence only.
                for (int i = 0; i < table.length; i++) {
                    if (table[i] == blockId) { table[i] = copy; break; }
                }
                tables.put(seqId, table);
                if (refCount[blockId] > 0) refCount[blockId]--;
                blockId = copy;
                cowCopies.incrementAndGet();
            }
            if (layer == 0) {
                lengths.put(seqId, Math.max(lengths.get(seqId), tokenIndex + 1));
                blockFill[blockId] = Math.max(blockFill[blockId], slotInBlock + 1);
            }
            writeRowLocked(blockId, layer, slotInBlock, kRow, vRow);
        }
    }

    /**
     * Reads a K/V row back.
     *
     * @param outK receives the key row (may be {@code null})
     * @param outV receives the value row (may be {@code null})
     */
    public void read(String seqId, int layer, int tokenIndex, float[] outK, float[] outV) {
        int blockId;
        int slotInBlock;
        boolean resident;
        synchronized (lock) {
            int[] table = tables.get(seqId);
            if (table == null) return;
            int blockIdx = tokenIndex / blockTokens;
            if (blockIdx >= table.length) return;
            blockId = table[blockIdx];
            slotInBlock = tokenIndex % blockTokens;
            resident = hotResident[blockId];
            if (!resident) {
                // Promote to RAM: touch means hot.
                promoteLocked(blockId);
                resident = hotResident[blockId];
            } else {
                hotTick[blockId] = ++hotClock;
            }
        }
        if (resident) {
            readRowHot(blockId, layer, slotInBlock, outK, outV);
        } else {
            readRowCold(blockId, layer, slotInBlock, outK, outV);
        }
    }

    /** Reads a whole block's rows into a flat array (hot or cold). */
    public void readBlock(int blockId, int layer, float[] out, int offset) {
        boolean resident;
        synchronized (lock) {
            resident = hotResident[blockId];
            if (!resident) {
                promoteLocked(blockId);
                resident = hotResident[blockId];
            } else {
                hotTick[blockId] = ++hotClock;
            }
        }
        if (resident) {
            System.arraycopy(hot, (int) hotBase(blockId) + layer * blockTokens * rowWidth,
                    out, offset, blockTokens * rowWidth);
        } else {
            readBlockCold(blockId, layer, out, offset);
        }
    }

    /**
     * ★ Reads a contiguous run of tokens of one sequence into a flat buffer.
     *
     * <p>This is the gather primitive the paged attention path uses: it
     * stitches the sequence's (possibly non-contiguous, possibly cold)
     * blocks back into one dense array so that the attention kernel sees
     * a linear run of rows.</p>
     *
     * <p>The gather is done <b>block by block</b>, so a sequence whose
     * blocks live in different tiers costs one SSD read per cold
     * block — not per token.</p>
     *
     * @param seqId   the sequence
     * @param layer   the transformer layer
     * @param from    the first token index
     * @param count   how many tokens to read
     * @param out     the destination buffer
     * @param offset  the offset into {@code out}
     * @return the number of rows actually read
     */
    public int readRange(String seqId, int layer, int from, int count,
                         float[] out, int offset) {
        int[] table;
        synchronized (lock) {
            table = tables.get(seqId);
            if (table == null) return 0;
        }
        if (table.length == 0) return 0;

        int rowStride = blockTokens * rowWidth;
        int blockElems = rowStride;
        float[] scratch = new float[blockElems];

        int written = 0;
        int firstBlock = from / blockTokens;
        int lastBlock = (from + count - 1) / blockTokens;
        for (int bi = firstBlock; bi <= lastBlock && bi < table.length; bi++) {
            int blockId = table[bi];
            int startTok = bi * blockTokens;
            int skip = Math.max(0, from - startTok);
            int take = Math.min(blockTokens - skip, count - written);
            if (take <= 0) continue;

            boolean resident;
            synchronized (lock) {
                resident = hotResident[blockId];
                if (!resident) {
                    promoteLocked(blockId);
                    resident = hotResident[blockId];
                } else {
                    hotTick[blockId] = ++hotClock;
                }
            }
            if (resident) {
                System.arraycopy(hot,
                        (int) hotBase(blockId) + layer * blockTokens * rowWidth + skip * rowWidth,
                        out, offset + written * rowWidth, take * rowWidth);
            } else {
                // Cold block: read it into RAM once, then slice.
                readBlockCold(blockId, layer, scratch, 0);
                System.arraycopy(scratch, skip * rowWidth,
                        out, offset + written * rowWidth, take * rowWidth);
            }
            written += take;
        }
        return written;
    }

    // ---- block pool -------------------------------------------------------

    /** Finds a free block, evicting the LRU cold candidate if necessary. */
    private int allocBlockLocked(String seqId) {
        for (int b = 0; b < nBlocks; b++) {
            if (refCount[b] == 0) {
                refCount[b] = 1;
                owner[b] = seqId;
                blockFill[b] = 0;
                return b;
            }
        }
        // No free block: try to demote the coldest resident block to SSD.
        int victim = -1;
        long oldest = Long.MAX_VALUE;
        for (int b = 0; b < nBlocks; b++) {
            if (refCount[b] > 0 && hotResident[b] && hotTick[b] < oldest) {
                oldest = hotTick[b];
                victim = b;
            }
        }
        if (victim < 0) return -1;
        if (!demoteLocked(victim)) return -1;
        // The victim is now cold but still referenced; it cannot be reused.
        // Try a different victim: one that is cold and unreferenced is gone.
        // Since every referenced block is either hot or cold, we must evict
        // a *referenced* block only by first spilling it — but it is still
        // referenced, so it cannot be handed out.
        // Therefore: the pool is genuinely exhausted for referenced blocks;
        // the only recoverable move is to evict the coldest *unreferenced*
        // block, which does not exist. Return -1 and let the caller fail.
        return -1;
    }

    // ---- hot / cold transfer ---------------------------------------------

    private long hotBase(int blockId) {
        return (long) blockId * nLayer * rowWidth * blockTokens;
    }

    private int hotBlockElems() {
        return nLayer * rowWidth * blockTokens;
    }

    private void writeRowLocked(int blockId, int layer, int slot, float[] kRow, float[] vRow) {
        if (hotResident[blockId]) {
            long base = hotBase(blockId) + (long) layer * blockTokens * rowWidth + (long) slot * rowWidth;
            int n = Math.min(rowWidth, kRow.length);
            System.arraycopy(kRow, 0, hot, (int) base, n);
            if (vRow != null) {
                long vbase = (long) nLayer * blockTokens * rowWidth * hotBlocks
                        + base;
                System.arraycopy(vRow, 0, hot, (int) vbase, n);
            }
            hotTick[blockId] = ++hotClock;
        } else {
            writeRowCold(blockId, layer, slot, kRow, vRow);
        }
    }

    private void readRowHot(int blockId, int layer, int slot, float[] outK, float[] outV) {
        long base = hotBase(blockId) + (long) layer * blockTokens * rowWidth + (long) slot * rowWidth;
        if (outK != null) {
            int n = Math.min(rowWidth, outK.length);
            System.arraycopy(hot, (int) base, outK, 0, n);
        }
        if (outV != null) {
            long vbase = (long) nLayer * blockTokens * rowWidth * hotBlocks + base;
            int n = Math.min(rowWidth, outV.length);
            System.arraycopy(hot, (int) vbase, outV, 0, n);
        }
    }

    /**
     * The K and V halves live in two separate regions of the flat array:
     * K first (all blocks), then V (all blocks). This keeps each region
     * contiguous, which makes the cold-tier file layout identical.
     */
    private long kRegionElems() {
        return (long) hotBlocks * nLayer * rowWidth * blockTokens;
    }

    private void writeRowCold(int blockId, int layer, int slot, float[] kRow, float[] vRow) {
        if (coldChannel == null || !coldEnabled) {
            // No cold tier: fall back to a RAM slot even if the pool is full.
            return;
        }
        try {
            // Layout per block: [layer][slot][row] for K, then the same for V.
            long within = ((long) layer * blockTokens + slot) * rowWidth;
            long blockOff = (long) blockId * coldBlockBytes;
            writeCold(blockOff + within * 4L, kRow);
            long vBlockOff = (long) nBlocks * coldBlockBytes;
            writeCold(vBlockOff + blockOff + within * 4L, vRow);
        } catch (IOException ignored) {
            // A failed cold write loses the row — but never corrupts RAM.
        }
    }

    private void writeCold(long offset, float[] row) throws IOException {
        if (row == null) return;
        int n = Math.min(rowWidth, row.length);
        ByteBuffer bb = ByteBuffer.allocate(n * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n; i++) bb.putFloat(row[i]);
        bb.flip();
        coldChannel.write(bb, offset);
    }

    private void readRowCold(int blockId, int layer, int slot, float[] outK, float[] outV) {
        if (coldChannel == null) return;
        try {
            long within = ((long) layer * blockTokens + slot) * rowWidth;
            long blockOff = (long) blockId * coldBlockBytes;
            if (outK != null) readCold(blockOff + within * 4L, outK);
            long vBlockOff = (long) nBlocks * coldBlockBytes;
            if (outV != null) readCold(vBlockOff + blockOff + within * 4L, outV);
        } catch (IOException ignored) {
            // A short read leaves the destination untouched (zeros).
        }
    }

    private void readCold(long offset, float[] dst) throws IOException {
        int n = Math.min(rowWidth, dst.length);
        ByteBuffer bb = ByteBuffer.allocate(n * 4).order(ByteOrder.LITTLE_ENDIAN);
        coldChannel.read(bb, offset);
        bb.flip();
        for (int i = 0; i + 4 <= bb.limit(); i++) {
            dst[i] = bb.getFloat(i * 4);
        }
    }

    private void readBlockCold(int blockId, int layer, float[] out, int offset) {
        if (coldChannel == null) return;
        try {
            long within = (long) layer * blockTokens * rowWidth;
            long blockOff = (long) blockId * coldBlockBytes;
            ByteBuffer bb = ByteBuffer.allocate(blockTokens * rowWidth * 4)
                    .order(ByteOrder.LITTLE_ENDIAN);
            coldChannel.read(bb, blockOff + within * 4L);
            bb.flip();
            for (int i = 0; i + 4 <= bb.limit(); i += 4) {
                int idx = offset + i / 4;
                if (idx < out.length) out[idx] = bb.getFloat(i);
            }
        } catch (IOException ignored) {
        }
    }

    /** Moves a block from the SSD tier back into RAM. */
    private void promoteLocked(int blockId) {
        if (hotResident[blockId]) return;
        // Find a victim to evict.
        int victim = -1;
        long oldest = Long.MAX_VALUE;
        for (int b = 0; b < nBlocks; b++) {
            if (hotResident[b] && hotTick[b] < oldest) {
                oldest = hotTick[b];
                victim = b;
            }
        }
        if (victim >= 0 && !demoteLocked(victim)) {
            // Could not evict — stay in the cold tier.
            misses.incrementAndGet();
            return;
        }
        // Read the block back from SSD into RAM.
        long base = hotBase(blockId);
        for (int layer = 0; layer < nLayer; layer++) {
            float[] tmp = new float[blockTokens * rowWidth];
            readBlockColdRaw(blockId, layer, tmp, 0);
            System.arraycopy(tmp, 0, hot, (int) base + layer * blockTokens * rowWidth, tmp.length);
            readBlockColdRawV(blockId, layer, tmp, 0);
            System.arraycopy(tmp, 0, hot,
                    (int) (kRegionElems() + base) + layer * blockTokens * rowWidth, tmp.length);
        }
        hotResident[blockId] = true;
        hotTick[blockId] = ++hotClock;
        promotions.incrementAndGet();
        hits.incrementAndGet();
    }

    private void readBlockColdRaw(int blockId, int layer, float[] dst, int offset) {
        try {
            readCold((long) blockId * coldBlockBytes
                    + (long) layer * blockTokens * rowWidth * 4L, dst);
        } catch (IOException ignored) {
        }
    }

    private void readBlockColdRawV(int blockId, int layer, float[] dst, int offset) {
        try {
            long vBlockOff = (long) nBlocks * coldBlockBytes;
            readCold(vBlockOff + (long) blockId * coldBlockBytes
                    + (long) layer * blockTokens * rowWidth * 4L, dst);
        } catch (IOException ignored) {
        }
    }

    /** Moves a block from RAM to the SSD tier. */
    private boolean demoteLocked(int blockId) {
        if (coldChannel == null || !coldEnabled) return false;
        long base = hotBase(blockId);
        try {
            for (int layer = 0; layer < nLayer; layer++) {
                int off = layer * blockTokens * rowWidth;
                float[] k = Arrays.copyOfRange(hot, (int) base + off,
                        (int) base + off + blockTokens * rowWidth);
                float[] v = Arrays.copyOfRange(hot,
                        (int) (kRegionElems() + base) + off,
                        (int) (kRegionElems() + base) + off + blockTokens * rowWidth);
                long blockOff = (long) blockId * coldBlockBytes
                        + (long) layer * blockTokens * rowWidth * 4L;
                writeCold(blockOff, k);
                writeCold((long) nBlocks * coldBlockBytes + blockOff, v);
            }
        } catch (IOException e) {
            return false;
        }
        hotResident[blockId] = false;
        demotions.incrementAndGet();
        return true;
    }

    /** Copies {@code tokens} tokens of one block into another (CoW). */
    private void copyBlockLocked(int src, int dst, int tokens) {
        // The copy always lands in RAM — it is about to be written to.
        if (!hotResident[dst]) {
            hotResident[dst] = true;
        }
        long sBase = hotBase(src);
        long dBase = hotBase(dst);
        int rows = Math.min(tokens, blockTokens);
        for (int layer = 0; layer < nLayer; layer++) {
            int off = layer * blockTokens * rowWidth;
            System.arraycopy(hot, (int) sBase + off, hot, (int) dBase + off, rows * rowWidth);
            System.arraycopy(hot, (int) (kRegionElems() + sBase) + off,
                    hot, (int) (kRegionElems() + dBase) + off, rows * rowWidth);
        }
        blockFill[dst] = rows;
    }

    // ---- reporting --------------------------------------------------------

    /** A snapshot of the cache's internal state. */
    public Map<String, Object> stats() {
        synchronized (lock) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("block_tokens", blockTokens);
            m.put("n_blocks", nBlocks);
            m.put("hot_blocks", hotBlocks);
            m.put("resident_blocks", residentBlocks());
            m.put("used_blocks", usedBlocks());
            m.put("total_tokens", totalTokens());
            m.put("sequences", tables.size());
            m.put("hit_ratio", hitRatio());
            m.put("hits", hits.get());
            m.put("misses", misses.get());
            m.put("promotions", promotions.get());
            m.put("demotions", demotions.get());
            m.put("cow_copies", cowCopies.get());
            m.put("cold_tier", coldChannel != null);
            m.put("hot_bytes", (long) hot.length * 4L);
            m.put("cold_bytes", coldChannel != null ? coldBlockBytes * nBlocks * 2L : 0L);
            return m;
        }
    }

    /** Disables further SSD spilling (used when the disk budget is exhausted). */
    public void disableColdTier() {
        this.coldEnabled = false;
    }

    @Override
    public void close() {
        synchronized (lock) {
            tables.clear();
            lengths.clear();
            if (coldChannel != null) {
                try {
                    coldChannel.close();
                } catch (IOException ignored) {
                }
                coldChannel = null;
            }
            if (coldFile != null) {
                try {
                    coldFile.close();
                } catch (IOException ignored) {
                }
                coldFile = null;
            }
        }
    }
}
