/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamacpp;

import java.util.Arrays;

/**
 * ★ A multi-slot KV cache — the storage layer for continuous batching.
 *
 * <h2>★ Why a slot-based cache</h2>
 * <p>The original {@link LlamaKvCache} held exactly one conversation:
 * a single {@code [n_ctx, n_head_kv * head_dim]} buffer per layer. That
 * structure fundamentally cannot hold two sequences at once, so batching
 * was impossible.</p>
 *
 * <p>This cache partitions the same total budget across {@code nSlots}
 * independent slots. Each slot owns a contiguous region, so:</p>
 * <ul>
 *   <li>sequence A's history can never overwrite sequence B's;</li>
 *   <li>a slot's region stays contiguous, so the attention gather for one
 *       sequence is a linear scan — no scatter, no indirection.</li>
 * </ul>
 *
 * <h2>★ Memory model</h2>
 * <p>The total footprint is {@code nSlots x nCtxPerSlot} rows per layer,
 * which is exactly the same as one big {@code n_ctx} buffer. Slots are
 * therefore a <b>partitioning</b> of the budget, not an increase — the
 * caller chooses the split between concurrency and context length.</p>
 *
 * <h2>★ Concurrency</h2>
 * <p>Slot bookkeeping is guarded by a lock, but the K/V payload arrays are
 * written without it: each slot owns a disjoint byte range, so two
 * sequences never write the same element and the lock is only needed for
 * the slot metadata. The hot path (append + gather) therefore stays
 * effectively lock-free.</p>
 */
public final class LlamaMultiSlotKvCache {

    private final int nLayer;
    private final int nSlots;
    private final int nCtxPerSlot;
    private final int nEmbdKv;
    private final float[][] k;   // [layer][nSlots * nCtxPerSlot * nEmbdKv]
    private final float[][] v;
    private final int[] lengths; // per-slot filled length
    private final Object lock = new Object();

    public LlamaMultiSlotKvCache(LlamaHParams hp, int nSlots, int nCtxPerSlot) {
        this.nLayer = hp.nLayer();
        this.nSlots = Math.max(1, nSlots);
        this.nCtxPerSlot = Math.max(8, nCtxPerSlot);
        this.nEmbdKv = Math.max(1, hp.nHeadKv() * hp.headDim());
        long total = (long) this.nSlots * this.nCtxPerSlot * this.nEmbdKv;
        if (total > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("KV cache too large: " + total);
        }
        this.k = new float[nLayer][(int) total];
        this.v = new float[nLayer][(int) total];
        this.lengths = new int[this.nSlots];
    }

    public int nSlots() { return nSlots; }
    public int nCtxPerSlot() { return nCtxPerSlot; }
    public int nLayer() { return nLayer; }
    public int nEmbdKv() { return nEmbdKv; }

    /** The number of positions currently filled in a slot. */
    public int slotLength(int slot) {
        synchronized (lock) {
            return slot < 0 || slot >= nSlots ? 0 : lengths[slot];
        }
    }

    /** Clears a single slot so it can be reused by a new sequence. */
    public void resetSlot(int slot) {
        if (slot < 0 || slot >= nSlots) return;
        synchronized (lock) {
            lengths[slot] = 0;
        }
        // Zeroing the payload is not required for correctness — the length
        // counter bounds every read — but it keeps stale values from
        // confusing a debugger.
        int rows = nCtxPerSlot;
        int base = slot * rows * nEmbdKv;
        for (int l = 0; l < nLayer; l++) {
            Arrays.fill(k[l], base, Math.min(k[l].length, base + rows * nEmbdKv), 0f);
            Arrays.fill(v[l], base, Math.min(v[l].length, base + rows * nEmbdKv), 0f);
        }
    }

    /** Clears every slot. */
    public void reset() {
        for (int s = 0; s < nSlots; s++) resetSlot(s);
    }

    /**
     * Appends the K/V of one batch element into a slot at a given position.
     *
     * @param slot    the slot to write into
     * @param layer   the transformer layer
     * @param pos     the absolute position within the slot
     * @param kBatch  the projected keys of the whole batch, layout
     *                {@code [nHeadKv * headDim][B]}
     * @param vBatch  the projected values of the whole batch, same layout
     * @param b       the batch element to copy from
     */
    public void appendAt(int slot, int layer, int pos, float[] kBatch, float[] vBatch,
                         int b, int nHeadKv, int headDim) {
        if (slot < 0 || slot >= nSlots) throw new IllegalArgumentException("slot");
        if (layer < 0 || layer >= nLayer) throw new IllegalArgumentException("layer");
        if (pos < 0 || pos >= nCtxPerSlot) throw new IllegalArgumentException("pos");
        int src = b * nHeadKv * headDim;
        int dst = slot * nCtxPerSlot * nEmbdKv + pos * nEmbdKv;
        int n = Math.min(nEmbdKv, kBatch.length - src);
        if (n <= 0) return;
        System.arraycopy(kBatch, src, k[layer], dst, n);
        System.arraycopy(vBatch, src, v[layer], dst, n);
        synchronized (lock) {
            if (pos + 1 > lengths[slot]) lengths[slot] = pos + 1;
        }
    }

    /** The absolute offset of the key row {@code (slot, layer, pos)}. */
    public int slotKeyOffset(int slot, int layer, int pos) {
        return slot * nCtxPerSlot * nEmbdKv + pos * nEmbdKv;
    }

    /** The absolute offset of the value row {@code (slot, layer, pos)}. */
    public int slotValueOffset(int slot, int layer, int pos) {
        return slot * nCtxPerSlot * nEmbdKv + pos * nEmbdKv;
    }

    /** Reads a key element by absolute offset. */
    public float keyAt(int offset, int d) {
        return k[currentLayer][offset + d];
    }

    /** Reads a value element by absolute offset. */
    public float valueAt(int offset, int d) {
        return v[currentLayer][offset + d];
    }

    /**
     * The layer whose arrays the accessors above read.
     *
     * <p>Attention reads one layer at a time, so this is set once per layer
     * before the gather. It avoids passing the layer into every element
     * access, which would dominate the inner loop.</p>
     */
    private int currentLayer;

    /** Sets the layer the accessors read from. */
    public void setCurrentLayer(int layer) { this.currentLayer = layer; }

    /** The number of positions currently filled across all slots. */
    public int totalUsedPositions() {
        synchronized (lock) {
            int n = 0;
            for (int len : lengths) n += len;
            return n;
        }
    }

    /** Approximate resident size in bytes. */
    public long memoryBytes() {
        long perLayer = (long) nSlots * nCtxPerSlot * nEmbdKv * 4L * 2L;
        return perLayer * nLayer;
    }
}
