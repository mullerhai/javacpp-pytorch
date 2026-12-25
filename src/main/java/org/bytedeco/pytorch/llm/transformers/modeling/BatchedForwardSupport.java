/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

/**
 * Batched (multi-sequence) forward for causal-LM wrappers that only expose the
 * single-sequence {@code forwardCached}.
 *
 * <p>{@link Qwen2ForCausalLM} implements a true batched path (embed once, run all
 * rows through the attention with per-row RoPE offsets). The remaining model
 * families (Llama / Qwen3 / GLM) only ship {@code forwardCached}, which handles
 * one sequence at a time.</p>
 *
 * <p>This helper fills that gap: it slices the batch into rows, calls
 * {@code forwardCached} once per row with that row's own
 * {@code positionOffset} and KV cache slice, then concatenates the per-row
 * logits and KV tensors back along the batch dimension. The result is
 * numerically identical to running the rows one by one, which is exactly what
 * the sequential runner does — so the batched path is a performance
 * optimisation, not a semantic change.</p>
 */
public final class BatchedForwardSupport {

    private BatchedForwardSupport() { }

    /** Callback that runs one row through the model's cached forward. */
    public interface RowForward {
        CachedForwardResult apply(Tensor rowIds, long positionOffset,
                                  Tensor[] rowPastKs, Tensor[] rowPastVs);
    }

    /**
     * Runs {@code forward} for each row of {@code ids} and re-assembles the
     * results along the batch dimension.
     *
     * @param ids       [B,T] token ids
     * @param rowOffsets per-sequence cached-token counts, length B
     * @param pastKs    [numLayers] past K, each [B,nHeads,S,headDim] (may be null)
     * @param pastVs    [numLayers] past V, each [B,nHeads,S,headDim] (may be null)
     * @param forward   per-row cached forward
     */
    public static CachedForwardResult run(Tensor ids, long[] rowOffsets,
                                           Tensor[] pastKs, Tensor[] pastVs,
                                           RowForward forward) {
        if (ids == null) throw new IllegalArgumentException("ids must not be null");
        Tensor batched = ids.dim() == 1 ? ids.unsqueeze(0) : ids;
        int B = (int) batched.size(0);
        if (rowOffsets == null || rowOffsets.length != B) {
            throw new IllegalArgumentException(
                    "rowOffsets length " + (rowOffsets == null ? 0 : rowOffsets.length)
                    + " does not match batch size " + B);
        }
        if (B == 0) {
            return new CachedForwardResult(batched, pastKs, pastVs);
        }

        Tensor[] logitsRows = new Tensor[B];
        Tensor[][] newKs = null;
        Tensor[][] newVs = null;

        for (int b = 0; b < B; b++) {
            Tensor row = batched.slice(0, new LongOptional(b), new LongOptional(b + 1), 1).contiguous();
            Tensor[] rowPastKs = sliceBatch(pastKs, b);
            Tensor[] rowPastVs = sliceBatch(pastVs, b);
            CachedForwardResult r = forward.apply(row, rowOffsets[b], rowPastKs, rowPastVs);
            logitsRows[b] = r.hiddenOrLogits;
            if (r.newKs != null) {
                if (newKs == null) {
                    newKs = new Tensor[r.newKs.length][];
                    newVs = new Tensor[r.newVs.length][];
                }
                for (int l = 0; l < r.newKs.length; l++) {
                    if (newKs[l] == null) newKs[l] = new Tensor[B];
                    newKs[l][b] = r.newKs[l];
                    if (newVs[l] == null) newVs[l] = new Tensor[B];
                    newVs[l][b] = r.newVs[l];
                }
            }
        }

        Tensor logits = catRows(logitsRows);
        return new CachedForwardResult(logits, stackLayers(newKs), stackLayers(newVs));
    }

    /** Slices row {@code b} out of a [B,...] tensor array (per layer). */
    private static Tensor[] sliceBatch(Tensor[] perLayer, int b) {
        if (perLayer == null) return null;
        Tensor[] out = new Tensor[perLayer.length];
        for (int l = 0; l < perLayer.length; l++) {
            Tensor t = perLayer[l];
            if (t == null || t.isNull()) { out[l] = null; continue; }
            out[l] = t.dim() == 0 ? t : t.slice(0, new LongOptional(b), new LongOptional(b + 1), 1).contiguous();
        }
        return out;
    }

    /** Concatenates per-row tensors along dim 0. */
    private static Tensor catRows(Tensor[] rows) {
        if (rows == null || rows.length == 0) return null;
        if (rows.length == 1) return rows[0];
        TensorVector v = new TensorVector();
        for (Tensor t : rows) v.push_back(t);
        return torch.cat(v, 0);
    }

    /** Stacks per-row tensors back into a [B,...] tensor (per layer). */
    private static Tensor[] stackLayers(Tensor[][] perLayerRows) {
        if (perLayerRows == null) return null;
        Tensor[] out = new Tensor[perLayerRows.length];
        for (int l = 0; l < perLayerRows.length; l++) {
            out[l] = catRows(perLayerRows[l]);
        }
        return out;
    }
}
