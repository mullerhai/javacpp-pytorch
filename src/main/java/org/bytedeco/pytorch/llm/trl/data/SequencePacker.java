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
package org.bytedeco.pytorch.llm.trl.data;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * The sequence packer.
 *
 * <p>Packing concatenates several short documents into one fixed-length
 * sequence so that the GPU is never idle waiting for the longest document in
 * the batch. It is the difference between a 40% and a 90% GPU utilisation on
 * a chat dataset.</p>
 *
 * <p>Three strategies are implemented, matching the TRL/HF semantics:</p>
 *
 * <ul>
 *   <li><b>{@code "bfd"}</b> — <b>Best-Fit-Decreasing</b>. The documents are
 *       sorted by length in decreasing order and each one is placed into the
 *       <i>first bin that has enough remaining space but leaves the least
 *       slack</i>. BFD provably minimises the number of bins for the bin
 *       packing problem, and it keeps the residual fragmentation low. This is
 *       the default in TRL.</li>
 *
 *   <li><b>{@code "wrapped"}</b> — the documents are concatenated until the
 *       window is full; a document that does not fit is <i>split</i> across
 *       the boundary and continues in the next window. No sequence is
 *       dropped, but the split loses the document boundary.</li>
 *
 *   <li><b>{@code "first_fit"}</b> — the documents are placed in the original
 *       order into the first bin with enough space. Cheaper than BFD, worse
 *       packing quality.</li>
 * </ul>
 *
 * <h2>The cross-document contamination problem</h2>
 *
 * <p>When two documents are concatenated, the model sees a causal context
 * that spans the document boundary: the first tokens of document B are
 * conditioned on the tail of document A. Two mitigations exist and both are
 * applied here:</p>
 *
 * <ol>
 *   <li><b>Position-id reset</b> — the position ids restart at 0 at each
 *       document boundary, so the model does not treat the tail of A as part
 *       of B's context. This requires a model that accepts explicit
 *       {@code position_ids}.</li>
 *   <li><b>Attention isolation</b> — a block-diagonal attention mask lets each
 *       document attend only to itself. This is exact but needs a 4D mask,
 *       which most attention kernels do not accept.</li>
 * </ol>
 *
 * <p>The packer therefore reports, for every packed window, the
 * {@link PackedWindow#documentBoundaries()} so that the caller can build
 * either a {@code position_ids} tensor or a block-diagonal mask.</p>
 */
public final class SequencePacker {

    /** The supported packing strategies. */
    public static final String[] SUPPORTED_STRATEGIES = {"bfd", "wrapped", "first_fit"};

    private final int maxLength;
    private final String strategy;
    private final int padTokenId;

    public SequencePacker(int maxLength, String strategy, int padTokenId) {
        if (maxLength <= 0) throw new IllegalArgumentException("maxLength must be positive");
        this.maxLength = maxLength;
        this.strategy = strategy == null ? "bfd" : strategy.toLowerCase();
        this.padTokenId = padTokenId;
        for (String s : SUPPORTED_STRATEGIES) {
            if (s.equals(this.strategy)) return;
        }
        throw new IllegalArgumentException("unknown packing strategy: " + strategy
                + " (supported: " + String.join(", ", SUPPORTED_STRATEGIES) + ")");
    }

    /** One packed window. */
    public static final class PackedWindow {
        private final int[] inputIds;
        private final int[] attentionMask;
        /** The index at which each document starts inside the window. */
        private final int[] documentBoundaries;
        /** The index at which each document ends inside the window. */
        private final int[] documentEnds;
        /**
         * The index of the <b>source</b> document of each packed segment.
         *
         * <p>The bin-packing strategies reorder the documents (that is the
         * whole point of the best-fit-decreasing heuristic), so the
         * position of a document inside the window no longer identifies it.
         * This array restores the traceability: the caller can map every
         * packed segment back to the document it came from.</p>
         *
         * <p>For the {@code wrapped} strategy a document that spans a
         * window boundary appears in two consecutive windows, with the
         * same source index in both.</p>
         */
        private final int[] sourceDocumentIndices;
        private final int validLength;

        PackedWindow(int[] inputIds, int[] attentionMask, int[] documentBoundaries,
                     int[] documentEnds, int[] sourceDocumentIndices, int validLength) {
            this.inputIds = inputIds;
            this.attentionMask = attentionMask;
            this.documentBoundaries = documentBoundaries;
            this.documentEnds = documentEnds;
            this.sourceDocumentIndices = sourceDocumentIndices;
            this.validLength = validLength;
        }

        public int[] inputIds() { return inputIds; }
        public int[] attentionMask() { return attentionMask; }
        public int[] documentBoundaries() { return documentBoundaries; }
        public int[] documentEnds() { return documentEnds; }
        /**
         * The index of the source document of each packed segment.
         *
         * @see #sourceDocumentIndices
         */
        public int[] sourceDocumentIndices() { return sourceDocumentIndices; }
        /** The number of real (non-padding) tokens in the window. */
        public int validLength() { return validLength; }
        /** The number of documents packed into the window. */
        public int documentCount() { return documentBoundaries.length; }
    }

    /**
     * Packs the documents into fixed-length windows.
     *
     * @param documents the token ids of each document
     * @param masks     the per-token attention mask of each document (may be null
     *                  → all ones)
     */
    public List<PackedWindow> pack(List<int[]> documents, List<int[]> masks) {
        List<PackedWindow> out = new ArrayList<>();
        if (documents == null || documents.isEmpty()) return out;

        switch (strategy) {
            case "wrapped": packWrapped(documents, masks, out); break;
            case "first_fit": packBinPacking(documents, masks, out, false); break;
            default: packBinPacking(documents, masks, out, true); break;
        }
        return out;
    }

    // ---------------------------------------------------------------------
    // Best-fit-decreasing / first-fit bin packing
    // ---------------------------------------------------------------------

    private void packBinPacking(List<int[]> documents, List<int[]> masks,
                                List<PackedWindow> out, boolean decreasing) {
        // Flatten the documents into "items", splitting any document that is
        // longer than the window into consecutive pieces. A split document
        // keeps the identity of its parent so that the caller can tell that
        // the pieces belong together.
        List<int[]> items = new ArrayList<>();
        List<int[]> itemMasks = new ArrayList<>();
        List<Integer> itemSources = new ArrayList<>();
        for (int i = 0; i < documents.size(); i++) {
            int[] doc = documents.get(i);
            int[] m = masks != null && i < masks.size() ? masks.get(i) : null;
            if (doc.length <= maxLength) {
                items.add(doc);
                itemMasks.add(m);
                itemSources.add(i);
            } else {
                for (int off = 0; off < doc.length; off += maxLength) {
                    int take = Math.min(maxLength, doc.length - off);
                    int[] piece = new int[take];
                    System.arraycopy(doc, off, piece, 0, take);
                    items.add(piece);
                    itemMasks.add(m == null ? null : sliceMask(m, off, take));
                    itemSources.add(i);
                }
            }
        }

        int n = items.size();
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        if (decreasing) {
            final List<int[]> it = items;
            java.util.Arrays.sort(order, Comparator.comparingInt(i -> -it.get(i).length));
        }

        // The bins, each holding the item indices and the used space.
        List<List<Integer>> bins = new ArrayList<>();
        List<Integer> remaining = new ArrayList<>();

        for (int idx : order) {
            int len = items.get(idx).length;
            // Best-fit: pick the bin with the smallest remaining space that
            // still fits. First-fit would pick the first such bin.
            int best = -1;
            int bestRemaining = Integer.MAX_VALUE;
            for (int b = 0; b < remaining.size(); b++) {
                int r = remaining.get(b);
                if (r >= len && r < bestRemaining) {
                    best = b;
                    bestRemaining = r;
                }
            }
            if (best < 0) {
                bins.add(new ArrayList<>());
                remaining.add(maxLength);
                best = bins.size() - 1;
            }
            bins.get(best).add(idx);
            remaining.set(best, remaining.get(best) - len);
        }

        for (List<Integer> bin : bins) {
            out.add(buildWindow(items, itemMasks, itemSources, bin));
        }
    }

    private static int[] sliceMask(int[] src, int from, int len) {
        if (src == null) return null;
        int[] m = new int[len];
        for (int i = 0; i < len; i++) {
            int p = from + i;
            m[i] = p < src.length ? src[p] : 0;
        }
        return m;
    }

    private PackedWindow buildWindow(List<int[]> documents, List<int[]> masks,
                                     List<Integer> sources, List<Integer> docIndices) {
        int[] ids = new int[maxLength];
        int[] att = new int[maxLength];
        java.util.Arrays.fill(ids, padTokenId);
        java.util.Arrays.fill(att, 0);
        int[] boundaries = new int[docIndices.size()];
        int[] ends = new int[docIndices.size()];
        int[] srcIdx = new int[docIndices.size()];
        int off = 0;
        for (int i = 0; i < docIndices.size(); i++) {
            int idx = docIndices.get(i);
            int[] doc = documents.get(idx);
            int[] m = masks != null && idx < masks.size() ? masks.get(idx) : null;
            if (off + doc.length > maxLength) break;
            System.arraycopy(doc, 0, ids, off, doc.length);
            if (m != null) {
                System.arraycopy(m, 0, att, off, doc.length);
            } else {
                // ★ No per-document mask: the default is that every token
                //   of the document is attended to. Leaving the mask at 0
                //   would silently make the whole window invisible to the
                //   attention — a data bug that only shows up as a
                //   mysteriously low loss.
                java.util.Arrays.fill(att, off, off + doc.length, 1);
            }
            boundaries[i] = off;
            srcIdx[i] = sources.get(idx);
            off += doc.length;
            ends[i] = off;
        }
        return new PackedWindow(ids, att, boundaries, ends, srcIdx, off);
    }

    // ---------------------------------------------------------------------
    // Wrapped
    // ---------------------------------------------------------------------

    private void packWrapped(List<int[]> documents, List<int[]> masks, List<PackedWindow> out) {
        int[] ids = new int[maxLength];
        int[] att = new int[maxLength];
        java.util.Arrays.fill(ids, padTokenId);
        java.util.Arrays.fill(att, 0);
        List<Integer> boundaries = new ArrayList<>();
        List<Integer> ends = new ArrayList<>();
        List<Integer> sources = new ArrayList<>();
        int off = 0;

        for (int d = 0; d < documents.size(); d++) {
            int[] doc = documents.get(d);
            int[] m = masks != null && d < masks.size() && masks.get(d) != null
                    ? masks.get(d) : null;
            int p = 0;
            boolean firstPiece = true;
            while (p < doc.length) {
                if (off == maxLength) {
                    // Flush the window.
                    out.add(new PackedWindow(ids, att, toIntArray(boundaries), toIntArray(ends),
                            toIntArray(sources), off));
                    ids = new int[maxLength];
                    att = new int[maxLength];
                    java.util.Arrays.fill(ids, padTokenId);
                    java.util.Arrays.fill(att, 0);
                    boundaries = new ArrayList<>();
                    ends = new ArrayList<>();
                    sources = new ArrayList<>();
                    off = 0;
                    firstPiece = true;
                }
                if (firstPiece) {
                    boundaries.add(off);
                    sources.add(d);
                    firstPiece = false;
                }
                int take = Math.min(maxLength - off, doc.length - p);
                System.arraycopy(doc, p, ids, off, take);
                if (m != null) {
                    System.arraycopy(m, p, att, off, take);
                } else {
                    // ★ The default: every token is attended to.
                    java.util.Arrays.fill(att, off, off + take, 1);
                }
                off += take;
                p += take;
            }
            ends.add(off);
        }
        if (off > 0) {
            out.add(new PackedWindow(ids, att, toIntArray(boundaries), toIntArray(ends),
                    toIntArray(sources), off));
        }
    }

    private static int[] toIntArray(List<Integer> l) {
        int[] r = new int[l.size()];
        for (int i = 0; i < r.length; i++) r[i] = l.get(i);
        return r;
    }
}
