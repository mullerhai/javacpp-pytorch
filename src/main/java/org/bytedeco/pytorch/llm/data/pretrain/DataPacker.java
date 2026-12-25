/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.data.pretrain;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.trl.data.SequencePacker;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.bytedeco.pytorch.global.torch.ScalarType;

/**
 * <b>DataPacker</b>: packing with <b>cross-document attention isolation</b>.
 *
 * <p>{@link SequencePacker} answers "how do I fill a window with several
 * documents?". It does not answer "what does the model <i>see</i> when it
 * reads the second document in that window?" — and that second question is
 * the one that decides whether packing is safe.</p>
 *
 * <h2>The contamination problem</h2>
 *
 * <p>Without isolation, the first tokens of document B in a window are
 * conditioned on the tail of document A. Two things then go wrong:</p>
 * <ul>
 *   <li><b>Attention contamination</b> — the model literally attends to
 *       the previous document's tokens, so it learns a cross-document
 *       dependency that does not exist at inference time. This is a
 *       train/inference mismatch, and it costs real accuracy.</li>
 *   <li><b>Positional contamination</b> — the position ids keep counting
 *       across the boundary, so document B starts at position 900 instead of
 *       0. The model learns that a document's content depends on where it
 *       happened to land in the window.</li>
 * </ul>
 *
 * <h2>The two mitigations</h2>
 *
 * <ol>
 *   <li><b>Position-id reset</b> — the position ids restart at 0 at each
 *       document boundary. This needs a model that accepts an explicit
 *       {@code position_ids} tensor, which the Qwen-family models in this
 *       project do.</li>
 *   <li><b>Block-diagonal attention mask</b> — each document attends only
 *       to itself. This is exact, but a 4D mask is not accepted by every
 *       attention kernel (see {@code CONSTRAINTS.md} P4 — the fused SDPA on
 *       MPS takes a 2D/4D mask but the shapes must match the scores).</li>
 * </ol>
 *
 * <p>This class produces <b>both</b>, plus the {@code cu_seqlens} array
 * that a varlen attention kernel needs, so the caller can choose whichever
 * the target model supports.</p>
 *
 * <h2>Why the mask is built as a block-diagonal additive mask</h2>
 *
 * <p>The mask is produced as a {@code [1, 1, T, T]} <b>additive</b> mask
 * (0 for allowed, {@code -inf} for blocked) rather than a boolean mask,
 * because that is what {@code scaled_dot_product_attention} expects when a
 * mask is supplied, and it composes with the causal mask without a second
 * kernel. The construction is done with native LibTorch ops
 * ({@code tril}, {@code eq}, {@code masked_fill}) — never with a Java loop
 * over the {@code T×T} elements, per {@code CONSTRAINTS.md} R2.</p>
 */
public final class DataPacker {

    /** The isolation strategies. */
    public enum Isolation {
        /** No isolation — the documents see each other. (Debug only.) */
        NONE,
        /** Only the position ids are reset. */
        POSITION_IDS,
        /** Only the block-diagonal attention mask is applied. */
        BLOCK_MASK,
        /** Both — the recommended configuration. */
        BOTH
    }

    /**
     * The packer configuration.
     */
    public static final class Config {
        private int sequenceLength = 2048;
        private long padTokenId = 0L;
        private long eosTokenId = 2L;
        private Isolation isolation = Isolation.BOTH;
        private boolean appendEos = true;
        private String strategy = "bfd";
        private double maskValue = -1.0e9;

        /** The fixed length of the packed windows. */
        public Config sequenceLength(int v) {
            if (v <= 0) throw new IllegalArgumentException("sequence_length must be positive");
            this.sequenceLength = v; return this;
        }
        /** The padding token id. */
        public Config padTokenId(long v) { this.padTokenId = v; return this; }
        /** The end-of-document token id. */
        public Config eosTokenId(long v) { this.eosTokenId = v; return this; }
        /** The isolation strategy. */
        public Config isolation(Isolation v) { this.isolation = v; return this; }
        /** Whether an EOS is appended after each document. */
        public Config appendEos(boolean v) { this.appendEos = v; return this; }
        /** The packing strategy: {@code bfd}, {@code wrapped} or {@code first_fit}. */
        public Config strategy(String v) { this.strategy = v; return this; }
        /**
         * The additive value of the blocked positions.
         *
         * <p>The default is {@code -1e9} rather than {@code -inf}: a
         * {@code -inf} entry produces {@code NaN} when a whole row is
         * masked (which happens for the padding region), whereas a large
         * finite negative simply produces a very small score that the
         * softmax drives to zero.</p>
         */
        public Config maskValue(double v) {
            if (v >= 0) throw new IllegalArgumentException("mask_value must be negative");
            this.maskValue = v; return this;
        }

        public int sequenceLength() { return sequenceLength; }
        public long padTokenId() { return padTokenId; }
        public long eosTokenId() { return eosTokenId; }
        public Isolation isolation() { return isolation; }
        public boolean appendEos() { return appendEos; }
        public String strategy() { return strategy; }
        public double maskValue() { return maskValue; }
    }

    /**
     * One packed window, with the isolation metadata.
     */
    public static final class PackedSequence {
        private final long[] inputIds;
        private final long[] attentionMask;
        private final long[] labels;
        private final long[] positionIds;
        private final long[] documentIds;
        private final int[] sourceDocumentIndices;
        private final int[] cuSeqlens;
        private final int validLength;
        private final int documentCount;

        PackedSequence(long[] inputIds, long[] attentionMask, long[] labels,
                       long[] positionIds, long[] documentIds, int[] sourceDocumentIndices,
                       int[] cuSeqlens, int validLength, int documentCount) {
            this.inputIds = inputIds;
            this.attentionMask = attentionMask;
            this.labels = labels;
            this.positionIds = positionIds;
            this.documentIds = documentIds;
            this.sourceDocumentIndices = sourceDocumentIndices;
            this.cuSeqlens = cuSeqlens;
            this.validLength = validLength;
            this.documentCount = documentCount;
        }

        public long[] inputIds() { return inputIds; }
        /** The 1/0 mask of the real (non-padding) tokens. */
        public long[] attentionMask() { return attentionMask; }
        /** The labels — the input ids shifted, with the padding masked out. */
        public long[] labels() { return labels; }
        /**
         * The position ids, reset at each document boundary.
         *
         * <p>When the isolation is {@link Isolation#NONE} or
         * {@link Isolation#BLOCK_MASK}, the ids count continuously across
         * the window.</p>
         */
        public long[] positionIds() { return positionIds; }
        /**
         * The document index of each token — the token's row in the
         * block-diagonal mask.
         */
        public long[] documentIds() { return documentIds; }
        /**
         * The index of the <b>source</b> document of each packed segment.
         *
         * <p>The bin-packing reorders the documents, so this is the only
         * way to map a packed segment back to the document it came
         * from.</p>
         */
        public int[] sourceDocumentIndices() { return sourceDocumentIndices; }
        /**
         * The cumulative sequence lengths, in the FlashAttention
         * {@code cu_seqlens} convention: {@code [0, l0, l0+l1, ...]}.
         */
        public int[] cuSeqlens() { return cuSeqlens; }
        /** The number of real tokens in the window. */
        public int validLength() { return validLength; }
        /** The number of documents packed into the window. */
        public int documentCount() { return documentCount; }

        @Override
        public String toString() {
            return String.format("PackedSequence{valid=%d, docs=%d}",
                    validLength, documentCount);
        }
    }

    private final Config config;

    public DataPacker() { this(new Config()); }

    public DataPacker(Config config) {
        this.config = config != null ? config : new Config();
    }

    public Config config() { return config; }

    /**
     * Packs the tokenised documents into isolated windows.
     *
     * @param documents the token ids of each document (already tokenised)
     * @return the packed windows
     */
    public List<PackedSequence> pack(List<long[]> documents) {
        return pack(documents, null);
    }

    /**
     * Packs the tokenised documents into isolated windows.
     *
     * @param documents the token ids of each document
     * @param masks     the per-token attention mask of each document, or null
     */
    public List<PackedSequence> pack(List<long[]> documents, List<long[]> masks) {
        List<PackedSequence> out = new ArrayList<>();
        if (documents == null || documents.isEmpty()) return out;

        // ---- 1. the packing itself (the bin packing) ----
        // SequencePacker works on int[] — the vocabulary indices always
        // fit in an int, and the conversion is done here so that the
        // packer's public API stays unchanged.
        SequencePacker packer = new SequencePacker(config.sequenceLength(),
                config.strategy(), (int) config.padTokenId());
        List<SequencePacker.PackedWindow> windows = packer.pack(toInt(documents), toInt(masks));

        // ---- 2. the isolation metadata per window ----
        for (SequencePacker.PackedWindow w : windows) {
            out.add(isolate(w));
        }
        return out;
    }

    /**
     * Packs a list of raw documents, tokenising them on the fly.
     *
     * @param documents the raw texts
     * @param encoder  the tokenizer
     */
    public List<PackedSequence> packText(List<String> documents,
                                          java.util.function.Function<String, long[]> encoder) {
        List<long[]> ids = new ArrayList<>();
        for (String d : documents) {
            long[] t = encoder.apply(d);
            if (t.length == 0) continue;
            if (config.appendEos()) {
                long[] withEos = new long[t.length + 1];
                System.arraycopy(t, 0, withEos, 0, t.length);
                withEos[t.length] = config.eosTokenId();
                ids.add(withEos);
            } else {
                ids.add(t);
            }
        }
        return pack(ids);
    }

    /**
     * Builds the isolation metadata of one window.
     */
    private PackedSequence isolate(SequencePacker.PackedWindow w) {
        int len = config.sequenceLength();
        int[] starts = w.documentBoundaries();
        int[] ends = w.documentEnds();
        int[] sources = w.sourceDocumentIndices();
        int nDocs = starts.length;

        // ---- the position ids ----
        long[] positionIds = new long[len];
        // ---- the document ids ----
        long[] documentIds = new long[len];
        for (int t = 0; t < len; t++) {
            positionIds[t] = t;
            documentIds[t] = -1;
        }
        if (config.isolation() == Isolation.POSITION_IDS
                || config.isolation() == Isolation.BOTH) {
            for (int d = 0; d < nDocs; d++) {
                int s = starts[d], e = ends[d];
                for (int t = s; t < e && t < len; t++) {
                    positionIds[t] = t - s;
                }
            }
        }
        // The document id is always computed — it is the basis of the
        // block-diagonal mask and is useful for the loss masking.
        for (int d = 0; d < nDocs; d++) {
            int s = starts[d], e = ends[d];
            for (int t = s; t < e && t < len; t++) {
                documentIds[t] = d;
            }
        }

        // ---- the cu_seqlens ----
        int[] cu = new int[nDocs + 1];
        cu[0] = 0;
        for (int d = 0; d < nDocs; d++) {
            cu[d + 1] = ends[d];
        }

        // ---- the labels ----
        // The label of a token is the NEXT token (the causal shift), and the
        // last token of each document has no label (its target would be the
        // first token of the next document — a cross-document target that
        // must not be learned).
        long[] labels = new long[len];
        Arrays.fill(labels, -100L);
        int[] src = w.inputIds();
        long[] att = toLong(w.attentionMask());
        for (int d = 0; d < nDocs; d++) {
            int s = starts[d], e = ends[d];
            for (int t = s; t < e - 1 && t < len - 1; t++) {
                labels[t] = src[t + 1];
            }
        }

        return new PackedSequence(toLong(src), att, labels, positionIds, documentIds,
                sources, cu, w.validLength(), nDocs);
    }

    /**
     * Builds the <b>block-diagonal additive attention mask</b> of one
     * window, natively.
     *
     * <p>The result is a {@code [1, 1, T, T]} float tensor: 0 where the
     * attention is allowed and {@code maskValue} where it is blocked.</p>
     *
     * <p>Two blocks are combined:</p>
     * <ul>
     *   <li>the <b>causal</b> mask — token {@code i} may attend only to
     *       {@code j ≤ i};</li>
     *   <li>the <b>block-diagonal</b> mask — token {@code i} may attend only
     *       to the tokens of its own document.</li>
     * </ul>
     *
     * <p>The construction uses only native LibTorch ops
     * ({@code tril}, {@code eq}, {@code masked_fill}), so the {@code T×T}
     * work stays on the device — no Java loop over the elements.</p>
     */
    public Tensor blockDiagonalMask(
            PackedSequence seq, org.bytedeco.pytorch.Device device) {
        return blockDiagonalMask(seq, device, ScalarType.Float);
    }

    /**
     * Builds the block-diagonal additive attention mask of one window.
     */
    public Tensor blockDiagonalMask(
            PackedSequence seq, org.bytedeco.pytorch.Device device,
            ScalarType dtype) {
        int len = config.sequenceLength();
        TensorOptions opts = new TensorOptions(dtype)
                .device(new org.bytedeco.pytorch.DeviceOptional(device));

        // The causal mask: [T, T], 1 where j <= i.
        Tensor causal = torch.ones(new long[]{len, len}, opts).triu(1);
        // The "blocked" indicator: 1 where the causal mask forbids.
        Tensor blocked = causal.gt(new Scalar(0.0)).to(dtype);

        // The cross-document mask: 1 where the document ids differ.
        Tensor docIds = torch.tensor(seq.documentIds(),
                new TensorOptions(ScalarType.Long)
                        .device(new org.bytedeco.pytorch.DeviceOptional(device)));
        Tensor sameDoc = docIds.unsqueeze(1).eq(docIds.unsqueeze(0));
        // A padding token has document id -1; the causal mask already
        // prevents a real token from attending to the padding that follows
        // it, and the padding's own output is discarded by the loss mask.
        Tensor crossDoc = sameDoc.logical_not();

        Tensor forbid = blocked.add(crossDoc.to(dtype)).gt(new Scalar(0.0));

        Tensor mask = torch.zeros(new long[]{len, len}, opts).masked_fill(
                forbid, new Scalar(config.maskValue()));

        // [1, 1, T, T]
        return mask.unsqueeze(0).unsqueeze(0);
    }

    /**
     * Builds the boolean block-diagonal mask (True = allowed).
     *
     * <p>Some attention kernels want a boolean mask rather than an
     * additive one. This variant returns a {@code [1, 1, T, T]} boolean
     * tensor.</p>
     */
    public Tensor blockDiagonalBoolMask(
            PackedSequence seq, org.bytedeco.pytorch.Device device) {
        int len = config.sequenceLength();
        TensorOptions boolOpts = new TensorOptions(ScalarType.Bool)
                .device(new org.bytedeco.pytorch.DeviceOptional(device));
        Tensor docIds = torch.tensor(seq.documentIds(),
                new TensorOptions(ScalarType.Long)
                        .device(new org.bytedeco.pytorch.DeviceOptional(device)));
        Tensor sameDoc = docIds.unsqueeze(1).eq(docIds.unsqueeze(0));
        Tensor causal = torch.ones(new long[]{len, len}, boolOpts).triu(1).logical_not();
        return sameDoc.logical_and(causal).unsqueeze(0).unsqueeze(0);
    }

    /**
     * Converts the packed sequences into the row schema the
     * {@code LanguageModeling} collator expects.
     */
    public List<java.util.Map<String, Object>> toRows(List<PackedSequence> sequences) {
        List<java.util.Map<String, Object>> rows = new ArrayList<>();
        for (PackedSequence s : sequences) {
            java.util.Map<String, Object> m = new java.util.LinkedHashMap<>();
            m.put("input_ids", s.inputIds());
            m.put("attention_mask", s.attentionMask());
            m.put("labels", s.labels());
            m.put("position_ids", s.positionIds());
            rows.add(m);
        }
        return rows;
    }

    // -----------------------------------------------------------------
    // helpers
    // -----------------------------------------------------------------

    private static List<int[]> toInt(List<long[]> src) {
        if (src == null) return null;
        List<int[]> out = new ArrayList<>(src.size());
        for (long[] a : src) {
            int[] b = new int[a.length];
            for (int i = 0; i < a.length; i++) b[i] = (int) a[i];
            out.add(b);
        }
        return out;
    }

    private static long[] toLong(int[] src) {
        long[] out = new long[src.length];
        for (int i = 0; i < src.length; i++) out[i] = src[i];
        return out;
    }
}
