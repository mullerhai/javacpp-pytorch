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
package org.bytedeco.pytorch.llm.llamafactory.data;

import org.bytedeco.pytorch.llm.llamafactory.data.template.Template;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * ★ The segment-aware text encoder.
 *
 * <h2>Why the segments exist</h2>
 * <p>A multi-turn conversation is not a prompt and a response: it is a
 * sequence of alternating turns, and <b>which</b> of them contribute to the
 * loss is a training decision (the upstream {@code mask_history} flag).</p>
 *
 * <p>The old encoder produced a single {@code prompt_len} and masked
 * everything before it. That is only correct for a single-turn sample, and
 * it silently trained the wrong objective for a multi-turn one:</p>
 * <ul>
 *   <li>with {@code mask_history: false} (the upstream default) every
 *       assistant turn should be supervised — the old encoder masked the
 *       intermediate ones;</li>
 *   <li>with {@code mask_history: true} only the last assistant turn
 *       should be supervised — which the old encoder did, by accident.</li>
 * </ul>
 *
 * <h2>How it works</h2>
 * <pre>
 *   conversation
 *        │  Template.encodeSegments(messages, system, maskHistory)
 *        ▼
 *   [ (system, unsup) (user, unsup) (assistant, SUP) (user, unsup) (assistant, SUP) ]
 *        │  each segment tokenised separately
 *        ▼
 *   input_ids  = concat(all segment ids)
 *   labels     = concat(supervised ? ids : IGNORE)
 * </pre>
 *
 * <h2>★ Why the segments are tokenised separately</h2>
 * <p>Tokenising the whole conversation as one string and then trying to
 * locate the assistant spans is <b>not</b> equivalent: a BPE tokenizer's
 * segmentation depends on the surrounding text, so the token count of a
 * turn can differ depending on whether it is tokenised alone or inside the
 * full conversation. Tokenising each turn on its own and concatenating the
 * ids is what the upstream {@code DataCollatorForChatAssistant} does, and
 * it is the only way the mask boundaries line up with the tokens.</p>
 */
public final class SegmentTextEncoder implements DatasetBuilder.TextEncoder {

    /** The ignore index — the positions that carry no loss. */
    public static final long IGNORE = -100L;

    private final FastTokenizer tokenizer;
    private final long eosTokenId;
    private final long padTokenId;
    /**
     * ★ Whether the template appends the end-of-turn token itself.
     *
     * <p>Upstream LLaMA-Factory distinguishes two families:</p>
     * <ul>
     *   <li>{@code efficient_eos: true} — the rendered text does <b>not</b>
     *       carry the end-of-turn token, so the processor appends it. The
     *       {@code qwen}, {@code llama3} and {@code glm4} templates are in
     *       this family.</li>
     *   <li>{@code replace_eos: true} — the checkpoint's own eos token was
     *       <b>replaced</b> by the template's stop word, so the rendered
     *       text already ends with it. Appending another one would teach
     *       the model to emit two end-of-turn tokens. The {@code qwen2_vl}
     *       template is in this family.</li>
     * </ul>
     */
    private final boolean efficientEos;

    /**
     * Creates the encoder.
     *
     * @param tokenizer  the real tokenizer
     * @param eosTokenId the end-of-sequence token id
     * @param padTokenId the padding token id
     */
    public SegmentTextEncoder(FastTokenizer tokenizer, long eosTokenId, long padTokenId) {
        this(tokenizer, eosTokenId, padTokenId, false);
    }

    /**
     * Creates the encoder.
     *
     * @param tokenizer    the real tokenizer
     * @param eosTokenId   the end-of-sequence token id
     * @param padTokenId   the padding token id
     * @param efficientEos whether the template appends the eos token itself
     */
    public SegmentTextEncoder(FastTokenizer tokenizer, long eosTokenId, long padTokenId,
                              boolean efficientEos) {
        this.tokenizer = tokenizer;
        this.eosTokenId = eosTokenId;
        this.padTokenId = padTokenId;
        this.efficientEos = efficientEos;
    }

    /**
     * Creates the encoder from a model directory.
     *
     * @param modelDir the checkpoint directory
     * @throws java.io.IOException when the tokenizer cannot be loaded
     */
    public static SegmentTextEncoder fromModelDir(java.nio.file.Path modelDir)
            throws java.io.IOException {
        return fromModelDir(modelDir, null);
    }

    /**
     * Creates the encoder from a model directory.
     *
     * @param modelDir the checkpoint directory
     * @param template the template whose eos convention applies; when
     *                 {@code null}, the eos token is appended
     * @throws java.io.IOException when the tokenizer cannot be loaded
     */
    public static SegmentTextEncoder fromModelDir(java.nio.file.Path modelDir,
                                                  Template template)
            throws java.io.IOException {
        FastTokenizer tok = org.bytedeco.pytorch.llm.tokenizers.DirectoryTokenizerLoader.load(modelDir);
        long eos = 1L;
        long pad = 0L;
        try {
            int e = tok.tokenToId("<|im_end|>");
            if (e < 0) e = tok.tokenToId("<|endoftext|>");
            if (e < 0) e = tok.tokenToId("</s>");
            if (e >= 0) eos = e;
        } catch (Throwable ignored) {
            // fall back to the default
        }
        try {
            int p = tok.tokenToId("<|endoftext|>");
            if (p < 0) p = tok.tokenToId("<|pad|>");
            if (p >= 0) pad = p;
        } catch (Throwable ignored) {
            // fall back to the default
        }
        boolean efficient = template != null && template.efficientEos();
        return new SegmentTextEncoder(tok, eos, pad, efficient);
    }

    /** The tokenizer. */
    public FastTokenizer tokenizer() { return tokenizer; }

    // =====================================================================
    //  The segment encoding
    // =====================================================================

    @Override
    public Map<String, Object> encodeSegments(List<Template.Segment> segments, int cutoff) {
        // Upstream LLaMA-Factory (processor/supervised.py) truncates per turn
        // with infer_seqlen(source, target, remaining): the prompt/source is
        // shortened first (keep its start), the supervised target is kept
        // whenever it fits. Right-truncating the concatenated sequence (the
        // old behaviour) drops the supervised response entirely whenever the
        // prompt alone exceeds cutoff_len (LF03: 34-token prompt, cutoff 24
        // -> all labels -100 -> NaN loss -> reported 0.0).
        java.util.List<int[]> turnSources = new java.util.ArrayList<>();
        java.util.List<int[]> turnTargets = new java.util.ArrayList<>();
        java.util.List<Integer> cur = new java.util.ArrayList<>();
        for (Template.Segment seg : segments) {
            if (seg == null || seg.isEmpty()) continue;
            int[] segIds = encodeIds(seg.text());
            if (seg.supervised()) {
                turnSources.add(cur.stream().mapToInt(x -> x).toArray());
                turnTargets.add(segIds);
                cur = new java.util.ArrayList<>();
            } else {
                for (int id : segIds) cur.add(id);
            }
        }
        // Trailing unsupervised text (no supervised turn) is prompt-only.
        java.util.List<Integer> trailing = cur;

        java.util.List<Integer> ids = new java.util.ArrayList<>();
        java.util.List<Long> labels = new java.util.ArrayList<>();
        int total = efficientEos && eosTokenId > 0 ? 1 : 0; // final eos slot
        for (int t = 0; t < turnSources.size(); t++) {
            int[] src = turnSources.get(t);
            int[] tgt = turnTargets.get(t);
            int srcLen = src.length, tgtLen = tgt.length;
            if (cutoff > 0) {
                if (total >= cutoff) break;
                int[] st = inferSeqlen(srcLen, tgtLen, cutoff - total);
                srcLen = st[0]; tgtLen = st[1];
            }
            total += srcLen + tgtLen;
            for (int k = 0; k < srcLen; k++) { ids.add(src[k]); labels.add(IGNORE); }
            for (int k = 0; k < tgtLen; k++) { ids.add(tgt[k]); labels.add((long) tgt[k]); }
        }
        if (turnSources.isEmpty() && !trailing.isEmpty()) {
            int keep = cutoff > 0 ? Math.min(trailing.size(), Math.max(0, cutoff - total)) : trailing.size();
            for (int k = 0; k < keep; k++) { ids.add(trailing.get(k)); labels.add(IGNORE); }
        }

        // Upstream appends the end-of-turn token only when the template
        // declares efficient_eos; the token is supervised.
        if (efficientEos && eosTokenId > 0) {
            ids.add((int) eosTokenId);
            labels.add(eosTokenId);
        }

        int keep = ids.size();
        long[] inputIds = new long[keep];
        long[] labelArr = new long[keep];
        long[] attn = new long[keep];
        for (int i = 0; i < keep; i++) {
            inputIds[i] = ids.get(i);
            labelArr[i] = labels.get(i);
            attn[i] = 1L;
        }

        Map<String, Object> feat = new LinkedHashMap<>();
        feat.put("input_ids", inputIds);
        feat.put("labels", labelArr);
        feat.put("attention_mask", attn);
        feat.put("supervised_len", countSupervised(labelArr));
        feat.put("total_len", keep);
        return feat;
    }

    /** Upstream infer_seqlen (processor_utils.py): source/target lengths after cutoff truncation. */
    public static int[] inferSeqlen(int sourceLen, int targetLen, int cutoffLen) {
        int maxTarget;
        if (targetLen * 2 < cutoffLen) {
            maxTarget = cutoffLen;
        } else if (sourceLen * 2 < cutoffLen) {
            maxTarget = cutoffLen - sourceLen;
        } else {
            maxTarget = (int) (cutoffLen * (targetLen / (double) Math.max(1, sourceLen + targetLen)));
        }
        int newTarget = Math.min(maxTarget, targetLen);
        int maxSource = Math.max(cutoffLen - newTarget, 0);
        return new int[]{Math.min(maxSource, sourceLen), newTarget};
    }

    /** The number of non-ignored label positions. */
    public static int countSupervised(long[] labels) {
        if (labels == null) return 0;
        int n = 0;
        for (long l : labels) {
            if (l != IGNORE) n++;
        }
        return n;
    }

    @Override
    public Map<String, Object> encodeSupervised(String prompt, String response, int cutoff) {
        List<Template.Segment> segs = new ArrayList<>(2);
        if (prompt != null && !prompt.isEmpty()) {
            segs.add(new Template.Segment(prompt, false));
        }
        if (response != null && !response.isEmpty()) {
            segs.add(new Template.Segment(response, true));
        }
        return encodeSegments(segs, cutoff);
    }

    /**
     * Upstream UnsupervisedDatasetProcessor: encode_oneturn returns
     * (prompt_ids, response_ids) as separate lists; infer_seqlen truncates
     * each independently. input_ids excludes the response entirely.
     */
    @Override
    public Map<String, Object> encodeUnsupervised(String prompt, String response, int cutoff) {
        int[] promptIds = encodeIds(prompt == null ? "" : prompt);
        int[] responseIds = encodeIds(response == null ? "" : response);
        int srcLen = promptIds.length, tgtLen = responseIds.length;
        if (cutoff > 0 && srcLen + tgtLen > cutoff) {
            int[] st = inferSeqlen(srcLen, tgtLen, cutoff);
            srcLen = st[0]; tgtLen = st[1];
        }
        long[] inputIds = new long[srcLen];
        long[] labels = new long[tgtLen];
        long[] attn = new long[srcLen];
        for (int i = 0; i < srcLen; i++) { inputIds[i] = promptIds[i]; attn[i] = 1L; }
        for (int i = 0; i < tgtLen; i++) labels[i] = responseIds[i];
        Map<String, Object> feat = new LinkedHashMap<>();
        feat.put("input_ids", inputIds);
        feat.put("labels", labels);
        feat.put("attention_mask", attn);
        feat.put("supervised_len", tgtLen);
        feat.put("total_len", srcLen);
        return feat;
    }

    @Override
    public Map<String, Object> encodePretrain(String text, int cutoff) {
        List<Template.Segment> segs = new ArrayList<>(1);
        segs.add(new Template.Segment(text == null ? "" : text, true));
        return encodeSegments(segs, cutoff);
    }

    @Override
    public Map<String, Object> encodePairwise(
            String prompt, String chosen, String rejected, int cutoff) {
        Map<String, Object> c = encodeSupervised(prompt, chosen, cutoff);
        Map<String, Object> r = encodeSupervised(prompt, rejected, cutoff);
        Map<String, Object> feat = new LinkedHashMap<>();
        feat.put("chosen_input_ids", c.get("input_ids"));
        feat.put("chosen_labels", c.get("labels"));
        feat.put("chosen_attention_mask", c.get("attention_mask"));
        feat.put("rejected_input_ids", r.get("input_ids"));
        feat.put("rejected_labels", r.get("labels"));
        feat.put("rejected_attention_mask", r.get("attention_mask"));
        return feat;
    }

    /** Tokenises a segment without the special tokens. */
    private int[] encodeIds(String text) {
        if (text == null || text.isEmpty()) return new int[0];
        try {
            int[] ids = tokenizer.encode(text, false).ids();
            return ids == null ? new int[0] : ids;
        } catch (Throwable t) {
            throw new IllegalStateException("Failed to tokenize: " + t.getMessage(), t);
        }
    }
}
