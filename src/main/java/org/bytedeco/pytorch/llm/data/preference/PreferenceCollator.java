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
package org.bytedeco.pytorch.llm.data.preference;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * The collator for preference datasets (HF TRL {@code DPOTrainer} path).
 *
 * <p>It produces the four tensors the DPO trainer needs:</p>
 * <pre>
 *   chosen_input_ids        [B, T_c]    prompt + chosen response
 *   chosen_attention_mask   [B, T_c]    1 for real tokens, 0 for padding
 *   rejected_input_ids      [B, T_r]    prompt + rejected response
 *   rejected_attention_mask [B, T_r]
 * </pre>
 *
 * <p><b>Why the response mask matters.</b> The prompt is identical for the
 * chosen and the rejected sequences, so its log-probability cancels in the
 * DPO log-ratio — <i>provided</i> it is included in both. But when the
 * trainer computes length-normalised log-probs, the prompt contributes to
 * the denominator and dilutes the margin. The collator therefore also emits
 * the <b>response masks</b>, which let the trainer restrict the loss to the
 * response tokens only:</p>
 * <pre>
 *   chosen_response_mask    [B, T_c]    1 on the response tokens, 0 on the prompt
 *   rejected_response_mask  [B, T_r]
 * </pre>
 *
 * <p>Getting this wrong is a classic source of silent length bias: a prompt
 * of 200 tokens and a response of 20 tokens would have its DPO margin
 * multiplied by a factor of ~0.09.</p>
 */
public final class PreferenceCollator implements org.bytedeco.pytorch.llm.trl.data.TrlDataCollator {

    /** The default ignore index for masked labels. */
    public static final long DEFAULT_IGNORE_INDEX = -100L;

    private final FastTokenizer tokenizer;
    private final int maxLength;
    private final int maxPromptLength;
    private final long ignoreIndex;
    private final boolean addSpecialTokens;

    public PreferenceCollator(FastTokenizer tokenizer, int maxLength) {
        this(tokenizer, maxLength, -1, DEFAULT_IGNORE_INDEX, true);
    }

    /**
     * @param tokenizer         the tokenizer
     * @param maxLength         the maximum total length (prompt + response);
     *                         a value ≤ 0 means "no limit"
     * @param maxPromptLength   the maximum prompt length; a value ≤ 0 means
     *                         "no separate limit" (the prompt is only bounded
     *                         by {@code maxLength})
     * @param ignoreIndex       the sentinel written into the label tensors
     * @param addSpecialTokens  whether to add BOS/EOS
     */
    public PreferenceCollator(FastTokenizer tokenizer, int maxLength,
                              int maxPromptLength, long ignoreIndex,
                              boolean addSpecialTokens) {
        this.tokenizer = Objects.requireNonNull(tokenizer, "tokenizer");
        this.maxLength = maxLength;
        this.maxPromptLength = maxPromptLength;
        this.ignoreIndex = ignoreIndex;
        this.addSpecialTokens = addSpecialTokens;
    }

    @Override
    public Map<String, Tensor> collate(List<Map<String, Object>> features) {
        Objects.requireNonNull(features, "features");
        if (features.isEmpty()) throw new IllegalArgumentException("empty batch");

        List<int[]> chosenIds = new ArrayList<>();
        List<int[]> chosenMask = new ArrayList<>();
        List<int[]> chosenRespMask = new ArrayList<>();
        List<int[]> rejectedIds = new ArrayList<>();
        List<int[]> rejectedMask = new ArrayList<>();
        List<int[]> rejectedRespMask = new ArrayList<>();

        for (Map<String, Object> row : features) {
            Pair c = encodePair(row, "chosen");
            Pair r = encodePair(row, "rejected");
            chosenIds.add(c.ids);
            chosenMask.add(c.attentionMask);
            chosenRespMask.add(c.responseMask);
            rejectedIds.add(r.ids);
            rejectedMask.add(r.attentionMask);
            rejectedRespMask.add(r.responseMask);
        }

        int padId = tokenizer.padTokenId();
        long[][] cIds = pad(chosenIds, padId);
        long[][] cMask = pad(chosenMask, 0);
        long[][] cResp = pad(chosenRespMask, 0);
        long[][] rIds = pad(rejectedIds, padId);
        long[][] rMask = pad(rejectedMask, 0);
        long[][] rResp = pad(rejectedRespMask, 0);

        Map<String, Tensor> batch = new LinkedHashMap<>();
        batch.put("chosen_input_ids", tensor(cIds));
        batch.put("chosen_attention_mask", tensor(cMask));
        batch.put("chosen_response_mask", tensor(cResp));
        batch.put("rejected_input_ids", tensor(rIds));
        batch.put("rejected_attention_mask", tensor(rMask));
        batch.put("rejected_response_mask", tensor(rResp));
        return batch;
    }

    // =====================================================================
    // Encoding
    // =====================================================================

    /** One encoded prompt+response sequence. */
    private static final class Pair {
        final int[] ids;
        final int[] attentionMask;
        final int[] responseMask;

        Pair(int[] ids, int[] attentionMask, int[] responseMask) {
            this.ids = ids;
            this.attentionMask = attentionMask;
            this.responseMask = responseMask;
        }
    }

    /**
     * Encodes {@code prompt + response}.
     *
     * <p>The prompt and the response are tokenised <b>separately</b> and then
     * concatenated. Tokenising the concatenation instead would let the BPE
     * merge across the boundary, which changes the token count of the prompt
     * depending on what follows it — and would make the prompt tokens of the
     * chosen and the rejected sequences differ even though the prompt text is
     * identical. That would silently break the DPO log-ratio.</p>
     */
    private Pair encodePair(Map<String, Object> row, String responseKey) {
        String prompt = str(row.get("prompt"));
        String response = str(row.get(responseKey));

        int[] promptIds = prompt.isEmpty()
                ? new int[0]
                : tokenizer.encode(prompt, addSpecialTokens).ids();
        int[] respIds = response.isEmpty()
                ? new int[0]
                : tokenizer.encode(response, false).ids();

        // Truncate the prompt from the LEFT when it is too long: the response
        // carries the signal, and dropping its tail would be catastrophic.
        int budget = maxLength > 0 ? maxLength : Integer.MAX_VALUE;
        if (maxPromptLength > 0 && promptIds.length > maxPromptLength) {
            promptIds = Arrays.copyOfRange(promptIds, promptIds.length - maxPromptLength,
                    promptIds.length);
        }
        int promptBudget = budget - respIds.length;
        if (promptBudget < 0) {
            // The response alone exceeds the budget — truncate the response.
            respIds = Arrays.copyOfRange(respIds, 0, Math.max(0, budget));
            promptBudget = 0;
        }
        if (promptIds.length > promptBudget) {
            promptIds = Arrays.copyOfRange(promptIds, promptIds.length - promptBudget,
                    promptIds.length);
        }

        int total = promptIds.length + respIds.length;
        int[] ids = new int[total];
        int[] attention = new int[total];
        int[] respMask = new int[total];
        System.arraycopy(promptIds, 0, ids, 0, promptIds.length);
        Arrays.fill(attention, 0, promptIds.length, 1);
        System.arraycopy(respIds, 0, ids, promptIds.length, respIds.length);
        Arrays.fill(attention, promptIds.length, total, 1);
        // The response mask covers ONLY the response tokens.
        Arrays.fill(respMask, promptIds.length, total, 1);
        return new Pair(ids, attention, respMask);
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    /** Pads the rows to the widest one and returns the {@code [B, max]} matrix. */
    private static long[][] pad(List<int[]> rows, int padValue) {
        int max = 0;
        for (int[] r : rows) max = Math.max(max, r.length);
        long[][] out = new long[rows.size()][max];
        for (int i = 0; i < rows.size(); i++) {
            int[] r = rows.get(i);
            for (int j = 0; j < r.length; j++) out[i][j] = r[j];
            for (int j = r.length; j < max; j++) out[i][j] = padValue;
        }
        return out;
    }

    private static String str(Object o) {
        if (o == null) return "";
        if (o instanceof String s) return s;
        return String.valueOf(o);
    }
}
