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
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Tests for the preference collator.
 *
 * <p>The critical property under test is that the prompt tokens are
 * <b>identical</b> between the chosen and the rejected sequence. If they are
 * not, the DPO log-ratio no longer cancels the prompt's contribution and the
 * training signal is corrupted — a failure mode that is completely silent in
 * the loss curve.</p>
 */
public final class PreferenceCollatorTest {

    private static int failures = 0;
    private static int checks = 0;

    public static void main(String[] args) {
        System.out.println("=== preference collator ===");

        // A word-level tokenizer with an explicit vocabulary is enough: the
        // test is about the alignment, not about the sub-word merges.
        Map<String, Integer> vocab = new LinkedHashMap<>();
        String[] words = {"[UNK]", "[PAD]", "[CLS]", "[SEP]",
                "what", "is", "two", "plus", "four", "five", "capital", "of",
                "france", "paris", "berlin"};
        for (int i = 0; i < words.length; i++) vocab.put(words[i], i);
        FastTokenizer tok = FastTokenizer.wordPiece(vocab).build();

        List<Map<String, Object>> rows = new ArrayList<>();
        rows.add(row("what is two plus two", "four", "five"));
        rows.add(row("capital of france", "paris", "berlin"));

        // addSpecialTokens = false so the counts are predictable.
        PreferenceCollator collator = new PreferenceCollator(tok, 64, 32, -100L, false);
        Map<String, Tensor> batch = collator.collate(rows);

        check("batch has chosen_input_ids", true, batch.get("chosen_input_ids") != null);
        check("batch has rejected_input_ids", true, batch.get("rejected_input_ids") != null);
        check("batch has chosen_response_mask", true, batch.get("chosen_response_mask") != null);
        check("batch has rejected_response_mask", true, batch.get("rejected_response_mask") != null);

        long[] c = T.toLongArray(batch.get("chosen_input_ids"));
        long[] r = T.toLongArray(batch.get("rejected_input_ids"));
        long[] cm = T.toLongArray(batch.get("chosen_attention_mask"));
        long[] rm = T.toLongArray(batch.get("rejected_attention_mask"));
        long[] cr = T.toLongArray(batch.get("chosen_response_mask"));
        long[] rr = T.toLongArray(batch.get("rejected_response_mask"));

        int rows_ = 2;
        int width = c.length / rows_;
        check("chosen matrix width", 6, width);

        // --- Row 0: "what is two plus two" (5 tokens) + "four" (1 token) ---
        // The chosen and the rejected rows have the same length here, so the
        // prompt occupies the first 5 columns.
        int promptLen = 5;
        boolean same = true;
        for (int i = 0; i < promptLen; i++) {
            if (c[i] != r[i]) same = false;
        }
        check("row0 prompt tokens are identical", true, same);

        // The response tokens must differ.
        check("row0 response tokens differ", true, c[5] != r[5]);

        // The response mask must cover exactly the response tokens.
        check("row0 chosen response mask count", 1, count(cr, 0, width));
        check("row0 rejected response mask count", 1, count(rr, 0, width));

        // The attention mask must cover everything (prompt + response).
        check("row0 chosen attention mask count", 6, count(cm, 0, width));
        check("row0 rejected attention mask count", 6, count(rm, 0, width));

        // The response mask must be a strict subset of the attention mask.
        boolean subset = true;
        for (int i = 0; i < width; i++) {
            if (cr[i] == 1 && cm[i] != 1) subset = false;
        }
        check("row0 response mask ⊆ attention mask", true, subset);

        // --- Row 1: "capital of france" (3 tokens) + "paris" (1 token) ---
        // This row is shorter, so it is padded to the width of row 0.
        // The flat array holds row 0 at [0, width) and row 1 at [width, 2*width).
        int base = width;
        check("row1 attention mask excludes padding", 4, count(cm, base, base + width));
        check("row1 response mask excludes padding", 1, count(cr, base, base + width));
        check("row1 rejected response mask excludes padding", 1, count(rr, base, base + width));

        // The prompt of row 1 must also be identical between chosen/rejected.
        boolean same1 = true;
        for (int i = 0; i < 3; i++) {
            if (c[base + i] != r[base + i]) same1 = false;
        }
        check("row1 prompt tokens are identical", true, same1);

        // --- The prompt must not leak into the response mask ---
        // The first `promptLen` columns of the response mask must be 0.
        boolean noLeak = true;
        for (int i = 0; i < promptLen; i++) {
            if (cr[i] != 0) noLeak = false;
        }
        check("row0 response mask excludes the prompt", true, noLeak);

        // --- A different response length must not change the prompt ---
        List<Map<String, Object>> rows2 = new ArrayList<>();
        rows2.add(row("what is two plus two", "four", "five and six"));
        PreferenceCollator collator2 = new PreferenceCollator(tok, 64, 32, -100L, false);
        Map<String, Tensor> batch2 = collator2.collate(rows2);
        long[] c2 = T.toLongArray(batch2.get("chosen_input_ids"));
        long[] r2 = T.toLongArray(batch2.get("rejected_input_ids"));
        boolean promptStable = true;
        for (int i = 0; i < promptLen; i++) {
            if (c2[i] != r2[i]) promptStable = false;
        }
        check("prompt tokens are stable across response lengths", true, promptStable);

        tok.close();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("PREFERENCE COLLATOR = FAILED");
            System.exit(1);
        }
        System.out.println("PREFERENCE COLLATOR = OK");
    }

    /** Counts the 1s in {@code a[from, to)}. */
    private static int count(long[] a, int from, int to) {
        int n = 0;
        for (int i = from; i < to; i++) if (a[i] == 1) n++;
        return n;
    }

    private static Map<String, Object> row(String prompt, String chosen, String rejected) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("prompt", prompt);
        m.put("chosen", chosen);
        m.put("rejected", rejected);
        return m;
    }

    private static void check(String name, double expected, double actual) {
        checks++;
        double diff = Math.abs(expected - actual);
        boolean ok = diff < 1e-9;
        if (!ok) failures++;
        System.out.printf("  %-44s expected=%12.6f actual=%12.6f %s%n",
                name, expected, actual, ok ? "OK" : "*** FAIL ***");
    }

    private static void check(String name, boolean expected, boolean actual) {
        checks++;
        boolean ok = expected == actual;
        if (!ok) failures++;
        System.out.printf("  %-44s expected=%-12s actual=%-12s %s%n",
                name, expected, actual, ok ? "OK" : "*** FAIL ***");
    }
}
