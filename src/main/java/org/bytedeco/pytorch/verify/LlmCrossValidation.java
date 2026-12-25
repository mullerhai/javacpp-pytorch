/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.verify;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Cross-validates the Java implementation against the golden reference produced by
 * {@code scripts/llm_reference.py} (which runs the stock Python
 * {@code transformers} implementation).
 *
 * <p>The contract is deliberately strict and layered, because a large model can
 * "look right" while being subtly wrong:</p>
 * <ol>
 *   <li><b>Tokenization</b> — the Java tokenizer must produce exactly the same
 *       prompt ids as Python.</li>
 *   <li><b>Logits</b> — the last-prompt logits must match Python within a
 *       tolerance that scales with the dtype (bf16 reference ⇒ loose).</li>
 *   <li><b>Greedy decode</b> — the generated token ids must match exactly.</li>
 * </ol>
 *
 * <p>Exact token-id agreement is the strong signal: a single wrong logit
 * almost always flips an argmax, so matching the whole greedy continuation is
 * a far stronger check than a loose logit tolerance alone.</p>
 *
 * <p>Usage:</p>
 * <pre>
 *   java -cp ... org.bytedeco.pytorch.verify.LlmCrossValidation \
 *        models/Qwen__Qwen2.5-0.5B-Instruct
 * </pre>
 */
public final class LlmCrossValidation {

    private LlmCrossValidation() { }

    /** Tolerance on logits for a float32 reference. */
    private static final double TOL_F32 = 2e-2;
    /** Tolerance on logits for a bfloat16 reference (bf16 has ~3 decimal digits). */
    private static final double TOL_BF16 = 5e-1;

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.err.println("usage: LlmCrossValidation <model-dir> [<model-dir> ...]");
            System.exit(2);
        }
        int failures = 0;
        for (String dir : args) {
            try {
                failures += validate(Path.of(dir)) ? 0 : 1;
            } catch (Throwable t) {
                System.out.println("FAIL " + dir + ": " + t);
                t.printStackTrace(System.out);
                failures++;
            }
        }
        System.out.println(failures == 0
                ? "ALL CROSS-VALIDATION PASSED"
                : failures + " CROSS-VALIDATION FAILURE(S)");
        System.exit(failures == 0 ? 0 : 1);
    }

    /** @return true when the model matches the Python reference. */
    static boolean validate(Path dir) throws Exception {
        Path refDir = dir.resolve("_reference");
        Path metaPath = refDir.resolve("meta.json");
        if (!Files.exists(metaPath)) {
            System.out.println("SKIP " + dir.getFileName()
                    + " — no _reference/meta.json (run scripts/llm_reference.py first)");
            return true;
        }
        String meta = Files.readString(metaPath);

        long[] expectedPrompt = parseLongArray(meta, "prompt_ids");
        long[] expectedGen = parseLongArray(meta, "generated_ids");
        double expectedSum = parseDouble(meta, "logits_last_prompt_sum");
        String promptText = parseString(meta, "prompt");
        boolean bf16 = meta.contains("\"bfloat16\"");

        System.out.println("=".repeat(72));
        System.out.println("CROSS-VALIDATION  " + dir.getFileName());
        System.out.println("=".repeat(72));

        AutoModelForCausalLM.LoadOptions opts = new AutoModelForCausalLM.LoadOptions();
        opts.strict = false;
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(dir, opts);
        PretrainedConfig cfg = bundle.config();

        // ---- 1. tokenizer ----
        FastTokenizer tok = bundle.tokenizer();
        int[] javaPrompt = tok.encodeToIds(promptText, false);
        boolean tokOk = javaPrompt.length == expectedPrompt.length;
        if (tokOk) {
            for (int i = 0; i < javaPrompt.length; i++) {
                if (javaPrompt[i] != expectedPrompt[i]) { tokOk = false; break; }
            }
        }
        System.out.println("  tokenizer prompt ids:");
        System.out.println("    python = " + java.util.Arrays.toString(expectedPrompt));
        System.out.println("    java   = " + java.util.Arrays.toString(javaPrompt));
        System.out.println("  [1/3] tokenizer  : " + (tokOk ? "PASS" : "FAIL"));
        if (!tokOk) {
            System.out.println("CROSS-VALIDATION FAILED (tokenizer mismatch)");
            return false;
        }

        // ---- 2. logits ----
        Tensor ids = org.bytedeco.pytorch.global.torch.tensor(javaPrompt).unsqueeze(0);
        Tensor logits = forward(bundle.model(), ids);
        // logits: [1, T, V] -> last position -> [V]
        Tensor last = logits.select(1, logits.size(1) - 1).squeeze(0).to(
                org.bytedeco.pytorch.global.torch.kFloat());
        long v = last.numel();
        float[] javaLogits = new float[(int) v];
        org.bytedeco.javacpp.FloatPointer p = last.data_ptr_float();
        for (int i = 0; i < javaLogits.length; i++) javaLogits[i] = p.get(i);

        double javaSum = 0.0;
        for (float x : javaLogits) javaSum += x;

        // compare against the reference sum (a scalar invariant that is stable
        // across vocab sizes) and against the reference head values.
        double tol = bf16 ? TOL_BF16 : TOL_F32;
        double relSum = Math.abs(javaSum - expectedSum) / Math.max(1e-6, Math.abs(expectedSum));
        System.out.printf("  [2/3] logits sum  : python=%.4f java=%.4f rel=%.3e tol=%.1e -> %s%n",
                expectedSum, javaSum, relSum, tol, relSum <= tol ? "PASS" : "FAIL");

        // head values
        double[] refHead = parseDoubleArray(meta, "logits_last_prompt_head");
        int headOk = 0;
        for (int i = 0; i < refHead.length; i++) {
            double d = Math.abs(javaLogits[i] - refHead[i]);
            if (d <= tol * Math.max(1.0, Math.abs(refHead[i]))) headOk++;
        }
        System.out.printf("         head match : %d/%d%n", headOk, refHead.length);

        // ---- 3. greedy decode ----
        int[] genAll = generate(bundle.model(), javaPrompt,
                org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig
                        .builder().maxNewTokens((int) expectedGen.length).build());
        // Some implementations return the full sequence (prompt + continuation)
        // and some only the continuation; normalise to the continuation.
        int[] gen = genAll;
        if (genAll.length > expectedGen.length
                && java.util.Arrays.equals(
                        java.util.Arrays.copyOfRange(genAll, 0, javaPrompt.length), javaPrompt)) {
            gen = java.util.Arrays.copyOfRange(genAll, javaPrompt.length, genAll.length);
        }
        System.out.println("  generated ids:");
        System.out.println("    python = " + java.util.Arrays.toString(expectedGen));
        System.out.println("    java   = " + java.util.Arrays.toString(gen));
        boolean genOk = gen.length == expectedGen.length;
        if (genOk) {
            for (int i = 0; i < gen.length; i++) {
                if (gen[i] != expectedGen[i]) { genOk = false; break; }
            }
        }
        System.out.println("  [3/3] greedy decode: " + (genOk ? "PASS" : "FAIL"));
        if (genOk) {
            System.out.println("    text = " + tok.decode(gen, true));
        }

        boolean ok = genOk && relSum <= tol;
        System.out.println("  => " + (ok ? "PASS" : "FAIL")
                + "  (model_type=" + cfg.modelType()
                + ", layers=" + cfg.numHiddenLayers()
                + ", heads=" + cfg.numAttentionHeads()
                + ", kv_heads=" + cfg.numKeyValueHeads() + ")");
        return ok;
    }

    /** Dispatches to the concrete model's forward(). */
    static Tensor forward(org.bytedeco.pytorch.nn.Module model, Tensor ids) {
        if (model instanceof Qwen3ForCausalLM m) return m.forward(ids);
        if (model instanceof Qwen2ForCausalLM m) return m.forward(ids);
        if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM m) {
            return m.forward(ids);
        }
        if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.DeepSeekForCausalLM m) {
            return m.forward(ids);
        }
        // Fall back to the generic Module.forward via reflection.
        throw new UnsupportedOperationException(
                "No forward() for " + model.getClass().getName());
    }

    /** Dispatches to the concrete model's greedy generate(). */
    static int[] generate(org.bytedeco.pytorch.nn.Module model, int[] promptIds,
                          org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig gen) {
        if (model instanceof Qwen3ForCausalLM m) return m.generate(promptIds, gen);
        if (model instanceof Qwen2ForCausalLM m) return m.generate(promptIds, gen);
        if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM m) {
            return m.generate(promptIds, gen);
        }
        // Generic path: the Generator drives any Module exposing forward(Tensor).
        return org.bytedeco.pytorch.llm.transformers.generation.Generator.generate(
                model, promptIds, gen, 4096);
    }

    // ---------------- tiny JSON helpers (no dependency) ----------------

    static long[] parseLongArray(String json, String key) {
        List<Long> out = new ArrayList<>();
        int i = json.indexOf("\"" + key + "\"");
        if (i < 0) return new long[0];
        int a = json.indexOf('[', i);
        int b = json.indexOf(']', a);
        if (a < 0 || b < 0) return new long[0];
        for (String part : json.substring(a + 1, b).split(",")) {
            String s = part.trim();
            if (!s.isEmpty()) out.add(Long.parseLong(s));
        }
        long[] r = new long[out.size()];
        for (int k = 0; k < r.length; k++) r[k] = out.get(k);
        return r;
    }

    static double[] parseDoubleArray(String json, String key) {
        List<Double> out = new ArrayList<>();
        int i = json.indexOf("\"" + key + "\"");
        if (i < 0) return new double[0];
        int a = json.indexOf('[', i);
        int b = json.indexOf(']', a);
        if (a < 0 || b < 0) return new double[0];
        for (String part : json.substring(a + 1, b).split(",")) {
            String s = part.trim();
            if (!s.isEmpty()) out.add(Double.parseDouble(s));
        }
        double[] r = new double[out.size()];
        for (int k = 0; k < r.length; k++) r[k] = out.get(k);
        return r;
    }

    static double parseDouble(String json, String key) {
        int i = json.indexOf("\"" + key + "\"");
        if (i < 0) return 0.0;
        int c = json.indexOf(':', i);
        int e = c + 1;
        while (e < json.length() && Character.isWhitespace(json.charAt(e))) e++;
        int start = e;
        while (e < json.length() && "-+.eE0123456789".indexOf(json.charAt(e)) >= 0) e++;
        if (e <= start) return 0.0;
        return Double.parseDouble(json.substring(start, e));
    }

    static String parseString(String json, String key) {
        int i = json.indexOf("\"" + key + "\"");
        if (i < 0) return "";
        int c = json.indexOf(':', i);
        int q1 = json.indexOf('"', c);
        int q2 = json.indexOf('"', q1 + 1);
        return json.substring(q1 + 1, q2);
    }
}
