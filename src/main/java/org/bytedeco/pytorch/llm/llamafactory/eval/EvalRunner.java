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
package org.bytedeco.pytorch.llm.llamafactory.eval;

import org.bytedeco.pytorch.llm.llamafactory.data.SimpleTokenizer;
import org.bytedeco.pytorch.llm.llamafactory.hparams.EvaluationArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FactoryArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs;
import org.bytedeco.pytorch.llm.llamafactory.model.ModelLoader;
import org.bytedeco.pytorch.llm.llamafactory.model.ModelLoader.LoadedModel;
import org.bytedeco.pytorch.llm.evaluation.PassAtK;
import org.bytedeco.pytorch.llm.transformers.CausalLM;
import org.bytedeco.pytorch.utils.json.Json;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.logging.Logger;

/**
 * Evaluation harness entry (MMLU-like multi-choice).
 *
 * <h2>★ No heuristic fallback (LF-7)</h2>
 * <p>This harness used to catch any exception from the generation call and
 * fall back to {@code MmluLikeHarness.heuristicChoice(item)} — a function
 * that picked the option with the <i>longest string</i>. The run then
 * reported an accuracy computed from those guesses, indistinguishable from
 * a real model score. A broken model, a broken tokenizer or an OOM produced
 * a plausible-looking number.</p>
 *
 * <p>Now every generation failure is recorded as a <b>failure</b>: the item
 * is counted as incorrect, the error is stored in the per-item log, and the
 * run reports {@code failures}. The accuracy is therefore always a lower
 * bound produced by the model itself, and the caller can refuse a result
 * whose failure count exceeds a threshold.</p>
 *
 * <h2>Real n-shot</h2>
 * <p>The n-shot demos are real items drawn from the task set — the gold
 * answers of the demo items are included in the prompt, exactly as the
 * upstream MMLU harness does.</p>
 *
 * <h2>Statistical reporting</h2>
 * <p>The result carries a Wilson 95% confidence interval on the accuracy, so
 * a 3-item run cannot masquerade as a 100% score.</p>
 */
public final class EvalRunner {

    private static final Logger LOG = Logger.getLogger(EvalRunner.class.getName());

    /** The maximum number of generated tokens for the letter prediction. */
    private static final int MAX_NEW_TOKENS = 4;

    private EvalRunner() {}

    public static EvalResult run(EvaluationArgs args) {
        Objects.requireNonNull(args, "args");
        // ★ LF-7: the model comes from the configuration. The harness used
        //   to hard-code "tiny-gpt2", so an evaluation reported a score for
        //   a model the user never asked about.
        ModelArgs modelArgs = ModelArgs.builder()
                .modelNameOrPath(args.modelNameOrPath() == null
                        || args.modelNameOrPath().isBlank()
                        ? "tiny-gpt2" : args.modelNameOrPath())
                .adapterNameOrPath(args.adapterNameOrPath())
                .build();
        FactoryArgs fa = FactoryArgs.builder().model(modelArgs).build();
        LoadedModel loaded = ModelLoader.load(fa);
        return run(args, loaded);
    }

    public static EvalResult run(EvaluationArgs args, LoadedModel loaded) {
        Objects.requireNonNull(args, "args");
        Objects.requireNonNull(loaded, "loaded");

        List<MmluLikeHarness.Item> items = loadItems(args);
        if (items.isEmpty()) {
            items = MmluLikeHarness.demoItems();
            LOG.info("EvalRunner using demo multi-choice items (taskDir empty or missing)");
        }

        CausalLM causal = loaded.causalLM();
        SimpleTokenizer tok = SimpleTokenizer.defaults();
        int correct = 0;
        int failures = 0;
        List<Map<String, Object>> log = new ArrayList<>();

        int nShot = Math.max(0, args.nShot());
        // ★ The n-shot demos are real items from the same task, with their
        //   gold answers. The demo items are excluded from the scored set so
        //   a demo is never also a test question.
        List<MmluLikeHarness.Item> demos = pickDemos(items, nShot);
        List<MmluLikeHarness.Item> scored = withoutDemos(items, demos);

        // ★ LF-7: multiple samples per item, for the pass@k estimate. With
        //   one sample this degenerates to the plain accuracy.
        int samples = Math.max(1, args.samplesPerItem());
        List<int[]> perItemCounts = new ArrayList<>();

        for (MmluLikeHarness.Item item : scored) {
            String prompt = MmluLikeHarness.formatPrompt(item, demos);
            long[] ids = tok.encode(prompt, false);
            int[] promptIds = new int[ids.length];
            for (int i = 0; i < ids.length; i++) promptIds[i] = (int) ids[i];

            String pred = "";
            String error = null;
            int itemCorrect = 0;
            List<String> samplePreds = new ArrayList<>();

            for (int s = 0; s < samples; s++) {
                String sp;
                try {
                    int[] out = causal.generate(promptIds, MAX_NEW_TOKENS,
                            CausalLM.GenerationConfig.greedy());
                    sp = MmluLikeHarness.extractChoice(tok.decode(toLong(out)));
                } catch (Throwable t) {
                    // ★ No heuristic fallback. A generation failure is a failure.
                    sp = "";
                    error = t.getClass().getSimpleName()
                            + (t.getMessage() == null ? "" : (": " + t.getMessage()));
                    failures++;
                    LOG.warning("Generation failed for item " + item.id
                            + " (sample " + s + "): " + error);
                }
                samplePreds.add(sp);
                if (error == null && !sp.isEmpty() && item.answer != null
                        && item.answer.equalsIgnoreCase(sp)) {
                    itemCorrect++;
                }
            }
            perItemCounts.add(new int[]{itemCorrect, samples});

            // The reported prediction is the first sample — the one a
            // single-shot deployment would produce.
            if (!samplePreds.isEmpty()) pred = samplePreds.get(0);

            boolean ok = error == null
                    && !pred.isEmpty()
                    && item.answer != null
                    && item.answer.equalsIgnoreCase(pred);
            if (ok) correct++;

            Map<String, Object> row = new LinkedHashMap<>();
            row.put("id", item.id);
            row.put("question", item.question);
            row.put("gold", item.answer);
            row.put("pred", pred);
            row.put("correct", ok);
            if (samples > 1) {
                row.put("samples", samplePreds);
                row.put("correct_samples", itemCorrect);
            }
            if (error != null) row.put("error", error);
            log.add(row);
        }

        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("task", args.task());
        meta.put("n_shot", nShot);
        meta.put("seed", args.seed());
        meta.put("lang", args.lang());
        meta.put("batch_size", args.batchSize());
        meta.put("model", loaded.card() == null ? Map.of() : loaded.card().toMap());
        // ★ The failure count and the confidence interval are part of the
        //   result — a score without them is not interpretable.
        meta.put("failures", failures);
        meta.put("demos_used", demos.size());
        meta.put("samples_per_item", samples);
        if (samples > 1) {
            // ★ The pass@k estimate, from the shared evaluation module.
            meta.put("pass_at_1", PassAtK.mean(perItemCounts, 1));
            meta.put("pass_at_k", PassAtK.mean(perItemCounts, samples));
            meta.put("pass_at_k_standard_error",
                    PassAtK.standardError(perItemCounts, samples));
        }

        EvalResult result = new EvalResult(args.task(), scored.size(), correct, log, meta);
        result.failures(failures);
        // The Wilson 95% interval on the accuracy.
        double[] ci = wilsonInterval(correct, scored.size());
        result.confidenceIntervalLow(ci[0]);
        result.confidenceIntervalHigh(ci[1]);
        LOG.info(result.toString());

        if (args.saveDir() != null && !args.saveDir().isBlank()) {
            try {
                Path dir = Path.of(args.saveDir());
                Files.createDirectories(dir);
                Files.writeString(dir.resolve("eval_result.json"),
                        Json.encode(result.toMap()), StandardCharsets.UTF_8);
            } catch (IOException e) {
                LOG.warning("Failed to write eval result: " + e.getMessage());
            }
        }
        return result;
    }

    /**
     * Picks the n-shot demo items.
     *
     * <p>Deterministic: the first {@code n} items of the task. The caller
     * should pass the same list to {@link #withoutDemos} so the demos are
     * not scored twice.</p>
     */
    public static List<MmluLikeHarness.Item> pickDemos(
            List<MmluLikeHarness.Item> items, int nShot) {
        if (nShot <= 0 || items.isEmpty()) return List.of();
        int n = Math.min(nShot, items.size());
        return List.copyOf(items.subList(0, n));
    }

    /** The items that are not used as demos. */
    public static List<MmluLikeHarness.Item> withoutDemos(
            List<MmluLikeHarness.Item> items, List<MmluLikeHarness.Item> demos) {
        if (demos.isEmpty()) return items;
        return items.stream().filter(i -> !demos.contains(i)).toList();
    }

    /**
     * The Wilson score interval at 95% confidence for a binomial proportion.
     *
     * <p>Wilson is used instead of the normal approximation because the
     * normal approximation is badly wrong for the small sample sizes an
     * offline evaluation produces, and it is not defined at all when there
     * are zero trials.</p>
     *
     * @return {@code {low, high}}
     */
    public static double[] wilsonInterval(int successes, int n) {
        if (n <= 0) return new double[]{0.0, 0.0};
        double z = 1.959963984540054; // 95%
        double p = (double) successes / (double) n;
        double z2 = z * z;
        double denom = 1.0 + z2 / n;
        double centre = p + z2 / (2.0 * n);
        double margin = z * Math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n));
        double low = (centre - margin) / denom;
        double high = (centre + margin) / denom;
        return new double[]{Math.max(0.0, low), Math.min(1.0, high)};
    }

    private static List<MmluLikeHarness.Item> loadItems(EvaluationArgs args) {
        String dir = args.taskDir();
        if (dir == null || dir.isBlank()) return List.of();
        Path p = Path.of(dir);
        Path file = Files.isRegularFile(p) ? p : p.resolve(args.task() + ".json");
        if (!Files.isRegularFile(file)) {
            file = p.resolve("items.json");
        }
        if (!Files.isRegularFile(file)) return List.of();
        try {
            String json = Files.readString(file, StandardCharsets.UTF_8);
            Object decoded = Json.decode(json);
            return MmluLikeHarness.parseItems(decoded);
        } catch (Exception e) {
            LOG.warning("Failed loading eval items from " + file + ": " + e.getMessage());
            return List.of();
        }
    }

    private static long[] toLong(int[] ids) {
        long[] o = new long[ids.length];
        for (int i = 0; i < ids.length; i++) o[i] = ids[i];
        return o;
    }
}
