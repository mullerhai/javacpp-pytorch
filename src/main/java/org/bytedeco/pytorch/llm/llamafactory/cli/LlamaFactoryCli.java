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
package org.bytedeco.pytorch.llm.llamafactory.cli;

import org.bytedeco.pytorch.llm.llamafactory.data.DatasetSource;
import org.bytedeco.pytorch.llm.llamafactory.hparams.EvaluationArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.ExportArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FactoryArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.InferArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.ModelPathResolver;
import org.bytedeco.pytorch.llm.llamafactory.hparams.UnsupportedFeatureException;
import org.bytedeco.pytorch.utils.yaml.Yaml;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * ★ The LLaMA-Factory command-line interface.
 *
 * <h2>Subcommands (1:1 with upstream {@code llamafactory-cli})</h2>
 * <pre>
 *   train    &lt;config.yaml&gt;   train a model (sft / pt / dpo / rm / kto / ppo / grpo)
 *   chat     &lt;config.yaml&gt;   interactive chat
 *   api      &lt;config.yaml&gt;   OpenAI-compatible HTTP server
 *   export   &lt;config.yaml&gt;   merge / export a model
 *   eval     &lt;config.yaml&gt;   MMLU-style evaluation
 *   webui    &lt;config.yaml&gt;   embedded training dashboard
 *   env                     show the resolved environment / model inventory
 *   version                 print the factory version
 * </pre>
 *
 * <h2>★ Why the CLI parses the YAML itself</h2>
 * <p>Upstream's CLI is a thin wrapper over the argument dataclasses. This
 * port keeps that property, but adds three things upstream does not have:</p>
 * <ul>
 *   <li><b>Environment expansion with a hard failure.</b> A config that
 *       still holds {@code ${MODEL_PATH}} after the expansion stops the run
 *       with a message naming the missing variables. Upstream silently
 *       passes the literal string to the model loader, and the failure
 *       surfaces three layers deeper as a confusing "model not found".</li>
 *   <li><b>Canonical model paths.</b> Every {@code model_name_or_path},
 *       {@code adapter_name_or_path}, {@code ref_model} and
 *       {@code reward_model} is resolved through
 *       {@link ModelPathResolver}, so {@code Qwen/Qwen2.5-VL-3B-Instruct}
 *       and the local directory {@code tools/models/Qwen__Qwen2.5-VL-3B-Instruct}
 *       refer to the same thing.</li>
 *   <li><b>CLI overrides.</b> Any {@code --key value} pair overrides the
 *       YAML, which is how upstream's {@code --model_name_or_path …} flags
 *       work — and it means a config file never has to be edited to change
 *       one hyper-parameter.</li>
 * </ul>
 *
 * <h2>Usage</h2>
 * <pre>{@code
 * java -cp "$CP" org.bytedeco.pytorch.llm.llamafactory.cli.LlamaFactoryCli \
 *      train configs/qwen25vl_3b_lora_sft.yaml \
 *      --model_name_or_path Qwen/Qwen2.5-VL-3B-Instruct \
 *      --output_dir saves/qwen25vl-3b/lora
 * }</pre>
 */
public final class LlamaFactoryCli {

    private LlamaFactoryCli() {}

    // =====================================================================
    //  Entry point
    // =====================================================================

    public static void main(String[] argv) {
        int code = run(argv);
        if (code != 0) {
            System.exit(code);
        }
    }

    /**
     * Runs the CLI.
     *
     * @param argv the arguments
     * @return the process exit code (0 = success)
     */
    public static int run(String[] argv) {
        if (argv == null || argv.length == 0) {
            usage();
            return 2;
        }
        String command = argv[0].trim().toLowerCase(java.util.Locale.ROOT);
        List<String> rest = new ArrayList<>(List.of(argv).subList(1, argv.length));

        try {
            switch (command) {
                case "version", "--version", "-v":
                    System.out.println(org.bytedeco.pytorch.llm.llamafactory.FactoryVersion.VERSION);
                    return 0;
                case "help", "--help", "-h":
                    usage();
                    return 0;
                case "env":
                    return env();
                case "train":
                    return train(rest);
                case "chat":
                    return chat(rest);
                case "api":
                    return api(rest);
                case "export":
                    return export(rest);
                case "eval":
                    return eval(rest);
                case "webui":
                    return webui(rest);
                default:
                    System.err.println("[llamafactory] unknown command: " + command);
                    usage();
                    return 2;
            }
        } catch (UnsupportedFeatureException e) {
            System.err.println("[llamafactory] " + e.getMessage());
            return 3;
        } catch (IllegalArgumentException e) {
            System.err.println("[llamafactory] configuration error: " + e.getMessage());
            return 4;
        } catch (IOException e) {
            System.err.println("[llamafactory] I/O error: " + e.getMessage());
            return 5;
        } catch (Throwable t) {
            System.err.println("[llamafactory] failed: "
                    + (t.getMessage() == null ? t.toString() : t.getMessage()));
            if (System.getProperty("llamafactory.debug") != null) {
                t.printStackTrace();
            }
            return 1;
        }
    }

    private static void usage() {
        System.out.println("""
                LLaMA-Factory Java port — command line interface

                usage: llamafactory <command> [config.yaml] [--key value ...]

                commands:
                  train  <config.yaml>   train a model (sft / pt / dpo / rm / kto / ppo / grpo)
                  chat   <config.yaml>   interactive chat with the model
                  api    <config.yaml>   OpenAI-compatible HTTP server
                  export <config.yaml>   merge the adapters and export a standalone model
                  eval   <config.yaml>   MMLU-style evaluation
                  webui  <config.yaml>   embedded training dashboard
                  env                   show the models directory and the available checkpoints
                  version               print the factory version

                notes:
                  • every ${VAR} in the YAML is expanded from the environment;
                    an unset variable stops the run
                  • model_name_or_path / adapter_name_or_path / ref_model /
                    reward_model are resolved against the canonical models
                    directory (tools/models, or $LLAMAFACTORY_MODELS_DIR)
                  • any --key value pair overrides the YAML
                """);
    }

    // =====================================================================
    //  Commands
    // =====================================================================

    private static int env() {
        Path root = ModelPathResolver.modelsRoot();
        System.out.println("models directory : " + root);
        System.out.println("repository root  : " + ModelPathResolver.repositoryRoot());
        Map<String, Path> models = ModelPathResolver.available();
        if (models.isEmpty()) {
            System.out.println("no checkpoints found under " + root);
            return 0;
        }
        System.out.println();
        System.out.printf("%-46s %-10s %s%n", "NAME", "STATUS", "PATH");
        for (Map.Entry<String, Path> e : models.entrySet()) {
            String status = ModelPathResolver.looksLikeCheckpoint(e.getValue())
                    ? "checkpoint" : "dir";
            System.out.printf("%-46s %-10s %s%n", e.getKey(), status, e.getValue());
        }
        return 0;
    }

    private static int train(List<String> argv) throws IOException {
        Invocation inv = Invocation.parse(argv);
        FactoryArgs args = inv.toFactoryArgs();

        System.out.println("[llamafactory] stage=" + args.finetuning().stage().wireName()
                + " type=" + args.finetuning().finetuningType().wireName()
                + " model=" + args.model().modelNameOrPath()
                + " dataset=" + args.data().dataset()
                + " output=" + args.training().outputDir());

        List<Map<String, Object>> rows = DatasetSource.load(args.data().datasetDir(),
                args.data().dataset());

        // ★ LF-12: a vision-language checkpoint goes through the dedicated
        //   VL pipeline. The generic loader builds a GPT-2-style backbone,
        //   whose weight names do not match the checkpoint at all — nothing
        //   would be bound and the run would train on random weights while
        //   the log cheerfully reports "model loaded".
        if (org.bytedeco.pytorch.llm.llamafactory.model.VisionModelLoader
                .isVisionModel(args.model().modelNameOrPath())) {
            return trainVision(args, rows);
        }

        try (org.bytedeco.pytorch.llm.llamafactory.FinetuneAdapter job =
                     org.bytedeco.pytorch.llm.llamafactory.LlamaFactory.open(args, rows)) {
            job.train();
            System.out.println("[llamafactory] training finished at step "
                    + job.globalStep());
        }
        return 0;
    }

    /**
     * The vision-language training path.
     *
     * <p>The VL pipeline differs from the text one in three places: the
     * model is loaded with the VL architecture, the features are built by
     * the multimodal encoder (real pixels, real visual token counts), and
     * the optimizer covers the adapter <b>and</b> the projector.</p>
     */
    private static int trainVision(FactoryArgs args, List<Map<String, Object>> rows)
            throws IOException {
        org.bytedeco.pytorch.llm.llamafactory.train.VisionTrainWorkflow workflow =
                org.bytedeco.pytorch.llm.llamafactory.train.VisionTrainWorkflow.open(args);
        workflow.buildFeatures(rows);

        int maxSteps = args.training().effectiveMaxSteps(workflow.features().size());
        int step = workflow.run(rows, maxSteps);
        System.out.println("[llamafactory] training finished at step " + step);
        System.out.println("[llamafactory] metrics " + workflow.lastMetrics());
        return 0;
    }

    private static int chat(List<String> argv) throws IOException {
        Invocation inv = Invocation.parse(argv);
        FactoryArgs args = inv.toFactoryArgs();
        InferArgs infer = inferArgs(args, inv);
        try (org.bytedeco.pytorch.llm.llamafactory.chat.ChatEngine engine =
                     org.bytedeco.pytorch.llm.llamafactory.LlamaFactory.chat(infer)) {
            System.out.println("[llamafactory] chat ready — type 'exit' to quit");
            java.io.BufferedReader in = new java.io.BufferedReader(
                    new java.io.InputStreamReader(System.in, StandardCharsets.UTF_8));
            while (true) {
                System.out.print("> ");
                System.out.flush();
                String line = in.readLine();
                if (line == null || "exit".equalsIgnoreCase(line.trim())) {
                    break;
                }
                if (line.isBlank()) {
                    continue;
                }
                System.out.println(engine.chat(line));
            }
        }
        return 0;
    }

    private static int api(List<String> argv) throws IOException {
        Invocation inv = Invocation.parse(argv);
        FactoryArgs args = inv.toFactoryArgs();
        InferArgs infer = inferArgs(args, inv);
        AutoCloseable server = org.bytedeco.pytorch.llm.llamafactory.LlamaFactory.serveApi(infer);
        System.out.println("[llamafactory] API server on http://" + infer.host()
                + ":" + infer.port() + "/v1");
        try {
            // Block until the JVM is interrupted.
            Thread.currentThread().join();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } finally {
            try {
                server.close();
            } catch (Exception e) {
                System.err.println("[llamafactory] the API server did not shut down cleanly: "
                        + e.getMessage());
            }
        }
        return 0;
    }

    private static int export(List<String> argv) throws IOException {
        Invocation inv = Invocation.parse(argv);
        FactoryArgs args = inv.toFactoryArgs();
        ExportArgs exportArgs = ExportArgs.fromMap(inv.exportOverrides());
        if (exportArgs.exportDir() == null || exportArgs.exportDir().isBlank()
                || "export".equals(exportArgs.exportDir())) {
            // The canonical export location is under the models directory, so
            // a merged model is reachable exactly like a downloaded one.
            Path dir = ModelPathResolver.modelsRoot()
                    .resolve("_export")
                    .resolve(ModelPathResolver.sanitise(
                            args.model().modelNameOrPath()));
            exportArgs = ExportArgs.builder()
                    .exportDir(dir.toString())
                    .exportSize(exportArgs.exportSize())
                    .exportDevice(exportArgs.exportDevice())
                    .exportDtype(exportArgs.exportDtype())
                    .exportLegacyFormat(exportArgs.exportLegacyFormat())
                    .exportHubModelId(exportArgs.exportHubModelId())
                    .mergeAdapters(exportArgs.mergeAdapters())
                    .build();
        }
        Path out = org.bytedeco.pytorch.llm.llamafactory.LlamaFactory.export(args, exportArgs);
        System.out.println("[llamafactory] exported to " + out.toAbsolutePath());
        return 0;
    }

    private static int eval(List<String> argv) throws IOException {
        Invocation inv = Invocation.parse(argv);
        FactoryArgs args = inv.toFactoryArgs();
        EvaluationArgs evalArgs = EvaluationArgs.fromMap(inv.exportOverrides());
        if (evalArgs.modelNameOrPath() == null) {
            evalArgs = EvaluationArgs.builder()
                    .task(evalArgs.task())
                    .taskDir(evalArgs.taskDir())
                    .batchSize(evalArgs.batchSize())
                    .seed(evalArgs.seed())
                    .lang(evalArgs.lang())
                    .nShot(evalArgs.nShot())
                    .saveDir(evalArgs.saveDir())
                    .downloadMode(evalArgs.downloadMode())
                    .modelNameOrPath(args.model().modelNameOrPath())
                    .adapterNameOrPath(args.model().adapterNameOrPath())
                    .samplesPerItem(evalArgs.samplesPerItem())
                    .build();
        }
        org.bytedeco.pytorch.llm.llamafactory.eval.EvalResult result =
                org.bytedeco.pytorch.llm.llamafactory.LlamaFactory.eval(evalArgs);
        System.out.println("[llamafactory] " + result);
        return 0;
    }

    private static int webui(List<String> argv) throws IOException {
        Invocation inv = Invocation.parse(argv);
        FactoryArgs args = inv.toFactoryArgs();
        org.bytedeco.pytorch.llm.llamafactory.webui.LlamaBoard board =
                org.bytedeco.pytorch.llm.llamafactory.LlamaFactory.serveBoard(args);
        System.out.println("[llamafactory] web UI at " + board.uiUrl());
        try {
            Thread.currentThread().join();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        return 0;
    }

    private static InferArgs inferArgs(FactoryArgs args, Invocation inv) {
        ModelArgs m = args.model();
        return InferArgs.builder()
                .modelNameOrPath(m.modelNameOrPath())
                .adapterNameOrPath(m.adapterNameOrPath())
                .template(args.data().template())
                .host(inv.string("host", "0.0.0.0"))
                .port(inv.integer("port", 8000))
                .apiKey(inv.string("api_key", null))
                .maxConcurrent(inv.integer("max_concurrent", 64))
                .generating(args.generating())
                .quantizationMethod(m.quantizationMethod())
                .flashAttn(m.flashAttn())
                .useUnsloth(m.useUnsloth())
                .build();
    }

    // =====================================================================
    //  The parsed invocation
    // =====================================================================

    /**
     * A parsed command line: a YAML document plus CLI overrides.
     */
    public static final class Invocation {

        private final Map<String, Object> document;
        private final Map<String, Object> overrides;

        private Invocation(Map<String, Object> document, Map<String, Object> overrides) {
            this.document = document;
            this.overrides = overrides;
        }

        /**
         * Parses {@code [config.yaml] [--key value …]}.
         *
         * @param argv the arguments
         * @return the parsed invocation
         */
        public static Invocation parse(List<String> argv) throws IOException {
            Path config = null;
            Map<String, Object> overrides = new LinkedHashMap<>();
            for (int i = 0; i < argv.size(); i++) {
                String a = argv.get(i);
                if (a.startsWith("--")) {
                    String key = a.substring(2);
                    String value;
                    if (key.contains("=")) {
                        int eq = key.indexOf('=');
                        value = key.substring(eq + 1);
                        key = key.substring(0, eq);
                    } else if (i + 1 < argv.size() && !argv.get(i + 1).startsWith("--")) {
                        value = argv.get(++i);
                    } else {
                        value = "true";
                    }
                    overrides.put(key, coerce(value));
                } else if (config == null) {
                    config = Path.of(a);
                }
            }

            Map<String, Object> doc = new LinkedHashMap<>();
            if (config != null) {
                if (!Files.isRegularFile(config)) {
                    throw new IOException("config not found: " + config.toAbsolutePath());
                }
                String text = Files.readString(config, StandardCharsets.UTF_8);
                // ★ Expand ${VAR} — and fail loudly when a variable is unset.
                org.bytedeco.pytorch.llm.llamafactory.extras.tools.ConfigRenderer.Result r =
                        org.bytedeco.pytorch.llm.llamafactory.extras.tools.ConfigRenderer
                                .render(text);
                if (!r.ok()) {
                    throw new IOException("The config " + config + " references unset "
                            + "environment variables: " + String.join(", ", r.missing)
                            + " — export them first (see scripts/env.sh).");
                }
                doc = Yaml.loadMap(r.text);
            }
            doc.putAll(overrides);
            return new Invocation(doc, overrides);
        }

        /** The merged document (YAML + overrides). */
        public Map<String, Object> document() { return document; }

        /** The CLI overrides only. */
        public Map<String, Object> overrides() { return overrides; }

        /** The overrides that belong to the export / evaluation sections. */
        public Map<String, Object> exportOverrides() {
            Map<String, Object> out = new LinkedHashMap<>();
            for (Map.Entry<String, Object> e : overrides.entrySet()) {
                String k = e.getKey();
                if (k.startsWith("export_") || k.startsWith("eval_")
                        || "merge_adapters".equals(k) || "export_dir".equals(k)
                        || "task".equals(k) || "task_dir".equals(k)
                        || "n_shot".equals(k) || "save_dir".equals(k)
                        || "samples_per_item".equals(k)) {
                    out.put(k, e.getValue());
                }
            }
            return out;
        }

        /**
         * Builds the factory arguments from the merged document.
         *
         * <p>The model paths are resolved through
         * {@link ModelPathResolver} so that a hub id and the local
         * directory name refer to the same checkpoint.</p>
         */
        public FactoryArgs toFactoryArgs() {
            Map<String, Object> doc = new LinkedHashMap<>(document);
            // The base models and the adapters / checkpoints / exports are
            // resolved differently: a base model may be named by its hub id
            // (which is sanitised into a flat directory name), while an
            // artifact keeps its relative layout under the models root.
            resolveModel(doc, "model_name_or_path");
            resolveModel(doc, "ref_model");
            resolveModel(doc, "reward_model");
            resolveArtifact(doc, "adapter_name_or_path");
            resolveArtifact(doc, "adapter_to_merge");
            resolveArtifact(doc, "output_dir");
            resolveArtifact(doc, "export_dir");
            return FactoryArgs.parse(doc);
        }

        /**
         * Resolves a base-model path against the models directory.
         *
         * <p>An absolute path or an existing relative directory is used
         * verbatim, so a config that points at {@code ./my-model} keeps
         * pointing there. Everything else — a hub id, a bare directory name
         * — is resolved through the models root.</p>
         */
        private static void resolveModel(Map<String, Object> doc, String key) {
            Object v = doc.get(key);
            if (!(v instanceof String s) || s.isBlank()) {
                return;
            }
            if (Path.of(s).isAbsolute() || Files.isDirectory(Path.of(s))) {
                return;
            }
            doc.put(key, ModelPathResolver.resolve(s).toString());
        }

        /**
         * Resolves an artifact path under the models directory.
         *
         * <p>An absolute path or an existing relative directory is used
         * verbatim. Otherwise the path is placed under the models root, so
         * every produced adapter / checkpoint / export lives in the one
         * canonical place.</p>
         */
        private static void resolveArtifact(Map<String, Object> doc, String key) {
            Object v = doc.get(key);
            if (v instanceof String s) {
                if (!s.isBlank() && !Path.of(s).isAbsolute() && !Files.isDirectory(Path.of(s))) {
                    doc.put(key, ModelPathResolver.resolveArtifact(s).toString());
                }
                return;
            }
            if (v instanceof List<?> list) {
                List<String> out = new ArrayList<>();
                for (Object o : list) {
                    if (o == null) continue;
                    String s = String.valueOf(o).trim();
                    if (s.isEmpty()) continue;
                    out.add(Path.of(s).isAbsolute() || Files.isDirectory(Path.of(s))
                            ? s : ModelPathResolver.resolveArtifact(s).toString());
                }
                doc.put(key, out);
            }
        }

        /** A string override, or a default. */
        public String string(String key, String def) {
            Object v = overrides.get(key);
            return v == null ? def : String.valueOf(v);
        }

        /** An integer override, or a default. */
        public int integer(String key, int def) {
            Object v = overrides.get(key);
            if (v instanceof Number n) return n.intValue();
            if (v == null) return def;
            try {
                return Integer.parseInt(String.valueOf(v).trim());
            } catch (NumberFormatException e) {
                return def;
            }
        }

        /**
         * Coerces a CLI string into the most plausible type.
         *
         * <p>YAML would have typed {@code true} / {@code 3} / {@code 1.5};
         * a CLI string has to be typed by hand. The rules are deliberately
         * conservative: only the exact literals {@code true} / {@code false}
         * become booleans, and only an unambiguous integer becomes a
         * number — everything else stays a string, which is what a path or a
         * template name needs.</p>
         */
        static Object coerce(String raw) {
            if (raw == null) return null;
            String s = raw.trim();
            if (s.isEmpty()) return "";
            if ("true".equalsIgnoreCase(s)) return Boolean.TRUE;
            if ("false".equalsIgnoreCase(s)) return Boolean.FALSE;
            if ("null".equalsIgnoreCase(s)) return null;
            if (s.matches("-?\\d{1,9}")) {
                try {
                    return Integer.valueOf(s);
                } catch (NumberFormatException ignored) {
                    // fall through to the string form
                }
            }
            return s;
        }
    }
}
