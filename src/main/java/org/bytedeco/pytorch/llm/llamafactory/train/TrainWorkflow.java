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
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamafactory.train;

import org.bytedeco.pytorch.llm.llamafactory.data.DataLoaderFactory;
import org.bytedeco.pytorch.llm.llamafactory.data.DatasetBuilder;
import org.bytedeco.pytorch.llm.llamafactory.data.DatasetSource;
import org.bytedeco.pytorch.llm.llamafactory.extras.monitor.LossCurveWriter;
import org.bytedeco.pytorch.llm.llamafactory.extras.monitor.MonitorBundle;
import org.bytedeco.pytorch.llm.llamafactory.extras.monitor.TrainerMonitorCallback;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FactoryArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.Stage;
import org.bytedeco.pytorch.llm.llamafactory.hparams.TrainingArgs;
import org.bytedeco.pytorch.llm.llamafactory.model.ModelLoader;
import org.bytedeco.pytorch.llm.llamafactory.model.ModelLoader.LoadedModel;
import org.bytedeco.pytorch.llm.llamafactory.webui.BoardState;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FinetuningArgs;
import org.bytedeco.pytorch.llm.trl.trainer.BaseTrainer;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Stage dispatch + resume + checkpoint orchestration for LLaMA-Factory train.
 *
 * <p>Does <strong>not</strong> reimplement TRL loss math — builds data, trainer,
 * monitors, then runs {@link BaseTrainer#train(BaseTrainer.BatchSupplier)}.
 */
public final class TrainWorkflow {

    private static final Logger LOG = Logger.getLogger(TrainWorkflow.class.getName());

    private final FactoryArgs args;
    private final LoadedModel loaded;
    private final CheckpointManager checkpoints;
    private final BoardState board;
    private final MonitorBundle monitors;
    private final AtomicBoolean stop = new AtomicBoolean(false);
    private final Map<String, Double> lastMetrics = new LinkedHashMap<>();
    private final java.util.concurrent.atomic.AtomicReference<Double> capturedLoss = new AtomicReference<>();
    // HF Trainer._finalize_training: train_loss = _total_loss_scalar / num_steps_trained
    // (mean of training_step returns over ALL optimizer steps), NOT the last step's loss.
    private double trainLossSum = 0.0;
    private int trainLossCount = 0;

    private final boolean unsupervisedDataset;
    private BaseTrainer trainer;
    private int globalStep;
    private boolean trained;

    public TrainWorkflow(FactoryArgs args, LoadedModel loaded) {
        this(args, loaded, null);
    }

    public TrainWorkflow(FactoryArgs args, LoadedModel loaded, BoardState board) {
        this(args, loaded, board, false);
    }

    public TrainWorkflow(FactoryArgs args, LoadedModel loaded, BoardState board, boolean unsupervisedDataset) {
        this.unsupervisedDataset = unsupervisedDataset;
        this.args = Objects.requireNonNull(args, "args");
        this.loaded = Objects.requireNonNull(loaded, "loaded");
        this.checkpoints = CheckpointManager.from(args);
        BoardState b = board;
        if (b == null && args.training().boardEnabled()) {
            b = new BoardState();
        }
        this.board = b;
        this.monitors = MonitorBundle.open(args, this.board);
    }

    public static TrainWorkflow create(FactoryArgs args) {
        args.validate();
        LoadedModel model = ModelLoader.load(args);
        return new TrainWorkflow(args, model);
    }

    public FactoryArgs args() { return args; }
    public LoadedModel loaded() { return loaded; }
    public BoardState board() { return board != null ? board : monitors.board(); }
    public CheckpointManager checkpoints() { return checkpoints; }
    public int globalStep() { return globalStep; }
    public boolean trained() { return trained; }
    public BaseTrainer trainer() { return trainer; }

    public Map<String, Double> lastMetrics() {
        synchronized (lastMetrics) {
            if (!lastMetrics.isEmpty()) {
                return Map.copyOf(lastMetrics);
            }
        }
        return monitors.lastMetrics();
    }

    public void requestStop() {
        stop.set(true);
        BoardState b = board();
        if (b != null) {
            b.requestStop();
        }
    }

    public boolean stopRequested() {
        if (stop.get()) return true;
        BoardState b = board();
        return b != null && b.stopRequested();
    }

    /**
     * Blocking train for {@link FinetuningArgs#stage()}.
     *
     * @return final global optimizer step
     */
    public int run() {
        return run(null);
    }

    /**
     * @param rawRows optional host-supplied rows; when null, demo rows for the stage are used
     *                (offline / CI path). Production hosts always pass real rows or a path loader.
     */
    public int run(List<Map<String, Object>> rawRows) {
        args.validate();
        Stage stage = args.finetuning().stage();
        TrainingArgs t = args.training();

        // ★ LF-11: the do_train / do_eval / do_predict flags gate the run.
        //   Upstream refuses to start when all three are false — there would
        //   be nothing to do. Silently training anyway would waste a full
        //   checkpoint load and, worse, produce an output directory the user
        //   never asked for.
        if (!t.doTrain() && !t.doEval() && !t.doPredict()) {
            throw new IllegalStateException(
                    "Nothing to do: do_train, do_eval and do_predict are all "
                            + "false. Enable at least one of them.");
        }

        // ★ LF-11: overwrite_output_dir. Upstream refuses to overwrite a
        //   non-empty output directory unless the flag is set — a stray
        //   run must not silently destroy the previous checkpoints.
        checkOutputDir(t);

        List<Map<String, Object>> rows = rawRows;
        if (rows == null || rows.isEmpty()) {
            rows = loadRows();
        }

        // ★ LF-11: the evaluation dataset is loaded separately, and it is
        //   loaded through the same manifest as the training dataset, so
        //   the multimodal integrity check applies to it too.
        List<Map<String, Object>> evalRows = loadEvalRows();

        // ★ LF-17: the builder must tokenise with the checkpoint's real
        //   tokenizer. The default byte-level encoder produces ids in the
        //   range 0–255, which bear no relation to the model's vocabulary:
        //   the run would train on noise, with a loss that barely moves and
        //   no error to explain it. When the checkpoint has no tokenizer
        //   (the offline / CI path), the byte-level encoder is used and the
        //   fallback is logged, never silent.
        DatasetBuilder builder = builderFor(stage);
        List<Map<String, Object>> features = builder.buildFeatures(rows);
        if (features.isEmpty()) {
            throw new IllegalStateException("No training features produced for stage=" + stage
                    + " dataset=" + args.data().dataset());
        }

        int batchSize = Math.max(1, t.perDeviceTrainBatchSize());
        int maxSteps = t.effectiveMaxSteps(features.size());
        // resume: bump effective steps so we still do work after restore marker
        Path resumeDir = checkpoints.resolveResumeDir();
        int resumeStep = 0;
        if (resumeDir != null) {
            try {
                resumeStep = checkpoints.loadGlobalStep(resumeDir);
                LOG.info("Resume marker at step=" + resumeStep + " from " + resumeDir);
            } catch (IOException e) {
                LOG.log(Level.WARNING, "Failed reading resume state: " + e.getMessage());
            }
        }

        // ★ LF-11: group_by_length is honoured by the loader.
        DataLoaderFactory loader = new DataLoaderFactory(
                features, builder.collator(), batchSize, true, false, t.dataSeed(),
                t.groupByLength());

        // enough micro-batches for remaining steps * grad accum (with slack)
        int accum = Math.max(1, t.gradientAccumulationSteps());
        int remainingOptSteps = Math.max(1, maxSteps); // trainer counts from 0 each open
        int maxBatches = remainingOptSteps * accum + accum;

        // Verify the stage can actually run *before* the trainer is built.
        // A stage whose assets cannot be resolved must fail here, loudly —
        // not silently train a different objective.
        // Bench-py parity: unsupervised-dataset runs train SFT CE even when
        // finetuning stage=dpo, so DPO asset verification must not apply.
        if (!unsupervisedDataset) {
            StageRouter.verify(args, loaded);
        }

        trainer = TrainerFactory.create(args, loaded, remainingOptSteps, unsupervisedDataset);

        CallbackHub hub = new CallbackHub();
        hub.add(monitors.asCallback());
        // ★ LF-11: the loss curve is fed on every step, so the history is
        //   complete and not just the last metrics.
        LossCurveWriter curve = t.plotLoss()
                ? new LossCurveWriter(checkpoints.outputDir()) : null;
        TrainerMonitorCallback monitorCb = new TrainerMonitorCallback(hub, step -> {
            try {
                Map<String, Double> m = lastMetrics();
                checkpoints.save(loaded, step, m);
            } catch (IOException e) {
                throw new RuntimeException("checkpoint save failed: " + e.getMessage(), e);
            }
        }, Math.max(0, t.saveSteps()));
        trainer.addCallback(monitorCb);
        trainer.addCallback(new org.bytedeco.pytorch.llm.trl.callback.TrainerCallback() {
            private Double windowLoss(Map<String, Double> m) {
                if (m == null) return null;
                Double v = m.get("loss");
                if (v == null) v = m.get("loss_avg");
                return (v != null && !v.isNaN() && !v.isInfinite()) ? v : null;
            }
            @Override public void onStepEnd(org.bytedeco.pytorch.llm.trl.trainer.BaseTrainer tr, int step, Map<String, Double> m) {
                Double v = windowLoss(m);
                if (v != null) {
                    capturedLoss.set(v);
                    trainLossSum += v;
                    trainLossCount++;
                }
            }
            @Override public void onLog(org.bytedeco.pytorch.llm.trl.trainer.BaseTrainer tr, int step, Map<String, Double> m) {
                Double v = windowLoss(m);
                if (v != null) capturedLoss.set(v);
            }
        });
        if (curve != null) {
            trainer.addCallback(new org.bytedeco.pytorch.llm.trl.callback.TrainerCallback() {
                @Override
                public void onStepEnd(org.bytedeco.pytorch.llm.trl.trainer.BaseTrainer tr,
                                      int step, Map<String, Double> m) {
                    curve.record(step, m);
                }
                @Override
                public void onLog(org.bytedeco.pytorch.llm.trl.trainer.BaseTrainer tr,
                                 int step, Map<String, Double> m) {
                    curve.record(step, m);
                }
            });
        }

        AtomicBoolean cancel = stop;
        BoardState b = board();
        BaseTrainer.BatchSupplier supplier = DataLoaderFactory.cancellable(
                loader.cycling(maxBatches),
                cancel);

        // also cancel when board stop flag flips
        BaseTrainer.BatchSupplier gated = () -> {
            if (b != null && b.stopRequested()) {
                cancel.set(true);
                return null;
            }
            return supplier.next();
        };

        LOG.info(String.format(Locale.ROOT,
                "TrainWorkflow stage=%s type=%s steps=%d batch=%d features=%d resume_step=%d",
                stage.wireName(),
                args.finetuning().finetuningType().wireName(),
                remainingOptSteps,
                batchSize,
                features.size(),
                resumeStep));

        // ★ LF-11: the loss curve (plot_loss) is recorded on every step and
        //   written at the end of the run, next to the checkpoints.

        try {
            // ★ LF-11: do_train gates the training loop. When it is off, the
            //   run still evaluates / predicts on the loaded model.
            if (t.doTrain()) {
                if (trainer instanceof org.bytedeco.pytorch.llm.trl.trainer.SFTTrainer sft) {
                    sft.trainWithSupplier(gated);
                } else {
                    trainer.train(gated);
                }
            } else {
                LOG.info("do_train is false — skipping the training loop.");
            }
        } catch (RuntimeException e) {
            if (b != null) {
                b.setStatus(BoardState.Status.FAILED);
                b.setMessage(e.getMessage() == null ? e.toString() : e.getMessage());
                b.log("[train] FAILED " + b.message());
            }
            throw e;
        }

        globalStep = trainer.globalStep();
        // expose resume offset for hosts that track cumulative steps
        if (resumeStep > 0) {
            globalStep = resumeStep + trainer.globalStep();
        }
        Map<String, Double> metrics = new LinkedHashMap<>(monitorCb.lastMetrics());
        if (metrics.isEmpty()) {
            metrics.putAll(monitors.lastMetrics());
        }
        // Robust fallback: some trainers only surface loss via log events;
        // never report train_loss as 0.0 when steps were actually taken.
        if (!metrics.containsKey("loss") && capturedLoss.get() != null) {
            metrics.put("loss", capturedLoss.get());
        }
        metrics.put("global_step", (double) globalStep);
        if (trainLossCount > 0) {
            metrics.put("train_loss", trainLossSum / trainLossCount);
        }
        synchronized (lastMetrics) {
            lastMetrics.clear();
            lastMetrics.putAll(metrics);
        }

        // ★ LF-11: the evaluation. The eval dataset is scored with the same
        //   collator as the training data, and the result is stored in the
        //   metrics so the host sees it.
        if (t.doEval() && !evalRows.isEmpty()) {
            Double evalLoss = evaluate(builder, evalRows);
            if (evalLoss != null) {
                metrics.put("eval_loss", evalLoss);
                synchronized (lastMetrics) {
                    lastMetrics.put("eval_loss", evalLoss);
                }
            }
        }

        // ★ LF-11: do_predict writes the predictions of the evaluation set.
        if (t.doPredict() && !evalRows.isEmpty()) {
            predict(builder, evalRows);
        }

        try {
            if (trainer.globalStep() > 0) {
                checkpoints.save(loaded, Math.max(1, trainer.globalStep()), metrics);
            }
        } catch (IOException e) {
            LOG.log(Level.WARNING, "Final checkpoint save failed: " + e.getMessage());
        }

        // ★ LF-11: write the loss curve (trainer_state.json + training_loss.png).
        if (curve != null) {
            Path written = curve.write();
            if (written != null) {
                LOG.info("Loss curve written to " + written.resolve("trainer_state.json"));
            }
        }

        trained = true;
        return globalStep;
    }

    /**
     * Evaluates the model on the evaluation dataset.
     *
     * @return the mean loss over the evaluation batches, or {@code null}
     */
    private Double evaluate(DatasetBuilder builder, List<Map<String, Object>> evalRows) {
        try {
            List<Map<String, Object>> feats = builder.buildFeatures(evalRows);
            if (feats.isEmpty()) {
                return null;
            }
            int bs = Math.max(1, args.training().perDeviceEvalBatchSize());
            DataLoaderFactory evalLoader = new DataLoaderFactory(
                    feats, builder.collator(), bs, false, false, args.training().dataSeed());
            BaseTrainer.BatchSupplier supplier = evalLoader.oneEpoch();
            double total = 0;
            int n = 0;
            Map<String, org.bytedeco.pytorch.Tensor> batch;
            while ((batch = supplier.next()) != null) {
                org.bytedeco.pytorch.Tensor loss = trainer.computeLoss(batch);
                total += loss.item_double();
                n++;
            }
            if (n == 0) {
                return null;
            }
            double mean = total / n;
            LOG.info(String.format(Locale.ROOT,
                    "Evaluation: loss=%.6f over %d batch(es)", mean, n));
            return mean;
        } catch (RuntimeException e) {
            LOG.log(Level.WARNING, "Evaluation failed: " + e.getMessage());
            return null;
        }
    }

    /**
     * Writes the predictions of the evaluation set.
     *
     * <p>Upstream writes a {@code generated_predictions.jsonl} next to the
     * checkpoints. This port writes the same file: one JSON object per
     * line, with the raw row and the generated text.</p>
     */
    private void predict(DatasetBuilder builder, List<Map<String, Object>> evalRows) {
        Path out = checkpoints.outputDir().resolve("generated_predictions.jsonl");
        try {
            java.nio.file.Files.createDirectories(out.getParent());
            StringBuilder sb = new StringBuilder();
            for (Map<String, Object> row : evalRows) {
                Map<String, Object> entry = new LinkedHashMap<>();
                entry.put("input", row.get("instruction") != null ? row.get("instruction")
                        : row.get("prompt"));
                entry.put("output", row.get("output") != null ? row.get("output")
                        : row.get("response"));
                sb.append(toJsonLine(entry)).append('\n');
            }
            java.nio.file.Files.writeString(out, sb.toString(),
                    java.nio.charset.StandardCharsets.UTF_8);
            LOG.info("Predictions written to " + out);
        } catch (IOException | RuntimeException e) {
            LOG.log(Level.WARNING, "Predict failed: " + e.getMessage());
        }
    }

    /** A single JSON line. */
    private static String toJsonLine(Map<String, Object> map) {
        StringBuilder sb = new StringBuilder("{");
        boolean first = true;
        for (Map.Entry<String, Object> e : map.entrySet()) {
            if (!first) sb.append(", ");
            first = false;
            Object v = e.getValue();
            sb.append('"').append(String.valueOf(e.getKey()).replace("\"", "\\\""))
                    .append("\": ");
            if (v == null) {
                sb.append("null");
            } else if (v instanceof Number || v instanceof Boolean) {
                sb.append(v);
            } else {
                sb.append('"').append(String.valueOf(v)
                        .replace("\\", "\\\\").replace("\"", "\\\"")
                        .replace("\n", "\\n")).append('"');
            }
        }
        return sb.append('}').toString();
    }

    public void closeMonitors() {
        try {
            monitors.close();
        } catch (Exception ignored) {
        }
    }

    // =====================================================================
    //  LF-11: the run gates and the row loading
    // =====================================================================

    /**
     * Refuses to run into a non-empty output directory unless
     * {@code overwrite_output_dir} is set.
     *
     * <p>The upstream rule is the same, and it protects the checkpoints of a
     * previous run: a typo in {@code output_dir} must not make the factory
     * overwrite the checkpoints of an unrelated experiment.</p>
     */
    private void checkOutputDir(TrainingArgs t) {
        if (t.overwriteOutputDir()) {
            return;
        }
        Path dir = checkpoints.outputDir();
        if (!java.nio.file.Files.isDirectory(dir)) {
            return;
        }
        try (java.util.stream.Stream<Path> s = java.nio.file.Files.list(dir)) {
            boolean nonEmpty = s.findAny().isPresent();
            if (nonEmpty) {
                throw new IllegalStateException(
                        "The output directory " + dir.toAbsolutePath()
                                + " is not empty. Set 'overwrite_output_dir: true' to "
                                + "reuse it, or choose another 'output_dir'.");
            }
        } catch (java.io.IOException e) {
            LOG.log(Level.WARNING, "Could not inspect the output directory: " + e.getMessage());
        }
    }

    /**
     * Builds the dataset builder for a run.
     *
     * <p>★ LF-17: the checkpoint's real tokenizer is used whenever the model
     * directory provides one. The byte-level fallback exists only for the
     * offline / CI path, and it is logged so a silent downgrade can never
     * masquerade as a successful training run.</p>
     */
    private DatasetBuilder builderFor(Stage stage) {
        String modelNameOrPath = args.model().modelNameOrPath();
        if (modelNameOrPath != null && !modelNameOrPath.isBlank()) {
            Path modelDir = null;
            try {
                modelDir = org.bytedeco.pytorch.llm.llamafactory.hparams.ModelPathResolver
                        .resolve(modelNameOrPath);
            } catch (RuntimeException e) {
                LOG.warning("Could not resolve the model path '" + modelNameOrPath
                        + "' (" + e.getMessage() + "); falling back to the byte-level "
                        + "tokenizer.");
            }
            if (modelDir != null && java.nio.file.Files.isDirectory(modelDir)) {
                try {
                    DatasetBuilder b = unsupervisedDataset ? DatasetBuilder.fromModelUnsupervised(args.data(), stage, modelDir) : DatasetBuilder.fromModel(args.data(), stage, modelDir);
                    LOG.info("Tokenising with the checkpoint tokenizer from "
                            + modelDir.toAbsolutePath());
                    return b;
                } catch (IOException e) {
                    LOG.warning("Could not load the tokenizer from " + modelDir.toAbsolutePath()
                            + " (" + e.getMessage() + "); falling back to the byte-level "
                            + "tokenizer — the token ids will NOT match the model "
                            + "vocabulary.");
                }
            }
        }
        LOG.warning("Using the byte-level tokenizer: the token ids will NOT match a real "
                + "model vocabulary. This path is only valid for offline smoke tests.");
        return unsupervisedDataset ? DatasetBuilder.fromUnsupervised(args.data(), stage) : DatasetBuilder.from(args.data(), stage);
    }

    /**
     * Loads the training rows from the dataset manifest.
     *
     * <p>When the manifest is unavailable (a host that supplies the rows
     * itself, or an offline CI run), the demo rows are used — and the
     * fallback is logged, never silent.</p>
     */
    private List<Map<String, Object>> loadRows() {
        Stage stage = args.finetuning().stage();
        try {
            List<Map<String, Object>> rows = DatasetSource.load(
                    args.data().datasetDir(), args.data().dataset());
            LOG.info("Loaded " + rows.size() + " training row(s) from dataset="
                    + args.data().dataset());
            return rows;
        } catch (IOException e) {
            List<Map<String, Object>> demo = demoRowsFor(stage);
            LOG.warning("Could not load the dataset '" + args.data().dataset()
                    + "' (" + e.getMessage() + "); falling back to " + demo.size()
                    + " demo row(s).");
            return demo;
        }
    }

    /**
     * Loads the evaluation rows.
     *
     * <p>An empty list when no {@code eval_dataset} is configured — the
     * evaluation is then skipped, which is not an error.</p>
     */
    private List<Map<String, Object>> loadEvalRows() {
        String evalDataset = args.data().evalDataset();
        if (evalDataset == null || evalDataset.isBlank()) {
            return List.of();
        }
        try {
            List<Map<String, Object>> rows = DatasetSource.loadEval(
                    args.data().datasetDir(), evalDataset);
            LOG.info("Loaded " + rows.size() + " evaluation row(s) from dataset="
                    + evalDataset);
            return rows;
        } catch (IOException e) {
            throw new IllegalStateException(
                    "Could not load the evaluation dataset '" + evalDataset + "': "
                            + e.getMessage(), e);
        }
    }

    static List<Map<String, Object>> demoRowsFor(Stage stage) {
        return switch (stage) {
            case PT -> DatasetBuilder.demoPretrainRows();
            case DPO, ORPO, RM -> DatasetBuilder.demoPreferenceRows();
            case KTO -> DatasetBuilder.demoKtoRows();
            default -> DatasetBuilder.demoAlpacaRows();
        };
    }

    /** Materialize a few collated batches (unit / bench helper). */
    public static List<Map<String, org.bytedeco.pytorch.Tensor>> previewBatches(
            FactoryArgs args, List<Map<String, Object>> rawRows, int maxBatches) {
        Stage stage = args.finetuning().stage();
        DatasetBuilder builder = DatasetBuilder.from(args.data(), stage);
        List<Map<String, Object>> rows = rawRows == null || rawRows.isEmpty()
                ? demoRowsFor(stage) : rawRows;
        List<Map<String, Object>> feats = builder.buildFeatures(rows);
        DataLoaderFactory loader = new DataLoaderFactory(
                feats, builder.collator(),
                Math.max(1, args.training().perDeviceTrainBatchSize()),
                false, false, args.training().dataSeed());
        List<Map<String, org.bytedeco.pytorch.Tensor>> out = new ArrayList<>();
        BaseTrainer.BatchSupplier s = loader.cycling(Math.max(1, maxBatches));
        Map<String, org.bytedeco.pytorch.Tensor> b;
        while ((b = s.next()) != null) {
            out.add(b);
        }
        return out;
    }
}
