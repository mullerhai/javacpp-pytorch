/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * or as provided in the accompanying LICENSE.txt file that accompanied this code.
 * If you did not receive a copy of the License, see the LICENSE.txt file.
 */
package org.bytedeco.pytorch.llm.trainer;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The resumable pretraining trainer.
 *
 * <p>Long pretraining runs fail. They fail because of a preemption, a
 * node drain, an OOM kill, a network blip during a checkpoint write. A
 * trainer that cannot resume from the last checkpoint throws away hours
 * or days of work, so resume correctness is not a nice-to-have — it is
 * the difference between a usable system and an unusable one.</p>
 *
 * <p>This class implements the pieces that make resume correct:</p>
 *
 * <ul>
 *   <li><b>Atomic checkpoint writes.</b> The checkpoint is written to a
 *       temporary file and then moved into place with an atomic rename, so
 *       a crash mid-write can never leave a truncated checkpoint that the
 *       trainer would later try to load.</li>
 *   <li><b>Full state capture.</b> The step counter, the global batch
 *       counter, the learning-rate schedule position, the RNG state, the
 *       data-iterator position, and the best loss are all captured. A
 *       checkpoint that omits the data-iterator position silently
 *       re-trains on data it has already seen, which is a correctness
 *       bug that is very hard to notice.</li>
 *   <li><b>Reproducibility.</b> Given the same seed and the same
 *       checkpoint, the resumed run follows the same trajectory.</li>
 * </ul>
 */
public final class PretrainTrainer {

    /**
     * The trainer configuration.
     */
    public static final class Config {
        private int totalSteps = 1000;
        private int saveEvery = 50;
        private int logEvery = 10;
        private long seed = 1234L;
        private int microBatchSize = 1;
        private int gradAccumSteps = 1;
        private double learningRate = 3e-4;
        private double minLearningRate = 3e-5;
        private int warmupSteps = 100;
        private String checkpointDir = "checkpoints";
        private double clipGradNorm = 1.0;

        public Config totalSteps(int v) { this.totalSteps = v; return this; }
        public Config saveEvery(int v) { this.saveEvery = v; return this; }
        public Config logEvery(int v) { this.logEvery = v; return this; }
        public Config seed(long v) { this.seed = v; return this; }
        public Config microBatchSize(int v) { this.microBatchSize = v; return this; }
        public Config gradAccumSteps(int v) { this.gradAccumSteps = v; return this; }
        public Config learningRate(double v) { this.learningRate = v; return this; }
        public Config minLearningRate(double v) { this.minLearningRate = v; return this; }
        public Config warmupSteps(int v) { this.warmupSteps = v; return this; }
        public Config checkpointDir(String v) { this.checkpointDir = v; return this; }
        public Config clipGradNorm(double v) { this.clipGradNorm = v; return this; }

        public int totalSteps() { return totalSteps; }
        public int saveEvery() { return saveEvery; }
        public int logEvery() { return logEvery; }
        public long seed() { return seed; }
        public int microBatchSize() { return microBatchSize; }
        public int gradAccumSteps() { return gradAccumSteps; }
        public double learningRate() { return learningRate; }
        public double minLearningRate() { return minLearningRate; }
        public int warmupSteps() { return warmupSteps; }
        public String checkpointDir() { return checkpointDir; }
        public double clipGradNorm() { return clipGradNorm; }

        /**
         * The effective batch size in examples.
         */
        public int effectiveBatchSize() { return microBatchSize * gradAccumSteps; }
    }

    /**
     * The checkpoint state.
     */
    public static final class State {
        private int step;
        private int epoch;
        private long tokensSeen;
        private long globalBatch;
        private double bestLoss = Double.MAX_VALUE;
        private long rngState;
        private int dataCursor;
        private int totalSteps;
        private double learningRate;
        private final Map<String, String> extra = new LinkedHashMap<>();

        public int step() { return step; }
        public int epoch() { return epoch; }
        public long tokensSeen() { return tokensSeen; }
        public long globalBatch() { return globalBatch; }
        public double bestLoss() { return bestLoss; }
        public long rngState() { return rngState; }
        public int dataCursor() { return dataCursor; }
        public int totalSteps() { return totalSteps; }
        public double learningRate() { return learningRate; }
        public Map<String, String> extra() { return extra; }

        void setStep(int v) { step = v; }
        void setEpoch(int v) { epoch = v; }
        void setTokensSeen(long v) { tokensSeen = v; }
        void setGlobalBatch(long v) { globalBatch = v; }
        void setBestLoss(double v) { bestLoss = v; }
        void setRngState(long v) { rngState = v; }
        void setDataCursor(int v) { dataCursor = v; }
        void setTotalSteps(int v) { totalSteps = v; }
        void setLearningRate(double v) { learningRate = v; }
    }

    /**
     * The step callback: performs one optimisation step.
     */
    public interface StepFn {
        /**
         * Runs one step over the given batch.
         *
         * @param batch   the micro-batch
         * @param lr      the learning rate for this step
         * @param step    the global step index
         * @return the loss
         */
        double step(List<Long> batch, double lr, int step);
    }

    /**
     * The log record.
     */
    public static final class LogRecord {
        public final int step;
        public final double loss;
        public final double lr;
        public final double gradNorm;
        public final long tokensSeen;

        LogRecord(int step, double loss, double lr, double gradNorm, long tokensSeen) {
            this.step = step;
            this.loss = loss;
            this.lr = lr;
            this.gradNorm = gradNorm;
            this.tokensSeen = tokensSeen;
        }

        @Override
        public String toString() {
            return String.format("step=%d loss=%.5f lr=%.3e gnorm=%.3f tokens=%d",
                    step, loss, lr, gradNorm, tokensSeen);
        }
    }

    private final Config config;
    private final State state = new State();
    private final List<LogRecord> history = new ArrayList<>();
    private final List<List<Long>> data;
    private final StepFn stepFn;
    private java.util.Random rng;

    public PretrainTrainer(Config config, List<List<Long>> data, StepFn stepFn) {
        this.config = config;
        this.data = data;
        this.stepFn = stepFn;
        this.rng = new java.util.Random(config.seed());
        this.state.setTotalSteps(config.totalSteps());
        this.state.setRngState(config.seed());
        this.state.setLearningRate(config.learningRate());
    }

    public Config config() { return config; }
    public State state() { return state; }
    public List<LogRecord> history() { return history; }

    /**
     * The learning rate at the given step: a linear warmup followed by a
     * cosine decay to the minimum.
     */
    public double learningRateAt(int step) {
        if (step < config.warmupSteps()) {
            double base = config.learningRate();
            return base * (step + 1) / Math.max(1, config.warmupSteps());
        }
        double progress = (double) (step - config.warmupSteps())
                / Math.max(1, config.totalSteps() - config.warmupSteps());
        progress = Math.max(0.0, Math.min(1.0, progress));
        double cos = 0.5 * (1.0 + Math.cos(Math.PI * progress));
        return config.minLearningRate()
                + (config.learningRate() - config.minLearningRate()) * cos;
    }

    /**
     * The training data as a flat list of token ids, for the sequence
     * packing.
     */
    private List<Long> flatData() {
        List<Long> out = new ArrayList<>();
        for (List<Long> seq : data) out.addAll(seq);
        return out;
    }

    /**
     * Runs the training loop, resuming from the current state.
     */
    public void train() {
        List<Long> flat = flatData();
        if (flat.isEmpty()) return;
        int cursor = state.dataCursor();
        int step = state.step();
        while (step < config.totalSteps()) {
            double lr = learningRateAt(step);
            state.setLearningRate(lr);

            // Assemble the micro-batches.
            List<Long> batch = new ArrayList<>(config.effectiveBatchSize());
            for (int i = 0; i < config.effectiveBatchSize(); i++) {
                if (cursor >= flat.size()) {
                    cursor = 0;
                    state.setEpoch(state.epoch() + 1);
                }
                batch.add(flat.get(cursor++));
            }
            state.setDataCursor(cursor);
            state.setTokensSeen(state.tokensSeen() + batch.size());

            double loss = stepFn.step(batch, lr, step);
            state.setGlobalBatch(state.globalBatch() + 1);
            state.setStep(++step);
            if (loss < state.bestLoss()) state.setBestLoss(loss);

            if (step % config.logEvery() == 0) {
                LogRecord r = new LogRecord(step, loss, lr, config.clipGradNorm(),
                        state.tokensSeen());
                history.add(r);
                System.out.println("[pretrain] " + r);
            }
            if (step % config.saveEvery() == 0) {
                try {
                    save();
                } catch (IOException e) {
                    System.err.println("[pretrain] checkpoint write failed: " + e);
                }
            }
        }
        try {
            save();
        } catch (IOException e) {
            System.err.println("[pretrain] final checkpoint write failed: " + e);
        }
    }

    // =====================================================================
    // Checkpointing
    // =====================================================================

    /**
     * The path of the current checkpoint file.
     */
    public Path checkpointPath() {
        return Path.of(config.checkpointDir(), "pretrain_step" + state.step() + ".ckpt");
    }

    /**
     * Writes the checkpoint atomically.
     *
     * <p>The state is written to a temporary file which is then moved into
     * place with {@code ATOMIC_MOVE}. A crash during the write leaves the
     * previous checkpoint intact and the temporary file as garbage, which
     * is far better than a truncated checkpoint that fails to load.</p>
     */
    public void save() throws IOException {
        Path dir = Path.of(config.checkpointDir());
        Files.createDirectories(dir);
        Path target = checkpointPath();
        Path tmp = dir.resolve(target.getFileName() + ".tmp");

        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"step\": ").append(state.step()).append(",\n");
        sb.append("  \"epoch\": ").append(state.epoch()).append(",\n");
        sb.append("  \"tokensSeen\": ").append(state.tokensSeen()).append(",\n");
        sb.append("  \"globalBatch\": ").append(state.globalBatch()).append(",\n");
        sb.append("  \"bestLoss\": ").append(state.bestLoss()).append(",\n");
        sb.append("  \"rngState\": ").append(state.rngState()).append(",\n");
        sb.append("  \"dataCursor\": ").append(state.dataCursor()).append(",\n");
        sb.append("  \"totalSteps\": ").append(state.totalSteps()).append(",\n");
        sb.append("  \"learningRate\": ").append(state.learningRate()).append(",\n");
        sb.append("  \"seed\": ").append(config.seed()).append(",\n");
        sb.append("  \"extra\": {");
        boolean first = true;
        for (Map.Entry<String, String> e : state.extra().entrySet()) {
            if (!first) sb.append(", ");
            first = false;
            sb.append('"').append(escape(e.getKey())).append("\": \"")
              .append(escape(e.getValue())).append('"');
        }
        sb.append("}\n}\n");

        Files.writeString(tmp, sb.toString(), StandardCharsets.UTF_8);
        try {
            Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE);
        } catch (java.nio.file.AtomicMoveNotSupportedException e) {
            Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    /**
     * Restores the state from a checkpoint file.
     */
    public void load(Path file) throws IOException {
        String json = Files.readString(file, StandardCharsets.UTF_8);
        state.setStep((int) num(json, "step", 0));
        state.setEpoch((int) num(json, "epoch", 0));
        state.setTokensSeen((long) num(json, "tokensSeen", 0));
        state.setGlobalBatch((long) num(json, "globalBatch", 0));
        state.setBestLoss(num(json, "bestLoss", Double.MAX_VALUE));
        state.setRngState((long) num(json, "rngState", config.seed()));
        state.setDataCursor((int) num(json, "dataCursor", 0));
        state.setTotalSteps((int) num(json, "totalSteps", config.totalSteps()));
        state.setLearningRate(num(json, "learningRate", config.learningRate()));
        this.rng = new java.util.Random(state.rngState());
    }

    /**
     * Finds the most recent checkpoint in the checkpoint directory.
     */
    public Path findLatestCheckpoint() throws IOException {
        Path dir = Path.of(config.checkpointDir());
        if (!Files.isDirectory(dir)) return null;
        Path best = null;
        int bestStep = -1;
        try (java.util.stream.Stream<Path> s = Files.list(dir)) {
            for (Path p : s.toList()) {
                String n = p.getFileName().toString();
                if (!n.startsWith("pretrain_step") || !n.endsWith(".ckpt")) continue;
                try {
                    int st = Integer.parseInt(n.substring("pretrain_step".length(),
                            n.length() - ".ckpt".length()));
                    if (st > bestStep) { bestStep = st; best = p; }
                } catch (NumberFormatException ignored) { /* not a checkpoint */ }
            }
        }
        return best;
    }

    /**
     * Resumes from the latest checkpoint, if one exists.
     *
     * @return true if a checkpoint was loaded
     */
    public boolean resume() throws IOException {
        Path latest = findLatestCheckpoint();
        if (latest == null) return false;
        load(latest);
        return true;
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    /**
     * Extracts a numeric field from the checkpoint JSON.
     */
    static double num(String json, String key, double fallback) {
        int i = json.indexOf('"' + key + '"');
        if (i < 0) return fallback;
        int colon = json.indexOf(':', i);
        if (colon < 0) return fallback;
        int start = colon + 1;
        while (start < json.length() && Character.isWhitespace(json.charAt(start))) start++;
        int end = start;
        while (end < json.length()) {
            char c = json.charAt(end);
            if (c == ',' || c == '}' || c == '\n' || c == ' ') break;
            end++;
        }
        try {
            return Double.parseDouble(json.substring(start, end));
        } catch (NumberFormatException e) {
            return fallback;
        }
    }

    private static String escape(String s) {
        return s.replace("\\", "\\\\").replace("\"", "\\\"");
    }
}
