/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's checkpoint hook.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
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
package org.bytedeco.pytorch.rl.robomimic.trainer;

import java.io.*;
import java.nio.file.*;
import java.text.SimpleDateFormat;
import java.util.*;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Hook for saving model checkpoints during training.
 *
 * <p>
 * This hook handles periodic checkpoint saving with support for:
 * <ul>
 *   <li>Regular checkpoints every N epochs</li>
 *   <li>Best model checkpoints based on validation metrics</li>
 *   <li>Checkpoint retention policies (keep last N)</li>
 *   <li>Custom checkpoint metadata</li>
 * </ul>
 * </p>
 *
 * <h2>Checkpoint Format</h2>
 *
 * <p>
 * Checkpoints are saved as ZIP files containing:
 * <ul>
 *   <li>{@code model.pt} - Model state dictionary</li>
 *   <li>{@code optimizer.pt} - Optimizer state (optional)</li>
 *   <li>{@code trainer_state.json} - Training state metadata</li>
 * </ul>
 * </p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Save checkpoints every 10 epochs
 * CheckpointHook checkpointHook = new CheckpointHook("checkpoints");
 * checkpointHook.setSaveEvery(10);
 *
 * // Save best model based on validation loss
 * checkpointHook.setSaveBest(true);
 * checkpointHook.setBestMetric("val_loss");
 *
 * trainer.registerHook(checkpointHook);
 * }</pre>
 *
 * @see TrainerHook
 * @see BaseTrainer
 */
public class CheckpointHook implements TrainerHook {

    // ========== Configuration ==========

    /** Directory for saving checkpoints */
    private final String checkpointDir;

    /** Prefix for checkpoint file names */
    private String checkpointPrefix = "checkpoint";

    /** Save checkpoint every N epochs (-1 to disable) */
    private int saveEvery = 50;

    /** Save best model checkpoint */
    private boolean saveBest = true;

    /** Best metric to track */
    private String bestMetric = "val_loss";

    /** Whether higher is better for best metric */
    private boolean bestMetricHigherIsBetter = false;

    /** Keep only last N checkpoints (-1 to keep all) */
    private int keepLastN = -1;

    /** Include optimizer state in checkpoint */
    private boolean saveOptimizer = true;

    /** Include trainer state in checkpoint */
    private boolean saveTrainerState = true;

    /** Compress checkpoints */
    private boolean compress = true;

    /** Custom metadata to include in checkpoints */
    private Map<String, String> customMetadata;

    // ========== State ==========

    /** Reference to the trainer */
    private BaseTrainer trainer;

    /** Best metric value achieved */
    private double bestMetricValue = Double.MAX_VALUE;

    /** Epoch when best metric was achieved */
    private int bestMetricEpoch = -1;

    /** Counter for checkpoint numbering */
    private final AtomicInteger checkpointCount = new AtomicInteger(0);

    /** Path to the current best checkpoint */
    private String bestCheckpointPath;

    /** Paths of recent checkpoints (for retention policy) */
    private final Deque<String> recentCheckpoints = new ArrayDeque<>();

    // ========== Constructors ==========

    /**
     * Create a new checkpoint hook.
     *
     * @param checkpointDir Directory for saving checkpoints
     */
    public CheckpointHook(String checkpointDir) {
        this.checkpointDir = checkpointDir;
        this.customMetadata = new HashMap<>();
    }

    /**
     * Create a new checkpoint hook with custom prefix.
     *
     * @param checkpointDir   Directory for saving checkpoints
     * @param checkpointPrefix Prefix for checkpoint files
     */
    public CheckpointHook(String checkpointDir, String checkpointPrefix) {
        this.checkpointDir = checkpointDir;
        this.checkpointPrefix = checkpointPrefix;
        this.customMetadata = new HashMap<>();
    }

    // ========== Configuration Methods ==========

    /**
     * Set checkpoint save interval.
     *
     * @param every Save every N epochs
     * @return This hook for chaining
     */
    public CheckpointHook setSaveEvery(int every) {
        this.saveEvery = every;
        return this;
    }

    /**
     * Set whether to save best model.
     *
     * @param saveBest Whether to save best model
     * @return This hook for chaining
     */
    public CheckpointHook setSaveBest(boolean saveBest) {
        this.saveBest = saveBest;
        return this;
    }

    /**
     * Set the metric to track for best model.
     *
     * @param metric Metric name
     * @return This hook for chaining
     */
    public CheckpointHook setBestMetric(String metric) {
        this.bestMetric = metric;
        return this;
    }

    /**
     * Set whether higher is better for best metric.
     *
     * @param higherIsBetter Whether higher is better
     * @return This hook for chaining
     */
    public CheckpointHook setBestMetricHigherIsBetter(boolean higherIsBetter) {
        this.bestMetricHigherIsBetter = higherIsBetter;
        return this;
    }

    /**
     * Set checkpoint retention count.
     *
     * @param keepLastN Keep last N checkpoints (-1 for all)
     * @return This hook for chaining
     */
    public CheckpointHook setKeepLastN(int keepLastN) {
        this.keepLastN = keepLastN;
        return this;
    }

    /**
     * Set whether to save optimizer state.
     *
     * @param saveOptimizer Whether to save optimizer
     * @return This hook for chaining
     */
    public CheckpointHook setSaveOptimizer(boolean saveOptimizer) {
        this.saveOptimizer = saveOptimizer;
        return this;
    }

    /**
     * Set whether to save trainer state.
     *
     * @param saveTrainerState Whether to save trainer state
     * @return This hook for chaining
     */
    public CheckpointHook setSaveTrainerState(boolean saveTrainerState) {
        this.saveTrainerState = saveTrainerState;
        return this;
    }

    /**
     * Set whether to compress checkpoints.
     *
     * @param compress Whether to compress
     * @return This hook for chaining
     */
    public CheckpointHook setCompress(boolean compress) {
        this.compress = compress;
        return this;
    }

    /**
     * Add custom metadata to include in checkpoints.
     *
     * @param key   Metadata key
     * @param value Metadata value
     * @return This hook for chaining
     */
    public CheckpointHook addMetadata(String key, String value) {
        customMetadata.put(key, value);
        return this;
    }

    // ========== TrainerHook Implementation ==========

    @Override
    public String[] getEvents() {
        return new String[]{
            TrainerHook.ON_TRAIN_BEGIN,
            TrainerHook.ON_EPOCH_END,
            TrainerHook.ON_TRAIN_END
        };
    }

    @Override
    public void setTrainer(BaseTrainer trainer) {
        this.trainer = trainer;
    }

    @Override
    public void initialize(BaseTrainer trainer) {
        this.trainer = trainer;

        // Create checkpoint directory
        try {
            Files.createDirectories(Paths.get(checkpointDir));
        } catch (IOException e) {
            System.err.println("Failed to create checkpoint directory: " + e.getMessage());
        }

        // Initialize best metric
        bestMetricValue = bestMetricHigherIsBetter ?
            Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
    }

    @Override
    public void execute(String event, Object data) {
        switch (event) {
            case TrainerHook.ON_TRAIN_BEGIN:
                onTrainBegin();
                break;
            case TrainerHook.ON_EPOCH_END:
                onEpochEnd(data);
                break;
            case TrainerHook.ON_TRAIN_END:
                onTrainEnd();
                break;
        }
    }

    // ========== Event Handlers ==========

    /**
     * Handle training start - save initial checkpoint.
     */
    private void onTrainBegin() {
        // Optionally save initial checkpoint
        // saveCheckpoint("init", false);
    }

    /**
     * Handle epoch end - save checkpoint if needed.
     */
    @SuppressWarnings("unchecked")
    private void onEpochEnd(Object data) {
        int epoch = trainer.getEpoch();

        // Check if we should save a regular checkpoint
        if (saveEvery > 0 && epoch > 0 && epoch % saveEvery == 0) {
            saveCheckpoint("epoch_" + (epoch + 1), false);
        }

        // Check if we should save best model
        if (saveBest && data instanceof Map) {
            Map<String, Double> metrics = (Map<String, Double>) data;
            checkAndSaveBest(metrics, epoch);
        }
    }

    /**
     * Handle training end - save final checkpoint.
     */
    private void onTrainEnd() {
        // Save final checkpoint
        saveCheckpoint("final", false);

        System.out.println("CheckpointHook: Training complete. Checkpoints saved to: " + checkpointDir);
    }

    // ========== Checkpoint Logic ==========

    /**
     * Check if current metrics are the best and save if so.
     */
    private void checkAndSaveBest(Map<String, Double> metrics, int epoch) {
        Double currentMetric = metrics.get(bestMetric);
        if (currentMetric == null) {
            return;
        }

        boolean isBetter = bestMetricHigherIsBetter ?
            currentMetric > bestMetricValue :
            currentMetric < bestMetricValue;

        if (isBetter || bestMetricEpoch < 0) {
            bestMetricValue = currentMetric;
            bestMetricEpoch = epoch;

            // Save best checkpoint
            saveCheckpoint("best", true);

            System.out.printf("CheckpointHook: New best %s = %.6f at epoch %d%n",
                bestMetric, bestMetricValue, epoch + 1);
        }
    }

    /**
     * Save a checkpoint.
     *
     * @param suffix     Checkpoint suffix (e.g., "epoch_100", "best")
     * @param isBest     Whether this is the best model checkpoint
     */
    private void saveCheckpoint(String suffix, boolean isBest) {
        if (trainer == null) {
            return;
        }

        // Generate checkpoint path
        String checkpointName = String.format("%s_%s_%03d",
            checkpointPrefix, suffix, checkpointCount.incrementAndGet());
        String checkpointPath = Paths.get(checkpointDir, checkpointName).toString();

        try {
            // Create checkpoint metadata
            Map<String, Object> checkpointData = new LinkedHashMap<>();

            // Add model state
            Map<String, Object> modelState = trainer.getModelStateDict();
            if (!modelState.isEmpty()) {
                checkpointData.put("model_state_dict", modelState);
            }

            // Add trainer state
            if (saveTrainerState) {
                Map<String, Object> trainerState = new LinkedHashMap<>();
                trainerState.put("epoch", trainer.getEpoch());
                trainerState.put("total_steps", trainer.getTotalSteps());
                trainerState.put("best_metric", bestMetricValue);
                trainerState.put("best_metric_epoch", bestMetricEpoch);
                trainerState.put("config", trainer.getConfig().toMap());
                checkpointData.put("trainer_state", trainerState);
            }

            // Add optimizer state (if available)
            if (saveOptimizer && !trainer.getOptimizerStateDict().isEmpty()) {
                checkpointData.put("optimizer_state_dict", trainer.getOptimizerStateDict());
            }

            // Add metadata
            Map<String, Object> metadata = new LinkedHashMap<>();
            metadata.put("timestamp", System.currentTimeMillis());
            metadata.put("date", new SimpleDateFormat("yyyy-MM-dd HH:mm:ss").format(new Date()));
            metadata.put("epoch", trainer.getEpoch());
            metadata.put("total_steps", trainer.getTotalSteps());
            metadata.put("is_best", isBest);

            // Add custom metadata
            metadata.putAll(customMetadata);

            checkpointData.put("metadata", metadata);

            // Write checkpoint file
            writeCheckpointFile(checkpointPath, checkpointData);

            // Track for retention policy
            recentCheckpoints.addLast(checkpointPath);

            // Update best checkpoint path
            if (isBest) {
                if (bestCheckpointPath != null) {
                    // Remove old best marker
                    Path oldBest = Paths.get(bestCheckpointPath + ".best");
                    if (Files.exists(oldBest)) {
                        Files.deleteIfExists(oldBest);
                    }
                }
                bestCheckpointPath = checkpointPath;
                // Create marker file
                Files.createFile(Paths.get(bestCheckpointPath + ".best"));
            }

            // Apply retention policy
            applyRetentionPolicy();

            System.out.printf("CheckpointHook: Saved checkpoint %s%n", checkpointName);

        } catch (Exception e) {
            System.err.println("CheckpointHook: Failed to save checkpoint: " + e.getMessage());
            if (trainer.getConfig().isDebug()) {
                e.printStackTrace();
            }
        }
    }

    /**
     * Write checkpoint data to file.
     */
    private void writeCheckpointFile(String path, Map<String, Object> data) throws IOException {
        Path checkpointPath = Paths.get(path);

        if (compress && path.endsWith(".gz")) {
            // Write compressed checkpoint
            try (OutputStream fos = Files.newOutputStream(checkpointPath);
                 OutputStream gzos = new java.util.zip.GZIPOutputStream(fos);
                 OutputStreamWriter writer = new OutputStreamWriter(gzos)) {
                writeJson(writer, data);
            }
        } else {
            // Write regular checkpoint
            String fullPath = path;
            if (compress && !path.endsWith(".gz")) {
                fullPath = path + ".gz";
            }
            try (OutputStream fos = Files.newOutputStream(Paths.get(fullPath));
                 OutputStream gzos = new java.util.zip.GZIPOutputStream(fos);
                 OutputStreamWriter writer = new OutputStreamWriter(gzos)) {
                writeJson(writer, data);
            }
        }
    }

    /**
     * Write data as JSON.
     */
    private void writeJson(Writer writer, Object data) throws IOException {
        writeJsonValue(writer, data, 0);
        writer.flush();
    }

    /**
     * Write JSON value with proper formatting.
     */
    @SuppressWarnings("unchecked")
    private void writeJsonValue(Writer writer, Object value, int indent) throws IOException {
        String indentStr = "  ".repeat(indent);

        if (value == null) {
            writer.write("null");
        } else if (value instanceof Number) {
            writer.write(value.toString());
        } else if (value instanceof Boolean) {
            writer.write(value.toString());
        } else if (value instanceof String) {
            writer.write("\"" + escapeJson((String) value) + "\"");
        } else if (value instanceof Map) {
            writer.write("{\n");
            Map<String, Object> map = (Map<String, Object>) value;
            boolean first = true;
            for (Map.Entry<String, Object> entry : map.entrySet()) {
                if (!first) {
                    writer.write(",\n");
                }
                writer.write(indentStr + "  \"" + escapeJson(entry.getKey()) + "\": ");
                writeJsonValue(writer, entry.getValue(), indent + 1);
                first = false;
            }
            writer.write("\n" + indentStr + "}");
        } else if (value instanceof Collection) {
            writer.write("[\n");
            Collection<?> coll = (Collection<?>) value;
            boolean first = true;
            for (Object item : coll) {
                if (!first) {
                    writer.write(",\n");
                }
                writer.write(indentStr + "  ");
                writeJsonValue(writer, item, indent + 1);
                first = false;
            }
            writer.write("\n" + indentStr + "]");
        } else if (value instanceof double[]) {
            writer.write("[");
            double[] arr = (double[]) value;
            for (int i = 0; i < arr.length; i++) {
                if (i > 0) writer.write(", ");
                writer.write(Double.toString(arr[i]));
            }
            writer.write("]");
        } else if (value instanceof int[]) {
            writer.write("[");
            int[] arr = (int[]) value;
            for (int i = 0; i < arr.length; i++) {
                if (i > 0) writer.write(", ");
                writer.write(Integer.toString(arr[i]));
            }
            writer.write("]");
        } else {
            writer.write("\"" + escapeJson(value.toString()) + "\"");
        }
    }

    /**
     * Escape string for JSON.
     */
    private String escapeJson(String s) {
        if (s == null) return "";
        return s.replace("\\", "\\\\")
                 .replace("\"", "\\\"")
                 .replace("\n", "\\n")
                 .replace("\r", "\\r")
                 .replace("\t", "\\t");
    }

    /**
     * Apply checkpoint retention policy.
     */
    private void applyRetentionPolicy() {
        if (keepLastN <= 0 || recentCheckpoints.size() <= keepLastN) {
            return;
        }

        // Remove old checkpoints
        while (recentCheckpoints.size() > keepLastN) {
            String oldPath = recentCheckpoints.removeFirst();
            deleteCheckpoint(oldPath);
        }
    }

    /**
     * Delete a checkpoint.
     */
    private void deleteCheckpoint(String path) {
        try {
            Path checkpointPath = Paths.get(path);
            Files.deleteIfExists(checkpointPath);

            // Also delete .best marker if exists
            Files.deleteIfExists(Paths.get(path + ".best"));

            System.out.println("CheckpointHook: Deleted old checkpoint: " + path);
        } catch (IOException e) {
            System.err.println("CheckpointHook: Failed to delete checkpoint: " + e.getMessage());
        }
    }

    // ========== Public Methods ==========

    /**
     * Manually trigger a checkpoint save.
     *
     * @param name Checkpoint name
     */
    public void save(String name) {
        saveCheckpoint(name, false);
    }

    /**
     * Get the path to the best checkpoint.
     *
     * @return Path to best checkpoint, or null if not saved
     */
    public String getBestCheckpointPath() {
        return bestCheckpointPath;
    }

    /**
     * Get the checkpoint directory.
     *
     * @return Checkpoint directory path
     */
    public String getCheckpointDir() {
        return checkpointDir;
    }

    // ========== Interface Methods ==========

    @Override
    public String getName() {
        return "CheckpointHook";
    }

    @Override
    public String getDescription() {
        return String.format("Saves model checkpoints every %d epochs (best: %s)",
            saveEvery > 0 ? saveEvery : "disabled", bestMetric);
    }

    @Override
    public void cleanup(BaseTrainer trainer) {
        // Close any open resources
    }
}
