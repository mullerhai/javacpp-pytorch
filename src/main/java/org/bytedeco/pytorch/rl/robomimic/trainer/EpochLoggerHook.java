/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's epoch logging hook.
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

import java.util.*;

/**
 * Hook for logging metrics at epoch boundaries.
 *
 * <p>
 * This hook provides comprehensive epoch-level logging including:
 * <ul>
 *   <li>Training and validation metrics</li>
 *   <li>Learning rate tracking</li>
 *   <li>Training time statistics</li>
 *   <li>Progress bar updates</li>
 * </ul>
 * </p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * BaseTrainer trainer = new MyTrainer(dataset, config);
 * trainer.registerHook(new EpochLoggerHook());
 * trainer.train();
 * }</pre>
 *
 * @see TrainerHook
 * @see BaseTrainer
 */
public class EpochLoggerHook implements TrainerHook {

    // ========== Configuration ==========

    /** Whether to show progress bar */
    private boolean showProgressBar = true;

    /** Whether to log to console */
    private boolean logToConsole = true;

    /** Metrics to highlight (displayed prominently) */
    private final Set<String> highlightMetrics;

    /** Metrics to hide from output */
    private final Set<String> hiddenMetrics;

    /** Metrics to log as rates (per second) */
    private final Set<String> rateMetrics;

    /** Decimal precision for displayed values */
    private int precision = 4;

    /** Maximum width for metric names */
    private int maxMetricNameWidth = 20;

    // ========== State ==========

    /** Reference to the trainer */
    private BaseTrainer trainer;

    /** Progress bar characters */
    private static final String PROGRESS_CHARS = "▏▎▍▌▋▊▉█▓▒░";
    private static final int PROGRESS_WIDTH = 30;

    /** Last logged epoch (for throttle) */
    private int lastLoggedEpoch = -1;

    /** Epochs between full logs (0 = every epoch) */
    private int logInterval = 0;

    // ========== Constructors ==========

    /**
     * Create a new epoch logger hook with default settings.
     */
    public EpochLoggerHook() {
        this.highlightMetrics = new HashSet<>();
        this.hiddenMetrics = new HashSet<>();
        this.rateMetrics = new HashSet<>();

        // Default highlight metrics
        highlightMetrics.add("loss");
        highlightMetrics.add("accuracy");
        highlightMetrics.add("error");
        highlightMetrics.add("reward");

        // Default hidden metrics (internal)
        hiddenMetrics.add("epoch");
        hiddenMetrics.add("epoch_step");
        hiddenMetrics.add("total_steps");
        hiddenMetrics.add("epoch_time");
        hiddenMetrics.add("total_time");
        hiddenMetrics.add("learning_rate");

        // Default rate metrics
        rateMetrics.add("steps_per_second");
        rateMetrics.add("samples_per_second");
    }

    /**
     * Create a new epoch logger hook with custom settings.
     *
     * @param showProgressBar Whether to show progress bar
     * @param logToConsole    Whether to log to console
     */
    public EpochLoggerHook(boolean showProgressBar, boolean logToConsole) {
        this();
        this.showProgressBar = showProgressBar;
        this.logToConsole = logToConsole;
    }

    // ========== Configuration Methods ==========

    /**
     * Set whether to show progress bar.
     *
     * @param show Whether to show progress bar
     * @return This hook for chaining
     */
    public EpochLoggerHook setShowProgressBar(boolean show) {
        this.showProgressBar = show;
        return this;
    }

    /**
     * Set whether to log to console.
     *
     * @param log Whether to log to console
     * @return This hook for chaining
     */
    public EpochLoggerHook setLogToConsole(boolean log) {
        this.logToConsole = log;
        return this;
    }

    /**
     * Set the decimal precision for displayed values.
     *
     * @param precision Number of decimal places
     * @return This hook for chaining
     */
    public EpochLoggerHook setPrecision(int precision) {
        this.precision = Math.max(0, precision);
        return this;
    }

    /**
     * Add a metric to highlight.
     *
     * @param metric Metric name (supports partial matching)
     * @return This hook for chaining
     */
    public EpochLoggerHook addHighlightMetric(String metric) {
        highlightMetrics.add(metric);
        return this;
    }

    /**
     * Add a metric to hide from output.
     *
     * @param metric Metric name pattern
     * @return This hook for chaining
     */
    public EpochLoggerHook addHiddenMetric(String metric) {
        hiddenMetrics.add(metric);
        return this;
    }

    /**
     * Set the log interval (epochs between full logs).
     *
     * @param interval Log interval (0 = every epoch)
     * @return This hook for chaining
     */
    public EpochLoggerHook setLogInterval(int interval) {
        this.logInterval = interval;
        return this;
    }

    // ========== TrainerHook Implementation ==========

    @Override
    public String[] getEvents() {
        return new String[]{
            TrainerHook.ON_EPOCH_START,
            TrainerHook.ON_EPOCH_END,
            TrainerHook.ON_TRAIN_BEGIN,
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
    }

    @Override
    public void execute(String event, Object data) {
        switch (event) {
            case TrainerHook.ON_TRAIN_BEGIN:
                onTrainBegin();
                break;
            case TrainerHook.ON_EPOCH_START:
                onEpochStart();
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
     * Handle training start.
     */
    @SuppressWarnings("unchecked")
    private void onTrainBegin() {
        if (!logToConsole) {
            return;
        }

        TrainerConfig config = trainer.getConfig();
        System.out.println();
        System.out.println("=" .repeat(60));
        System.out.println("Starting Training");
        System.out.println("=".repeat(60));
        System.out.printf("Epochs:        %d%n", config.getnEpochs());
        System.out.printf("Steps/Epoch:   %d%n", config.getnStepsPerEpoch());
        System.out.printf("Batch Size:    %d%n", config.getBatchSize());
        System.out.printf("Learning Rate: %.6f%n", config.getOptimizerLearningRate());
        System.out.printf("LR Schedule:   %s%n", config.getLrSchedule());
        System.out.printf("Checkpoint:    %s%n", config.isSaveCheckpoint() ?
            "every " + config.getSaveCheckpointEvery() + " epochs" : "disabled");
        System.out.printf("Early Stop:    %s%n", config.isEarlyStopping() ?
            "patience=" + config.getEarlyStoppingPatience() : "disabled");
        System.out.println("=".repeat(60));
        System.out.println();

        // Print header
        printEpochHeader();
    }

    /**
     * Handle epoch start.
     */
    private void onEpochStart() {
        if (showProgressBar && logToConsole) {
            int epoch = trainer.getEpoch();
            int totalEpochs = trainer.getConfig().getnEpochs();

            // Clear line and print progress bar
            String progressBar = getProgressBar(epoch, totalEpochs);
            System.out.print("\r" + progressBar);
            System.out.flush();
        }
    }

    /**
     * Handle epoch end.
     */
    @SuppressWarnings("unchecked")
    private void onEpochEnd(Object data) {
        if (!logToConsole) {
            return;
        }

        // Check log interval
        int epoch = trainer.getEpoch();
        if (logInterval > 0 && epoch % logInterval != 0 && epoch != trainer.getConfig().getnEpochs() - 1) {
            return;
        }

        Map<String, Double> metrics = (data instanceof Map) ?
            (Map<String, Double>) data : new HashMap<>();

        printEpochSummary(epoch, metrics);
        lastLoggedEpoch = epoch;
    }

    /**
     * Handle training end.
     */
    private void onTrainEnd() {
        if (!logToConsole) {
            return;
        }

        System.out.println();
        System.out.println("=" .repeat(60));
        System.out.println("Training Complete");
        System.out.println("=".repeat(60));

        // Print summary statistics
        List<Map<String, Double>> history = trainer.getLogHistory();
        if (!history.isEmpty()) {
            Map<String, Double> best = findBestEpoch(history);
            if (best != null) {
                int bestEpoch = best.get("epoch").intValue();
                System.out.printf("Best Epoch:    %d%n", bestEpoch + 1);
                System.out.printf("Best Val Loss: %.6f%n", best.get("val_loss"));
            }
        }

        System.out.printf("Total Time:    %.2f seconds%n",
            trainer.getTrainingTimeMs() / 1000.0);
        System.out.println("=".repeat(60));
        System.out.println();
    }

    // ========== Output Methods ==========

    /**
     * Print epoch header.
     */
    private void printEpochHeader() {
        if (!logToConsole) {
            return;
        }

        StringBuilder sb = new StringBuilder();
        sb.append(String.format("%-6s", "Epoch"));
        sb.append(" | ");
        sb.append(String.format("%-10s", "Progress"));
        sb.append(" | ");
        sb.append(String.format("%-12s", "Train Loss"));
        sb.append(" | ");
        sb.append(String.format("%-12s", "Val Loss"));
        sb.append(" | ");
        sb.append(String.format("%-8s", "LR"));
        sb.append(" | ");
        sb.append(String.format("%-8s", "Time"));

        System.out.println(sb.toString());
        System.out.println("-".repeat(80));
    }

    /**
     * Print epoch summary.
     */
    @SuppressWarnings("unchecked")
    private void printEpochSummary(int epoch, Map<String, Double> metrics) {
        if (!logToConsole) {
            return;
        }

        TrainerConfig config = trainer.getConfig();
        int totalEpochs = config.getnEpochs();

        // Extract key metrics
        Double trainLoss = getMetricValue(metrics, "loss", "train_loss");
        Double valLoss = getMetricValue(metrics, "val_loss", "validation_loss");
        Double lr = metrics.get("learning_rate");
        Double epochTime = metrics.get("epoch_time");

        // Build output string
        StringBuilder sb = new StringBuilder();
        sb.append(String.format("%-6d", epoch + 1));
        sb.append(" | ");
        sb.append(getProgressBar(epoch, totalEpochs));
        sb.append(" | ");

        // Training loss
        if (trainLoss != null) {
            sb.append(String.format("%-12.4f", trainLoss));
        } else {
            sb.append(String.format("%-12s", "-"));
        }
        sb.append(" | ");

        // Validation loss
        if (valLoss != null) {
            sb.append(String.format("%-12.4f", valLoss));
        } else {
            sb.append(String.format("%-12s", "-"));
        }
        sb.append(" | ");

        // Learning rate
        if (lr != null) {
            sb.append(String.format("%-8.2e", lr));
        } else {
            sb.append(String.format("%-8s", "-"));
        }
        sb.append(" | ");

        // Time
        if (epochTime != null) {
            sb.append(String.format("%-7.1fs", epochTime / 1000.0));
        } else {
            sb.append(String.format("%-8s", "-"));
        }

        System.out.println();
        System.out.println(sb.toString());
    }

    /**
     * Get a progress bar string.
     */
    private String getProgressBar(int epoch, int totalEpochs) {
        if (!showProgressBar) {
            return String.format("%d/%d", epoch + 1, totalEpochs);
        }

        double progress = (double) (epoch + 1) / totalEpochs;
        int filled = (int) (progress * PROGRESS_WIDTH);
        int partial = (int) ((progress * PROGRESS_WIDTH - filled) * 10);

        StringBuilder sb = new StringBuilder();
        sb.append("[");
        for (int i = 0; i < filled; i++) {
            sb.append("█");
        }
        if (partial > 0 && filled < PROGRESS_WIDTH) {
            sb.append(PROGRESS_CHARS.charAt(Math.min(partial, PROGRESS_CHARS.length() - 1)));
        }
        for (int i = filled + (partial > 0 ? 1 : 0); i < PROGRESS_WIDTH; i++) {
            sb.append(" ");
        }
        sb.append("] ");
        sb.append(String.format("%5.1f%%", progress * 100));

        return sb.toString();
    }

    /**
     * Get metric value by checking multiple possible keys.
     */
    private Double getMetricValue(Map<String, Double> metrics, String... keys) {
        for (String key : keys) {
            Double value = metrics.get(key);
            if (value != null) {
                return value;
            }
        }
        return null;
    }

    /**
     * Find the best epoch from log history.
     */
    private Map<String, Double> findBestEpoch(List<Map<String, Double>> history) {
        if (history.isEmpty()) {
            return null;
        }

        String bestMetric = trainer.getConfig().getBestMetric();
        boolean higherIsBetter = trainer.getConfig().isBestMetricHigherIsBetter();

        Map<String, Double> best = null;
        Double bestValue = higherIsBetter ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;

        for (Map<String, Double> epochData : history) {
            Double value = epochData.get(bestMetric);
            if (value != null) {
                boolean isBetter = higherIsBetter ? value > bestValue : value < bestValue;
                if (isBetter) {
                    best = epochData;
                    bestValue = value;
                }
            }
        }

        return best;
    }

    // ========== Interface Methods ==========

    @Override
    public String getName() {
        return "EpochLoggerHook";
    }

    @Override
    public String getDescription() {
        return "Logs training progress and metrics at epoch boundaries";
    }
}
