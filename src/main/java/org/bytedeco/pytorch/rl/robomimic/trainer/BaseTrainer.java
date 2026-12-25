/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's BaseTrainer.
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
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Abstract base class for all trainers in the robomimic framework.
 *
 * <p>
 * This class provides the core training loop infrastructure, including:
 * <ul>
 *   <li>Epoch and step management</li>
 *   <li>Hook system for extensibility</li>
 *   <li>Metrics tracking and logging</li>
 *   <li>Checkpoint saving and loading</li>
 *   <li>Early stopping support</li>
 *   <li>Learning rate scheduling</li>
 * </ul>
 * </p>
 *
 * <h2>Subclassing</h2>
 *
 * <p>
 * Concrete trainers should implement the following abstract methods:
 * <ul>
 *   <li>{@link #trainOnBatch(Object)} - Execute one training step</li>
 *   <li>{@link #validateEpoch()} - Compute validation metrics</li>
 *   <li>{@link #saveModelState(String)} - Save model to a path</li>
 *   <li>{@link #loadModelState(String)} - Load model from a path</li>
 * </ul>
 * </p>
 *
 * <h2>Usage Example</h2>
 *
 * <pre>{@code
 * BaseTrainer trainer = new MyTrainer(dataset, config);
 * trainer.registerHook(new EpochLoggerHook());
 * trainer.registerHook(new CheckpointHook("/path/to/checkpoints"));
 * trainer.registerHook(new EarlyStoppingHook("val_loss", 0.001));
 * trainer.train();
 * }</pre>
 *
 * @see AlgoTrainer
 * @see TrainerHook
 * @see TrainerConfig
 */
public abstract class BaseTrainer {

    // ========== State Fields ==========

    /** Current epoch number (0-indexed) */
    protected int epoch;

    /** Current step within the current epoch */
    protected int epochStep;

    /** Total number of steps taken across all epochs */
    protected int totalSteps;

    /** Whether training has been stopped */
    protected boolean shouldStop;

    /** Reason for stopping (if applicable) */
    protected String stopReason;

    /** Start time of training in milliseconds */
    protected long trainingStartTime;

    /** Start time of current epoch in milliseconds */
    protected long epochStartTime;

    /** Whether training has completed */
    protected final AtomicBoolean trainingComplete = new AtomicBoolean(false);

    // ========== Configuration ==========

    /** Training configuration */
    protected final TrainerConfig config;

    // ========== Hooks ==========

    /** Registered training hooks */
    protected final List<TrainerHook> hooks;

    /** Hooks to run before/after specific events */
    protected final Map<String, List<TrainerHook>> hookMap;

    // ========== Metrics and Logging ==========

    /** Training metrics for the current epoch */
    protected final Map<String, Double> epochMetrics;

    /** Validation metrics for the current epoch */
    protected final Map<String, Double> validationMetrics;

    /** Best validation metric achieved */
    protected double bestValidationMetric;

    /** Epoch when best metric was achieved */
    protected int bestValidationEpoch;

    /** Log history for all epochs */
    protected final List<Map<String, Double>> logHistory;

    /** Current training logger */
    protected TrainingLogger logger;

    /** Learning rate scheduler */
    protected LearningRateScheduler lrScheduler;

    // ========== State Management ==========

    /** Model state for checkpointing */
    protected Map<String, Object> modelState;

    /** Optimizer state for checkpointing */
    protected Map<String, Object> optimizerState;

    /** Current learning rate */
    protected double currentLearningRate;

    /** Whether to skip validation this epoch */
    protected boolean skipValidation;

    // ========== Constructor ==========

    /**
     * Create a new base trainer.
     *
     * @param config Training configuration
     */
    protected BaseTrainer(TrainerConfig config) {
        this.config = config;
        this.hooks = new ArrayList<>();
        this.hookMap = new HashMap<>();
        this.epochMetrics = new HashMap<>();
        this.validationMetrics = new HashMap<>();
        this.logHistory = new ArrayList<>();
        this.bestValidationMetric = Double.MAX_VALUE;
        this.bestValidationEpoch = -1;
        this.epoch = 0;
        this.epochStep = 0;
        this.totalSteps = 0;
        this.shouldStop = false;
        this.stopReason = null;
        this.currentLearningRate = config.getOptimizerLearningRate();

        // Initialize hook maps
        for (String event : TrainerHook.TRAINING_EVENTS) {
            hookMap.put(event, new ArrayList<>());
        }

        // Initialize learning rate scheduler
        this.lrScheduler = createLearningRateScheduler();

        // Initialize model state storage
        this.modelState = new HashMap<>();
        this.optimizerState = new HashMap<>();
    }

    // ========== Abstract Methods ==========

    /**
     * Train on a single batch.
     *
     * <p>
     * Subclasses must implement this method to define the training logic
     * for a single batch of data.
     * </p>
     *
     * @param batch The training batch (implementation-specific type)
     * @return Map of metric names to values
     */
    public abstract Map<String, Double> trainOnBatch(Object batch);

    /**
     * Run validation for the current epoch.
     *
     * <p>
     * Subclasses should implement this to compute validation metrics
     * on a held-out validation set.
     * </p>
     *
     * @return Map of validation metric names to values
     */
    public abstract Map<String, Double> validateEpoch();

    /**
     * Save model state to the specified path.
     *
     * <p>
     * Subclasses must implement this to save their model parameters
     * and any other necessary state.
     * </p>
     *
     * @param path The file path to save to
     * @throws Exception if saving fails
     */
    public abstract void saveModelState(String path) throws Exception;

    /**
     * Load model state from the specified path.
     *
     * <p>
     * Subclasses must implement this to load model parameters
     * and any other necessary state.
     * </p>
     *
     * @param path The file path to load from
     * @throws Exception if loading fails
     */
    public abstract void loadModelState(String path) throws Exception;

    /**
     * Get the current model as a state dictionary.
     *
     * <p>
     * Subclasses should override this to return a map containing
     * the model parameters.
     * </p>
     *
     * @return Map of parameter names to values
     */
    public Map<String, Object> getModelStateDict() {
        return new HashMap<>();
    }

    /**
     * Load model state from a state dictionary.
     *
     * <p>
     * Subclasses can override this to load model parameters from
     * a state dictionary.
     * </p>
     *
     * @param stateDict Map of parameter names to values
     */
    public void loadStateDict(Map<String, Object> stateDict) {
        // Default implementation does nothing
        // Subclasses should override as needed
    }

    // ========== Training Loop ==========

    /**
     * Run the complete training loop.
     *
     * <p>
     * This method orchestrates the entire training process:
     * <ol>
     *   <li>Initialize training environment</li>
     *   <li>Run hooks for training start</li>
     *   <li>Loop through epochs, running training steps</li>
     *   <li>Run hooks for epoch boundaries</li>
     *   <li>Handle validation, checkpointing, early stopping</li>
     *   <li>Run hooks for training end</li>
     * </ol>
     * </p>
     *
     * @throws Exception if training fails
     */
    public void train() throws Exception {
        // ========== Pre-Training Setup ==========
        if (config.isPrintConfig()) {
            System.out.println("Training Configuration:");
            System.out.println(config);
            System.out.println();
        }

        trainingStartTime = System.currentTimeMillis();
        trainingComplete.set(false);

        // Run pre-training hooks
        runHook(TrainerHook.ON_TRAIN_BEGIN);

        // Initialize logger
        logger = new TrainingLogger(config);

        // ========== Main Training Loop ==========
        try {
            for (epoch = 0; epoch < config.getnEpochs(); epoch++) {
                if (shouldStop) {
                    break;
                }

                // Record epoch start time
                epochStartTime = System.currentTimeMillis();
                epochStep = 0;

                // Run pre-epoch hooks
                runHook(TrainerHook.ON_EPOCH_START);

                // Clear epoch metrics
                epochMetrics.clear();

                // ========== Training Steps ==========
                int stepsThisEpoch = 0;
                int maxSteps = config.getnStepsPerEpoch();

                while (epochStep < maxSteps) {
                    if (shouldStop || (config.getMaxTrainSteps() > 0 && totalSteps >= config.getMaxTrainSteps())) {
                        shouldStop = true;
                        break;
                    }

                    // Run pre-step hooks
                    runHook(TrainerHook.ON_STEP_START);

                    // Execute training step
                    try {
                        Object batch = getNextBatch();
                        Map<String, Double> batchMetrics = trainOnBatch(batch);

                        // Aggregate batch metrics
                        aggregateMetrics(epochMetrics, batchMetrics);

                        // Increment counters
                        epochStep++;
                        totalSteps++;

                        // Run post-step hooks
                        runHook(TrainerHook.ON_STEP_END, batchMetrics);

                        stepsThisEpoch++;

                    } catch (Exception e) {
                        // Log error and continue training
                        System.err.println("Error in training step: " + e.getMessage());
                        if (config.isDebug()) {
                            e.printStackTrace();
                        }
                        runHook(TrainerHook.ON_TRAIN_ERROR, e);
                    }

                    // Check if we've reached max steps
                    if (config.getMaxTrainSteps() > 0 && totalSteps >= config.getMaxTrainSteps()) {
                        shouldStop = true;
                        break;
                    }
                }

                // ========== Post-Epoch Processing ==========

                // Compute epoch statistics (averages)
                computeEpochAverages();

                // Run post-epoch hooks (before validation)
                runHook(TrainerHook.ON_EPOCH_END, epochMetrics);

                // Validation
                if (shouldContinueWithValidation()) {
                    performValidation();
                }

                // Update learning rate scheduler
                updateLearningRate();

                // Check for early stopping
                checkEarlyStopping();

                // Log epoch summary
                logEpochSummary();

                // Check if we should stop
                if (shouldStop) {
                    break;
                }
            }
        } finally {
            // ========== Post-Training Cleanup ==========
            runHook(TrainerHook.ON_TRAIN_END);

            // Record final training time
            long totalTrainingTime = System.currentTimeMillis() - trainingStartTime;

            // Print final summary
            System.out.println("\n" + "=".repeat(60));
            System.out.println("Training Complete");
            System.out.println("=".repeat(60));
            System.out.printf("Total epochs: %d%n", epoch + 1);
            System.out.printf("Total steps: %d%n", totalSteps);
            System.out.printf("Total time: %.2f seconds%n", totalTrainingTime / 1000.0);
            System.out.printf("Best validation (%s): %.6f at epoch %d%n",
                config.getBestMetric(), bestValidationMetric, bestValidationEpoch + 1);

            if (stopReason != null) {
                System.out.printf("Stop reason: %s%n", stopReason);
            }

            trainingComplete.set(true);

            // Close logger
            if (logger != null) {
                logger.close();
            }
        }
    }

    /**
     * Check if validation should be run for the current epoch.
     *
     * @return true if validation should be performed
     */
    protected boolean shouldContinueWithValidation() {
        if (skipValidation) {
            return false;
        }

        // Always validate on first epoch
        if (epoch == 0) {
            return true;
        }

        // Check validation interval
        if (config.getValidationEvery() > 0 && epoch % config.getValidationEvery() == 0) {
            return true;
        }

        return false;
    }

    /**
     * Perform validation for the current epoch.
     */
    protected void performValidation() {
        try {
            validationMetrics.clear();
            validationMetrics.putAll(validateEpoch());

            // Update best validation metric
            Double currentMetric = validationMetrics.get(config.getBestMetric());
            if (currentMetric != null) {
                boolean isBetter;
                if (config.isBestMetricHigherIsBetter()) {
                    isBetter = currentMetric > bestValidationMetric;
                } else {
                    isBetter = currentMetric < bestValidationMetric;
                }

                if (isBetter || bestValidationEpoch < 0) {
                    bestValidationMetric = currentMetric;
                    bestValidationEpoch = epoch;

                    // Save best model if configured
                    if (config.isSaveBest()) {
                        saveBestModel();
                    }
                }
            }

        } catch (Exception e) {
            System.err.println("Error during validation: " + e.getMessage());
            if (config.isDebug()) {
                e.printStackTrace();
            }
            validationMetrics.put("val_error", 1.0);
        }
    }

    /**
     * Save the best model checkpoint.
     */
    protected void saveBestModel() {
        // Default implementation does nothing
        // Subclasses or hooks can override this behavior
    }

    /**
     * Get the next training batch.
     *
     * <p>
     * Subclasses should override this to provide their specific
     * batch loading logic.
     * </p>
     *
     * @return The next batch of training data
     */
    protected Object getNextBatch() {
        // Default implementation returns null
        // Subclasses should override
        return null;
    }

    // ========== Learning Rate Scheduling ==========

    /**
     * Create the learning rate scheduler based on configuration.
     *
     * @return The configured learning rate scheduler
     */
    protected LearningRateScheduler createLearningRateScheduler() {
        return new LearningRateScheduler(
            config.getOptimizerLearningRate(),
            config.getLrSchedule(),
            config.getnEpochs(),
            config.getLrDecaySteps(),
            config.getLrMin(),
            config.getWarmupSteps(),
            config.getWarmupMultiplier(),
            config.getCosineAnnealingEtaMin()
        );
    }

    /**
     * Update the learning rate for the current epoch.
     */
    protected void updateLearningRate() {
        currentLearningRate = lrScheduler.getLearningRate(epoch);
    }

    /**
     * Get the current learning rate.
     *
     * @return Current learning rate
     */
    public double getCurrentLearningRate() {
        return currentLearningRate;
    }

    // ========== Metrics Processing ==========

    /**
     * Aggregate batch metrics into epoch metrics.
     *
     * @param epochMetrics The epoch metrics accumulator
     * @param batchMetrics The batch metrics to aggregate
     */
    protected void aggregateMetrics(Map<String, Double> epochMetrics,
                                   Map<String, Double> batchMetrics) {
        for (Map.Entry<String, Double> entry : batchMetrics.entrySet()) {
            String key = entry.getKey();
            Double value = entry.getValue();

            // Compute running mean
            Double currentSum = epochMetrics.get(key + "_sum");
            Double currentCount = epochMetrics.get(key + "_count");

            if (currentSum == null) {
                currentSum = 0.0;
                currentCount = 0.0;
            }

            epochMetrics.put(key + "_sum", currentSum + value);
            epochMetrics.put(key + "_count", currentCount + 1.0);
            epochMetrics.put(key, (currentSum + value) / (currentCount + 1.0));
        }
    }

    /**
     * Compute epoch-level averages from accumulated metrics.
     */
    protected void computeEpochAverages() {
        // Add epoch timing metrics
        long epochTime = System.currentTimeMillis() - epochStartTime;
        epochMetrics.put("epoch_time", (double) epochTime);
        epochMetrics.put("epoch", (double) epoch);
        epochMetrics.put("epoch_step", (double) epochStep);
        epochMetrics.put("total_steps", (double) totalSteps);
        epochMetrics.put("learning_rate", currentLearningRate);

        // Add training time
        long totalTime = System.currentTimeMillis() - trainingStartTime;
        epochMetrics.put("total_time", (double) totalTime);
    }

    /**
     * Log epoch summary to logger.
     */
    protected void logEpochSummary() {
        if (logger != null) {
            // Combine epoch and validation metrics
            Map<String, Double> allMetrics = new HashMap<>(epochMetrics);
            allMetrics.putAll(validationMetrics);

            // Log to history
            logHistory.add(new HashMap<>(allMetrics));

            // Trim history if needed
            while (logHistory.size() > config.getMaxLogHistory()) {
                logHistory.remove(0);
            }

            // Write to logger
            logger.logEpoch(epoch, allMetrics);
        }
    }

    // ========== Early Stopping ==========

    /**
     * Check if training should stop based on early stopping criteria.
     */
    protected void checkEarlyStopping() {
        if (!config.isEarlyStopping()) {
            return;
        }

        if (epoch < config.getMinEpochsBeforeStopping()) {
            return;
        }

        Double currentMetric = validationMetrics.get(config.getBestMetric());
        if (currentMetric == null) {
            return;
        }

        // Check if metric has improved
        boolean hasImproved = config.isBestMetricHigherIsBetter()
            ? currentMetric > bestValidationMetric + config.getEarlyStoppingDelta()
            : currentMetric < bestValidationMetric - config.getEarlyStoppingDelta();

        if (!hasImproved) {
            // Count epochs without improvement
            int epochsWithoutImprovement = epoch - bestValidationEpoch;

            if (epochsWithoutImprovement >= config.getEarlyStoppingPatience()) {
                shouldStop = true;
                stopReason = String.format(
                    "Early stopping triggered after %d epochs without improvement",
                    epochsWithoutImprovement
                );
            }
        }
    }

    // ========== Hook System ==========

    /**
     * Register a training hook.
     *
     * @param hook The hook to register
     */
    public void registerHook(TrainerHook hook) {
        hooks.add(hook);
        hook.setTrainer(this);

        // Register hook for its events
        for (String event : hook.getEvents()) {
            hookMap.computeIfAbsent(event, k -> new ArrayList<>()).add(hook);
        }
    }

    /**
     * Unregister a training hook.
     *
     * @param hook The hook to unregister
     */
    public void unregisterHook(TrainerHook hook) {
        hooks.remove(hook);

        // Remove from event maps
        for (String event : hook.getEvents()) {
            List<TrainerHook> eventHooks = hookMap.get(event);
            if (eventHooks != null) {
                eventHooks.remove(hook);
            }
        }
    }

    /**
     * Run all hooks for a specific event.
     *
     * @param event The event name
     */
    protected void runHook(String event) {
        runHook(event, null);
    }

    /**
     * Run all hooks for a specific event with additional data.
     *
     * @param event The event name
     * @param data Additional data to pass to hooks
     */
    protected void runHook(String event, Object data) {
        List<TrainerHook> eventHooks = hookMap.get(event);
        if (eventHooks == null) {
            return;
        }

        for (TrainerHook hook : eventHooks) {
            try {
                hook.execute(event, data);
            } catch (Exception e) {
                System.err.println("Error in hook " + hook.getClass().getSimpleName() +
                    " for event " + event + ": " + e.getMessage());
                if (config.isDebug()) {
                    e.printStackTrace();
                }
            }
        }
    }

    // ========== Training Control ==========

    /**
     * Request training to stop at the next epoch boundary.
     *
     * @param reason The reason for stopping (optional)
     */
    public void stopTraining(String reason) {
        this.shouldStop = true;
        this.stopReason = reason;
    }

    /**
     * Request training to stop at the next epoch boundary.
     */
    public void stopTraining() {
        stopTraining(null);
    }

    /**
     * Check if training should stop.
     *
     * @return true if training should stop
     */
    public boolean shouldStop() {
        return shouldStop;
    }

    /**
     * Check if training has completed.
     *
     * @return true if training has completed
     */
    public boolean isTrainingComplete() {
        return trainingComplete.get();
    }

    /**
     * Skip validation for the current epoch.
     */
    public void skipValidationThisEpoch() {
        this.skipValidation = true;
    }

    /**
     * Reset the skip validation flag.
     */
    public void enableValidation() {
        this.skipValidation = false;
    }

    // ========== Getters ==========

    /**
     * Get the current epoch number.
     *
     * @return Current epoch (0-indexed)
     */
    public int getEpoch() {
        return epoch;
    }

    /**
     * Get the current step within the epoch.
     *
     * @return Current epoch step
     */
    public int getEpochStep() {
        return epochStep;
    }

    /**
     * Get the total number of steps across all epochs.
     *
     * @return Total steps
     */
    public int getTotalSteps() {
        return totalSteps;
    }

    /**
     * Get the training configuration.
     *
     * @return Training configuration
     */
    public TrainerConfig getConfig() {
        return config;
    }

    /**
     * Get the training metrics for the current epoch.
     *
     * @return Map of metric names to values
     */
    public Map<String, Double> getEpochMetrics() {
        return new HashMap<>(epochMetrics);
    }

    /**
     * Get the validation metrics for the current epoch.
     *
     * @return Map of metric names to values
     */
    public Map<String, Double> getValidationMetrics() {
        return new HashMap<>(validationMetrics);
    }

    /**
     * Get the best validation metric achieved.
     *
     * @return Best validation metric value
     */
    public double getBestValidationMetric() {
        return bestValidationMetric;
    }

    /**
     * Get the epoch when the best validation metric was achieved.
     *
     * @return Best validation epoch (0-indexed)
     */
    public int getBestValidationEpoch() {
        return bestValidationEpoch;
    }

    /**
     * Get the log history.
     *
     * @return List of metric maps per epoch
     */
    public List<Map<String, Double>> getLogHistory() {
        return new ArrayList<>(logHistory);
    }

    /**
     * Get the current training logger.
     *
     * @return Training logger
     */
    public TrainingLogger getLogger() {
        return logger;
    }

    /**
     * Get the registered hooks.
     *
     * @return List of registered hooks
     */
    public List<TrainerHook> getHooks() {
        return new ArrayList<>(hooks);
    }

    /**
     * Get the total training time in milliseconds.
     *
     * @return Training time in milliseconds
     */
    public long getTrainingTimeMs() {
        if (trainingStartTime > 0) {
            return System.currentTimeMillis() - trainingStartTime;
        }
        return 0;
    }

    /**
     * Get the optimizer state dictionary for checkpointing.
     *
     * <p>
     * Subclasses should override this to return their optimizer state.
     * </p>
     *
     * @return Optimizer state map (default returns empty map)
     */
    public Map<String, Object> getOptimizerStateDict() {
        return new HashMap<>();
    }
}
