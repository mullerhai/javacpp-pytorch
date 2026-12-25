/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's algorithm trainer.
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
import java.util.concurrent.atomic.AtomicInteger;

import org.bytedeco.pytorch.rl.robomimic.algo.BC;
import org.bytedeco.pytorch.rl.robomimic.data.SequenceDataset;
import org.bytedeco.pytorch.rl.robomimic.models.normalizer.Normalizer;

/**
 * Algorithm-specific trainer for imitation learning algorithms.
 *
 * <p>
 * This trainer extends {@link BaseTrainer} to provide algorithm-specific
 * training functionality for algorithms like:
 * <ul>
 *   <li>BC (Behavior Cloning)</li>
 *   <li>HBC (Hierarchical Behavior Cloning)</li>
 *   <li>IRL (Inverse Reinforcement Learning)</li>
 *   <li>GAIL (Generative Adversarial Imitation Learning)</li>
 *   <li>DAgger (Dataset Aggregation)</li>
 * </ul>
 * </p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Create algorithm-specific trainer
 * AlgoTrainer trainer = new AlgoTrainer(config, dataset, algo);
 *
 * // Register hooks
 * trainer.registerHook(new EpochLoggerHook());
 * trainer.registerHook(new CheckpointHook("checkpoints"));
 * trainer.registerHook(new EarlyStoppingHook("val_loss", 20));
 *
 * // Train
 * trainer.train();
 *
 * // Get trained model
 * Object model = trainer.getModel();
 * }</pre>
 *
 * <h2>Implementing New Algorithms</h2>
 *
 * <p>
 * To implement a new algorithm, extend this class and override:
 * </p>
 * <ul>
 *   <li>{@link #trainOnBatch(Object)} - Implement training step</li>
 *   <li>{@link #computeLoss(Object)} - Compute algorithm-specific loss</li>
 *   <li>{@link #validateEpoch()} - Compute validation metrics</li>
 * </ul>
 *
 * @see BaseTrainer
 * @see TrainerConfig
 * @see BC
 */
public class AlgoTrainer extends BaseTrainer {

    // ========== Algorithm State ==========

    /** The algorithm to train */
    protected Object algorithm;

    /** Algorithm type identifier */
    protected final String algoType;

    /** Dataset for training */
    protected SequenceDataset trainDataset;

    /** Dataset for validation (may be null) */
    protected SequenceDataset valDataset;

    /** Observation normalizer */
    protected Normalizer obsNormalizer;

    /** Action normalizer */
    protected Normalizer actionNormalizer;

    // ========== Training State ==========

    /** Current epoch's batch counter */
    protected final AtomicInteger batchCounter;

    /** Steps per epoch */
    protected int stepsPerEpoch;

    /** Total training batches processed */
    protected int totalBatches;

    /** Gradient accumulation steps */
    protected int gradAccumSteps;

    /** Current gradient accumulation counter */
    protected int gradAccumCounter;

    /** Accumulated gradients for gradient accumulation */
    protected Map<String, double[]> accumulatedGradients;

    // ========== Loss Tracking ==========

    /** Loss history for the current epoch */
    protected final List<Double> epochLosses;

    /** Running average loss */
    protected double runningLossAvg;

    /** Loss smoothing factor */
    protected double lossSmoothingFactor = 0.99;

    // ========== Configuration ==========

    /** Whether to normalize observations */
    protected boolean normalizeObservations = true;

    /** Whether to normalize actions */
    protected boolean normalizeActions = false;

    /** Whether to use mixed precision training */
    protected boolean mixedPrecision = false;

    /** Gradient clipping norm */
    protected double gradClipNorm = -1;

    /** Gradient clipping max value */
    protected double gradClipValue = -1;

    // ========== Constructors ==========

    /**
     * Create a new algorithm trainer.
     *
     * @param config     Training configuration
     * @param algoType   Algorithm type identifier
     * @param trainDataset Training dataset
     */
    public AlgoTrainer(TrainerConfig config, String algoType, SequenceDataset trainDataset) {
        super(config);
        this.algoType = algoType;
        this.trainDataset = trainDataset;
        this.batchCounter = new AtomicInteger(0);
        this.epochLosses = new ArrayList<>();
        this.stepsPerEpoch = config.getnStepsPerEpoch();
        this.gradAccumSteps = 1;

        // Initialize optimizer state storage
        this.accumulatedGradients = new HashMap<>();
    }

    /**
     * Create a new algorithm trainer with validation dataset.
     *
     * @param config      Training configuration
     * @param algoType    Algorithm type identifier
     * @param trainDataset Training dataset
     * @param valDataset  Validation dataset
     */
    public AlgoTrainer(TrainerConfig config, String algoType,
                       SequenceDataset trainDataset, SequenceDataset valDataset) {
        this(config, algoType, trainDataset);
        this.valDataset = valDataset;
    }

    // ========== Initialization ==========

    /**
     * Initialize the algorithm.
     *
     * <p>
     * Subclasses should call this method after setting up the algorithm
     * to initialize trainer state.
     * </p>
     *
     * @param algorithm The algorithm instance
     */
    public void initializeAlgorithm(Object algorithm) {
        this.algorithm = algorithm;

        // Initialize normalizers if needed
        if (normalizeObservations && obsNormalizer == null) {
            obsNormalizer = new Normalizer();
        }
        if (normalizeActions && actionNormalizer == null) {
            actionNormalizer = new Normalizer();
        }
    }

    /**
     * Set the observation normalizer.
     *
     * @param normalizer Observation normalizer
     */
    public void setObsNormalizer(Normalizer normalizer) {
        this.obsNormalizer = normalizer;
    }

    /**
     * Set the action normalizer.
     *
     * @param normalizer Action normalizer
     */
    public void setActionNormalizer(Normalizer normalizer) {
        this.actionNormalizer = normalizer;
    }

    // ========== Training Loop ==========

    @Override
    public Map<String, Double> trainOnBatch(Object batch) {
        Map<String, Double> metrics = new HashMap<>();

        if (!(batch instanceof SequenceDataset.Batch)) {
            return metrics;
        }

        SequenceDataset.Batch dataBatch = (SequenceDataset.Batch) batch;

        try {
            // Compute loss and gradients
            Map<String, Double> lossMetrics = computeLoss(dataBatch);
            metrics.putAll(lossMetrics);

            // Get primary loss
            Double loss = lossMetrics.get("loss");
            if (loss == null) {
                loss = lossMetrics.get("bc_loss");
            }
            if (loss == null) {
                loss = 0.0;
            }

            // Update running average
            updateRunningLoss(loss);

            // Record loss
            epochLosses.add(loss);
            metrics.put("loss", loss);
            metrics.put("smoothed_loss", runningLossAvg);

            // Apply gradient clipping if configured
            if (gradClipNorm > 0 || gradClipValue > 0) {
                applyGradientClipping();
            }

            // Increment batch counter
            batchCounter.incrementAndGet();
            totalBatches++;

        } catch (Exception e) {
            System.err.println("Error in trainOnBatch: " + e.getMessage());
            if (config.isDebug()) {
                e.printStackTrace();
            }
            metrics.put("loss", Double.NaN);
            metrics.put("error", 1.0);
        }

        return metrics;
    }

    /**
     * Compute loss for a batch.
     *
     * <p>
     * Subclasses should override this to implement algorithm-specific
     * loss computation.
     * </p>
     *
     * @param batch Training batch
     * @return Map of loss components
     */
    protected Map<String, Double> computeLoss(SequenceDataset.Batch batch) {
        Map<String, Double> metrics = new HashMap<>();

        // Default implementation - subclasses should override
        metrics.put("loss", 0.0);
        return metrics;
    }

    /**
     * Update the running loss average.
     */
    protected void updateRunningLoss(double loss) {
        if (epochLosses.isEmpty()) {
            runningLossAvg = loss;
        } else {
            runningLossAvg = lossSmoothingFactor * runningLossAvg +
                            (1 - lossSmoothingFactor) * loss;
        }
    }

    /**
     * Apply gradient clipping.
     */
    protected void applyGradientClipping() {
        // Default implementation - requires gradient storage
        // Subclasses should implement actual gradient clipping
    }

    @Override
    protected boolean shouldContinueWithValidation() {
        // Continue validation if we have a validation dataset
        return super.shouldContinueWithValidation() && valDataset != null;
    }

    @Override
    public Map<String, Double> validateEpoch() {
        Map<String, Double> valMetrics = new HashMap<>();

        if (valDataset == null) {
            return valMetrics;
        }

        double totalLoss = 0.0;
        int numBatches = 0;

        try {
            // Validate on a subset of validation data
            int maxValBatches = Math.min(config.getValidationBatches(), valDataset.size());

            for (int i = 0; i < maxValBatches; i++) {
                if (!valDataset.hasNext()) {
                    valDataset.reshuffle();
                }

                SequenceDataset.Batch batch = valDataset.next();
                Map<String, Double> batchMetrics = computeLoss(batch);

                Double loss = batchMetrics.get("loss");
                if (loss == null) {
                    loss = batchMetrics.get("bc_loss");
                }
                if (loss != null && !Double.isNaN(loss)) {
                    totalLoss += loss;
                    numBatches++;
                }
            }

            if (numBatches > 0) {
                valMetrics.put("val_loss", totalLoss / numBatches);
            }

        } catch (Exception e) {
            System.err.println("Error during validation: " + e.getMessage());
            valMetrics.put("val_error", 1.0);
        }

        return valMetrics;
    }

    @Override
    protected Object getNextBatch() {
        if (trainDataset == null) {
            return null;
        }

        // Reshuffle at epoch start
        if (!trainDataset.hasNext()) {
            trainDataset.reshuffle();
        }

        return trainDataset.next();
    }

    @Override
    protected void computeEpochAverages() {
        super.computeEpochAverages();

        // Add batch statistics
        epochMetrics.put("batches_this_epoch", (double) epochStep);
        epochMetrics.put("total_batches", (double) totalBatches);

        // Add loss statistics
        if (!epochLosses.isEmpty()) {
            double sum = 0.0;
            double min = Double.MAX_VALUE;
            double max = Double.MIN_VALUE;

            for (double loss : epochLosses) {
                sum += loss;
                min = Math.min(min, loss);
                max = Math.max(max, loss);
            }

            epochMetrics.put("loss_mean", sum / epochLosses.size());
            epochMetrics.put("loss_min", min);
            epochMetrics.put("loss_max", max);
            epochMetrics.put("loss_std", computeStd(epochLosses));
        }

        // Clear epoch losses for next epoch
        epochLosses.clear();
    }

    /**
     * Compute standard deviation of a list of values.
     */
    private double computeStd(List<Double> values) {
        if (values.isEmpty()) {
            return 0.0;
        }

        double mean = values.stream().mapToDouble(Double::doubleValue).average().orElse(0.0);
        double sumSq = 0.0;
        for (double v : values) {
            double diff = v - mean;
            sumSq += diff * diff;
        }

        return Math.sqrt(sumSq / values.size());
    }

    // ========== Model State ==========

    @Override
    public void saveModelState(String path) throws Exception {
        // Default implementation - subclasses should override
        // to save algorithm-specific state
        Map<String, Object> state = new HashMap<>();
        state.put("algoType", algoType);
        state.put("epoch", epoch);
        state.put("totalSteps", totalSteps);
        state.put("config", config.toMap());

        // Serialize to JSON
        String json = mapToJson(state);
        java.nio.file.Files.write(
            java.nio.file.Paths.get(path),
            json.getBytes()
        );
    }

    @Override
    public void loadModelState(String path) throws Exception {
        // Default implementation - subclasses should override
        byte[] data = java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(path));
        String json = new String(data);
        Map<String, Object> state = jsonToMap(json);

        // Restore state
        Object restoredEpoch = state.get("epoch");
        if (restoredEpoch instanceof Number) {
            this.epoch = ((Number) restoredEpoch).intValue();
        }

        Object restoredSteps = state.get("totalSteps");
        if (restoredSteps instanceof Number) {
            this.totalSteps = ((Number) restoredSteps).intValue();
        }
    }

    @Override
    public Map<String, Object> getModelStateDict() {
        Map<String, Object> state = new HashMap<>();

        // Add algorithm type
        state.put("algoType", algoType);

        // Add training state
        state.put("epoch", epoch);
        state.put("totalSteps", totalSteps);
        state.put("batchCounter", batchCounter.get());

        // Add loss tracking
        state.put("runningLossAvg", runningLossAvg);

        // Subclasses should add algorithm-specific state
        addAlgorithmState(state);

        return state;
    }

    /**
     * Add algorithm-specific state to the state dictionary.
     *
     * <p>
     * Subclasses should override this to add their state.
     * </p>
     *
     * @param state State dictionary to populate
     */
    protected void addAlgorithmState(Map<String, Object> state) {
        // Default implementation does nothing
        // Subclasses should override
    }

    @Override
    public void loadStateDict(Map<String, Object> stateDict) {
        // Load standard state
        Object epoch = stateDict.get("epoch");
        if (epoch instanceof Number) {
            this.epoch = ((Number) epoch).intValue();
        }

        Object totalSteps = stateDict.get("totalSteps");
        if (totalSteps instanceof Number) {
            this.totalSteps = ((Number) totalSteps).intValue();
        }

        Object lossAvg = stateDict.get("runningLossAvg");
        if (lossAvg instanceof Number) {
            this.runningLossAvg = ((Number) lossAvg).doubleValue();
        }

        // Subclasses should load algorithm-specific state
        loadAlgorithmState(stateDict);
    }

    /**
     * Load algorithm-specific state from a state dictionary.
     *
     * @param stateDict State dictionary
     */
    protected void loadAlgorithmState(Map<String, Object> stateDict) {
        // Default implementation does nothing
        // Subclasses should override
    }

    /**
     * Get optimizer state dictionary.
     *
     * @return Optimizer state map
     */
    public Map<String, Object> getOptimizerStateDict() {
        return new HashMap<>();
    }

    // ========== Utility Methods ==========

    /**
     * Get the algorithm type.
     *
     * @return Algorithm type string
     */
    public String getAlgoType() {
        return algoType;
    }

    /**
     * Get the algorithm instance.
     *
     * @return Algorithm object
     */
    public Object getAlgorithm() {
        return algorithm;
    }

    /**
     * Get the training dataset.
     *
     * @return Training dataset
     */
    public SequenceDataset getTrainDataset() {
        return trainDataset;
    }

    /**
     * Get the validation dataset.
     *
     * @return Validation dataset (may be null)
     */
    public SequenceDataset getValDataset() {
        return valDataset;
    }

    /**
     * Get the observation normalizer.
     *
     * @return Observation normalizer (may be null)
     */
    public Normalizer getObsNormalizer() {
        return obsNormalizer;
    }

    /**
     * Get the action normalizer.
     *
     * @return Action normalizer (may be null)
     */
    public Normalizer getActionNormalizer() {
        return actionNormalizer;
    }

    /**
     * Get the current model.
     *
     * <p>
     * Subclasses should override this to return the appropriate model.
     * </p>
     *
     * @return The trained model
     */
    public Object getModel() {
        return algorithm;
    }

    // ========== Gradient Accumulation ==========

    /**
     * Set gradient accumulation steps.
     *
     * @param steps Number of steps to accumulate gradients
     */
    public void setGradAccumSteps(int steps) {
        this.gradAccumSteps = steps;
        this.gradAccumCounter = 0;
    }

    /**
     * Check if it's time to perform an optimizer step.
     *
     * @return true if optimizer step should be performed
     */
    protected boolean shouldOptimizeStep() {
        if (gradAccumSteps <= 1) {
            return true;
        }

        gradAccumCounter++;
        if (gradAccumCounter >= gradAccumSteps) {
            gradAccumCounter = 0;
            return true;
        }

        return false;
    }

    // ========== Configuration ==========

    /**
     * Set whether to normalize observations.
     *
     * @param normalize Whether to normalize
     */
    public void setNormalizeObservations(boolean normalize) {
        this.normalizeObservations = normalize;
    }

    /**
     * Set whether to normalize actions.
     *
     * @param normalize Whether to normalize
     */
    public void setNormalizeActions(boolean normalize) {
        this.normalizeActions = normalize;
    }

    /**
     * Set gradient clipping parameters.
     *
     * @param clipNorm  Maximum gradient norm (-1 to disable)
     * @param clipValue Maximum gradient value (-1 to disable)
     */
    public void setGradientClipping(double clipNorm, double clipValue) {
        this.gradClipNorm = clipNorm;
        this.gradClipValue = clipValue;
    }

    /**
     * Set loss smoothing factor.
     *
     * @param factor Smoothing factor (0 to 1)
     */
    public void setLossSmoothingFactor(double factor) {
        this.lossSmoothingFactor = Math.max(0, Math.min(1, factor));
    }

    // ========== Serialization Helpers ==========

    /**
     * Convert a map to JSON string.
     */
    private String mapToJson(Map<String, Object> map) {
        StringBuilder sb = new StringBuilder();
        sb.append("{");
        boolean first = true;
        for (Map.Entry<String, Object> entry : map.entrySet()) {
            if (!first) sb.append(",");
            sb.append("\"").append(entry.getKey()).append("\":");
            sb.append(valueToJson(entry.getValue()));
            first = false;
        }
        sb.append("}");
        return sb.toString();
    }

    /**
     * Convert a value to JSON string.
     */
    private String valueToJson(Object value) {
        if (value == null) return "null";
        if (value instanceof Number) return value.toString();
        if (value instanceof Boolean) return value.toString();
        if (value instanceof String) return "\"" + value + "\"";
        if (value instanceof Map) return mapToJson((Map<String, Object>) value);
        if (value instanceof List) {
            StringBuilder sb = new StringBuilder();
            sb.append("[");
            boolean first = true;
            for (Object item : (List<?>) value) {
                if (!first) sb.append(",");
                sb.append(valueToJson(item));
                first = false;
            }
            sb.append("]");
            return sb.toString();
        }
        return "\"" + value.toString() + "\"";
    }

    /**
     * Parse JSON string to map (simplified).
     */
    @SuppressWarnings("unchecked")
    private Map<String, Object> jsonToMap(String json) {
        Map<String, Object> result = new HashMap<>();
        // Simple parser - subclasses should use proper JSON library
        // This is a placeholder implementation
        return result;
    }

    // ========== String Representation ==========

    @Override
    public String toString() {
        return String.format("AlgoTrainer(algo=%s, epoch=%d, steps=%d, loss=%.4f)",
            algoType, epoch + 1, totalSteps, runningLossAvg);
    }
}
