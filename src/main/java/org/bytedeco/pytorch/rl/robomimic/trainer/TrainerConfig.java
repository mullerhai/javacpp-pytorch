/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's training configuration.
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

import java.io.Serializable;
import java.util.Arrays;
import java.util.List;

/**
 * Training configuration for robomimic trainers.
 *
 * <p>
 * This class contains all hyperparameters and settings for the training loop,
 * including epoch count, batch size, optimizer settings, learning rate
 * scheduling, checkpoint intervals, and early stopping criteria.
 * </p>
 *
 * <h2>Example Usage</h2>
 *
 * <pre>{@code
 * TrainerConfig config = TrainerConfig.builder()
 *     .nEpochs(600)
 *     .batchSize(100)
 *     .optimizerLearningRate(1e-4)
 *     .saveCheckpointEvery(50)
 *     .build();
 * }</pre>
 *
 * @see BaseTrainer
 * @see TrainerHook
 */
public final class TrainerConfig implements Serializable {

    private static final long serialVersionUID = 1L;

    // ========== Training Loop Settings ==========

    /** Number of training epochs */
    private int nEpochs = 600;

    /** Number of gradient steps per epoch */
    private int nStepsPerEpoch = 100;

    /** Maximum total training steps (-1 for unlimited) */
    private int maxTrainSteps = -1;

    /** Minimum number of epochs before early stopping can trigger */
    private int minEpochsBeforeStopping = 10;

    // ========== Batch and Sequence Settings ==========

    /** Batch size for training */
    private int batchSize = 100;

    /** Sequence length for sequence models */
    private int seqLen = 10;

    /** Number of parallel data loading workers */
    private int numDataWorkers = 4;

    /** Whether to prefetch data */
    private boolean prefetchData = true;

    // ========== Optimizer Settings ==========

    /** Initial learning rate */
    private double optimizerLearningRate = 1e-4;

    /** Learning rate for actor (if separate from optimizer LR) */
    private double actorLearningRate = -1;

    /** Learning rate for critic (if separate from optimizer LR) */
    private double criticLearningRate = -1;

    /** Weight decay coefficient */
    private double weightDecay = 1e-5;

    /** Momentum coefficient (0 for no momentum) */
    private double momentum = 0.9;

    /** Epsilon for numerical stability */
    private double eps = 1e-8;

    /** Beta1 for Adam optimizer */
    private double adamBeta1 = 0.9;

    /** Beta2 for Adam optimizer */
    private double adamBeta2 = 0.999;

    /** Maximum gradient norm for clipping (-1 to disable) */
    private double gradClipping = -1;

    /** Maximum gradient value (absolute) for clipping (-1 to disable) */
    private double gradClippingMax = -1;

    // ========== Learning Rate Scheduling ==========

    /** Learning rate schedule type */
    private String lrSchedule = "constant";

    /** Linear decay end epoch fraction */
    private double lrDecaySteps = 0.5;

    /** Minimum learning rate as fraction of initial */
    private double lrMin = 0.0;

    /** Warmup number of steps */
    private int warmupSteps = 0;

    /** Warmup initial learning rate multiplier */
    private double warmupMultiplier = 0.1;

    /** Cosine annealing minimum learning rate */
    private double cosineAnnealingEtaMin = 0.0;

    // ========== Checkpoint Settings ==========

    /** Whether to save checkpoints */
    private boolean saveCheckpoint = true;

    /** Save checkpoint every N epochs (-1 to disable) */
    private int saveCheckpointEvery = 50;

    /** Save best model based on validation metric */
    private boolean saveBest = true;

    /** Keep only the last N checkpoints (-1 to keep all) */
    private int keepLastNCheckpoints = -1;

    /** Directory for saving checkpoints */
    private String checkpointDir = "checkpoint";

    /** Checkpoint file name prefix */
    private String checkpointPrefix = "model";

    // ========== Validation Settings ==========

    /** Validate every N epochs */
    private int validationEvery = 10;

    /** Number of validation batches */
    private int validationBatches = 10;

    /** Metric to use for best model selection */
    private String bestMetric = "val_loss";

    /** Whether higher is better for best metric */
    private boolean bestMetricHigherIsBetter = false;

    // ========== Early Stopping Settings ==========

    /** Enable early stopping */
    private boolean earlyStopping = false;

    /** Patience for early stopping (epochs without improvement) */
    private int earlyStoppingPatience = 50;

    /** Minimum improvement threshold for early stopping */
    private double earlyStoppingDelta = 1e-4;

    // ========== Logging Settings ==========

    /** Enable logging */
    private boolean logging = true;

    /** Log every N steps */
    private int logEvery = 10;

    /** Log to console */
    private boolean logToConsole = true;

    /** Log to file */
    private boolean logToFile = false;

    /** Log directory */
    private String logDir = "logs";

    /** TensorBoard log directory (optional) */
    private String tensorboardLogDir = null;

    /** Maximum log history size */
    private int maxLogHistory = 10000;

    // ========== Evaluation Settings ==========

    /** Evaluate during training */
    private boolean evaluateDuringTraining = false;

    /** Evaluate every N epochs */
    private int evalEvery = 50;

    /** Number of evaluation episodes */
    private int evalEpisodes = 50;

    // ========== Seed and Reproducibility ==========

    /** Random seed */
    private long seed = 1234;

    /** Whether to set CUDA deterministic mode */
    private boolean cudaDeterministic = false;

    // ========== GPU Settings ==========

    /** Use GPU if available */
    private boolean useGpu = true;

    /** GPU device ID */
    private int gpuId = 0;

    // ========== Progress and Debugging ==========

    /** Show progress bar */
    private boolean showProgressBar = true;

    /** Print training configuration */
    private boolean printConfig = true;

    /** Debug mode */
    private boolean debug = false;

    // ========== Builder Pattern ==========

    /**
     * Create a new builder for TrainerConfig.
     *
     * @return A new builder instance
     */
    public static Builder builder() {
        return new Builder();
    }

    /**
     * Create a builder pre-populated with this config's values.
     *
     * @return A new builder with current values
     */
    public Builder toBuilder() {
        return new Builder(this);
    }

    /**
     * Builder class for TrainerConfig.
     */
    public static class Builder {
        private final TrainerConfig config;

        public Builder() {
            this.config = new TrainerConfig();
        }

        public Builder(TrainerConfig existing) {
            this.config = new TrainerConfig();
            copyFrom(existing);
        }

        private void copyFrom(TrainerConfig source) {
            config.nEpochs = source.nEpochs;
            config.nStepsPerEpoch = source.nStepsPerEpoch;
            config.maxTrainSteps = source.maxTrainSteps;
            config.minEpochsBeforeStopping = source.minEpochsBeforeStopping;
            config.batchSize = source.batchSize;
            config.seqLen = source.seqLen;
            config.numDataWorkers = source.numDataWorkers;
            config.prefetchData = source.prefetchData;
            config.optimizerLearningRate = source.optimizerLearningRate;
            config.actorLearningRate = source.actorLearningRate;
            config.criticLearningRate = source.criticLearningRate;
            config.weightDecay = source.weightDecay;
            config.momentum = source.momentum;
            config.eps = source.eps;
            config.adamBeta1 = source.adamBeta1;
            config.adamBeta2 = source.adamBeta2;
            config.gradClipping = source.gradClipping;
            config.gradClippingMax = source.gradClippingMax;
            config.lrSchedule = source.lrSchedule;
            config.lrDecaySteps = source.lrDecaySteps;
            config.lrMin = source.lrMin;
            config.warmupSteps = source.warmupSteps;
            config.warmupMultiplier = source.warmupMultiplier;
            config.cosineAnnealingEtaMin = source.cosineAnnealingEtaMin;
            config.saveCheckpoint = source.saveCheckpoint;
            config.saveCheckpointEvery = source.saveCheckpointEvery;
            config.saveBest = source.saveBest;
            config.keepLastNCheckpoints = source.keepLastNCheckpoints;
            config.checkpointDir = source.checkpointDir;
            config.checkpointPrefix = source.checkpointPrefix;
            config.validationEvery = source.validationEvery;
            config.validationBatches = source.validationBatches;
            config.bestMetric = source.bestMetric;
            config.bestMetricHigherIsBetter = source.bestMetricHigherIsBetter;
            config.earlyStopping = source.earlyStopping;
            config.earlyStoppingPatience = source.earlyStoppingPatience;
            config.earlyStoppingDelta = source.earlyStoppingDelta;
            config.logging = source.logging;
            config.logEvery = source.logEvery;
            config.logToConsole = source.logToConsole;
            config.logToFile = source.logToFile;
            config.logDir = source.logDir;
            config.tensorboardLogDir = source.tensorboardLogDir;
            config.maxLogHistory = source.maxLogHistory;
            config.evaluateDuringTraining = source.evaluateDuringTraining;
            config.evalEvery = source.evalEvery;
            config.evalEpisodes = source.evalEpisodes;
            config.seed = source.seed;
            config.cudaDeterministic = source.cudaDeterministic;
            config.useGpu = source.useGpu;
            config.gpuId = source.gpuId;
            config.showProgressBar = source.showProgressBar;
            config.printConfig = source.printConfig;
            config.debug = source.debug;
        }

        // ========== Training Loop Settings ==========

        public Builder nEpochs(int nEpochs) {
            config.nEpochs = nEpochs;
            return this;
        }

        public Builder nStepsPerEpoch(int nStepsPerEpoch) {
            config.nStepsPerEpoch = nStepsPerEpoch;
            return this;
        }

        public Builder maxTrainSteps(int maxTrainSteps) {
            config.maxTrainSteps = maxTrainSteps;
            return this;
        }

        public Builder minEpochsBeforeStopping(int minEpochsBeforeStopping) {
            config.minEpochsBeforeStopping = minEpochsBeforeStopping;
            return this;
        }

        // ========== Batch and Sequence Settings ==========

        public Builder batchSize(int batchSize) {
            config.batchSize = batchSize;
            return this;
        }

        public Builder seqLen(int seqLen) {
            config.seqLen = seqLen;
            return this;
        }

        public Builder numDataWorkers(int numDataWorkers) {
            config.numDataWorkers = numDataWorkers;
            return this;
        }

        public Builder prefetchData(boolean prefetchData) {
            config.prefetchData = prefetchData;
            return this;
        }

        // ========== Optimizer Settings ==========

        public Builder optimizerLearningRate(double lr) {
            config.optimizerLearningRate = lr;
            return this;
        }

        public Builder actorLearningRate(double lr) {
            config.actorLearningRate = lr;
            return this;
        }

        public Builder criticLearningRate(double lr) {
            config.criticLearningRate = lr;
            return this;
        }

        public Builder weightDecay(double weightDecay) {
            config.weightDecay = weightDecay;
            return this;
        }

        public Builder momentum(double momentum) {
            config.momentum = momentum;
            return this;
        }

        public Builder eps(double eps) {
            config.eps = eps;
            return this;
        }

        public Builder adamBeta1(double beta1) {
            config.adamBeta1 = beta1;
            return this;
        }

        public Builder adamBeta2(double beta2) {
            config.adamBeta2 = beta2;
            return this;
        }

        public Builder gradClipping(double gradClipping) {
            config.gradClipping = gradClipping;
            return this;
        }

        public Builder gradClippingMax(double gradClippingMax) {
            config.gradClippingMax = gradClippingMax;
            return this;
        }

        // ========== Learning Rate Scheduling ==========

        public Builder lrSchedule(String lrSchedule) {
            config.lrSchedule = lrSchedule;
            return this;
        }

        public Builder lrDecaySteps(double lrDecaySteps) {
            config.lrDecaySteps = lrDecaySteps;
            return this;
        }

        public Builder lrMin(double lrMin) {
            config.lrMin = lrMin;
            return this;
        }

        public Builder warmupSteps(int warmupSteps) {
            config.warmupSteps = warmupSteps;
            return this;
        }

        public Builder warmupMultiplier(double warmupMultiplier) {
            config.warmupMultiplier = warmupMultiplier;
            return this;
        }

        public Builder cosineAnnealingEtaMin(double etaMin) {
            config.cosineAnnealingEtaMin = etaMin;
            return this;
        }

        // ========== Checkpoint Settings ==========

        public Builder saveCheckpoint(boolean saveCheckpoint) {
            config.saveCheckpoint = saveCheckpoint;
            return this;
        }

        public Builder saveCheckpointEvery(int saveCheckpointEvery) {
            config.saveCheckpointEvery = saveCheckpointEvery;
            return this;
        }

        public Builder saveBest(boolean saveBest) {
            config.saveBest = saveBest;
            return this;
        }

        public Builder keepLastNCheckpoints(int keepLastNCheckpoints) {
            config.keepLastNCheckpoints = keepLastNCheckpoints;
            return this;
        }

        public Builder checkpointDir(String checkpointDir) {
            config.checkpointDir = checkpointDir;
            return this;
        }

        public Builder checkpointPrefix(String checkpointPrefix) {
            config.checkpointPrefix = checkpointPrefix;
            return this;
        }

        // ========== Validation Settings ==========

        public Builder validationEvery(int validationEvery) {
            config.validationEvery = validationEvery;
            return this;
        }

        public Builder validationBatches(int validationBatches) {
            config.validationBatches = validationBatches;
            return this;
        }

        public Builder bestMetric(String bestMetric) {
            config.bestMetric = bestMetric;
            return this;
        }

        public Builder bestMetricHigherIsBetter(boolean higherIsBetter) {
            config.bestMetricHigherIsBetter = higherIsBetter;
            return this;
        }

        // ========== Early Stopping Settings ==========

        public Builder earlyStopping(boolean earlyStopping) {
            config.earlyStopping = earlyStopping;
            return this;
        }

        public Builder earlyStoppingPatience(int patience) {
            config.earlyStoppingPatience = patience;
            return this;
        }

        public Builder earlyStoppingDelta(double delta) {
            config.earlyStoppingDelta = delta;
            return this;
        }

        // ========== Logging Settings ==========

        public Builder logging(boolean logging) {
            config.logging = logging;
            return this;
        }

        public Builder logEvery(int logEvery) {
            config.logEvery = logEvery;
            return this;
        }

        public Builder logToConsole(boolean logToConsole) {
            config.logToConsole = logToConsole;
            return this;
        }

        public Builder logToFile(boolean logToFile) {
            config.logToFile = logToFile;
            return this;
        }

        public Builder logDir(String logDir) {
            config.logDir = logDir;
            return this;
        }

        public Builder tensorboardLogDir(String tensorboardLogDir) {
            config.tensorboardLogDir = tensorboardLogDir;
            return this;
        }

        public Builder maxLogHistory(int maxLogHistory) {
            config.maxLogHistory = maxLogHistory;
            return this;
        }

        // ========== Evaluation Settings ==========

        public Builder evaluateDuringTraining(boolean evaluate) {
            config.evaluateDuringTraining = evaluate;
            return this;
        }

        public Builder evalEvery(int evalEvery) {
            config.evalEvery = evalEvery;
            return this;
        }

        public Builder evalEpisodes(int evalEpisodes) {
            config.evalEpisodes = evalEpisodes;
            return this;
        }

        // ========== Seed and Reproducibility ==========

        public Builder seed(long seed) {
            config.seed = seed;
            return this;
        }

        public Builder cudaDeterministic(boolean deterministic) {
            config.cudaDeterministic = deterministic;
            return this;
        }

        // ========== GPU Settings ==========

        public Builder useGpu(boolean useGpu) {
            config.useGpu = useGpu;
            return this;
        }

        public Builder gpuId(int gpuId) {
            config.gpuId = gpuId;
            return this;
        }

        // ========== Progress and Debugging ==========

        public Builder showProgressBar(boolean show) {
            config.showProgressBar = show;
            return this;
        }

        public Builder printConfig(boolean print) {
            config.printConfig = print;
            return this;
        }

        public Builder debug(boolean debug) {
            config.debug = debug;
            return this;
        }

        /**
         * Build the TrainerConfig instance.
         *
         * @return The configured TrainerConfig
         * @throws IllegalStateException if configuration is invalid
         */
        public TrainerConfig build() {
            config.validate();
            return config;
        }
    }

    // ========== Getters ==========

    public int getnEpochs() { return nEpochs; }
    public int getnStepsPerEpoch() { return nStepsPerEpoch; }
    public int getMaxTrainSteps() { return maxTrainSteps; }
    public int getMinEpochsBeforeStopping() { return minEpochsBeforeStopping; }
    public int getBatchSize() { return batchSize; }
    public int getSeqLen() { return seqLen; }
    public int getNumDataWorkers() { return numDataWorkers; }
    public boolean isPrefetchData() { return prefetchData; }
    public double getOptimizerLearningRate() { return optimizerLearningRate; }
    public double getActorLearningRate() { return actorLearningRate > 0 ? actorLearningRate : optimizerLearningRate; }
    public double getCriticLearningRate() { return criticLearningRate > 0 ? criticLearningRate : optimizerLearningRate; }
    public double getWeightDecay() { return weightDecay; }
    public double getMomentum() { return momentum; }
    public double getEps() { return eps; }
    public double getAdamBeta1() { return adamBeta1; }
    public double getAdamBeta2() { return adamBeta2; }
    public double getGradClipping() { return gradClipping; }
    public double getGradClippingMax() { return gradClippingMax; }
    public String getLrSchedule() { return lrSchedule; }
    public double getLrDecaySteps() { return lrDecaySteps; }
    public double getLrMin() { return lrMin; }
    public int getWarmupSteps() { return warmupSteps; }
    public double getWarmupMultiplier() { return warmupMultiplier; }
    public double getCosineAnnealingEtaMin() { return cosineAnnealingEtaMin; }
    public boolean isSaveCheckpoint() { return saveCheckpoint; }
    public int getSaveCheckpointEvery() { return saveCheckpointEvery; }
    public boolean isSaveBest() { return saveBest; }
    public int getKeepLastNCheckpoints() { return keepLastNCheckpoints; }
    public String getCheckpointDir() { return checkpointDir; }
    public String getCheckpointPrefix() { return checkpointPrefix; }
    public int getValidationEvery() { return validationEvery; }
    public int getValidationBatches() { return validationBatches; }
    public String getBestMetric() { return bestMetric; }
    public boolean isBestMetricHigherIsBetter() { return bestMetricHigherIsBetter; }
    public boolean isEarlyStopping() { return earlyStopping; }
    public int getEarlyStoppingPatience() { return earlyStoppingPatience; }
    public double getEarlyStoppingDelta() { return earlyStoppingDelta; }
    public boolean isLogging() { return logging; }
    public int getLogEvery() { return logEvery; }
    public boolean isLogToConsole() { return logToConsole; }
    public boolean isLogToFile() { return logToFile; }
    public String getLogDir() { return logDir; }
    public String getTensorboardLogDir() { return tensorboardLogDir; }
    public int getMaxLogHistory() { return maxLogHistory; }
    public boolean isEvaluateDuringTraining() { return evaluateDuringTraining; }
    public int getEvalEvery() { return evalEvery; }
    public int getEvalEpisodes() { return evalEpisodes; }
    public long getSeed() { return seed; }
    public boolean isCudaDeterministic() { return cudaDeterministic; }
    public boolean isUseGpu() { return useGpu; }
    public int getGpuId() { return gpuId; }
    public boolean isShowProgressBar() { return showProgressBar; }
    public boolean isPrintConfig() { return printConfig; }
    public boolean isDebug() { return debug; }

    /**
     * Validate the configuration.
     *
     * @throws IllegalArgumentException if any parameter is invalid
     */
    public void validate() {
        if (nEpochs <= 0) {
            throw new IllegalArgumentException("nEpochs must be > 0");
        }
        if (batchSize <= 0) {
            throw new IllegalArgumentException("batchSize must be > 0");
        }
        if (optimizerLearningRate <= 0) {
            throw new IllegalArgumentException("optimizerLearningRate must be > 0");
        }
        if (gradClipping > 0 && gradClippingMax > 0 && gradClipping > gradClippingMax) {
            throw new IllegalArgumentException("gradClipping must be <= gradClippingMax");
        }
        if (earlyStoppingPatience <= 0 && earlyStopping) {
            throw new IllegalArgumentException("earlyStoppingPatience must be > 0 when earlyStopping is enabled");
        }
        if (warmupSteps < 0) {
            throw new IllegalArgumentException("warmupSteps must be >= 0");
        }
        if (warmupMultiplier < 0 || warmupMultiplier > 1) {
            throw new IllegalArgumentException("warmupMultiplier must be in [0, 1]");
        }

        // Validate lr schedule type
        List<String> validSchedules = Arrays.asList(
            "constant", "linear_decay", "cosine", "step", "exponential", "polynomial"
        );
        if (!validSchedules.contains(lrSchedule)) {
            throw new IllegalArgumentException(
                "lrSchedule must be one of: " + validSchedules
            );
        }
    }

    /**
     * Get a list of relevant configuration keys for logging.
     *
     * @return List of relevant configuration keys
     */
    public List<String> relevantKeys() {
        return Arrays.asList(
            "nEpochs", "batchSize", "optimizerLearningRate",
            "lrSchedule", "gradClipping", "saveCheckpointEvery",
            "earlyStopping", "validationEvery"
        );
    }

    /**
     * Convert configuration to a map for logging.
     *
     * @return Map of configuration key-value pairs
     */
    public java.util.Map<String, Object> toMap() {
        java.util.Map<String, Object> map = new java.util.LinkedHashMap<>();
        map.put("nEpochs", nEpochs);
        map.put("nStepsPerEpoch", nStepsPerEpoch);
        map.put("maxTrainSteps", maxTrainSteps);
        map.put("batchSize", batchSize);
        map.put("seqLen", seqLen);
        map.put("optimizerLearningRate", optimizerLearningRate);
        map.put("weightDecay", weightDecay);
        map.put("gradClipping", gradClipping);
        map.put("lrSchedule", lrSchedule);
        map.put("saveCheckpoint", saveCheckpoint);
        map.put("saveCheckpointEvery", saveCheckpointEvery);
        map.put("earlyStopping", earlyStopping);
        map.put("logging", logging);
        map.put("seed", seed);
        map.put("useGpu", useGpu);
        return map;
    }

    @Override
    public String toString() {
        return "TrainerConfig{" +
            "nEpochs=" + nEpochs +
            ", batchSize=" + batchSize +
            ", lr=" + optimizerLearningRate +
            ", lrSchedule='" + lrSchedule + '\'' +
            ", gradClipping=" + gradClipping +
            ", saveCheckpointEvery=" + saveCheckpointEvery +
            '}';
    }
}
