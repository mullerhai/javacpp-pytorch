/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.distributions;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.global.torch;

/**
 * Distribution class for using generalized State Dependent Exploration (gSDE).
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/distributions.py:429-627}
 * （{@code class StateDependentNoiseDistribution(Distribution)}）。</b></p>
 *
 * <p>Paper: <a href="https://arxiv.org/abs/2005.05719">https://arxiv.org/abs/2005.05719</a></p>
 *
 * <p>It is used to create the noise exploration matrix and
 * compute the log probability of an action with that noise.</p>
 *
 * <p><b>数学要点</b>：</p>
 * <ul>
 *   <li>标准差：{@code std = exp(log_std)}；当 {@code use_expln=true} 时使用 gSDE 论文的
 *       {@code below_threshold + above_threshold} 分段表达式以保证方差恒正；</li>
 *   <li>噪声矩阵：{@code exploration_mat ~ Normal(0, std)}（重参数化采样）；</li>
 *   <li>动作分布：{@code variance = mm(latent_sde^2, std^2)}，
 *       {@code Normal(mean_actions, sqrt(variance + epsilon))}；</li>
 *   <li>噪声：{@code noise = mm(latent_sde, exploration_mat)}。</li>
 * </ul>
 */
public class StateDependentNoiseDistribution extends Distribution {

    /** Dimension of the action space。 */
    protected final int actionDim;

    /** Whether to use (n_features x n_actions) parameters for the std。 */
    protected final boolean fullStd;

    /** Use {@code expln()} instead of {@code exp()} to ensure a positive std。 */
    protected final boolean useExpln;

    /** Whether to squash the output using a tanh function。 */
    protected final boolean squashOutput;

    /** Whether to learn features for gSDE。 */
    protected final boolean learnFeatures;

    /** Small value to avoid NaN due to numerical imprecision。 */
    protected final float epsilon;

    /** The tanh bijector, or {@code null} when {@code squashOutput=false}。 */
    protected TanhBijector bijector;

    /** Dimension of the last layer of the features extractor for gSDE。 */
    protected Integer latentSdeDim;

    /** The centered Gaussian used to sample the exploration matrix。 */
    protected DiagGaussianDistribution weightsDist;

    /** The (single) exploration matrix。 */
    protected Tensor explorationMat;

    /** Pre-computed matrices for parallel exploration: shape [batchSize, features, actions]。 */
    protected Tensor explorationMatrices;

    /** The current Gaussian action distribution。 */
    protected DiagGaussianDistribution distribution;

    /** The latent features (detached when {@code learnFeatures=false})。 */
    protected Tensor latentSde;

    public StateDependentNoiseDistribution(int actionDim) {
        this(actionDim, true, false, false, false, 1e-6f);
    }

    public StateDependentNoiseDistribution(int actionDim, boolean fullStd, boolean useExpln,
                                          boolean squashOutput, boolean learnFeatures, float epsilon) {
        this.actionDim = actionDim;
        this.fullStd = fullStd;
        this.useExpln = useExpln;
        this.squashOutput = squashOutput;
        this.learnFeatures = learnFeatures;
        this.epsilon = epsilon;
        this.bijector = squashOutput ? new TanhBijector(epsilon) : null;
    }

    public int getActionDim() { return actionDim; }
    public boolean isFullStd() { return fullStd; }
    public boolean isUseExpln() { return useExpln; }
    public boolean isSquashOutput() { return squashOutput; }
    public boolean isLearnFeatures() { return learnFeatures; }
    public float getEpsilon() { return epsilon; }
    public TanhBijector getBijector() { return bijector; }
    public Integer getLatentSdeDim() { return latentSdeDim; }
    public Tensor getExplorationMat() { return explorationMat; }
    public Tensor getExplorationMatrices() { return explorationMatrices; }

    /**
     * Get the standard deviation from the learned parameter (log of it by default).
     *
     * <p><b>对应 Python：{@code common/distributions.py:480-503}。</b></p>
     *
     * @param logStd the log of the standard deviation
     * @return the standard deviation
     */
    public Tensor getStd(Tensor logStd) {
        if (logStd == null) {
            return null;
        }
        Tensor std;
        if (useExpln) {
            // From gSDE paper, it allows to keep variance above zero and
            // prevent it from growing too fast.
            Tensor isNonPositive = logStd.le(new Scalar(0f)).toType(torch.ScalarType.Float);
            Tensor belowThreshold = torch.exp(logStd).mul(isNonPositive);
            // Avoid NaN: zeros values that are below zero
            Tensor isPositive = logStd.gt(new Scalar(0f)).toType(torch.ScalarType.Float);
            Tensor safeLogStd = logStd.mul(isPositive).add(new Scalar(epsilon));
            Tensor aboveThreshold = torch.log1p(safeLogStd).add(new Scalar(1f)).mul(isPositive);
            std = belowThreshold.add(aboveThreshold);
        } else {
            // Use normal exponential
            std = torch.exp(logStd);
        }

        if (fullStd) {
            return std;
        }
        if (latentSdeDim == null) {
            throw new IllegalStateException("latent_sde_dim must be set before calling get_std()");
        }
        // Reduce the number of parameters:
        return torch.ones(new long[]{latentSdeDim, actionDim}).mul(std);
    }

    /**
     * Sample weights for the noise exploration matrix, using a centered Gaussian distribution.
     *
     * <p><b>对应 Python：{@code common/distributions.py:505-517}。</b></p>
     *
     * @param logStd    the log std
     * @param batchSize the batch size
     */
    public void sampleWeights(Tensor logStd, int batchSize) {
        Tensor std = getStd(logStd);
        // weights_dist = Normal(zeros_like(std), std)
        weightsDist = new DiagGaussianDistribution(actionDim);
        weightsDist.probaDistribution(torch.zeros_like(std),
                torch.log(std.clamp(new org.bytedeco.pytorch.ScalarOptional(new Scalar(1e-12f)))));
        // Reparametrization trick to pass gradients
        // exploration_mat ~ N(0, std) with shape [latentSdeDim, actionDim]
        this.explorationMat = std.mul(torch.randn_like(std));
        // Pre-compute matrices in case of parallel exploration:
        // shape [batchSize, latentSdeDim, actionDim]
        Tensor noise = torch.randn(new long[]{Math.max(1, batchSize), std.size(0), std.size(1)});
        this.explorationMatrices = std.mul(noise);
    }

    /**
     * Create the layers and parameter that represent the distribution.
     *
     * <p><b>对应 Python：{@code common/distributions.py:519-553}。</b></p>
     *
     * @param latentDim    Dimension of the last layer of the policy (before the action layer)
     * @param logStdInit   Initial value for the log standard deviation
     * @param latentSdeDim Dimension of the last layer of the features extractor for gSDE
     * @return {@code [meanActionsNet, logStd]}
     */
    public Object[] probaDistributionNet(int latentDim, float logStdInit, Integer latentSdeDim) {
        // Network for the deterministic action, it represents the mean of the distribution
        Module meanActionsNet = new Module();
        // When we learn features for the noise, the feature dimension
        // can be different between the policy and the noise network
        this.latentSdeDim = (latentSdeDim == null) ? latentDim : latentSdeDim;
        // Reduce the number of parameters if needed
        long[] stdShape = fullStd
                ? new long[]{this.latentSdeDim, actionDim}
                : new long[]{this.latentSdeDim, 1};
        Tensor logStd = torch.ones(stdShape).mul(new Scalar(logStdInit));
        // Sample an exploration matrix
        sampleWeights(logStd, 1);
        return new Object[]{meanActionsNet, logStd};
    }

    @Override
    public Module probaDistributionNet(int latentDim) {
        Object[] r = probaDistributionNet(latentDim, -2.0f, null);
        return (Module) r[0];
    }

    /**
     * Create the distribution given its parameters (mean, std).
     *
     * <p><b>对应 Python：{@code common/distributions.py:555-568}。</b></p>
     *
     * @param meanActions the mean of the action distribution
     * @param logStd      the log standard deviation
     * @param latentSde   the latent features
     * @return this
     */
    public StateDependentNoiseDistribution probaDistribution(Tensor meanActions, Tensor logStd, Tensor latentSde) {
        // Stop gradient if we don't want to influence the features
        this.latentSde = learnFeatures ? latentSde : latentSde.detach();
        Tensor std = getStd(logStd);
        // variance = mm(latent_sde^2, std^2)
        Tensor variance = torch.mm(this.latentSde.mul(this.latentSde), std.mul(std));
        // Normal(mean_actions, sqrt(variance + epsilon))
        this.distribution = new DiagGaussianDistribution(actionDim);
        this.distribution.probaDistribution(meanActions, torch.log(torch.sqrt(variance.add(new Scalar(epsilon)))));
        return this;
    }

    @Override
    public Tensor logProb(Tensor actions) {
        Tensor gaussianActions = (bijector != null) ? bijector.inverse(actions) : actions;
        // log likelihood for a gaussian
        Tensor logProb = distribution.logProb(gaussianActions);
        // Sum along action dim
        logProb = sumIndependentDims(logProb);

        if (bijector != null) {
            // Squash correction (from original SAC implementation)
            logProb = logProb.sub(torch.sum(bijector.logProbCorrection(gaussianActions), 1));
        }
        return logProb;
    }

    @Override
    public Tensor entropy() {
        if (bijector != null) {
            // No analytical form, entropy needs to be estimated using -log_prob.mean()
            return null;
        }
        return sumIndependentDims(distribution.entropy());
    }

    @Override
    public Tensor sample() {
        Tensor noise = getNoise(this.latentSde);
        Tensor actions = distribution.mean().add(noise);
        if (bijector != null) {
            return bijector.forward(actions);
        }
        return actions;
    }

    @Override
    public Tensor mode() {
        Tensor actions = distribution.mean();
        if (bijector != null) {
            return bijector.forward(actions);
        }
        return actions;
    }

    /**
     * Compute the exploration noise.
     *
     * <p><b>对应 Python：{@code common/distributions.py:592-605}。</b></p>
     *
     * @param latentSde the latent features
     * @return the noise
     */
    public Tensor getNoise(Tensor latentSde) {
        Tensor sde = learnFeatures ? latentSde : latentSde.detach();
        // Default case: only one exploration matrix
        long[] sdeShape = sde.sizes().vec().get();
        long[] matShape = explorationMatrices.sizes().vec().get();
        if (sdeShape.length == 0 || sdeShape[0] == 1 || sdeShape[0] != matShape[0]) {
            return torch.mm(sde, explorationMat);
        }
        // Use batch matrix multiplication for efficient computation
        // (batch_size, n_features) -> (batch_size, 1, n_features)
        Tensor unsqueezed = sde.unsqueeze(1);
        // (batch_size, 1, n_actions)
        Tensor noise = torch.bmm(unsqueezed, explorationMatrices);
        return noise.squeeze(1);
    }

    /**
     * Sum the last dimension of a tensor.
     *
     * <p>Mirrors Python's {@code torch.distributions.utils.sum_independent_dims}:
     * the last {@code n} dimensions are summed, where {@code n} is inferred
     * from the batch shape ({@code batch_shape = shape[:-1]}).</p>
     *
     * @param tensor the tensor
     * @return the summed tensor
     */
    protected static Tensor sumIndependentDims(Tensor tensor) {
        if (tensor == null || tensor.isNull()) {
            return tensor;
        }
        long[] shape = tensor.sizes().vec().get();
        if (shape.length <= 1) {
            return tensor;
        }
        return tensor.sum(
                new org.bytedeco.pytorch.LongArrayRefOptional(new long[]{shape.length - 1}),
                false,
                new org.bytedeco.pytorch.ScalarTypeOptional());
    }
}
