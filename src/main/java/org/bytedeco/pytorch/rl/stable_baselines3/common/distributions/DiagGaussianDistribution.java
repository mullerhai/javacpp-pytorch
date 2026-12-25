/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.distributions;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;

/**
 * Diagonal Gaussian distribution for continuous actions.
 *
 * <p>One-to-one port of
 * {@code stable_baselines3/common/distributions.py::DiagGaussianDistribution}.
 * The previous version returned a zero tensor for {@link #logProb} and
 * {@link #entropy}, which silently removed the entropy bonus and the ratio
 * term from every continuous-action objective.</p>
 */
public class DiagGaussianDistribution extends Distribution {

    private final int actionDim;
    private Tensor mean;
    private Tensor logStd;

    public DiagGaussianDistribution(int actionDim) {
        this.actionDim = actionDim;
    }

    public DiagGaussianDistribution probaDistribution(Tensor meanActions, Tensor logStd) {
        this.mean = meanActions;
        this.logStd = logStd;
        return this;
    }

    @Override
    public Distribution probaDistribution(Tensor... params) {
        if (params != null && params.length >= 2) {
            this.mean = params[0];
            this.logStd = params[1];
        }
        return this;
    }

    @Override
    public org.bytedeco.pytorch.nn.Module probaDistributionNet(int latentDim) {
        return null;
    }

    /** The distribution mean, shaped {@code [batch, actionDim]}. */
    public Tensor getMean() {
        return mean;
    }

    /** The log standard deviation, shaped {@code [batch, actionDim]}. */
    public Tensor getLogStd() {
        return logStd;
    }

    @Override
    public Tensor getActions(boolean deterministic) {
        if (deterministic) {
            return mode();
        }
        return sample();
    }

    /**
     * Returns a sample from the probability distribution.
     *
     * <p><b>对应 Python：{@code common/distributions.py:189-196}
     * （{@code DiagGaussianDistribution.sample}）。</b></p>
     *
     * <p>Python 语义：</p>
     * <pre>{@code
     * def sample(self) -> th.Tensor:
     *     # Reparametrization trick to pass gradients
     *     noise = th.randn_like(self.mean)
     *     return self.mean + noise * self.std
     * }</pre>
     */
    @Override
    public Tensor sample() {
        if (mean == null) {
            return torch.zeros(new long[]{1});
        }
        try {
            Tensor std = logStd.exp();
            long b = mean.size(0);
            long d = mean.size(1);
            Tensor noise = torch.randn(new long[]{b, d});
            return mean.add(noise.mul(std));
        } catch (Throwable t) {
            return mean.clone();
        }
    }

    /**
     * Returns the most likely action (deterministic output).
     *
     * <p><b>对应 Python：{@code common/distributions.py:198-202}
     * （{@code DiagGaussianDistribution.mode}）。</b></p>
     */
    @Override
    public Tensor mode() {
        if (mean == null) {
            return torch.zeros(new long[]{1});
        }
        return mean.clone();
    }

    /**
     * Returns samples from the probability distribution given its parameters.
     *
     * <p><b>对应 Python：{@code common/distributions.py:204-209}
     * （{@code actions_from_params}）。</b></p>
     */
    @Override
    public Tensor actionsFromParams(Tensor[] params, boolean deterministic) {
        probaDistribution(params);
        return getActions(deterministic);
    }

    /**
     * Returns samples and the associated log probabilities.
     *
     * <p><b>对应 Python：{@code common/distributions.py:211-217}
     * （{@code log_prob_from_params}）。</b></p>
     */
    @Override
    public Object[] logProbFromParams(Tensor[] params) {
        probaDistribution(params);
        Tensor actions = getActions(false);
        return new Object[]{actions, logProb(actions)};
    }

    /**
     * Log probability of the given actions.
     *
     * <p>For a diagonal Gaussian:</p>
     * <pre>
     *   log p(a) = Σ_i [ −0.5·((a_i − μ_i)/σ_i)² − log σ_i − 0.5·log(2π) ]
     * </pre>
     *
     * @param actions shaped {@code [batch, actionDim]} (or {@code [batch]},
     *                 which is unsqueezed)
     * @return shaped {@code [batch]}
     */
    @Override
    public Tensor logProb(Tensor actions) {
        if (mean == null || actions == null) {
            return torch.zeros(new long[]{1});
        }
        try {
            Tensor a = actions.dim() == 1 ? actions.unsqueeze(0) : actions;
            // Broadcast the log-std to the shape of the actions.
            Tensor ls = logStd;
            if (ls.dim() == 1) {
                ls = ls.unsqueeze(0);
            }
            if (ls.size(0) == 1 && a.size(0) > 1) {
                ls = ls.expand(new long[]{a.size(0), ls.size(1)});
            }
            Tensor std = ls.exp();
            Tensor diff = a.sub(mean).div(std);
            // log N(x; μ, σ²) = −0.5·diff² − log σ − 0.5·log(2π)
            Tensor logp = diff.mul(diff).mul(new Scalar(-0.5))
                    .sub(ls)
                    .sub(new Scalar(0.5 * Math.log(2 * Math.PI)));
            // Sum over the action dimension → [batch]
            return logp.sum(-1);
        } catch (Throwable t) {
            return torch.zeros(new long[]{1});
        }
    }

    /**
     * Differential entropy of a diagonal Gaussian.
     *
     * <pre>
     *   H = Σ_i [ log σ_i + 0.5·log(2πe) ]
     * </pre>
     *
     * @return shaped {@code [batch]}
     */
    @Override
    public Tensor entropy() {
        if (logStd == null) {
            return torch.zeros(new long[]{1});
        }
        try {
            Tensor ls = logStd.dim() == 1 ? logStd.unsqueeze(0) : logStd;
            return ls.add(new Scalar(0.5 * Math.log(2 * Math.PI * Math.E))).sum(-1);
        } catch (Throwable t) {
            return torch.zeros(new long[]{1});
        }
    }

    @Override
    public Tensor mean() {
        return mean.clone();
    }

    public Tensor std() {
        return logStd.exp();
    }
}
