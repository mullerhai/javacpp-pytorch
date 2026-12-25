/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.distributions;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.distribution.Bernoulli;
import org.bytedeco.pytorch.global.torch;

/**
 * Bernoulli distribution for MultiBinary action spaces.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/distributions.py:377-426}
 * （{@code class BernoulliDistribution(Distribution)}）。</b></p>
 *
 * <p><b>Python 实现要点：</b></p>
 * <ul>
 *   <li>{@code log_prob} 逐元素算后 {@code sum(dim=1)}；</li>
 *   <li>{@code entropy} 逐元素算后 {@code sum(dim=1)}；</li>
 *   <li>{@code mode} = {@code th.round(dist.probs)}。</li>
 * </ul>
 */
public class BernoulliDistribution extends Distribution {

    /** Python: {@code action_dims: int}。 */
    protected final int actionDims;

    /** Python: {@code distribution: Bernoulli}。 */
    protected Bernoulli distribution;

    public BernoulliDistribution(int actionDims) {
        this.actionDims = actionDims;
    }

    public int getActionDims() {
        return actionDims;
    }

    @Override
    public org.bytedeco.pytorch.nn.Module probaDistributionNet(int latentDim) {
        return null;
    }

    @Override
    public Distribution probaDistribution(Tensor... params) {
        if (params == null || params.length < 1) {
            return this;
        }
        closeDistribution();
        try {
            // ★ JavaCPP 绑定的 Bernoulli 构造函数收的是 **probs**，
            //   而 Python 是 Bernoulli(logits=action_logits)。
            //   torch.distributions.Bernoulli 的 logits 语义等价于 sigmoid(logits)，
            //   所以这里必须先做 sigmoid 才能保持与上游一致的概率分布。
            distribution = new Bernoulli(params[0].sigmoid());
        } catch (Throwable t) {
            throw new IllegalStateException(
                    "BernoulliDistribution.probaDistribution failed: " + t.getMessage(), t);
        }
        return this;
    }

    @Override
    public Tensor logProb(Tensor actions) {
        if (actions == null || actions.isNull() || distribution == null) {
            return torch.zeros(new long[]{1});
        }
        try {
            return distribution.log_prob(actions).sum(1);
        } catch (Throwable t) {
            throw new IllegalStateException(
                    "BernoulliDistribution.logProb failed: " + t.getMessage(), t);
        }
    }

    @Override
    public Tensor entropy() {
        if (distribution == null) {
            return torch.zeros(new long[]{1});
        }
        try {
            return distribution.entropy().sum(1);
        } catch (Throwable t) {
            throw new IllegalStateException(
                    "BernoulliDistribution.entropy failed: " + t.getMessage(), t);
        }
    }

    @Override
    public Tensor sample() {
        if (distribution == null) {
            return torch.zeros(new long[]{1});
        }
        try {
            return distribution.sample();
        } catch (Throwable t) {
            throw new IllegalStateException(
                    "BernoulliDistribution.sample failed: " + t.getMessage(), t);
        }
    }

    @Override
    public Tensor mode() {
        if (distribution == null) {
            return torch.zeros(new long[]{1});
        }
        try {
            // th.round(self.distribution.probs)
            return torch.round(distribution.mean());
        } catch (Throwable t) {
            throw new IllegalStateException(
                    "BernoulliDistribution.mode failed: " + t.getMessage(), t);
        }
    }

    @Override
    public Tensor actionsFromParams(Tensor[] params, boolean deterministic) {
        probaDistribution(params);
        return getActions(deterministic);
    }

    @Override
    public Object[] logProbFromParams(Tensor[] params) {
        Tensor actions = actionsFromParams(params, false);
        return new Object[]{actions, logProb(actions)};
    }

    private void closeDistribution() {
        if (distribution != null) {
            try {
                distribution.close();
            } catch (Throwable ignored) {
                // 释放失败不影响后续流程
            }
            distribution = null;
        }
    }

    @Override
    public void close() {
        closeDistribution();
    }
}
