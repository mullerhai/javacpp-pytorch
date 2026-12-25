/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.distributions;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.distribution.Categorical;
import org.bytedeco.pytorch.global.torch;

/**
 * MultiCategorical distribution for multi discrete actions.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/distributions.py:318-374}
 * （{@code class MultiCategoricalDistribution(Distribution)}）。</b></p>
 *
 * <p><b>Python 实现要点：</b></p>
 * <ul>
 *   <li>{@code proba_distribution} 把 logits 按 {@code action_dims} 切成多段，
 *       每段建一个 {@code Categorical}；</li>
 *   <li>{@code log_prob} 对每段分别算再 {@code stack} 然后 {@code sum(dim=1)}；</li>
 *   <li>{@code entropy} 同样逐段算再求和；</li>
 *   <li>{@code sample} 逐段采样再 {@code stack}（{@code dim=1}）。</li>
 * </ul>
 */
public class MultiCategoricalDistribution extends Distribution {

    /** Python: {@code action_dims: list[int]}。 */
    protected final int[] actionDims;

    /** Python: {@code distribution: list[Categorical]}。 */
    protected final List<Categorical> distributions = new ArrayList<>();

    public MultiCategoricalDistribution(int[] actionDims) {
        this.actionDims = actionDims != null ? actionDims.clone() : new int[0];
    }

    public int[] getActionDims() {
        return actionDims.clone();
    }

    /**
     * Create the layer that represents the distribution: the logits (flattened)
     * of the MultiCategorical distribution.
     *
     * <p><b>对应 Python：{@code common/distributions.py:332-347}。</b></p>
     */
    @Override
    public org.bytedeco.pytorch.nn.Module probaDistributionNet(int latentDim) {
        return null;
    }

    /**
     * Set parameters of the distribution: split the logits and build one
     * {@code Categorical} per sub-space.
     *
     * <p><b>对应 Python：{@code common/distributions.py:349-356}。</b></p>
     */
    @Override
    public Distribution probaDistribution(Tensor... params) {
        if (params == null || params.length < 1) {
            return this;
        }
        Tensor actionLogits = params[0];
        closeDistributions();
        try {
            long offset = 0;
            for (int dim : actionDims) {
                // th.split(action_logits, list(self.action_dims), dim=1)
                Tensor split = actionLogits.narrow(1, offset, dim);
                offset += dim;
                // ★ JavaCPP 绑定的 Categorical 收的是 probs，Python 是 logits。
                distributions.add(new Categorical(split.softmax(-1)));
            }
        } catch (Throwable t) {
            throw new IllegalStateException(
                    "MultiCategoricalDistribution.probaDistribution failed: " + t.getMessage(), t);
        }
        return this;
    }

    @Override
    public Tensor logProb(Tensor actions) {
        if (actions == null || actions.isNull() || distributions.isEmpty()) {
            return torch.zeros(new long[]{1});
        }
        try {
            // th.unbind(actions, dim=1)
            List<Tensor> perAction = new ArrayList<>();
            for (long i = 0; i < actions.size(1); i++) {
                perAction.add(actions.select(1, i));
            }
            // th.stack([...], dim=1).sum(dim=1)
            TensorVector stacked = new TensorVector();
            for (int i = 0; i < distributions.size() && i < perAction.size(); i++) {
                stacked.push_back(distributions.get(i).log_prob(perAction.get(i)));
            }
            return torch.stack(stacked, 1).sum(1);
        } catch (Throwable t) {
            throw new IllegalStateException(
                    "MultiCategoricalDistribution.logProb failed: " + t.getMessage(), t);
        }
    }

    @Override
    public Tensor entropy() {
        if (distributions.isEmpty()) {
            return torch.zeros(new long[]{1});
        }
        try {
            TensorVector stacked = new TensorVector();
            for (Categorical d : distributions) {
                stacked.push_back(d.entropy());
            }
            return torch.stack(stacked, 1).sum(1);
        } catch (Throwable t) {
            throw new IllegalStateException(
                    "MultiCategoricalDistribution.entropy failed: " + t.getMessage(), t);
        }
    }

    @Override
    public Tensor sample() {
        if (distributions.isEmpty()) {
            return torch.zeros(new long[]{1});
        }
        try {
            TensorVector stacked = new TensorVector();
            for (Categorical d : distributions) {
                stacked.push_back(d.sample());
            }
            return torch.stack(stacked, 1);
        } catch (Throwable t) {
            throw new IllegalStateException(
                    "MultiCategoricalDistribution.sample failed: " + t.getMessage(), t);
        }
    }

    @Override
    public Tensor mode() {
        if (distributions.isEmpty()) {
            return torch.zeros(new long[]{1});
        }
        try {
            TensorVector stacked = new TensorVector();
            for (Categorical d : distributions) {
                // th.argmax(dist.probs, dim=1)
                stacked.push_back(torch.argmax(d.getProbs(), new LongOptional(1), false));
            }
            return torch.stack(stacked, 1);
        } catch (Throwable t) {
            throw new IllegalStateException(
                    "MultiCategoricalDistribution.mode failed: " + t.getMessage(), t);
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

    private void closeDistributions() {
        for (Categorical d : distributions) {
            try {
                d.close();
            } catch (Throwable ignored) {
                // 释放失败不影响后续流程
            }
        }
        distributions.clear();
    }

    @Override
    public void close() {
        closeDistributions();
    }
}
