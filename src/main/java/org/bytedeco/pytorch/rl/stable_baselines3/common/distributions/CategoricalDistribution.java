/*
 * Copyright (C) 2024 torchMuller Project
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
package org.bytedeco.pytorch.rl.stable_baselines3.common.distributions;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

/**
 * Categorical distribution for discrete actions.
 */
public class CategoricalDistribution extends Distribution {

    private Tensor logits;

    /** Python: {@code distribution: Categorical}。 */
    private org.bytedeco.pytorch.distribution.Categorical distribution;

    private final int actionDim;

    public CategoricalDistribution() {
        this(0);
    }

    public CategoricalDistribution(int actionDim) {
        this.actionDim = actionDim;
    }

    /**
     * Create distribution from logits.
     *
     * <p><b>对应 Python：{@code common/distributions.py:293-296}
     * （{@code proba_distribution}）。</b></p>
     */
    public CategoricalDistribution probaDistribution(Tensor logits) {
        this.logits = logits;
        try {
            if (distribution != null) {
                distribution.close();
            }
            // ★ JavaCPP 绑定的 Categorical 构造函数收的是 **probs**，
            //   而 Python 是 Categorical(logits=action_logits)。
            //   torch.distributions.Categorical 的 logits 语义等价于 softmax(logits)，
            //   所以这里必须先做 softmax 才能保持与上游一致的概率分布。
            distribution = new org.bytedeco.pytorch.distribution.Categorical(logits.softmax(-1));
        } catch (Throwable ignored) {
            // 用不到 torch.distributions 时（自定义采样路径）可以接受
        }
        return this;
    }

    @Override
    public Distribution probaDistribution(Tensor... params) {
        if (params != null && params.length >= 1) {
            probaDistribution(params[0]);
        }
        return this;
    }

    @Override
    public org.bytedeco.pytorch.nn.Module probaDistributionNet(int latentDim) {
        return null;
    }

    /**
     * Returns a sample from the probability distribution.
     *
     * <p><b>对应 Python：{@code common/distributions.py:305-307}
     * （{@code sample} → {@code self.distribution.sample()}）。</b></p>
     */
    @Override
    public Tensor sample() {
        try {
            if (distribution != null) {
                return distribution.sample();
            }
            if (logits == null) {
                return torch.zeros(new long[]{1});
            }
            // ★ Python parity ★ — `torch.distributions.Categorical.sample()`
            // is:
            //
            //     probs_2d = self.probs.reshape(-1, self._num_events)
            //     samples_2d = torch.multinomial(probs_2d, sample_shape.numel(), True).T
            //     return samples_2d.reshape(self._extended_shape(sample_shape))
            //
            // The Java port used an inverse-CDF sampling scheme
            // (`torch.rand` + `cumsum` + `argmax`), which is a *different
            // random-number consumption pattern*: it draws one uniform per
            // sample, while `torch.multinomial` draws from the generator's
            // own categorical sampler.  Two consequences:
            //
            //   1. The action sequences diverge from Python's even when the
            //      weights are bit-identical (which they now are), so the
            //      learning curves cannot match.
            //   2. The number of RNG values drawn per step differs, so
            //      even the *shuffle* of the rollout buffer (which follows
            //      the same generator) ends up out of sync.
            //
            // Using `torch.multinomial` makes the Java port consume the
            // RNG stream in exactly the same order as Python.
            return multinomialSample(logits);
        } catch (Throwable t) {
            return torch.zeros(new long[]{1});
        }
    }

    /**
     * Draw one sample per row from a categorical distribution given logits.
     *
     * <p>Mirrors {@code torch.distributions.Categorical.sample()} for the
     * default (scalar) sample shape: {@code torch.multinomial(probs, 1,
     * replacement=True)} per batch entry.</p>
     *
     * @param logits the {@code [batch, nActions]} logits
     * @return a {@code [batch]} long tensor of sampled action indices
     */
    private static Tensor multinomialSample(Tensor logits) {
        Tensor probs = logits.softmax(-1);
        long batchSize = probs.size(0);
        // `torch.multinomial(probs_2d, 1, True)` returns [batch, 1]; the
        // `.T` in Python's implementation is a no-op for a single sample
        // per row, and the result is reshaped to [batch].
        Tensor samples = torch.multinomial(probs, 1, true, new GeneratorOptional());
        return samples.squeeze(-1);
    }

    /**
     * Returns the most likely action (deterministic output).
     *
     * <p><b>对应 Python：{@code common/distributions.py:309-311}
     * （{@code mode} → {@code th.argmax(self.distribution.probs, dim=1)}）。</b></p>
     */
    @Override
    public Tensor mode() {
        try {
            if (distribution != null) {
                return torch.argmax(distribution.getProbs(), new LongOptional(1), false);
            }
            if (logits == null) {
                return torch.zeros(new long[]{1});
            }
            return logits.argmax(new LongOptional(-1), false);
        } catch (Throwable t) {
            return torch.zeros(new long[]{1});
        }
    }

    @Override
    public Tensor getActions(boolean deterministic) {
        try {
            if (logits == null) {
                return torch.zeros(new long[]{1});
            }
            if (deterministic) {
                // argmax over the action dimension, keeping the batch dimension.
                // `logits.argmax(-1)` returns a [batch] long tensor.
                return logits.argmax(new LongOptional(-1), false);
            }

            // ★ Python parity ★ — sample with `torch.multinomial`, exactly as
            // `torch.distributions.Categorical.sample()` does.  See the note
            // in {@link #sample()}: the previous inverse-CDF implementation
            // consumed the RNG stream differently and therefore produced a
            // different action sequence from Python even with identical
            // weights.
            return multinomialSample(logits);
        } catch (Throwable t) {
            return torch.zeros(new long[]{1});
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

    /**
     * Log probability of the given actions.
     *
     * <p>Mirrors Python SB3's {@code CategoricalDistribution.log_prob(actions)}:
     * {@code log_softmax(logits)} gathered at the taken action index.</p>
     *
     * <p>The actions may arrive as a {@code [batch]} vector or as a
     * {@code [batch, 1]} column, and as floats or longs. Both are accepted and
     * the result is always a {@code [batch]} vector, so that it broadcasts
     * correctly against the {@code [batch]} log-probabilities stored in the
     * rollout buffer.</p>
     */
    @Override
    public Tensor logProb(Tensor actions) {
        if (logits == null || actions == null) {
            return torch.zeros(new long[]{1});
        }
        try {
            Tensor logProbs = logits.log_softmax(-1);   // [batch, nActions]

            // Normalise the action tensor to a [batch, 1] long index tensor.
            Tensor idx = actions;
            if (idx.dim() == 1) {
                idx = idx.unsqueeze(-1);
            }
            idx = idx.toType(ScalarType.Long);
            // Align the batch dimension with the logits.
            if (idx.size(0) != logProbs.size(0)) {
                if (logProbs.size(0) == 1) {
                    idx = idx.expand(new long[]{logProbs.size(0), idx.size(1)});
                } else if (idx.size(0) == 1) {
                    idx = idx.expand(new long[]{logProbs.size(0), idx.size(1)});
                } else {
                    throw new IllegalArgumentException(
                            "batch mismatch: logits=" + logProbs.size(0) + " actions=" + idx.size(0));
                }
            }
            if (idx.size(1) != 1) {
                idx = idx.narrow(1, 0, 1);
            }

            Tensor out = logProbs.gather(-1, idx);        // [batch, 1]
            return out.squeeze(-1);                       // [batch]
        } catch (Throwable t) {
            return torch.zeros(new long[]{1});
        }
    }

    @Override
    public Tensor entropy() {
        try {
            Tensor probs = logits.softmax(-1);
            Tensor logProbs = logits.log_softmax(-1);
            return probs.mul(logProbs).neg().sum(-1);
        } catch (Throwable t) {
            return torch.zeros(new long[]{1});
        }
    }

    @Override
    public Tensor mean() {
        try {
            return logits.argmax(new LongOptional(-1), false).toType(ScalarType.Float);
        } catch (Throwable t) {
            return torch.zeros(new long[]{1});
        }
    }
}