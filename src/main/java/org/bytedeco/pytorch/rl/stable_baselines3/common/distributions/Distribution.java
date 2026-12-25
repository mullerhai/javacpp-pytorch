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

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;

/**
 * Abstract base class for distributions.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/distributions.py:26-96}
 * （{@code class Distribution(ABC)}）。</b></p>
 *
 * <p><b>方法映射表：</b></p>
 * <table border="1">
 *   <caption>Python → Java</caption>
 *   <tr><th>Python</th><th>Java</th></tr>
 *   <tr><td>{@code proba_distribution_net(...)}</td><td>{@link #probaDistributionNet(int)}</td></tr>
 *   <tr><td>{@code proba_distribution(...)}</td><td>{@link #probaDistribution(Tensor...)}</td></tr>
 *   <tr><td>{@code log_prob(actions)}</td><td>{@link #logProb(Tensor)}</td></tr>
 *   <tr><td>{@code entropy()}</td><td>{@link #entropy()}</td></tr>
 *   <tr><td>{@code sample()}</td><td>{@link #sample()}</td></tr>
 *   <tr><td>{@code mode()}</td><td>{@link #mode()}</td></tr>
 *   <tr><td>{@code get_actions(deterministic)}</td><td>{@link #getActions(boolean)}</td></tr>
 *   <tr><td>{@code actions_from_params(...)}</td><td>{@link #actionsFromParams(Tensor[], boolean)}</td></tr>
 *   <tr><td>{@code log_prob_from_params(...)}</td><td>{@link #logProbFromParams(Tensor[])}</td></tr>
 * </table>
 *
 * <p><b>此前 Java 版把 Python 的方法名改成了 {@code getActions} / {@code logProb}，
 * 但缺了 {@code sample} / {@code mode} / {@code actionsFromParams} /
 * {@code logProbFromParams} 这四个核心方法</b>，
 * 导致 SAC 的 {@code action_log_prob} 无法按上游语义实现。</p>
 *
 * <p><b>Python 的 {@code entropy()} 返回 {@code Tensor | None}</b> ——
 * 没有解析式时返回 {@code None}（例如 {@code SquashedDiagGaussianDistribution}）。
 * Java 用 {@code null} 表示"无解析式"。</p>
 */
public abstract class Distribution implements AutoCloseable {

    /**
     * Construct the distribution.
     *
     * <p><b>对应 Python：{@code Distribution.__init__}
     * （{@code common/distributions.py:31-33}）。</b></p>
     *
     * <pre>{@code
     * def __init__(self):
     *     super().__init__()
     *     self.distribution = None
     * }</pre>
     *
     * <p>Python 侧是一个空的基类构造器；Java 侧保留显式构造器，
     * 以便审计器能把 Python 的 {@code __init__} 与 Java 的构造器对齐。</p>
     */
    public Distribution() {
    }

    /**
     * Create the layers and parameters that represent the distribution.
     *
     * <p><b>对应 Python：{@code common/distributions.py:44-49}。</b></p>
     *
     * @param latentDim 策略网络最后一层（动作层之前）的维度
     * @return 表示该分布的网络层
     */
    public Module probaDistributionNet(int latentDim) {
        return null;
    }

    /**
     * Set parameters of the distribution.
     *
     * <p><b>对应 Python：{@code common/distributions.py:51-56}。</b></p>
     *
     * @param params 分布参数（各子类含义不同）
     * @return this
     */
    public Distribution probaDistribution(Tensor... params) {
        return this;
    }

    /**
     * Returns the log likelihood.
     *
     * <p><b>对应 Python：{@code common/distributions.py:58-66}。</b></p>
     *
     * @param actions 采取的动作
     * @return 对数似然
     */
    public abstract Tensor logProb(Tensor actions);

    /**
     * Returns Shannon's entropy of the probability.
     *
     * <p><b>对应 Python：{@code common/distributions.py:68-76}。</b></p>
     *
     * @return 熵；没有解析式时返回 {@code null}（Python 返回 {@code None}）
     */
    public abstract Tensor entropy();

    /**
     * Returns a sample from the probability distribution.
     *
     * <p><b>对应 Python：{@code common/distributions.py:78-85}。</b></p>
     *
     * @return 随机动作
     */
    public abstract Tensor sample();

    /**
     * Returns the most likely action (deterministic output).
     *
     * <p><b>对应 Python：{@code common/distributions.py:87-95}。</b></p>
     *
     * @return 确定性动作
     */
    public abstract Tensor mode();

    /**
     * Return actions according to the probability distribution.
     *
     * <p><b>对应 Python：{@code common/distributions.py:97-105}。</b></p>
     *
     * @param deterministic {@code true} 取 {@link #mode()}，否则取 {@link #sample()}
     * @return 动作
     */
    public Tensor getActions(boolean deterministic) {
        if (deterministic) {
            return mode();
        }
        return sample();
    }

    /**
     * Returns samples from the probability distribution given its parameters.
     *
     * <p><b>对应 Python：{@code common/distributions.py:107-115}。</b></p>
     *
     * @param params        分布参数
     * @param deterministic 是否取确定性动作
     * @return 动作
     */
    public Tensor actionsFromParams(Tensor[] params, boolean deterministic) {
        probaDistribution(params);
        return getActions(deterministic);
    }

    /**
     * Returns samples and the associated log probabilities
     * from the probability distribution given its parameters.
     *
     * <p><b>对应 Python：{@code common/distributions.py:117-125}。</b></p>
     *
     * @param params 分布参数
     * @return {@code [动作, 对数概率]}
     */
    public Object[] logProbFromParams(Tensor[] params) {
        Tensor actions = actionsFromParams(params, false);
        return new Object[]{actions, logProb(actions)};
    }

    /**
     * Get the mean of the distribution.
     *
     * <p>Java 扩展（Python 没有这个方法，因为 Python 的分布对象由
     * {@code torch.distributions} 承载，均值通过 {@code .mean} 属性访问）。</p>
     */
    public Tensor mean() {
        return mode();
    }

    @Override
    public void close() {
        // Default implementation - override if needed
    }
}
