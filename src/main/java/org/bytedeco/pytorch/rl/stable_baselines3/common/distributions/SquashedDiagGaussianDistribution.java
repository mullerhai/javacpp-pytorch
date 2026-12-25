/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.distributions;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

/**
 * Gaussian distribution with diagonal covariance matrix, followed by a
 * squashing function (tanh) to ensure bounds.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/distributions.py:209-271}
 * （{@code class SquashedDiagGaussianDistribution(DiagGaussianDistribution)}）。</b></p>
 *
 * <p><b>为什么这个类是 SAC 正确性的关键。</b>
 * SAC 的 actor loss 是 {@code (alpha * log_prob - min_q_pi).mean()}，
 * 这里的 {@code log_prob} <b>必须</b>包含 tanh 压缩的修正项
 * {@code sum(log(1 - tanh(u)^2 + eps))}。少了这一项，
 * 策略梯度就是错的 —— 网络会学到"输出越极端越好"，
 * 因为缺少了压缩带来的密度惩罚。</p>
 *
 * <p><b>Python 实现要点：</b></p>
 * <ul>
 *   <li>{@code sample()} 用重参数化技巧：{@code tanh(mean + std * eps)}，
 *       并把中间的 {@code gaussian_actions} 缓存下来；</li>
 *   <li>{@code log_prob(actions)} 需要<b>反 tanh</b> 回到高斯空间再算对数似然，
 *       然后减去压缩修正项；</li>
 *   <li>{@code inverse} 用 {@code TanhBijector}（数值稳定版 atanh）；</li>
 *   <li>{@code entropy()} <b>返回 {@code None}</b>（tanh 压缩后没有解析式）。</li>
 * </ul>
 */
public class SquashedDiagGaussianDistribution extends DiagGaussianDistribution {

    /**
     * Small value to avoid NaN due to numerical imprecision.
     *
     * <p>Python: {@code epsilon: float = 1e-6}。</p>
     */
    protected final float epsilon;

    /**
     * The pre-squash (Gaussian) actions, cached during {@link #sample()}.
     *
     * <p>Python: {@code self.gaussian_actions: th.Tensor | None = None}。</p>
     */
    protected Tensor gaussianActions;

    public SquashedDiagGaussianDistribution(int actionDim) {
        this(actionDim, 1e-6f);
    }

    public SquashedDiagGaussianDistribution(int actionDim, float epsilon) {
        super(actionDim);
        this.epsilon = epsilon;
    }

    @Override
    public SquashedDiagGaussianDistribution probaDistribution(Tensor meanActions, Tensor logStd) {
        super.probaDistribution(meanActions, logStd);
        return this;
    }

    @Override
    public Distribution probaDistribution(Tensor... params) {
        super.probaDistribution(params);
        return this;
    }

    /**
     * Returns a sample from the probability distribution.
     *
     * <p><b>对应 Python：{@code common/distributions.py:250-254}。</b></p>
     *
     * <p>Python 语义：</p>
     * <pre>{@code
     * def sample(self) -> th.Tensor:
     *     # Reparametrization trick to pass gradients
     *     self.gaussian_actions = super().sample()
     *     return th.tanh(self.gaussian_actions)
     * }</pre>
     */
    @Override
    public Tensor sample() {
        this.gaussianActions = super.sample();
        return torch.tanh(this.gaussianActions);
    }

    /**
     * Returns the most likely action (deterministic output).
     *
     * <p><b>对应 Python：{@code common/distributions.py:256-260}。</b></p>
     */
    @Override
    public Tensor mode() {
        this.gaussianActions = super.mode();
        return torch.tanh(this.gaussianActions);
    }

    /**
     * Log probability of the given actions, including the squash correction.
     *
     * <p><b>对应 Python：{@code common/distributions.py:231-248}。</b></p>
     *
     * <p>Python 语义：</p>
     * <pre>{@code
     * def log_prob(self, actions, gaussian_actions=None):
     *     if gaussian_actions is None:
     *         gaussian_actions = TanhBijector.inverse(actions)
     *     log_prob = super().log_prob(gaussian_actions)
     *     # Squash correction (from original SAC implementation)
     *     log_prob -= th.sum(th.log(1 - actions**2 + self.epsilon), dim=1)
     *     return log_prob
     * }</pre>
     *
     * @param actions 压缩后的动作
     * @return 对数概率（已含修正项）
     */
    @Override
    public Tensor logProb(Tensor actions) {
        return logProb(actions, null);
    }

    /**
     * Log probability with an explicit pre-squash action.
     *
     * <p><b>对应 Python：{@code common/distributions.py:231-248}
     * （{@code log_prob(actions, gaussian_actions)}）。</b></p>
     *
     * @param actions         压缩后的动作
     * @param gaussianActions 压缩前的高斯动作；{@code null} 时用 {@code TanhBijector.inverse} 反推
     * @return 对数概率（已含修正项）
     */
    public Tensor logProb(Tensor actions, Tensor gaussianActions) {
        if (actions == null || actions.isNull()) {
            return torch.zeros(new long[]{1});
        }
        Tensor gauss = gaussianActions;
        if (gauss == null || gauss.isNull()) {
            // It will be clipped to avoid NaN when inversing tanh
            gauss = TanhBijector.inverse(actions);
        }
        // Log likelihood for a Gaussian distribution
        Tensor logProb = super.logProb(gauss);
        // Squash correction (from original SAC implementation)
        // this comes from the fact that tanh is bijective and differentiable
        Tensor oneMinus = torch.ones_like(actions).sub(actions.mul(actions)).add(new Scalar(epsilon));
        Tensor correction = torch.log(oneMinus).sum(-1);
        return logProb.sub(correction);
    }

    /**
     * No analytical form; entropy needs to be estimated using {@code -log_prob.mean()}.
     *
     * <p><b>对应 Python：{@code common/distributions.py:262-266}。</b></p>
     *
     * @return {@code null}（与 Python 的 {@code None} 对应）
     */
    @Override
    public Tensor entropy() {
        return null;
    }

    /**
     * The cached pre-squash (Gaussian) actions.
     *
     * @return 高斯动作，或 {@code null}
     */
    public Tensor getGaussianActions() {
        return gaussianActions;
    }

    /**
     * Returns samples and the associated log probabilities.
     *
     * <p><b>对应 Python：{@code common/distributions.py:268-271}
     * （{@code log_prob_from_params}）。</b></p>
     *
     * <p>Python 语义：<b>复用</b> {@code self.gaussian_actions}
     * （由 {@code actions_from_params} 里的 {@code sample()} 缓存下来），
     * 避免再算一次反 tanh。</p>
     */
    @Override
    public Object[] logProbFromParams(Tensor[] params) {
        Tensor action = actionsFromParams(params, false);
        Tensor logProb = logProb(action, this.gaussianActions);
        return new Object[]{action, logProb};
    }
}
