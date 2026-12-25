/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.sac;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.SquashedDiagGaussianDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BasePolicy;

/**
 * SAC actor network: a squashed-Gaussian policy.
 *
 * <p>Mirrors Python SB3's {@code sac.policies.SACPolicy}:</p>
 * <pre>{@code
 * self.action_net = nn.Sequential(...)
 * self.action_mean = nn.Linear(latent_dim, action_dim)
 * self.action_log_std = nn.Linear(latent_dim, action_dim)
 *
 * def forward(self, obs):
 *     features = self.extract_features(obs, self.pi_features_extractor)
 *     latent_pi = self.mlp_extractor.forward_actor(features)
 *     mean = self.action_mean(latent_pi)
 *     log_std = self.action_log_std(latent_pi)
 *     log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
 *     std = torch.exp(log_std)
 *     # Reparameterisation trick
 *     normal = Normal(mean, std)
 *     x_t = normal.rsample()
 *     y_t = torch.tanh(x_t)
 *     action = y_t
 *     log_prob = normal.log_prob(x_t)
 *     # Enforcing action bound
 *     log_prob -= torch.sum(torch.log(1 - y_t.pow(2) + 1e-6), dim=1)
 *     return action, log_prob
 * }</pre>
 *
 * <p>★ Defect fixed here ★</p>
 * <p>The hidden layers were registered with {@code register_module} instead of
 * {@code push_back}. {@code register_module} only makes a child discoverable
 * for parameter enumeration — it does <b>not</b> wire it into the sequential
 * chain, so {@code network.forward(obs)} ran an <b>empty</b> module and
 * returned a tensor of the wrong shape. Every SAC forward pass was broken.</p>
 */
public class SACActor extends BasePolicy {

    /** Lower clamp bound on the log standard deviation (Python: {@code LOG_STD_MIN}). */
    public static final float LOG_STD_MIN = -20f;
    /** Upper clamp bound on the log standard deviation (Python: {@code LOG_STD_MAX}). */
    public static final float LOG_STD_MAX = 2f;

    protected SequentialImpl network;
    protected LinearImpl actionMean;
    protected LinearImpl actionLogStd;

    /** The action-space dimension. */
    protected long actionDim;

    public SACActor(long obsDim, long actionDim, Device device, float learningRate) {
        this(obsDim, actionDim, new long[]{256, 256}, ActivationFn.RELU);
    }

    /**
     * Construct an SAC actor with the given architecture and activation.
     *
     * @param obsDim        observation dimension
     * @param actionDim     action dimension
     * @param netArch       hidden layer sizes (the last entry is the latent dim)
     * @param activationFn  activation function
     */
    public SACActor(long obsDim, long actionDim, long[] netArch, ActivationFn activationFn) {
        super(makeObsSpace(obsDim), makeActionSpace(actionDim), null, null);
        this.actionDim = actionDim;
        this.netArch = (netArch == null || netArch.length == 0) ? new long[]{256, 256} : netArch.clone();
        this.activationFn = (activationFn == null) ? ActivationFn.RELU : activationFn;
        // Python: `super().__init__(observation_space, action_space,
        //         features_extractor=features_extractor,
        //         normalize_images=normalize_images, squash_output=True)`
        this.squashOutput = true;

        long[] arch = this.netArch;
        long latentDim = arch[arch.length - 1];

        SequentialImpl net = new SequentialImpl();
        long in = obsDim;
        for (int i = 0; i < arch.length; i++) {
            net.push_back("fc" + i, new LinearImpl(in, arch[i]));
            net.push_back("act" + i, buildActivation(this.activationFn));
            in = arch[i];
        }
        this.network = net;
        this.actionMean = new LinearImpl(in, actionDim);
        this.actionLogStd = new LinearImpl(in, actionDim);

        register_module("network", network);
        register_module("action_mean", actionMean);
        register_module("action_log_std", actionLogStd);
    }

    /**
     * Build the synthetic observation space used by the actor.
     *
     * <p>Python 的 {@code Actor} 接收的是真正的 {@code observation_space}；
     * Java 侧的构造器只拿到维度，所以这里构造一个等价的
     * {@link org.bytedeco.pytorch.rl.gymnasium.spaces.Box}。</p>
     */
    private static org.bytedeco.pytorch.rl.gymnasium.spaces.Space<?> makeObsSpace(long obsDim) {
        return new org.bytedeco.pytorch.rl.gymnasium.spaces.Box(
                Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY, new long[]{Math.max(1, obsDim)});
    }

    /**
     * Build the synthetic action space used by the actor.
     *
     * <p>Python 的 {@code Actor} 接收的是真正的 {@code spaces.Box}；
     * Java 侧的构造器只拿到维度，所以这里构造一个等价的 {@link Box}。</p>
     */
    private static org.bytedeco.pytorch.rl.gymnasium.spaces.Space<?> makeActionSpace(long actionDim) {
        return new org.bytedeco.pytorch.rl.gymnasium.spaces.Box(
                -1.0f, 1.0f, new long[]{Math.max(1, actionDim)});
    }

    private static Module buildActivation(ActivationFn fn) {
        if (fn == null) return new ReLUImpl();
        switch (fn) {
            case TANH: return new TanhImpl();
            case SIGMOID: return new SigmoidImpl();
            case LEAKY_RELU: return new LeakyReLUImpl();
            case RELU:
            default: return new ReLUImpl();
        }
    }

    /**
     * Stochastic forward (reparameterised): sample an action with
     * {@code mean + std * N(0, I)}, then squash it with {@code tanh}.
     *
     * <p><b>对应 Python：{@code stable_baselines3/sac/policies.py:166-169}
     * （{@code Actor.forward} → {@code self.action_dist.actions_from_params(...)}）。</b></p>
     */
    public Tensor forward(Tensor obs, boolean deterministic) {
        Tensor features = network.forward(obs);
        Tensor mean = actionMean.forward(features);
        if (deterministic) {
            return torch.tanh(mean);
        }
        Tensor logStd = clampLogStd(actionLogStd.forward(features));
        Tensor std = logStd.exp();
        Tensor noise = torch.randn_like(mean);
        Tensor action = mean.add(std.mul(noise));
        return torch.tanh(action);
    }

    /**
     * Backward-compatible single-arg forward.
     */
    public Tensor forward(Tensor obs) {
        return forward(obs, false);
    }

    /**
     * The standard deviation of the Gaussian action distribution.
     *
     * <p><b>对应 Python：{@code stable_baselines3/sac/policies.py:123-135}
     * （{@code Actor.get_std}）。</b></p>
     *
     * @param obs the observation, shaped {@code [batch, obsDim]}
     * @return the standard deviation, shaped {@code [batch, actionDim]}
     */
    public Tensor getStd(Tensor obs) {
        Tensor features = network.forward(obs);
        Tensor logStd = clampLogStd(actionLogStd.forward(features));
        return logStd.exp();
    }

    /**
     * Sample new weights for the exploration matrix (gSDE).
     *
     * <p><b>对应 Python：{@code stable_baselines3/sac/policies.py:137-145}
     * （{@code Actor.reset_noise}）。</b></p>
     *
     * <p>Python 语义：把 {@code action_dist} 的 exploration matrix 重新采样，
     * 用于 gSDE 的并行探索。本实现没有启用 gSDE，因此是空操作。</p>
     *
     * @param batchSize the number of exploration matrices to sample
     */
    public void resetNoise(int batchSize) {
        // gSDE is not enabled in this implementation — nothing to reset.
    }

    /**
     * Sample an action together with its log-probability.
     *
     * <p><b>对应 Python：{@code stable_baselines3/sac/policies.py:170-174}
     * （{@code Actor.action_log_prob}）。</b></p>
     *
     * <p>Python 语义：</p>
     * <pre>{@code
     * def action_log_prob(self, obs):
     *     mean_actions, log_std, kwargs = self.get_action_dist_params(obs)
     *     return self.action_dist.log_prob_from_params(mean_actions, log_std, **kwargs)
     * }</pre>
     *
     * <p><b>实现说明。</b>
     * 这里直接用 {@link org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.SquashedDiagGaussianDistribution}
     * （而不是自己重算一遍 tanh 修正项），这样才能保证：
     * </p>
     * <ul>
     *   <li>log-prob 的<b>数值稳定性</b>与上游一致
     *       （上游用 {@code TanhBijector.atanh} 的 {@code log1p} 形式，
     *        旧的 {@code 0.5*log((1+x)/(1-x))} 在 |x|→1 时会溢出成 inf）；</li>
     *   <li>压缩修正项的<b>求和维度</b>与上游一致（{@code dim=1}）。</li>
     * </ul>
     *
     * @param obs 观测（已经过特征提取）
     * @return 二元数组 {@code [action, logProb]}
     */
    public Tensor[] forwardWithLogProb(Tensor obs) {
        Tensor features = network.forward(obs);
        Tensor mean = actionMean.forward(features);
        Tensor logStd = clampLogStd(actionLogStd.forward(features));

        // Python: self.action_dist.log_prob_from_params(mean_actions, log_std)
        SquashedDiagGaussianDistribution dist = new SquashedDiagGaussianDistribution((int) actionDim);
        Object[] res = dist.logProbFromParams(new Tensor[]{mean, logStd});
        return new Tensor[]{(Tensor) res[0], (Tensor) res[1]};
    }

    /**
     * The log-probability of a given action under the current policy.
     *
     * <p><b>对应 Python：{@code stable_baselines3/common/distributions.py:231-248}
     * （{@code SquashedDiagGaussianDistribution.log_prob}）。</b></p>
     *
     * <p>Python 语义：反 tanh 回到高斯空间 → 算高斯对数似然 → 减压缩修正项。
     * 旧的 Java 实现直接用 {@code torch.atanh}，在 |y|→1 时会溢出；
     * 现在统一走 {@code TanhBijector.inverse}（内部先 clip 再用 log1p 形式）。</p>
     *
     * @param obs    observation features
     * @param action the (squashed) action
     * @return the log-probability, shaped {@code [batch]}
     */
    public Tensor getLogProb(Tensor obs, Tensor action) {
        Tensor features = network.forward(obs);
        Tensor mean = actionMean.forward(features);
        Tensor logStd = clampLogStd(actionLogStd.forward(features));

        SquashedDiagGaussianDistribution dist = new SquashedDiagGaussianDistribution((int) actionDim);
        dist.probaDistribution(mean, logStd);
        return dist.logProb(action);
    }

    /** Clamp the log standard deviation to the Python bounds. */
    private static Tensor clampLogStd(Tensor logStd) {
        return logStd.clamp(new ScalarOptional(new Scalar(LOG_STD_MIN)),
                new ScalarOptional(new Scalar(LOG_STD_MAX)));
    }

    /** @return the action dimension of this actor. */
    public long getActionDim() {
        return actionDim;
    }

    // ──────────────────────────────────────────────────────────
    // Python: Actor._get_constructor_parameters / get_action_dist_params
    //         / action_log_prob / _predict  (sac/policies.py:105-178)
    // ──────────────────────────────────────────────────────────

    /**
     * Get the parameters of the action distribution.
     *
     * <p><b>对应 Python：{@code Actor.get_action_dist_params}
     * （{@code stable_baselines3/sac/policies.py:147-170}）。</b></p>
     *
     * <pre>{@code
     * def get_action_dist_params(self, obs):
     *     features = self.extract_features(obs, self.features_extractor)
     *     latent_pi = self.latent_pi(features)
     *     mean_actions = self.mu(latent_pi)
     *     if self.use_sde:
     *         return mean_actions, self.log_std, dict(latent_sde=latent_pi)
     *     else:
     *         # Unstructured exploration (Original implementation)
     *         log_std = self.log_std(latent_pi)  # type: ignore[operator]
     *         return mean_actions, log_std, {}
     * }</pre>
     *
     * @param obs the observation, shaped {@code [batch, obsDim]}
     * @return {@code [meanActions, logStd, kwargs]}
     */
    public Object[] getActionDistParams(Tensor obs) {
        Tensor features = network.forward(obs);
        Tensor mean = actionMean.forward(features);
        Tensor logStd = clampLogStd(actionLogStd.forward(features));
        // 非 gSDE 路径：kwargs 为空
        return new Object[]{mean, logStd, new java.util.LinkedHashMap<String, Object>()};
    }

    /**
     * Sample an action together with its log-probability.
     *
     * <p><b>对应 Python：{@code Actor.action_log_prob}
     * （{@code stable_baselines3/sac/policies.py:172-175}）。</b></p>
     *
     * <pre>{@code
     * def action_log_prob(self, obs):
     *     mean_actions, log_std, kwargs = self.get_action_dist_params(obs)
     *     return self.action_dist.log_prob_from_params(mean_actions, log_std, **kwargs)
     * }</pre>
     *
     * @param obs the observation, shaped {@code [batch, obsDim]}
     * @return {@code [action, logProb]}
     */
    public Tensor[] actionLogProb(Tensor obs) {
        Object[] params = getActionDistParams(obs);
        SquashedDiagGaussianDistribution dist = new SquashedDiagGaussianDistribution((int) actionDim);
        Object[] res = dist.logProbFromParams(new Tensor[]{(Tensor) params[0], (Tensor) params[1]});
        return new Tensor[]{(Tensor) res[0], (Tensor) res[1]};
    }

    /**
     * Predict an action for the given observation.
     *
     * <p><b>对应 Python：{@code Actor._predict}
     * （{@code stable_baselines3/sac/policies.py:177-178}）。</b></p>
     *
     * <pre>{@code
     * def _predict(self, observation, deterministic: bool = False) -> th.Tensor:
     *     return self(observation, deterministic)
     * }</pre>
     *
     * @param observation  the observation
     * @param deterministic whether to use the deterministic (mean) action
     * @return the action
     */
    /**
     * Predict a <b>tensor</b> action for the given observation.
     *
     * <p><b>对应 Python：{@code Actor._predict}
     * （{@code stable_baselines3/sac/policies.py:177-178}）。</b></p>
     *
     * <pre>{@code
     * def _predict(self, observation: PyTorchObs, deterministic: bool = False) -> th.Tensor:
     *     return self(observation, deterministic)
     * }</pre>
     *
     * <p>注意：Java 侧的 {@link BasePolicy#predict(Tensor, boolean)} 返回的是
     * {@link org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction}，
     * 与 Python 的 {@code _predict}（返回 Tensor）不是同一个东西 ——
     * 这里用 {@code predictTensor} 表达 Python 的语义。</p>
     *
     * @param observation  the observation
     * @param deterministic whether to use the deterministic (mean) action
     * @return the action tensor
     */
    public Tensor predictTensor(Tensor observation, boolean deterministic) {
        return forward(observation, deterministic);
    }

    /**
     * Predict an action (the {@link org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction}
     * flavour required by {@link BasePolicy}).
     *
     * <p><b>对应 Python：{@code Actor._predict}
     * （{@code stable_baselines3/sac/policies.py:177-178}）。</b></p>
     *
     * @param observation  the observation
     * @param deterministic whether to use the deterministic (mean) action
     * @return the prediction
     */
    @Override
    public org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction
            predict(Tensor observation, boolean deterministic) {
        return new org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction(
                forward(observation, deterministic));
    }

    /**
     * Get the constructor parameters of this actor (for checkpointing).
     *
     * <p><b>对应 Python：{@code Actor._get_constructor_parameters}
     * （{@code stable_baselines3/sac/policies.py:105-119}）。</b></p>
     *
     * <pre>{@code
     * def _get_constructor_parameters(self) -> dict[str, Any]:
     *     data = super()._get_constructor_parameters()
     *     data.update(dict(
     *         net_arch=self.net_arch,
     *         features_dim=self.features_dim,
     *         activation_fn=self.activation_fn,
     *         use_sde=self.use_sde,
     *         log_std_init=self.log_std_init,
     *         full_std=self.full_std,
     *         use_expln=self.use_expln,
     *         features_extractor=self.features_extractor,
     *         clip_mean=self.clip_mean,
     *     ))
     *     return data
     * }</pre>
     *
     * @return the constructor parameters
     */
    public java.util.Map<String, Object> getConstructorParameters() {
        java.util.Map<String, Object> data = new java.util.LinkedHashMap<>();
        data.put("observation_space", null);
        data.put("action_space", null);
        data.put("net_arch", netArch);
        data.put("activation_fn", activationFn);
        data.put("use_sde", false);
        data.put("log_std_init", LOG_STD_INIT);
        data.put("full_std", true);
        data.put("use_expln", false);
        data.put("clip_mean", 2.0f);
        data.put("squash_output", true);
        return data;
    }

    /** The initial log standard deviation (Python: {@code log_std_init}). */
    public static final float LOG_STD_INIT = -3.0f;

    /** The hidden layer sizes of this actor. */
    protected final long[] netArch;

    /** The activation function of this actor. */
    protected final ActivationFn activationFn;
}
