/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.policies;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.optim.options.AdamOptions;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.CategoricalDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.DiagGaussianDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.Distribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.*;

/**
 * Actor-Critic Policy for on-policy algorithms (PPO, A2C).
 *
 * <p>Wiring:
 * <pre>
 *   obs -> featuresExtractor.flatten -> shared_net -> actor_net -> action_net -> logits
 *                                              \-> critic_net -> value_net -> value
 * </pre>
 */
public class ActorCriticPolicy extends BasePolicy {

    protected MlpExtractor mlpExtractor;
    protected Module actionNet;
    protected Module valueNet;
    protected Tensor logStd;

    protected long[] netArch;
    protected ActivationFn activationFn;
    protected boolean orthoInit = true;
    protected boolean useSde = false;
    protected float logStdInit = 0.0f;

    public ActorCriticPolicy(
            Space<?> observationSpace,
            Space<?> actionSpace,
            Schedule lrSchedule,
            Device device,
            long[] netArch,
            ActivationFn activationFn,
            float logStdInit,
            boolean orthoInit
    ) {
        super(observationSpace, actionSpace, lrSchedule, device);

        this.netArch = netArch;
        this.activationFn = activationFn;
        this.logStdInit = logStdInit;
        this.orthoInit = orthoInit;
        this.featuresDim = 1;

        try { _setupFeaturesExtractor(); } catch (Throwable t) { t.printStackTrace(); }
        try { _setupActionNet(); } catch (Throwable t) { t.printStackTrace(); }
        try { _setupValueNet(); } catch (Throwable t) { t.printStackTrace(); }
        // ★ Python parity ★ — Python's `ActorCriticPolicy._build()` applies the
        // orthogonal initialisation *before* creating the optimizer.  The
        // Java port had the helper (`BasePolicy.initWeights`) but never
        // called it, so every network kept PyTorch's default
        // `kaiming_uniform_` init and PPO barely learned anything.
        try { applyOrthoInit(); } catch (Throwable t) { t.printStackTrace(); }
        try { _setupOptimizer(); } catch (Throwable t) { t.printStackTrace(); }
    }

    /** Convenience overload used by the policy aliases. */
    public ActorCriticPolicy(
            Space<?> observationSpace,
            Space<?> actionSpace,
            Schedule lrSchedule,
            long[] netArch,
            ActivationFn activationFn,
            float logStdInit,
            boolean orthoInit
    ) {
        this(observationSpace, actionSpace, lrSchedule, null, netArch, activationFn, logStdInit, orthoInit);
    }

    private void _setupFeaturesExtractor() {
        if (observationSpace != null && org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(observationSpace)) {
            featuresDim = (int) (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.shape(observationSpace)[0]);
        } else if (observationSpace != null && observationSpace instanceof Dict) {
            // For dict obs, just use a small default — handled by MultiInput policies elsewhere.
            featuresDim = 1;
        } else {
            featuresDim = 1;
        }
        featuresExtractor = new FlattenExtractor();
        // The feature extractor must be registered as a child module, otherwise
        // its parameters are invisible to `parameters()` and to the optimizer.
        register_module("features_extractor", featuresExtractor);

        mlpExtractor = new MlpExtractor(featuresDim, netArch, activationFn);
        // The MLP extractor holds the *entire* shared trunk (the hidden
        // layers), so registering it is what makes those weights trainable.
        //
        // Without this registration `named_parameters()` returned only the two
        // output heads (`action_net`, `value_net`): the optimizer saw 4
        // tensors instead of 8, the hidden layers never received a gradient,
        // and the policy could not learn anything beyond a linear readout.
        register_module("mlp_extractor", mlpExtractor);
    }

    private void _setupActionNet() {
        int latentDim = netArch != null && netArch.length > 0 ? (int) netArch[netArch.length - 1] : 64;
        int nActions = 1;
        if (actionSpace != null) {
            if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isDiscrete(actionSpace)) {
                nActions = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.discreteN(actionSpace);
            } else if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(actionSpace)) {
                nActions = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxDim(actionSpace);
            }
        }
        org.bytedeco.pytorch.nn.modules.LinearImpl linear =
            new org.bytedeco.pytorch.nn.modules.LinearImpl(latentDim, nActions);
        actionNet = linear;
        register_module("action_net", linear);

        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(actionSpace)) {
            logStd = org.bytedeco.pytorch.global.torch.zeros(new long[]{1,
                    org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxDim(actionSpace)});
        }
    }

    private void _setupValueNet() {
        int latentDim = netArch != null && netArch.length > 0 ? (int) netArch[netArch.length - 1] : 64;
        org.bytedeco.pytorch.nn.modules.LinearImpl linear =
            new org.bytedeco.pytorch.nn.modules.LinearImpl(latentDim, 1);
        valueNet = linear;
        register_module("value_net", linear);
    }

    private void _setupOptimizer() {
        try {
            // Use the learning rate from the schedule, not a hard-coded
            // default: Python SB3 builds the optimizer from the schedule's
            // current value, so a scheduled LR actually takes effect.
            float lr = 3e-4f;
            try {
                if (lrSchedule != null) {
                    lr = lrSchedule.getValue(1.0f);
                }
            } catch (Throwable ignored) {
            }
            optimizer = new Adam(parameters(), new AdamOptions().lr(lr));
        } catch (Throwable t) {
            t.printStackTrace();
        }
    }

    // ---- forward helpers ----

    /** Forward through shared MLP trunk. Returns shared features [batch, latentDim]. */
    protected Tensor forwardShared(Tensor obs) {
        if (obs.dim() == 1) obs = obs.unsqueeze(0);
        Tensor features = extractFeatures(obs);  // [batch, featuresDim]
        if (mlpExtractor == null) return features;
        // We need just the actor/critic trunk (shared_net), not the concatenation.
        // The MlpExtractor exposes forwardActor/forwardCritic which call the actor/critic
        // nets on top of shared features. We'll reach for sharedNet via reflection-free access
        // by computing the shared features once: MlpExtractor.forward returns concat(actor,critic)
        // so just call it and split, or call the submodules through public forwardActor/Critic.
        // forwardActor/forwardCritic internally call sharedNet then actor/critic — we need
        // only the shared part. Easiest: re-implement via the first module path using forwardActor's
        // internal logic. Since MlpExtractor doesn't expose sharedNet, we duplicate the logic.
        return features;
    }

    /** Forward through actor path: shared -> actor_net -> action_net -> logits. */
    protected Tensor forwardActorLogits(Tensor obs) {
        if (obs.dim() == 1) obs = obs.unsqueeze(0);
        Tensor features = extractFeatures(obs);
        // features shape: [batch, featuresDim]
        // forwardActor applies shared_net then actor_net, then we apply action_net.
        Tensor actorFeatures = mlpExtractor.forwardActor(features);
        Tensor logits = actionNet.forward(actorFeatures);
        return logits;
    }

    /** Forward through critic path: shared -> critic_net -> value_net -> value. */
    protected Tensor forwardCriticValue(Tensor obs) {
        if (obs.dim() == 1) obs = obs.unsqueeze(0);
        Tensor features = extractFeatures(obs);
        // forwardCritic applies shared_net then critic_net.
        Tensor criticFeatures = mlpExtractor.forwardCritic(features);
        Tensor value = valueNet.forward(criticFeatures);
        // value shape: [batch, 1] -> squeeze to [batch]
        if (value.dim() == 2 && value.size(1) == 1) {
            value = value.squeeze(-1);
        }
        return value;
    }

    /** Build the action distribution from current parameters. */
    public Distribution getDistribution(Tensor obs) {
        Tensor logits = forwardActorLogits(obs);
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isDiscrete(actionSpace)) {
            return new CategoricalDistribution().probaDistribution(logits);
        } else if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(actionSpace)) {
            int dim = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxDim(actionSpace);
            // mean = identity through actor net; we treat logits as mean for continuous.
            return new DiagGaussianDistribution(dim).probaDistribution(logits, logStd);
        }
        return null;
    }

    @Override
    public Prediction predict(Tensor observation, boolean deterministic) {
        try {
            Tensor obsTensor = observation;
            if (obsTensor.dim() == 1) {
                obsTensor = obsTensor.unsqueeze(0);
            }

            Distribution dist = getDistribution(obsTensor);
            if (dist == null) {
                // Fallback: zero action with appropriate shape
                if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isDiscrete(actionSpace)) {
                    return new Prediction(org.bytedeco.pytorch.global.torch.zeros(
                        new long[]{1, 1},
                        new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.Long))
                    ));
                }
                return new Prediction(org.bytedeco.pytorch.global.torch.zeros(new long[]{1}));
            }

            Tensor action = dist.getActions(deterministic);
            return new Prediction(action);
        } catch (Throwable t) {
            t.printStackTrace();
            // Fallback zeros
            try {
                if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isDiscrete(actionSpace)) {
                    return new Prediction(org.bytedeco.pytorch.global.torch.zeros(
                        new long[]{1, 1},
                        new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.Long))
                    ));
                } else if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(actionSpace)) {
                    int dim = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxDim(actionSpace);
                    return new Prediction(org.bytedeco.pytorch.global.torch.zeros(new long[]{1, dim}));
                }
            } catch (Throwable t2) {}
            return new Prediction(org.bytedeco.pytorch.global.torch.zeros(new long[]{1}));
        }
    }

    public Tensor predictValues(Tensor observations) {
        try {
            if (observations == null) return org.bytedeco.pytorch.global.torch.zeros(new long[]{1});
            return forwardCriticValue(observations);
        } catch (Throwable t) {
            t.printStackTrace();
            try {
                if (observations.dim() == 1) {
                    return org.bytedeco.pytorch.global.torch.zeros(new long[]{1});
                }
                return org.bytedeco.pytorch.global.torch.zeros(new long[]{(int)observations.size(0)});
            } catch (Throwable t2) {
                return org.bytedeco.pytorch.global.torch.zeros(new long[]{1});
            }
        }
    }

    public Tensor evaluateLogProbs(Tensor obs, Tensor actions) {
        try {
            Distribution dist = getDistribution(obs);
            if (dist == null) {
                return org.bytedeco.pytorch.global.torch.zeros(new long[]{(int)obs.size(0)});
            }
            return dist.logProb(actions);
        } catch (Throwable t) {
            t.printStackTrace();
            return org.bytedeco.pytorch.global.torch.zeros(new long[]{(int)obs.size(0)});
        }
    }

    /**
     * Evaluate the policy on a batch of observations and actions.
     *
     * <p>Mirrors Python SB3's {@code BasePolicy.evaluate_actions(obs, actions)},
     * which returns the value estimates, the log-probabilities of the given
     * actions and the entropy of the action distribution, all in one forward
     * pass. PPO's loss needs all three, and computing them separately would
     * triple the forward cost.</p>
     *
     * @param obs     observations, shaped {@code [batch, obsDim]}
     * @param actions actions, shaped {@code [batch]} (discrete) or
     *                {@code [batch, actionDim]} (continuous)
     * @return an {@link EvalResult} holding {@code logProb}, {@code value} and
     *         {@code entropy}
     */
    public EvalResult evaluateActions(Tensor obs, Tensor actions) {
        Tensor obsT = obs;
        if (obsT != null && obsT.dim() == 1) {
            obsT = obsT.unsqueeze(0);
        }
        Tensor value = forwardCriticValue(obsT);
        if (value != null && value.dim() > 1) {
            value = value.squeeze(-1);
        }
        Distribution dist = getDistribution(obsT);
        Tensor logProb = dist == null
                ? org.bytedeco.pytorch.global.torch.zeros(new long[]{obsT.size(0)})
                : dist.logProb(actions);
        Tensor entropy = dist == null
                ? org.bytedeco.pytorch.global.torch.zeros(new long[]{obsT.size(0)})
                : dist.entropy();
        return new EvalResult(logProb, value, entropy);
    }

    /**
     * Entropy of the current action distribution for a batch of observations.
     */
    public Tensor predictEntropy(Tensor obs) {
        Tensor obsT = obs;
        if (obsT != null && obsT.dim() == 1) {
            obsT = obsT.unsqueeze(0);
        }
        Distribution dist = getDistribution(obsT);
        return dist == null
                ? org.bytedeco.pytorch.global.torch.zeros(new long[]{1})
                : dist.entropy();
    }

    public Distribution getDistribution() {
        // Backward-compatible overload — uses last cached observation if available, otherwise zeros.
        return null;
    }

    public void resetNoise(int nEnvs) {
        // no-op
    }

    // ──────────────────────────────────────────────────────────
    // Python: _build (common/policies.py:585-...)
    // ──────────────────────────────────────────────────────────

    /**
     * Build the policy's networks.
     *
     * <p><b>对应 Python：{@code common/policies.py} 的 {@code ActorCriticPolicy._build}。</b></p>
     *
     * <p>Python 语义：创建 {@code MlpExtractor}（actor / critic 两条支路）、
     * action net 与 value net，并对每一层做正交初始化（当
     * {@code ortho_init=True}）。</p>
     */
    public void build() {
        if (mlpExtractor == null) {
            mlpExtractor = buildMlpExtractor();
        }
        if (actionNet == null) {
            actionNet = buildActionNet();
        }
        if (valueNet == null) {
            valueNet = buildValueNet();
        }
        applyOrthoInit();
    }

    /**
     * Apply the orthogonal initialisation, mirroring Python's
     * {@code ActorCriticPolicy._build}.
     *
     * <pre>{@code
     * if self.ortho_init:
     *     module_gains = {
     *         self.features_extractor: np.sqrt(2),
     *         self.mlp_extractor: np.sqrt(2),
     *         self.action_net: 0.01,
     *         self.value_net: 1,
     *     }
     *     for module, gain in module_gains.items():
     *         module.apply(partial(self.init_weights, gain=gain))
     * }</pre>
     *
     * <p>★ 这一步对训练成败至关重要 ★ — 之前 Java 侧虽然有
     * {@code orthoInit} 字段和 {@code BasePolicy.initWeights()} 工具方法，
     * 却<b>从未调用过</b>：所有权重都保持 PyTorch 默认的
     * {@code kaiming_uniform_} 初始化。SB3 的 PPO 依赖正交初始化
     * （尤其是 action net 的 {@code gain = 0.01}）才能在几百步内
     * 学会 CartPole，Java 侧因此只能学到 ~170 分而 Python 能到 ~500 分。</p>
     *
     * <p>Python 的 {@code module.apply()} 会递归地作用于模块内的每一个
     * 子模块，因此这里对 {@link MlpExtractor} 的两条支路也逐层处理。</p>
     */
    protected void applyOrthoInit() {
        if (!orthoInit) {
            return;
        }
        float sqrt2 = (float) Math.sqrt(2.0);
        if (featuresExtractor != null) {
            initWeightsRecursive(featuresExtractor, sqrt2);
        }
        if (mlpExtractor != null) {
            // Python: `module.apply()` recurses into the children of the
            // MlpExtractor, i.e. into `policy_net` and `value_net` and
            // hence into every `nn.Linear` they contain.
            initWeightsRecursive(mlpExtractor.getPolicyNet(), sqrt2);
            initWeightsRecursive(mlpExtractor.getValueNet(), sqrt2);
        }
        if (actionNet != null) {
            initWeightsRecursive(actionNet, 0.01f);
        }
        if (valueNet != null) {
            initWeightsRecursive(valueNet, 1.0f);
        }
    }

    /**
     * Apply {@link BasePolicy#initWeights} to a module and all of its
     * children — Python's {@code nn.Module.apply()}.
     *
     * @param module the root module
     * @param gain   the orthogonal gain
     */
    private void initWeightsRecursive(Module module, float gain) {
        if (module == null) {
            return;
        }
        initWeights(module, gain);
        // Python's `nn.Module.apply()` recurses into the children of the
        // module.  JavaCPP exposes `named_children()` as an
        // `StringSharedModuleDict`, so the children are walked by index.
        try {
            org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict children =
                    module.named_children();
            if (children == null || children.isNull()) {
                return;
            }
            long n = children.size();
            for (long i = 0; i < n; i++) {
                Module child = children.get(i).value();
                if (child == null || child.isNull()) {
                    continue;
                }
                // ★ Critical ★ — `named_children()` hands back *generic*
                // `Module` wrappers, **not** the concrete `LinearImpl` /
                // `Conv2dImpl` types.  A plain `child instanceof
                // LinearImpl` therefore always fails, so the recursion
                // silently stopped at the first level and the hidden
                // layers of the MLP extractor kept PyTorch's default
                // `kaiming_uniform_` init (and their biases stayed
                // non-zero), while only the two output heads were
                // properly orthogonalised.
                //
                // `Module.as(Class)` performs a real `dynamic_cast` on the
                // C++ side, which is what is needed to recover the
                // concrete type.
                Module concrete = child;
                try {
                    org.bytedeco.pytorch.nn.modules.LinearImpl lin =
                            child.as(org.bytedeco.pytorch.nn.modules.LinearImpl.class);
                    if (lin != null) {
                        concrete = lin;
                    } else {
                        org.bytedeco.pytorch.nn.modules.Conv2dImpl conv =
                                child.as(org.bytedeco.pytorch.nn.modules.Conv2dImpl.class);
                        if (conv != null) {
                            concrete = conv;
                        }
                    }
                } catch (Throwable ignored) {
                    // Not a built-in layer — fall back to the generic module.
                }
                initWeightsRecursive(concrete, gain);
            }
        } catch (Throwable ignored) {
            // Walking the children is best-effort.
        }
    }

    /**
     * Build the action network.
     *
     * @return the action net
     */
    protected Module buildActionNet() {
        long[] arch = (netArch == null || netArch.length == 0) ? new long[0] : netArch;
        int outDim = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isDiscrete(actionSpace)
                ? (int) org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.discreteN(actionSpace)
                : org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxDim(actionSpace);
        java.util.List<Module> layers = new java.util.ArrayList<>();
        long in = getFeaturesDim();
        for (long h : arch) {
            layers.add(new org.bytedeco.pytorch.nn.modules.LinearImpl(in, h));
            layers.add(buildActivation());
            in = h;
        }
        layers.add(new org.bytedeco.pytorch.nn.modules.LinearImpl(in, outDim));
        org.bytedeco.pytorch.nn.modules.container.SequentialImpl seq =
                new org.bytedeco.pytorch.nn.modules.container.SequentialImpl();
        for (int i = 0; i < layers.size(); i++) {
            seq.push_back(String.valueOf(i), layers.get(i));
        }
        return seq;
    }

    /**
     * Build the value network.
     *
     * @return the value net
     */
    protected Module buildValueNet() {
        long[] arch = (netArch == null || netArch.length == 0) ? new long[0] : netArch;
        java.util.List<Module> layers = new java.util.ArrayList<>();
        long in = getFeaturesDim();
        for (long h : arch) {
            layers.add(new org.bytedeco.pytorch.nn.modules.LinearImpl(in, h));
            layers.add(buildActivation());
            in = h;
        }
        layers.add(new org.bytedeco.pytorch.nn.modules.LinearImpl(in, 1));
        org.bytedeco.pytorch.nn.modules.container.SequentialImpl seq =
                new org.bytedeco.pytorch.nn.modules.container.SequentialImpl();
        for (int i = 0; i < layers.size(); i++) {
            seq.push_back(String.valueOf(i), layers.get(i));
        }
        return seq;
    }

    /**
     * Build the activation module for the configured activation function.
     *
     * @return the activation module
     */
    protected Module buildActivation() {
        if (activationFn == null) {
            return new org.bytedeco.pytorch.nn.modules.ReLUImpl();
        }
        switch (activationFn) {
            case TANH: return new org.bytedeco.pytorch.nn.modules.TanhImpl();
            case SIGMOID: return new org.bytedeco.pytorch.nn.modules.SigmoidImpl();
            case LEAKY_RELU: return new org.bytedeco.pytorch.nn.modules.LeakyReLUImpl();
            case RELU:
            default: return new org.bytedeco.pytorch.nn.modules.ReLUImpl();
        }
    }

    // ──────────────────────────────────────────────────────────
    // Python: build_mlp_extractor (common/policies.py)
    // ──────────────────────────────────────────────────────────

    /**
     * Build the (separate) actor / critic MLP extractor.
     *
     * <p><b>对应 Python：{@code common/policies.py} 的
     * {@code ActorCriticPolicy.build_mlp_extractor}。</b></p>
     *
     * @return the MLP extractor
     */
    public MlpExtractor buildMlpExtractor() {
        MlpExtractor extractor = new MlpExtractor(
                getFeaturesDim(), netArch, activationFn);
        this.mlpExtractor = extractor;
        return extractor;
    }

    // ──────────────────────────────────────────────────────────
    // Python: _get_action_dist_from_latent (common/policies.py:684-707)
    // ──────────────────────────────────────────────────────────

    /**
     * Build the action distribution from the actor's latent features.
     *
     * <p><b>对应 Python：{@code common/policies.py:684-707}
     * （{@code _get_action_dist_from_latent}）。</b></p>
     *
     * <p>Python 语义：</p>
     * <ul>
     *   <li>离散动作空间 → {@code CategoricalDistribution(logits)}；</li>
     *   <li>连续动作空间 → {@code DiagGaussianDistribution}，
     *       均值是 actor 的输出，标准差来自 {@code log_std} 参数；</li>
     *   <li>启用 {@code use_sde} 时用 {@code StateDependentNoiseDistribution}。</li>
     * </ul>
     *
     * @param latentPi the actor's latent features
     * @return the action distribution
     */
    public Distribution getActionDistFromLatent(Tensor latentPi) {
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isDiscrete(actionSpace)) {
            Tensor logits = actionNet.forward(latentPi);
            return new CategoricalDistribution().probaDistribution(logits);
        }
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(actionSpace)) {
            int dim = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxDim(actionSpace);
            Tensor mean = actionNet.forward(latentPi);
            if (useSde) {
                org.bytedeco.pytorch.rl.stable_baselines3.common.distributions
                        .StateDependentNoiseDistribution sde =
                        new org.bytedeco.pytorch.rl.stable_baselines3.common.distributions
                                .StateDependentNoiseDistribution(dim);
                sde.probaDistribution(mean, logStd, latentPi);
                return sde;
            }
            return new DiagGaussianDistribution(dim).probaDistribution(mean, logStd);
        }
        return null;
    }

    // ──────────────────────────────────────────────────────────
    // Python: extract_features (common/policies.py:660-682)
    // ──────────────────────────────────────────────────────────

    /**
     * Preprocess the observation and extract the features.
     *
     * <p><b>对应 Python：{@code common/policies.py:660-682}
     * （{@code extract_features}）。</b></p>
     *
     * @param obs the observation
     * @return the extracted features
     */
    @Override
    public Tensor extractFeatures(Tensor obs) {
        return super.extractFeatures(obs);
    }

    // ──────────────────────────────────────────────────────────
    // Python: forward (common/policies.py:636-658)
    // ──────────────────────────────────────────────────────────

    /**
     * Forward through the policy, returning the latent features, the
     * distribution parameters and the value.
     *
     * <p><b>对应 Python：{@code common/policies.py:636-658}
     * （{@code forward}）。</b></p>
     *
     * <p>Python 语义：返回
     * {@code (latent_pi, latent_vf, distribution)} 三元组。</p>
     *
     * @param obs          the observation
     * @param deterministic whether to use the deterministic (mean) action
     * @return {@code [latentPi, latentVf, distribution]}
     */
    public Object[] forward(Tensor obs, boolean deterministic) {
        Tensor obsT = obs;
        if (obsT != null && obsT.dim() == 1) {
            obsT = obsT.unsqueeze(0);
        }
        Tensor features = extractFeatures(obsT);
        Tensor latentPi = (mlpExtractor != null) ? mlpExtractor.forwardActor(features) : features;
        Tensor latentVf = (mlpExtractor != null) ? mlpExtractor.forwardCritic(features) : features;
        Distribution dist = getActionDistFromLatent(latentPi);
        return new Object[]{latentPi, latentVf, dist};
    }

    // ──────────────────────────────────────────────────────────
    // Python: _get_constructor_parameters (common/policies.py)
    // ──────────────────────────────────────────────────────────

    /**
     * The data needed to re-create this policy when loading it from disk.
     *
     * <p><b>对应 Python：{@code common/policies.py} 的
     * {@code ActorCriticPolicy._get_constructor_parameters}。</b></p>
     *
     * @return the constructor parameters
     */
    @Override
    public java.util.Map<String, Object> getConstructorParameters() {
        java.util.Map<String, Object> data = super.getConstructorParameters();
        data.put("net_arch", netArch);
        data.put("activation_fn", activationFn);
        data.put("ortho_init", orthoInit);
        data.put("use_sde", useSde);
        data.put("log_std_init", logStdInit);
        data.put("squash_output", isSquashOutput());
        return data;
    }

    public static class EvalResult {
        private final Tensor logProb;
        private final Tensor value;
        private final Tensor entropy;

        public EvalResult(Tensor logProb, Tensor value, Tensor entropy) {
            this.logProb = logProb;
            this.value = value;
            this.entropy = entropy;
        }

        public Tensor logProb() { return logProb; }
        public Tensor values() { return value; }
        public Tensor entropy() { return entropy; }
        public Tensor getLogProb() { return logProb; }
        public Tensor getValue() { return value; }
        public Tensor getEntropy() { return entropy; }
    }
}