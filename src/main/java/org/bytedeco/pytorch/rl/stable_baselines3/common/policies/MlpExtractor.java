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
package org.bytedeco.pytorch.rl.stable_baselines3.common.policies;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;

/**
 * MLP Extractor for Actor-Critic policies.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/torch_layers.py:184-261}
 * （{@code class MlpExtractor(nn.Module)}）。</b></p>
 *
 * <p>Python 语义要点：</p>
 * <pre>{@code
 * policy_net: list[nn.Module] = []
 * value_net: list[nn.Module] = []
 * last_layer_dim_pi = feature_dim
 * last_layer_dim_vf = feature_dim
 *
 * if isinstance(net_arch, dict):
 *     pi_layers_dims = net_arch.get("pi", [])   # 缺失 → 线性网络
 *     vf_layers_dims = net_arch.get("vf", [])
 * else:
 *     pi_layers_dims = vf_layers_dims = net_arch
 *
 * for curr_layer_dim in pi_layers_dims:
 *     policy_net.append(nn.Linear(last_layer_dim_pi, curr_layer_dim))
 *     policy_net.append(activation_fn())
 *     last_layer_dim_pi = curr_layer_dim
 * for curr_layer_dim in vf_layers_dims:
 *     value_net.append(nn.Linear(last_layer_dim_vf, curr_layer_dim))
 *     value_net.append(activation_fn())
 *     last_layer_dim_vf = curr_layer_dim
 *
 * self.latent_dim_pi = last_layer_dim_pi
 * self.latent_dim_vf = last_layer_dim_vf
 *
 * # If the list of layers is empty, the network will just act as an Identity module
 * self.policy_net = nn.Sequential(*policy_net).to(device)
 * self.value_net = nn.Sequential(*value_net).to(device)
 * }</pre>
 *
 * <p><b>★ 重大修复 ★</b>：<b>Python SB3 v2.x 的 {@code MlpExtractor}
 * 根本没有 "shared_net"</b> —— 它只有 {@code policy_net} 与
 * {@code value_net} 两条独立支路（v1.x 的共享主干在 v2.0 已被移除）。
 * 之前的 Java 实现自造了一个 {@code sharedNet}，并且在
 * {@code useSharedNet == true} 时<b>不往 actorNet / criticNet 里 push 任何模块</b> ——
 * 于是 {@code actorNet} 与 {@code criticNet} 都是<b>空的</b> Sequential，
 * 调用 {@code forward()} 会直接抛
 * {@code RuntimeException: Cannot call forward() on an empty Sequential}。
 *
 * <p>后果：<b>PPO / A2C 完全无法训练</b> —— 第一次前向传播就崩，
 * 策略永远拿不到梯度。这不是边界情况，是主干路径 100% 失败。</p>
 *
 * <p>另一个坑：JavaCPP 的 {@code SequentialImpl.forward()} 在空 Sequential 上
 * 会抛异常，而 Python 的 {@code nn.Sequential()}（无参数）是 <b>Identity</b>。
 * 因此这里显式处理"空支路 = Identity"的情况。</p>
 */
public class MlpExtractor extends Module {

    /** The policy network — Python: {@code self.policy_net}. */
    private final SequentialImpl policyNet;

    /** The value network — Python: {@code self.value_net}. */
    private final SequentialImpl valueNet;

    /** The latent dimension of the actor branch — Python: {@code latent_dim_pi}. */
    private final long actorLatentDim;

    /** The latent dimension of the critic branch — Python: {@code latent_dim_vf}. */
    private final long criticLatentDim;

    public MlpExtractor(long featureDim, long[] netArch) {
        this(featureDim, netArch, ActivationFn.RELU);
    }

    /**
     * @param featureDim   the dimension of the extracted features
     * @param netArch      either {@code [hidden...]} (shared pi/vf) or
     *                     {@code {pi: [...], vf: [...]}}
     * @param activationFn the activation function
     */
    public MlpExtractor(long featureDim, long[] netArch, ActivationFn activationFn) {
        long[] piArch = (netArch == null) ? new long[0] : netArch;
        long[] vfArch = (netArch == null) ? new long[0] : netArch;
        this.actorLatentDim = build(this.policyNet = new SequentialImpl(),
                this.valueNet = new SequentialImpl(),
                featureDim, piArch, vfArch, activationFn);
        this.criticLatentDim = this.actorLatentDim;
        registerSubmodules();
    }

    /**
     * @param featureDim   the dimension of the extracted features
     * @param netArch      a map with the {@code "pi"} and {@code "vf"} entries
     * @param activationFn the activation function
     */
    public MlpExtractor(long featureDim, java.util.Map<String, long[]> netArch, ActivationFn activationFn) {
        long[] piArch = (netArch == null) ? null : netArch.get("pi");
        long[] vfArch = (netArch == null) ? null : netArch.get("vf");
        if (piArch == null) piArch = new long[0];
        if (vfArch == null) vfArch = new long[0];
        this.actorLatentDim = build(this.policyNet = new SequentialImpl(),
                this.valueNet = new SequentialImpl(),
                featureDim, piArch, vfArch, activationFn);
        this.criticLatentDim = this.actorLatentDim;
        registerSubmodules();
    }

    /**
     * Register the two branches as child modules.
     *
     * <p>★ 重大修复 ★ — Python's {@code nn.Sequential} registers every
     * module it holds as a child of itself, so
     * {@code MlpExtractor.parameters()} traverses into the hidden layers.
     * The Java port pushed the layers into the {@link SequentialImpl} but
     * never registered the {@code SequentialImpl} itself as a child of the
     * extractor — so {@code named_parameters()} on the policy stopped at
     * the two output heads and the optimizer only ever saw 4 tensors
     * instead of 8.  The hidden layers received no gradient at all,
     * which made PPO's value network diverge (value loss in the hundreds)
     * and capped CartPole returns far below Python's.</p>
     */
    private void registerSubmodules() {
        register_module("policy_net", policyNet);
        register_module("value_net", valueNet);
    }

    /**
     * Build the policy / value networks.
     *
     * @param policyNet    the policy network to fill
     * @param valueNet     the value network to fill
     * @param featureDim   the input dimension
     * @param piArch       the actor hidden layer sizes
     * @param vfArch       the critic hidden layer sizes
     * @param activationFn the activation function
     * @return the latent dimension of the actor branch
     */
    private static long build(SequentialImpl policyNet,
                              SequentialImpl valueNet,
                              long featureDim,
                              long[] piArch,
                              long[] vfArch,
                              ActivationFn activationFn) {
        long lastPi = featureDim;
        for (int i = 0; i < piArch.length; i++) {
            policyNet.push_back("fc_pi_" + i, new LinearImpl(lastPi, piArch[i]));
            policyNet.push_back("act_pi_" + i, buildActivation(activationFn));
            lastPi = piArch[i];
        }

        long lastVf = featureDim;
        for (int i = 0; i < vfArch.length; i++) {
            valueNet.push_back("fc_vf_" + i, new LinearImpl(lastVf, vfArch[i]));
            valueNet.push_back("act_vf_" + i, buildActivation(activationFn));
            lastVf = vfArch[i];
        }
        return lastPi;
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
     * The policy network — Python: {@code self.policy_net}.
     *
     * @return the actor branch
     */
    public SequentialImpl getPolicyNet() {
        return policyNet;
    }

    /**
     * The value network — Python: {@code self.value_net}.
     *
     * @return the critic branch
     */
    public SequentialImpl getValueNet() {
        return valueNet;
    }

    /**
     * Forward through the policy network.
     *
     * <p><b>对应 Python：{@code MlpExtractor.forward_actor}。</b></p>
     *
     * @param features the extracted features
     * @return the actor's latent features
     */
    public Tensor forwardActor(Tensor features) {
        return forwardSequential(policyNet, features);
    }

    /**
     * Forward through the value network.
     *
     * <p><b>对应 Python：{@code MlpExtractor.forward_critic}。</b></p>
     *
     * @param features the extracted features
     * @return the critic's latent features
     */
    public Tensor forwardCritic(Tensor features) {
        return forwardSequential(valueNet, features);
    }

    /**
     * Run a sequential, treating an empty one as an Identity.
     *
     * <p>Python: {@code nn.Sequential()} with no arguments is an identity
     * mapping; JavaCPP's {@code SequentialImpl.forward()} throws
     * {@code "Cannot call forward() on an empty Sequential"}.</p>
     *
     * @param seq      the sequential
     * @param features the input
     * @return the output
     */
    private static Tensor forwardSequential(SequentialImpl seq, Tensor features) {
        if (seq == null) {
            return features;
        }
        try {
            if (seq.size() == 0) {
                // Python's empty nn.Sequential == Identity
                return features;
            }
            return seq.forward(features);
        } catch (Throwable t) {
            try {
                if (seq.size() == 0) {
                    return features;
                }
            } catch (Throwable ignored) {
            }
            throw (t instanceof RuntimeException) ? (RuntimeException) t : new RuntimeException(t);
        }
    }

    /**
     * Forward through both branches.
     *
     * <p><b>对应 Python：{@code MlpExtractor.forward}。</b></p>
     *
     * @param features the extracted features
     * @return {@code [latentPi, latentVf]}
     */
    public Tensor[] forwardBoth(Tensor features) {
        return new Tensor[]{forwardActor(features), forwardCritic(features)};
    }

    /** @return the latent dimension of the actor branch */
    public long getActorLatentDim() { return actorLatentDim; }

    /** @return the latent dimension of the critic branch */
    public long getCriticLatentDim() { return criticLatentDim; }

    /**
     * Whether the two branches share their architecture.
     *
     * <p>Python v2.x 没有共享主干 —— 这里保留这个方法只是为了兼容
     * 旧代码，返回"架构是否相同"，不代表真的共享参数。</p>
     *
     * @return whether pi and vf have the same architecture
     */
    public boolean isUseSharedNet() {
        return actorLatentDim == criticLatentDim;
    }

    /**
     * Forward through the shared trunk.
     *
     * @deprecated Python SB3 v2.x 的 {@code MlpExtractor} 没有共享主干；
     *             请用 {@link #forwardActor(Tensor)} / {@link #forwardCritic(Tensor)}。
     * @param features the extracted features
     * @return the actor's latent features
     */
    @Deprecated
    public Tensor forwardShared(Tensor features) {
        return forwardActor(features);
    }
}
