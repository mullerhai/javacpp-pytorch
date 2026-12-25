/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.ddpg;

import java.util.Map;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActorCriticPolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.td3.TD3;

/**
 * Deep Deterministic Policy Gradient (DDPG) algorithm.
 *
 * <p><b>对应 Python：{@code stable_baselines3/ddpg/ddpg.py:16-137}
 * （{@code class DDPG(TD3)}）。</b></p>
 *
 * <p><b>继承关系已对齐。</b>
 * Python 里 DDPG <b>就是 TD3 的特例</b>，源码注释写得很明确：</p>
 * <pre>{@code
 * class DDPG(TD3):
 *     """
 *     Note: we treat DDPG as a special case of its successor TD3.
 *     """
 * }</pre>
 * <p>DDPG 通过给 TD3 传不同的超参来"去掉 TD3 的花招"：</p>
 * <pre>{@code
 * # Remove all tricks from TD3 to obtain DDPG:
 * # we still need to specify target_policy_noise > 0 to avoid errors
 * policy_delay=1,
 * target_noise_clip=0.0,
 * target_policy_noise=0.1,
 * ...
 * # Use only one critic
 * if "n_critics" not in self.policy_kwargs:
 *     self.policy_kwargs["n_critics"] = 1
 * }</pre>
 *
 * <p>此前 Java 版把 DDPG 直接继承 {@code OffPolicyAlgorithm}，
 * 并且 {@code train()} 里<b>完全没有训练逻辑</b>（没有 loss、没有 backward、
 * 没有 optimizer.step()）—— 也就是说 DDPG 根本没在学。
 * 现在改为继承 {@link TD3}，只覆写超参。</p>
 */
public class DDPG extends TD3 {

    public static final Map<String, Class<? extends ActorCriticPolicy>> POLICY_ALIASES = Map.of(
        "MlpPolicy", ActorCriticPolicy.class
    );

    public DDPG(
            String policyType,
            VecEnv env,
            float learningRate,
            int bufferSize,
            int batchSize,
            float tau,
            float gamma,
            int trainFreq,
            int gradientSteps,
            Integer seed,
            Device device,
            int verbose
    ) {
        super(
            policyType, env,
            learningRate,
            bufferSize, batchSize,
            tau, gamma, trainFreq, gradientSteps,
            // Remove all tricks from TD3 to obtain DDPG:
            //   policy_delay=1, target_noise_clip=0.0, target_policy_noise=0.1
            // 对应 Python: ddpg/ddpg.py:110-116
            1, 0.1f, 0.0f,
            seed, device, verbose
        );

        // Use only one critic（Python: ddpg/ddpg.py:121-122）
        this.nCritics = 1;

        _setupModel();
    }

    public static DDPG create(String policyType, VecEnv env) {
        return new DDPG(
            policyType, env,
            1e-3f, 1000000, 128, 0.995f, 0.99f, 1, 1,
            0, new Device(torch.DeviceType.CPU), 1
        );
    }
}
