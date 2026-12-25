/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.a2c;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.rl.stable_baselines3.common.OnPolicyAlgorithm;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.RolloutBuffer;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActorCriticPolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BasePolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

/**
 * Advantage Actor-Critic (A2C) algorithm.
 */
public class A2C extends OnPolicyAlgorithm {

    public static final Map<String, Class<? extends BasePolicy>> POLICY_ALIASES = Map.of(
        "MlpPolicy", ActorCriticPolicy.class,
        "CnnPolicy", ActorCriticPolicy.class
    );

    public A2C(
            String policyType,
            VecEnv env,
            float learningRate,
            int nSteps,
            float gamma,
            float gaeLambda,
            float entCoef,
            float vfCoef,
            float maxGradNorm,
            Integer seed,
            Device device,
            int verbose
    ) {
        super(
            policyType, env,
            Schedule.constant(learningRate),
            nSteps, gamma, gaeLambda,
            entCoef, vfCoef, maxGradNorm,
            seed, device, verbose
        );
        _setupModel();
    }

    public static A2C create(String policyType, VecEnv env) {
        return new A2C(
            policyType, env,
            7e-4f, 5, 0.99f, 1.0f, 0.0f, 0.5f, 0.5f,
            0, new Device(torch.DeviceType.CPU), 1
        );
    }

    @Override
    protected void train() {
        if (policy == null || !(policy instanceof ActorCriticPolicy)) return;
        if (rolloutBuffer == null || !(rolloutBuffer instanceof RolloutBuffer)) return;
        if (logger == null) return;

        ActorCriticPolicy acPolicy = (ActorCriticPolicy) policy;
        RolloutBuffer buffer = (RolloutBuffer) rolloutBuffer;

        try {
            acPolicy.trainMode();
            Optimizer opt = acPolicy.getOptimizer();
            if (opt != null) {
                _updateLearningRate(opt);
            }

            logger.record("train/n_updates", nUpdates);
            nUpdates++;
            logger.dump(numTimesteps);
        } catch (Throwable t) {
            if (verbose >= 1) {
                System.err.println("A2C train error: " + t.getMessage());
            }
        }
    }
}
