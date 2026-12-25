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
package org.bytedeco.pytorch.rl.stable_baselines3.ddpg;

import java.util.HashMap;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Adam;
import org.bytedeco.pytorch.optim.options.AdamOptions;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BasePolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.FlattenExtractor;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;

/**
 * DDPG actor-critic policy with deterministic actor and a single Q-critic.
 */
public class DDPGPolicy extends BasePolicy {

    protected DDPGActor actor;
    protected DDPGCritic critic;
    protected DDPGCritic criticTarget;
    protected long[] netArch;
    protected ActivationFn activationFn;

    public DDPGPolicy(
            Space<?> observationSpace,
            Space<?> actionSpace,
            Schedule lrSchedule,
            long[] netArch,
            ActivationFn activationFn
    ) {
        super(observationSpace, actionSpace, lrSchedule, null);
        this.netArch = (netArch == null || netArch.length == 0) ? new long[]{400, 300} : netArch.clone();
        this.activationFn = (activationFn == null) ? ActivationFn.RELU : activationFn;

        this.featuresExtractor = new FlattenExtractor(observationSpace);
        this.featuresDim = featuresExtractor.featuresDim();
        if (this.featuresDim <= 0) {
            this.featuresDim = computeFallbackDim(observationSpace);
        }
        build();
    }

    private static int computeFallbackDim(Space<?> obsSpace) {
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(obsSpace)) {
            long[] shape = ((Box) obsSpace).getShape();
            int d = 1;
            for (long s : shape) d *= s;
            return Math.max(1, d);
        }
        return 1;
    }

    private void build() {
        try {
            int actionDim = 1;
            if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(actionSpace))
                actionDim = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxDim(actionSpace);
            actor = new DDPGActor(featuresDim, actionDim, netArch, activationFn);
            critic = new DDPGCritic(featuresDim, actionDim, netArch, activationFn);
            criticTarget = new DDPGCritic(featuresDim, actionDim, netArch, activationFn);
            copyStateDict(critic, criticTarget);
            criticTarget.eval();
            float lr = (lrSchedule != null) ? lrSchedule.getValue(1.0f) : 1e-3f;
            try { optimizer = new Adam(actor.parameters(), new AdamOptions().lr(lr)); } catch (Throwable t) {}
        } catch (Throwable t) {
            System.err.println("DDPGPolicy.build failed: " + t.getMessage());
        }
    }

    private static void copyStateDict(Module source, Module target) {
        Utils.polyakUpdate(source, target, 1.0f);
    }

    @Override
    public Prediction predict(Tensor observation, boolean deterministic) {
        if (actor == null) return new Prediction(torch.zeros(new long[]{1}));
        try {
            actor.eval();
            Tensor obs = observation;
            try { if (obs.dim() == 1) obs = obs.unsqueeze(0); } catch (Throwable t) {}
            Tensor features = extractFeatures(obs);
            return new Prediction(actor.forward(features));
        } catch (Throwable t) {
            return new Prediction(torch.zeros(new long[]{1}));
        }
    }

    public DDPGActor getActor() { return actor; }
    public DDPGCritic getCritic() { return critic; }
    public DDPGCritic getCriticTarget() { return criticTarget; }

    @Override
    public Map<String, Object> getConstructorParameters() {
        Map<String, Object> p = new HashMap<>();
        p.put("observation_space", observationSpace);
        p.put("action_space", actionSpace);
        p.put("net_arch", netArch);
        p.put("activation_fn", activationFn);
        return p;
    }
}
