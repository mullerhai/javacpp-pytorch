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
package org.bytedeco.pytorch.rl.stable_baselines3.common.envs;

import java.util.HashMap;
import java.util.Map;
import java.util.Random;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Multi-input environments for testing {@code MultiInputPolicy}.
 *
 * <p>Mirrors sb3's {@code common.envs.multi_input_envs}.</p>
 */
public final class MultiInputEnvs {

    private MultiInputEnvs() {}

    /**
     * Simple 2D navigation env with a dict observation containing:
     * <ul>
     *   <li>{@code observation} — 2D vector (agent position)</li>
     *   <li>{@code achieved_goal} — 2D vector (same as observation, since the goal IS the position)</li>
     *   <li>{@code desired_goal} — 2D vector (target position)</li>
     * </ul>
     * Actions are discrete (up/down/left/right). Reward is -1 until the agent reaches the goal.
     */
    public static class SimpleMultiInputEnv implements Env<Map<String, float[]>, Integer> {

        private final Random rng = new Random();
        private float[] agent;
        private float[] goal;
        private int currentStep;
        private final int maxSteps = 50;

        public SimpleMultiInputEnv() {
            this.agent = new float[]{0f, 0f};
            this.goal = new float[]{0f, 0f};
        }

        @Override
        @SuppressWarnings({"unchecked", "rawtypes"})
        public Space<Map<String, float[]>> getObservationSpace() {
            Map<String, Space<?>> subs = new HashMap<>();
            subs.put("observation", new Box(new float[]{-5, -5}, new float[]{5, 5}, new long[]{2}));
            subs.put("achieved_goal", new Box(new float[]{-5, -5}, new float[]{5, 5}, new long[]{2}));
            subs.put("desired_goal", new Box(new float[]{-5, -5}, new float[]{5, 5}, new long[]{2}));
            return (Space) new Dict(subs);
        }

        @Override
        public Space<Integer> getActionSpace() {
            return new Discrete(4);
        }

        @Override
        public ObsResult<Map<String, float[]>> reset(int seed, Options options) {
            if (seed >= 0) rng.setSeed(seed);
            agent = new float[]{(float) (rng.nextGaussian() * 0.5), (float) (rng.nextGaussian() * 0.5)};
            goal = new float[]{(float) (rng.nextGaussian() * 2.0), (float) (rng.nextGaussian() * 2.0)};
            currentStep = 0;
            return new ObsResult<>(makeObs(agent, goal), new HashMap<>());
        }

        @Override
        public StepResult<Map<String, float[]>> step(Integer action) {
            currentStep += 1;
            float step = 0.5f;
            int a = action == null ? 0 : action;
            switch (a) {
                case 0: agent[0] += step; break;
                case 1: agent[0] -= step; break;
                case 2: agent[1] += step; break;
                case 3: agent[1] -= step; break;
            }
            float reward = computeReward(agent, goal, new HashMap<>())[0];
            Map<String, float[]> obs = makeObs(agent, goal);
            boolean terminated = reward == 0f || currentStep >= maxSteps;
            Map<String, Object> info = new HashMap<>();
            info.put("is_success", reward == 0f);
            return new StepResult<>(obs, reward, terminated, false, info);
        }

        public float[] computeReward(float[] achieved, float[] desired, Map<String, Object> info) {
            int n = achieved.length / 2;
            float[] r = new float[n];
            for (int b = 0; b < n; b++) {
                float dx = achieved[b * 2] - desired[b * 2];
                float dy = achieved[b * 2 + 1] - desired[b * 2 + 1];
                r[b] = (dx * dx + dy * dy < 0.25f) ? 0f : -1f;
            }
            return r;
        }

        public float[] compute_reward(float[] achieved, float[] desired, Map<String, Object> info) {
            return computeReward(achieved, desired, info);
        }

        private Map<String, float[]> makeObs(float[] a, float[] g) {
            Map<String, float[]> m = new HashMap<>();
            m.put("observation", a.clone());
            m.put("achieved_goal", a.clone());
            m.put("desired_goal", g.clone());
            return m;
        }

        @Override
        public void close() {}
    }
}
