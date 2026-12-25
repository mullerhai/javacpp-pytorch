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
package org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env;

import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Frame-stacking wrapper for vectorized environments. Maintains a sliding window of the last
 * {@code nStack} observations per sub-env and exposes the stacked tensor (or Dict of stacked
 * tensors) to downstream consumers.
 *
 * <p>Mirrors Python's {@code stable_baselines3.common.vec_env.vec_frame_stack.VecFrameStack}.
 * Internally delegates to {@link StackedObservations} for the actual buffering / stacking
 * logic.</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * VecEnv stacked = new VecFrameStack(baseEnv, 4, "first");
 * }</pre>
 *
 * <p>For Dict observation spaces, pass a {@code Map<String, String>} as {@code channelsOrder}
 * to control stacking order per key.</p>
 */
public class VecFrameStack extends VecEnvWrapper {

    /** Underlying stacker that holds the actual per-env buffers. */
    protected final StackedObservations stackedObs;

    /** Stacked observation space (forwarded to policies). */
    private final Space<?> stackedObsSpace;

    public VecFrameStack(VecEnv env, int nStack) {
        this(env, nStack, (String) null);
    }

    public VecFrameStack(VecEnv env, int nStack, String channelsOrder) {
        super(env);
        if (!(env.getObservationSpace() instanceof Box) &&
            !(env.getObservationSpace() instanceof Dict)) {
            throw new IllegalArgumentException(
                "VecFrameStack only works with Box and Dict observation spaces");
        }
        this.stackedObs = new StackedObservations(env.getNumEnvs(), nStack, env.getObservationSpace(), channelsOrder);
        this.stackedObsSpace = stackedObs.getStackedObservationSpace();
    }

    /**
     * Convenience overload for Dict observation spaces where each key can have its own
     * {@code channelsOrder}.
     */
    public VecFrameStack(VecEnv env, int nStack, Map<String, String> channelsOrder) {
        super(env);
        if (!(env.getObservationSpace() instanceof Dict)) {
            throw new IllegalArgumentException(
                "channelsOrder Map is only valid with Dict observation spaces");
        }
        Dict dict = (Dict) env.getObservationSpace();
        // Delegate per-key to the String overload by passing null per key (default).
        // The Map case is exposed for API parity but the current StackedObservations
        // accepts only a single channelsOrder; we treat the first key's order as global.
        String first = channelsOrder == null || channelsOrder.isEmpty() ? null : channelsOrder.values().iterator().next();
        this.stackedObs = new StackedObservations(env.getNumEnvs(), nStack, env.getObservationSpace(), first);
        this.stackedObsSpace = stackedObs.getStackedObservationSpace();
    }

    @Override
    public Space<?> getObservationSpace() {
        return stackedObsSpace;
    }

    @Override
    public Tensor[] reset() {
        Tensor[] obs = venv.reset();
        return stackedObs.reset(obs);
    }

    /**
     * Apply a step and update the per-env stack. Also folds the new observation into a new
     * {@code StepResult} so downstream consumers (e.g. VecMonitor, VecNormalize) see the
     * stacked observation.
     */
    @Override
    public StepResult<Tensor>[] step(Tensor[] actions) {
        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] raw =
            (StepResult<Tensor>[]) venv.step(actions);

        boolean[] dones = new boolean[raw.length];
        java.util.Map<String, Object>[] infos = new java.util.LinkedHashMap[raw.length];
        Tensor[] rawObs = new Tensor[raw.length];
        for (int i = 0; i < raw.length; i++) {
            StepResult<Tensor> r = raw[i];
            dones[i] = r.terminated() || r.truncated();
            infos[i] = r.info() == null ? new java.util.LinkedHashMap<>() : new java.util.LinkedHashMap<>(r.info());
            rawObs[i] = r.observation();
        }
        Tensor[] stacked = stackedObs.update(rawObs, dones, infos);

        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] out =
            new StepResult[raw.length];
        for (int i = 0; i < raw.length; i++) {
            StepResult<Tensor> r = raw[i];
            out[i] = new StepResult<>(
                stacked[i], r.reward(), r.terminated(), r.truncated(), infos[i]);
        }
        return out;
    }

    public StackedObservations getStackedObservations() {
        return stackedObs;
    }
}