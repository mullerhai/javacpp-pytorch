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

import java.util.HashMap;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Extracts a single key from a Dict observation space.
 *
 * <p>Mirrors Python's {@code stable_baselines3.common.vec_env.vec_extract_dict_obs.VecExtractDictObs}.
 * Useful when you have a goal-conditioned env with a Dict obs but you want to feed only the
 * "observation" key into a non-Dict policy (e.g. DQN on FetchReach).</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * VecEnv env = new VecExtractDictObs(baseEnv, "observation");
 * }</pre>
 *
 * <p>The terminal observation in the info dict is also rewritten to contain only the extracted
 * key (matching the Python implementation).</p>
 */
public class VecExtractDictObs extends VecEnvWrapper {

    private final String key;

    public VecExtractDictObs(VecEnv env, String key) {
        super(env);
        this.key = key;
    }

    @Override
    public Tensor[] reset() {
        Tensor[] obs = venv.reset();
        Tensor[] out = new Tensor[obs.length];
        for (int i = 0; i < obs.length; i++) {
            out[i] = extract(obs[i]);
        }
        return out;
    }

    @Override
    public StepResult<Tensor>[] step(Tensor[] actions) {
        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] raw = (StepResult<Tensor>[]) venv.step(actions);
        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] out = new StepResult[raw.length];
        for (int i = 0; i < raw.length; i++) {
            StepResult<Tensor> r = raw[i];
            Tensor obs = extract(r.observation());
            Map<String, Object> info = r.info();
            if (info != null && info.containsKey("terminal_observation")) {
                Object termObs = info.get("terminal_observation");
                if (termObs instanceof Tensor) {
                    Map<String, Object> newInfo = new HashMap<>(info);
                    newInfo.put("terminal_observation", extract((Tensor) termObs));
                    out[i] = new StepResult<>(obs, r.reward(), r.terminated(), r.truncated(), newInfo);
                } else {
                    out[i] = new StepResult<>(obs, r.reward(), r.terminated(), r.truncated(), info);
                }
            } else {
                out[i] = new StepResult<>(obs, r.reward(), r.terminated(), r.truncated(), info);
            }
        }
        return out;
    }

    @Override
    public Space<?> getObservationSpace() {
        if (observationSpace instanceof Dict) {
            return ((Dict) observationSpace).getSpace(key);
        }
        return observationSpace;
    }

    /**
     * Extract the configured {@code key} from a per-env observation.
     *
     * <p>Observations in this port may be either a {@link Tensor} (Box) or a
     * {@code Map<String, Tensor>} (Dict). The Tensor case is the default for {@link BaseVecEnv}
     * implementations; the Map case is what {@code VecExtractDictObs} replaces — i.e. the
     * underlying env returns Dict observations as plain Java maps.</p>
     */
    @SuppressWarnings("unchecked")
    private Tensor extract(Tensor t) {
        if (t == null) return null;
        try {
            // Some envs may surface Dict obs as a Map<String, Tensor>; pull the named slot.
            java.lang.reflect.Method asMap = t.getClass().getMethod("asMap");
            Object map = asMap.invoke(t);
            if (map instanceof Map) {
                Object v = ((Map<String, Object>) map).get(key);
                if (v instanceof Tensor) return (Tensor) v;
            }
        } catch (Throwable ignored) { /* fall through */ }
        return t;
    }

    public String getKey() { return key; }
}