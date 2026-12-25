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
package org.bytedeco.pytorch.rl.stable_baselines3.common.env_util;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Supplier;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.DummyVecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.SubprocVecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

/**
 * Helpers for creating vectorized environments from environment IDs or factories.
 *
 * <p>Mirrors sb3's {@code common.env_util}: build a VecEnv from a list of env-id strings
 * (when registered in {@code Gymnasium}) or from a list of factories, optionally using the
 * subprocess vectorized env backend.</p>
 */
public final class EnvUtil {

    private EnvUtil() {}

    /** Make a vectorized environment from a list of env-id strings. */
    public static VecEnv makeVecEnv(List<String> envIds, int nEnvs, boolean useSubproc) {
        List<Supplier<Env<?, ?>>> factories = new ArrayList<>();
        for (String id : envIds) {
            factories.add(() -> makeEnv(id));
        }
        return makeVecEnvFromFactories(factories, nEnvs, useSubproc);
    }

    public static VecEnv makeVecEnv(String envId, int nEnvs, boolean useSubproc) {
        return makeVecEnv(Arrays.asList(envId), nEnvs, useSubproc);
    }

    /** Make a VecEnv from a list of factories. */
    @SuppressWarnings({"unchecked", "rawtypes"})
    public static VecEnv makeVecEnvFromFactories(List<Supplier<Env<?, ?>>> factories, int nEnvs, boolean useSubproc) {
        if (nEnvs != factories.size()) {
            throw new IllegalArgumentException("nEnvs must equal factories.size(): " + nEnvs + " vs " + factories.size());
        }
        // Convert to array with proper type
        Supplier<Env<Tensor, Tensor>>[] factoryArray = factories.toArray(new Supplier[0]);
        if (useSubproc) {
            return new SubprocVecEnv((List) factories);
        }
        return new DummyVecEnv(factoryArray);
    }

    /** Make a single (non-vectorized) env from an id. */
    @SuppressWarnings("unchecked")
    public static Env<?, ?> makeEnv(String envId) {
        // Try Gymnasium.make via reflection
        try {
            Class<?> gymCls = Class.forName("org.bytedeco.pytorch.rl.gymnasium.Gymnasium");
            return (Env<?, ?>) gymCls.getMethod("make", String.class).invoke(null, envId);
        } catch (Throwable t) {
            throw new RuntimeException("Could not create env '" + envId + "': " + t.getMessage(), t);
        }
    }
}
