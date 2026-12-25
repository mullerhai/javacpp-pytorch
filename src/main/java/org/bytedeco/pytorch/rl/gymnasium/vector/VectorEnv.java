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
package org.bytedeco.pytorch.rl.gymnasium.vector;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Supplier;

import org.bytedeco.pytorch.data.numpy.NPRandomGen;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Base class for vectorized environments.
 *
 * <p>
 * A vectorized environment runs multiple environments in parallel, allowing
 * for efficient collection of experiences in reinforcement learning.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * Supplier<Env<float[], Integer>>[] factories = ...;
 * try (VectorEnv<float[], Integer> envs =
 *      VectorEnv.createSync(factories)) {
 *
 *     // Batch reset
 *     float[][] obs = envs.reset(42, null);
 *
 *     // Batch step
 *     Integer[] actions = new Integer[numEnvs];
 *     VectorStepResult<float[]> result = envs.step(actions);
 * }
 * }</pre>
 *
 * @param <ObsType> Observation type (array for batched results)
 * @param <ActType> Action type (array for batched actions)
 */
public interface VectorEnv<ObsType, ActType>
        extends AutoCloseable {

    /**
     * Get the number of parallel environments.
     *
     * @return Number of sub-environments
     */
    int getNumEnvs();

    /**
     * Reset all environments.
     *
     * @param seed Base seed for environments
     * @param options Reset options
     * @return Array of observations
     */
    ObsType[] reset(int seed, Options options);

    /**
     * Step all environments.
     *
     * <p>★ Python parity ★ — Python returns the five-tuple
     * {@code (obs, rewards, terminations, truncations, infos)} where the
     * rewards/terminations/truncations are <i>batched arrays</i> with one
     * entry per sub-environment.  This method returns the equivalent
     * {@link VectorStepResult}.</p>
     *
     * @param actions Array of actions, one per environment
     * @return Step result with batched observations, rewards and flags
     */
    VectorStepResult<ObsType> step(ActType[] actions);

    /**
     * Close all environments and release resources.
     */
    void close();

    /**
     * Get the observation space for a single environment.
     *
     * @return Single environment observation space
     */
    Space<?> getSingleObservationSpace();

    /**
     * Get the action space for a single environment.
     *
     * @return Single environment action space
     */
    Space<?> getSingleActionSpace();

    /**
     * Get the batched observation space.
     *
     * @return The batched observation space
     */
    default Space<?> getObservationSpace() {
        return getSingleObservationSpace();
    }

    /**
     * Get the batched action space.
     *
     * @return The batched action space
     */
    default Space<?> getActionSpace() {
        return getSingleActionSpace();
    }

    /**
     * Get the environment metadata.
     *
     * @return The metadata, including {@code "autoreset_mode"}
     */
    default Map<String, Object> getMetadata() {
        return Map.of();
    }

    /**
     * Render the frames of the parallel environments.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorEnv.render}, which
     * returns a tuple of rendered frames, one per sub-environment.</p>
     *
     * @return the rendered frames, or {@code null} if rendering is disabled
     */
    default Object[] render() {
        return null;
    }

    /**
     * Clean up the extra resources beyond those in the base class.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorEnv.close_extras}.
     * {@link #close()} calls this and then marks the environment closed.</p>
     */
    default void closeExtras() {
        // Sub-environments that own extra resources override this.
    }

    /**
     * Whether the vector environment has been closed.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorEnv.closed}.</p>
     *
     * @return {@code true} once {@link #close()} has been called
     */
    default boolean isClosed() {
        // ★ An interface cannot hold the flag, so the base implementation
        //   reports "not closed". Implementations that track the state
        //   (VectorWrapper, SyncVectorEnv, ...) override this method.
        return false;
    }

    /**
     * Mark the vector environment as closed.
     *
     * @param closed whether the environment is closed
     */
    default void setClosed(boolean closed) {
        // Implementations that track the closed flag override this.
    }

    /**
     * The environment's random number generator.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorEnv.np_random}.</p>
     *
     * @return the generator, or {@code null} if the environment has none
     */
    default NPRandomGen.Generator getNpRandom() {
        return null;
    }

    /**
     * The seed of the environment's random number generator.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorEnv.np_random_seed}.
     * The value is {@code -1} when the seed is unknown.</p>
     *
     * @return the seed, or {@code -1} if unknown
     */
    default long getNpRandomSeed() {
        return -1;
    }

    /**
     * Replace the environment's random number generator.
     *
     * @param generator the new generator
     */
    default void setNpRandom(NPRandomGen.Generator generator) {
        // Sub-environments that own a generator override this.
    }

    /**
     * Get the base (unwrapped) vector environment.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorEnv.unwrapped}.</p>
     *
     * @return the innermost vector environment
     */
    default VectorEnv<ObsType, ActType> unwrapped() {
        return this;
    }

    /**
     * Get the specification of the wrapped environment.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorEnv.spec}.</p>
     *
     * @return the environment specification, or {@code null}
     */
    default EnvSpec<?, ?> getSpec() {
        return null;
    }

    /**
     * Get the render mode of the vector environment.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorEnv.render_mode}.</p>
     *
     * @return the render mode, or {@code null}
     */
    default String getRenderMode() {
        return null;
    }

    /**
     * Get the size of the frames produced by {@link #render()}.
     *
     * <p>★ Python parity ★ — upstream's {@code rgb_array} render mode
     * returns an {@code np.uint8} array of shape {@code (H, W, 3)}.  The
     * Java port flattens the frame into a {@code byte[]}, so the
     * {@code (H, W)} part of the shape has to be reported separately.</p>
     *
     * @return the {@code {width, height}} pair of the rendered frame, or
     *         {@code null} when the environment does not render
     */
    default int[] getRenderFrameSize() {
        return null;
    }

    /**
     * Add a single environment's info to the vectorized info dictionary.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorEnv._add_info}.  Every
     * key of the single environment's info is paired with a boolean mask
     * {@code _key} indicating which sub-environments carry that key.</p>
     *
     * @param vectorInfos the vectorized info dictionary, updated in place
     * @param envInfo the info coming from the single environment
     * @param envNum the index of the single environment
     * @return the updated vectorized info dictionary
     */
    default Map<String, Object> addInfo(Map<String, Object> vectorInfos,
                                        Map<String, Object> envInfo,
                                        int envNum) {
        if (vectorInfos == null || envInfo == null) {
            return vectorInfos;
        }
        for (Map.Entry<String, Object> entry : envInfo.entrySet()) {
            String key = entry.getKey();
            Object value = entry.getValue();
            if (value instanceof Map) {
                @SuppressWarnings("unchecked")
                Map<String, Object> nested = (Map<String, Object>) vectorInfos.get(key);
                if (nested == null) {
                    nested = new LinkedHashMap<>();
                }
                @SuppressWarnings("unchecked")
                Map<String, Object> child =
                        (Map<String, Object>) addInfo(nested, (Map<String, Object>) value, envNum);
                vectorInfos.put(key, child);
            } else {
                Object array = vectorInfos.get(key);
                if (!(array instanceof Object[])) {
                    array = new Object[getNumEnvs()];
                }
                Object[] typed = (Object[]) array;
                if (envNum >= 0 && envNum < typed.length) {
                    typed[envNum] = value;
                }
                vectorInfos.put(key, typed);
            }

            // The boolean mask indicating which sub-environments carry the key.
            Object maskObj = vectorInfos.get("_" + key);
            boolean[] mask;
            if (maskObj instanceof boolean[]) {
                mask = (boolean[]) maskObj;
            } else {
                mask = new boolean[getNumEnvs()];
            }
            if (envNum >= 0 && envNum < mask.length) {
                mask[envNum] = true;
            }
            vectorInfos.put("_" + key, mask);
        }
        return vectorInfos;
    }

    /**
     * The string representation of this vectorized environment.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorEnv.__repr__}:</p>
     *
     * <pre>{@code
     * def __repr__(self) -> str:
     *     if self.spec is None:
     *         return f"{self.__class__.__name__}(num_envs={self.num_envs})"
     *     else:
     *         return f"{self.__class__.__name__}(num_envs={self.num_envs}, spec={self.spec})"
     * }</pre>
     *
     * @return a string identifying the vectorized environment
     */
    default String vectorToString() {
        EnvSpec<?, ?> spec = getSpec();
        if (spec == null) {
            return getClass().getSimpleName() + "(num_envs=" + getNumEnvs() + ")";
        }
        return getClass().getSimpleName() + "(num_envs=" + getNumEnvs()
                + ", spec=" + spec + ")";
    }

    /**
     * Python's {@code __repr__()} — the alias of {@link #vectorToString()}.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorEnv.__repr__}:</p>
     *
     * <pre>{@code
     * def __repr__(self) -> str:
     *     if self.spec is None:
     *         return f"{self.__class__.__name__}(num_envs={self.num_envs})"
     *     else:
     *         return f"{self.__class__.__name__}(num_envs={self.num_envs}, spec={self.spec})"
     * }</pre>
     *
     * @return a string identifying the vectorized environment
     */
    default String repr() {
        return vectorToString();
    }

    /**
     * Create a synchronous vectorized environment.
     *
     * @param <ObsType> Observation type
     * @param <ActType> Action type
     * @param factories Array of environment factories
     * @return The vectorized environment
     */
    @SuppressWarnings("unchecked")
    static <ObsType, ActType> VectorEnv<ObsType, ActType>
    createSync(Supplier<Env<ObsType, ActType>>[] factories) {
        return new SyncVectorEnv<>(factories);
    }

    /**
     * Create a synchronous vectorized environment with autoreset mode.
     *
     * @param <ObsType> Observation type
     * @param <ActType> Action type
     * @param factories Array of environment factories
     * @param autoresetMode The autoreset mode
     * @return The vectorized environment
     */
    @SuppressWarnings("unchecked")
    static <ObsType, ActType> VectorEnv<ObsType, ActType>
    createSync(Supplier<Env<ObsType, ActType>>[] factories, AutoresetMode autoresetMode) {
        return new SyncVectorEnv<>(factories, autoresetMode);
    }

    /**
     * Create an asynchronous vectorized environment.
     *
     * @param <ObsType> Observation type
     * @param <ActType> Action type
     * @param factories Array of environment factories
     * @param numWorkers Number of worker threads
     * @return The vectorized environment
     */
    @SuppressWarnings("unchecked")
    static <ObsType, ActType> VectorEnv<ObsType, ActType>
    createAsync(Supplier<Env<ObsType, ActType>>[] factories, int numWorkers) {
        return new AsyncVectorEnv<>(factories, numWorkers);
    }
}
