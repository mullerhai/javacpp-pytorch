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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Supplier;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.spaces.utils.SpaceUtils;

/**
 * Vectorized environment that serially runs multiple environments.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium/vector/sync_vector_env.py} {@code class SyncVectorEnv}.</p>
 *
 * <p>★ Example ★</p>
 *
 * <pre>{@code
 * Supplier<Env<float[], Integer>>[] factories = new Supplier[]{
 *     () -> Gymnasium.make("Pendulum-v1"),
 *     () -> Gymnasium.make("Pendulum-v1"),
 * };
 *
 * try (SyncVectorEnv<float[], Integer> envs =
 *      new SyncVectorEnv<>(factories, AutoresetMode.NEXT_STEP)) {
 *
 *     float[][] obs = envs.reset(42, null);
 *     VectorStepResult<float[]> result = envs.step(new Integer[]{0, 0});
 *     result.rewards();      // double[] — one reward per sub-environment
 *     result.terminations(); // boolean[]
 *     result.truncations();  // boolean[]
 * }
 * }</pre>
 *
 * <p>★ Behavioural notes ★</p>
 *
 * <ul>
 *   <li>The rewards, terminations and truncations are returned as
 *       <i>batched arrays</i> — one entry per sub-environment — exactly like
 *       Python.  The previous Java implementation folded the rewards into an
 *       average and hid the per-environment flags inside the info map,
 *       which made it impossible to implement the standard
 *       {@code terminated || truncated} training loop.</li>
 *   <li>{@link AutoresetMode#NEXT_STEP} resets a sub-environment on the step
 *       <i>after</i> it terminated, returning a zero reward.</li>
 *   <li>{@link AutoresetMode#SAME_STEP} resets a sub-environment on the step
 *       <i>that</i> it terminated and reports the final observation in
 *       {@code info["final_obs"]}.</li>
 *   <li>{@link AutoresetMode#DISABLED} leaves the sub-environment in its
 *       terminal state; the user is responsible for resetting it.</li>
 * </ul>
 *
 * @param <ObsType> Observation type for individual environments
 * @param <ActType> Action type for individual environments
 */
public class SyncVectorEnv<ObsType, ActType>
        implements VectorEnv<ObsType, ActType> {

    /** The individual environments */
    private final Env<ObsType, ActType>[] environments;

    /** Number of parallel environments */
    private final int numEnvs;

    /** Autoreset mode */
    private final AutoresetMode autoresetMode;

    /** Single observation space */
    private final Space<?> singleObservationSpace;

    /** Single action space */
    private final Space<?> singleActionSpace;

    /** The batched observation space */
    private final Space<?> observationSpace;

    /** The batched action space */
    private final Space<?> actionSpace;

    /** Current observations for each environment */
    private ObsType[] currentObservations;

    /** The per-environment rewards of the last step. */
    private final double[] rewards;

    /** The per-environment termination flags of the last step. */
    private final boolean[] terminations;

    /** The per-environment truncation flags of the last step. */
    private final boolean[] truncations;

    /** The per-environment "needs autoreset" flags. */
    private final boolean[] autoresetEnvs;

    /** The metadata of the vector environment, including the autoreset mode. */
    private final Map<String, Object> metadata;

    /**
     * Create a SyncVectorEnv with the default {@code NEXT_STEP} autoreset mode.
     *
     * @param factories Array of environment factories
     */
    @SuppressWarnings("unchecked")
    public SyncVectorEnv(Supplier<Env<ObsType, ActType>>[] factories) {
        this(factories, AutoresetMode.NEXT_STEP);
    }

    /**
     * Create a SyncVectorEnv with specified autoreset mode.
     *
     * <p>★ Python parity ★ — upstream's default is
     * {@code AutoresetMode.NEXT_STEP}.  The previous Java default was
     * {@code DISABLED}, which silently diverged from Python's training loop
     * semantics.</p>
     *
     * @param factories Array of environment factories
     * @param autoresetMode Autoreset mode
     */
    @SuppressWarnings("unchecked")
    public SyncVectorEnv(Supplier<Env<ObsType, ActType>>[] factories, AutoresetMode autoresetMode) {
        Objects.requireNonNull(factories, "factories cannot be null");
        Objects.requireNonNull(autoresetMode, "autoresetMode cannot be null");

        if (factories.length == 0) {
            throw new IllegalArgumentException("At least one environment is required");
        }

        this.numEnvs = factories.length;
        this.autoresetMode = autoresetMode;
        this.environments = (Env<ObsType, ActType>[]) new Env[numEnvs];

        // Create all environments
        for (int i = 0; i < numEnvs; i++) {
            this.environments[i] = Objects.requireNonNull(factories[i].get(),
                "Factory " + i + " returned null");
        }

        this.currentObservations = newObservationArray();

        // Get spaces from first environment
        this.singleObservationSpace = environments[0].getObservationSpace();
        this.singleActionSpace = environments[0].getActionSpace();
        this.observationSpace = batchSpace(singleObservationSpace, numEnvs);
        this.actionSpace = batchSpace(singleActionSpace, numEnvs);

        // Check that the sub-environments agree on their spaces.
        for (Env<ObsType, ActType> env : environments) {
            if (!SpaceUtils.isSpaceDtypeShapeEquiv(singleObservationSpace, env.getObservationSpace())) {
                throw new IllegalArgumentException(
                        "SyncVectorEnv(..., observation_mode='same') however the sub-environments observation "
                        + "spaces are not equivalent. single_observation_space=" + singleObservationSpace
                        + ", sub-environment observation_space=" + env.getObservationSpace()
                        + ". If this is intentional, use a custom observation mode instead.");
            }
            if (!SpaceUtils.isSpaceDtypeShapeEquiv(singleActionSpace, env.getActionSpace())) {
                throw new IllegalArgumentException(
                        "Sub-environment action space doesn't make the `single_action_space`, action_space="
                        + env.getActionSpace() + ", single_action_space=" + singleActionSpace);
            }
        }

        // Copy the metadata such that we don't modify the sub-environment's
        // (class-level) metadata.
        this.metadata = new LinkedHashMap<>(environments[0].getMetadata() == null
                ? Map.of() : environments[0].getMetadata());
        this.metadata.put("autoreset_mode", autoresetMode.getValue());

        this.rewards = new double[numEnvs];
        this.terminations = new boolean[numEnvs];
        this.truncations = new boolean[numEnvs];
        this.autoresetEnvs = new boolean[numEnvs];
    }

    /**
     * Allocate an array of observations.
     *
     * <p>★ The array's runtime component type must be the observation type
     * itself (e.g. {@code float[][]} for {@code ObsType = float[]}), so that
     * the result can be assigned to a typed variable without a cast.  Using
     * {@code new Object[n]} and casting produces an {@code Object[]} that
     * blows up on the first array access.</p>
     *
     * @return a new observation array
     */
    @SuppressWarnings("unchecked")
    private ObsType[] newObservationArray() {
        return (ObsType[]) java.lang.reflect.Array.newInstance(
                observationArrayComponentType(), numEnvs);
    }

    /**
     * The runtime component type of the observation array.
     *
     * <p>For {@code ObsType = float[]}, the observation array is a
     * {@code float[][]}, so the component type is {@code float[]} — which is
     * exactly the class of a sampled observation.</p>
     *
     * @return the component class
     */
    private Class<?> observationArrayComponentType() {
        try {
            ObsType sample = environments[0].getObservationSpace().sample();
            if (sample != null) {
                return sample.getClass();
            }
        } catch (RuntimeException ignored) {
            // Fall through to the default below.
        }
        return Object.class;
    }

    @Override
    public int getNumEnvs() {
        return numEnvs;
    }

    @Override
    public ObsType[] reset(int seed, Options options) {
        Options.VectorOptions vecOptions = null;
        if (options instanceof Options.VectorOptions) {
            vecOptions = (Options.VectorOptions) options;
        }

        Map<String, Object> infos = new LinkedHashMap<>();

        boolean[] resetMask = null;
        if (vecOptions != null) {
            Object mask = vecOptions.get("reset_mask");
            if (mask instanceof boolean[]) {
                resetMask = (boolean[]) mask;
                if (resetMask.length != numEnvs) {
                    throw new IllegalArgumentException("`options['reset_mask']` must have shape `("
                            + numEnvs + ",)`, got length=" + resetMask.length);
                }
                boolean any = false;
                for (boolean b : resetMask) {
                    any |= b;
                }
                if (!any) {
                    throw new IllegalArgumentException(
                            "`options['reset_mask']` must contain a boolean array with at least one True value");
                }
            }
        }

        if (resetMask != null) {
            for (int i = 0; i < numEnvs; i++) {
                terminations[i] = false;
                truncations[i] = false;
                autoresetEnvs[i] = false;
            }
        } else {
            Arrays.fill(terminations, false);
            Arrays.fill(truncations, false);
            Arrays.fill(autoresetEnvs, false);
        }

        for (int i = 0; i < numEnvs; i++) {
            if (resetMask != null && !resetMask[i]) {
                continue;
            }
            int envSeed = seed >= 0 ? seed + i : -1;
            Options envOptions = vecOptions != null ? vecOptions.getOptions(i) : null;
            ObsResult<ObsType> result = environments[i].reset(envSeed, envOptions);
            currentObservations[i] = result.observation();
            addInfo(infos, result.info(), i);
        }
        return currentObservations;
    }

    @Override
    public VectorStepResult<ObsType> step(ActType[] actions) {
        Objects.requireNonNull(actions, "actions cannot be null");

        if (actions.length != numEnvs) {
            throw new IllegalArgumentException(
                "Number of actions (" + actions.length + ") must match number of environments (" + numEnvs + ")");
        }

        Map<String, Object> infos = new LinkedHashMap<>();

        for (int i = 0; i < numEnvs; i++) {
            ObsType obs;
            double reward;
            boolean terminated;
            boolean truncated;
            Map<String, Object> envInfo;

            switch (autoresetMode) {
                case NEXT_STEP: {
                    if (autoresetEnvs[i]) {
                        ObsResult<ObsType> resetResult = environments[i].reset(-1, null);
                        obs = resetResult.observation();
                        envInfo = resetResult.info();
                        reward = 0.0;
                        terminated = false;
                        truncated = false;
                    } else {
                        StepResult<ObsType> result = environments[i].step(actions[i]);
                        obs = result.observation();
                        reward = result.reward();
                        terminated = result.terminated();
                        truncated = result.truncated();
                        envInfo = result.info();
                    }
                    break;
                }
                case DISABLED: {
                    StepResult<ObsType> result = environments[i].step(actions[i]);
                    obs = result.observation();
                    reward = result.reward();
                    terminated = result.terminated();
                    truncated = result.truncated();
                    envInfo = result.info();
                    break;
                }
                case SAME_STEP: {
                    StepResult<ObsType> result = environments[i].step(actions[i]);
                    obs = result.observation();
                    reward = result.reward();
                    terminated = result.terminated();
                    truncated = result.truncated();
                    envInfo = result.info();
                    if (terminated || truncated) {
                        Map<String, Object> finalInfo = new LinkedHashMap<>();
                        finalInfo.put("final_obs", obs);
                        finalInfo.put("final_info", envInfo);
                        addInfo(infos, finalInfo, i);

                        ObsResult<ObsType> resetResult = environments[i].reset(-1, null);
                        obs = resetResult.observation();
                        envInfo = resetResult.info();
                    }
                    break;
                }
                default:
                    throw new IllegalStateException("Unexpected autoreset mode, " + autoresetMode);
            }

            currentObservations[i] = obs;
            rewards[i] = reward;
            terminations[i] = terminated;
            truncations[i] = truncated;
            autoresetEnvs[i] = terminated || truncated;

            addInfo(infos, envInfo, i);
        }

        return new VectorStepResult<>(currentObservations, rewards.clone(),
                terminations.clone(), truncations.clone(), infos);
    }

    /**
     * Add a sub-environment's info to the vectorized info dictionary.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorEnv._add_info}.
     * Every key of the sub-environment's info is paired with a boolean mask
     * {@code _key} recording which sub-environments contributed to it.</p>
     *
     * @param vectorInfos the vectorized info dictionary
     * @param envInfo the info coming from the single environment
     * @param envNum the index of the single environment
     */
    @SuppressWarnings("unchecked")
    public Map<String, Object> addInfo(Map<String, Object> vectorInfos,
                                        Map<String, Object> envInfo,
                                        int envNum) {
        if (envInfo == null) {
            return vectorInfos;
        }
        for (Map.Entry<String, Object> entry : envInfo.entrySet()) {
            String key = entry.getKey();
            Object value = entry.getValue();
            if ("final_obs".equals(key)) {
                Object[] array = (Object[]) vectorInfos.computeIfAbsent(key,
                        k -> new Object[numEnvs]);
                array[envNum] = value;
            } else if (value instanceof Map) {
                Map<String, Object> sub = (Map<String, Object>) vectorInfos.computeIfAbsent(key,
                        k -> new LinkedHashMap<String, Object>());
                addInfo(sub, (Map<String, Object>) value, envNum);
            } else {
                Object[] array = (Object[]) vectorInfos.computeIfAbsent(key,
                        k -> new Object[numEnvs]);
                array[envNum] = value;
            }
            // Record the boolean mask of the sub-environments that have this key.
            Object[] mask = (Object[]) vectorInfos.computeIfAbsent("_" + key,
                    k -> new Boolean[numEnvs]);
            mask[envNum] = Boolean.TRUE;
        }
        return vectorInfos;
    }

    @Override
    public void close() {
        for (Env<ObsType, ActType> env : environments) {
            env.close();
        }
    }

    @Override
    public Space<?> getSingleObservationSpace() {
        return singleObservationSpace;
    }

    @Override
    public Space<?> getSingleActionSpace() {
        return singleActionSpace;
    }

    @Override
    public Space<?> getObservationSpace() {
        return observationSpace;
    }

    @Override
    public Space<?> getActionSpace() {
        return actionSpace;
    }

    @Override
    public Map<String, Object> getMetadata() {
        return metadata;
    }

    public String getRenderMode() {
        return environments[0].getRenderMode();
    }

    public EnvSpec<?, ?> getSpec() {
        return environments[0].getSpec();
    }

    /**
     * The autoreset mode of this vector environment.
     *
     * @return the autoreset mode
     */
    public AutoresetMode getAutoresetMode() {
        return autoresetMode;
    }

    /**
     * Get an individual environment.
     *
     * @param index Environment index
     * @return The environment at that index
     */
    public Env<ObsType, ActType> getEnv(int index) {
        if (index < 0 || index >= numEnvs) {
            throw new IndexOutOfBoundsException("Environment index " + index + " out of range [0, " + numEnvs + ")");
        }
        return environments[index];
    }

    /**
     * Get the current observations.
     *
     * @return one observation per sub-environment
     */
    public ObsType[] getCurrentObservations() {
        return currentObservations;
    }

    /**
     * Render all sub-environments.
     *
     * @return one render frame per sub-environment
     */
    public Object[] render() {
        Object[] frames = new Object[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            frames[i] = environments[i].render();
        }
        return frames;
    }

    /**
     * Call a sub-environment method by name.
     *
     * <p>★ Python parity ★ — direct port of {@code SyncVectorEnv.call}.</p>
     *
     * @param name the method name
     * @return one result per sub-environment
     */
    public Object[] call(String name) {
        Object[] results = new Object[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            results[i] = environments[i].getWrapperAttr(name);
        }
        return results;
    }

    /**
     * Get an attribute from each sub-environment.
     *
     * <p>★ Python parity ★ — direct port of {@code SyncVectorEnv.get_attr}.</p>
     *
     * @param name the attribute name
     * @return one value per sub-environment
     */
    public Object[] getAttr(String name) {
        return call(name);
    }

    /**
     * Set an attribute on the sub-environments.
     *
     * <p>★ Python parity ★ — direct port of {@code SyncVectorEnv.set_attr}.</p>
     *
     * @param name the attribute name
     * @param values one value per sub-environment
     */
    public void setAttr(String name, Object[] values) {
        Objects.requireNonNull(values, "values cannot be null");
        if (values.length != numEnvs) {
            throw new IllegalArgumentException(
                "Values must be a list or tuple with length equal to the number of environments. "
                + "Got `" + values.length + "` values for " + numEnvs + " environments.");
        }
        for (int i = 0; i < numEnvs; i++) {
            environments[i].setWrapperAttr(name, values[i]);
        }
    }

    /**
     * Set an attribute on all sub-environments.
     *
     * @param name the attribute name
     * @param value the value to set
     */
    public void setAttr(String name, Object value) {
        for (int i = 0; i < numEnvs; i++) {
            environments[i].setWrapperAttr(name, value);
        }
    }

    /**
     * Build the batched version of a space.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code gymnasium.vector.utils.batch_space}.  A {@code Discrete} space
     * becomes a {@code MultiDiscrete} with {@code n} copies; a
     * {@code MultiDiscrete} space is repeated {@code n} times; a
     * {@code Box} space gains a leading batch dimension.</p>
     *
     * @param space the single-environment space
     * @param n the number of sub-environments
     * @return the batched space
     */
    @SuppressWarnings("unchecked")
    public static Space<?> batchSpace(Space<?> space, int n) {
        return org.bytedeco.pytorch.rl.gymnasium.vector.utils.VectorSpaceUtils.batchSpace(space, n);
    }

    /**
     * The list of sub-environments.
     *
     * @return the sub-environments
     */
    public List<Env<ObsType, ActType>> getEnvs() {
        List<Env<ObsType, ActType>> list = new ArrayList<>(numEnvs);
        for (Env<ObsType, ActType> env : environments) {
            list.add(env);
        }
        return list;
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
    @Override
    public String toString() {
        return vectorToString();
    }
}
