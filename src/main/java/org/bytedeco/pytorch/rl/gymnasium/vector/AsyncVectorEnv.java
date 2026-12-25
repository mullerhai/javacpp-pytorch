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

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.function.Supplier;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.error.AlreadyPendingCallError;
import org.bytedeco.pytorch.rl.gymnasium.error.NoAsyncCallError;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.spaces.utils.SpaceUtils;

/**
 * Asynchronous vectorized environment.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium/vector/async_vector_env.py} {@code class AsyncVectorEnv},
 * with the process-based workers replaced by a thread pool.</p>
 *
 * <p>★ Note ★ — Python uses {@code multiprocessing} for true parallelism.
 * This Java implementation uses threads, because the environments are
 * in-process Java objects.  For CPU-bound environments, a separate process
 * per environment is still preferable.</p>
 *
 * @param <ObsType> Observation type for individual environments
 * @param <ActType> Action type for individual environments
 */
public class AsyncVectorEnv<ObsType, ActType>
        implements VectorEnv<ObsType, ActType> {

    /** Thread pool for parallel execution */
    private final ExecutorService executor;

    /** Number of parallel environments */
    private final int numEnvs;

    /** Number of worker threads */
    private final int numWorkers;

    /** The individual environments */
    private final Env<ObsType, ActType>[] environments;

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
    private volatile ObsType[] currentObservations;

    /** Lock for synchronized access */
    private final Object lock = new Object();

    /** Whether close has been called */
    private volatile boolean closed = false;

    /** The metadata of the vector environment, including the autoreset mode. */
    private final Map<String, Object> metadata;

    /** The per-environment "needs autoreset" flags. */
    private final boolean[] autoresetEnvs;

    /**
     * The state of the asynchronous request/response protocol.
     *
     * <p>★ Python parity ★ — upstream's {@code self._state}, driven by
     * {@link AsyncState}.</p>
     */
    private volatile AsyncState state = AsyncState.DEFAULT;

    /** The pending reset futures, or {@code null}. */
    private java.util.List<java.util.concurrent.Future<ObsResult<ObsType>>> pendingResets;

    /** The pending step futures, or {@code null}. */
    private java.util.List<java.util.concurrent.Future<StepResult<ObsType>>> pendingSteps;

    /** The pending call futures, or {@code null}. */
    private java.util.List<java.util.concurrent.Future<Object>> pendingCalls;

    /**
     * Create an AsyncVectorEnv.
     *
     * @param factories Array of environment factories
     * @param numWorkers Number of worker threads
     */
    @SuppressWarnings("unchecked")
    public AsyncVectorEnv(Supplier<Env<ObsType, ActType>>[] factories, int numWorkers) {
        this(factories, numWorkers, AutoresetMode.NEXT_STEP);
    }

    /**
     * Create an AsyncVectorEnv with specified autoreset mode.
     *
     * @param factories Array of environment factories
     * @param numWorkers Number of worker threads
     * @param autoresetMode Autoreset mode
     */
    @SuppressWarnings("unchecked")
    public AsyncVectorEnv(Supplier<Env<ObsType, ActType>>[] factories, int numWorkers, AutoresetMode autoresetMode) {
        Objects.requireNonNull(factories, "factories cannot be null");
        Objects.requireNonNull(autoresetMode, "autoresetMode cannot be null");

        if (factories.length == 0) {
            throw new IllegalArgumentException("At least one environment is required");
        }

        if (numWorkers <= 0) {
            throw new IllegalArgumentException("numWorkers must be positive");
        }

        this.numEnvs = factories.length;
        this.numWorkers = Math.min(numWorkers, numEnvs);
        this.autoresetMode = autoresetMode;
        this.executor = Executors.newFixedThreadPool(this.numWorkers);

        this.environments = (Env<ObsType, ActType>[]) new Env[numEnvs];
        this.currentObservations = (ObsType[]) new Object[numEnvs];

        // Create all environments in the main thread
        for (int i = 0; i < numEnvs; i++) {
            this.environments[i] = Objects.requireNonNull(factories[i].get(),
                "Factory " + i + " returned null");
        }

        // Get spaces from first environment
        this.singleObservationSpace = environments[0].getObservationSpace();
        this.singleActionSpace = environments[0].getActionSpace();
        this.observationSpace = SyncVectorEnv.batchSpace(singleObservationSpace, numEnvs);
        this.actionSpace = SyncVectorEnv.batchSpace(singleActionSpace, numEnvs);

        for (Env<ObsType, ActType> env : environments) {
            if (!SpaceUtils.isSpaceDtypeShapeEquiv(singleObservationSpace, env.getObservationSpace())) {
                throw new IllegalArgumentException(
                        "AsyncVectorEnv(..., observation_mode='same') however the sub-environments observation "
                        + "spaces are not equivalent. single_observation_space=" + singleObservationSpace
                        + ", sub-environment observation_space=" + env.getObservationSpace());
            }
            if (!SpaceUtils.isSpaceDtypeShapeEquiv(singleActionSpace, env.getActionSpace())) {
                throw new IllegalArgumentException(
                        "Sub-environment action space doesn't make the `single_action_space`, action_space="
                        + env.getActionSpace() + ", single_action_space=" + singleActionSpace);
            }
        }

        this.metadata = new LinkedHashMap<>(environments[0].getMetadata() == null
                ? Map.of() : environments[0].getMetadata());
        this.metadata.put("autoreset_mode", autoresetMode.getValue());

        this.autoresetEnvs = new boolean[numEnvs];
    }

    @Override
    public int getNumEnvs() {
        return numEnvs;
    }

    @Override
    public ObsType[] reset(int seed, Options options) {
        checkNotClosed();

        Options.VectorOptions vecOptions = null;
        if (options instanceof Options.VectorOptions) {
            vecOptions = (Options.VectorOptions) options;
        }
        final Options.VectorOptions finalVecOptions = vecOptions;

        // Reset environments in parallel
        CountDownLatch latch = new CountDownLatch(numEnvs);

        for (int i = 0; i < numEnvs; i++) {
            final int index = i;
            executor.submit(() -> {
                try {
                    int envSeed = seed >= 0 ? seed + index : -1;
                    Options envOptions = finalVecOptions != null ? finalVecOptions.getOptions(index) : null;
                    ObsResult<ObsType> result = environments[index].reset(envSeed, envOptions);
                    synchronized (lock) {
                        currentObservations[index] = result.observation();
                        autoresetEnvs[index] = false;
                    }
                } finally {
                    latch.countDown();
                }
            });
        }

        try {
            latch.await();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }

        return currentObservations.clone();
    }

    @Override
    public VectorStepResult<ObsType> step(ActType[] actions) {
        checkNotClosed();

        Objects.requireNonNull(actions, "actions cannot be null");

        if (actions.length != numEnvs) {
            throw new IllegalArgumentException(
                "Number of actions (" + actions.length + ") must match number of environments (" + numEnvs + ")");
        }

        // Results arrays
        @SuppressWarnings("unchecked")
        ObsType[] observations = (ObsType[]) new Object[numEnvs];
        double[] rewards = new double[numEnvs];
        boolean[] terminateds = new boolean[numEnvs];
        boolean[] truncateds = new boolean[numEnvs];
        @SuppressWarnings("unchecked")
        Map<String, Object>[] infos = new Map[numEnvs];

        // Execute steps in parallel
        CountDownLatch latch = new CountDownLatch(numEnvs);

        for (int i = 0; i < numEnvs; i++) {
            final int index = i;
            executor.submit(() -> {
                try {
                    ObsType obs;
                    double reward;
                    boolean terminated;
                    boolean truncated;
                    Map<String, Object> envInfo;

                    if (autoresetMode == AutoresetMode.NEXT_STEP && autoresetEnvs[index]) {
                        ObsResult<ObsType> resetResult = environments[index].reset(-1, null);
                        obs = resetResult.observation();
                        envInfo = resetResult.info();
                        reward = 0.0;
                        terminated = false;
                        truncated = false;
                    } else {
                        StepResult<ObsType> result = environments[index].step(actions[index]);
                        obs = result.observation();
                        reward = result.reward();
                        terminated = result.terminated();
                        truncated = result.truncated();
                        envInfo = result.info();
                        if (autoresetMode == AutoresetMode.SAME_STEP && (terminated || truncated)) {
                            ObsResult<ObsType> resetResult = environments[index].reset(-1, null);
                            obs = resetResult.observation();
                            envInfo = resetResult.info();
                        }
                    }

                    synchronized (lock) {
                        observations[index] = obs;
                        rewards[index] = reward;
                        terminateds[index] = terminated;
                        truncateds[index] = truncated;
                        infos[index] = envInfo;
                        autoresetEnvs[index] = terminated || truncated;
                    }
                } finally {
                    latch.countDown();
                }
            });
        }

        try {
            latch.await();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }

        // Update current observations
        currentObservations = observations.clone();

        return new VectorStepResult<>(observations, rewards, terminateds, truncateds,
                aggregateInfos(infos));
    }

    /**
     * Aggregate the per-environment info dictionaries into a vectorized info.
     *
     * @param infos the per-environment infos
     * @return the aggregated infos
     */
    @SuppressWarnings("unchecked")
    private Map<String, Object> aggregateInfos(Map<String, Object>[] infos) {
        Map<String, Object> vectorInfos = new LinkedHashMap<>();
        for (int i = 0; i < infos.length; i++) {
            if (infos[i] == null) {
                continue;
            }
            for (Map.Entry<String, Object> entry : infos[i].entrySet()) {
                String key = entry.getKey();
                Object value = entry.getValue();
                if (value instanceof Map) {
                    Map<String, Object> sub = (Map<String, Object>) vectorInfos.computeIfAbsent(key,
                            k -> new LinkedHashMap<String, Object>());
                    for (Map.Entry<String, Object> e : ((Map<String, Object>) value).entrySet()) {
                        Object[] arr = (Object[]) sub.computeIfAbsent(e.getKey(),
                                k -> new Object[numEnvs]);
                        arr[i] = e.getValue();
                    }
                } else {
                    Object[] arr = (Object[]) vectorInfos.computeIfAbsent(key,
                            k -> new Object[numEnvs]);
                    arr[i] = value;
                }
                Object[] mask = (Object[]) vectorInfos.computeIfAbsent("_" + key,
                        k -> new Boolean[numEnvs]);
                mask[i] = Boolean.TRUE;
            }
        }
        return vectorInfos;
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;

        executor.shutdown();
        try {
            if (!executor.awaitTermination(5, TimeUnit.SECONDS)) {
                executor.shutdownNow();
            }
        } catch (InterruptedException e) {
            executor.shutdownNow();
            Thread.currentThread().interrupt();
        }

        // Close all environments
        for (Env<ObsType, ActType> env : environments) {
            try {
                env.close();
            } catch (Exception e) {
                // Ignore
            }
        }
    }

    private void checkNotClosed() {
        if (closed) {
            throw new IllegalStateException("Environment has been closed");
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
        return Arrays.copyOf(currentObservations, currentObservations.length);
    }

    // ── Asynchronous request / response protocol ──────────────────────────
    //
    // ★ Python parity ★ — upstream exposes a split "async / wait" API so
    //   that a caller can overlap the sub-environment work with its own
    //   computation.  The Java port mirrors it exactly, using
    //   {@link java.util.concurrent.Future} instead of a multiprocessing pipe.

    /**
     * Send the reset calls to the sub-environments.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code AsyncVectorEnv.reset_async}.</p>
     *
     * @param seed the seed for the first sub-environment, or {@code null} to
     *             seed none of them; the seeds of the remaining
     *             sub-environments are {@code seed + i}
     * @param options the reset options
     * @throws AlreadyPendingCallError if a previous asynchronous call has not
     *                                 been awaited yet
     */
    public void resetAsync(Integer seed, Options options) {
        assertIsRunning();
        if (state != AsyncState.DEFAULT) {
            throw new AlreadyPendingCallError(
                    "Calling `reset_async` while waiting for a pending call to `"
                            + state.getValue() + "` to complete.", state.getValue());
        }

        int[] seeds = new int[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            seeds[i] = seed == null ? -1 : seed + i;
        }

        Options.VectorOptions vecOptions = options instanceof Options.VectorOptions
                ? (Options.VectorOptions) options : null;

        pendingResets = new java.util.ArrayList<>(numEnvs);
        for (int i = 0; i < numEnvs; i++) {
            final int index = i;
            final int envSeed = seeds[i];
            final Options envOptions = vecOptions != null ? vecOptions.getOptions(index) : null;
            pendingResets.add(executor.submit(() -> environments[index].reset(envSeed, envOptions)));
        }
        state = AsyncState.WAITING_RESET;
    }

    /**
     * Wait for the reset calls to finish and return the results.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code AsyncVectorEnv.reset_wait}.</p>
     *
     * @param timeout the timeout in seconds, or {@code null} to wait forever
     * @return the batched observations
     * @throws NoAsyncCallError if {@code resetAsync} was not called first
     */
    public ObsType[] resetWait(Double timeout) {
        assertIsRunning();
        if (state != AsyncState.WAITING_RESET) {
            throw new NoAsyncCallError(
                    "Calling `reset_wait` without any prior call to `reset_async`.",
                    AsyncState.WAITING_RESET.getValue());
        }
        state = AsyncState.DEFAULT;

        @SuppressWarnings("unchecked")
        ObsType[] observations = (ObsType[]) new Object[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            try {
                ObsResult<ObsType> result = pendingResets.get(i).get(
                        timeout == null ? Long.MAX_VALUE : timeout.longValue(), TimeUnit.SECONDS);
                observations[i] = result.observation();
                synchronized (lock) {
                    currentObservations[i] = result.observation();
                    autoresetEnvs[i] = false;
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Interrupted while waiting for the reset results", e);
            } catch (java.util.concurrent.ExecutionException | java.util.concurrent.TimeoutException e) {
                throw new IllegalStateException("The call to `reset_wait` failed", e);
            }
        }
        pendingResets = null;
        return observations;
    }

    /**
     * Send the step calls to the sub-environments.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code AsyncVectorEnv.step_async}.</p>
     *
     * @param actions the batch of actions
     * @throws AlreadyPendingCallError if a previous asynchronous call has not
     *                                 been awaited yet
     */
    public void stepAsync(ActType[] actions) {
        assertIsRunning();
        if (state != AsyncState.DEFAULT) {
            throw new AlreadyPendingCallError(
                    "Calling `step_async` while waiting for a pending call to `"
                            + state.getValue() + "` to complete.", state.getValue());
        }
        if (actions == null) {
            throw new IllegalArgumentException("actions cannot be null");
        }
        if (actions.length != numEnvs) {
            throw new IllegalArgumentException(
                    "Number of actions (" + actions.length + ") must match number of environments (" + numEnvs + ")");
        }

        pendingSteps = new java.util.ArrayList<>(numEnvs);
        for (int i = 0; i < numEnvs; i++) {
            final int index = i;
            final ActType action = actions[i];
            pendingSteps.add(executor.submit(() -> {
                if (autoresetMode == AutoresetMode.NEXT_STEP && autoresetEnvs[index]) {
                    // ★ Python parity — the autoreset step ignores the action
                    //   and yields a zero reward with no termination.
                    ObsResult<ObsType> resetResult = environments[index].reset(-1, null);
                    return new StepResult<>(resetResult.observation(), 0.0, false, false, resetResult.info());
                }
                StepResult<ObsType> result = environments[index].step(action);
                if (autoresetMode == AutoresetMode.SAME_STEP
                        && (result.terminated() || result.truncated())) {
                    ObsResult<ObsType> resetResult = environments[index].reset(-1, null);
                    return new StepResult<>(resetResult.observation(), result.reward(),
                            result.terminated(), result.truncated(), resetResult.info());
                }
                return result;
            }));
        }
        state = AsyncState.WAITING_STEP;
    }

    /**
     * Wait for the step calls to finish and return the results.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code AsyncVectorEnv.step_wait}.</p>
     *
     * @param timeout the timeout in seconds, or {@code null} to wait forever
     * @return the batched step result
     * @throws NoAsyncCallError if {@code stepAsync} was not called first
     */
    public VectorStepResult<ObsType> stepWait(Double timeout) {
        assertIsRunning();
        if (state != AsyncState.WAITING_STEP) {
            throw new NoAsyncCallError(
                    "Calling `step_wait` without any prior call to `step_async`.",
                    AsyncState.WAITING_STEP.getValue());
        }
        state = AsyncState.DEFAULT;

        @SuppressWarnings("unchecked")
        ObsType[] observations = (ObsType[]) new Object[numEnvs];
        double[] rewards = new double[numEnvs];
        boolean[] terminateds = new boolean[numEnvs];
        boolean[] truncateds = new boolean[numEnvs];
        @SuppressWarnings("unchecked")
        Map<String, Object>[] infos = new Map[numEnvs];

        for (int i = 0; i < numEnvs; i++) {
            try {
                StepResult<ObsType> result = pendingSteps.get(i).get(
                        timeout == null ? Long.MAX_VALUE : timeout.longValue(), TimeUnit.SECONDS);
                observations[i] = result.observation();
                rewards[i] = result.reward();
                terminateds[i] = result.terminated();
                truncateds[i] = result.truncated();
                infos[i] = result.info();
                synchronized (lock) {
                    autoresetEnvs[i] = terminateds[i] || truncateds[i];
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Interrupted while waiting for the step results", e);
            } catch (java.util.concurrent.ExecutionException | java.util.concurrent.TimeoutException e) {
                throw new IllegalStateException("The call to `step_wait` failed", e);
            }
        }
        pendingSteps = null;
        currentObservations = observations.clone();
        return new VectorStepResult<>(observations, rewards, terminateds, truncateds,
                aggregateInfos(infos));
    }

    /**
     * Call a method or read a property on every sub-environment
     * asynchronously.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code AsyncVectorEnv.call_async}.</p>
     *
     * @param name the name of the method or property
     * @return the pending futures, one per sub-environment
     * @throws AlreadyPendingCallError if a previous asynchronous call has not
     *                                 been awaited yet
     */
    public java.util.List<java.util.concurrent.Future<Object>> callAsync(String name) {
        assertIsRunning();
        if (state != AsyncState.DEFAULT) {
            throw new AlreadyPendingCallError(
                    "Calling `call_async` while waiting for a pending call to `"
                            + state.getValue() + "` to complete.", state.getValue());
        }
        pendingCalls = new java.util.ArrayList<>(numEnvs);
        for (Env<ObsType, ActType> env : environments) {
            pendingCalls.add(executor.submit(() -> {
                try {
                    java.lang.reflect.Method method = env.getClass().getMethod(name);
                    return method.invoke(env);
                } catch (NoSuchMethodException e) {
                    throw new IllegalStateException(
                            "The sub-environment has no method named '" + name + "'", e);
                } catch (java.lang.reflect.InvocationTargetException e) {
                    throw new IllegalStateException("The call to '" + name + "' failed",
                            e.getCause() != null ? e.getCause() : e);
                } catch (IllegalAccessException e) {
                    throw new IllegalStateException("The method '" + name + "' is not accessible", e);
                }
            }));
        }
        state = AsyncState.WAITING_CALL;
        return pendingCalls;
    }

    /**
     * Wait for the {@link #callAsync(String)} results.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code AsyncVectorEnv.call_wait}.</p>
     *
     * @param timeout the timeout in seconds, or {@code null} to wait forever
     * @return one result per sub-environment
     * @throws NoAsyncCallError if {@code callAsync} was not called first
     */
    public Object[] callWait(Double timeout) {
        assertIsRunning();
        if (state != AsyncState.WAITING_CALL) {
            throw new NoAsyncCallError(
                    "Calling `call_wait` without any prior call to `call_async`.",
                    AsyncState.WAITING_CALL.getValue());
        }
        state = AsyncState.DEFAULT;

        Object[] results = new Object[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            try {
                results[i] = pendingCalls.get(i).get(
                        timeout == null ? Long.MAX_VALUE : timeout.longValue(), TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Interrupted while waiting for the call results", e);
            } catch (java.util.concurrent.ExecutionException | java.util.concurrent.TimeoutException e) {
                throw new IllegalStateException("The call to `call_wait` failed", e);
            }
        }
        pendingCalls = null;
        return results;
    }

    /**
     * Set an attribute on every sub-environment.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code AsyncVectorEnv.__setattr__}'s per-environment branch, which
     * forwards the assignment to the sub-environments.</p>
     *
     * @param name the attribute name
     * @param value the attribute value
     */
    public void setAttr(String name, Object value) {
        assertIsRunning();
        for (Env<ObsType, ActType> env : environments) {
            try {
                java.lang.reflect.Field field = env.getClass().getField(name);
                field.set(env, value);
            } catch (NoSuchFieldException | IllegalAccessException e) {
                throw new IllegalArgumentException(
                        "Unable to set the attribute '" + name + "' on the sub-environments", e);
            }
        }
    }

    /**
     * Read an attribute from every sub-environment.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code AsyncVectorEnv.__getattr__}'s per-environment branch.</p>
     *
     * @param name the attribute name
     * @return one value per sub-environment
     */
    public Object[] getAttr(String name) {
        assertIsRunning();
        Object[] values = new Object[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            try {
                java.lang.reflect.Field field = environments[i].getClass().getField(name);
                values[i] = field.get(environments[i]);
            } catch (NoSuchFieldException | IllegalAccessException e) {
                throw new IllegalArgumentException(
                        "Unable to read the attribute '" + name + "' from the sub-environments", e);
            }
        }
        return values;
    }

    /**
     * The current state of the asynchronous protocol.
     *
     * <p>★ Python parity ★ — upstream's {@code self._state}.</p>
     *
     * @return the state
     */
    public AsyncState getState() {
        return state;
    }

    /**
     * Verify that the environment is still running.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code AsyncVectorEnv._assert_is_running}.</p>
     *
     * @throws org.bytedeco.pytorch.rl.gymnasium.error.ClosedEnvironmentError
     *         if the environment was closed
     */
    public void assertIsRunning() {
        if (closed) {
            throw new org.bytedeco.pytorch.rl.gymnasium.error.ClosedEnvironmentError(
                    "Trying to operate on `AsyncVectorEnv`, after a call to `close()`.");
        }
    }

    /**
     * Verify that all the sub-environments share the same spaces.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code AsyncVectorEnv._check_spaces}.</p>
     *
     * @throws IllegalArgumentException if a sub-environment's spaces differ
     */
    public void checkSpaces() {
        assertIsRunning();
        for (Env<ObsType, ActType> env : environments) {
            if (!SpaceUtils.isSpaceDtypeShapeEquiv(singleObservationSpace, env.getObservationSpace())) {
                throw new IllegalArgumentException(
                        "The sub-environments' observation spaces are not equivalent. single_observation_space="
                                + singleObservationSpace
                                + ", sub-environment observation_space=" + env.getObservationSpace());
            }
            if (!SpaceUtils.isSpaceDtypeShapeEquiv(singleActionSpace, env.getActionSpace())) {
                throw new IllegalArgumentException(
                        "The sub-environments' action spaces are not equivalent. single_action_space="
                                + singleActionSpace
                                + ", sub-environment action_space=" + env.getActionSpace());
            }
        }
    }

    /**
     * Poll the worker pipes to see whether the workers are still alive.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code AsyncVectorEnv._poll_pipe_envs}:</p>
     *
     * <pre>{@code
     * def _poll_pipe_envs(self, timeout: float | None = None) -> bool:
     *     self._assert_is_running()
     *
     *     if timeout is None:
     *         return True
     *
     *     end_time = time.perf_counter() + timeout
     *     for pipe in self.parent_pipes:
     *         delta = max(end_time - time.perf_counter(), 0)
     *
     *         if pipe is None:
     *             return False
     *         if pipe.closed or (not pipe.poll(delta)):
     *             return False
     *     return True
     * }</pre>
     *
     * <p>★ Java note ★ — the Java port uses an
     * {@link java.util.concurrent.ExecutorService} instead of OS pipes, so
     * the liveness check is expressed through the executor's terminated /
     * shutdown state.</p>
     *
     * @param timeout the timeout in seconds, or {@code null} to check
     *                liveness only
     * @return {@code true} when all workers are still alive
     */
    public boolean pollPipeEnvs(Double timeout) {
        assertIsRunning();
        if (timeout == null) {
            return true;
        }
        if (executor.isShutdown() || executor.isTerminated()) {
            return false;
        }
        long deadline = System.nanoTime() + (long) (timeout * 1_000_000_000L);
        for (int i = 0; i < numEnvs; i++) {
            long remaining = deadline - System.nanoTime();
            if (remaining < 0) {
                remaining = 0;
            }
            if (pendingSteps != null && i < pendingSteps.size()) {
                java.util.concurrent.Future<?> future = pendingSteps.get(i);
                if (future != null && !future.isDone()) {
                    try {
                        future.get(remaining, java.util.concurrent.TimeUnit.NANOSECONDS);
                    } catch (java.util.concurrent.TimeoutException e) {
                        return false;
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                        return false;
                    } catch (java.util.concurrent.ExecutionException e) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    /**
     * Raise the first error reported by the workers.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code AsyncVectorEnv._raise_if_errors}:</p>
     *
     * <pre>{@code
     * def _raise_if_errors(self, successes, results=None) -> None:
     *     successes = list(successes)
     *     if all(successes):
     *         return
     *     ...
     * }</pre>
     *
     * @param successes whether each worker succeeded
     * @param results   the results returned by the workers (may be null)
     * @throws IllegalStateException if at least one worker failed
     */
    public void raiseIfErrors(boolean[] successes, Object[] results) {
        if (successes == null) {
            return;
        }
        boolean allOk = true;
        for (boolean s : successes) {
            if (!s) {
                allOk = false;
                break;
            }
        }
        if (allOk) {
            return;
        }
        for (int i = 0; i < successes.length; i++) {
            if (!successes[i] && results != null && i < results.length && results[i] != null) {
                Object result = results[i];
                if (result instanceof Throwable) {
                    throw new IllegalStateException(
                            "Received the following error from Worker-" + i + " - Shutting it down",
                            (Throwable) result);
                }
                throw new IllegalStateException(
                        "Received the following error from Worker-" + i + " - Shutting it down: " + result);
            }
        }
        throw new IllegalStateException(
                "Received an error from one of the workers - Shutting it down");
    }

    /**
     * Call a method on every sub-environment and wait for the results.
     *
     * <p>★ Python parity ★ — direct port of the synchronous convenience
     * wrapper around {@code call_async} / {@code call_wait}.</p>
     *
     * @param name    the name of the method
     * @param timeout the timeout in seconds, or {@code null} to wait forever
     * @return one result per sub-environment
     */
    public Object[] call(String name, Double timeout) {
        callAsync(name);
        return callWait(timeout);
    }

    /**
     * The string representation of this vectorized environment.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorEnv.__repr__}.</p>
     *
     * @return a string identifying the vectorized environment
     */
    @Override
    public String toString() {
        return vectorToString();
    }
}
