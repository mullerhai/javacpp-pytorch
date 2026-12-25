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
package org.bytedeco.pytorch.rl.gymnasium.core;

import java.util.Map;

import org.bytedeco.pytorch.data.numpy.NPRandomGen;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * The main Gymnasium interface for implementing Reinforcement Learning environments.
 *
 * <p>
 * The environment encapsulates the dynamics with arbitrary behind-the-scenes behavior
 * through the {@link #step(Object)} and {@link #reset(int, Options)} functions.
 * An environment can be partially or fully observed.
 *
 * <h2>Main API Methods</h2>
 *
 * <ul>
 *   <li>{@link #step(Object)} - Execute one timestep of the environment's dynamics</li>
 *   <li>{@link #reset(int, Options)} - Reset the environment to an initial state</li>
 *   <li>{@link #render()} - Visualize the environment</li>
 *   <li>{@link #close()} - Clean up resources</li>
 * </ul>
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/core.py} {@code class Env}.  The
 * attributes that Python exposes on every environment — {@code np_random},
 * {@code np_random_seed}, {@code metadata}, {@code render_mode} and
 * {@code spec} — are all present here, and the wrapper-attribute protocol
 * ({@link #hasWrapperAttr}, {@link #getWrapperAttr},
 * {@link #setWrapperAttr}) is available on every environment so that a
 * wrapper chain can be introspected without reflection.</p>
 *
 * <p>Note that Python's {@code Env} does <b>not</b> inherit from any
 * machine-learning framework's module type: Gymnasium is framework
 * agnostic and numpy-only at its core.  The neural-network policies live in
 * Stable-Baselines3, where {@code BasePolicy} does inherit from
 * {@code torch.nn.Module}.</p>
 *
 * <h2>Usage Example</h2>
 *
 * <pre>{@code
 * try (Env<float[], Integer> env = new CartPoleEnv(null)) {
 *     // Reset environment
 *     ObsResult<float[]> result = env.reset(42, null);
 *     float[] obs = result.observation();
 *
 *     // Run episode
 *     for (int step = 0; step < 500; step++) {
 *         int action = random.nextInt(2);  // Random action
 *         StepResult<float[]> stepResult = env.step(action);
 *
 *         if (stepResult.terminated()) {
 *             env.reset(-1, null);  // Auto-reset
 *         }
 *     }
 * }
 * }</pre>
 *
 * @param <ObsType> The observation type
 * @param <ActType> The action type
 */
public interface Env<ObsType, ActType> extends AutoCloseable {

    /**
     * Run one timestep of the environment's dynamics.
     *
     * <p>
     * When the end of an episode is reached (terminated or truncated),
     * the environment must be reset by calling {@link #reset(int, Options)}.
     *
     * <h3>Step API Changes (v0.26+)</h3>
     *
     * The step API was changed to return both terminated and truncated separately:
     * <ul>
     *   <li>terminated - MDP-defined termination (e.g., goal reached, failure)</li>
     *   <li>truncated - External termination (e.g., time limit, out of bounds)</li>
     * </ul>
     *
     * @param action The action provided by the agent
     * @return The step result containing observation, reward, terminated, truncated, and info
     * @throws org.bytedeco.pytorch.rl.gymnasium.error.ResetNeeded if reset has not been called
     */
    StepResult<ObsType> step(ActType action);

    /**
     * Reset the environment to an initial state.
     *
     * <p>
     * This method generates a new starting state, often with randomness for exploration.
     * The seed parameter controls this randomness.
     *
     * <h3>Seeding</h3>
     *
     * <ul>
     *   <li>If seed >= 0: Use the provided seed to initialize RNG</li>
     *   <li>If seed < 0: Reuse the previous RNG state (continuing the episode)</li>
     * </ul>
     *
     * @param seed The seed for the environment's random number generator,
     *             or -1 to continue without reseeding
     * @param options Additional options for the reset (may be null)
     * @return The initial observation and info dictionary
     */
    ObsResult<ObsType> reset(int seed, Options options);

    /**
     * Render the environment.
     *
     * <p>
     * The render mode is determined at environment creation and specifies
     * how to visualize the environment state:
     *
     * <ul>
     *   <li>null - No rendering</li>
     *   <li>"human" - Render to current display (human-readable)</li>
     *   <li>"rgb_array" - Return RGB array for programmatic use</li>
     *   <li>"ansi" - Return terminal-style text representation</li>
     * </ul>
     *
     * @return The rendered frame(s) based on the render_mode
     */
    default Object render() {
        return null;
    }

    /**
     * Close the environment and release resources.
     *
     * <p>
     * This includes closing rendering windows, database connections, etc.
     * Calling close on an already closed environment has no effect.
     */
    void close();

    /**
     * Get the observation space.
     *
     * @return The Space object corresponding to valid observations
     */
    Space<ObsType> getObservationSpace();

    /**
     * Get the action space.
     *
     * @return The Space object corresponding to valid actions
     */
    Space<ActType> getActionSpace();

    /**
     * Get the metadata dictionary.
     *
     * <p>
     * Contains environment-specific metadata like:
     * <ul>
     *   <li>"render_modes" - List of supported render modes</li>
     *   <li>"render_fps" - Target frames per second for rendering</li>
     * </ul>
     *
     * @return An unmodifiable view of the metadata
     */
    default Map<String, Object> getMetadata() {
        return Map.of();
    }

    /**
     * Get the render mode.
     *
     * @return The render mode (null, "human", "rgb_array", or "ansi")
     */
    default String getRenderMode() {
        return null;
    }

    /**
     * Get the size of the frames produced by {@link #render()}.
     *
     * <p>★ Python parity ★ — upstream's {@code rgb_array} render mode
     * returns an {@code np.uint8} array of shape {@code (H, W, 3)}.  The
     * Java port flattens the frame into a {@code byte[]} of
     * {@code H * W * 3} bytes, so the {@code (H, W)} part of the shape
     * has to be reported separately; otherwise consumers have to guess it
     * from the byte count, which is ambiguous whenever
     * {@code H * W} is not a perfect square.</p>
     *
     * @return the {@code {width, height}} pair of the rendered frame, or
     *         {@code null} when the environment does not render
     */
    default int[] getRenderFrameSize() {
        return null;
    }

    /**
     * Get the environment specification.
     *
     * @return The EnvSpec or null if not available
     */
    default EnvSpec<?, ?> getSpec() {
        return null;
    }

    /**
     * Get the unwrapped (base) environment.
     *
     * <p>
     * For wrapped environments, this returns the innermost environment.
     * For unwrapped environments, this returns itself.
     *
     * @return The base unwrapped environment
     */
    default Env<?, ?> unwrapped() {
        return this;
    }

    /**
     * Get the number of parallel environments (for vectorized envs).
     *
     * <p>
     * Default implementation returns 1 for single environments.
     * Vectorized environments override this.
     *
     * @return The number of parallel sub-environments
     */
    default int getNumEnvs() {
        return 1;
    }

    /**
     * Get the number of elapsed steps in current episode.
     *
     * <p>
     * Only meaningful for environments that track episode steps.
     *
     * @return Steps elapsed or -1 if not tracked
     */
    default long getElapsedSteps() {
        return -1;
    }

    /**
     * Get the environment's random number generator.
     *
     * <p>★ Python parity ★ — Python's {@code Env.np_random} is a
     * {@code numpy.random.Generator} backed by PCG64.  This returns the
     * project's bit-exact NumPy PCG64 generator, so that a Java environment
     * and its Python counterpart draw the <i>same</i> numbers for the same
     * seed.</p>
     *
     * @return the environment's PCG64 generator
     */
    default NPRandomGen.Generator getNpRandom() {
        return null;
    }

    /**
     * Get the seed of the environment's random number generator.
     *
     * <p>★ Python parity ★ — Python's {@code Env.np_random_seed} is the seed
     * of the currently installed generator, or {@code -1} if unknown.</p>
     *
     * @return the current seed, or -1 if unknown
     */
    default long getNpRandomSeed() {
        return -1;
    }

    /**
     * Set the environment's random number generator.
     *
     * @param generator the new generator (may be {@code null} to reset it)
     */
    default void setNpRandom(NPRandomGen.Generator generator) {
        // Environments that maintain a generator override this.
    }

    /**
     * Whether the given attribute exists on this environment or a wrapper
     * around it.
     *
     * <p>★ Python parity ★ — direct port of {@code Env.has_wrapper_attr}.</p>
     *
     * @param name the attribute name
     * @return {@code true} if the attribute exists
     */
    default boolean hasWrapperAttr(String name) {
        return getWrapperAttr(name) != null;
    }

    /**
     * Get an attribute from this environment.
     *
     * <p>★ Python parity ★ — direct port of {@code Env.get_wrapper_attr}.
     * The default implementation returns {@code null}, which means "not
     * present"; environments that expose extra state override it.</p>
     *
     * @param name the attribute name
     * @return the attribute value, or {@code null} if not present
     */
    default Object getWrapperAttr(String name) {
        return null;
    }

    /**
     * Set an attribute on this environment.
     *
     * <p>★ Python parity ★ — direct port of {@code Env.set_wrapper_attr}.</p>
     *
     * @param name the attribute name
     * @param value the new value
     * @return {@code true} if the attribute was set
     */
    default boolean setWrapperAttr(String name, Object value) {
        return setWrapperAttr(name, value, true);
    }

    /**
     * Set an attribute on this environment.
     *
     * <p>★ Python parity ★ — direct port of {@code Env.set_wrapper_attr},
     * including the {@code force} flag: when the attribute is not already
     * defined and {@code force} is {@code false}, nothing is set and
     * {@code false} is returned.</p>
     *
     * @param name the attribute name
     * @param value the new value
     * @param force whether to create the attribute when it does not exist
     * @return {@code true} if the attribute was set
     */
    default boolean setWrapperAttr(String name, Object value, boolean force) {
        return false;
    }

    /**
     * Enter a {@code try}-with-resources block on this environment.
     *
     * <p>★ Python parity ★ — direct port of {@code Env.__enter__}:</p>
     *
     * <pre>{@code
     * def __enter__(self) -> Self:
     *     """Support with-statement for the environment."""
     *     return self
     * }</pre>
     *
     * <p>Java's {@code try}-with-resources already calls {@link #close()}
     * automatically, so this method is only needed when the environment must
     * be entered explicitly.  It returns {@code this}, exactly like
     * Python's.</p>
     *
     * @return this environment
     */
    default Env<ObsType, ActType> enter() {
        return this;
    }

    /**
     * Exit a {@code try}-with-resources block on this environment.
     *
     * <p>★ Python parity ★ — direct port of {@code Env.__exit__}:</p>
     *
     * <pre>{@code
     * def __exit__(self, *args: Any) -> bool:
     *     """Support with-statement for the environment and closes the environment."""
     *     self.close()
     *     # propagate exception
     *     return False
     * }</pre>
     *
     * <p>★ Note ★ — upstream closes the environment and then returns
     * {@code False} so that any in-flight exception propagates.  The Java
     * port keeps the same contract: the environment is closed and
     * {@code false} is returned.</p>
     *
     * @return always {@code false}, so that exceptions propagate
     */
    default boolean exit() {
        close();
        return false;
    }

    /**
     * The string representation of this environment.
     *
     * <p>★ Python parity ★ — direct port of {@code Env.__str__}:</p>
     *
     * <pre>{@code
     * def __str__(self) -> str:
     *     if self.spec is None:
     *         return f"<{type(self).__name__} instance>"
     *     else:
     *         return f"<{type(self).__name__}<{self.spec.id}>>"
     * }</pre>
     *
     * <p>★ Java note ★ — an interface <b>cannot</b> supply a default
     * {@code toString()}, because {@code Object.toString()} is inherited by
     * every interface and Java forbids overriding an {@code Object} method
     * with a default method.  The behaviour therefore lives in
     * {@link #envToString()}, and the concrete environment classes
     * override {@code toString()} to delegate to it.  This method exposes
     * the same behaviour under Python's name.</p>
     *
     * @return a string identifying the environment
     */
    default String str() {
        return envToString();
    }

    /**
     * Get the string representation of this environment.
     *
     * <p>★ Python parity ★ — direct port of {@code Env.__str__}:</p>
     *
     * <pre>{@code
     * def __str__(self) -> str:
     *     if self.spec is None:
     *         return f"<{type(self).__name__} instance>"
     *     else:
     *         return f"<{type(self).__name__}<{self.spec.id}>>"
     * }</pre>
     *
     * <p>★ Java note ★ — an interface <b>cannot</b> supply a default
     * {@code toString()}, because {@code Object.toString()} is inherited by
     * every interface and Java forbids overriding an {@code Object} method
     * with a default method.  The behaviour therefore lives in
     * {@link #envToString()}, and the concrete environment classes
     * override {@code toString()} to delegate to it.</p>
     *
     * @return a string identifying the environment
     */
    default String envToString() {
        EnvSpec<?, ?> spec = getSpec();
        if (spec == null) {
            return "<" + getClass().getSimpleName() + " instance>";
        }
        return "<" + getClass().getSimpleName() + "<" + spec.getId() + ">>";
    }
}
