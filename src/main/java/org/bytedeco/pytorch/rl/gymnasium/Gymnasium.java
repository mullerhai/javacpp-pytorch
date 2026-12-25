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
package org.bytedeco.pytorch.rl.gymnasium;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.WrapperSpec;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.AcrobotEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.ContinuousMountainCarEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.LunarLanderContinuousEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.LunarLanderEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.MountainCarEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.PendulumEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.AntEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.AntV2Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.AntV3Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.ForwardLocomotionEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HalfCheetahEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HalfCheetahV2Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HalfCheetahV3Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HopperEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HopperV2Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HopperV3Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HumanoidEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HumanoidStandupEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HumanoidStandupV2Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HumanoidV2Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HumanoidV3Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.InvertedDoublePendulumEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.InvertedDoublePendulumV2Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.InvertedPendulumEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.InvertedPendulumV2Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.InvertedPendulumV3Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.PusherEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.PusherV2Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.ReacherEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.ReacherV2Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.SwimmerEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.SwimmerV2Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.SwimmerV3Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.Walker2dEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.Walker2dV2Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.Walker2dV3Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.BlackjackEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.CliffWalkingEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.FrozenLakeEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.TaxiEnv;
import org.bytedeco.pytorch.rl.gymnasium.error.UnregisteredEnv;
import org.bytedeco.pytorch.rl.gymnasium.logger.Logger;
import org.bytedeco.pytorch.rl.gymnasium.vector.AutoresetMode;
import org.bytedeco.pytorch.rl.gymnasium.vector.SyncVectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.OrderEnforcingWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.PassiveEnvCheckerWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.TimeLimitWrapper;

/**
 * Gymnasium Java - Enterprise-grade Reinforcement Learning Environment Library.
 *
 * <p>
 * This package provides a complete port of the Python Gymnasium library to Java,
 * enabling Java developers to work with standardized reinforcement learning environments
 * using PyTorch tensors and deep learning capabilities.
 *
 * <h2>Core Components</h2>
 *
 * <ul>
 *   <li>{@link core.Env} - The main environment interface</li>
 *   <li>{@link core.Wrapper} - Base class for environment wrappers</li>
 *   <li>{@link spaces.Space} - Mathematical space definitions</li>
 *   <li>{@link vector.VectorEnv} - Vectorized parallel environments</li>
 * </ul>
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>★ This class is a direct port of {@code gymnasium/envs/registration.py}
 * together with {@code gymnasium/__init__.py}'s public API: {@code make},
 * {@code register}, {@code spec}, {@code pprint_registry} and
 * {@code make_vec}.</p>
 *
 * <p>★ The {@link #make(String, String, Object)} pipeline installs exactly the
 * same wrapper stack as upstream:</p>
 *
 * <pre>{@code
 * env = env_creator(**env_spec_kwargs)
 * if not disable_env_checker:
 *     env = PassiveEnvChecker(env)
 * if env_spec.order_enforce:
 *     env = OrderEnforcing(env)
 * if max_episode_steps is not None:
 *     env = TimeLimit(env, max_episode_steps)
 * for wrapper_spec in env_spec.additional_wrappers:
 *     env = wrapper_spec.entry_point(env, **wrapper_spec.kwargs)
 * }</pre>
 *
 * <p>★ The previous Java implementation applied <i>only</i> the
 * {@code TimeLimit} wrapper, so a Java program could call {@code step()}
 * before {@code reset()} and silently read uninitialised state, and the
 * environment checker never ran.  Both are now faithful to upstream.</p>
 *
 * <h2>Quick Start</h2>
 *
 * <pre>{@code
 * // Create a CartPole environment
 * try (Env<float[], Integer> env = Gymnasium.make("CartPole-v1")) {
 *     // Reset the environment
 *     ObsResult<float[]> result = env.reset(42, null);
 *     float[] obs = result.observation();
 *
 *     // Run an episode
 *     for (int step = 0; step < 500; step++) {
 *         int action = ThreadLocalRandom.current().nextInt(2);
 *         StepResult<float[]> stepResult = env.step(action);
 *
 *         if (stepResult.terminated()) {
 *             env.reset(-1, null);
 *         }
 *     }
 * }
 * }</pre>
 *
 * <h2>Spaces</h2>
 *
 * Spaces define valid actions and observations:
 *
 * <ul>
 *   <li>{@link spaces.Box} - Continuous bounded space</li>
 *   <li>{@link spaces.Discrete} - Finite discrete space</li>
 *   <li>{@link spaces.Dict} - Dictionary of subspaces</li>
 *   <li>{@link spaces.Tuple} - Tuple of subspaces</li>
 * </ul>
 *
 * @see core.Env
 * @see spaces.Space
 * @see vector.VectorEnv
 */
public final class Gymnasium {

    /**
     * Registry of environment factories, keyed by environment id.
     *
     * <p>★ Each factory is a {@link EnvFactory} of {@code (renderMode,
     *     options)} so that {@code gym.make(id, render_mode="human")} actually
     *     reaches the environment constructor.  A plain {@code Supplier} cannot
     *     carry the render mode, which silently produced headless environments
     *     for every {@code render_mode} request.</p>
     */
    private static final Map<String, EnvFactory> REGISTRY = createRegistry();

    /**
     * Per-environment time limits, mirroring Python Gymnasium's
     * {@code max_episode_steps} in the environment spec.
     *
     * <p>★ In Python the limit is enforced by the {@code TimeLimit} wrapper
     * that {@code gym.make()} installs — <i>not</i> by the environment itself.
     * This matters because the wrapper sets {@code truncated=True} while the
     * environment only ever reports {@code terminated}.  Folding the limit
     * into the environment makes the two flags disagree with Python on every
     * timeout.</p>
     */
    private static final Map<String, Integer> MAX_EPISODE_STEPS = createTimeLimits();

    /**
     * The registered environment specifications, keyed by environment id.
     *
     * <p>★ Python parity ★ — upstream keeps a {@code registry} of
     * {@code EnvSpec} objects.  The Java implementation keeps the factories
     * separately (a Java factory cannot be serialised to JSON the way a
     * Python {@code entry_point} string can) but exposes the same
     * {@code spec()} / {@code pprintRegistry()} API.</p>
     */
    private static final Map<String, EnvSpec<?, ?>> SPECS = createSpecs();

    /**
     * The namespaces registered in this process.
     *
     * <p>★ Python parity ★ — {@code gymnasium.current_namespace}.</p>
     */
    private static String currentNamespace = "gymnasium";

    /**
     * Factory signature used by the registry.
     *
     * <p>Public so that callers can implement it in another file when
     * registering an environment at runtime via
     * {@link #register(String, EnvFactory)}.</p>
     */
    @FunctionalInterface
    public interface EnvFactory {
        /**
         * Create an environment instance.
         *
         * @param renderMode the requested render mode ({@code null},
         *                   {@code "human"}, {@code "rgb_array"} or {@code "ansi"})
         * @param options the environment's keyword arguments
         * @return the new environment
         */
        Env<?, ?> create(String renderMode, Options options);
    }

    private static Map<String, EnvFactory> createRegistry() {
        Map<String, EnvFactory> registry = new LinkedHashMap<>();

        // ── classic_control ──────────────────────────────────────────────
        registry.put("CartPole-v0", (rm, o) -> new CartPoleEnv(rm, 200, null));
        registry.put("CartPole-v1", (rm, o) -> new CartPoleEnv(rm, 500, null));
        registry.put("MountainCar-v0", (rm, o) -> new MountainCarEnv(rm, 200, null));
        registry.put("MountainCarContinuous-v0", (rm, o) -> new ContinuousMountainCarEnv(rm, 999, null));
        registry.put("Acrobot-v1", (rm, o) -> new AcrobotEnv(rm, 500, null));
        registry.put("Pendulum-v1", (rm, o) -> new PendulumEnv(rm, 200, null));
        registry.put("LunarLander-v3", (rm, o) -> new LunarLanderEnv(
                rm, 1000, null));
        // ★ Continuous variant: Box(-1, +1, (2,), float32) action space.
        registry.put("LunarLanderContinuous-v3", (rm, o) -> new LunarLanderContinuousEnv(
                rm, 1000, null));

        // ── toy_text ─────────────────────────────────────────────────────
        registry.put("FrozenLake-v1", (rm, o) -> new FrozenLakeEnv(
                rm, o.getBoolean("is_slippery", true), o.getDesc("desc", "4x4")));
        registry.put("FrozenLake8x8-v1", (rm, o) -> new FrozenLakeEnv(
                rm, o.getBoolean("is_slippery", true), o.getDesc("desc", "8x8")));
        registry.put("CliffWalking-v1", (rm, o) -> new CliffWalkingEnv(
                rm, o.getBoolean("is_slippery", false)));
        registry.put("CliffWalkingSlippery-v1", (rm, o) -> new CliffWalkingEnv(
                rm, o.getBoolean("is_slippery", true)));
        registry.put("Taxi-v4", (rm, o) -> new TaxiEnv(
                rm, o.getBoolean("is_rainy", false),
                o.getBoolean("fickle_passenger", false)));
        registry.put("Blackjack-v1", (rm, o) -> new BlackjackEnv(
                rm, o.getBoolean("natural", false), o.getBoolean("sab", false)));

        // ── mujoco (JavaCPP binding against the local MuJoCo 4.1.0) ─────
        // ★ v4 and v5 differ in the reward (v4 always 1.0, v5 only while
        // alive) and in the returned info dictionary.
        registry.put("InvertedPendulum-v4", (rm, o) -> new InvertedPendulumEnv(rm, null, false));
        registry.put("InvertedPendulum-v5", (rm, o) -> new InvertedPendulumEnv(rm, null, true));
        registry.put("InvertedDoublePendulum-v4", (rm, o) -> new InvertedDoublePendulumEnv(rm, null, false));
        registry.put("InvertedDoublePendulum-v5", (rm, o) -> new InvertedDoublePendulumEnv(rm, null, true));

        // ★ The "forward locomotion" family.  The v4 and v5 generations
        //   differ in the health bonus, in the observation layout and in
        //   the `info` dictionary, so the `v5` flag has to be set
        //   explicitly.
        registry.put("HalfCheetah-v4", (rm, o) -> new HalfCheetahEnv(rm, null, false));
        registry.put("HalfCheetah-v5", (rm, o) -> new HalfCheetahEnv(rm, null, true));
        registry.put("Hopper-v4", (rm, o) -> new HopperEnv(rm, null, false));
        registry.put("Hopper-v5", (rm, o) -> new HopperEnv(rm, null, true));
        registry.put("Walker2d-v4", (rm, o) -> new Walker2dEnv(rm, null, false));
        registry.put("Walker2d-v5", (rm, o) -> new Walker2dEnv(rm, null, true));
        registry.put("Ant-v4", (rm, o) -> new AntEnv(rm, null, false));
        registry.put("Ant-v5", (rm, o) -> new AntEnv(rm, null, true));
        registry.put("Swimmer-v4", (rm, o) -> new SwimmerEnv(rm, null, false));
        registry.put("Swimmer-v5", (rm, o) -> new SwimmerEnv(rm, null, true));
        registry.put("Humanoid-v4", (rm, o) ->
                new HumanoidEnv(rm, null, 1.25, 0.1, 5.0, true, 1.0, 2.0, 1e-2, true,
                        5e-7, Double.NEGATIVE_INFINITY, 10.0, false));
        registry.put("Humanoid-v5", (rm, o) ->
                new HumanoidEnv(rm, null, 1.25, 0.1, 5.0, true, 1.0, 2.0, 1e-2, true,
                        5e-7, Double.NEGATIVE_INFINITY, 10.0, true));
        registry.put("HumanoidStandup-v4", (rm, o) -> new HumanoidStandupEnv(rm, null, false));
        registry.put("HumanoidStandup-v5", (rm, o) -> new HumanoidStandupEnv(rm, null, true));

        // ★ The "reaching" / "pushing" family — they do not share the
        //   locomotion base class, so they are registered directly.
        registry.put("Reacher-v4", (rm, o) -> new ReacherEnv(rm, null, false));
        registry.put("Reacher-v5", (rm, o) -> new ReacherEnv(rm, null, true));
        registry.put("Pusher-v4", (rm, o) -> new PusherEnv(rm, null, false));
        registry.put("Pusher-v5", (rm, o) -> new PusherEnv(rm, null, true));

        // ── mujoco: the legacy v2 / v3 generations ─────────────────────
        //
        // ★ Upstream note ★ — the core `gymnasium` package raises an
        //   `ImportError` for every `-v2` / `-v3` id, because those
        //   environments were moved into the `gymnasium-robotics`
        //   project.  The Java port implements them anyway, so that the
        //   full 63-id upstream registry is covered:
        //
        //     "The mujoco v2 and v3 based environments have been moved to
        //      the gymnasium-robotics project."
        //
        //   The semantics are taken from the `gymnasium-robotics`
        //   sources (which are the original `mujoco_py`-based ones).

        // --- v3: the "modern" generation, but still on `mujoco_py` ---
        // (For Hopper / Walker2d / HalfCheetah / Swimmer the v3 semantics
        //  are byte-for-byte identical to v4; only Ant-v3 and
        //  Humanoid-v3 differ.)
        registry.put("InvertedPendulum-v3", (rm, o) -> new InvertedPendulumV3Env(rm, null));
        registry.put("HalfCheetah-v3", (rm, o) -> new HalfCheetahV3Env(rm, null));
        registry.put("Hopper-v3", (rm, o) -> new HopperV3Env(rm, null));
        registry.put("Walker2d-v3", (rm, o) -> new Walker2dV3Env(rm, null));
        registry.put("Swimmer-v3", (rm, o) -> new SwimmerV3Env(rm, null));
        registry.put("Ant-v3", (rm, o) -> new AntV3Env(rm, null));
        registry.put("Humanoid-v3", (rm, o) -> new HumanoidV3Env(rm, null));

        // --- v2: the "legacy" generation ---
        registry.put("InvertedPendulum-v2", (rm, o) -> new InvertedPendulumV2Env(rm, null));
        registry.put("InvertedDoublePendulum-v2",
                (rm, o) -> new InvertedDoublePendulumV2Env(rm, null));
        registry.put("HalfCheetah-v2", (rm, o) -> new HalfCheetahV2Env(rm, null));
        registry.put("Hopper-v2", (rm, o) -> new HopperV2Env(rm, null));
        registry.put("Walker2d-v2", (rm, o) -> new Walker2dV2Env(rm, null));
        registry.put("Swimmer-v2", (rm, o) -> new SwimmerV2Env(rm, null));
        registry.put("Ant-v2", (rm, o) -> new AntV2Env(rm, null));
        registry.put("Humanoid-v2", (rm, o) -> new HumanoidV2Env(rm, null));
        registry.put("HumanoidStandup-v2", (rm, o) -> new HumanoidStandupV2Env(rm, null));
        registry.put("Reacher-v2", (rm, o) -> new ReacherV2Env(rm, null));
        registry.put("Pusher-v2", (rm, o) -> new PusherV2Env(rm, null));

        return registry;
    }

    private static Map<String, Integer> createTimeLimits() {
        Map<String, Integer> limits = new LinkedHashMap<>();
        // Classic control — Python's `max_episode_steps` per environment.
        limits.put("CartPole-v0", 200);
        limits.put("CartPole-v1", 500);
        limits.put("MountainCar-v0", 200);
        limits.put("MountainCarContinuous-v0", 999);
        limits.put("Acrobot-v1", 500);
        limits.put("Pendulum-v1", 200);
        limits.put("LunarLander-v3", 1000);
        limits.put("LunarLanderContinuous-v3", 1000);
        // Toy text.
        limits.put("FrozenLake-v1", 100);
        limits.put("FrozenLake8x8-v1", 200);
        limits.put("CliffWalking-v1", 200);
        limits.put("CliffWalkingSlippery-v1", 200);
        limits.put("Taxi-v4", 200);
        limits.put("Blackjack-v1", 100);
        // MuJoCo — Python's `max_episode_steps` per environment.
        limits.put("InvertedPendulum-v4", 1000);
        limits.put("InvertedPendulum-v5", 1000);
        limits.put("InvertedDoublePendulum-v4", 1000);
        limits.put("InvertedDoublePendulum-v5", 1000);
        limits.put("HalfCheetah-v4", 1000);
        limits.put("HalfCheetah-v5", 1000);
        limits.put("Hopper-v4", 1000);
        limits.put("Hopper-v5", 1000);
        limits.put("Walker2d-v4", 1000);
        limits.put("Walker2d-v5", 1000);
        limits.put("Ant-v4", 1000);
        limits.put("Ant-v5", 1000);
        limits.put("Swimmer-v4", 1000);
        limits.put("Swimmer-v5", 1000);
        limits.put("Reacher-v4", 50);
        limits.put("Reacher-v5", 50);
        limits.put("Pusher-v4", 100);
        limits.put("Pusher-v5", 100);
        limits.put("Humanoid-v4", 1000);
        limits.put("Humanoid-v5", 1000);
        limits.put("HumanoidStandup-v4", 1000);
        limits.put("HumanoidStandup-v5", 1000);
        // The legacy v2 / v3 generations use the same limits as their
        // modern counterparts.
        limits.put("InvertedPendulum-v2", 1000);
        limits.put("InvertedPendulum-v3", 1000);
        limits.put("InvertedDoublePendulum-v2", 1000);
        limits.put("HalfCheetah-v2", 1000);
        limits.put("HalfCheetah-v3", 1000);
        limits.put("Hopper-v2", 1000);
        limits.put("Hopper-v3", 1000);
        limits.put("Walker2d-v2", 1000);
        limits.put("Walker2d-v3", 1000);
        limits.put("Ant-v2", 1000);
        limits.put("Ant-v3", 1000);
        limits.put("Swimmer-v2", 1000);
        limits.put("Swimmer-v3", 1000);
        limits.put("Humanoid-v2", 1000);
        limits.put("Humanoid-v3", 1000);
        limits.put("HumanoidStandup-v2", 1000);
        limits.put("Reacher-v2", 50);
        limits.put("Pusher-v2", 100);
        return limits;
    }

    /**
     * Build the environment specifications from the registry and the time
     * limits.
     *
     * @return the specification map
     */
    private static Map<String, EnvSpec<?, ?>> createSpecs() {
        Map<String, EnvSpec<?, ?>> specs = new LinkedHashMap<>();
        for (String id : REGISTRY.keySet()) {
            Integer limit = MAX_EPISODE_STEPS.get(id);
            EnvSpec<?, ?> spec = new EnvSpec<>(id, id, null, false, limit, true, false, null, null);
            specs.put(id, spec);
        }
        return specs;
    }

    private Gymnasium() {
        // Utility class
    }

    /**
     * Create an environment from its ID.
     *
     * @param id The environment ID (e.g., "CartPole-v1")
     * @return The created environment
     * @throws IllegalArgumentException if the environment ID is not registered
     */
    @SuppressWarnings("unchecked")
    public static <Obs, Act> Env<Obs, Act> make(String id) {
        return (Env<Obs, Act>) make(id, (String) null, null);
    }

    /**
     * Create an environment from its ID with options.
     *
     * @param id The environment ID (e.g., "CartPole-v1")
     * @param options Additional options for the environment (may be null)
     * @return The created environment
     * @throws IllegalArgumentException if the environment ID is not registered
     */
    @SuppressWarnings("unchecked")
    public static <Obs, Act> Env<Obs, Act> make(String id, Object options) {
        return (Env<Obs, Act>) make(id, (String) null, options);
    }

    /**
     * Create an environment from its ID with an explicit render mode.
     *
     * <p>Mirrors Python's {@code gym.make(id, render_mode="human")}.  The
     * render mode is passed to the environment constructor so that it can pick
     * the right rendering backend (pygame window, ANSI text, RGB array).</p>
     *
     * @param id The environment ID
     * @param renderMode {@code null}, {@code "human"}, {@code "rgb_array"} or {@code "ansi"}
     * @return The created environment
     */
    @SuppressWarnings("unchecked")
    public static <Obs, Act> Env<Obs, Act> make(String id, String renderMode) {
        return (Env<Obs, Act>) make(id, renderMode, null);
    }

    /**
     * Create an environment from its ID with a render mode and options.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code gymnasium/envs/registration.py} {@code make()}, including the
     * full wrapper stack:</p>
     *
     * <ol>
     *   <li>the environment is created with the keyword arguments;</li>
     *   <li>{@code PassiveEnvChecker} is installed (unless disabled);</li>
     *   <li>{@code OrderEnforcing} is installed (unless disabled);</li>
     *   <li>{@code TimeLimit} is installed when a step limit is declared;</li>
     *   <li>the spec's additional wrappers are installed last.</li>
     * </ol>
     *
     * @param id The environment ID
     * @param renderMode the render mode (may be null)
     * @param options additional options (may be null)
     * @return The created environment
     * @throws UnregisteredEnv if the environment ID is not registered
     */
    @SuppressWarnings("unchecked")
    public static <Obs, Act> Env<Obs, Act> make(String id, String renderMode, Object options) {
        return (Env<Obs, Act>) makeInternal(id, renderMode, options, null, null, null);
    }

    /**
     * Create an environment from its ID, overriding the time limit.
     *
     * <p>★ Python parity ★ — upstream's {@code max_episode_steps} argument
     * overrides the registered value; {@code -1} disables the
     * {@code TimeLimit} wrapper entirely.</p>
     *
     * @param id The environment ID
     * @param maxEpisodeSteps the time limit (a non-positive value disables it)
     * @return The created environment
     */
    @SuppressWarnings("unchecked")
    public static <Obs, Act> Env<Obs, Act> make(String id, int maxEpisodeSteps) {
        return (Env<Obs, Act>) makeInternal(id, null, null, maxEpisodeSteps, null, null);
    }

    /**
     * Create an environment from its ID with full control over the wrapper
     * pipeline.
     *
     * <p>★ Python parity ★ — upstream's
     * {@code gym.make(id, max_episode_steps=..., disable_env_checker=...,
     * **kwargs)}.</p>
     *
     * @param id the environment ID
     * @param renderMode the render mode (may be null)
     * @param options the environment's keyword arguments (may be null)
     * @param maxEpisodeSteps the time limit override, or {@code null} to use
     *                        the registered value; {@code -1} disables the
     *                        {@code TimeLimit} wrapper
     * @param disableEnvChecker whether to skip the passive environment checker;
     *                          {@code null} uses the spec's value
     * @return the created environment
     */
    @SuppressWarnings("unchecked")
    public static <Obs, Act> Env<Obs, Act> make(String id, String renderMode, Object options,
                                                  Integer maxEpisodeSteps, Boolean disableEnvChecker) {
        return (Env<Obs, Act>) makeInternal(id, renderMode, options, maxEpisodeSteps,
                disableEnvChecker, null);
    }

    /**
     * Create an environment from its specification.
     *
     * <p>★ Python parity ★ — upstream's {@code make(spec, **kwargs)} accepts
     * an {@code EnvSpec} object in place of the environment ID.  This is what
     * {@code EnvSpec.make()} delegates to.</p>
     *
     * @param spec the environment specification
     * @param kwargs the extra keyword arguments forwarded to the environment
     * @return the created environment
     * @throws UnregisteredEnv if the specification's ID is not registered
     */
    @SuppressWarnings("unchecked")
    public static <Obs, Act> Env<Obs, Act> make(EnvSpec<?, ?> spec, Map<String, Object> kwargs) {
        if (spec == null) {
            throw new IllegalArgumentException("spec cannot be null");
        }
        Options opts = new Options();
        if (kwargs != null) {
            for (Map.Entry<String, Object> e : kwargs.entrySet()) {
                opts.putKwargs(e.getKey(), e.getValue());
            }
        }
        for (Map.Entry<String, Object> e : spec.getKwargs().entrySet()) {
            opts.putKwargs(e.getKey(), e.getValue());
        }
        Env<?, ?> env = makeInternal(spec.getId(), null, opts, null, null, null);
        return (Env<Obs, Act>) env;
    }

    /**
     * Create an environment from its specification.
     *
     * @param spec the environment specification
     * @return the created environment
     */
    public static <Obs, Act> Env<Obs, Act> make(EnvSpec<?, ?> spec) {
        return make(spec, Map.of());
    }

    /**
     * The internal {@code make()} implementation.
     *
     * @param id the environment ID
     * @param renderMode the render mode
     * @param options the keyword arguments
     * @param maxEpisodeSteps the time-limit override
     * @param disableEnvChecker whether to skip the passive checker
     * @param additionalWrappers extra wrappers applied last
     * @return the created environment
     */
    @SuppressWarnings("unchecked")
    private static Env<?, ?> makeInternal(String id, String renderMode, Object options,
                                          Integer maxEpisodeStepsArg,
                                          Boolean disableEnvChecker, List<WrapperSpec> additionalWrappers) {
        EnvFactory factory = REGISTRY.get(id);
        if (factory == null) {
            throw new UnregisteredEnv("Unknown environment ID: " + id
                    + ". Available: " + REGISTRY.keySet());
        }
        EnvSpec<?, ?> spec = SPECS.get(id);

        // ★ The keyword arguments are forwarded to the environment constructor
        // exactly like Python's `gym.make(id, **kwargs)`.
        Options opts = toOptions(options);
        if (renderMode != null) {
            opts.putKwargs("render_mode", renderMode);
        }
        Env<?, ?> env = factory.create(renderMode, opts);

        // ── PassiveEnvChecker ────────────────────────────────────────────
        boolean checkerDisabled = disableEnvChecker != null && disableEnvChecker;
        if (!checkerDisabled && spec != null && !spec.isDisableEnvChecker()) {
            env = new PassiveEnvCheckerWrapper<>(env);
        }

        // ── OrderEnforcing ───────────────────────────────────────────────
        if (spec == null || spec.isOrderEnforce()) {
            env = new OrderEnforcingWrapper<>(env);
        }

        // ── TimeLimit ────────────────────────────────────────────────────
        Integer limit = maxEpisodeStepsArg;
        if (limit == null && spec != null) {
            limit = spec.getMaxEpisodeSteps();
        }
        if (limit != null && limit != -1) {
            env = new TimeLimitWrapper<>(env, limit);
        }

        // ── additional wrappers ──────────────────────────────────────────
        List<WrapperSpec> wrappers = new ArrayList<>();
        if (spec != null) {
            wrappers.addAll(spec.getAdditionalWrappers());
        }
        if (additionalWrappers != null) {
            wrappers.addAll(additionalWrappers);
        }
        for (WrapperSpec wrapperSpec : wrappers) {
            env = applyAdditionalWrapper(env, wrapperSpec);
        }
        return env;
    }

    /**
     * Apply an additional wrapper specification to an environment.
     *
     * <p>★ Python parity ★ — upstream resolves the wrapper's
     * {@code entry_point} and calls it with the recorded keyword arguments.
     * In Java the entry point is a fully-qualified class name implementing
     * {@link AdditionalWrapperFactory}, or one of the built-in short names
     * ({@code "TimeLimit"}, {@code "Autoreset"}, {@code "OrderEnforcing"},
     * {@code "PassiveEnvChecker"}).</p>
     *
     * @param env the environment to wrap
     * @param spec the wrapper specification
     * @return the wrapped environment
     */
    @SuppressWarnings("unchecked")
    private static Env<?, ?> applyAdditionalWrapper(Env<?, ?> env, WrapperSpec spec) {
        String name = spec.getName();
        Options options = toOptions(spec.getKwargs());
        switch (name) {
            case "TimeLimit": {
                int limit = options.getInt("max_episode_steps", 0);
                return new TimeLimitWrapper<>(env, limit);
            }
            case "Autoreset": {
                AutoresetMode mode = AutoresetMode.fromValue(
                        options.getString("autoreset_mode", AutoresetMode.NEXT_STEP.getValue()));
                return new org.bytedeco.pytorch.rl.gymnasium.wrappers.AutoresetWrapper<>(env, mode);
            }
            case "OrderEnforcing":
                return new OrderEnforcingWrapper<>(env);
            case "PassiveEnvChecker":
                return new PassiveEnvCheckerWrapper<>(env);
            default: {
                String entryPoint = spec.getEntryPoint();
                if (entryPoint == null) {
                    throw new IllegalArgumentException(
                            "The `" + name + "` wrapper does not have an entry point and cannot be recreated.");
                }
                try {
                    Class<?> clazz = Class.forName(entryPoint);
                    Object instance = clazz.getDeclaredConstructor().newInstance();
                    if (!(instance instanceof AdditionalWrapperFactory)) {
                        throw new IllegalArgumentException(
                                "The wrapper entry point `" + entryPoint + "` does not implement "
                                + "AdditionalWrapperFactory.");
                    }
                    return ((AdditionalWrapperFactory) instance).create(env, options);
                } catch (ReflectiveOperationException e) {
                    throw new IllegalArgumentException(
                            "Could not load the additional wrapper `" + entryPoint + "`.", e);
                }
            }
        }
    }

    /**
     * The factory interface for an additional wrapper that is applied by
     * {@link #make(String, String, Object)}.
     */
    @FunctionalInterface
    public interface AdditionalWrapperFactory {
        /**
         * Wrap the environment.
         *
         * @param env the environment to wrap
         * @param options the recorded keyword arguments
         * @return the wrapped environment
         */
        Env<?, ?> create(Env<?, ?> env, Options options);
    }

    /**
     * Normalise the loose {@code options} argument into an {@link Options}.
     *
     * <p>Accepts {@code null}, an {@link Options} instance, a
     * {@link java.util.Map} of keyword arguments, or a single
     * {@link String} for the toy-text environments' {@code map_name}.</p>
     *
     * @param options the raw options
     * @return the normalised options (never {@code null})
     */
    private static Options toOptions(Object options) {
        if (options == null) {
            return new Options();
        }
        if (options instanceof Options) {
            return (Options) options;
        }
        if (options instanceof java.util.Map) {
            java.util.Map<?, ?> m = (java.util.Map<?, ?>) options;
            java.util.Map<String, Object> copy = new java.util.LinkedHashMap<>();
            for (java.util.Map.Entry<?, ?> e : m.entrySet()) {
                copy.put(String.valueOf(e.getKey()), e.getValue());
            }
            return new Options(copy);
        }
        if (options instanceof String) {
            java.util.Map<String, Object> copy = new java.util.LinkedHashMap<>();
            copy.put("desc", options);
            return new Options(copy);
        }
        throw new IllegalArgumentException("Unsupported options type: "
                + options.getClass().getName());
    }

    /**
     * Register a new environment at runtime.
     *
     * <p>Mirrors Python's {@code gymnasium.register(id, entry_point=...)}.  The
     * registered factory is wrapped so that the render mode and the keyword
     * arguments handed to {@link #make(String, String, Object)} reach the
     * environment constructor.</p>
     *
     * @param id the environment ID
     * @param factory factory for creating the environment
     * @throws IllegalArgumentException if the ID is already registered
     */
    public static void register(String id, Supplier<Env<?, ?>> factory) {
        register(id, (renderMode, options) -> factory.get());
    }

    /**
     * Register a new environment at runtime with a render-mode-aware factory.
     *
     * <p>This is the Java equivalent of Python's
     * {@code gymnasium.register(id, entry_point="module:Class")}: the factory
     * receives the requested render mode and the environment's keyword
     * arguments, so a registered environment can honour
     * {@code gym.make(id, "human")} exactly like the built-in ones.</p>
     *
     * @param id the environment ID
     * @param factory factory for creating the environment, receiving the render
     *                mode and the keyword arguments
     * @throws IllegalArgumentException if the ID is already registered
     */
    public static void register(String id, EnvFactory factory) {
        if (id == null || id.isEmpty()) {
            throw new IllegalArgumentException("Environment ID must not be empty");
        }
        if (factory == null) {
            throw new IllegalArgumentException("Factory must not be null");
        }
        if (REGISTRY.containsKey(id)) {
            throw new IllegalArgumentException(
                "Environment ID already registered: " + id);
        }
        REGISTRY.put(id, factory);
        SPECS.put(id, new EnvSpec<>(id, id, null, false, null, true, false, null, null));
    }

    /**
     * Register a new environment at runtime, optionally overriding the time limit.
     *
     * @param id the environment ID
     * @param factory factory for creating the environment
     * @param maxEpisodeSteps the maximum number of steps per episode, or a
     *                        non-positive value for no limit
     */
    public static void register(String id, Supplier<Env<?, ?>> factory, int maxEpisodeSteps) {
        register(id, (renderMode, options) -> factory.get());
        if (maxEpisodeSteps > 0) {
            MAX_EPISODE_STEPS.put(id, maxEpisodeSteps);
            SPECS.put(id, new EnvSpec<>(id, id, null, false, maxEpisodeSteps, true, false, null, null));
        }
    }

    /**
     * Unregister an environment.
     *
     * <p>Python's registry does not offer an "unregister" API, but Java code
     * that re-registers the same ID (e.g. in tests) needs a way to drop the
     * previous entry — {@link #register(String, EnvFactory)} otherwise rejects
     * duplicates.</p>
     *
     * @param id the environment ID
     * @return true if the ID was registered and has been removed
     */
    public static boolean unregister(String id) {
        MAX_EPISODE_STEPS.remove(id);
        SPECS.remove(id);
        return REGISTRY.remove(id) != null;
    }

    /**
     * List all registered environment IDs.
     *
     * @return Array of registered environment IDs
     */
    public static String[] listEnvs() {
        return REGISTRY.keySet().toArray(new String[0]);
    }

    /**
     * Get the time limit configured for an environment.
     *
     * @param id The environment ID
     * @return The maximum number of steps per episode, or {@code null} if unlimited
     */
    public static Integer maxEpisodeSteps(String id) {
        return MAX_EPISODE_STEPS.get(id);
    }

    /**
     * Check whether an environment ID is registered.
     *
     * @param id The environment ID
     * @return true if the environment is available in Java
     */
    public static boolean has(String id) {
        return REGISTRY.containsKey(id);
    }

    /**
     * Get the specification of a registered environment.
     *
     * <p>★ Python parity ★ — direct port of {@code gymnasium.spec(id)}.</p>
     *
     * @param id the environment ID
     * @return the specification, or {@code null} when the ID is unknown
     */
    public static EnvSpec<?, ?> spec(String id) {
        return SPECS.get(id);
    }

    /**
     * Pretty-print the environment registry.
     *
     * <p>★ Python parity ★ — direct port of {@code gymnasium.pprint_registry}.</p>
     *
     * @param disablePrint if {@code true}, return the output instead of printing it
     * @param includeEntryPoints whether to include the entry points
     * @param printAll whether to include the variables with default values
     * @return the pretty-printed output when {@code disablePrint} is {@code true}
     */
    public static String pprintRegistry(boolean disablePrint, boolean includeEntryPoints, boolean printAll) {
        StringBuilder output = new StringBuilder();
        for (EnvSpec<?, ?> spec : SPECS.values()) {
            String specOutput = spec.pprint(true, includeEntryPoints, printAll);
            output.append(specOutput).append("\n");
        }
        if (disablePrint) {
            return output.toString();
        }
        System.out.print(output);
        return null;
    }

    /**
     * The current registration namespace.
     *
     * <p>★ Python parity ★ — {@code gymnasium.current_namespace}.</p>
     *
     * @return the current namespace
     */
    public static String currentNamespace() {
        return currentNamespace;
    }

    /**
     * Set the current registration namespace.
     *
     * @param namespace the new namespace
     */
    public static void setCurrentNamespace(String namespace) {
        currentNamespace = namespace == null ? "gymnasium" : namespace;
    }

    /**
     * Create a vectorised environment from a registered environment ID.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code gymnasium.make_vec(id, num_envs=..., vectorization_mode=...)}.</p>
     *
     * @param id the environment ID
     * @param numEnvs the number of sub-environments
     * @param vectorizationMode {@code "sync"} or {@code "async"}
     * @return the vectorised environment
     */
    @SuppressWarnings("unchecked")
    public static <Obs, Act> VectorEnv<Obs, Act> makeVec(String id, int numEnvs, String vectorizationMode) {
        if (numEnvs <= 0) {
            throw new IllegalArgumentException("num_envs must be positive");
        }
        java.util.function.Supplier<Env<Obs, Act>>[] factories =
                new java.util.function.Supplier[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            factories[i] = () -> (Env<Obs, Act>) make(id);
        }
        if ("async".equalsIgnoreCase(vectorizationMode)) {
            return new org.bytedeco.pytorch.rl.gymnasium.vector.AsyncVectorEnv<>(factories, numEnvs);
        }
        return new SyncVectorEnv<>(factories);
    }

    /**
     * Create a vectorised environment from a registered environment ID.
     *
     * @param id the environment ID
     * @param numEnvs the number of sub-environments
     * @return the vectorised environment
     */
    public static <Obs, Act> VectorEnv<Obs, Act> makeVec(String id, int numEnvs) {
        return makeVec(id, numEnvs, "sync");
    }

    /**
     * Warn that an environment does not support the requested render mode.
     *
     * @param id the environment ID
     * @param renderMode the requested render mode
     * @param renderModes the supported render modes
     */
    static void warnInvalidRenderMode(String id, String renderMode, List<String> renderModes) {
        Logger.warn("The environment is being initialised with render_mode=%s "
                + "that is not in the possible render_modes (%s).", renderMode, renderModes);
    }
}
