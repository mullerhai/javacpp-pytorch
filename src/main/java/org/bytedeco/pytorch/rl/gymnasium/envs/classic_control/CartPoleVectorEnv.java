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
package org.bytedeco.pytorch.rl.gymnasium.envs.classic_control;

import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.EnvContext;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.vector.AutoresetMode;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorStepResult;
import org.bytedeco.pytorch.rl.gymnasium.vector.utils.VectorSpaceUtils;

/**
 * The vectorized CartPole environment.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/envs/classic_control/cartpole.py}
 * {@code class CartPoleVectorEnv}:</p>
 *
 * <pre>{@code
 * class CartPoleVectorEnv(VectorEnv):
 *     metadata = {
 *         "render_modes": ["rgb_array"],
 *         "render_fps": 50,
 *         "autoreset_mode": AutoresetMode.NEXT_STEP,
 *     }
 *
 *     def __init__(self, num_envs=1, max_episode_steps=500, render_mode=None,
 *                  sutton_barto_reward=False):
 *         self.num_envs = num_envs
 *         self.max_episode_steps = max_episode_steps
 *         ...
 *         self.steps = np.zeros(num_envs, dtype=np.int32)
 *         self.prev_done = np.zeros(num_envs, dtype=np.bool_)
 *
 *         self.single_action_space = spaces.Discrete(2)
 *         self.action_space = batch_space(self.single_action_space, num_envs)
 *         self.single_observation_space = spaces.Box(-high, high, dtype=np.float32)
 *         self.observation_space = batch_space(self.single_observation_space, num_envs)
 *
 *     def step(self, action):
 *         x, x_dot, theta, theta_dot = self.state
 *         force = np.sign(action - 0.5) * self.force_mag
 *         ...
 *         self.steps += 1
 *
 *         if self.max_episode_steps > 0:
 *             truncated = self.steps >= self.max_episode_steps
 *         else:
 *             truncated = np.zeros(self.num_envs, dtype=np.bool_)
 *
 *         if self._sutton_barto_reward:
 *             reward = -np.array(terminated, dtype=np.float32)
 *         else:
 *             reward = np.ones_like(terminated, dtype=np.float32)
 *
 *         # Reset all environments which terminated or were truncated in the last step
 *         self.state[:, self.prev_done] = self.np_random.uniform(
 *             low=self.low, high=self.high, size=(4, self.prev_done.sum())
 *         )
 *         self.steps[self.prev_done] = 0
 *         reward[self.prev_done] = 0.0
 *         terminated[self.prev_done] = False
 *         truncated[self.prev_done] = False
 *
 *         self.prev_done = np.logical_or(terminated, truncated)
 *
 *         return self.state.T.astype(np.float32), reward, terminated, truncated, {}
 *
 *     def reset(self, *, seed=None, options=None):
 *         super().reset(seed=seed)
 *         self.low, self.high = utils.maybe_parse_reset_bounds(options, -0.05, 0.05)
 *         self.state = self.np_random.uniform(low=self.low, high=self.high, size=(4, self.num_envs))
 *         self.steps = np.zeros(self.num_envs, dtype=np.int32)
 *         self.prev_done = np.zeros(self.num_envs, dtype=np.bool_)
 *
 *         return self.state.T.astype(np.float32), {}
 * }</pre>
 *
 * <p>★ Key behaviour ★ — the environments are simulated in a single
 * <b>vectorised</b> state matrix (shape {@code (4, num_envs)}), which is
 * exactly what upstream does.  This makes the whole batch advance in one
 * tight loop, without the per-environment dispatch overhead of a
 * {@code SyncVectorEnv} built on top of {@code CartPoleEnv}.</p>
 *
 * <p>★ Note ★ — the vectorised environment uses
 * {@code force = sign(action - 0.5) * force_mag}, so the action {@code 0}
 * pushes left and any action {@code >= 1} pushes right.</p>
 *
 * @param <ActType> the action type
 */
public class CartPoleVectorEnv<ActType> implements VectorEnv<float[], ActType> {

    // Physics constants
    private static final double GRAVITY = 9.8;
    private static final double MASS_CART = 1.0;
    private static final double MASS_POLE = 0.1;
    private static final double TOTAL_MASS = MASS_CART + MASS_POLE;
    private static final double LENGTH = 0.5; // half the pole length
    private static final double POLE_MASS_LENGTH = MASS_POLE * LENGTH;
    private static final double FORCE_MAG = 10.0;
    private static final double TAU = 0.02; // seconds between state updates

    // Kinematics constraints
    private static final double X_THRESHOLD = 2.4;
    private static final double THETA_THRESHOLD = 12.0 * 2.0 * Math.PI / 360.0;

    /** The number of parallel environments. */
    private final int numEnvs;

    /** The maximum number of steps before a sub-environment is truncated. */
    private final int maxEpisodeSteps;

    /** The render mode (may be null). */
    private final String renderMode;

    /** Whether the Sutton &amp; Barto reward function is used. */
    private final boolean suttonBartoReward;

    /** The per-environment PCG64 stream (Python's {@code self.np_random}). */
    private final EnvContext ctx;

    /** The batched state, shape {@code (4, numEnvs)}. */
    private double[][] state;

    /** The per-environment step counters. */
    private final int[] steps;

    /** The per-environment "was done on the previous step" flags. */
    private final boolean[] prevDone;

    /** The lower bound of the reset distribution. */
    private double low = -0.05;

    /** The upper bound of the reset distribution. */
    private double high = 0.05;

    /** The single (per sub-environment) observation space. */
    private final Box singleObservationSpace;

    /** The single (per sub-environment) action space. */
    private final Discrete singleActionSpace;

    /** The batched observation space. */
    private final Space<?> observationSpace;

    /** The batched action space. */
    private final Space<?> actionSpace;

    /** The screen width used by the {@code "rgb_array"} renderer. */
    private final int screenWidth = 600;

    /** The screen height used by the {@code "rgb_array"} renderer. */
    private final int screenHeight = 400;

    /** The per-environment renderer, created lazily. */
    private org.bytedeco.pytorch.rl.gymnasium.render.CartPoleRenderer[] renderers;

    /**
     * Create a vectorized CartPole environment.
     *
     * @param numEnvs           the number of sub-environments
     * @param maxEpisodeSteps   the truncation limit; a non-positive value
     *                          disables the time limit
     * @param renderMode        the render mode (only {@code "rgb_array"} is
     *                          supported)
     * @param suttonBartoReward whether to use the Sutton &amp; Barto reward
     */
    public CartPoleVectorEnv(int numEnvs, int maxEpisodeSteps, String renderMode,
                             boolean suttonBartoReward) {
        if (numEnvs <= 0) {
            throw new IllegalArgumentException("numEnvs must be positive, actual value: " + numEnvs);
        }
        this.numEnvs = numEnvs;
        this.maxEpisodeSteps = maxEpisodeSteps;
        this.renderMode = renderMode;
        this.suttonBartoReward = suttonBartoReward;
        this.ctx = new EnvContext();
        this.steps = new int[numEnvs];
        this.prevDone = new boolean[numEnvs];

        float[] highBound = new float[]{
                (float) (X_THRESHOLD * 2),
                Float.POSITIVE_INFINITY,
                (float) (THETA_THRESHOLD * 2),
                Float.POSITIVE_INFINITY};

        this.singleObservationSpace = new Box(
                negate(highBound), highBound, new long[]{4}, "float32");
        this.singleActionSpace = new Discrete(2);

        this.observationSpace = VectorSpaceUtils.batchSpace(singleObservationSpace, numEnvs);
        this.actionSpace = VectorSpaceUtils.batchSpace(singleActionSpace, numEnvs);

        reset(0, null);
    }

    /**
     * Create a vectorized CartPole environment with the upstream defaults.
     *
     * @param numEnvs the number of sub-environments
     */
    public CartPoleVectorEnv(int numEnvs) {
        this(numEnvs, 500, null, false);
    }

    /**
     * Convert an action element to a double.
     *
     * <p>★ Python parity ★ — upstream computes
     * {@code np.sign(action - 0.5)}, where the action may be an integer
     * (discrete) or a floating point value (continuous).  Both are
     * accepted here.</p>
     *
     * @param action the action value
     * @return the action as a double
     */
    private static double toDouble(Object action) {
        if (action instanceof Number) {
            return ((Number) action).doubleValue();
        }
        if (action instanceof double[]) {
            return ((double[]) action)[0];
        }
        if (action instanceof float[]) {
            return ((float[]) action)[0];
        }
        if (action instanceof int[]) {
            return ((int[]) action)[0];
        }
        if (action instanceof long[]) {
            return ((long[]) action)[0];
        }
        if (action instanceof Object[]) {
            Object first = ((Object[]) action)[0];
            if (first instanceof Number) {
                return ((Number) first).doubleValue();
            }
        }
        throw new IllegalArgumentException("Unsupported action type: "
                + (action == null ? "null" : action.getClass().getName()));
    }

    /**
     * Negate an array.
     *
     * @param a the source array
     * @return the negated array
     */
    private static float[] negate(float[] a) {        float[] out = new float[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = -a[i];
        }
        return out;
    }

    @Override
    public int getNumEnvs() {
        return numEnvs;
    }

    @Override
    public float[][] reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }
        ctx.resetSteps();

        // Python: `self.low, self.high = utils.maybe_parse_reset_bounds(options, -0.05, 0.05)`
        if (options != null) {
            Object optionLow = options.get("low");
            Object optionHigh = options.get("high");
            if (optionLow instanceof Number) {
                low = ((Number) optionLow).doubleValue();
            }
            if (optionHigh instanceof Number) {
                high = ((Number) optionHigh).doubleValue();
            }
        }

        // Python: `self.state = self.np_random.uniform(low=self.low, high=self.high, size=(4, self.num_envs))`
        // The upstream draw is a single call with a (4, num_envs) shape, so the
        // random numbers are consumed in C order — column by column.
        state = new double[4][numEnvs];
        for (int env = 0; env < numEnvs; env++) {
            double[] column = ctx.uniform(low, high, 4);
            for (int i = 0; i < 4; i++) {
                state[i][env] = column[i];
            }
        }

        java.util.Arrays.fill(steps, 0);
        java.util.Arrays.fill(prevDone, false);

        return transposeToFloat();
    }

    @Override
    public VectorStepResult<float[]> step(ActType[] actions) {
        if (actions == null || actions.length != numEnvs) {
            throw new IllegalArgumentException("Number of actions ("
                    + (actions == null ? "null" : actions.length)
                    + ") must match number of environments (" + numEnvs + ")");
        }

        double[] rewards = new double[numEnvs];
        boolean[] terminations = new boolean[numEnvs];
        boolean[] truncations = new boolean[numEnvs];

        for (int env = 0; env < numEnvs; env++) {
            double x = state[0][env];
            double xDot = state[1][env];
            double theta = state[2][env];
            double thetaDot = state[3][env];

            // Python: `force = np.sign(action - 0.5) * self.force_mag`
            double force = sign(toDouble(actions[env]) - 0.5) * FORCE_MAG;

            double cosTheta = Math.cos(theta);
            double sinTheta = Math.sin(theta);

            double temp = (force + POLE_MASS_LENGTH * thetaDot * thetaDot * sinTheta) / TOTAL_MASS;
            double thetaAcc = (GRAVITY * sinTheta - cosTheta * temp)
                    / (LENGTH * (4.0 / 3.0 - MASS_POLE * cosTheta * cosTheta / TOTAL_MASS));
            double xAcc = temp - POLE_MASS_LENGTH * thetaAcc * cosTheta / TOTAL_MASS;

            // ★ Python parity — the explicit (forward) Euler scheme.
            x += TAU * xDot;
            xDot += TAU * xAcc;
            theta += TAU * thetaDot;
            thetaDot += TAU * thetaAcc;

            state[0][env] = x;
            state[1][env] = xDot;
            state[2][env] = theta;
            state[3][env] = thetaDot;

            boolean terminated = x < -X_THRESHOLD || x > X_THRESHOLD
                    || theta < -THETA_THRESHOLD || theta > THETA_THRESHOLD;
            terminations[env] = terminated;

            steps[env]++;

            boolean truncated = maxEpisodeSteps > 0 && steps[env] >= maxEpisodeSteps;
            truncations[env] = truncated;

            rewards[env] = suttonBartoReward ? (terminated ? -1.0 : 0.0) : 1.0;
        }

        // ★ Python parity — the sub-environments that were done on the
        //   *previous* step are reset now, and their reward / flags are
        //   zeroed out.
        int prevDoneCount = 0;
        for (boolean d : prevDone) {
            if (d) {
                prevDoneCount++;
            }
        }
        if (prevDoneCount > 0) {
            double[] uniform = ctx.uniform(low, high, 4 * prevDoneCount);
            int k = 0;
            for (int env = 0; env < numEnvs; env++) {
                if (!prevDone[env]) {
                    continue;
                }
                for (int i = 0; i < 4; i++) {
                    state[i][env] = uniform[k++];
                }
                steps[env] = 0;
                rewards[env] = 0.0;
                terminations[env] = false;
                truncations[env] = false;
            }
        }

        for (int env = 0; env < numEnvs; env++) {
            prevDone[env] = terminations[env] || truncations[env];
        }

        Map<String, Object> infos = new LinkedHashMap<>();
        return new VectorStepResult<>(transposeToFloat(), rewards, terminations, truncations, infos);
    }

    /**
     * NumPy's {@code np.sign}.
     *
     * @param v the value
     * @return {@code -1}, {@code 0} or {@code 1}
     */
    private static double sign(double v) {
        if (v > 0) {
            return 1.0;
        }
        if (v < 0) {
            return -1.0;
        }
        return 0.0;
    }

    /**
     * Transpose the batched state into the observation layout.
     *
     * <p>Python: {@code self.state.T.astype(np.float32)} — the state matrix
     * has shape {@code (4, num_envs)}, and the observation has shape
     * {@code (num_envs, 4)}.</p>
     *
     * @return the observations
     */
    private float[][] transposeToFloat() {
        float[][] out = new float[numEnvs][4];
        for (int env = 0; env < numEnvs; env++) {
            for (int i = 0; i < 4; i++) {
                out[env][i] = (float) state[i][env];
            }
        }
        return out;
    }

    @Override
    public Object[] render() {
        if (renderMode == null) {
            return null;
        }
        if (!"rgb_array".equals(renderMode)) {
            return null;
        }
        if (renderers == null) {
            renderers = new org.bytedeco.pytorch.rl.gymnasium.render.CartPoleRenderer[numEnvs];
            for (int i = 0; i < numEnvs; i++) {
                renderers[i] = new org.bytedeco.pytorch.rl.gymnasium.render.CartPoleRenderer("rgb_array");
            }
        }
        Object[] frames = new Object[numEnvs];
        for (int env = 0; env < numEnvs; env++) {
            renderers[env].setState(new double[]{
                    state[0][env], state[1][env], state[2][env], state[3][env]});
            org.bytedeco.pytorch.rl.pygame.surface.Surface surf = renderers[env].render();
            frames[env] = org.bytedeco.pytorch.rl.gymnasium.render.GymRenderer.surfaceToRgbArray(surf);
        }
        return frames;
    }

    @Override
    public void close() {
        if (renderers != null) {
            for (org.bytedeco.pytorch.rl.gymnasium.render.CartPoleRenderer r : renderers) {
                if (r != null) {
                    r.close();
                }
            }
            renderers = null;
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
        Map<String, Object> metadata = new LinkedHashMap<>();
        metadata.put("render_modes", new String[]{"rgb_array"});
        metadata.put("render_fps", 50);
        metadata.put("autoreset_mode", AutoresetMode.NEXT_STEP.getValue());
        return metadata;
    }

    @Override
    public String getRenderMode() {
        return renderMode;
    }

    public long getElapsedSteps() {
        return ctx.elapsedSteps();
    }

    /**
     * The maximum number of steps before a sub-environment is truncated.
     *
     * @return the truncation limit
     */
    public int getMaxEpisodeSteps() {
        return maxEpisodeSteps;
    }

    /**
     * Whether the Sutton &amp; Barto reward function is used.
     *
     * @return {@code true} when the Sutton &amp; Barto reward is used
     */
    public boolean isSuttonBartoReward() {
        return suttonBartoReward;
    }

    /**
     * The screen width used by the renderer.
     *
     * @return the width
     */
    public int getScreenWidth() {
        return screenWidth;
    }

    /**
     * The screen height used by the renderer.
     *
     * @return the height
     */
    public int getScreenHeight() {
        return screenHeight;
    }

    @Override
    public int[] getRenderFrameSize() {
        return new int[]{screenWidth, screenHeight};
    }

    @Override
    public String toString() {
        return "<CartPoleVectorEnv(CartPole-v1, num_envs=" + numEnvs + ")>";
    }
}
