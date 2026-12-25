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

import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvContext;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.utils.NumPyMath;

/**
 * Continuous Mountain Car — a car that must build up momentum to reach a goal.
 *
 * <p>
 * Ported 1:1 from
 * {@code gymnasium/envs/classic_control/continuous_mountain_car.py}
 * (Gymnasium 1.4.0).
 *
 * <h2>Transition Dynamics</h2>
 *
 * <pre>{@code
 *   velocity_{t+1} = velocity_t + force * power - 0.0025 * cos(3 * position_t)
 *   position_{t+1} = position_t + velocity_{t+1}
 * }</pre>
 *
 * <p>where {@code force} is the action clipped to {@code [-1, 1]} and
 * {@code power = 0.0015}.  Collisions at either end are inelastic (velocity
 * set to 0).  Position is clipped to {@code [-1.2, 0.6]}, velocity to
 * {@code [-0.07, 0.07]}.</p>
 *
 * <h2>Reward</h2>
 *
 * {@code -0.1 * action²} every step, plus {@code +100} on the terminating step.
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(2,) — {@code [position, velocity]}, float32.
 */
public class ContinuousMountainCarEnv implements Env<float[], float[]> {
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
     * <p>★ Java note ★ — Java forbids an interface from providing a default
     * {@code toString()}, so the shared implementation lives in
     * {@link Env#envToString()} and this method delegates to it.</p>
     *
     * @return a string identifying the environment
     */
    @Override
    public String toString() {
        return envToString();
    }


    // ── constants (Python: continuous_mountain_car.py) ───────────────────
    private static final double MIN_ACTION = -1.0;
    private static final double MAX_ACTION = 1.0;
    private static final double MIN_POSITION = -1.2;
    private static final double MAX_POSITION = 0.6;
    private static final double MAX_SPEED = 0.07;
    private static final double GOAL_POSITION = 0.45;
    private static final double POWER = 0.0015;

    private static final int DEFAULT_MAX_EPISODE_STEPS = 999;

    /**
     * The car's position.
     *
     * <p>★ Python parity ★ — Python stores the state in an array whose
     * dtype changes during the episode: float64 right after {@code reset()}
     * and float32 from the first {@code step()} on.  The field therefore
     * holds a {@code double} that carries the <em>exact</em> value of the
     * current dtype — a float32 value is exactly representable as a
     * double, so no precision is lost by keeping the wider type.</p>
     */
    private double position;

    /**
     * The car's velocity.
     *
     * <p>★ Python parity ★ — see {@link #position}.</p>
     */
    private double velocity;

    /**
     * Whether {@code self.state} is currently a float32 array.
     *
     * <p>★ Python parity ★ — {@code reset()} installs a float64 array and
     * the first {@code step()} replaces it with a float32 one; see
     * {@link #step(float[])} for the full dtype story.</p>
     */
    private boolean stateIsFloat32 = false;

    /** The goal velocity threshold (Python's {@code goal_velocity}, default 0). */
    private double goalVelocity = 0.0;

    private final EnvContext ctx;
    private final Box observationSpace;
    private final Box actionSpace;
    private final EnvSpec<Float, Float> spec;
    private final String renderMode;
    private final int maxEpisodeSteps;

    /** The Pygame renderer used for the {@code "human"} / {@code "rgb_array"} modes. */
    private org.bytedeco.pytorch.rl.gymnasium.render.ContinuousMountainCarRenderer renderer;

    public ContinuousMountainCarEnv(Options options) {
        this(null, DEFAULT_MAX_EPISODE_STEPS, null);
    }

    public ContinuousMountainCarEnv(int maxEpisodeSteps) {
        this(null, maxEpisodeSteps, null);
    }

    /**
     * Create a Continuous Mountain Car environment.
     *
     * @param renderMode render mode (may be null)
     * @param maxEpisodeSteps maximum steps per episode
     * @param spec the environment specification
     */
    public ContinuousMountainCarEnv(String renderMode, int maxEpisodeSteps, EnvSpec<Float, Float> spec) {
        this.renderMode = renderMode;
        this.maxEpisodeSteps = maxEpisodeSteps > 0 ? maxEpisodeSteps : DEFAULT_MAX_EPISODE_STEPS;
        this.spec = spec;
        this.ctx = new EnvContext();

        this.observationSpace = new Box(
                new float[]{(float) MIN_POSITION, (float) -MAX_SPEED},
                new float[]{(float) MAX_POSITION, (float) MAX_SPEED},
                new long[]{2});
        this.actionSpace = new Box(
                new float[]{(float) MIN_ACTION},
                new float[]{(float) MAX_ACTION},
                new long[]{1});
    }

    @Override
    public StepResult<float[]> step(float[] action) {
        if (action == null || action.length < 1) {
            throw new IllegalArgumentException("Invalid action: expected a 1-element array.");
        }

        // ★ Python parity ★ — upstream `continuous_mountain_car.py`:
        //
        //   force = min(max(action[0], self.min_action), self.max_action)
        //   velocity += force * self.power - 0.0025 * math.cos(3 * position)
        //   ...
        //   self.state = np.array([position, velocity], dtype=np.float32)
        //
        // The dtype of the state changes over the life of an episode:
        //
        //   * after `reset()` the state is a **float64** array, because
        //     `np.array([self.np_random.uniform(...), 0])` holds Python
        //     floats;
        //   * from the first `step()` on it is a **float32** array.
        //
        // Under NumPy 2's NEP 50 rules the arithmetic therefore differs
        // between the first step and every later one:
        //
        //   * `force * self.power` — `force` is `np.float32` (the action
        //     is float32) and `power` is a Python float, so the product
        //     is computed in float32;
        //   * `0.0025 * math.cos(3 * position)` — `math.cos` returns a
        //     Python float, so this term is computed in float64 (and the
        //     argument `3 * position` is float64 too on the first step,
        //     float32 afterwards);
        //   * the subtraction demotes the float64 term to float32, and the
        //     accumulation into `velocity` follows the state's dtype.
        float force = (float) Math.min(Math.max(action[0], MIN_ACTION), MAX_ACTION);
        float power = (float) POWER;

        // `3 * position`: float64 on the first step, float32 afterwards.
        double cosArgument = stateIsFloat32
                ? (double) (3.0f * (float) position)
                : 3.0 * position;
        double cosTerm = 0.0025 * NumPyMath.cos(cosArgument);

        // `force * power` is float32, the subtraction demotes `cosTerm`.
        float delta = force * power - (float) cosTerm;

        if (stateIsFloat32) {
            float p = (float) position;
            float v = (float) velocity;
            v += delta;
            if (v > (float) MAX_SPEED) v = (float) MAX_SPEED;
            if (v < (float) -MAX_SPEED) v = (float) -MAX_SPEED;
            p += v;
            if (p > (float) MAX_POSITION) p = (float) MAX_POSITION;
            if (p < (float) MIN_POSITION) p = (float) MIN_POSITION;
            if (p == (float) MIN_POSITION && v < 0) v = 0;
            position = p;
            velocity = v;
        } else {
            // The state is still a float64 array (first step of an episode).
            double v = velocity + (double) delta;
            if (v > MAX_SPEED) v = MAX_SPEED;
            if (v < -MAX_SPEED) v = -MAX_SPEED;
            double p = position + v;
            if (p > MAX_POSITION) p = MAX_POSITION;
            if (p < MIN_POSITION) p = MIN_POSITION;
            if (p == MIN_POSITION && v < 0) v = 0.0;
            position = p;
            velocity = v;
        }

        // The state becomes a float32 array from here on.
        stateIsFloat32 = true;

        boolean terminated = position >= GOAL_POSITION
                && velocity >= goalVelocity;

        // Python: `reward = 100.0 if terminated else 0` then
        //         `reward -= math.pow(action[0], 2) * 0.1`.
        //
        // `math.pow(action[0], 2)` receives the float32 action, which is
        // widened to a Python float; `math.pow` is libm's `pow`.
        double reward = terminated ? 100.0 : 0.0;
        reward -= NumPyMath.pow((double) action[0], 2.0) * 0.1;

        return StepResult.of(new float[]{(float) position, (float) velocity}, reward, terminated, false);
    }

    @Override
    public ObsResult<float[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }

        // Python: `self.state = np.array([self.np_random.uniform(low=-0.6, high=-0.4), 0])`.
        //
        // The initial state is a *float64* array (the `uniform` draw is a
        // Python float), and only the returned observation is cast to
        // float32.  From the very first `step()` on, `self.state` becomes
        // a float32 array.
        position = ctx.uniform(-0.6, -0.4);
        velocity = 0.0;
        stateIsFloat32 = false;

        ctx.resetSteps();
        return ObsResult.of(new float[]{(float) position, (float) velocity});
    }

    /**
     * Python's {@code _height(xs)} — the terrain profile of the mountain.
     *
     * <pre>{@code
     * def _height(self, xs):
     *     return np.sin(3 * xs) * 0.45 + 0.55
     * }</pre>
     *
     * @param xs the horizontal coordinates
     * @return the terrain height at each x
     */
    public double[] height(double[] xs) {
        double[] ys = new double[xs.length];
        for (int i = 0; i < xs.length; i++) {
            ys[i] = Math.sin(3 * xs[i]) * 0.45 + 0.55;
        }
        return ys;
    }

    @Override
    public Object render() {
        if (renderMode == null) return null;

        // ★ Python's continuous_mountain_car.py render() is a verbatim copy of
        // the discrete one — the picture is identical, only the action space
        // differs.  So we reuse the discrete renderer.
        if ("human".equals(renderMode) || "rgb_array".equals(renderMode)) {
            if (renderer == null) {
                renderer = new org.bytedeco.pytorch.rl.gymnasium.render.ContinuousMountainCarRenderer(renderMode);
            }
            renderer.setState(new double[]{position, velocity});
            org.bytedeco.pytorch.rl.pygame.surface.Surface surf = renderer.render();
            if ("rgb_array".equals(renderMode)) {
                return org.bytedeco.pytorch.rl.gymnasium.render.GymRenderer.surfaceToRgbArray(surf);
            }
            return null;
        }

        if ("ansi".equals(renderMode)) {
            return renderAnsi();
        }

        return null;
    }

    /** A simple ANSI rendering of the mountain and the car. */
    private String renderAnsi() {
        StringBuilder sb = new StringBuilder();
        int screenWidth = 60;
        int screenHeight = 16;
        char[][] grid = new char[screenHeight][screenWidth];
        for (char[] row : grid) java.util.Arrays.fill(row, ' ');

        // The mountain profile.
        for (int x = 0; x < screenWidth; x++) {
            double xs = MIN_POSITION + (MAX_POSITION - MIN_POSITION) * x / (screenWidth - 1.0);
            double h = Math.sin(3 * xs) * 0.45 + 0.55;
            int y = (int) ((1 - h) * (screenHeight - 2));
            if (y >= 0 && y < screenHeight) grid[y][x] = '#';
        }
        // The car.
        int carX = (int) ((position - MIN_POSITION) / (MAX_POSITION - MIN_POSITION) * (screenWidth - 1));
        int carY = (int) ((1 - (Math.sin(3 * position) * 0.45 + 0.55)) * (screenHeight - 2)) - 1;
        if (carX >= 0 && carX < screenWidth && carY >= 0 && carY < screenHeight) {
            grid[carY][carX] = 'A';
        }
        for (char[] row : grid) sb.append(row).append('\n');
        sb.append(String.format("position=%.4f velocity=%.4f%n", position, velocity));
        return sb.toString();
    }

    @Override
    public void close() {
        // Nothing to clean up
    }

    @Override
    public Space<float[]> getObservationSpace() {
        return observationSpace;
    }

    @Override
    public Space<float[]> getActionSpace() {
        return actionSpace;
    }

    @Override
    public Map<String, Object> getMetadata() {
        return Map.of(
                "render_modes", new String[]{"human", "rgb_array"},
                "render_fps", 30
        );
    }

    @Override
    public String getRenderMode() {
        return renderMode;
    }

    @Override
    public int[] getRenderFrameSize() {
        org.bytedeco.pytorch.rl.gymnasium.render.ContinuousMountainCarRenderer r = renderer;
        if (r == null) {
            r = new org.bytedeco.pytorch.rl.gymnasium.render.ContinuousMountainCarRenderer(renderMode);
        }
        return new int[]{r.getScreenWidth(), r.getScreenHeight()};
    }

    @Override
    public EnvSpec<Float, Float> getSpec() {
        return spec;
    }

    @Override
    public int getNumEnvs() {
        return 1;
    }

    @Override
    public long getElapsedSteps() {
        return ctx.elapsedSteps();
    }
}
