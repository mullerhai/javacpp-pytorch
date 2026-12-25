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
import org.bytedeco.pytorch.rl.gymnasium.utils.NumPyMath;

/**
 * Pendulum-v1 environment - classic continuous control problem.
 *
 * <p>
 * The pendulum starts in a random position and the goal is to swing it up
 * so it stays upright. The agent applies torque to the pendulum.
 *
 * <h2>Observation Space</h2>
 * Type: Box(3,)
 * <ul>
 *   <li>cos(theta): -1.0 to 1.0 (cosine of angle)</li>
 *   <li>sin(theta): -1.0 to 1.0 (sine of angle)</li>
 *   <li>theta_dot: -8.0 to 8.0 (angular velocity)</li>
 * </ul>
 *
 * <h2>Action Space</h2>
 * Type: Box(1,)
 * <ul>
 *   <li>Torque: -2.0 to 2.0</li>
 * </ul>
 *
 * <h2>Reward</h2>
 * The reward is based on the angle and velocity:
 * reward = -(theta^2 + 0.1*theta_dot^2 + 0.001*torque^2)
 *
 * <h2>Episode Termination</h2>
 * Episode is truncated after 200 steps.
 *
 * @see <a href="https://gymnasium.farama.org/environments/classic_control/pendulum/">Gymnasium Pendulum</a>
 */
public class PendulumEnv implements Env<float[], float[]> {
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


    // ★ V5 (Python parity): the constants below are taken verbatim from
    // `gymnasium/envs/classic_control/pendulum.py`:
    //
    //   self.max_speed = 8
    //   self.max_torque = 2.0
    //   self.dt = 0.05
    //   self.g = g          (g = 10.0 by default)
    //   self.m = 1.0
    //   self.l = 1.0
    private static final double MAX_VELOCITY = 8.0;   // self.max_speed
    private static final double MAX_TORQUE = 2.0;     // self.max_torque
    private static final double GRAVITY = 10.0;       // self.g
    private static final double MASS = 1.0;           // self.m
    private static final double LENGTH = 1.0;         // self.l
    private static final double DT = 0.05;            // self.dt

    // Python: `DEFAULT_X = np.pi`, `DEFAULT_Y = 1.0`
    private static final double DEFAULT_X = Math.PI;
    private static final double DEFAULT_Y = 1.0;

    private static final int DEFAULT_MAX_EPISODE_STEPS = 200;

    private double theta;
    private double thetaDot;

    // RNG — NumPy's PCG64 via `EnvContext`.
    private EnvContext ctx;
    private int stepsInEpisode;
    private int maxEpisodeSteps;

    private final Box observationSpace;
    private final Box actionSpace;
    private final EnvSpec<float[], float[]> spec;
    private String renderMode;

    /** The Pygame renderer used for the {@code "human"} / {@code "rgb_array"} modes. */
    private org.bytedeco.pytorch.rl.gymnasium.render.PendulumRenderer renderer;

    /** The last applied torque — Python's {@code self.last_u}. */
    private Double lastU;

    public PendulumEnv(Options options) {
        this(null, DEFAULT_MAX_EPISODE_STEPS, null);
    }

    public PendulumEnv(int maxEpisodeSteps) {
        this(null, maxEpisodeSteps, null);
    }

    public PendulumEnv(String renderMode, int maxEpisodeSteps, EnvSpec<float[], float[]> spec) {
        this.renderMode = renderMode;
        this.maxEpisodeSteps = maxEpisodeSteps > 0 ? maxEpisodeSteps : DEFAULT_MAX_EPISODE_STEPS;
        this.spec = spec;

        this.observationSpace = new Box(
            new float[]{-1.0f, -1.0f, -8.0f},
            new float[]{1.0f, 1.0f, 8.0f},
            new long[]{3}
        );

        this.actionSpace = new Box(
            new float[]{-2.0f},
            new float[]{2.0f},
            new long[]{1}
        );

        this.ctx = new EnvContext();
        this.stepsInEpisode = 0;

        reset(0, null);
    }

    @Override
    public StepResult<float[]> step(float[] action) {
        if (action == null || action.length == 0) {
            throw new IllegalArgumentException("Action cannot be null or empty");
        }

        // Python: `u = np.clip(u, -self.max_torque, self.max_torque)[0]`
        //
        // ★ V5 (Python parity): the action arrives as a **float32** array and
        // `np.clip` keeps it float32, so `u` is a float32 scalar.  Under
        // NumPy 2's NEP 50 rules, a Python float multiplied by a float32
        // array is computed in **float32** (weak scalar promotion).
        //
        // Two sub-expressions in `step()` therefore round to float32 before
        // being promoted back to float64:
        //
        //   0.001 * (u ** 2)                  → float32
        //   3.0 / (m * l**2) * u               → float32
        //
        // Everything else stays float64 (`self.state` is float64).
        float torque = (float) Math.max(-MAX_TORQUE, Math.min(MAX_TORQUE, action[0]));

        // Python:
        //   costs = angle_normalize(th) ** 2 + 0.1 * thdot**2 + 0.001 * (u**2)
        //
        // ★ Python parity ★ — the *grouping* of the middle term matters.
        //   Python evaluates `0.1 * thdot**2`, i.e. it first squares the
        //   angular velocity and only then multiplies by 0.1.  Writing it
        //   as `0.1 * thdot * thdot` (left-to-right) reassociates the
        //   product and rounds differently — by 1 ulp — which breaks the
        //   bit-exactness of the reward.
        double normalizedTheta = angleNormalize(theta);
        // float32 sub-expression: 0.001f * (torque * torque)
        float torqueCost = 0.001f * (torque * torque);
        // ★ Python parity ★ — `an ** 2` dispatches to libm's `pow`, which
        //   is not always identical to `an * an` (it can differ by 1 ulp).
        double costs = NumPyMath.square(normalizedTheta)
                + 0.1 * (thetaDot * thetaDot)
                + torqueCost;

        // Python:
        //   newthdot = thdot + (3 * g / (2 * l) * np.sin(th) + 3.0 / (m * l**2) * u) * dt
        //   newthdot = np.clip(newthdot, -self.max_speed, self.max_speed)
        //   newth = th + newthdot * dt
        //
        // The second summand is a float32 sub-expression (NEP 50 weak
        // promotion), the first is float64; their sum is float64.
        float torqueTerm = 3.0f * torque;
        double newThetaDot = thetaDot
                + (3 * GRAVITY / (2 * LENGTH) * NumPyMath.sin(theta)
                   + torqueTerm) * DT;
        newThetaDot = Math.max(-MAX_VELOCITY, Math.min(MAX_VELOCITY, newThetaDot));
        double newTheta = theta + newThetaDot * DT;

        this.theta = newTheta;
        this.thetaDot = newThetaDot;
        this.lastU = (double) torque;

        stepsInEpisode++;

        float[] observation = new float[]{
            (float) NumPyMath.cos(theta),
            (float) NumPyMath.sin(theta),
            (float) thetaDot
        };

        double reward = -costs;

        // Python always returns `terminated=False, truncated=False` here —
        // the time limit is handled by the `TimeLimit` wrapper.
        boolean terminated = false;
        boolean truncated = false;

        return StepResult.of(observation, reward, terminated, truncated);
    }

    @Override
    public ObsResult<float[]> reset(int seed, Options options) {
        if (seed >= 0) {
            this.ctx.seed(seed);
        }

        // Python: `high = np.array([DEFAULT_X, DEFAULT_Y])`, `low = -high`,
        //         `self.state = self.np_random.uniform(low=low, high=high)`
        //
        // The two elements have *different* bounds, so this must use the
        // array-valued `uniform(low, high)` overload.
        double[] u = ctx.uniform(
                new double[]{-DEFAULT_X, -DEFAULT_Y},
                new double[]{DEFAULT_X, DEFAULT_Y});
        this.theta = u[0];
        this.thetaDot = u[1];
        this.stepsInEpisode = 0;
        this.ctx.resetSteps();

        float[] observation = new float[]{
            (float) NumPyMath.cos(theta),
            (float) NumPyMath.sin(theta),
            (float) thetaDot
        };

        // ★ Python parity ★ — upstream returns a *fresh* `{}` on every
        // call.  A shared immutable `Map.of()` would be the same object
        // every time, which trips the passive checker's data-reuse
        // warning.  `ObsResult.of(obs)` allocates a new map.
        return ObsResult.of(observation);
    }

    /**
     * Python's {@code _get_obs()} — 1:1 port of
     * {@code gymnasium/envs/classic_control/pendulum.py::_get_obs}.
     *
     * <pre>{@code
     * def _get_obs(self):
     *     theta, thetadot = self.state
     *     return np.array([np.cos(theta), np.sin(theta), thetadot], dtype=np.float32)
     * }</pre>
     *
     * @return the 3-element float32 observation
     */
    public float[] getObs() {
        return new float[]{
                (float) NumPyMath.cos(theta),
                (float) NumPyMath.sin(theta),
                (float) thetaDot
        };
    }

    @Override
    public Box getObservationSpace() {
        return observationSpace;
    }

    @Override
    public Box getActionSpace() {
        return actionSpace;
    }

    @Override
    public Object render() {
        if (renderMode == null) {
            return null;
        }
        if ("human".equals(renderMode) || "rgb_array".equals(renderMode)) {
            if (renderer == null) {
                renderer = new org.bytedeco.pytorch.rl.gymnasium.render.PendulumRenderer(renderMode);
            }
            renderer.setState(new double[]{theta, thetaDot});
            renderer.setLastTorque(lastU);
            org.bytedeco.pytorch.rl.pygame.surface.Surface surf = renderer.render();
            if ("rgb_array".equals(renderMode)) {
                return org.bytedeco.pytorch.rl.gymnasium.render.GymRenderer.surfaceToRgbArray(surf);
            }
            return null;
        }
        return null;
    }

    @Override
    public Map<String, Object> getMetadata() {
        return Map.of("render_modes", new String[]{"human", "rgb_array"});
    }

    @Override
    public String getRenderMode() {
        return renderMode;
    }

    @Override
    public int[] getRenderFrameSize() {
        org.bytedeco.pytorch.rl.gymnasium.render.PendulumRenderer r = renderer;
        if (r == null) {
            r = new org.bytedeco.pytorch.rl.gymnasium.render.PendulumRenderer(renderMode);
        }
        return new int[]{r.getScreenWidth(), r.getScreenHeight()};
    }

    @Override
    public EnvSpec<float[], float[]> getSpec() {
        return spec;
    }

    /**
     * Python's {@code angle_normalize}: {@code ((x + pi) % (2*pi)) - pi}.
     *
     * <p>Java's {@code %} keeps the sign of the dividend, whereas Python's
     * {@code %} always returns a non-negative result for a positive divisor.
     * The {@code floorMod} call reproduces Python's semantics exactly.</p>
     */
    private static double angleNormalize(double x) {
        // Java's `%` keeps the dividend's sign; Python's `%` with a positive
        // divisor always yields a non-negative remainder.
        double r = (x + Math.PI) % (2 * Math.PI);
        if (r < 0) r += 2 * Math.PI;
        return r - Math.PI;
    }

    @Override
    public void close() {
    }
}
