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
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Acrobot environment — a two-link chain swung by an actuated joint.
 *
 * <p>
 * Ported 1:1 from {@code gymnasium/envs/classic_control/acrobot.py} (Gymnasium
 * 1.4.0).  Every constant, the fourth-order Runge–Kutta integrator, the angle
 * wrapping and the termination test follow the Python source line by line, so
 * a given seed reproduces the Python trajectory exactly.
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(6,)
 *
 * <ul>
 *   <li>0: cos(theta1)</li>
 *   <li>1: sin(theta1)</li>
 *   <li>2: cos(theta2)</li>
 *   <li>3: sin(theta2)</li>
 *   <li>4: angular velocity of theta1 (±4π)</li>
 *   <li>5: angular velocity of theta2 (±9π)</li>
 * </ul>
 *
 * <h2>Action Space</h2>
 *
 * Type: Discrete(3) — torque −1, 0 or +1 N·m on the actuated joint.
 *
 * <h2>Reward</h2>
 *
 * −1 for every step that does not reach the goal; 0 on the terminating step.
 * The reward threshold is −100.
 *
 * <h2>Episode Termination</h2>
 *
 * <ul>
 *   <li>Termination: {@code -cos(theta1) - cos(theta2 + theta1) > 1.0}</li>
 *   <li>Truncation: handled by the {@code TimeLimit} wrapper (500 steps)</li>
 * </ul>
 */
public class AcrobotEnv implements Env<float[], Integer> {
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


    // ── physical constants (Python: gymnasium/envs/classic_control/acrobot.py) ──
    private static final double DT = 0.2;              // integration timestep [s]
    private static final double LINK_LENGTH_1 = 1.0;    // [m]
    private static final double LINK_LENGTH_2 = 1.0;    // [m]
    private static final double LINK_MASS_1 = 1.0;      // [kg]
    private static final double LINK_MASS_2 = 1.0;      // [kg]
    private static final double LINK_COM_POS_1 = 0.5;   // [m]
    private static final double LINK_COM_POS_2 = 0.5;   // [m]
    private static final double LINK_MOI = 1.0;         // moments of inertia
    private static final double MAX_VEL_1 = 4 * Math.PI;
    private static final double MAX_VEL_2 = 9 * Math.PI;
    private static final double[] AVAIL_TORQUE = {-1.0, 0.0, +1.0};
    private static final double GRAVITY = 9.8;

    /** Default reset bounds. */
    private static final double RESET_LOW = -0.1;
    private static final double RESET_HIGH = 0.1;

    private static final int DEFAULT_MAX_EPISODE_STEPS = 500;

    // ── state ─────────────────────────────────────────────────────────────
    // theta1, theta2, dtheta1, dtheta2 — kept in double precision, exactly
    // like Python's `self.state` (a float64 array).
    private double theta1, theta2, dtheta1, dtheta2;

    /** Whether the "book" or "nips" equations are used. Python default: "book". */
    private boolean useNipsEquations = false;

    /** The PCG64 generator backing {@code self.np_random}. */
    private final EnvContext ctx;

    private final Box observationSpace;
    private final Discrete actionSpace;
    private final EnvSpec<Float, Integer> spec;
    private final String renderMode;

    /** The Pygame renderer used for the {@code "human"} / {@code "rgb_array"} modes. */
    private org.bytedeco.pytorch.rl.gymnasium.render.AcrobotRenderer renderer;
    private final int maxEpisodeSteps;

    /** Create an Acrobot environment with default settings. */
    public AcrobotEnv(Options options) {
        this(null, DEFAULT_MAX_EPISODE_STEPS, null);
    }

    /** Create an Acrobot environment with a custom step limit. */
    public AcrobotEnv(int maxEpisodeSteps) {
        this(null, maxEpisodeSteps, null);
    }

    /**
     * Create an Acrobot environment with full options.
     *
     * @param renderMode render mode (null, "human" or "rgb_array")
     * @param maxEpisodeSteps maximum steps per episode
     * @param spec the environment specification
     */
    public AcrobotEnv(String renderMode, int maxEpisodeSteps, EnvSpec<Float, Integer> spec) {
        this.renderMode = renderMode;
        this.maxEpisodeSteps = maxEpisodeSteps > 0 ? maxEpisodeSteps : DEFAULT_MAX_EPISODE_STEPS;
        this.spec = spec;
        this.ctx = new EnvContext();

        // Python: Box(-1, 1, (6,), float32) with the velocity bounds widened.
        double maxVel1 = MAX_VEL_1;
        double maxVel2 = MAX_VEL_2;
        this.observationSpace = new Box(
                new float[]{-1f, -1f, -1f, -1f, (float) -maxVel1, (float) -maxVel2},
                new float[]{1f, 1f, 1f, 1f, (float) maxVel1, (float) maxVel2},
                new long[]{6});
        this.actionSpace = new Discrete(3);
    }

    @Override
    public StepResult<float[]> step(Integer action) {
        if (action == null || action < 0 || action > 2) {
            throw new IllegalArgumentException("Invalid action: " + action + ". Must be 0, 1 or 2.");
        }
        double torque = AVAIL_TORQUE[action];

        // Augment the state with the torque, then integrate with RK4.
        double[] sAugmented = {theta1, theta2, dtheta1, dtheta2, torque};
        double[] ns = rk4(sAugmented, DT);

        ns[0] = wrap(ns[0], -Math.PI, Math.PI);
        ns[1] = wrap(ns[1], -Math.PI, Math.PI);
        ns[2] = bound(ns[2], -MAX_VEL_1, MAX_VEL_1);
        ns[3] = bound(ns[3], -MAX_VEL_2, MAX_VEL_2);

        theta1 = ns[0];
        theta2 = ns[1];
        dtheta1 = ns[2];
        dtheta2 = ns[3];

        boolean terminated = isTerminal();
        // Python: `reward = -1.0 if not terminated else 0.0`.
        double reward = terminated ? 0.0 : -1.0;

        return StepResult.of(getObservation(), reward, terminated, false);
    }

    @Override
    public ObsResult<float[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }

        // Python: `self.state = self.np_random.uniform(low=-0.1, high=0.1, size=(4,)).astype(np.float32)`
        //
        // The four values are drawn in a single call so that the underlying
        // PCG64 word consumption matches NumPy's exactly.
        //
        // ★ V5 (Python parity): the `.astype(np.float32)` matters!  Python
        // stores the reset state as **float32**, so the initial angles are
        // quantised to single precision before the first integration step.
        // The Java port kept them as float64 and therefore started from a
        // slightly different state (Δ ≈ 3.7e-09).
        double[] u = ctx.uniform(RESET_LOW, RESET_HIGH, 4);
        theta1 = (float) u[0];
        theta2 = (float) u[1];
        dtheta1 = (float) u[2];
        dtheta2 = (float) u[3];

        ctx.resetSteps();
        return ObsResult.of(getObservation());
    }

    /** The 6-dimensional observation. */
    private float[] getObservation() {
        return new float[]{
                (float) Math.cos(theta1),
                (float) Math.sin(theta1),
                (float) Math.cos(theta2),
                (float) Math.sin(theta2),
                (float) dtheta1,
                (float) dtheta2
        };
    }

    /**
     * Python's {@code _get_ob()} — 1:1 port of
     * {@code gymnasium/envs/classic_control/acrobot.py::_get_ob}.
     *
     * <pre>{@code
     * def _get_ob(self):
     *     s = self.state
     *     assert s is not None, "Call reset before using AcrobotEnv object."
     *     return np.array(
     *         [cos(s[0]), sin(s[0]), cos(s[1]), sin(s[1]), s[2], s[3]], dtype=np.float32
     *     )
     * }</pre>
     *
     * @return the 6-element float32 observation
     */
    public float[] getOb() {
        return new float[]{
                (float) Math.cos(theta1),
                (float) Math.sin(theta1),
                (float) Math.cos(theta2),
                (float) Math.sin(theta2),
                (float) dtheta1,
                (float) dtheta2
        };
    }

    /** Python's {@code _terminal()}. */
    private boolean isTerminal() {
        return -Math.cos(theta1) - Math.cos(theta2 + theta1) > 1.0;
    }

    // ── dynamics ──────────────────────────────────────────────────────────

    /** Python's {@code _dsdt()} — the derivative of the augmented state. */
    private double[] dsdt(double[] sAugmented) {
        double m1 = LINK_MASS_1;
        double m2 = LINK_MASS_2;
        double l1 = LINK_LENGTH_1;
        double lc1 = LINK_COM_POS_1;
        double lc2 = LINK_COM_POS_2;
        double i1 = LINK_MOI;
        double i2 = LINK_MOI;
        double g = GRAVITY;

        double a = sAugmented[4];
        double th1 = sAugmented[0];
        double th2 = sAugmented[1];
        double dth1 = sAugmented[2];
        double dth2 = sAugmented[3];

        double d1 = m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2 + 2 * l1 * lc2 * Math.cos(th2)) + i1 + i2;
        double d2 = m2 * (lc2 * lc2 + l1 * lc2 * Math.cos(th2)) + i2;
        double phi2 = m2 * lc2 * g * Math.cos(th1 + th2 - Math.PI / 2.0);
        double phi1 = -m2 * l1 * lc2 * dth2 * dth2 * Math.sin(th2)
                - 2 * m2 * l1 * lc2 * dth2 * dth1 * Math.sin(th2)
                + (m1 * lc1 + m2 * l1) * g * Math.cos(th1 - Math.PI / 2)
                + phi2;

        double ddtheta2;
        if (useNipsEquations) {
            ddtheta2 = (a + d2 / d1 * phi1 - phi2) / (m2 * lc2 * lc2 + i2 - d2 * d2 / d1);
        } else {
            ddtheta2 = (a + d2 / d1 * phi1 - m2 * l1 * lc2 * dth1 * dth1 * Math.sin(th2) - phi2)
                    / (m2 * lc2 * lc2 + i2 - d2 * d2 / d1);
        }
        double ddtheta1 = -(d2 * ddtheta2 + phi1) / d1;

        return new double[]{dth1, dth2, ddtheta1, ddtheta2, 0.0};
    }

    /**
     * Python's {@code rk4()} — a single fourth-order Runge–Kutta step.
     *
     * <p>Python integrates from {@code t = [0, dt]} and keeps the final row,
     * discarding the fifth (action) component.</p>
     *
     * @param y0 the augmented initial state (5 elements)
     * @param dt the timestep
     * @return the new state (4 elements)
     */
    private double[] rk4(double[] y0, double dt) {
        double dt2 = dt / 2.0;

        double[] k1 = dsdt(y0);
        double[] y2 = new double[5];
        for (int i = 0; i < 5; i++) y2[i] = y0[i] + dt2 * k1[i];
        double[] k2 = dsdt(y2);

        double[] y3 = new double[5];
        for (int i = 0; i < 5; i++) y3[i] = y0[i] + dt2 * k2[i];
        double[] k3 = dsdt(y3);

        double[] y4 = new double[5];
        for (int i = 0; i < 5; i++) y4[i] = y0[i] + dt * k3[i];
        double[] k4 = dsdt(y4);

        double[] out = new double[4];
        for (int i = 0; i < 4; i++) {
            out[i] = y0[i] + dt / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
        }
        return out;
    }

    /** Python's {@code wrap()} — wrap {@code x} into {@code [m, M]}. */
    private static double wrap(double x, double m, double max) {
        double diff = max - m;
        while (x > max) x -= diff;
        while (x < m) x += diff;
        return x;
    }

    /** Python's {@code bound()} — clamp {@code x} into {@code [m, M]}. */
    private static double bound(double x, double m, double max) {
        return Math.min(Math.max(x, m), max);
    }

    // ── Env interface ─────────────────────────────────────────────────────

    @Override
    public Object render() {
        if (renderMode == null) return null;
        if ("human".equals(renderMode) || "rgb_array".equals(renderMode)) {
            if (renderer == null) {
                renderer = new org.bytedeco.pytorch.rl.gymnasium.render.AcrobotRenderer(renderMode);
            }
            renderer.setState(new double[]{theta1, theta2, dtheta1, dtheta2});
            org.bytedeco.pytorch.rl.pygame.surface.Surface surf = renderer.render();
            if ("rgb_array".equals(renderMode)) {
                return org.bytedeco.pytorch.rl.gymnasium.render.GymRenderer.surfaceToRgbArray(surf);
            }
            return null;
        }
        if ("ansi".equals(renderMode)) {
            renderHuman();
        }
        return null;
    }

    /** A simple ASCII rendering of the acrobot. */
    private void renderHuman() {
        StringBuilder sb = new StringBuilder();
        int screenWidth = 60;
        int screenHeight = 20;

        // The two links, drawn from the base at the top-centre.
        double[] xs = new double[3];
        double[] ys = new double[3];
        double a1 = theta1 - Math.PI / 2;
        double a2 = a1 + theta2 - Math.PI / 2;
        xs[0] = screenWidth / 2.0;
        ys[0] = 2;
        xs[1] = xs[0] + LINK_LENGTH_1 * 8 * Math.cos(a1);
        ys[1] = ys[0] + LINK_LENGTH_1 * 8 * Math.sin(a1);
        xs[2] = xs[1] + LINK_LENGTH_2 * 8 * Math.cos(a2);
        ys[2] = ys[1] + LINK_LENGTH_2 * 8 * Math.sin(a2);

        char[][] grid = new char[screenHeight][screenWidth];
        for (char[] row : grid) java.util.Arrays.fill(row, ' ');
        // The target line.
        int targetY = (int) (2 + 2 * LINK_LENGTH_1 * 8 * Math.sin(-Math.PI / 2) + 4);
        for (int x = 0; x < screenWidth; x++) {
            if (targetY >= 0 && targetY < screenHeight) grid[targetY][x] = '-';
        }
        drawLine(grid, xs[0], ys[0], xs[1], ys[1]);
        drawLine(grid, xs[1], ys[1], xs[2], ys[2]);

        for (char[] row : grid) sb.append(row).append('\n');
        sb.append(String.format("theta1=%.4f theta2=%.4f dtheta1=%.4f dtheta2=%.4f%n",
                theta1, theta2, dtheta1, dtheta2));
        System.out.print(sb);
    }

    /** Draw a line into the character grid with Bresenham. */
    private static void drawLine(char[][] grid, double x0, double y0, double x1, double y1) {
        int ax = (int) Math.round(x0), ay = (int) Math.round(y0);
        int bx = (int) Math.round(x1), by = (int) Math.round(y1);
        int dx = Math.abs(bx - ax), dy = Math.abs(by - ay);
        int sx = ax < bx ? 1 : -1, sy = ay < by ? 1 : -1;
        int err = dx - dy;
        while (true) {
            if (ay >= 0 && ay < grid.length && ax >= 0 && ax < grid[0].length) {
                grid[ay][ax] = 'O';
            }
            if (ax == bx && ay == by) break;
            int e2 = 2 * err;
            if (e2 > -dy) { err -= dy; ax += sx; }
            if (e2 < dx) { err += dx; ay += sy; }
        }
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
    public Space<Integer> getActionSpace() {
        return actionSpace;
    }

    @Override
    public Map<String, Object> getMetadata() {
        return Map.of(
                "render_modes", new String[]{"human", "rgb_array"},
                "render_fps", 15
        );
    }

    @Override
    public String getRenderMode() {
        return renderMode;
    }

    @Override
    public int[] getRenderFrameSize() {
        org.bytedeco.pytorch.rl.gymnasium.render.AcrobotRenderer r = renderer;
        if (r == null) {
            r = new org.bytedeco.pytorch.rl.gymnasium.render.AcrobotRenderer(renderMode);
        }
        return new int[]{r.getScreenWidth(), r.getScreenHeight()};
    }

    @Override
    public EnvSpec<Float, Integer> getSpec() {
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
