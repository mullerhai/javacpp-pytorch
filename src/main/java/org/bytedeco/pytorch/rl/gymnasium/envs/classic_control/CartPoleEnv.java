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
 * CartPole environment - classic reinforcement learning benchmark.
 *
 * <p>
 * A pole is attached by an unactuated joint to a cart, which moves along a frictionless track.
 * The pendulum is placed upright on top of the cart and the goal is to balance it by applying
 * forces in the left and right direction on the cart.
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(4,)
 *
 * <ul>
 *   <li>Cart Position: -4.8 to 4.8</li>
 *   <li>Cart Velocity: -Inf to Inf</li>
 *   <li>Pole Angle: ~-0.418 rad (~-24°) to ~0.418 rad (~24°)</li>
 *   <li>Pole Angular Velocity: -Inf to Inf</li>
 * </ul>
 *
 * <h2>Action Space</h2>
 *
 * Type: Discrete(2)
 *
 * <ul>
 *   <li>0: Push cart to the left</li>
 *   <li>1: Push cart to the right</li>
 * </ul>
 *
 * <h2>Reward</h2>
 *
 * Reward is 1 for every step taken, including the termination step.
 *
 * <h2>Episode Termination</h2>
 *
 * <ul>
 *   <li>Pole angle > 15 degrees</li>
 *   <li>Cart position > 2.4</li>
 *   <li>Episode length > 500 (default max_steps)</li>
 * </ul>
 *
 * @see <a href="https:// gymnasium.farama.org/environments/classic_control/cart_pole/">Gymnasium CartPole</a>
 */
public class CartPoleEnv implements Env<float[], Integer> {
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
    // ★ V5 (Python parity): Python's `theta_threshold_radians = 12 * 2 * pi / 360`
    // (i.e. 12°), NOT the 15° that the older Java port used.
    private static final double THETA_THRESHOLD = 12.0 * 2.0 * Math.PI / 360.0;

    // Default max episode steps (can be overridden by spec)
    private static final int DEFAULT_MAX_EPISODE_STEPS = 500;

    // State variables.
    //
    // ★ V3 (Python parity): the state is kept in **double** precision.
    // Python's `self.state` is an `np.float64` array; the `float32` cast
    // only happens when the observation is *returned*.  Storing the state
    // as `float` in Java made the integration diverge from Python within a
    // handful of steps (the chaos of the inverted pendulum amplifies the
    // rounding error exponentially).
    private double x;           // cart position
    private double xDot;        // cart velocity
    private double theta;       // pole angle in radians
    private double thetaDot;    // pole angular velocity

    // RNG
    //
    // ★ V4 (Python parity): the randomness now comes from
    //   `NPRandomGen` — NumPy's PCG64 — via `EnvContext`, instead of
    //   `java.util.Random`.  The two generators produce completely
    //   different streams for the same seed, so with `java.util.Random`
    //   the Java port could never match Python's initial state and no
    //   observation ever lined up.
    private EnvContext ctx;

    // Episode tracking
    private int stepsInEpisode;
    private int maxEpisodeSteps;

    /**
     * Whether the episode has already terminated at least once.
     *
     * <p>★ V3 (Python parity): mirrors Python's
     * {@code self.steps_beyond_terminated} — it is {@code None} until the
     * pole falls, and distinguishes "the pole just fell" (reward 1.0) from
     * "the caller kept stepping past termination" (reward 0.0).</p>
     */
    private boolean terminatedOnce = false;

    // Spaces
    private final Box observationSpace;
    private final Discrete actionSpace;

    // Spec
    private final EnvSpec<Float, Integer> spec;

    // Render mode
    private String renderMode;

    /** The Pygame renderer used for the {@code "human"} / {@code "rgb_array"} modes. */
    private org.bytedeco.pytorch.rl.gymnasium.render.CartPoleRenderer renderer;

    /**
     * Create a CartPole environment with default settings.
     *
     * @param options Options (can be null)
     */
    public CartPoleEnv(Options options) {
        this(null, DEFAULT_MAX_EPISODE_STEPS, null);
    }

    /**
     * Create a CartPole environment with custom max steps.
     *
     * @param maxEpisodeSteps Maximum steps per episode
     */
    public CartPoleEnv(int maxEpisodeSteps) {
        this(null, maxEpisodeSteps, null);
    }

    /**
     * Create a CartPole environment with full options.
     *
     * @param renderMode Render mode (null, "human", or "ansi")
     * @param maxEpisodeSteps Maximum steps per episode
     * @param spec Environment specification
     */
    public CartPoleEnv(String renderMode, int maxEpisodeSteps, EnvSpec<Float, Integer> spec) {
        this.renderMode = renderMode;
        this.maxEpisodeSteps = maxEpisodeSteps > 0 ? maxEpisodeSteps : DEFAULT_MAX_EPISODE_STEPS;
        this.spec = spec;

        // Define observation space: [x, x_dot, theta, theta_dot]
        // ★ Python parity ★ — upstream uses `np.inf` for the velocity
        // dimensions (the state space is unbounded there); a finite stand-in
        // would make the space claim to be bounded.
        this.observationSpace = new Box(
            new float[]{-4.8f, Float.NEGATIVE_INFINITY, -0.418f, Float.NEGATIVE_INFINITY},
            new float[]{4.8f, Float.POSITIVE_INFINITY, 0.418f, Float.POSITIVE_INFINITY},
            new long[]{4}
        );

        // Define action space: 0=left, 1=right
        this.actionSpace = new Discrete(2);

        // Initialize RNG — Python's `np_random` (PCG64), unseeded until the
        // first `reset(seed=...)`.
        this.ctx = new EnvContext();
        this.stepsInEpisode = 0;

        // Initialize state
        reset(0, null);
    }

    @Override
    public StepResult<float[]> step(Integer action) {
        if (action == null || (action != 0 && action != 1)) {
            throw new IllegalArgumentException("Invalid action: " + action + ". Must be 0 or 1.");
        }

        // Apply action (0 = left, 1 = right)
        double force = action == 1 ? FORCE_MAG : -FORCE_MAG;

        // Physics simulation.
        double cosTheta = Math.cos(theta);
        double sinTheta = Math.sin(theta);

        // Derive equation from the original CartPole dynamics
        double temp = (force + POLE_MASS_LENGTH * thetaDot * thetaDot * sinTheta) / TOTAL_MASS;
        double thetaAcc = (GRAVITY * sinTheta - cosTheta * temp)
            / (LENGTH * (4.0/3.0 - MASS_POLE * cosTheta * cosTheta / TOTAL_MASS));
        double xAcc = temp - POLE_MASS_LENGTH * thetaAcc * cosTheta / TOTAL_MASS;

        // ★ V5 (Python parity): Python's `kinematics_integrator` defaults to
        // **"euler"**, which is the *explicit* (forward) Euler scheme:
        //
        //   x          += tau * x_dot        ← OLD velocity
        //   x_dot      += tau * x_acc
        //   theta      += tau * theta_dot   ← OLD angular velocity
        //   theta_dot  += tau * theta_acc
        //
        // The previous Java port used the *semi-implicit* (symplectic) Euler
        // variant, which is a different dynamical system — the two diverge
        // visibly within a handful of steps.
        x += TAU * xDot;
        xDot += TAU * xAcc;
        theta += TAU * thetaDot;
        thetaDot += TAU * thetaAcc;

        // Increment step counter
        stepsInEpisode++;

        // Check termination conditions
        boolean terminated = isTerminated();
        // ★ V3 (Python parity): Python's `CartPoleEnv.step()` always returns
        // `truncated=False` — the time limit is handled by the `TimeLimit`
        // wrapper installed by `gym.make()`.  The Java port folded the time
        // limit into the environment itself, which changes the `truncated`
        // flag observed by the agent.
        boolean truncated = false;

        // ★ V3 (Python parity): the reward is **1.0 for every step**,
        // including the step on which the pole falls:
        //
        //   if not terminated:            reward = 1.0
        //   elif steps_beyond_terminated is None:  reward = 1.0   ← pole just fell
        //   else:                         reward = 0.0   ← stepped past termination
        //
        // The previous Java code returned `0.0` on the terminating step,
        // which is the *Sutton & Barto* variant, not the default.
        double reward;
        if (!terminated) {
            reward = 1.0;
        } else if (!terminatedOnce) {
            terminatedOnce = true;
            reward = 1.0;
        } else {
            reward = 0.0;
        }

        // Return observation (cast to float32 like Python does)
        float[] observation = new float[]{(float) x, (float) xDot, (float) theta, (float) thetaDot};

        return StepResult.of(observation, reward, terminated, truncated);
    }

    /**
     * Check if the episode should terminate based on physics.
     */
    private boolean isTerminated() {
        return Math.abs(x) > X_THRESHOLD
            || Math.abs(theta) > THETA_THRESHOLD;
    }

    @Override
    public ObsResult<float[]> reset(int seed, Options options) {
        // ★ V4 (Python parity): Python's `CartPoleEnv.reset()` does
        //
        //     self.state = self.np_random.uniform(low=-0.05, high=0.05, size=(4,))
        //     self.state[:2] -= self.state[2:]   # (v4 only; removed in v1)
        //     return np.array(self.state, dtype=np.float32), {}
        //
        // The seed (when >= 0) re-seeds `np_random` with the *same* stream
        // NumPy would produce, and the four values are drawn **in one call**
        // so that the underlying word consumption matches.
        if (seed >= 0) {
            ctx.seed(seed);
        }

        double[] u = ctx.uniform(-0.05, 0.05, 4);
        x = u[0];
        xDot = u[1];
        theta = u[2];
        thetaDot = u[3];

        // Reset episode counter
        stepsInEpisode = 0;
        terminatedOnce = false;
        ctx.resetSteps();

        float[] observation = new float[]{(float) x, (float) xDot, (float) theta, (float) thetaDot};
        return ObsResult.of(observation);
    }

    @Override
    public Object render() {
        if (renderMode == null) {
            return null;
        }

        if ("human".equals(renderMode) || "rgb_array".equals(renderMode)) {
            if (renderer == null) {
                renderer = new org.bytedeco.pytorch.rl.gymnasium.render.CartPoleRenderer(renderMode);
            }
            renderer.setState(new double[]{x, xDot, theta, thetaDot});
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

    /**
     * Render to stdout for human viewing.
     */
    private void renderHuman() {
        StringBuilder sb = new StringBuilder();

        // Calculate cart position on screen (screen_width = 80)
        int screenWidth = 80;
        int cartScreenPos = (int) ((x + X_THRESHOLD) / (2 * X_THRESHOLD) * (screenWidth - 1));
        cartScreenPos = Math.max(0, Math.min(screenWidth - 1, cartScreenPos));

        // Build the screen
        for (int i = 0; i < screenWidth; i++) {
            if (i == cartScreenPos) {
                sb.append("O");
            } else {
                sb.append("-");
            }
        }
        sb.append("\n");

        // Pole visualization (simplified)
        int poleLen = 20;
        double poleAngle = theta + Math.PI / 2;
        int poleTopX = cartScreenPos + (int) (Math.cos(poleAngle) * poleLen);
        int poleTopY = screenWidth / 2 - (int) (Math.sin(poleAngle) * poleLen);

        // Draw track
        for (int y = 0; y < 3; y++) {
            for (int x = 0; x < screenWidth; x++) {
                boolean isCart = x == cartScreenPos;
                boolean isPole = Math.abs(x - poleTopX) < 2 && y == 1;

                if (isPole) {
                    sb.append("|");
                } else if (isCart && y == 1) {
                    sb.append("O");
                } else if (y == 2) {
                    sb.append("=");
                } else {
                    sb.append(" ");
                }
            }
            sb.append("\n");
        }

        // Print state info
        sb.append(String.format("x=%.2f, x_dot=%.2f, theta=%.2f, theta_dot=%.2f, steps=%d%n",
            x, xDot, theta, thetaDot, stepsInEpisode));

        System.out.print(sb.toString());
    }

    /**
     * Render as ANSI text.
     */
    private String renderAnsi() {
        StringBuilder sb = new StringBuilder();

        // Calculate positions
        int screenWidth = 24;
        int cartScreenPos = (int) ((x + X_THRESHOLD) / (2 * X_THRESHOLD) * (screenWidth - 1));
        cartScreenPos = Math.max(0, Math.min(screenWidth - 1, cartScreenPos));

        // Track
        sb.append(" ".repeat(Math.max(0, cartScreenPos)));
        sb.append("o");
        if (cartScreenPos < screenWidth - 1) {
            sb.append("-".repeat(screenWidth - cartScreenPos - 2));
            sb.append("|\n");
        } else {
            sb.append("\n");
        }

        // Pole
        int poleLen = 15;
        double poleAngle = theta + Math.PI / 2;
        int poleEndX = (int) (Math.cos(poleAngle) * poleLen);
        int poleEndY = (int) (Math.sin(poleAngle) * poleLen);

        sb.append(String.format("x=%.4f, theta=%.4f, steps=%d%n", x, theta, stepsInEpisode));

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
    public Space<Integer> getActionSpace() {
        return actionSpace;
    }

    @Override
    public Map<String, Object> getMetadata() {
        return Map.of(
            "render_modes", new String[]{"human", "ansi"},
            "render_fps", 50
        );
    }

    @Override
    public String getRenderMode() {
        return renderMode;
    }

    @Override
    public int[] getRenderFrameSize() {
        org.bytedeco.pytorch.rl.gymnasium.render.CartPoleRenderer r = renderer;
        if (r == null) {
            r = new org.bytedeco.pytorch.rl.gymnasium.render.CartPoleRenderer(renderMode);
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
        return stepsInEpisode;
    }
}
