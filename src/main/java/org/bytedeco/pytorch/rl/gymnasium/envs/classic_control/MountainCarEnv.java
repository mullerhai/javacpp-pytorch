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
 * MountainCar environment - classic reinforcement learning benchmark.
 *
 * <p>
 * A car is on a one-dimensional track, positioned between two "mountains".
 * The goal is to drive up the mountain on the right to reach the flag.
 * The car cannot simply drive up the steep slope due to limited engine power.
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(2,)
 *
 * <ul>
 *   <li>Position: -1.2 to 0.6</li>
 *   <li>Velocity: -0.07 to 0.07</li>
 * </ul>
 *
 * <h2>Action Space</h2>
 *
 * Type: Discrete(3)
 *
 * <ul>
 *   <li>0: Accelerate left</li>
 *   <li>1: No acceleration</li>
 *   <li>2: Accelerate right</li>
 * </ul>
 *
 * <h2>Reward</h2>
 *
 * Reward is -1 for each step until the goal is reached.
 *
 * <h2>Episode Termination</h2>
 *
 * <ul>
 *   <li>Position > 0.5 (goal reached)</li>
 *   <li>Episode length > 200 (default max_steps)</li>
 * </ul>
 *
 * @see <a href="https://gymnasium.farama.org/environments/classic_control/mountain_car/">Gymnasium MountainCar</a>
 */
public class MountainCarEnv implements Env<float[], Integer> {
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


    // Position and velocity bounds
    private static final double POSITION_MIN = -1.2;
    private static final double POSITION_MAX = 0.6;
    private static final double VELOCITY_MIN = -0.07;
    private static final double VELOCITY_MAX = 0.07;

    // Physics constants
    private static final double FORCE = 0.001;
    private static final double GRAVITY = 0.0025;

    // Goal position (Python: `self.goal_position = 0.5`)
    private static final double GOAL_POSITION = 0.5;
    // Python: `self.goal_velocity = 0.0`
    private static final double GOAL_VELOCITY = 0.0;

    // Default max episode steps
    private static final int DEFAULT_MAX_EPISODE_STEPS = 200;

    // State variables
    private double position;
    private double velocity;

    // RNG
    //
    // ★ V5 (Python parity): NumPy's PCG64 via `EnvContext` — `java.util.Random`
    // produces an entirely different stream and could never match.
    private EnvContext ctx;

    // Episode tracking
    private int stepsInEpisode;
    private int maxEpisodeSteps;

    // Spaces
    private final Box observationSpace;
    private final Discrete actionSpace;

    // Spec
    private final EnvSpec<Float, Integer> spec;

    // Render mode
    private String renderMode;

    /** The Pygame renderer used for the {@code "human"} / {@code "rgb_array"} modes. */
    private org.bytedeco.pytorch.rl.gymnasium.render.MountainCarRenderer renderer;

    /**
     * Create a MountainCar environment with default settings.
     */
    public MountainCarEnv(Options options) {
        this(null, DEFAULT_MAX_EPISODE_STEPS, null);
    }

    /**
     * Create a MountainCar environment with custom max steps.
     */
    public MountainCarEnv(int maxEpisodeSteps) {
        this(null, maxEpisodeSteps, null);
    }

    /**
     * Create a MountainCar environment with full options.
     */
    public MountainCarEnv(String renderMode, int maxEpisodeSteps, EnvSpec<Float, Integer> spec) {
        this.renderMode = renderMode;
        this.maxEpisodeSteps = maxEpisodeSteps > 0 ? maxEpisodeSteps : DEFAULT_MAX_EPISODE_STEPS;
        this.spec = spec;

        // Define observation space: [position, velocity]
        this.observationSpace = new Box(
            new float[]{(float) POSITION_MIN, (float) VELOCITY_MIN},
            new float[]{(float) POSITION_MAX, (float) VELOCITY_MAX},
            new long[]{2}
        );

        // Define action space: 0=left, 1=nothing, 2=right
        this.actionSpace = new Discrete(3);

        // Initialize RNG — Python's `np_random` (PCG64).
        this.ctx = new EnvContext();
        this.stepsInEpisode = 0;

        // Initialize state
        reset(0, null);
    }

    @Override
    public StepResult<float[]> step(Integer action) {
        if (action == null || action < 0 || action > 2) {
            throw new IllegalArgumentException("Invalid action: " + action + ". Must be 0, 1, or 2.");
        }

        // ★ V5 (Python parity): Python's transition is
        //
        //   velocity += (action - 1) * force + cos(3 * position) * (-gravity)
        //
        // NOTE the two differences from the previous Java port:
        //   1. the gravity term is `cos(3 * position)`, NOT `sin(position)`;
        //   2. the force is applied *multiplicatively* with the cosine
        //      (`(action - 1) * force`), not added as a bare constant.
        velocity += (action - 1) * FORCE + Math.cos(3 * position) * (-GRAVITY);
        velocity = Math.max(VELOCITY_MIN, Math.min(VELOCITY_MAX, velocity)); // np.clip
        position += velocity;
        position = Math.max(POSITION_MIN, Math.min(POSITION_MAX, position)); // np.clip
        if (position == POSITION_MIN && velocity < 0) {
            velocity = 0;
        }

        // Increment step counter
        stepsInEpisode++;

        // Python: `terminated = position >= goal_position and velocity >= goal_velocity`
        boolean terminated = position >= GOAL_POSITION && velocity >= GOAL_VELOCITY;
        // The time limit is handled by the `TimeLimit` wrapper, not the env.
        boolean truncated = false;

        // Python: `reward = -1.0` — always, including the terminating step.
        double reward = -1.0;

        // Return observation
        float[] observation = new float[]{(float) position, (float) velocity};

        return StepResult.of(observation, reward, terminated, truncated);
    }

    @Override
    public ObsResult<float[]> reset(int seed, Options options) {
        // Seed the PCG64 stream if seed >= 0
        if (seed >= 0) {
            ctx.seed(seed);
        }

        // Python: `self.state = np.array([self.np_random.uniform(low=-0.6, high=-0.4), 0])`
        position = ctx.uniform(-0.6, -0.4);
        velocity = 0.0;

        // Reset episode counter
        stepsInEpisode = 0;
        ctx.resetSteps();

        float[] observation = new float[]{(float) position, (float) velocity};
        return ObsResult.of(observation);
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

    /**
     * Python's {@code get_keys_to_action()} — the keyboard mapping used by
     * the {@code human} render mode.
     *
     * <pre>{@code
     * def get_keys_to_action(self):
     *     # Control with left and right arrow keys.
     *     return {(): 1, (276,): 0, (275,): 2, (275, 276): 1}
     * }</pre>
     *
     * @return a map from a key-combination to the discrete action
     */
    public Map<int[], Integer> getKeysToAction() {
        Map<int[], Integer> m = new LinkedHashMap<>();
        m.put(new int[]{}, 1);
        m.put(new int[]{276}, 0);
        m.put(new int[]{275}, 2);
        m.put(new int[]{275, 276}, 1);
        return m;
    }

    @Override
    public Object render() {
        if (renderMode == null) {
            return null;
        }

        if ("human".equals(renderMode) || "rgb_array".equals(renderMode)) {
            if (renderer == null) {
                renderer = new org.bytedeco.pytorch.rl.gymnasium.render.MountainCarRenderer(renderMode);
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

    /**
     * Render to stdout for human viewing.
     */
    private void renderHuman() {
        StringBuilder sb = new StringBuilder();

        int screenWidth = 69;
        int carPos = (int) ((position - POSITION_MIN) / (POSITION_MAX - POSITION_MIN) * (screenWidth - 1));

        // Draw mountain shape and car
        for (int y = 0; y < 12; y++) {
            StringBuilder line = new StringBuilder();
            for (int x = 0; x < screenWidth; x++) {
                double hillHeight = Math.sin(3 * (double) x / screenWidth * Math.PI) * 4;
                double trackHeight = 7 - (int) hillHeight;

                if (y >= trackHeight) {
                    line.append(" ");
                } else if (y == trackHeight - 1 && x == carPos) {
                    line.append("O");
                } else if (y == trackHeight - 1 && x > 0 && x < screenWidth - 1) {
                    line.append("_");
                } else {
                    line.append(" ");
                }
            }
            sb.append(line).append("\n");
        }

        // Print state info
        sb.append(String.format("Position: %.2f, Velocity: %.2f, Steps: %d%n",
            position, velocity, stepsInEpisode));

        System.out.print(sb.toString());
    }

    /**
     * Render as ANSI text.
     */
    private String renderAnsi() {
        StringBuilder sb = new StringBuilder();

        int screenWidth = 69;
        int carPos = (int) ((position - POSITION_MIN) / (POSITION_MAX - POSITION_MIN) * (screenWidth - 1));

        sb.append(" ".repeat(Math.max(0, carPos)));
        sb.append("O");
        if (carPos < screenWidth - 1) {
            sb.append("-".repeat(screenWidth - carPos - 2));
            sb.append("|\n");
        } else {
            sb.append("|\n");
        }

        sb.append(String.format("Position: %.4f, Velocity: %.4f, Steps: %d%n",
            position, velocity, stepsInEpisode));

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
            "render_fps", 30
        );
    }

    @Override
    public String getRenderMode() {
        return renderMode;
    }

    @Override
    public int[] getRenderFrameSize() {
        org.bytedeco.pytorch.rl.gymnasium.render.MountainCarRenderer r = renderer;
        if (r == null) {
            r = new org.bytedeco.pytorch.rl.gymnasium.render.MountainCarRenderer(renderMode);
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
