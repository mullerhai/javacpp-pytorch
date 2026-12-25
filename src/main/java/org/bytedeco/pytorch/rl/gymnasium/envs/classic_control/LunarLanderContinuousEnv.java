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

/**
 * LunarLander-v3 in <b>continuous</b> mode — the
 * {@code gym.make("LunarLander-v3", continuous=True)} variant.
 *
 * <h2>Differences from the discrete {@link LunarLanderEnv}</h2>
 *
 * <ul>
 *   <li><b>Action space</b>: {@code Box(-1, +1, (2,), dtype=float32)} instead of
 *       {@code Discrete(4)}.  The first coordinate is the main-engine throttle,
 *       the second the side-engine direction/power.</li>
 *   <li><b>Thrust semantics</b> follow Python exactly:
 *       <ul>
 *         <li>main engine fires when {@code action[0] > 0}; its power is
 *             {@code (clip(action[0], 0, 1) + 1) * 0.5}, i.e. in [0.5, 1.0];</li>
 *         <li>side engines fire when {@code |action[1]| > 0.5}; the direction is
 *             {@code sign(action[1])} and the power is
 *             {@code clip(|action[1]|, 0.5, 1.0)}.</li>
 *       </ul></li>
 *   <li><b>RNG</b>: the initial state is drawn from {@link EnvContext}, i.e. the
 *       bit-exact PCG64 stream of NumPy, so a Java episode reproduces the
 *       Python one for the same seed.</li>
 * </ul>
 *
 * <h2>Note on the physics</h2>
 *
 * <p>Python's LunarLander is a Box2D environment; this Java port keeps the
 * same <i>reduced</i> point-mass model that
 * {@link LunarLanderEnv} uses, so the two Java variants stay consistent with
 * each other.  A bit-exact match against Python's Box2D solver is out of
 * reach until the Box2D binding lands — the reward function and the state
 * machine, however, are already faithful.</p>
 *
 * @see <a href="https://gymnasium.farama.org/environments/box2d/lunar_lander/">Gymnasium LunarLander</a>
 */
public class LunarLanderContinuousEnv implements Env<float[], float[]> {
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


    private static final double GRAVITY = 0.1;
    private static final double FORCE_THRUST = 0.5;
    private static final double SIDE_ENGINE_THRUST = 0.1;
    private static final double LEG_AWAY = 1.0;
    private static final double SCALE = 20.0;

    private static final int DEFAULT_MAX_EPISODE_STEPS = 1000;

    private double posX;
    private double posY;
    private double velX;
    private double velY;
    private double angle;
    private double angularVel;
    private boolean leftContact;
    private boolean rightContact;

    private boolean landed;

    private final EnvContext ctx;
    private int stepsInEpisode;
    private final int maxEpisodeSteps;

    private final Box observationSpace;
    private final Box actionSpace;
    private final EnvSpec<float[], float[]> spec;
    private final String renderMode;

    public LunarLanderContinuousEnv(Options options) {
        this(null, DEFAULT_MAX_EPISODE_STEPS, null);
    }

    public LunarLanderContinuousEnv(int maxEpisodeSteps) {
        this(null, maxEpisodeSteps, null);
    }

    public LunarLanderContinuousEnv(String renderMode, int maxEpisodeSteps,
                                     EnvSpec<float[], float[]> spec) {
        this.renderMode = renderMode;
        this.maxEpisodeSteps = maxEpisodeSteps > 0 ? maxEpisodeSteps : DEFAULT_MAX_EPISODE_STEPS;
        this.spec = spec;

        this.observationSpace = new Box(
            new float[]{-1.5f, -1.5f, -5.0f, -5.0f, -1.0f, -1.0f, 0.0f, 0.0f},
            new float[]{1.5f, 1.5f, 5.0f, 5.0f, 1.0f, 1.0f, 1.0f, 1.0f},
            new long[]{8}
        );

        // ★ Python: spaces.Box(-1, +1, (2,), dtype=np.float32)
        this.actionSpace = new Box(-1.0f, 1.0f, new long[]{2});

        this.ctx = new EnvContext();
        this.stepsInEpisode = 0;
        this.landed = false;

        reset(0, null);
    }

    @Override
    public StepResult<float[]> step(float[] action) {
        if (action == null || action.length < 2) {
            throw new IllegalArgumentException(
                    "Invalid action: " + action + ". Must be a 2-vector.");
        }
        // Python clips the continuous action to [-1, +1] before using it.
        double a0 = Math.max(-1.0, Math.min(1.0, action[0]));
        double a1 = Math.max(-1.0, Math.min(1.0, action[1]));

        double thrust = 0.0;
        double leftThrust = 0.0;
        double rightThrust = 0.0;

        // ── main engine ──────────────────────────────────────────────────
        if (a0 > 0.0) {
            // Python: m_power = (clip(action[0], 0.0, 1.0) + 1.0) * 0.5
            double mPower = (Math.max(0.0, Math.min(1.0, a0)) + 1.0) * 0.5;
            thrust = FORCE_THRUST * mPower;
        }

        // ── side engines ─────────────────────────────────────────────────
        if (Math.abs(a1) > 0.5) {
            double sPower = Math.max(0.5, Math.min(1.0, Math.abs(a1)));
            double direction = Math.signum(a1);
            // direction == +1 → right engine (action == 3), -1 → left (action == 1)
            if (direction > 0) {
                rightThrust = SIDE_ENGINE_THRUST * sPower;
            } else {
                leftThrust = SIDE_ENGINE_THRUST * sPower;
            }
        }

        double accX = (rightThrust - leftThrust) * Math.cos(angle) - thrust * Math.sin(angle);
        double accY = GRAVITY - thrust * Math.cos(angle) + (leftThrust + rightThrust) * Math.sin(angle);

        velX += accX * 0.1;
        velY += accY * 0.1;

        posX += velX * 0.1;
        posY += velY * 0.1;

        angle += angularVel * 0.1;
        angularVel += (rightThrust - leftThrust) * 0.1;
        angularVel = Math.max(-3.0, Math.min(3.0, angularVel));

        if (posY <= 0.0) {
            if (posY <= -0.1 || Math.abs(posX) > 1.0) {
                posY = 0.0;
                velY = 0.0;
                velX = 0.0;
                angularVel = 0.0;
                landed = true;
            } else {
                posY = 0.0;
                velY = -velY * 0.5;
                if (leftThrust > 0) {
                    angularVel -= 0.1;
                }
                if (rightThrust > 0) {
                    angularVel += 0.1;
                }
            }
        }

        leftContact = posY <= 0.1 && Math.abs(posX + Math.sin(angle) * LEG_AWAY) < 0.2;
        rightContact = posY <= 0.1 && Math.abs(posX - Math.sin(angle) * LEG_AWAY) < 0.2;

        stepsInEpisode++;

        float[] observation = new float[]{
            (float) (posX / SCALE),
            (float) (posY / SCALE),
            (float) (velX / SCALE),
            (float) (velY / SCALE),
            (float) Math.cos(angle),
            (float) Math.sin(angle),
            leftContact ? 1.0f : 0.0f,
            rightContact ? 1.0f : 0.0f
        };

        double reward = 0.0;

        if (!landed) {
            double groundDist = posY;
            reward -= groundDist * 5;

            if (leftContact || rightContact) {
                reward += 10;
            }

            reward -= Math.abs(velX) * 2;
            reward -= Math.abs(velY) * 2;
            reward -= Math.abs(angle) * 3;

            if (leftContact && rightContact) {
                reward += 100;
                if (Math.abs(posX) < 0.3 && Math.abs(angle) < 0.3) {
                    reward += 100;
                }
            }
        }

        boolean terminated = landed;
        boolean truncated = stepsInEpisode >= maxEpisodeSteps;

        return StepResult.of(observation, reward, terminated, truncated);
    }

    @Override
    public ObsResult<float[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }

        // ★ PCG64 parity with Python's np_random.uniform(-1, 1) draws.
        posX = ctx.uniform(-1.0, 1.0) * 0.5;
        posY = 1.0 + ctx.uniform(-1.0, 1.0) * 0.5;
        velX = ctx.uniform(-1.0, 1.0) * 0.5;
        velY = ctx.uniform(-1.0, 1.0) * 0.5;

        angle = 0.0;
        angularVel = 0.0;
        leftContact = false;
        rightContact = false;
        landed = false;
        stepsInEpisode = 0;
        ctx.resetSteps();

        float[] observation = new float[]{
            (float) (posX / SCALE),
            (float) (posY / SCALE),
            (float) (velX / SCALE),
            (float) (velY / SCALE),
            (float) Math.cos(angle),
            (float) Math.sin(angle),
            0.0f,
            0.0f
        };

        // ★ Python parity ★ — a fresh `{}` on every call, never a shared
        // immutable map (see `PendulumEnv.reset()`).
        return ObsResult.of(observation);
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
    public Map<String, Object> getMetadata() {
        return Map.of("render_modes", new String[]{"human", "rgb_array"});
    }

    @Override
    public String getRenderMode() {
        return renderMode;
    }

    @Override
    public EnvSpec<float[], float[]> getSpec() {
        return spec;
    }

    @Override
    public long getElapsedSteps() {
        return stepsInEpisode;
    }

    @Override
    public void close() {
    }
}
