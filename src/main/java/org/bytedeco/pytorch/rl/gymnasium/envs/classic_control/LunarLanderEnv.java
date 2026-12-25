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
import java.util.Random;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;

/**
 * LunarLander-v2 environment - discrete action landing problem.
 *
 * <p>
 * The goal is to land a lunar module safely on the landing pad.
 * The lander has 4 thrusters for control.
 *
 * <h2>Observation Space</h2>
 * Type: Box(8,)
 * <ul>
 *   <li>0-1: Main lander position (x, y)</li>
 *   <li>2-3: Main lander velocity (vx, vy)</li>
 *   <li>4-5: Land angle (cos, sin)</li>
 *   <li>6-7: Contact sensors (left leg, right leg)</li>
 * </ul>
 *
 * <h2>Action Space</h2>
 * Type: Discrete(4)
 * <ul>
 *   <li>0: Do nothing</li>
 *   <li>1: Fire left orientation engine</li>
 *   <li>2: Fire main engine</li>
 *   <li>3: Fire right orientation engine</li>
 * </ul>
 *
 * @see <a href="https://gymnasium.farama.org/environments/box2d/lunar_lander/">Gymnasium LunarLander</a>
 */
public class LunarLanderEnv implements Env<float[], Integer> {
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

    private Random rng;
    private int stepsInEpisode;
    private int maxEpisodeSteps;

    private final Box observationSpace;
    private final Discrete actionSpace;
    private final EnvSpec<float[], Integer> spec;
    private String renderMode;

    public LunarLanderEnv(Options options) {
        this(null, DEFAULT_MAX_EPISODE_STEPS, null);
    }

    public LunarLanderEnv(int maxEpisodeSteps) {
        this(null, maxEpisodeSteps, null);
    }

    public LunarLanderEnv(String renderMode, int maxEpisodeSteps, EnvSpec<float[], Integer> spec) {
        this.renderMode = renderMode;
        this.maxEpisodeSteps = maxEpisodeSteps > 0 ? maxEpisodeSteps : DEFAULT_MAX_EPISODE_STEPS;
        this.spec = spec;

        this.observationSpace = new Box(
            new float[]{-1.5f, -1.5f, -5.0f, -5.0f, -1.0f, -1.0f, 0.0f, 0.0f},
            new float[]{1.5f, 1.5f, 5.0f, 5.0f, 1.0f, 1.0f, 1.0f, 1.0f},
            new long[]{8}
        );

        this.actionSpace = new Discrete(4);

        this.rng = new Random();
        this.stepsInEpisode = 0;
        this.landed = false;

        reset(0, null);
    }

    @Override
    public StepResult<float[]> step(Integer action) {
        if (action == null || action < 0 || action > 3) {
            throw new IllegalArgumentException("Invalid action: " + action + ". Must be 0, 1, 2, or 3.");
        }

        double thrust = 0.0;
        double leftThrust = 0.0;
        double rightThrust = 0.0;

        switch (action) {
            case 1:
                leftThrust = SIDE_ENGINE_THRUST;
                break;
            case 2:
                thrust = FORCE_THRUST;
                break;
            case 3:
                rightThrust = SIDE_ENGINE_THRUST;
                break;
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
            this.rng = new Random(seed);
        }

        this.posX = (rng.nextDouble() * 2 - 1) * 0.5;
        this.posY = 1.0 + rng.nextDouble() * 0.5;
        this.velX = (rng.nextDouble() * 2 - 1) * 0.5;
        this.velY = (rng.nextDouble() * 2 - 1) * 0.5;
        this.angle = 0.0;
        this.angularVel = 0.0;
        this.leftContact = false;
        this.rightContact = false;
        this.landed = false;
        this.stepsInEpisode = 0;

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
    public Discrete getActionSpace() {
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
    public EnvSpec<float[], Integer> getSpec() {
        return spec;
    }

    @Override
    public void close() {
    }
}
