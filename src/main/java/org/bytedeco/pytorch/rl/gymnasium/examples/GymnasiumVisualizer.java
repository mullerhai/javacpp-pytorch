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
package org.bytedeco.pytorch.rl.gymnasium.examples;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.pygame.display.Display;
import org.bytedeco.pytorch.rl.pygame.event.Event;
import org.bytedeco.pytorch.rl.pygame.event.EventQueue;
import org.bytedeco.pytorch.rl.pygame.event.EventType;

/**
 * A live, human-mode visualizer for the ported Gymnasium environments.
 *
 * <p>★ Unlike the synthetic demos, this drives the <b>real</b> environment
 * implementations with their <b>1:1 upstream renderers</b>, so the window
 * shows exactly what Python Gymnasium shows:</p>
 *
 * <ul>
 *   <li>{@code CartPole-v1} — the black cart, the tan pole and the blue
 *       hub, drawn with {@code gfxdraw.aapolygon} / {@code aacircle};</li>
 *   <li>{@code MountainCar-v0} — the car on the sinusoidal hill;</li>
 *   <li>{@code Pendulum-v1} — the arm and the {@code clockwise.png} arrow;</li>
 *   <li>{@code Acrobot-v1} — the two-segment arm;</li>
 *   <li>{@code FrozenLake-v1} — the Farama pixel-art tiles, agent, goal flag
 *       and the {@code S} / {@code G} letters;</li>
 *   <li>{@code CliffWalking-v1} — the cliff tiles and the agent;</li>
 *   <li>{@code Taxi-v4} — the Farama taxi sprites;</li>
 *   <li>{@code Blackjack-v1} — the Farama pixel-art playing cards.</li>
 * </ul>
 *
 * <p>The environments that expose {@code get_keys_to_action()} can be
 * played with the keyboard; press <b>ESC</b> to quit.</p>
 *
 * <p>Usage: {@code java ... GymnasiumVisualizer [env-id]}</p>
 */
public final class GymnasiumVisualizer {

    /** The environments that can be shown, in the order they are offered. */
    private static final String[] ENV_IDS = {
        "CartPole-v1",
        "MountainCar-v0",
        "ContinuousMountainCar-v0",
        "Pendulum-v1",
        "Acrobot-v1",
        "FrozenLake-v1",
        "CliffWalking-v1",
        "Taxi-v4",
        "Blackjack-v1",
    };

    /** Whether the environment takes a discrete or a continuous action. */
    private static final boolean[] DISCRETE = {
        true, true, false, false, true, true, true, true, true,
    };

    private GymnasiumVisualizer() {}

    public static void main(String[] args) throws InterruptedException {
        String envId = args.length > 0 ? args[0] : ENV_IDS[0];
        int idx = Arrays.asList(ENV_IDS).indexOf(envId);
        if (idx < 0) {
            System.out.println("Unknown env id: " + envId);
            System.out.println("Available: " + String.join(", ", ENV_IDS));
            return;
        }

        System.out.println("=== " + envId + " (human mode) ===");
        System.out.println("Press ESC or close the window to quit.");

        Env<float[], Object> env = createEnv(envId);
        ObsResult<float[]> init = env.reset(42, null);
        float[] state = init.observation();

        long episode = 0;
        int steps = 0;
        double episodeReward = 0.0;

        while (true) {
            env.render();

            Event ev = EventQueue.poll();
            if (ev != null && (ev.type == EventType.QUIT
                    || (ev.type == EventType.KEYDOWN
                        && ((Integer) ev.attr("key")) == 27))) {
                break;
            }

            Object action = DISCRETE[idx] ? (Object) chooseDiscreteAction(env) : null;
            if (!DISCRETE[idx]) {
                action = chooseContinuousAction(env, state);
            }

            @SuppressWarnings("unchecked")
            StepResult<float[]> r = ((Env<float[], Object>) env).step(action);
            state = r.observation();
            episodeReward += r.reward();
            steps++;

            if (r.terminated() || r.truncated()) {
                System.out.printf("episode %d finished: %d steps, return=%.1f%n",
                        episode, steps, episodeReward);
                episode++;
                steps = 0;
                episodeReward = 0.0;
                state = env.reset(-1, null).observation();
            }
        }

        Display.quit();
    }

    /** Create the environment with a {@code human} render mode. */
    @SuppressWarnings("unchecked")
    private static Env<float[], Object> createEnv(String envId) {
        return (Env<float[], Object>) (Env<?, ?>) Gymnasium.make(envId, "human");
    }

    /**
     * Pick an action with a simple heuristic — for the discrete environments
     * a random walk is enough to make the scene move.
     */
    private static int chooseDiscreteAction(Env<float[], Object> env) {
        Object space = env.getActionSpace();
        int n = (space instanceof org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete)
                ? ((org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete) space).getN() : 0;
        return n <= 0 ? 0 : (int) (Math.random() * n);
    }

    /**
     * Pick a continuous action.  For Pendulum and ContinuousMountainCar a
     * simple PD controller on the observation makes the motion interesting.
     */
    private static Object chooseContinuousAction(Env<float[], Object> env, float[] state) {
        int n = (int) env.getActionSpace().getShape()[0];
        double[] action = new double[n];
        if (state.length >= 3) {
            // Pendulum: [cos θ, sin θ, θ̇]
            action[0] = Math.max(-1, Math.min(1,
                    3.0 * state[1] + 0.5 * state[2]));
        } else if (state.length >= 2) {
            // ContinuousMountainCar: [position, velocity]
            action[0] = Math.max(-1, Math.min(1, state[1]));
        }
        return action;
    }
}
