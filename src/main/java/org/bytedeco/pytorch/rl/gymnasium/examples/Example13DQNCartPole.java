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

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * Example 13: Simple DQN Implementation (Pure Java Neural Network)
 *
 * A simplified DQN implementation using basic Java matrix operations.
 * This avoids PyTorch dependencies for the example.
 *
 * For production use, integrate with PyTorch using torchMuller's tensor API.
 */
public class Example13DQNCartPole {

    private static final int STATE_DIM = 4;
    private static final int ACTION_DIM = 2;
    private static final int HIDDEN_DIM = 64;
    private static final int BATCH_SIZE = 64;
    private static final int BUFFER_SIZE = 10000;
    private static final double GAMMA = 0.98;
    private static final double EPSILON = 0.2;
    private static final double EPSILON_DECAY = 0.995;
    private static final double MIN_EPSILON = 0.01;
    private static final double LEARNING_RATE = 0.001;

    private final Random rng;
    private final List<Transition> replayBuffer;

    private double[][] w1;
    private double[] b1;
    private double[][] w2;
    private double[] b2;

    private double[][] w1Target;
    private double[] b1Target;
    private double[][] w2Target;
    private double[] b2Target;

    private double currentEpsilon;

    public Example13DQNCartPole() {
        this.rng = new Random(42);
        this.replayBuffer = new ArrayList<>();
        this.currentEpsilon = EPSILON;
        initNetwork();
    }

    private void initNetwork() {
        w1 = new double[HIDDEN_DIM][STATE_DIM];
        b1 = new double[HIDDEN_DIM];
        w2 = new double[ACTION_DIM][HIDDEN_DIM];
        b2 = new double[ACTION_DIM];

        w1Target = new double[HIDDEN_DIM][STATE_DIM];
        b1Target = new double[HIDDEN_DIM];
        w2Target = new double[ACTION_DIM][HIDDEN_DIM];
        b2Target = new double[ACTION_DIM];

        double bound1 = Math.sqrt(6.0 / (STATE_DIM + HIDDEN_DIM));
        double bound2 = Math.sqrt(6.0 / (HIDDEN_DIM + ACTION_DIM));

        for (int i = 0; i < HIDDEN_DIM; i++) {
            for (int j = 0; j < STATE_DIM; j++) {
                w1[i][j] = rng.nextDouble() * 2 * bound1 - bound1;
            }
        }

        for (int i = 0; i < ACTION_DIM; i++) {
            for (int j = 0; j < HIDDEN_DIM; j++) {
                w2[i][j] = rng.nextDouble() * 2 * bound2 - bound2;
            }
        }

        copyToTarget();
    }

    private void copyToTarget() {
        for (int i = 0; i < HIDDEN_DIM; i++) {
            for (int j = 0; j < STATE_DIM; j++) {
                w1Target[i][j] = w1[i][j];
            }
            b1Target[i] = b1[i];
        }
        for (int i = 0; i < ACTION_DIM; i++) {
            for (int j = 0; j < HIDDEN_DIM; j++) {
                w2Target[i][j] = w2[i][j];
            }
            b2Target[i] = b2[i];
        }
    }

    private double[] relu(double[] x) {
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = Math.max(0, x[i]);
        }
        return out;
    }

    private double[] forward(double[] state, double[][] w1, double[] b1, double[][] w2, double[] b2) {
        double[] hidden = new double[HIDDEN_DIM];
        for (int i = 0; i < HIDDEN_DIM; i++) {
            hidden[i] = b1[i];
            for (int j = 0; j < STATE_DIM; j++) {
                hidden[i] += w1[i][j] * state[j];
            }
        }
        hidden = relu(hidden);

        double[] output = new double[ACTION_DIM];
        for (int i = 0; i < ACTION_DIM; i++) {
            output[i] = b2[i];
            for (int j = 0; j < HIDDEN_DIM; j++) {
                output[i] += w2[i][j] * hidden[j];
            }
        }
        return output;
    }

    private double[] qValues(double[] state) {
        return forward(state, w1, b1, w2, b2);
    }

    private double[] targetQValues(double[] state) {
        return forward(state, w1Target, b1Target, w2Target, b2Target);
    }

    private int selectAction(double[] state) {
        if (rng.nextDouble() < currentEpsilon) {
            return rng.nextInt(ACTION_DIM);
        }
        return greedyAction(state);
    }

    private int greedyAction(double[] state) {
        double[] q = qValues(state);
        int best = 0;
        for (int i = 1; i < ACTION_DIM; i++) {
            if (q[i] > q[best]) best = i;
        }
        return best;
    }

    private void trainStep() {
        if (replayBuffer.size() < BATCH_SIZE) return;

        Collections.shuffle(replayBuffer, rng);

        for (int i = 0; i < BATCH_SIZE; i++) {
            Transition t = replayBuffer.get(i);

            double[] currentQ = qValues(t.state);
            double[] targetQ = targetQValues(t.nextState);

            double maxNextQ = targetQ[0];
            for (int a = 1; a < ACTION_DIM; a++) {
                if (targetQ[a] > maxNextQ) maxNextQ = targetQ[a];
            }

            double target = t.reward;
            if (!t.done) {
                target += GAMMA * maxNextQ;
            }

            double loss = target - currentQ[t.action];

            double[] hidden = new double[HIDDEN_DIM];
            for (int j = 0; j < HIDDEN_DIM; j++) {
                hidden[j] = b1[j];
                for (int k = 0; k < STATE_DIM; k++) {
                    hidden[j] += w1[j][k] * t.state[k];
                }
                hidden[j] = Math.max(0, hidden[j]);
            }

            for (int j = 0; j < ACTION_DIM; j++) {
                double grad = loss * (j == t.action ? 1.0 : 0.0);
                for (int k = 0; k < HIDDEN_DIM; k++) {
                    w2[j][k] += LEARNING_RATE * grad * hidden[k];
                }
                b2[j] += LEARNING_RATE * grad;
            }

            for (int j = 0; j < HIDDEN_DIM; j++) {
                if (hidden[j] > 0) {
                    double gradHidden = 0;
                    for (int k = 0; k < ACTION_DIM; k++) {
                        gradHidden += w2[k][j] * loss * (k == t.action ? 1.0 : 0.0);
                    }
                    for (int k = 0; k < STATE_DIM; k++) {
                        w1[j][k] += LEARNING_RATE * gradHidden * t.state[k];
                    }
                    b1[j] += LEARNING_RATE * gradHidden;
                }
            }
        }
    }

    private static class Transition {
        final double[] state;
        final int action;
        final double reward;
        final double[] nextState;
        final boolean done;

        Transition(double[] s, int a, double r, double[] ns, boolean d) {
            this.state = s;
            this.action = a;
            this.reward = r;
            this.nextState = ns;
            this.done = d;
        }
    }

    public void train(Env<float[], Integer> env, int numEpisodes) {
        System.out.println("Training Simple DQN agent for " + numEpisodes + " episodes...");
        System.out.println();

        double[] recentRewards = new double[100];
        int recentIdx = 0;
        int updateCount = 0;

        for (int episode = 0; episode < numEpisodes; episode++) {
            ObsResult<float[]> result = env.reset(episode, null);
            float[] obs = result.observation();
            double[] state = new double[STATE_DIM];
            for (int i = 0; i < STATE_DIM; i++) state[i] = obs[i];

            double totalReward = 0;
            boolean done = false;
            int steps = 0;

            while (!done) {
                int action = selectAction(state);

                StepResult<float[]> stepResult = env.step(action);
                float[] nextObs = stepResult.observation();
                double reward = stepResult.reward();
                boolean terminated = stepResult.terminated();
                boolean truncated = stepResult.truncated();
                done = terminated || truncated;

                double[] nextState = new double[STATE_DIM];
                for (int i = 0; i < STATE_DIM; i++) nextState[i] = nextObs[i];

                replayBuffer.add(new Transition(state.clone(), action, reward, nextState.clone(), done));

                if (replayBuffer.size() > BUFFER_SIZE) {
                    replayBuffer.remove(0);
                }

                state = nextState;
                totalReward += reward;
                steps++;

                trainStep();
                updateCount++;

                if (updateCount % 100 == 0) {
                    copyToTarget();
                }

                if (done) break;
            }

            recentRewards[recentIdx % 100] = totalReward;
            recentIdx++;

            currentEpsilon = Math.max(MIN_EPSILON, currentEpsilon * EPSILON_DECAY);

            if ((episode + 1) % 10 == 0) {
                double avgReward = 0;
                for (int i = 0; i < 100; i++) avgReward += recentRewards[i];
                avgReward /= 100;
                System.out.printf("Episode %4d | Steps: %4d | Avg Reward: %6.2f | Epsilon: %.3f%n",
                    episode + 1, steps, avgReward, currentEpsilon);
            }
        }

        System.out.println();
        System.out.println("Training complete!");
    }

    public double evaluate(Env<float[], Integer> env, int numEpisodes) {
        double totalReward = 0;
        Random evalRng = new Random(999);

        for (int ep = 0; ep < numEpisodes; ep++) {
            ObsResult<float[]> result = env.reset(-1, null);
            float[] obs = result.observation();
            double[] state = new double[STATE_DIM];
            for (int i = 0; i < STATE_DIM; i++) state[i] = obs[i];

            boolean done = false;
            double epReward = 0;

            while (!done) {
                int action = greedyAction(state);
                StepResult<float[]> stepResult = env.step(action);

                float[] nextObs = stepResult.observation();
                double reward = stepResult.reward();
                boolean terminated = stepResult.terminated();
                boolean truncated = stepResult.truncated();
                done = terminated || truncated;

                for (int i = 0; i < STATE_DIM; i++) state[i] = nextObs[i];
                epReward += reward;
            }

            totalReward += epReward;
        }

        double avgReward = totalReward / numEpisodes;
        System.out.printf("  Evaluation avg reward: %.2f%n", avgReward);
        return avgReward;
    }

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 13: Simple DQN for CartPole");
        System.out.println("=".repeat(60));
        System.out.println();

        try (Env<float[], Integer> env = Gymnasium.<float[], Integer>make("CartPole-v1")) {
            Example13DQNCartPole agent = new Example13DQNCartPole();

            agent.train(env, 500);

            System.out.println();
            System.out.println("-".repeat(60));
            System.out.println("Final Evaluation (50 episodes):");
            agent.evaluate(env, 50);
            System.out.println("-".repeat(60));

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
        System.out.println("Example 13 Complete!");
    }
}
