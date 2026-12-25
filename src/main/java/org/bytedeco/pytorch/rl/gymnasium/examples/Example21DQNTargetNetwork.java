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

import java.util.*;

/**
 * Example 21: Standard DQN with Target Network
 *
 * Implements a DQN with separate target network for more stable training.
 * The target network is periodically copied from the online network.
 *
 * Python equivalent (from example.md):
 * ```python
 * class QNet(nn.Module):
 *     def __init__(self):
 *         super().__init__()
 *         self.net = nn.Sequential(
 *             nn.Linear(state_dim, 128), nn.ReLU(),
 *             nn.Linear(128, 128), nn.ReLU(),
 *             nn.Linear(128, act_dim)
 *         )
 *     def forward(self, x): return self.net(x)
 *
 * q_net = QNet()
 * target_net = QNet()
 * target_net.load_state_dict(q_net.state_dict())
 * ```
 */
public class Example21DQNTargetNetwork {

    // Simplified Q-Network (tabular for demonstration)
    private static class TabularDQN {
        double[][][] qOnline;   // Online Q-values
        double[][][] qTarget;   // Target Q-values
        int[] bins;
        int numActions;

        public TabularDQN(int[] bins, int numActions) {
            this.bins = bins;
            this.numActions = numActions;

            int size = 1;
            for (int b : bins) size *= b;

            // Initialize Q-tables
            qOnline = new double[size][numActions][2]; // [state_idx][action][0=online, 1=target]
            qTarget = new double[size][numActions][2];

            for (int i = 0; i < size; i++) {
                for (int a = 0; a < numActions; a++) {
                    qOnline[i][a][0] = 0.0;
                    qTarget[i][a][0] = 0.0;
                }
            }
        }

        public int argmax(double[] q) {
            int best = 0;
            for (int a = 1; a < q.length; a++) {
                if (q[a] > q[best]) best = a;
            }
            return best;
        }

        public double max(double[] q) {
            double m = q[0];
            for (int a = 1; a < q.length; a++) {
                if (q[a] > m) m = q[a];
            }
            return m;
        }

        public void updateTarget() {
            // Copy online to target
            for (int i = 0; i < qOnline.length; i++) {
                for (int a = 0; a < numActions; a++) {
                    qTarget[i][a][0] = qOnline[i][a][0];
                }
            }
        }
    }

    // Experience replay buffer
    private static class ReplayBuffer {
        private static class Experience {
            int[] state;
            int action;
            float reward;
            int[] nextState;
            boolean done;
        }

        private final List<Experience> buffer = new ArrayList<>();
        private final int capacity;
        private final Random random = new Random();

        public ReplayBuffer(int capacity) {
            this.capacity = capacity;
        }

        public void add(int[] state, int action, float reward, int[] nextState, boolean done) {
            Experience exp = new Experience();
            exp.state = state;
            exp.action = action;
            exp.reward = reward;
            exp.nextState = nextState;
            exp.done = done;
            buffer.add(exp);
            if (buffer.size() > capacity) {
                buffer.remove(0);
            }
        }

        public ReplayBuffer.Experience[] sample(int batchSize) {
            ReplayBuffer.Experience[] batch = new ReplayBuffer.Experience[batchSize];
            for (int i = 0; i < batchSize; i++) {
                batch[i] = buffer.get(random.nextInt(buffer.size()));
            }
            return batch;
        }

        public int size() { return buffer.size(); }
    }

    // State discretization
    private static final int[] BINS = {6, 6, 6, 6};
    private static final int NUM_ACTIONS = 2;
    private static final float[] LOW = {-2.4f, -3.5f, -0.21f, -3.5f};
    private static final float[] HIGH = {2.4f, 3.5f, 0.21f, 3.5f};

    private static int[] discretize(float[] obs) {
        int[] discrete = new int[4];
        for (int i = 0; i < 4; i++) {
            double normalized = (obs[i] - LOW[i]) / (HIGH[i] - LOW[i]);
            normalized = Math.max(0, Math.min(1, normalized));
            discrete[i] = (int) (normalized * (BINS[i] - 1));
            discrete[i] = Math.max(0, Math.min(BINS[i] - 1, discrete[i]));
        }
        return discrete;
    }

    private static int stateToIndex(int[] state) {
        return ((state[0] * BINS[1] + state[1]) * BINS[2] + state[2]) * BINS[3] + state[3];
    }

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 21: DQN with Target Network");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("Algorithm: DQN with Target Network");
        System.out.println("  - Separate online and target Q-networks");
        System.out.println("  - Target network updated periodically");
        System.out.println("  - Reduces moving target problem");
        System.out.println();

        // Initialize
        TabularDQN dqn = new TabularDQN(BINS, NUM_ACTIONS);
        ReplayBuffer buffer = new ReplayBuffer(10000);

        // Hyperparameters
        double learningRate = 0.1;
        double gamma = 0.99;
        double epsilon = 0.2;
        int batchSize = 128;
        int targetUpdateFreq = 10;
        int trainStart = 500;

        int numEpisodes = 300;
        int maxSteps = 500;

        System.out.println("Hyperparameters:");
        System.out.printf("  Learning Rate: %.2f%n", learningRate);
        System.out.printf("  Gamma: %.2f%n", gamma);
        System.out.printf("  Epsilon: %.2f%n", epsilon);
        System.out.printf("  Batch Size: %d%n", batchSize);
        System.out.printf("  Target Update Frequency: %d episodes%n", targetUpdateFreq);
        System.out.println();

        try (Env<float[], Integer> env = Gymnasium.make("CartPole-v1")) {
            long startTime = System.currentTimeMillis();
            double[] recentRewards = new double[100];
            int recentIdx = 0;

            for (int episode = 0; episode < numEpisodes; episode++) {
                ObsResult<float[]> result = env.reset(episode, null);
                int[] state = discretize(result.observation());
                double totalReward = 0;

                for (int step = 0; step < maxSteps; step++) {
                    int idx = stateToIndex(state);
                    int action;
                    if (Math.random() < epsilon) {
                        action = env.getActionSpace().sample();
                    } else {
                        double[] qVals = new double[]{dqn.qOnline[idx][0][0], dqn.qOnline[idx][1][0]};
                        action = dqn.argmax(qVals);
                    }

                    StepResult<float[]> stepResult = env.step(action);
                    int[] nextState = discretize(stepResult.observation());
                    double reward = stepResult.reward();
                    boolean done = stepResult.terminated() || stepResult.truncated();

                    buffer.add(state, action, (float) reward, nextState, done);
                    totalReward += reward;

                    // Train
                    if (buffer.size() >= trainStart) {
                        ReplayBuffer.Experience[] batch = buffer.sample(batchSize);
                        for (ReplayBuffer.Experience exp : batch) {
                            int sIdx = stateToIndex(exp.state);
                            int nsIdx = stateToIndex(exp.nextState);

                            double currentQ = dqn.qOnline[sIdx][exp.action][0];
                            double maxNextQ = dqn.max(new double[]{
                                dqn.qTarget[nsIdx][0][0], dqn.qTarget[nsIdx][1][0]});

                            if (exp.done) {
                                maxNextQ = 0;
                            }

                            // DQN update
                            double target = exp.reward + gamma * maxNextQ;
                            dqn.qOnline[sIdx][exp.action][0] += learningRate * (target - currentQ);
                        }
                    }

                    if (done) break;
                    state = nextState;
                }

                // Update target network
                if (episode % targetUpdateFreq == 0) {
                    dqn.updateTarget();
                }

                // Decay epsilon
                epsilon = Math.max(0.01, epsilon * 0.995);

                recentRewards[recentIdx % 100] = totalReward;
                recentIdx++;

                if ((episode + 1) % 50 == 0) {
                    double avgReward = 0;
                    for (double r : recentRewards) avgReward += r;
                    avgReward /= 100;
                    System.out.printf("Episode %4d | Reward: %6.1f | Avg(100): %6.1f | Epsilon: %.3f%n",
                        episode + 1, totalReward, avgReward, epsilon);
                }
            }

            long trainingTime = System.currentTimeMillis() - startTime;
            System.out.println();
            System.out.println("-".repeat(50));
            System.out.println("Training completed!");
            System.out.printf("  Time: %.2f seconds%n", trainingTime / 1000.0);

            // Evaluate
            System.out.println();
            System.out.println("Evaluating...");
            evaluate(dqn, env, 10);

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
        System.out.println("Example 21 Complete!");
    }

    private static void evaluate(TabularDQN dqn, Env<float[], Integer> env, int numEpisodes) {
        double totalReward = 0;
        for (int ep = 0; ep < numEpisodes; ep++) {
            ObsResult<float[]> result = env.reset(-1, null);
            int[] state = discretize(result.observation());
            double episodeReward = 0;
            int steps = 0;

            while (steps < 500) {
                steps++;
                int idx = stateToIndex(state);
                int action = dqn.argmax(new double[]{
                    dqn.qOnline[idx][0][0], dqn.qOnline[idx][1][0]});

                StepResult<float[]> stepResult = env.step(action);
                state = discretize(stepResult.observation());
                episodeReward += stepResult.reward();

                if (stepResult.terminated() || stepResult.truncated()) break;
            }

            totalReward += episodeReward;
            System.out.printf("  Episode %d: reward=%.1f, steps=%d%n", ep + 1, episodeReward, steps);
        }
        System.out.printf("  Average: %.1f%n", totalReward / numEpisodes);
    }
}
