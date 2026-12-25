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
 * Example 22: Double DQN (Addressing Q-Value Overestimation)
 *
 * Double DQN uses two networks to reduce overestimation bias in Q-learning.
 * The online network selects the action, while the target network evaluates it.
 *
 * Python equivalent (from example.md):
 * ```python
 * # In Double DQN:
 * best_a = q_net(sn_b).argmax(1, keepdim=True)
 * next_q = target_net(sn_b).gather(1, best_a).squeeze()
 * target = r_b + gamma * next_q * (1-d_b)
 * ```
 */
public class Example22DoubleDQN {

    // Simplified Double DQN implementation
    private static class DoubleDQN {
        double[][][] qOnline;
        double[][][] qTarget;
        int[] bins;
        int numActions;

        public DoubleDQN(int[] bins, int numActions) {
            this.bins = bins;
            this.numActions = numActions;

            int size = 1;
            for (int b : bins) size *= b;

            qOnline = new double[size][numActions][1];
            qTarget = new double[size][numActions][1];
        }

        public void updateTarget() {
            for (int i = 0; i < qOnline.length; i++) {
                for (int a = 0; a < numActions; a++) {
                    qTarget[i][a][0] = qOnline[i][a][0];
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

        public double getQOnline(int stateIdx, int action) {
            return qOnline[stateIdx][action][0];
        }

        public double getQTarget(int stateIdx, int action) {
            return qTarget[stateIdx][action][0];
        }

        public void setQOnline(int stateIdx, int action, double value) {
            qOnline[stateIdx][action][0] = value;
        }
    }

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
            if (buffer.size() > capacity) buffer.remove(0);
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
        System.out.println("Example 22: Double DQN (Overestimation Reduction)");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("Double DQN vs Standard DQN:");
        System.out.println("  Standard DQN: max(Q_target) may overestimate");
        System.out.println("  Double DQN: uses online network to select action");
        System.out.println("              target network to evaluate");
        System.out.println("  Result: More accurate Q-value estimates");
        System.out.println();

        DoubleDQN dqn = new DoubleDQN(BINS, NUM_ACTIONS);
        ReplayBuffer buffer = new ReplayBuffer(10000);

        double learningRate = 0.1;
        double gamma = 0.99;
        double epsilon = 0.2;
        int batchSize = 64;
        int targetUpdateFreq = 10;

        int numEpisodes = 300;

        System.out.println("Training Double DQN...");
        System.out.println("-".repeat(50));

        try (Env<float[], Integer> env = Gymnasium.make("CartPole-v1")) {
            double[] recentRewards = new double[100];
            int recentIdx = 0;

            for (int episode = 0; episode < numEpisodes; episode++) {
                ObsResult<float[]> result = env.reset(episode, null);
                int[] state = discretize(result.observation());
                double totalReward = 0;

                for (int step = 0; step < 500; step++) {
                    int action;
                    int stateIdx = stateToIndex(state);
                    double[] qVals = new double[]{dqn.getQOnline(stateIdx, 0), dqn.getQOnline(stateIdx, 1)};

                    if (Math.random() < epsilon) {
                        action = env.getActionSpace().sample();
                    } else {
                        action = dqn.argmax(qVals);
                    }

                    StepResult<float[]> stepResult = env.step(action);
                    int[] nextState = discretize(stepResult.observation());
                    double reward = stepResult.reward();
                    boolean done = stepResult.terminated() || stepResult.truncated();

                    buffer.add(state, action, (float) reward, nextState, done);
                    totalReward += reward;

                    // Double DQN Training
                    if (buffer.size() >= 500) {
                        ReplayBuffer.Experience[] batch = buffer.sample(batchSize);
                        for (ReplayBuffer.Experience exp : batch) {
                            int sIdx = stateToIndex(exp.state);
                            int nsIdx = stateToIndex(exp.nextState);

                            double currentQ = dqn.getQOnline(sIdx, exp.action);

                            // Double DQN: select action using online, evaluate using target
                            double[] nextQOnline = new double[]{dqn.getQOnline(nsIdx, 0), dqn.getQOnline(nsIdx, 1)};
                            int bestAction = dqn.argmax(nextQOnline);  // Online selects
                            double nextQ = dqn.getQTarget(nsIdx, bestAction);  // Target evaluates

                            if (exp.done) nextQ = 0;

                            double target = exp.reward + gamma * nextQ;
                            dqn.setQOnline(sIdx, exp.action, currentQ + learningRate * (target - currentQ));
                        }
                    }

                    if (done) break;
                    state = nextState;
                }

                if (episode % targetUpdateFreq == 0) {
                    dqn.updateTarget();
                }

                epsilon = Math.max(0.01, epsilon * 0.995);

                recentRewards[recentIdx % 100] = totalReward;
                recentIdx++;

                if ((episode + 1) % 50 == 0) {
                    double avgReward = 0;
                    for (double r : recentRewards) avgReward += r;
                    avgReward /= 100;
                    System.out.printf("Episode %4d | Reward: %6.1f | Avg: %6.1f%n",
                        episode + 1, totalReward, avgReward);
                }
            }

            System.out.println("-".repeat(50));
            System.out.println();
            System.out.println("Double DQN reduces Q-value overestimation");
            System.out.println("This leads to more stable and reliable learning");

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }

        System.out.println();
        System.out.println("Example 22 Complete!");
    }
}
