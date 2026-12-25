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

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;

/**
 * Example 34: PPO for Discrete Actions (CartPole)
 * 
 * PPO can also work with discrete action spaces by using a categorical
 * (softmax) policy instead of Gaussian.
 * 
 * Reference: "Proximal Policy Optimization Algorithms" - Schulman et al. 2017
 */
public class Example34PPODiscrete {
    
    private static final double GAMMA = 0.99f;
    private static final double LAMBDA = 0.95f;
    private static final double EPSILON = 0.2f;
    private static final double LEARNING_RATE = 3e-4f;
    private static final int HORIZON = 128;
    private static final int EPOCHS = 4;
    
    private final int stateDim;
    private final int numActions;
    private final Random random;
    
    // Policy: softmax over action preferences
    private double[][] preferences; // [numActions][stateDim]
    private double[] bias; // [numActions]
    
    // Value function
    private double[][] valueWeights;
    
    public Example34PPODiscrete(int stateDim, int numActions) {
        this.stateDim = stateDim;
        this.numActions = numActions;
        this.random = new Random(42);
        
        this.preferences = new double[numActions][stateDim];
        this.bias = new double[numActions];
        this.valueWeights = new double[1][stateDim];
        
        // Initialize small random weights
        for (int a = 0; a < numActions; a++) {
            for (int s = 0; s < stateDim; s++) {
                preferences[a][s] = (random.nextDouble() - 0.5) * 0.01;
            }
        }
    }
    
    /**
     * Compute action preferences and probabilities.
     */
    public ActionProbs getActionProbs(double[] state) {
        double[] prefs = new double[numActions];
        for (int a = 0; a < numActions; a++) {
            prefs[a] = bias[a];
            for (int s = 0; s < stateDim; s++) {
                prefs[a] += preferences[a][s] * state[s];
            }
        }
        
        // Softmax
        double maxPref = Double.NEGATIVE_INFINITY;
        for (double p : prefs) maxPref = Math.max(maxPref, p);
        
        double[] expPrefs = new double[numActions];
        double sum = 0;
        for (int a = 0; a < numActions; a++) {
            expPrefs[a] = Math.exp(prefs[a] - maxPref);
            sum += expPrefs[a];
        }
        
        double[] probs = new double[numActions];
        for (int a = 0; a < numActions; a++) {
            probs[a] = expPrefs[a] / sum;
        }
        
        return new ActionProbs(prefs, probs);
    }
    
    /**
     * Sample action from policy.
     */
    public int sampleAction(double[] state) {
        ActionProbs ap = getActionProbs(state);
        double r = random.nextDouble();
        double cumsum = 0;
        for (int a = 0; a < numActions; a++) {
            cumsum += ap.probs()[a];
            if (r <= cumsum) return a;
        }
        return numActions - 1;
    }
    
    /**
     * Get deterministic action (argmax).
     */
    public int deterministicAction(double[] state) {
        ActionProbs ap = getActionProbs(state);
        int best = 0;
        for (int a = 1; a < numActions; a++) {
            if (ap.prefs()[a] > ap.prefs()[best]) best = a;
        }
        return best;
    }
    
    /**
     * Log probability of an action.
     */
    public double logProb(double[] state, int action) {
        ActionProbs ap = getActionProbs(state);
        return Math.log(Math.max(1e-8, ap.probs()[action]));
    }
    
    /**
     * Compute value estimate.
     */
    public double value(double[] state) {
        double v = 0;
        for (int s = 0; s < stateDim; s++) {
            v += valueWeights[0][s] * state[s];
        }
        return v;
    }
    
    /**
     * Compute GAE advantages.
     */
    public double[] computeGAE(List<double[]> states, List<Integer> actions,
                               List<Double> rewards, List<Boolean> dones, double lastValue) {
        int T = states.size();
        double[] advantages = new double[T];
        double advantage = 0;
        
        for (int t = T - 1; t >= 0; t--) {
            double nextValue = (t == T - 1) ? lastValue : value(states.get(t + 1));
            double delta = rewards.get(t) + GAMMA * (dones.get(t) ? 0 : nextValue) - value(states.get(t));
            advantage = delta + GAMMA * LAMBDA * (dones.get(t) ? 0 : advantage);
            advantages[t] = advantage;
        }
        
        return advantages;
    }
    
    /**
     * PPO update.
     */
    public void update(List<double[]> states, List<Integer> actions,
                      List<Double> logProbsOld, List<Double> advantages) {
        int batchSize = states.size();
        
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            List<Integer> indices = new ArrayList<>();
            for (int i = 0; i < batchSize; i++) indices.add(i);
            java.util.Collections.shuffle(indices, random);
            
            for (int i = 0; i < batchSize; i++) {
                int idx = indices.get(i);
                double[] state = states.get(idx);
                int action = actions.get(idx);
                double logProbOld = logProbsOld.get(idx);
                double advantage = advantages.get(idx);
                
                // Get current policy distribution
                ActionProbs ap = getActionProbs(state);
                double logProbNew = Math.log(Math.max(1e-8, ap.probs()[action]));
                
                // PPO clipped objective
                double ratio = Math.exp(logProbNew - logProbOld);
                double surr1 = ratio * advantage;
                double surr2 = Math.max(1 - EPSILON, Math.min(1 + EPSILON, ratio)) * advantage;
                double policyLoss = -Math.min(surr1, surr2);
                
                // Policy gradient update
                for (int a = 0; a < numActions; a++) {
                    double grad = (a == action ? 1.0 : 0.0) - ap.probs()[a];
                    double pg = advantage * grad;
                    for (int s = 0; s < stateDim; s++) {
                        preferences[a][s] += LEARNING_RATE * pg * state[s];
                    }
                    bias[a] += LEARNING_RATE * pg;
                }
                
                // Value update
                double valueTarget = value(state) + advantage;
                for (int s = 0; s < stateDim; s++) {
                    valueWeights[0][s] += LEARNING_RATE * 0.5 * (valueTarget - value(state)) * state[s];
                }
            }
        }
    }
    
    public static void main(String[] args) {
        System.out.println("=================================================");
        System.out.println("Example 34: PPO for Discrete Actions (CartPole)");
        System.out.println("=================================================");
        
        CartPoleEnv env = new CartPoleEnv(null);
        int stateDim = 4;
        int numActions = 2;
        
        Example34PPODiscrete agent = new Example34PPODiscrete(stateDim, numActions);
        
        int numEpisodes = 200;
        int horizon = HORIZON;
        double[] recentRewards = new double[10];
        
        for (int episode = 0; episode < numEpisodes; episode++) {
            List<double[]> states = new ArrayList<>();
            List<Integer> actions = new ArrayList<>();
            List<Double> rewards = new ArrayList<>();
            List<Boolean> dones = new ArrayList<>();
            List<Double> logProbsOld = new ArrayList<>();
            
            double[] obs = new double[stateDim];
            double totalReward = 0;
            int steps = 0;
            
            while (steps < horizon) {
                // Reset env
                if (states.isEmpty()) {
                    obs = new double[]{0, 0, 0, 0};
                } else {
                    obs = states.get(states.size() - 1);
                }
                
                states.add(obs.clone());
                
                int action = agent.sampleAction(obs);
                actions.add(action);
                
                double logProb = agent.logProb(obs, action);
                logProbsOld.add(logProb);
                
                // Simulate step
                double x = obs[0], v = obs[1], theta = obs[2], omega = obs[3];
                double force = action == 1 ? 1 : -1;
                double gravity = 9.8, massCart = 1.0, massPole = 0.1, totalMass = massCart + massPole;
                double length = 0.5, polemassLength = massPole * length;
                
                double temp = (force + polemassLength * omega * omega * Math.sin(theta)) / totalMass;
                double thetaAcc = (gravity * Math.sin(theta) - Math.cos(theta) * temp)
                        / (length * (4.0/3.0 - massPole * Math.cos(theta) * Math.cos(theta) / totalMass));
                double xAcc = temp - polemassLength * thetaAcc * Math.cos(theta) / totalMass;
                
                obs[0] = x + 0.02 * v;
                obs[1] = v + 0.02 * xAcc;
                obs[2] = theta + 0.02 * omega;
                obs[3] = omega + 0.02 * thetaAcc;
                
                double reward = 1.0;
                boolean done = Math.abs(obs[0]) > 2.4 || Math.abs(obs[2]) > Math.PI / 12;
                
                rewards.add(reward);
                dones.add(done);
                totalReward += reward;
                steps++;
                
                if (done) break;
            }
            
            // Compute GAE
            double lastValue = agent.value(obs);
            double[] advantages = agent.computeGAE(states, actions, rewards, dones, lastValue);
            
            // Normalize advantages
            double mean = 0, std = 0;
            for (double adv : advantages) mean += adv;
            mean /= advantages.length;
            for (double adv : advantages) std += (adv - mean) * (adv - mean);
            std = Math.sqrt(std / advantages.length + 1e-8);
            
            List<Double> normalizedAdvantages = new ArrayList<>();
            for (double adv : advantages) {
                normalizedAdvantages.add((adv - mean) / std);
            }
            
            // Update
            agent.update(states, actions, logProbsOld, normalizedAdvantages);
            
            recentRewards[episode % 10] = totalReward;
            double avgReward = 0;
            for (double r : recentRewards) avgReward += r;
            avgReward /= 10;
            
            if ((episode + 1) % 10 == 0) {
                System.out.printf("Episode %d | Steps: %.0f | Avg Reward (10): %.1f%n", 
                    episode + 1, totalReward, avgReward);
            }
            
            if (avgReward >= 450) {
                System.out.println("Solved! Average reward >= 450");
                break;
            }
        }
        
        System.out.println("\nTraining complete!");
    }
    
    public record ActionProbs(double[] prefs, double[] probs) {}
}
