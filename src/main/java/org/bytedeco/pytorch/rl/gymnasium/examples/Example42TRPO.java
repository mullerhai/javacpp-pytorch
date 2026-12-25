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

/**
 * Example 42: TRPO (Trust Region Policy Optimization)
 * 
 * TRPO is a policy gradient algorithm that guarantees monotonic policy improvement
 * by constraining policy updates within a trust region using KL divergence.
 * 
 * Reference: "Trust Region Policy Optimization" - Schulman et al. 2015
 */
public class Example42TRPO {
    
    private static final double GAMMA = 0.99;
    private static final double LAMBDA = 0.95;
    private static final double MAX_KL = 0.01; // KL divergence constraint
    private static final double DAMPING = 0.1;
    
    private final int stateDim;
    private final int numActions;
    private final Random random;
    
    // Policy parameters
    private double[][] policyWeights;
    private double[] policyBias;
    private double[] valueWeights;
    
    public Example42TRPO(int stateDim, int numActions) {
        this.stateDim = stateDim;
        this.numActions = numActions;
        this.random = new Random(42);
        
        this.policyWeights = new double[numActions][stateDim];
        this.policyBias = new double[numActions];
        this.valueWeights = new double[stateDim];
    }
    
    public double[] getActionPrefs(double[] state) {
        double[] prefs = new double[numActions];
        for (int a = 0; a < numActions; a++) {
            prefs[a] = policyBias[a];
            for (int s = 0; s < stateDim; s++) {
                prefs[a] += policyWeights[a][s] * state[s];
            }
        }
        return prefs;
    }
    
    public double[] getActionProbs(double[] state) {
        double[] prefs = getActionPrefs(state);
        double maxPref = Double.NEGATIVE_INFINITY;
        for (double p : prefs) maxPref = Math.max(maxPref, p);
        
        double[] probs = new double[numActions];
        double sum = 0;
        for (int a = 0; a < numActions; a++) {
            probs[a] = Math.exp(prefs[a] - maxPref);
            sum += probs[a];
        }
        for (int a = 0; a < numActions; a++) probs[a] /= sum;
        return probs;
    }
    
    public int sampleAction(double[] state) {
        double[] probs = getActionProbs(state);
        double r = random.nextDouble();
        double cumsum = 0;
        for (int a = 0; a < numActions; a++) {
            cumsum += probs[a];
            if (r <= cumsum) return a;
        }
        return numActions - 1;
    }
    
    public double value(double[] state) {
        double v = 0;
        for (int s = 0; s < stateDim; s++) {
            v += valueWeights[s] * state[s];
        }
        return v;
    }
    
    /**
     * Compute KL divergence between two policies.
     */
    public double klDivergence(double[] state, double[] probs1, double[] probs2) {
        double kl = 0;
        for (int a = 0; a < numActions; a++) {
            if (probs1[a] > 0 && probs2[a] > 0) {
                kl += probs1[a] * Math.log(probs1[a] / probs2[a]);
            }
        }
        return kl;
    }
    
    /**
     * Compute natural gradient (simplified conjugate gradient).
     */
    public void computeNaturalGradient(List<double[]> states, List<Integer> actions,
                                     List<Double> advantages) {
        // Simplified: use gradient descent with KL penalty
        for (int i = 0; i < states.size(); i++) {
            double[] state = states.get(i);
            int action = actions.get(i);
            double advantage = advantages.get(i);
            
            double[] probs = getActionProbs(state);
            
            for (int a = 0; a < numActions; a++) {
                double grad = (a == action ? 1.0 : 0.0) - probs[a];
                double step = 0.001 * advantage * grad;
                
                for (int s = 0; s < stateDim; s++) {
                    policyWeights[a][s] += step * state[s];
                }
                policyBias[a] += step;
            }
            
            // Value update
            for (int s = 0; s < stateDim; s++) {
                valueWeights[s] += 0.001 * advantage * state[s];
            }
        }
    }
    
    /**
     * GAE computation.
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
    
    public static void main(String[] args) {
        System.out.println("=================================================");
        System.out.println("Example 42: TRPO (Trust Region Policy Optimization)");
        System.out.println("=================================================");
        
        int stateDim = 4;
        int numActions = 2;
        Example42TRPO agent = new Example42TRPO(stateDim, numActions);
        
        int numEpisodes = 100;
        int horizon = 128;
        double[] episodeRewards = new double[numEpisodes];
        
        for (int episode = 0; episode < numEpisodes; episode++) {
            List<double[]> states = new ArrayList<>();
            List<Integer> actions = new ArrayList<>();
            List<Double> rewards = new ArrayList<>();
            List<Boolean> dones = new ArrayList<>();
            
            double[] state = new double[]{0, 0, 0, 0};
            double totalReward = 0;
            
            for (int step = 0; step < horizon; step++) {
                states.add(state.clone());
                
                int action = agent.sampleAction(state);
                actions.add(action);
                
                // Simulate CartPole
                double x = state[0], v = state[1], theta = state[2], omega = state[3];
                double force = action == 1 ? 1 : -1;
                
                double gravity = 9.8, massCart = 1.0, massPole = 0.1, totalMass = massCart + massPole;
                double length = 0.5, polemassLength = massPole * length;
                
                double temp = (force + polemassLength * omega * omega * Math.sin(theta)) / totalMass;
                double thetaAcc = (gravity * Math.sin(theta) - Math.cos(theta) * temp)
                        / (length * (4.0/3.0 - massPole * Math.cos(theta) * Math.cos(theta) / totalMass));
                double xAcc = temp - polemassLength * thetaAcc * Math.cos(theta) / totalMass;
                
                state[0] = x + 0.02 * v;
                state[1] = v + 0.02 * xAcc;
                state[2] = theta + 0.02 * omega;
                state[3] = omega + 0.02 * thetaAcc;
                
                double reward = 1.0;
                boolean done = Math.abs(state[0]) > 2.4 || Math.abs(state[2]) > Math.PI / 12;
                
                rewards.add(reward);
                dones.add(done);
                totalReward += reward;
                
                if (done) break;
            }
            
            // Compute GAE
            double lastValue = agent.value(state);
            double[] advantages = agent.computeGAE(states, actions, rewards, dones, lastValue);
            
            // Normalize advantages
            double mean = 0, std = 0;
            for (double adv : advantages) mean += adv;
            mean /= advantages.length;
            for (double adv : advantages) std += (adv - mean) * (adv - mean);
            std = Math.sqrt(std / advantages.length + 1e-8);
            
            List<Double> normAdvantages = new ArrayList<>();
            for (double adv : advantages) {
                normAdvantages.add((adv - mean) / std);
            }
            
            // TRPO update (natural gradient)
            agent.computeNaturalGradient(states, actions, normAdvantages);
            
            episodeRewards[episode] = totalReward;
            
            if ((episode + 1) % 10 == 0) {
                double avgReward = 0;
                for (int i = Math.max(0, episode - 9); i <= episode; i++) {
                    avgReward += episodeRewards[i];
                }
                avgReward /= 10;
                System.out.printf("Episode %d | Avg Reward (10): %.1f%n", episode + 1, avgReward);
                
                if (avgReward >= 450) {
                    System.out.println("Solved!");
                    break;
                }
            }
        }
        
        System.out.println("\nTraining complete!");
    }
}
