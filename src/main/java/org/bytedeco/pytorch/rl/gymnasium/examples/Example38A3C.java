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
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Example 38: A3C (Asynchronous Advantage Actor-Critic)
 * 
 * A3C uses multiple parallel workers to collect diverse experiences and stabilize training.
 * Each worker has its own copy of the network and updates a shared model asynchronously.
 * 
 * Reference: "Asynchronous Methods for Deep Reinforcement Learning" - Mnih et al. 2016
 */
public class Example38A3C {
    
    private static final int NUM_WORKERS = 4;
    private static final double GAMMA = 0.99;
    private static final double VALUE_COEF = 0.5;
    private static final double ENTROPY_COEF = 0.01;
    private static final int T_MAX = 20; // Unroll length
    
    private final int stateDim;
    private final int numActions;
    private final Random random;
    
    // Shared policy/value network parameters
    private double[][] policyWeights; // [numActions][stateDim]
    private double[] policyBias;
    private double[] valueWeights;
    
    public Example38A3C(int stateDim, int numActions) {
        this.stateDim = stateDim;
        this.numActions = numActions;
        this.random = new Random(42);
        
        this.policyWeights = new double[numActions][stateDim];
        this.policyBias = new double[numActions];
        this.valueWeights = new double[stateDim];
    }
    
    public ActionProbs getActionProbs(double[] state) {
        double[] prefs = new double[numActions];
        for (int a = 0; a < numActions; a++) {
            prefs[a] = policyBias[a];
            for (int s = 0; s < stateDim; s++) {
                prefs[a] += policyWeights[a][s] * state[s];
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
    
    public double value(double[] state) {
        double v = 0;
        for (int s = 0; s < stateDim; s++) {
            v += valueWeights[s] * state[s];
        }
        return v;
    }
    
    public double logProb(double[] state, int action) {
        ActionProbs ap = getActionProbs(state);
        return Math.log(Math.max(1e-8, ap.probs()[action]));
    }
    
    /**
     * Compute discounted returns and advantages.
     */
    public double[] computeReturns(List<Double> rewards, List<Boolean> dones, double lastValue) {
        int T = rewards.size();
        double[] returns = new double[T];
        double[] advantages = new double[T];
        
        double G = lastValue;
        double advantage = 0;
        
        for (int t = T - 1; t >= 0; t--) {
            G = rewards.get(t) + GAMMA * (dones.get(t) ? 0 : G);
            returns[t] = G;
            advantage = G - value(new double[stateDim]) + GAMMA * (dones.get(t) ? 0 : advantage);
            advantages[t] = advantage;
        }
        
        return advantages;
    }
    
    /**
     * Worker thread that collects experiences and updates.
     */
    private class Worker implements Runnable {
        private final int workerId;
        private final Random workerRandom;
        
        public Worker(int id) {
            this.workerId = id;
            this.workerRandom = new Random(42 + id);
        }
        
        @Override
        public void run() {
            System.out.println("Worker " + workerId + " started");
            
            for (int episode = 0; episode < 50; episode++) {
                List<double[]> states = new ArrayList<>();
                List<Integer> actions = new ArrayList<>();
                List<Double> rewards = new ArrayList<>();
                List<Boolean> dones = new ArrayList<>();
                List<Double> logProbs = new ArrayList<>();
                
                double[] state = new double[]{0, 0, 0, 0};
                double totalReward = 0;
                
                for (int step = 0; step < T_MAX; step++) {
                    states.add(state.clone());
                    
                    int action = sampleAction(state);
                    actions.add(action);
                    logProbs.add(logProb(state, action));
                    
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
                
                // Compute advantages
                double lastValue = value(state);
                double[] advantages = computeReturns(rewards, dones, lastValue);
                
                // Update policy and value (simplified)
                for (int i = 0; i < states.size(); i++) {
                    double advantage = advantages[i];
                    
                    for (int a = 0; a < numActions; a++) {
                        double grad = (a == actions.get(i) ? 1.0 : 0.0) - getActionProbs(states.get(i)).probs()[a];
                        for (int s = 0; s < stateDim; s++) {
                            policyWeights[a][s] += 0.001 * advantage * grad * states.get(i)[s];
                        }
                        policyBias[a] += 0.001 * advantage * grad;
                    }
                    
                    // Value update
                    for (int s = 0; s < stateDim; s++) {
                        valueWeights[s] += 0.001 * 0.5 * advantage * states.get(i)[s];
                    }
                }
                
                if (workerId == 0 && (episode + 1) % 10 == 0) {
                    System.out.printf("Worker %d | Episode %d | Reward: %.0f%n", workerId, episode + 1, totalReward);
                }
            }
            
            System.out.println("Worker " + workerId + " finished");
        }
    }
    
    public static void main(String[] args) {
        System.out.println("=================================================");
        System.out.println("Example 38: A3C (Asynchronous Actor-Critic)");
        System.out.println("=================================================");
        
        int stateDim = 4;
        int numActions = 2;
        Example38A3C agent = new Example38A3C(stateDim, numActions);
        
        // Run workers in parallel (simplified - actual A3C needs thread-safe updates)
        ExecutorService executor = Executors.newFixedThreadPool(NUM_WORKERS);
        for (int i = 0; i < NUM_WORKERS; i++) {
            executor.submit(agent.new Worker(i));
        }
        
        executor.shutdown();
        System.out.println("\nA3C training complete!");
    }
    
    public record ActionProbs(double[] prefs, double[] probs) {}
}
