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
 * Example 44: PPO for Pendulum (Continuous Control)
 * 
 * Demonstrates PPO on Pendulum-v1 continuous control task.
 * 
 * Reference: "Proximal Policy Optimization Algorithms" - Schulman et al. 2017
 */
public class Example44PPOPendulum {
    
    private static final double GAMMA = 0.99;
    private static final double LAMBDA = 0.95;
    private static final double EPSILON = 0.2;
    private static final double LR = 3e-4;
    private static final int HORIZON = 2048;
    private static final int EPOCHS = 10;
    private static final int BATCH_SIZE = 64;
    
    private final int stateDim;
    private final int actionDim;
    private final Random random;
    
    // Policy: Gaussian
    private double[][] policyWeights;
    private double[] policyLogStds;
    
    // Value
    private double[] valueWeights;
    
    public Example44PPOPendulum(int stateDim, int actionDim) {
        this.stateDim = stateDim;
        this.actionDim = actionDim;
        this.random = new Random(42);
        
        this.policyWeights = new double[actionDim][stateDim];
        this.policyLogStds = new double[actionDim];
        this.valueWeights = new double[stateDim];
        
        for (int i = 0; i < actionDim; i++) {
            policyLogStds[i] = 0.0;
        }
    }
    
    public double[] policyMean(double[] state) {
        double[] mean = new double[actionDim];
        for (int i = 0; i < actionDim; i++) {
            mean[i] = 0;
            for (int j = 0; j < stateDim; j++) {
                mean[i] += policyWeights[i][j] * state[j];
            }
            mean[i] = Math.tanh(mean[i]);
        }
        return mean;
    }
    
    public double[] sampleAction(double[] state) {
        double[] mean = policyMean(state);
        double[] action = new double[actionDim];
        
        for (int i = 0; i < actionDim; i++) {
            double std = Math.exp(Math.max(-20, Math.min(2, policyLogStds[i])));
            double noise = std * random.nextGaussian();
            action[i] = Math.max(-1, Math.min(1, mean[i] + noise));
        }
        return action;
    }
    
    public double logProb(double[] state, double[] action) {
        double[] mean = policyMean(state);
        double logProb = 0;
        for (int i = 0; i < actionDim; i++) {
            double std = Math.exp(Math.max(-20, Math.min(2, policyLogStds[i])));
            double diff = action[i] - mean[i];
            logProb += -0.5 * Math.log(2 * Math.PI) - Math.log(std) - 0.5 * diff * diff / (std * std);
        }
        return logProb;
    }
    
    public double value(double[] state) {
        double v = 0;
        for (int s = 0; s < stateDim; s++) {
            v += valueWeights[s] * state[s];
        }
        return v;
    }
    
    public double[] computeGAE(List<double[]> states, List<Double> rewards, 
                              List<Boolean> dones, double lastValue) {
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
    
    public void update(List<double[]> states, List<double[]> actions,
                      List<Double> logProbsOld, List<Double> advantages, List<Double> returns) {
        int batchSize = states.size();
        double lr = LR;
        
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            List<Integer> indices = new ArrayList<>();
            for (int i = 0; i < batchSize; i++) indices.add(i);
            java.util.Collections.shuffle(indices, random);
            
            for (int i = 0; i < batchSize; i++) {
                int idx = indices.get(i);
                double[] state = states.get(idx);
                double[] action = actions.get(idx);
                double logProbOld = logProbsOld.get(idx);
                double advantage = advantages.get(idx);
                
                // PPO clipped objective
                double logProbNew = logProb(state, action);
                double ratio = Math.exp(logProbNew - logProbOld);
                double surr1 = ratio * advantage;
                double surr2 = Math.max(1 - EPSILON, Math.min(1 + EPSILON, ratio)) * advantage;
                double policyLoss = -Math.min(surr1, surr2);
                
                // Policy gradient
                for (int a = 0; a < actionDim; a++) {
                    for (int s = 0; s < stateDim; s++) {
                        policyWeights[a][s] += lr * policyLoss * state[s] * 0.01;
                    }
                }
                
                // Value gradient
                double valueTarget = returns.get(idx);
                for (int s = 0; s < stateDim; s++) {
                    valueWeights[s] += lr * 0.5 * (valueTarget - value(state)) * state[s];
                }
            }
        }
    }
    
    public static void main(String[] args) {
        System.out.println("=================================================");
        System.out.println("Example 44: PPO for Pendulum (Continuous Control)");
        System.out.println("=================================================");
        
        int stateDim = 3;
        int actionDim = 1;
        Example44PPOPendulum agent = new Example44PPOPendulum(stateDim, actionDim);
        
        int numEpisodes = 100;
        int maxSteps = 200;
        double[] episodeRewards = new double[numEpisodes];
        
        for (int episode = 0; episode < numEpisodes; episode++) {
            List<double[]> states = new ArrayList<>();
            List<double[]> actions = new ArrayList<>();
            List<Double> rewards = new ArrayList<>();
            List<Boolean> dones = new ArrayList<>();
            List<Double> logProbsOld = new ArrayList<>();
            
            double[] state = new double[]{Math.cos(Math.PI), Math.sin(Math.PI), 0};
            double totalReward = 0;
            
            for (int step = 0; step < maxSteps; step++) {
                states.add(state.clone());
                
                double[] action = agent.sampleAction(state);
                actions.add(action);
                logProbsOld.add(agent.logProb(state, action));
                
                double torque = action[0] * 2.0;
                
                // Pendulum dynamics
                double cosTheta = state[0], sinTheta = state[1], thetaDot = state[2];
                double gravity = 10.0, mass = 1.0, length = 1.0, dt = 0.05;
                double damping = 0.5;
                
                double thetaAcc = (gravity * sinTheta - damping * thetaDot + torque) / (length * mass);
                double newThetaDot = thetaDot + dt * thetaAcc;
                double newTheta = Math.atan2(sinTheta, cosTheta) + dt * newThetaDot;
                
                state = new double[]{Math.cos(newTheta), Math.sin(newTheta), newThetaDot};
                
                double reward = -(newTheta * newTheta) - 0.1 * newThetaDot * newThetaDot - 0.001 * torque * torque;
                boolean done = false;
                
                rewards.add(reward);
                dones.add(done);
                totalReward += reward;
            }
            
            // Compute GAE
            double lastValue = agent.value(state);
            double[] advantages = agent.computeGAE(states, rewards, dones, lastValue);
            
            List<Double> returns = new ArrayList<>();
            List<Double> normAdvantages = new ArrayList<>();
            double mean = 0, std = 0;
            
            for (double adv : advantages) mean += adv;
            mean /= advantages.length;
            for (double adv : advantages) std += (adv - mean) * (adv - mean);
            std = Math.sqrt(std / advantages.length + 1e-8);
            
            for (int i = 0; i < advantages.length; i++) {
                returns.add(advantages[i] + agent.value(states.get(i)));
                normAdvantages.add((advantages[i] - mean) / std);
            }
            
            agent.update(states, actions, logProbsOld, normAdvantages, returns);
            
            episodeRewards[episode] = totalReward;
            
            if ((episode + 1) % 10 == 0) {
                double avgReward = 0;
                for (int i = Math.max(0, episode - 9); i <= episode; i++) {
                    avgReward += episodeRewards[i];
                }
                avgReward /= 10;
                System.out.printf("Episode %d | Avg Reward (last 10): %.2f%n", episode + 1, avgReward);
            }
        }
        
        System.out.println("\nTraining complete!");
    }
}
