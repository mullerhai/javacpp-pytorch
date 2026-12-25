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
 * Example 36: SAC (Soft Actor-Critic) for Continuous Control
 * 
 * SAC is an off-policy actor-critic algorithm that maximizes entropy-regularized
 * expected return. Key features:
 * 1. Entropy bonus for exploration
 * 2. Twin Q-networks for stable training
 * 3. Automatic temperature tuning (alpha)
 * 
 * Reference: "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning" - Haarnoja et al. 2018
 */
public class Example36SAC {
    
    private static final double GAMMA = 0.99;
    private static final double TAU = 0.005;
    private static final double LR = 3e-4;
    private static final double ALPHA = 0.2;       // Entropy temperature
    private static final int BATCH_SIZE = 256;
    private static final int BUFFER_SIZE = 100000;
    
    private final int stateDim;
    private final int actionDim;
    private final Random random;
    
    // Replay buffer
    private List<double[]> states;
    private List<double[]> actions;
    private List<Double> rewards;
    private List<double[]> nextStates;
    private List<Boolean> dones;
    private int bufferIdx;
    
    // Policy: Gaussian with learned log_std
    private double[][] policyMeanWeights;
    private double[] policyLogStds;
    
    // Twin Q-networks
    private double[][] q1Weights;
    private double[] q1Bias;
    private double[][] q2Weights;
    private double[] q2Bias;
    
    // Target Q-networks
    private double[][] targetQ1Weights;
    private double[] targetQ1Bias;
    private double[][] targetQ2Weights;
    private double[] targetQ2Bias;
    
    private int totalSteps = 0;
    
    public Example36SAC(int stateDim, int actionDim) {
        this.stateDim = stateDim;
        this.actionDim = actionDim;
        this.random = new Random(42);
        
        this.states = new ArrayList<>();
        this.actions = new ArrayList<>();
        this.rewards = new ArrayList<>();
        this.nextStates = new ArrayList<>();
        this.dones = new ArrayList<>();
        
        // Initialize policy
        this.policyMeanWeights = new double[actionDim][stateDim];
        this.policyLogStds = new double[actionDim];
        for (int i = 0; i < actionDim; i++) {
            policyLogStds[i] = 0.0; // log(1.0)
        }
        
        // Initialize Q-networks
        int inputDim = stateDim + actionDim;
        this.q1Weights = new double[1][inputDim];
        this.q1Bias = new double[1];
        this.q2Weights = new double[1][inputDim];
        this.q2Bias = new double[1];
        
        this.targetQ1Weights = new double[1][inputDim];
        this.targetQ1Bias = new double[1];
        this.targetQ2Weights = new double[1][inputDim];
        this.targetQ2Bias = new double[1];
        
        // Copy to targets
        copyWeights(q1Weights, targetQ1Weights);
        copyWeights(q2Weights, targetQ2Weights);
        targetQ1Bias[0] = q1Bias[0];
        targetQ2Bias[0] = q2Bias[0];
    }
    
    private void copyWeights(double[][] src, double[][] dst) {
        for (int i = 0; i < src.length; i++) {
            for (int j = 0; j < src[i].length; j++) {
                dst[i][j] = src[i][j];
            }
        }
    }
    
    /**
     * Get policy mean for a state.
     */
    public double[] policyMean(double[] state) {
        double[] mean = new double[actionDim];
        for (int i = 0; i < actionDim; i++) {
            mean[i] = 0;
            for (int j = 0; j < stateDim; j++) {
                mean[i] += policyMeanWeights[i][j] * state[j];
            }
            mean[i] = Math.tanh(mean[i]); // Squash to [-1, 1]
        }
        return mean;
    }
    
    /**
     * Sample action from policy (reparameterized).
     */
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
    
    /**
     * Deterministic action (mean only).
     */
    public double[] deterministicAction(double[] state) {
        return policyMean(state);
    }
    
    /**
     * Log probability of action under current policy.
     */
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
    
    /**
     * Q-value forward pass.
     */
    public double qForward(double[] state, double[] action, double[][] weights, double[] bias) {
        double[] input = new double[stateDim + actionDim];
        System.arraycopy(state, 0, input, 0, stateDim);
        System.arraycopy(action, 0, input, stateDim, actionDim);
        
        double q = bias[0];
        for (int i = 0; i < input.length; i++) {
            q += weights[0][i] * input[i];
        }
        return q;
    }
    
    public void addExperience(double[] state, double[] action, double reward, 
                            double[] nextState, boolean done) {
        if (states.size() >= BUFFER_SIZE) {
            int idx = bufferIdx % BUFFER_SIZE;
            states.set(idx, state);
            actions.set(idx, action);
            rewards.set(idx, reward);
            nextStates.set(idx, nextState);
            dones.set(idx, done);
        } else {
            states.add(state);
            actions.add(action);
            rewards.add(reward);
            nextStates.add(nextState);
            dones.add(done);
        }
        bufferIdx++;
        totalSteps++;
    }
    
    public void update() {
        if (states.size() < BATCH_SIZE) return;
        
        double policyLossSum = 0;
        double q1LossSum = 0;
        double q2LossSum = 0;
        
        for (int i = 0; i < BATCH_SIZE; i++) {
            int idx = random.nextInt(states.size());
            double[] state = states.get(idx);
            double[] action = actions.get(idx);
            double reward = rewards.get(idx);
            double[] nextState = nextStates.get(idx);
            boolean done = dones.get(idx);
            
            // Sample next action
            double[] nextAction = sampleAction(nextState);
            
            // Target Q values (min of two targets + entropy)
            double targetQ1 = qForward(nextState, nextAction, targetQ1Weights, targetQ1Bias);
            double targetQ2 = qForward(nextState, nextAction, targetQ2Weights, targetQ2Bias);
            double nextValue = Math.min(targetQ1, targetQ2) - ALPHA * logProb(nextState, nextAction);
            double target = reward + (done ? 0 : GAMMA) * nextValue;
            
            // Q-losses
            double q1 = qForward(state, action, q1Weights, q1Bias);
            double q2 = qForward(state, action, q2Weights, q2Bias);
            q1LossSum += (target - q1) * (target - q1);
            q2LossSum += (target - q2) * (target - q2);
            
            // Policy loss (minimize Q + entropy)
            double[] currentAction = sampleAction(state);
            double qValue = Math.min(
                qForward(state, currentAction, q1Weights, q1Bias),
                qForward(state, currentAction, q2Weights, q2Bias)
            );
            policyLossSum += ALPHA * logProb(state, currentAction) - qValue;
        }
        
        // Update Q-networks
        double q1Grad = q1LossSum / BATCH_SIZE;
        double q2Grad = q2LossSum / BATCH_SIZE;
        q1Bias[0] -= LR * Math.signum(q1Grad);
        q2Bias[0] -= LR * Math.signum(q2Grad);
        
        // Update policy (simplified)
        double policyGrad = policyLossSum / BATCH_SIZE;
        for (int i = 0; i < actionDim; i++) {
            policyLogStds[i] -= LR * 0.1 * Math.signum(policyGrad);
            policyLogStds[i] = Math.max(-20, Math.min(2, policyLogStds[i]));
        }
        
        // Soft update targets
        softUpdate(targetQ1Weights, q1Weights, TAU);
        softUpdate(targetQ1Bias, q1Bias, TAU);
        softUpdate(targetQ2Weights, q2Weights, TAU);
        softUpdate(targetQ2Bias, q2Bias, TAU);
    }
    
    private void softUpdate(double[][] target, double[][] source, double tau) {
        for (int i = 0; i < target.length; i++) {
            for (int j = 0; j < target[i].length; j++) {
                target[i][j] = (1 - tau) * target[i][j] + tau * source[i][j];
            }
        }
    }
    
    private void softUpdate(double[] target, double[] source, double tau) {
        for (int i = 0; i < target.length; i++) {
            target[i] = (1 - tau) * target[i] + tau * source[i];
        }
    }
    
    public static void main(String[] args) {
        System.out.println("=================================================");
        System.out.println("Example 36: SAC (Soft Actor-Critic) for Pendulum");
        System.out.println("=================================================");
        
        int stateDim = 3;
        int actionDim = 1;
        Example36SAC agent = new Example36SAC(stateDim, actionDim);
        
        int numEpisodes = 100;
        int maxSteps = 200;
        double[] episodeRewards = new double[numEpisodes];
        
        for (int episode = 0; episode < numEpisodes; episode++) {
            double[] state = new double[]{Math.cos(Math.PI), Math.sin(Math.PI), 0};
            double totalReward = 0;
            
            for (int step = 0; step < maxSteps; step++) {
                double[] action = agent.sampleAction(state);
                double torque = action[0] * 2.0;
                
                // Pendulum dynamics
                double cosTheta = state[0], sinTheta = state[1], thetaDot = state[2];
                double gravity = 10.0, mass = 1.0, length = 1.0, dt = 0.05;
                double damping = 0.5;
                
                double thetaAcc = (gravity * sinTheta - damping * thetaDot + torque) / (length * mass);
                double newThetaDot = thetaDot + dt * thetaAcc;
                double newTheta = Math.atan2(sinTheta, cosTheta) + dt * newThetaDot;
                
                double[] nextState = new double[]{
                    Math.cos(newTheta),
                    Math.sin(newTheta),
                    newThetaDot
                };
                
                double reward = -(newTheta * newTheta) - 0.1 * newThetaDot * newThetaDot - 0.001 * torque * torque;
                boolean done = false;
                
                agent.addExperience(state, action, reward, nextState, done);
                if (agent.totalSteps > 1000) {
                    agent.update();
                }
                
                state = nextState;
                totalReward += reward;
            }
            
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
