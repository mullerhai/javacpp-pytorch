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
 * Example 37: NAF (Normalized Advantage Functions) for Continuous Control
 * 
 * NAF is a Q-function decomposition that enables efficient continuous control
 * with off-policy RL. The advantage function is quadratic in actions:
 * A(s,a') = -0.5 * (a' - mu(s))^T L(s) L(s)^T (a' - mu(s))
 * 
 * Reference: "Continuous Deep Q-Learning with Model-based Acceleration" - Gu et al. 2016
 */
public class Example37NAF {
    
    private static final double GAMMA = 0.99;
    private static final double TAU = 0.001;
    private static final double LR = 1e-3;
    private static final int BATCH_SIZE = 32;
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
    
    // Q-network parameters
    private double[] qBias; // V(s) value
    
    // Advantage network: A(s,a) = -0.5 * (a - mu)^T P * (a - mu)
    // mu(s) = linear function
    // P(s) = L(s) * L(s)^T where L is lower triangular
    
    // For simplicity: diagonal P approximation
    private double[] muWeights; // [actionDim][stateDim]
    private double[] pDiag;     // Precision diagonal
    
    // Target networks
    private double[] targetQBias;
    private double[] targetMuWeights;
    private double[] targetPDiag;
    
    private int totalSteps = 0;
    
    public Example37NAF(int stateDim, int actionDim) {
        this.stateDim = stateDim;
        this.actionDim = actionDim;
        this.random = new Random(42);
        
        this.states = new ArrayList<>();
        this.actions = new ArrayList<>();
        this.rewards = new ArrayList<>();
        this.nextStates = new ArrayList<>();
        this.dones = new ArrayList<>();
        
        this.muWeights = new double[stateDim]; // Simplified: scalar mu
        this.pDiag = new double[actionDim];
        this.qBias = new double[1];
        this.targetQBias = new double[1];
        this.targetMuWeights = new double[stateDim];
        this.targetPDiag = new double[actionDim];
    }
    
    /**
     * Compute mean action.
     */
    public double[] computeMu(double[] state) {
        double[] mu = new double[actionDim];
        for (int i = 0; i < actionDim; i++) {
            mu[i] = 0;
            for (int j = 0; j < stateDim; j++) {
                mu[i] += muWeights[j] * state[j];
            }
            mu[i] = Math.tanh(mu[i]);
        }
        return mu;
    }
    
    /**
     * Compute Q-value using NAF decomposition.
     */
    public double computeQ(double[] state, double[] action) {
        double[] mu = computeMu(state);
        double advantage = 0;
        for (int i = 0; i < actionDim; i++) {
            double diff = action[i] - mu[i];
            advantage -= 0.5 * pDiag[i] * diff * diff;
        }
        return qBias[0] + advantage;
    }
    
    /**
     * Get action by maximizing Q (greedy).
     */
    public double[] getAction(double[] state) {
        return computeMu(state);
    }
    
    /**
     * Get action with noise for exploration.
     */
    public double[] getActionWithNoise(double[] state) {
        double[] action = getAction(state);
        for (int i = 0; i < actionDim; i++) {
            action[i] += (random.nextDouble() - 0.5) * 0.1;
            action[i] = Math.max(-1, Math.min(1, action[i]));
        }
        return action;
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
        
        double loss = 0;
        for (int i = 0; i < BATCH_SIZE; i++) {
            int idx = random.nextInt(states.size());
            double[] state = states.get(idx);
            double[] action = actions.get(idx);
            double reward = rewards.get(idx);
            double[] nextState = nextStates.get(idx);
            boolean done = dones.get(idx);
            
            // Target: r + gamma * V(s')
            double[] nextAction = getAction(nextState);
            double nextQ = computeQ(nextState, nextAction);
            double target = reward + (done ? 0 : GAMMA) * nextQ;
            
            // Current Q
            double q = computeQ(state, action);
            loss += (target - q) * (target - q);
            
            // Simplified gradient update
            double error = target - q;
            qBias[0] += LR * error * 0.1;
            for (int j = 0; j < stateDim; j++) {
                muWeights[j] += LR * error * action[0] * state[j] * 0.01;
            }
        }
        
        // Soft update targets
        targetQBias[0] = (1 - TAU) * targetQBias[0] + TAU * qBias[0];
        for (int j = 0; j < stateDim; j++) {
            targetMuWeights[j] = (1 - TAU) * targetMuWeights[j] + TAU * muWeights[j];
        }
    }
    
    public static void main(String[] args) {
        System.out.println("=================================================");
        System.out.println("Example 37: NAF for Pendulum");
        System.out.println("=================================================");
        
        int stateDim = 3;
        int actionDim = 1;
        Example37NAF agent = new Example37NAF(stateDim, actionDim);
        
        int numEpisodes = 100;
        int maxSteps = 200;
        double[] episodeRewards = new double[numEpisodes];
        
        for (int episode = 0; episode < numEpisodes; episode++) {
            double[] state = new double[]{Math.cos(Math.PI), Math.sin(Math.PI), 0};
            double totalReward = 0;
            
            for (int step = 0; step < maxSteps; step++) {
                double[] action = agent.getActionWithNoise(state);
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
                if (agent.totalSteps > 500) {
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
