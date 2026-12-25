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

import org.bytedeco.pytorch.rl.gymnasium.rl.OUNoise;

/**
 * Example 35: TD3 (Twin Delayed DDPG) for Continuous Control
 * 
 * TD3 addresses function approximation error in DDPG by:
 * 1. Clipped Double Q-learning: use minimum of two critics
 * 2. Delayed policy updates: update policy less frequently than critics
 * 3. Target policy smoothing: add noise to target actions
 * 
 * Reference: "Addressing Function Approximation Error in Actor-Critic Methods" - Fujimoto et al. 2018
 */
public class Example35TD3 {
    
    // Hyperparameters
    private static final double GAMMA = 0.99;
    private static final double TAU = 0.005;
    private static final double LR = 1e-3;
    private static final int BATCH_SIZE = 64;
    private static final int POLICY_DELAY = 2;
    private static final int BUFFER_SIZE = 50000;
    
    private final int stateDim;
    private final int actionDim;
    private final Random random;
    private final OUNoise ouNoise;
    
    // Experience buffer
    private List<double[]> states;
    private List<double[]> actions;
    private List<Double> rewards;
    private List<double[]> nextStates;
    private List<Boolean> dones;
    private int bufferIdx;
    
    // Actor (Policy) parameters
    private double[][] actorWeights;
    private double[] actorBias;
    
    // Critics (Two Q-networks)
    private double[][] critic1Weights;
    private double[] critic1Bias;
    private double[][] critic2Weights;
    private double[] critic2Bias;
    
    // Target networks
    private double[][] targetActorWeights;
    private double[] targetActorBias;
    private double[][] targetCritic1Weights;
    private double[] targetCritic1Bias;
    private double[][] targetCritic2Weights;
    private double[] targetCritic2Bias;
    
    private int totalSteps = 0;
    private int criticUpdates = 0;
    
    public Example35TD3(int stateDim, int actionDim) {
        this.stateDim = stateDim;
        this.actionDim = actionDim;
        this.random = new Random(42);
        this.ouNoise = new OUNoise(actionDim, 42);
        
        this.states = new ArrayList<>();
        this.actions = new ArrayList<>();
        this.rewards = new ArrayList<>();
        this.nextStates = new ArrayList<>();
        this.dones = new ArrayList<>();
        
        actorWeights = new double[actionDim][stateDim];
        actorBias = new double[actionDim];
        
        critic1Weights = new double[1][stateDim + actionDim];
        critic1Bias = new double[1];
        critic2Weights = new double[1][stateDim + actionDim];
        critic2Bias = new double[1];
        
        targetActorWeights = new double[actionDim][stateDim];
        targetActorBias = new double[actionDim];
        targetCritic1Weights = new double[1][stateDim + actionDim];
        targetCritic1Bias = new double[1];
        targetCritic2Weights = new double[1][stateDim + actionDim];
        targetCritic2Bias = new double[1];
        
        initWeights();
    }
    
    private void initWeights() {
        for (int i = 0; i < actionDim; i++) {
            for (int j = 0; j < stateDim; j++) {
                double w = (random.nextDouble() - 0.5) * Math.sqrt(2.0 / stateDim);
                actorWeights[i][j] = w;
                targetActorWeights[i][j] = w;
            }
        }
        
        for (int i = 0; i < stateDim + actionDim; i++) {
            double w = (random.nextDouble() - 0.5) * Math.sqrt(2.0 / (stateDim + actionDim));
            critic1Weights[0][i] = w;
            targetCritic1Weights[0][i] = w;
            critic2Weights[0][i] = w;
            targetCritic2Weights[0][i] = w;
        }
    }
    
    public double[] actorForward(double[] state) {
        double[] action = new double[actionDim];
        for (int i = 0; i < actionDim; i++) {
            action[i] = actorBias[i];
            for (int j = 0; j < stateDim; j++) {
                action[i] += actorWeights[i][j] * state[j];
            }
            action[i] = Math.tanh(action[i]);
        }
        return action;
    }
    
    public double criticForward(double[] state, double[] action, double[][] weights, double[] bias) {
        double[] input = new double[stateDim + actionDim];
        System.arraycopy(state, 0, input, 0, stateDim);
        System.arraycopy(action, 0, input, stateDim, actionDim);
        
        double q = bias[0];
        for (int i = 0; i < stateDim + actionDim; i++) {
            q += weights[0][i] * input[i];
        }
        return q;
    }
    
    public double[] targetActorForward(double[] state) {
        double[] action = new double[actionDim];
        for (int i = 0; i < actionDim; i++) {
            action[i] = targetActorBias[i];
            for (int j = 0; j < stateDim; j++) {
                action[i] += targetActorWeights[i][j] * state[j];
            }
            action[i] = Math.tanh(action[i]);
        }
        return action;
    }
    
    public double[] getAction(double[] state, boolean addNoise) {
        double[] action = actorForward(state);
        if (addNoise) {
            double[] noise = ouNoise.sample();
            for (int i = 0; i < actionDim; i++) {
                action[i] = Math.max(-1, Math.min(1, action[i] + noise[i] * 0.1));
            }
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
        
        // Sample batch
        double[] critic1Losses = new double[BATCH_SIZE];
        double[] critic2Losses = new double[BATCH_SIZE];
        double[] actorLosses = new double[BATCH_SIZE];
        
        for (int i = 0; i < BATCH_SIZE; i++) {
            int idx = random.nextInt(states.size());
            double[] state = states.get(idx);
            double[] action = actions.get(idx);
            double reward = rewards.get(idx);
            double[] nextState = nextStates.get(idx);
            boolean done = dones.get(idx);
            
            // Target action with smoothing noise
            double[] targetAction = targetActorForward(nextState);
            double[] noise = ouNoise.sample();
            for (int j = 0; j < actionDim; j++) {
                targetAction[j] += 0.2 * noise[j];
                targetAction[j] = Math.max(-1, Math.min(1, targetAction[j]));
            }
            
            // Target Q values
            double targetQ1 = criticForward(nextState, targetAction, targetCritic1Weights, targetCritic1Bias);
            double targetQ2 = criticForward(nextState, targetAction, targetCritic2Weights, targetCritic2Bias);
            double targetQ = Math.min(targetQ1, targetQ2);
            double target = reward + (done ? 0 : GAMMA) * targetQ;
            
            // Critic losses
            double q1 = criticForward(state, action, critic1Weights, critic1Bias);
            double q2 = criticForward(state, action, critic2Weights, critic2Bias);
            critic1Losses[i] = (target - q1) * (target - q1);
            critic2Losses[i] = (target - q2) * (target - q2);
            
            // Actor loss (simplified)
            double[] currentAction = actorForward(state);
            actorLosses[i] = -criticForward(state, currentAction, critic1Weights, critic1Bias);
        }
        
        // Update critics
        for (int i = 0; i < stateDim + actionDim; i++) {
            double grad1 = 0, grad2 = 0;
            for (int j = 0; j < BATCH_SIZE; j++) {
                grad1 += critic1Losses[j];
                grad2 += critic2Losses[j];
            }
            double lr1 = LR / BATCH_SIZE;
            critic1Bias[0] -= lr1 * Math.signum(grad1);
            critic2Bias[0] -= lr1 * Math.signum(grad2);
        }
        
        criticUpdates++;
        
        // Delayed policy update
        if (criticUpdates % POLICY_DELAY == 0) {
            for (int i = 0; i < actionDim; i++) {
                for (int j = 0; j < stateDim; j++) {
                    double grad = 0;
                    for (int k = 0; k < BATCH_SIZE; k++) {
                        grad += actorLosses[k];
                    }
                    actorWeights[i][j] -= LR * grad / BATCH_SIZE * 0.001;
                }
            }
            
            // Soft update targets
            softUpdate(targetCritic1Weights, critic1Weights, TAU);
            softUpdate(targetCritic1Bias, critic1Bias, TAU);
            softUpdate(targetCritic2Weights, critic2Weights, TAU);
            softUpdate(targetCritic2Bias, critic2Bias, TAU);
            softUpdate(targetActorWeights, actorWeights, TAU);
            softUpdate(targetActorBias, actorBias, TAU);
        }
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
    
    public OUNoise ouNoise() {
        return ouNoise;
    }
    
    public static void main(String[] args) {
        System.out.println("=================================================");
        System.out.println("Example 35: TD3 (Twin Delayed DDPG) for Pendulum");
        System.out.println("=================================================");
        
        int stateDim = 3;
        int actionDim = 1;
        Example35TD3 agent = new Example35TD3(stateDim, actionDim);
        
        int numEpisodes = 100;
        int maxSteps = 200;
        double[] episodeRewards = new double[numEpisodes];
        
        for (int episode = 0; episode < numEpisodes; episode++) {
            double[] state = new double[]{Math.cos(Math.PI), Math.sin(Math.PI), 0};
            double totalReward = 0;
            agent.ouNoise().reset();
            
            for (int step = 0; step < maxSteps; step++) {
                double[] action = agent.getAction(state, true);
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
