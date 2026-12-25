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
 * Example 33: PPO (Proximal Policy Optimization) for Continuous Control
 * 
 * PPO is a policy gradient algorithm that uses a clipped surrogate objective
 * to prevent destructively large policy updates. Based on Schulman et al. 2017.
 * 
 * Key features:
 * - Clipped probability ratio: clip(r(θ), 1-ε, 1+ε)
 * - Multiple epochs of mini-batch updates
 * - Generalized Advantage Estimation (GAE)
 * 
 * Reference: "Proximal Policy Optimization Algorithms" - Schulman et al. 2017
 */
public class Example33PPOContinuous {
    
    // PPO Hyperparameters
    private static final double GAMMA = 0.99f;           // Discount factor
    private static final double LAMBDA = 0.95f;           // GAE parameter
    private static final double EPSILON = 0.2f;           // Clip range
    private static final double VALUE_COEF = 0.5f;       // Value loss coefficient
    private static final double ENTROPY_COEF = 0.01f;     // Entropy bonus
    private static final double LEARNING_RATE = 3e-4f;
    private static final int HORIZON = 2048;              // Steps per epoch
    private static final int MINIBATCH_SIZE = 64;
    private static final int EPOCHS = 10;
    
    private final int stateDim;
    private final int actionDim;
    private final Random random;
    
    // Policy network parameters (simplified linear policy)
    private double[] policyLogStd;  // Log standard deviation
    private double[][] policyW;     // Policy weights: stateDim -> actionDim
    
    // Value network parameters
    private double[][] valueW;      // Value weights: stateDim -> 1
    
    public Example33PPOContinuous(int stateDim, int actionDim) {
        this.stateDim = stateDim;
        this.actionDim = actionDim;
        this.random = new Random(42);
        
        // Initialize policy with small random weights
        this.policyLogStd = new double[actionDim];
        this.policyW = new double[actionDim][stateDim];
        for (int i = 0; i < actionDim; i++) {
            policyLogStd[i] = 0.0; // log(1.0)
            for (int j = 0; j < stateDim; j++) {
                policyW[i][j] = (random.nextDouble() - 0.5) * 0.01;
            }
        }
        
        // Initialize value network
        this.valueW = new double[1][stateDim];
        for (int j = 0; j < stateDim; j++) {
            valueW[0][j] = 0.0;
        }
    }
    
    /**
     * Get action probabilities (mean and std) for a state.
     */
    public ActionDistribution getActionDistribution(double[] state) {
        double[] mean = new double[actionDim];
        for (int i = 0; i < actionDim; i++) {
            mean[i] = 0;
            for (int j = 0; j < stateDim; j++) {
                mean[i] += policyW[i][j] * state[j];
            }
            // Squash to [-1, 1] with tanh
            mean[i] = Math.tanh(mean[i]);
        }
        
        double[] logStd = policyLogStd.clone();
        return new ActionDistribution(mean, logStd);
    }
    
    /**
     * Sample action from policy.
     */
    public double[] sampleAction(double[] state) {
        ActionDistribution dist = getActionDistribution(state);
        double[] action = new double[actionDim];
        
        for (int i = 0; i < actionDim; i++) {
            double std = Math.exp(Math.max(-20, Math.min(2, dist.logStd()[i])));
            double noise = std * random.nextGaussian();
            action[i] = Math.max(-1, Math.min(1, dist.mean()[i] + noise));
        }
        return action;
    }
    
    /**
     * Compute log probability of action under current policy.
     */
    public double logProb(double[] state, double[] action, ActionDistribution dist) {
        double logProb = 0;
        for (int i = 0; i < actionDim; i++) {
            double std = Math.exp(Math.max(-20, Math.min(2, dist.logStd()[i])));
            double diff = action[i] - dist.mean()[i];
            // log N(a|μ,σ) = -0.5 * log(2π) - log(σ) - 0.5 * (a-μ)²/σ²
            logProb += -0.5 * Math.log(2 * Math.PI) - Math.log(std) - 0.5 * diff * diff / (std * std);
        }
        return logProb;
    }
    
    /**
     * Compute value estimate for a state.
     */
    public double computeValue(double[] state) {
        double value = 0;
        for (int j = 0; j < stateDim; j++) {
            value += valueW[0][j] * state[j];
        }
        return value;
    }
    
    /**
     * Compute Generalized Advantage Estimation.
     */
    public double[] computeGAE(List<double[]> states, List<Double> rewards, 
                               List<Boolean> dones, double lastValue) {
        int T = states.size();
        double[] advantages = new double[T];
        double[] returns = new double[T];
        
        double advantage = 0;
        for (int t = T - 1; t >= 0; t--) {
            double nextValue = (t == T - 1) ? lastValue : computeValue(states.get(t + 1));
            double delta = rewards.get(t) + GAMMA * (dones.get(t) ? 0 : nextValue) 
                          - computeValue(states.get(t));
            advantage = delta + GAMMA * LAMBDA * (dones.get(t) ? 0 : advantage);
            advantages[t] = advantage;
            returns[t] = advantages[t] + computeValue(states.get(t));
        }
        
        return advantages;
    }
    
    /**
     * PPO update step.
     */
    public void update(List<double[]> states, List<double[]> actions, 
                      List<Double> logProbsOld, List<Double> advantages, 
                      List<Double> returns) {
        int batchSize = states.size();
        int numMinibatches = batchSize / MINIBATCH_SIZE;
        
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            // Shuffle indices
            List<Integer> indices = new ArrayList<>();
            for (int i = 0; i < batchSize; i++) indices.add(i);
            java.util.Collections.shuffle(indices, random);
            
            for (int mb = 0; mb < numMinibatches; mb++) {
                // Sample minibatch
                List<double[]> mbStates = new ArrayList<>();
                List<double[]> mbActions = new ArrayList<>();
                List<Double> mbLogProbsOld = new ArrayList<>();
                List<Double> mbAdvantages = new ArrayList<>();
                
                int start = mb * MINIBATCH_SIZE;
                for (int i = 0; i < MINIBATCH_SIZE; i++) {
                    int idx = indices.get(start + i);
                    mbStates.add(states.get(idx));
                    mbActions.add(actions.get(idx));
                    mbLogProbsOld.add(logProbsOld.get(idx));
                    mbAdvantages.add(advantages.get(idx));
                }
                
                // Normalize advantages
                double mean = mbAdvantages.stream().mapToDouble(Double::doubleValue).average().orElse(0);
                double std = Math.sqrt(mbAdvantages.stream()
                    .mapToDouble(a -> (a - mean) * (a - mean)).average().orElse(1));
                std = Math.max(std, 1e-8);
                
                // Compute gradients (simplified)
                double policyLoss = 0;
                double valueLoss = 0;
                
                for (int i = 0; i < MINIBATCH_SIZE; i++) {
                    double[] state = mbStates.get(i);
                    double[] action = mbActions.get(i);
                    double logProbOld = mbLogProbsOld.get(i);
                    double advantage = (mbAdvantages.get(i) - mean) / std;
                    
                    // Get current policy distribution
                    ActionDistribution dist = getActionDistribution(state);
                    double logProbNew = logProb(state, action, dist);
                    
                    // PPO clipped objective
                    double ratio = Math.exp(logProbNew - logProbOld);
                    double surr1 = ratio * advantage;
                    double surr2 = Math.max(1 - EPSILON, Math.min(1 + EPSILON, ratio)) * advantage;
                    policyLoss += -Math.min(surr1, surr2);
                    
                    // Value loss
                    double valuePred = computeValue(state);
                    double valueTarget = returns.get(i);
                    valueLoss += 0.5 * (valuePred - valueTarget) * (valuePred - valueTarget);
                }
                
                policyLoss /= MINIBATCH_SIZE;
                valueLoss /= MINIBATCH_SIZE;
                
                // Simple gradient update
                double lr = LEARNING_RATE * (1.0 - (double) epoch / EPOCHS);
                double policyGrad = policyLoss / Math.max(1, Math.abs(policyLoss));
                double valueGrad = valueLoss / Math.max(1, Math.abs(valueLoss));
                
                for (int i = 0; i < actionDim; i++) {
                    policyLogStd[i] -= lr * policyGrad * 0.1;
                    policyLogStd[i] = Math.max(-20, Math.min(2, policyLogStd[i]));
                    for (int j = 0; j < stateDim; j++) {
                        policyW[i][j] -= lr * policyGrad * (actions.get(i)[j] - policyW[i][j]) * 0.01;
                    }
                }
                
                for (int j = 0; j < stateDim; j++) {
                    valueW[0][j] -= lr * valueGrad * 0.5;
                }
            }
        }
    }
    
    public static void main(String[] args) {
        System.out.println("=================================================");
        System.out.println("Example 33: PPO for Continuous Control (CartPole)");
        System.out.println("=================================================");
        
        int stateDim = 4;  // CartPole: position, velocity, angle, angular velocity
        int actionDim = 1; // Continuous force
        Example33PPOContinuous agent = new Example33PPOContinuous(stateDim, actionDim);
        
        int numEpisodes = 100;
        int maxSteps = 500;
        double[] episodeRewards = new double[numEpisodes];
        
        for (int episode = 0; episode < numEpisodes; episode++) {
            List<double[]> states = new ArrayList<>();
            List<double[]> actions = new ArrayList<>();
            List<Double> rewards = new ArrayList<>();
            List<Boolean> dones = new ArrayList<>();
            List<Double> logProbsOld = new ArrayList<>();
            
            double[] state = new double[]{0, 0, 0, 0}; // Initial state
            double totalReward = 0;
            
            for (int step = 0; step < maxSteps; step++) {
                states.add(state.clone());
                
                // Get action
                double[] action = agent.sampleAction(state);
                ActionDistribution dist = agent.getActionDistribution(state);
                double logProb = agent.logProb(state, action, dist);
                logProbsOld.add(logProb);
                
                // Scale action to valid range for CartPole force
                double force = action[0] * 10.0; // Scale to [-10, 10]
                actions.add(new double[]{force});
                
                // Simulate step
                double x = state[0], v = state[1], theta = state[2], omega = state[3];
                double forceMag = force > 0 ? 1 : -1;
                double gravity = 9.8, massCart = 1.0, massPole = 0.1, totalMass = massCart + massPole;
                double length = 0.5, polemassLength = massPole * length;
                
                double temp = (forceMag + polemassLength * omega * omega * Math.sin(theta)) / totalMass;
                double thetaAcc = (gravity * Math.sin(theta) - Math.cos(theta) * temp)
                        / (length * (4.0/3.0 - massPole * Math.cos(theta) * Math.cos(theta) / totalMass));
                double xAcc = temp - polemassLength * thetaAcc * Math.cos(theta) / totalMass;
                
                state[0] += 0.02 * v;
                state[1] += 0.02 * xAcc;
                state[2] += 0.02 * omega;
                state[3] += 0.02 * thetaAcc;
                
                // Reward
                double reward = 1.0;
                boolean done = Math.abs(state[0]) > 2.4 || Math.abs(state[2]) > Math.PI / 12;
                
                rewards.add(reward);
                dones.add(done);
                totalReward += reward;
                
                if (done) break;
            }
            
            // Compute GAE
            double lastValue = agent.computeValue(state);
            double[] advantages = agent.computeGAE(states, rewards, dones, lastValue);
            
            // Update policy
            List<Double> advantagesList = new ArrayList<>();
            List<Double> returnsList = new ArrayList<>();
            for (int i = 0; i < states.size(); i++) {
                advantagesList.add(advantages[i]);
                returnsList.add(advantages[i] + agent.computeValue(states.get(i)));
            }
            
            agent.update(states, actions, logProbsOld, advantagesList, returnsList);
            
            episodeRewards[episode] = totalReward;
            
            if ((episode + 1) % 10 == 0) {
                double avgReward = 0;
                for (int i = Math.max(0, episode - 9); i <= episode; i++) {
                    avgReward += episodeRewards[i];
                }
                avgReward /= 10;
                System.out.printf("Episode %d | Avg Reward (last 10): %.1f%n", episode + 1, avgReward);
                
                if (avgReward >= 450) {
                    System.out.println("Solved! Average reward >= 450");
                    break;
                }
            }
        }
        
        System.out.println("\nTraining complete!");
    }
    
    public record ActionDistribution(double[] mean, double[] logStd) {}
}
