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
 * Example 39: HER (Hindsight Experience Replay)
 * 
 * HER addresses sparse reward problems by relabeling failed experiences
 * as successful ones with a different (achieved) goal. The key insight:
 * "I didn't reach the desired goal, but I did reach THIS goal."
 * 
 * Works with any off-policy algorithm (DDPG, TD3, SAC).
 * 
 * Reference: "Hindsight Experience Replay" - Andrychowicz et al. 2018
 */
public class Example39HER {
    
    private static final double GAMMA = 0.99;
    private static final double TAU = 0.005;
    private static final double LR = 1e-3;
    private static final int BATCH_SIZE = 32;
    private static final int BUFFER_SIZE = 100000;
    private static final int STRATEGY_FUTURE = 4; // Replay K future states
    
    private final int stateDim;
    private final int actionDim;
    private final Random random;
    
    // Replay buffer
    private List<Experience> buffer;
    private List<Experience> episodeBuffer;
    
    // Actor-Critic networks
    private double[][] actorWeights;
    private double[] actorBias;
    private double[][] criticWeights;
    private double[] criticBias;
    private double[][] targetActorWeights;
    private double[] targetActorBias;
    private double[][] targetCriticWeights;
    private double[] targetCriticBias;
    
    private int totalSteps = 0;
    
    // Goal (for this simplified example, goal = desired position)
    private double goalPosition = 0.5;
    
    public Example39HER(int stateDim, int actionDim) {
        this.stateDim = stateDim;
        this.actionDim = actionDim;
        this.random = new Random(42);
        this.buffer = new ArrayList<>();
        this.episodeBuffer = new ArrayList<>();
        
        this.actorWeights = new double[actionDim][stateDim];
        this.actorBias = new double[actionDim];
        this.criticWeights = new double[1][stateDim + actionDim];
        this.criticBias = new double[1];
        this.targetActorWeights = new double[actionDim][stateDim];
        this.targetActorBias = new double[actionDim];
        this.targetCriticWeights = new double[1][stateDim + actionDim];
        this.targetCriticBias = new double[1];
        
        initWeights();
    }
    
    private void initWeights() {
        for (int i = 0; i < actionDim; i++) {
            for (int j = 0; j < stateDim; j++) {
                actorWeights[i][j] = (random.nextDouble() - 0.5) * 0.01;
                targetActorWeights[i][j] = actorWeights[i][j];
            }
        }
        for (int i = 0; i < stateDim + actionDim; i++) {
            criticWeights[0][i] = (random.nextDouble() - 0.5) * 0.01;
            targetCriticWeights[0][i] = criticWeights[0][i];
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
    
    public double criticForward(double[] state, double[] action, double[][] weights, double[] bias) {
        double[] input = new double[stateDim + actionDim];
        System.arraycopy(state, 0, input, 0, stateDim);
        System.arraycopy(action, 0, input, stateDim, actionDim);
        
        double q = bias[0];
        for (int i = 0; i < input.length; i++) {
            q += weights[0][i] * input[i];
        }
        return q;
    }
    
    /**
     * Check if goal is achieved (distance < threshold).
     */
    public boolean isGoalAchieved(double position, double goal) {
        return Math.abs(position - goal) < 0.05;
    }
    
    /**
     * Compute reward based on achieved vs desired goal.
     */
    public double computeReward(double position, double goal) {
        return isGoalAchieved(position, goal) ? 0.0 : -1.0;
    }
    
    public double[] getAction(double[] state) {
        return actorForward(state);
    }
    
    /**
     * Add experience to episode buffer.
     */
    public void addExperience(double[] state, double[] action, double reward, 
                            double[] nextState, boolean done, double achievedGoal) {
        episodeBuffer.add(new Experience(state, action, reward, nextState, done, achievedGoal));
        
        if (buffer.size() >= BUFFER_SIZE) {
            buffer.remove(0);
        }
        buffer.add(new Experience(state, action, reward, nextState, done, achievedGoal));
        
        totalSteps++;
    }
    
    /**
     * HER relabeling: replay experiences with achieved goals.
     */
    public void finishEpisode() {
        int episodeLength = episodeBuffer.size();
        
        // Original replay (with desired goal)
        for (Experience exp : episodeBuffer) {
            // Already added during episode
        }
        
        // HER: replay with future achieved goals
        for (int t = 0; t < episodeLength; t++) {
            Experience exp = episodeBuffer.get(t);
            
            // Sample K future states from this episode
            for (int k = 0; k < STRATEGY_FUTURE; k++) {
                int futureIdx = t + random.nextInt(Math.max(1, episodeLength - t));
                if (futureIdx < episodeLength) {
                    double futureGoal = episodeBuffer.get(futureIdx).achievedGoal;
                    
                    // Relabel with achieved goal
                    double newReward = computeReward(exp.nextState()[0], futureGoal);
                    boolean newDone = isGoalAchieved(exp.nextState()[0], futureGoal);
                    
                    Experience relabeled = new Experience(
                        exp.state(), exp.action(), newReward, exp.nextState(), newDone, futureGoal
                    );
                    
                    if (buffer.size() < BUFFER_SIZE) {
                        buffer.add(relabeled);
                    }
                }
            }
        }
        
        episodeBuffer.clear();
    }
    
    public void update() {
        if (buffer.size() < BATCH_SIZE) return;
        
        double criticLoss = 0;
        for (int i = 0; i < BATCH_SIZE; i++) {
            Experience exp = buffer.get(random.nextInt(buffer.size()));
            
            double[] targetAction = targetActorForward(exp.nextState());
            double targetQ = criticForward(exp.nextState(), targetAction, targetCriticWeights, targetCriticBias);
            double y = exp.reward() + (exp.done() ? 0 : GAMMA) * targetQ;
            
            double q = criticForward(exp.state(), exp.action(), criticWeights, criticBias);
            criticLoss += (y - q) * (y - q);
            
            criticBias[0] += LR * (y - q) * 0.01;
        }
        
        // Actor update
        double[] stateSample = buffer.get(random.nextInt(buffer.size())).state();
        double[] actionSample = actorForward(stateSample);
        double qValue = criticForward(stateSample, actionSample, criticWeights, criticBias);
        
        for (int i = 0; i < actionDim; i++) {
            for (int j = 0; j < stateDim; j++) {
                actorWeights[i][j] += LR * qValue * 0.001;
            }
        }
        
        // Soft update
        softUpdate(targetActorWeights, actorWeights, TAU);
        softUpdate(targetActorBias, actorBias, TAU);
        softUpdate(targetCriticWeights, criticWeights, TAU);
        softUpdate(targetCriticBias, criticBias, TAU);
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
        System.out.println("Example 39: HER (Hindsight Experience Replay)");
        System.out.println("=================================================");
        
        // Simplified FetchReach-like environment: 1D position control
        int stateDim = 2;  // [position, velocity]
        int actionDim = 1; // force
        Example39HER agent = new Example39HER(stateDim, actionDim);
        
        int numEpisodes = 50;
        int maxSteps = 50;
        double[] episodeRewards = new double[numEpisodes];
        int[] successCount = new int[numEpisodes];
        
        Random rand = new Random(42);
        for (int episode = 0; episode < numEpisodes; episode++) {
            double position = (rand.nextDouble() - 0.5) * 2; // Random start in [-1, 1]
            double velocity = 0;
            double totalReward = 0;
            double achievedGoal = position;
            
            for (int step = 0; step < maxSteps; step++) {
                double[] state = new double[]{position, velocity};
                
                double[] action = agent.getAction(state);
                double force = action[0] * 2.0;
                
                // Simple 1D dynamics
                double dt = 0.1;
                velocity += force * dt;
                position += velocity * dt;
                position = Math.max(-1.5, Math.min(1.5, position));
                velocity *= 0.95; // Damping
                
                double[] nextState = new double[]{position, velocity};
                double reward = agent.computeReward(position, agent.goalPosition);
                boolean done = agent.isGoalAchieved(position, agent.goalPosition);
                
                // Track achieved goal (furthest position reached)
                if (Math.abs(position - agent.goalPosition) < Math.abs(achievedGoal - agent.goalPosition)) {
                    achievedGoal = position;
                }
                
                agent.addExperience(state, action, reward, nextState, done, achievedGoal);
                
                if (agent.totalSteps > 100) {
                    agent.update();
                }
                
                totalReward += reward;
                
                if (done) break;
            }
            
            // HER: add relabeled experiences
            agent.finishEpisode();
            
            episodeRewards[episode] = totalReward;
            successCount[episode] = agent.isGoalAchieved(position, agent.goalPosition) ? 1 : 0;
            
            if ((episode + 1) % 10 == 0) {
                int totalSuccess = 0;
                for (int i = Math.max(0, episode - 9); i <= episode; i++) {
                    totalSuccess += successCount[i];
                }
                double successRate = totalSuccess / 10.0 * 100;
                System.out.printf("Episode %d | Success Rate: %.0f%% | Buffer: %d%n", 
                    episode + 1, successRate, agent.buffer.size());
            }
        }
        
        System.out.println("\nTraining complete!");
    }
    
    public record Experience(double[] state, double[] action, double reward, 
                           double[] nextState, boolean done, double achievedGoal) {}
}
