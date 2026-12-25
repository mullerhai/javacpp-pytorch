/*
 * Example 41: Q-Learning for Pendulum (Discretized)
 */
package org.bytedeco.pytorch.rl.gymnasium.examples;

import java.util.*;

public class Example41DDPG {
    
    private static final double GAMMA = 0.99;
    private static final double ALPHA = 0.1;
    private static final double EPSILON_MIN = 0.01;
    private static final double EPSILON_DECAY = 0.995;
    
    private static final int NUM_THETA_BINS = 12;
    private static final int NUM_OMEGA_BINS = 12;
    private static final int NUM_ACTIONS = 3;
    
    private final double[][][] qTable;
    private double epsilon = 1.0;
    
    public Example41DDPG() {
        qTable = new double[NUM_THETA_BINS][NUM_OMEGA_BINS][NUM_ACTIONS];
    }
    
    public int thetaBin(double theta) {
        while (theta > Math.PI) theta -= 2 * Math.PI;
        while (theta < -Math.PI) theta += 2 * Math.PI;
        int bin = (int) ((theta + Math.PI) / (2 * Math.PI) * NUM_THETA_BINS);
        return Math.max(0, Math.min(NUM_THETA_BINS - 1, bin));
    }
    
    public int omegaBin(double omega) {
        double maxOmega = 8.0;
        int bin = (int) ((omega + maxOmega) / (2 * maxOmega) * NUM_OMEGA_BINS);
        return Math.max(0, Math.min(NUM_OMEGA_BINS - 1, bin));
    }
    
    public int chooseAction(int tBin, int oBin, Random rand) {
        if (rand.nextDouble() < epsilon) {
            return rand.nextInt(NUM_ACTIONS);
        }
        double best = qTable[tBin][oBin][0];
        int bestA = 0;
        for (int a = 1; a < NUM_ACTIONS; a++) {
            if (qTable[tBin][oBin][a] > best) {
                best = qTable[tBin][oBin][a];
                bestA = a;
            }
        }
        return bestA;
    }
    
    public double getTorque(int action) {
        return (action - 1) * 2.0;
    }
    
    public void decayEpsilon() {
        epsilon = Math.max(EPSILON_MIN, epsilon * EPSILON_DECAY);
    }
    
    public void updateQ(int tBin, int oBin, int action, double reward, int newTBin, int newOBin) {
        double maxNextQ = 0;
        for (int a = 0; a < NUM_ACTIONS; a++) {
            maxNextQ = Math.max(maxNextQ, qTable[newTBin][newOBin][a]);
        }
        double tdError = reward + GAMMA * maxNextQ - qTable[tBin][oBin][action];
        qTable[tBin][oBin][action] += ALPHA * tdError;
    }
    
    public static void main(String[] args) {
        System.out.println("Example 41: Q-Learning for Pendulum");
        System.out.println("=====================================");
        
        Example41DDPG agent = new Example41DDPG();
        Random rand = new Random(42);
        
        int numEpisodes = 500;
        int maxSteps = 200;
        double[] rewards = new double[numEpisodes];
        
        for (int ep = 0; ep < numEpisodes; ep++) {
            double theta = Math.PI;
            double omega = 0;
            double totalR = 0;
            
            for (int step = 0; step < maxSteps; step++) {
                int tBin = agent.thetaBin(theta);
                int oBin = agent.omegaBin(omega);
                int action = agent.chooseAction(tBin, oBin, rand);
                double torque = agent.getTorque(action);
                
                double dt = 0.05;
                double g = 10.0, m = 1.0, l = 1.0, b = 0.5;
                double alpha = (g * Math.sin(theta) - b * omega + torque) / (m * l * l);
                omega += dt * alpha;
                theta += dt * omega;
                
                double r = -theta * theta - 0.1 * omega * omega;
                if (Math.abs(theta) < 0.1 && Math.abs(omega) < 0.1) r += 10;
                totalR += r;
                
                int newTBin = agent.thetaBin(theta);
                int newOBin = agent.omegaBin(omega);
                agent.updateQ(tBin, oBin, action, r, newTBin, newOBin);
                
                if (Math.abs(theta) < 0.1 && Math.abs(omega) < 0.1) break;
            }
            
            rewards[ep] = totalR;
            agent.decayEpsilon();
            
            if ((ep + 1) % 50 == 0) {
                double avgR = 0;
                for (int i = Math.max(0, ep - 49); i <= ep; i++) avgR += rewards[i];
                avgR /= 50;
                System.out.printf("Ep %4d | Avg Reward: %8.2f | Epsilon: %.3f%n", 
                    ep + 1, avgR, agent.epsilon);
            }
        }
        
        System.out.println("\n=== Test (Greedy) ===");
        double totalTestR = 0;
        for (int test = 0; test < 10; test++) {
            double theta = Math.PI;
            double omega = 0;
            double totalR = 0;
            
            for (int step = 0; step < 200; step++) {
                int tBin = agent.thetaBin(theta);
                int oBin = agent.omegaBin(omega);
                int action = agent.chooseAction(tBin, oBin, rand); // still uses epsilon=min
                double torque = agent.getTorque(action);
                
                double dt = 0.05;
                double g = 10.0, m = 1.0, l = 1.0, b = 0.5;
                double alpha = (g * Math.sin(theta) - b * omega + torque) / (m * l * l);
                omega += dt * alpha;
                theta += dt * omega;
                
                double r = -theta * theta - 0.1 * omega * omega;
                if (Math.abs(theta) < 0.1 && Math.abs(omega) < 0.1) r += 10;
                totalR += r;
                
                if (Math.abs(theta) < 0.1 && Math.abs(omega) < 0.1) break;
            }
            totalTestR += totalR;
            System.out.printf("Test %d: Reward = %.2f%n", test + 1, totalR);
        }
        System.out.printf("Average Test Reward: %.2f%n", totalTestR / 10);
        System.out.println("\nDone!");
    }
}
