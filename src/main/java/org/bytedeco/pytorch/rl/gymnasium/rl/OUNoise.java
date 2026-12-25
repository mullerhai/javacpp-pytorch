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
package org.bytedeco.pytorch.rl.gymnasium.rl;

import java.util.Random;

/**
 * Ornstein-Uhlenbeck Process for exploration in continuous control.
 * 
 * Used by DDPG, TD3, SAC for adding temporally correlated noise to actions.
 */
public class OUNoise {
    private final int dimension;
    private final double[] state;
    private final double mu;
    private final double theta;
    private final double sigma;
    private final Random random;

    public OUNoise(int dimension) {
        this(dimension, 0.0, 0.15, 0.2, new Random());
    }

    public OUNoise(int dimension, long seed) {
        this(dimension, 0.0, 0.15, 0.2, new Random(seed));
    }

    public OUNoise(int dimension, double mu, double theta, double sigma, Random random) {
        this.dimension = dimension;
        this.state = new double[dimension];
        this.mu = mu;
        this.theta = theta;
        this.sigma = sigma;
        this.random = random;
    }

    /**
     * Reset the noise state to mean (called at episode start).
     */
    public void reset() {
        for (int i = 0; i < dimension; i++) {
            state[i] = mu;
        }
    }

    /**
     * Get the next noise sample.
     */
    public double[] sample() {
        for (int i = 0; i < dimension; i++) {
            state[i] += theta * (mu - state[i]) + sigma * random.nextGaussian();
        }
        return state.clone();
    }

    public double[] getState() {
        return state.clone();
    }

    public void setState(double[] newState) {
        System.arraycopy(newState, 0, state, 0, Math.min(newState.length, dimension));
    }
}
