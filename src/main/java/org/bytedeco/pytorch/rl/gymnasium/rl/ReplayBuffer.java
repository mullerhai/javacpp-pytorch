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

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Replay Buffer for off-policy RL algorithms.
 * 
 * Stores transitions and samples random batches for training.
 */
public class ReplayBuffer {
    private final int capacity;
    private final List<Object> states;
    private final List<Object> actions;
    private final List<Double> rewards;
    private final List<Object> nextStates;
    private final List<Boolean> dones;
    private final Random random;
    private int size;

    public ReplayBuffer(int capacity) {
        this(capacity, new Random());
    }

    public ReplayBuffer(int capacity, long seed) {
        this(capacity, new Random(seed));
    }

    public ReplayBuffer(int capacity, Random random) {
        this.capacity = capacity;
        this.states = new ArrayList<>(capacity);
        this.actions = new ArrayList<>(capacity);
        this.rewards = new ArrayList<>(capacity);
        this.nextStates = new ArrayList<>(capacity);
        this.dones = new ArrayList<>(capacity);
        this.random = random;
        this.size = 0;
    }

    public void add(Object state, Object action, double reward, Object nextState, boolean done) {
        if (size < capacity) {
            states.add(state);
            actions.add(action);
            rewards.add(reward);
            nextStates.add(nextState);
            dones.add(done);
        } else {
            int idx = size % capacity;
            states.set(idx, state);
            actions.set(idx, action);
            rewards.set(idx, reward);
            nextStates.set(idx, nextState);
            dones.set(idx, done);
        }
        size++;
    }

    public List<Transition> sample(int batchSize) {
        List<Transition> batch = new ArrayList<>(batchSize);
        for (int i = 0; i < batchSize; i++) {
            int idx = random.nextInt(Math.min(size, capacity));
            batch.add(new Transition(
                states.get(idx),
                actions.get(idx),
                rewards.get(idx),
                nextStates.get(idx),
                dones.get(idx)
            ));
        }
        return batch;
    }

    public int size() {
        return Math.min(size, capacity);
    }

    public boolean isFull() {
        return size >= capacity;
    }

    public void clear() {
        states.clear();
        actions.clear();
        rewards.clear();
        nextStates.clear();
        dones.clear();
        size = 0;
    }

    public record Transition(Object state, Object action, double reward, Object nextState, boolean done) {}
}
