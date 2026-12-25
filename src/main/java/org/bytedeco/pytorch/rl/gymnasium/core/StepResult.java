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
package org.bytedeco.pytorch.rl.gymnasium.core;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * StepResult record representing the return value of an environment step.
 *
 * Contains all information returned by the step() method:
 * <ul>
 *   <li>observation - The next observation</li>
 *   <li>reward - The reward for taking the action</li>
 *   <li>terminated - Whether the episode terminated (MDP-defined)</li>
 *   <li>truncated - Whether the episode was truncated (external limit)</li>
 *   <li>info - Additional diagnostic information</li>
 * </ul>
 *
 * @param <Obs> The observation type
 */
public record StepResult<Obs>(
    /** The observation after the step */
    Obs observation,
    
    /** The reward received */
    double reward,
    
    /** Whether the episode terminated (e.g., goal reached, failure) */
    boolean terminated,
    
    /** Whether the episode was truncated (e.g., time limit, out of bounds) */
    boolean truncated,
    
    /** Additional diagnostic information */
    Map<String, Object> info
) {
    
    /**
     * Creates a new StepResult with default empty info.
     */
    public static <Obs> StepResult<Obs> of(Obs observation, double reward, 
                                           boolean terminated, boolean truncated) {
        return new StepResult<>(observation, reward, terminated, truncated, new LinkedHashMap<>());
    }
    
    /**
     * Creates a successful (non-terminal) step result.
     */
    public static <Obs> StepResult<Obs> success(Obs observation, double reward) {
        return new StepResult<>(observation, reward, false, false, new LinkedHashMap<>());
    }
    
    /**
     * Creates a terminated step result.
     */
    public static <Obs> StepResult<Obs> terminated(Obs observation, double reward) {
        return new StepResult<>(observation, reward, true, false, new LinkedHashMap<>());
    }
    
    /**
     * Creates a truncated step result.
     */
    public static <Obs> StepResult<Obs> truncated(Obs observation, double reward) {
        return new StepResult<>(observation, reward, false, true, new LinkedHashMap<>());
    }
    
    /**
     * Check if the episode has ended (terminated or truncated).
     */
    public boolean done() {
        return terminated || truncated;
    }
    
    /**
     * Create a copy with updated observation.
     */
    public <NewObs> StepResult<NewObs> withObservation(NewObs newObservation) {
        return new StepResult<>(newObservation, reward, terminated, truncated, info);
    }
    
    /**
     * Create a copy with updated reward.
     */
    public StepResult<Obs> withReward(double newReward) {
        return new StepResult<>(observation, newReward, terminated, truncated, info);
    }
    
    /**
     * Create a copy with updated info.
     */
    public StepResult<Obs> withInfo(Map<String, Object> newInfo) {
        return new StepResult<>(observation, reward, terminated, truncated, newInfo);
    }

    /**
     * Create a copy with an updated {@code truncated} flag.
     *
     * <p>Needed by {@link org.bytedeco.pytorch.rl.gymnasium.wrappers.TimeLimitWrapper}:
     * the environment itself only reports {@code terminated}; the time limit
     * is an <i>external</i> truncation and must be signalled by the wrapper.</p>
     */
    public StepResult<Obs> withTruncated(boolean newTruncated) {
        return new StepResult<>(observation, reward, terminated, newTruncated, info);
    }

    /**
     * Create a copy with an updated {@code terminated} flag.
     */
    public StepResult<Obs> withTerminated(boolean newTerminated) {
        return new StepResult<>(observation, reward, newTerminated, truncated, info);
    }
    
    /**
     * Create a copy adding entries to info.
     */
    public StepResult<Obs> withAddedInfo(Map<String, Object> additionalInfo) {
        Map<String, Object> merged = new java.util.HashMap<>(info);
        merged.putAll(additionalInfo);
        return new StepResult<>(observation, reward, terminated, truncated, merged);
    }
    
    /**
     * Get a value from info with type safety.
     */
    @SuppressWarnings("unchecked")
    public <T> T getInfo(String key, Class<T> type) {
        Object value = info.get(key);
        if (value == null) return null;
        if (!type.isInstance(value)) {
            throw new ClassCastException("Info value for key '" + key + 
                "' is not of type " + type.getName());
        }
        return (T) value;
    }
    
    @Override
    public String toString() {
        return String.format("StepResult{obs=%s, reward=%.4f, terminated=%s, truncated=%s}",
            observation, reward, terminated, truncated);
    }
}
