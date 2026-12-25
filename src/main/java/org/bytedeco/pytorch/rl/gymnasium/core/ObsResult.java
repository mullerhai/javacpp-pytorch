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
 * ObsResult record representing the return value of an environment reset.
 *
 * Contains:
 * <ul>
 *   <li>observation - The initial observation</li>
 *   <li>info - Additional information dictionary</li>
 * </ul>
 *
 * @param <Obs> The observation type
 */
public record ObsResult<Obs>(
    /** The initial observation after reset */
    Obs observation,
    
    /** Additional information dictionary */
    Map<String, Object> info
) {
    
    /**
    * Creates an ObsResult with empty info.
     *
     * <p>★ Python parity ★ — Python returns a <i>fresh</i> {@code dict} on
     * every call.  A shared immutable {@code Map.of()} instance would be the
     * same object on every call, which trips the passive environment
     * checker's data-reuse warning and breaks callers that keep the info
     * dictionary of every timestep.</p>
    */
    public static <Obs> ObsResult<Obs> of(Obs observation) {
        return new ObsResult<>(observation, new LinkedHashMap<>());
    }

    /**
    * Creates an ObsResult with observation and info.
    */
    public static <Obs> ObsResult<Obs> of(Obs observation, Map<String, Object> info) {
        return new ObsResult<>(observation, info != null ? info : new LinkedHashMap<>());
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
    
    /**
     * Check if info contains a key.
     */
    public boolean hasInfo(String key) {
        return info.containsKey(key);
    }
    
    @Override
    public String toString() {
        return String.format("ObsResult{obs=%s, info=%s}", observation, info);
    }
}
