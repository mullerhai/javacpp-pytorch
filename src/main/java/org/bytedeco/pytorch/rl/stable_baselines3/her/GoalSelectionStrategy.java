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
package org.bytedeco.pytorch.rl.stable_baselines3.her;

import java.util.HashMap;
import java.util.Map;

/**
 * Strategies for selecting new goals when creating artificial HER transitions.
 *
 * <p>
 * Hindsight Experience Replay (HER) samples additional goals to create virtual transitions.
 * The strategy determines how the new "desired_goal" is chosen when sampling:
 * </p>
 *
 * <ul>
 *   <li>{@link #FUTURE}: Sample a goal that was achieved later in the same episode (inclusive).</li>
 *   <li>{@link #FINAL}: Sample the goal that was achieved at the end of the episode.</li>
 *   <li>{@link #EPISODE}: Sample any goal that was achieved during the episode.</li>
 * </ul>
 *
 * @see HerReplayBuffer
 */
public enum GoalSelectionStrategy {
    /** Select a goal that was achieved after the current step, in the same episode (inclusive). */
    FUTURE(0, "future"),
    /** Select the goal that was achieved at the end of the episode. */
    FINAL(1, "final"),
    /** Select a goal that was achieved in the episode. */
    EPISODE(2, "episode");

    private final int code;
    private final String key;

    GoalSelectionStrategy(int code, String key) {
        this.code = code;
        this.key = key;
    }

    public int getCode() { return code; }

    public String getKey() { return key; }

    private static final Map<String, GoalSelectionStrategy> KEY_TO_STRATEGY = new HashMap<>();
    static {
        for (GoalSelectionStrategy s : values()) {
            KEY_TO_STRATEGY.put(s.key, s);
            KEY_TO_STRATEGY.put(s.name().toLowerCase(), s);
        }
    }

    /**
     * Resolve a string key (e.g. "future", "final", "episode") to the matching enum constant.
     *
     * @param key one of {"future", "final", "episode"} (case-insensitive).
     * @return The matching {@link GoalSelectionStrategy}.
     * @throws IllegalArgumentException if {@code key} is not a recognised strategy.
     */
    public static GoalSelectionStrategy fromKey(String key) {
        if (key == null) {
            throw new IllegalArgumentException("Goal selection strategy key is null");
        }
        GoalSelectionStrategy s = KEY_TO_STRATEGY.get(key.toLowerCase().trim());
        if (s == null) {
            throw new IllegalArgumentException(
                "Unknown goal selection strategy: '" + key + "'. Valid keys: future, final, episode.");
        }
        return s;
    }
}
