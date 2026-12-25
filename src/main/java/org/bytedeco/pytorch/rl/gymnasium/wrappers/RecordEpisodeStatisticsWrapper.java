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
package org.bytedeco.pytorch.rl.gymnasium.wrappers;

import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;

/**
 * Record episode statistics.
 *
 * <p>
 * This wrapper tracks episode rewards and lengths, and adds them to the
 * info dictionary on each step. It also maintains running statistics
 * that can be accessed via getters.
 *
 * <h2>Tracked Statistics</h2>
 *
 * <ul>
 *   <li>episode: Map containing "r" (reward), "l" (length), "t" (elapsed time in seconds)</li>
 *   <li>episodes_complete: Number of completed episodes</li>
 * </ul>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * Env<Tensor, Integer> env = new CartPoleEnv(null);
 * env = new RecordEpisodeStatisticsWrapper<>(env);
 *
 * for (int episode = 0; episode < 10; episode++) {
 *     ObsResult<Tensor> result = env.reset(episode, null);
 *     for (int step = 0; step < 500; step++) {
 *         StepResult<Tensor> sr = env.step(action);
 *         if (sr.terminated() || sr.truncated()) {
 *             // Access episode stats from info
 *             Map<String, Object> info = sr.info();
 *             double episodeReward = (double) ((Map) info.get("episode")).get("r");
 *             int episodeLength = (int) ((Map) info.get("episode")).get("l");
 *             break;
 *         }
 *     }
 * }
 * }</pre>
 *
 * @param <ObsType> Observation type
 * @param <ActType> Action type
 */
public class RecordEpisodeStatisticsWrapper<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** Current episode reward */
    private double currentEpisodeReward;

    /** Current episode length */
    private int currentEpisodeLength;

    /** Start time of current episode (nanoseconds) */
    private long episodeStartTime;

    /** Total number of completed episodes */
    private long episodesCompleted;

    /** Total number of steps across all episodes */
    private AtomicLong totalSteps;

    /** Cumulative reward across all completed episodes */
    private double cumulativeReward;

    /** Thread-local for tracking resets */
    private boolean justReset;

    /**
     * Create a RecordEpisodeStatisticsWrapper.
     *
     * @param env The environment to wrap
     */
    public RecordEpisodeStatisticsWrapper(Env<ObsType, ActType> env) {
        super(env);
        this.totalSteps = new AtomicLong(0);
        this.justReset = true;
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        // Complete previous episode if not first reset
        if (!justReset && episodesCompleted > 0) {
            double episodeTime = (System.nanoTime() - episodeStartTime) / 1_000_000_000.0;
            cumulativeReward += currentEpisodeReward;
        }

        // Reset counters
        currentEpisodeReward = 0;
        currentEpisodeLength = 0;
        episodeStartTime = System.nanoTime();
        justReset = false;

        return env.reset(seed, options);
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        StepResult<ObsType> result = env.step(action);

        // Update statistics
        currentEpisodeReward += result.reward();
        currentEpisodeLength++;
        totalSteps.incrementAndGet();

        // Check if episode ended
        if (result.done()) {
            episodesCompleted++;
            double episodeTime = (System.nanoTime() - episodeStartTime) / 1_000_000_000.0;

            // Create episode info
            Map<String, Object> episodeInfo = Map.of(
                "r", currentEpisodeReward,
                "l", currentEpisodeLength,
                "t", episodeTime
            );

            // Add info to result
            Map<String, Object> newInfo = new java.util.HashMap<>(result.info());
            newInfo.put("episode", episodeInfo);
            newInfo.put("episodes_complete", episodesCompleted);

            // Reset for next episode
            currentEpisodeReward = 0;
            currentEpisodeLength = 0;
            episodeStartTime = System.nanoTime();

            return new StepResult<>(
                result.observation(),
                result.reward(),
                result.terminated(),
                result.truncated(),
                newInfo
            );
        }

        return result;
    }

    /**
     * Get the number of completed episodes.
     *
     * @return Number of completed episodes
     */
    public long getEpisodesCompleted() {
        return episodesCompleted;
    }

    /**
     * Get the total number of steps across all episodes.
     *
     * @return Total steps
     */
    public long getTotalSteps() {
        return totalSteps.get();
    }

    /**
     * Get the cumulative reward across all completed episodes.
     *
     * @return Cumulative reward
     */
    public double getCumulativeReward() {
        return cumulativeReward;
    }

    /**
     * Get the average reward per episode.
     *
     * @return Average reward, or 0 if no episodes completed
     */
    public double getAverageReward() {
        return episodesCompleted > 0 ? cumulativeReward / episodesCompleted : 0;
    }

    /**
     * Get the current episode reward.
     *
     * @return Current episode reward
     */
    public double getCurrentEpisodeReward() {
        return currentEpisodeReward;
    }

    /**
     * Get the current episode length.
     *
     * @return Current episode length
     */
    public int getCurrentEpisodeLength() {
        return currentEpisodeLength;
    }

    /**
     * Episode statistics record.
     */
    public record EpisodeStatistics(double r, int l, double t) {
        public double reward() { return r; }
        public int length() { return l; }
        public double time() { return t; }
    }
}
