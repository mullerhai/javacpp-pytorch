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

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.gymnasium.vector.AutoresetMode;

/**
 * Keeps track of cumulative rewards and episode lengths.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/common.py}
 * {@code class RecordEpisodeStatistics}:</p>
 *
 * <pre>{@code
 * class RecordEpisodeStatistics(gym.Wrapper, gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, buffer_length=100, stats_key="episode"):
 *         gym.utils.RecordConstructorArgs.__init__(
 *             self, buffer_length=buffer_length, stats_key=stats_key)
 *         gym.Wrapper.__init__(self, env)
 *         self._stats_key = stats_key
 *         self.episode_count = 0
 *         self.episode_start_time: float = -1
 *         self.episode_returns: float = 0.0
 *         self.episode_lengths: int = 0
 *         autoreset_mode = self.env.metadata.get("autoreset_mode", AutoresetMode.DISABLED)
 *         self._autoreset_mode = autoreset_mode
 *         self._autoreset_done: bool = False
 *         self.time_queue = deque(maxlen=buffer_length)
 *         self.return_queue = deque(maxlen=buffer_length)
 *         self.length_queue = deque(maxlen=buffer_length)
 *
 *     def step(self, action):
 *         obs, reward, terminated, truncated, info = super().step(action)
 *         if self._autoreset_mode == AutoresetMode.NEXT_STEP and self._autoreset_done:
 *             self.episode_start_time = time.perf_counter()
 *             self.episode_returns = 0.0
 *             self.episode_lengths = 0
 *         else:
 *             self.episode_returns += reward
 *             self.episode_lengths += 1
 *         self._autoreset_done = terminated or truncated
 *         if self._autoreset_done:
 *             episode_time_length = round(time.perf_counter() - self.episode_start_time, 6)
 *             info[self._stats_key] = {
 *                 "r": self.episode_returns,
 *                 "l": self.episode_lengths,
 *                 "t": episode_time_length,
 *             }
 *             self.time_queue.append(episode_time_length)
 *             self.return_queue.append(self.episode_returns)
 *             self.length_queue.append(self.episode_lengths)
 *             self.episode_count += 1
 *             if self._autoreset_mode == AutoresetMode.SAME_STEP:
 *                 self.episode_start_time = time.perf_counter()
 *                 self.episode_returns = 0.0
 *                 self.episode_lengths = 0
 *         return obs, reward, terminated, truncated, info
 *
 *     def reset(self, *, seed=None, options=None):
 *         obs, info = super().reset(seed=seed, options=options)
 *         self.episode_start_time = time.perf_counter()
 *         self.episode_returns = 0.0
 *         self.episode_lengths = 0
 *         self._autoreset_done = False
 *         return obs, info
 * }</pre>
 *
 * <p>★ Key behaviour ★ — the statistics restart according to the
 * environment's autoreset mode:</p>
 * <ul>
 *   <li>{@code NEXT_STEP} — the step after an episode ends resets the
 *       environment, so it is not counted towards the next episode's
 *       statistics;</li>
 *   <li>{@code SAME_STEP} — the environment resets within the step that the
 *       episode ends, so the statistics restart immediately;</li>
 *   <li>{@code DISABLED} (or no autoreset mode) — the statistics restart when
 *       {@code reset()} is called.</li>
 * </ul>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class RecordEpisodeStatistics<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** The info key under which the episode statistics are stored. */
    private final String statsKey;

    /** The number of completed episodes. */
    private long episodeCount = 0;

    /** The start time of the current episode, in nanoseconds. */
    private long episodeStartTime = -1;

    /** The cumulative reward of the current episode. */
    private double episodeReturns = 0.0;

    /** The length of the current episode. */
    private int episodeLengths = 0;

    /** The autoreset mode of the wrapped environment. */
    private final AutoresetMode autoresetMode;

    /** Whether the previous step ended the episode. */
    private boolean autoresetDone = false;

    /** The elapsed times of the last {@code buffer_length} episodes. */
    private final Deque<Double> timeQueue;

    /** The cumulative rewards of the last {@code buffer_length} episodes. */
    private final Deque<Double> returnQueue;

    /** The lengths of the last {@code buffer_length} episodes. */
    private final Deque<Integer> lengthQueue;

    /**
     * Create a record episode statistics wrapper.
     *
     * @param env the environment to wrap
     */
    public RecordEpisodeStatistics(Env<ObsType, ActType> env) {
        this(env, 100, "episode");
    }

    /**
     * Create a record episode statistics wrapper.
     *
     * @param env the environment to wrap
     * @param bufferLength the size of the statistics buffers
     * @param statsKey the info key for the episode statistics
     */
    public RecordEpisodeStatistics(Env<ObsType, ActType> env, int bufferLength, String statsKey) {
        super(env);
        if (bufferLength <= 0) {
            throw new IllegalArgumentException(
                    "The buffer_length needs to be greater than zero, actual value: " + bufferLength);
        }
        this.statsKey = statsKey;
        this.timeQueue = new ArrayDeque<>(bufferLength);
        this.returnQueue = new ArrayDeque<>(bufferLength);
        this.lengthQueue = new ArrayDeque<>(bufferLength);

        recordConstructorArgs("buffer_length", bufferLength, "stats_key", statsKey);

        Map<String, Object> metadata = env.getMetadata();
        Object mode = metadata == null ? null : metadata.get("autoreset_mode");
        this.autoresetMode = mode == null ? AutoresetMode.DISABLED : AutoresetMode.fromValue(String.valueOf(mode));
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        ObsResult<ObsType> result = env.reset(seed, options);
        episodeStartTime = System.nanoTime();
        episodeReturns = 0.0;
        episodeLengths = 0;
        autoresetDone = false;
        return result;
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        StepResult<ObsType> result = env.step(action);

        if (autoresetMode == AutoresetMode.NEXT_STEP && autoresetDone) {
            // ★ Python parity — the step after a termination or truncation
            //   resets the environment and does not count towards the next
            //   episode's statistics.
            episodeStartTime = System.nanoTime();
            episodeReturns = 0.0;
            episodeLengths = 0;
        } else {
            episodeReturns += result.reward();
            episodeLengths += 1;
        }

        autoresetDone = result.terminated() || result.truncated();
        if (autoresetDone) {
            double episodeTimeLength = round6((System.nanoTime() - episodeStartTime) / 1_000_000_000.0);

            Map<String, Object> episodeInfo = new LinkedHashMap<>();
            episodeInfo.put("r", episodeReturns);
            episodeInfo.put("l", episodeLengths);
            episodeInfo.put("t", episodeTimeLength);

            Map<String, Object> info = new LinkedHashMap<>(result.info());
            info.put(statsKey, episodeInfo);

            timeQueue.addLast(episodeTimeLength);
            returnQueue.addLast(episodeReturns);
            lengthQueue.addLast(episodeLengths);
            episodeCount += 1;

            if (autoresetMode == AutoresetMode.SAME_STEP) {
                // The environment has already been reset, so the statistics
                // restart immediately rather than on the next step.
                episodeStartTime = System.nanoTime();
                episodeReturns = 0.0;
                episodeLengths = 0;
            }

            return new StepResult<>(result.observation(), result.reward(),
                    result.terminated(), result.truncated(), info);
        }

        return result;
    }

    /**
     * The number of completed episodes.
     *
     * @return the episode count
     */
    public long getEpisodeCount() {
        return episodeCount;
    }

    /**
     * The elapsed times of the recorded episodes.
     *
     * @return a copy of the time queue
     */
    public double[] getTimeQueue() {
        double[] out = new double[timeQueue.size()];
        int i = 0;
        for (double t : timeQueue) {
            out[i++] = t;
        }
        return out;
    }

    /**
     * The cumulative rewards of the recorded episodes.
     *
     * @return a copy of the return queue
     */
    public double[] getReturnQueue() {
        double[] out = new double[returnQueue.size()];
        int i = 0;
        for (double r : returnQueue) {
            out[i++] = r;
        }
        return out;
    }

    /**
     * The lengths of the recorded episodes.
     *
     * @return a copy of the length queue
     */
    public int[] getLengthQueue() {
        int[] out = new int[lengthQueue.size()];
        int i = 0;
        for (int l : lengthQueue) {
            out[i++] = l;
        }
        return out;
    }

    /**
     * The cumulative reward of the current episode.
     *
     * @return the current episode return
     */
    public double getEpisodeReturns() {
        return episodeReturns;
    }

    /**
     * The length of the current episode.
     *
     * @return the current episode length
     */
    public int getEpisodeLengths() {
        return episodeLengths;
    }

    /**
     * The info key under which the episode statistics are stored.
     *
     * @return the stats key
     */
    public String getStatsKey() {
        return statsKey;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        switch (name) {
            case "episode_count":
                return episodeCount;
            case "episode_returns":
                return episodeReturns;
            case "episode_lengths":
                return episodeLengths;
            case "time_queue":
                return getTimeQueue();
            case "return_queue":
                return getReturnQueue();
            case "length_queue":
                return getLengthQueue();
            default:
                return super.localWrapperAttr(name);
        }
    }

    /**
     * Round a value to six decimal places.
     *
     * <p>★ Python parity ★ — upstream uses {@code round(x, 6)}.</p>
     *
     * @param value the value
     * @return the rounded value
     */
    private static double round6(double value) {
        return Math.round(value * 1_000_000.0) / 1_000_000.0;
    }
}
