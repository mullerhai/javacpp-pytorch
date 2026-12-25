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
package org.bytedeco.pytorch.rl.stable_baselines3.common.monitor;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

/**
 * Monitor wrapper for tracking per-episode statistics.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/monitor.py:17-154}
 * （{@code class Monitor(gym.Wrapper)}）。</b></p>
 *
 * <p><b>Python 实现要点</b>：</p>
 * <ul>
 *   <li>{@code t_start = time.time()} 在构造时记录；</li>
 *   <li>{@code filename != null} 时创建 {@link ResultsWriter}，
 *       header 为 {@code {"t_start": t_start, "env_id": str(env_id)}}；</li>
 *   <li>{@code reset_keywords} 里的键必须在 {@code reset()} 时通过 keyword 传入，
 *       否则抛 {@code ValueError}；</li>
 *   <li>episode 结束时 {@code ep_info = {"r": round(ep_rew, 6), "l": ep_len,
 *       "t": round(time.time() - t_start, 6)}}，再加上 {@code info_keywords}；</li>
 *   <li>结束后把 {@code ep_info} 写进 {@code info["episode"]}。</li>
 * </ul>
 */
public class Monitor<Obs, Act> extends org.bytedeco.pytorch.rl.gymnasium.core.Wrapper<Obs, Act> {

    public static final String EXT = "monitor.csv";

    private final boolean allowEarlyResets;
    private final String[] resetKeywords;
    private final String[] infoKeywords;
    private final String filename;
    private final boolean overrideExisting;

    private ResultsWriter resultsWriter;

    private final List<Float> episodeRewards = new ArrayList<>();
    private final List<Integer> episodeLengths = new ArrayList<>();
    private final List<Double> episodeTimes = new ArrayList<>();
    private final Map<String, Object> currentResetInfo = new HashMap<>();
    private double tStart;
    private int totalSteps = 0;
    private boolean needsReset = true;
    private float currentReward = 0f;
    private int currentLength = 0;

    /**
     * @param env The wrapped environment.
     * @param filename CSV output file. If null/empty, monitoring is disabled.
     * @param allowEarlyResets allow calling reset() before step() has returned done.
     * @param resetKeywords keys that must be supplied at reset() time.
     * @param infoKeywords extra info-dict keys to log per episode.
     * @param overrideExisting overwrite the CSV file if it already exists.
     */
    public Monitor(Env<Obs, Act> env, String filename, boolean allowEarlyResets,
                   String[] resetKeywords, String[] infoKeywords, boolean overrideExisting) {
        super(env);
        this.filename = filename;
        this.allowEarlyResets = allowEarlyResets;
        this.resetKeywords = resetKeywords == null ? new String[0] : resetKeywords.clone();
        this.infoKeywords = infoKeywords == null ? new String[0] : infoKeywords.clone();
        this.overrideExisting = overrideExisting;
        this.tStart = System.nanoTime() / 1e9;
        if (filename != null && !filename.isEmpty()) {
            try {
                Map<String, Object> header = new HashMap<>();
                header.put("t_start", this.tStart);
                header.put("env_id", envId(env));
                String[] extra = new String[this.resetKeywords.length + this.infoKeywords.length];
                System.arraycopy(this.resetKeywords, 0, extra, 0, this.resetKeywords.length);
                System.arraycopy(this.infoKeywords, 0, extra, this.resetKeywords.length, this.infoKeywords.length);
                this.resultsWriter = new ResultsWriter(filename, header, extra, overrideExisting);
            } catch (RuntimeException e) {
                System.err.println("Monitor: failed to open " + filename + ": " + e.getMessage());
            }
        }
    }

    public Monitor(Env<Obs, Act> env, String filename, boolean allowEarlyResets, String... infoKeywords) {
        this(env, filename, allowEarlyResets, new String[0], infoKeywords, true);
    }

    public Monitor(Env<Obs, Act> env) {
        this(env, null, true);
    }

    public Monitor(Env<Obs, Act> env, String filename) {
        this(env, filename, true);
    }

    private static String envId(Env<?, ?> env) {
        try {
            Object spec = env.getClass().getMethod("getSpec").invoke(env);
            if (spec == null) {
                return "None";
            }
            Object id = spec.getClass().getMethod("getId").invoke(spec);
            return String.valueOf(id);
        } catch (Throwable t) {
            return "None";
        }
    }

    @Override
    public StepResult<Obs> step(Act action) {
        if (needsReset) {
            throw new IllegalStateException("Tried to step environment that needs reset");
        }
        StepResult<Obs> result = env.step(action);
        currentReward += ((Number) result.reward()).floatValue();
        currentLength += 1;
        boolean done = result.terminated() || result.truncated();
        if (done) {
            needsReset = true;
            double elapsed = System.nanoTime() / 1e9 - tStart;
            Map<String, Object> ep = new HashMap<>();
            ep.put("r", round(currentReward, 6));
            ep.put("l", currentLength);
            ep.put("t", round(elapsed, 6));
            if (result.info() != null) {
                for (String k : infoKeywords) {
                    Object v = result.info().get(k);
                    if (v != null) {
                        ep.put(k, v);
                    }
                }
            }
            episodeRewards.add(currentReward);
            episodeLengths.add(currentLength);
            episodeTimes.add(elapsed);
            // ep_info.update(self.current_reset_info)
            ep.putAll(currentResetInfo);
            if (resultsWriter != null) {
                resultsWriter.writeRow(ep);
            }
            // Return a copy with "episode" entry added to info
            Map<String, Object> newInfo = new HashMap<>(result.info() == null ? new HashMap<>() : result.info());
            newInfo.put("episode", ep);
            currentReward = 0f;
            currentLength = 0;
            totalSteps += 1;
            return new StepResult<>(result.observation(), result.reward(),
                result.terminated(), result.truncated(), newInfo);
        }
        totalSteps += 1;
        return result;
    }

    @Override
    public ObsResult<Obs> reset(int seed, Options options) {
        if (!allowEarlyResets && !needsReset) {
            throw new IllegalStateException("Tried to reset an environment before done. "
                + "If you want to allow early resets, wrap your env with "
                + "Monitor(env, path, allow_early_resets=True)");
        }
        currentReward = 0f;
        currentLength = 0;
        needsReset = false;
        // reset_keywords must be supplied at reset time
        Map<String, Object> kwargs = new HashMap<>();
        if (options != null) {
            Object extras = options.get("kwargs");
            if (extras instanceof Map) {
                @SuppressWarnings("unchecked")
                Map<String, Object> m = (Map<String, Object>) extras;
                kwargs.putAll(m);
            }
        }
        for (String key : resetKeywords) {
            Object value = kwargs.get(key);
            if (value == null) {
                throw new IllegalArgumentException("Expected you to pass keyword argument " + key + " into reset");
            }
            currentResetInfo.put(key, value);
        }
        return env.reset(seed, options);
    }

    @Override
    public void close() {
        super.close();
        if (resultsWriter != null) {
            resultsWriter.close();
            resultsWriter = null;
        }
    }

    public int getTotalSteps() { return totalSteps; }
    public List<Float> getEpisodeRewards() { return new ArrayList<>(episodeRewards); }
    public List<Integer> getEpisodeLengths() { return new ArrayList<>(episodeLengths); }
    public List<Double> getEpisodeTimes() { return new ArrayList<>(episodeTimes); }
    public Env<Obs, Act> getEnv() { return env; }
    public String getFilename() { return filename; }
    public ResultsWriter getResultsWriter() { return resultsWriter; }
    public double getTStart() { return tStart; }
    public boolean isOverrideExisting() { return overrideExisting; }
    public String[] getResetKeywords() { return resetKeywords.clone(); }
    public String[] getInfoKeywords() { return infoKeywords.clone(); }
    public Map<String, Object> getCurrentResetInfo() { return new HashMap<>(currentResetInfo); }

    private static double round(double v, int digits) {
        double factor = Math.pow(10, digits);
        return Math.round(v * factor) / factor;
    }
}
