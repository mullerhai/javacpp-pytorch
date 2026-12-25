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
package org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Deque;
import java.util.LinkedHashMap;
import java.util.LinkedList;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

/**
 * Vectorized monitor wrapper. Tracks per-env episodic returns, lengths, wall-clock time and
 * optional extra info keys. Optionally writes the data to a CSV file (same schema as
 * sb3's {@code ResultsWriter}).
 *
 * <p>Mirrors Python's {@code stable_baselines3.common.vec_env.vec_monitor.VecMonitor}.</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * VecEnv monitored = new VecMonitor(env, "logs/monitor.csv", "r", "l", "t");
 * }</pre>
 */
public class VecMonitor extends VecEnvWrapper {

    /** Total number of completed episodes across the lifetime of this wrapper. */
    private int episodeCount = 0;

    /** Wall-clock start time (seconds since epoch). */
    private double tStart;

    /** Output filename (null = no logging). */
    private final String filename;

    /** Optional keys to copy from the per-step info into the per-episode log row. */
    private final String[] infoKeywords;

    /** CSV writer (null if {@link #filename} is null/empty). */
    private FileWriter writer;

    /** Per-env running episodic return. */
    private float[] episodeReturns;

    /** Per-env running episodic length. */
    private int[] episodeLengths;

    /** Buffer of the last N episode summaries (default 100). */
    private final Deque<Map<String, Float>> epInfoBuffer = new LinkedList<>();

    /** Buffer of the last N success flags. */
    private final Deque<Boolean> epSuccessBuffer = new LinkedList<>();

    public VecMonitor(VecEnv env) {
        this(env, (String) null);
    }

    public VecMonitor(VecEnv env, String filename, String... infoKeywords) {
        super(env);
        this.filename = (filename == null || filename.isEmpty()) ? null : filename;
        this.infoKeywords = infoKeywords == null ? new String[0] : infoKeywords.clone();
        this.tStart = System.nanoTime() / 1e9;

        int n = env.getNumEnvs();
        this.episodeReturns = new float[n];
        this.episodeLengths = new int[n];

        if (this.filename != null) {
            try {
                File f = new File(this.filename);
                if (f.getParentFile() != null) f.getParentFile().mkdirs();
                this.writer = new FileWriter(f, false);
                writeHeader();
            } catch (IOException e) {
                System.err.println("VecMonitor: failed to open " + filename + ": " + e.getMessage());
            }
        }
    }

    public VecMonitor(VecEnv env, int bufferSize) {
        super(env);
        this.filename = null;
        this.infoKeywords = new String[0];
        this.tStart = System.nanoTime() / 1e9;
        int n = env.getNumEnvs();
        this.episodeReturns = new float[n];
        this.episodeLengths = new int[n];
    }

    private void writeHeader() throws IOException {
        if (writer == null) return;
        StringBuilder sb = new StringBuilder("# {'t_start': ");
        sb.append(tStart);
        sb.append(", 'env_id': null}");
        sb.append("\n");
        sb.append("r,l,t");
        for (String key : infoKeywords) {
            sb.append(",").append(key);
        }
        sb.append("\n");
        writer.write(sb.toString());
        writer.flush();
    }

    @Override
    public Tensor[] reset() {
        Tensor[] obs = venv.reset();
        java.util.Arrays.fill(episodeReturns, 0f);
        java.util.Arrays.fill(episodeLengths, 0);
        return obs;
    }

    @Override
    public StepResult<Tensor>[] step(Tensor[] actions) {
        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] raw = (StepResult<Tensor>[]) venv.step(actions);
        float[] rewards = new float[raw.length];
        boolean[] dones = new boolean[raw.length];
        for (int i = 0; i < raw.length; i++) {
            rewards[i] = (float) raw[i].reward();
            dones[i] = raw[i].terminated() || raw[i].truncated();
        }
        return postStep(raw, rewards, dones);
    }

    /**
     * Inject explicit dones/rewards arrays (used by callers that split step into
     * {@code step_async}/{@code step_wait}). Mirrors Python's two-phase API.
     */
    public StepResult<Tensor>[] postStep(StepResult<Tensor>[] raw, float[] rewards, boolean[] dones) {
        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] newResults = new StepResult[raw.length];

        for (int i = 0; i < raw.length; i++) {
            StepResult<Tensor> r = raw[i];
            episodeReturns[i] += rewards[i];
            episodeLengths[i] += 1;

            Map<String, Object> info = r.info() == null ? new LinkedHashMap<>() : new LinkedHashMap<>(r.info());

            if (dones[i]) {
                Map<String, Float> episodeInfo = new LinkedHashMap<>();
                episodeInfo.put("r", episodeReturns[i]);
                episodeInfo.put("l", (float) episodeLengths[i]);
                episodeInfo.put("t", (float) Math.round((System.nanoTime() / 1e9 - tStart) * 1e6) / 1e6f);
                for (String key : infoKeywords) {
                    Object v = info.get(key);
                    if (v instanceof Number) episodeInfo.put(key, ((Number) v).floatValue());
                }

                info.put("episode", episodeInfo);
                epInfoBuffer.addLast(episodeInfo);
                while (epInfoBuffer.size() > 100) epInfoBuffer.pollFirst();

                Object success = info.get("is_success");
                if (success instanceof Boolean) {
                    epSuccessBuffer.addLast((Boolean) success);
                    while (epSuccessBuffer.size() > 100) epSuccessBuffer.pollFirst();
                }

                if (writer != null) {
                    try {
                        StringBuilder row = new StringBuilder();
                        row.append(episodeInfo.get("r")).append(",")
                           .append(episodeInfo.get("l").intValue()).append(",")
                           .append(episodeInfo.get("t"));
                        for (String key : infoKeywords) {
                            row.append(",");
                            Float v = episodeInfo.get(key);
                            row.append(v == null ? "" : v);
                        }
                        row.append("\n");
                        writer.write(row.toString());
                        writer.flush();
                    } catch (IOException e) {
                        // ignore IO errors mid-episode
                    }
                }
                episodeCount += 1;
                episodeReturns[i] = 0f;
                episodeLengths[i] = 0;
            }
            newResults[i] = new StepResult<>(
                r.observation(), r.reward(), r.terminated(), r.truncated(), info);
        }
        return newResults;
    }

    @Override
    public void close() {
        if (writer != null) {
            try { writer.close(); } catch (IOException ignored) {}
            writer = null;
        }
        super.close();
    }

    /** @return the configured output file (or {@code null} when no file is written). */
    public String getFilename() { return filename; }

    /** @return total number of episodes completed across all envs. */
    public int getEpisodeCount() { return episodeCount; }

    /** @return a copy of the per-env returns running totals (read-only). */
    public float[] getEpisodeReturns() { return episodeReturns.clone(); }

    /** @return a copy of the per-env lengths running totals (read-only). */
    public int[] getEpisodeLengths() { return episodeLengths.clone(); }

    public Deque<Map<String, Float>> getEpInfoBuffer() {
        return epInfoBuffer;
    }

    public Deque<Boolean> getEpSuccessBuffer() {
        return epSuccessBuffer;
    }

    public double getMeanEpisodeReward() {
        if (epInfoBuffer.isEmpty()) return 0.0;
        double sum = 0;
        int count = 0;
        for (Map<String, Float> ep : epInfoBuffer) {
            Float r = ep.get("r");
            if (r != null) { sum += r; count++; }
        }
        return count > 0 ? sum / count : 0.0;
    }

    public double getSuccessRate() {
        if (epSuccessBuffer.isEmpty()) return 0.0;
        int n = 0;
        for (Boolean b : epSuccessBuffer) if (b != null && b) n++;
        return (double) n / epSuccessBuffer.size();
    }

    @Override
    public Object getAttribute(String name) {
        switch (name) {
            case "ep_info_buffer":   return new ArrayList<>(epInfoBuffer);
            case "ep_success_buffer": return new ArrayList<>(epSuccessBuffer);
            case "episode_count":     return episodeCount;
            default:                 return super.getAttribute(name);
        }
    }
}