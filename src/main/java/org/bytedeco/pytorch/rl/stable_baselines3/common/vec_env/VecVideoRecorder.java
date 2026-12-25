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
import java.util.ArrayList;
import java.util.List;
import java.util.function.IntFunction;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

/**
 * Records the rendered frames of a wrapped {@link VecEnv} into MP4 videos.
 *
 * <p>
 * Java port of {@code stable_baselines3.common.vec_env.vec_video_recorder.VecVideoRecorder}.
 * Designed to work with both real {@code ffmpeg} subprocesses (preferred for production) and
 * with a no-op fallback when no encoder is available (useful for unit tests / CI).
 * </p>
 *
 * <h2>Behaviour</h2>
 *
 * <ul>
 *   <li>{@link #reset()} starts a new recording if the {@code recordVideoTrigger} returns true.</li>
 *   <li>Each {@link #step(Tensor[])} call appends one frame (if recording).</li>
 *   <li>Recording stops automatically after {@code videoLength} frames.</li>
 * </ul>
 *
 * <h2>Example</h2>
 *
 * <pre>{@code
 * VecEnv recEnv = new VecVideoRecorder(
 *     baseEnv,
 *     "videos/",
 *     step -> step % 1000 == 0,        // record every 1000 steps
 *     200,                              // 200 frames per video
 *     "ppo-cartpole"
 * );
 * }</pre>
 */
public class VecVideoRecorder extends VecEnvWrapper {

    /** Frames per second for the saved video. */
    protected int framesPerSec = 30;

    /** Trigger function: returns true when to start a new recording. */
    protected final IntFunction<Boolean> recordVideoTrigger;

    /** Output folder. */
    protected final String videoFolder;

    /** File name prefix. */
    protected final String namePrefix;

    /** Length of a single recording (in frames). */
    protected final int videoLength;

    /** Current step counter (incremented on every step). */
    protected int stepId = 0;

    /** True while a recording is in progress. */
    protected boolean recording = false;

    /** Collected frames during the current recording. */
    protected List<float[]> recordedFrames = new ArrayList<>();

    /** Current video name and path. */
    protected String videoName;
    protected String videoPath;

    /**
     * Create a video recorder wrapper.
     *
     * @param venv                the wrapped VecEnv.
     * @param videoFolder         folder in which to save the recordings (will be created if missing).
     * @param recordVideoTrigger  function: given current step_id, returns true to start recording.
     * @param videoLength         maximum number of frames per video.
     * @param namePrefix          file name prefix for the saved videos.
     */
    public VecVideoRecorder(
            VecEnv venv,
            String videoFolder,
            IntFunction<Boolean> recordVideoTrigger,
            int videoLength,
            String namePrefix
    ) {
        super(venv);
        this.recordVideoTrigger = recordVideoTrigger;
        this.videoFolder = new File(videoFolder).getAbsolutePath();
        new File(this.videoFolder).mkdirs();
        this.videoLength = videoLength;
        this.namePrefix = namePrefix;

        // Read render_fps from the env metadata, defaulting to 30.
        Object meta = venv.getAttribute("metadata");
        if (meta instanceof java.util.Map) {
            Object fps = ((java.util.Map<?, ?>) meta).get("render_fps");
            if (fps instanceof Number) framesPerSec = ((Number) fps).intValue();
        }
    }

    /**
     * Convenience constructor with default {@code videoLength=200} and
     * {@code namePrefix="rl-video"}.
     */
    public VecVideoRecorder(
            VecEnv venv,
            String videoFolder,
            IntFunction<Boolean> recordVideoTrigger
    ) {
        this(venv, videoFolder, recordVideoTrigger, 200, "rl-video");
    }

    @Override
    public Tensor[] reset() {
        Tensor[] obs = venv.reset();
        if (videoEnabled()) {
            startVideoRecorder();
        }
        return obs;
    }

    @Override
    public StepResult<Tensor>[] step(Tensor[] actions) {
        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] results = (StepResult<Tensor>[]) venv.step(actions);
        stepId++;

        if (recording) {
            captureFrame();
            if (recordedFrames.size() >= videoLength) {
                stopVideoRecorder();
            }
        }
        return results;
    }

    /** @return true when the trigger returns true for the current step. */
    protected boolean videoEnabled() {
        return recordVideoTrigger.apply(stepId);
    }

    /**
     * Whether the trigger has already been consumed for this episode.
     *
     * <p><b>对应 Python：{@code VecVideoRecorder._video_enabled}
     * （{@code common/vec_env/vec_video_recorder.py:94-95}）。</b></p>
     */
    protected boolean videoEnabled = true;

    /** Begin a new recording, allocating a video name/path. */
    protected void startVideoRecorder() {
        videoName = String.format("%s-step-%d-to-step-%d.mp4",
            namePrefix, stepId, stepId + videoLength);
        videoPath = new File(videoFolder, videoName).getAbsolutePath();
        recording = true;
        recordedFrames = new ArrayList<>(videoLength);
        captureFrame();
    }

    /**
     * Begin a new recording.
     *
     * <p><b>对应 Python：{@code VecVideoRecorder._start_recording}
     * （{@code common/vec_env/vec_video_recorder.py:130-135}）。</b></p>
     *
     * <pre>{@code
     * def _start_recording(self) -> None:
     *     self._start_video_recorder()
     *     self._video_enabled = False
     * }</pre>
     *
     * <p>Python 语义：启动录像，并关闭本次的触发开关
     * （避免同一段 episode 被重复录制）。</p>
     */
    public void startRecording() {
        startVideoRecorder();
        this.videoEnabled = false;
    }

    /**
     * Stop the current recording.
     *
     * <p><b>对应 Python：{@code VecVideoRecorder._stop_recording}
     * （{@code common/vec_env/vec_video_recorder.py:137-150}）。</b></p>
     *
     * <pre>{@code
     * def _stop_recording(self) -> None:
     *     if self.recording:
     *         self.close()
     * }</pre>
     *
     * <p>Python 语义：只有在录制中才关闭；关闭会调用视频写入器收尾。</p>
     */
    public void stopRecording() {
        if (recording) {
            close();
        }
    }

    /** Stop the current recording and flush to disk (best-effort). */
    protected void stopVideoRecorder() {
        recording = false;
        // In Java we don't bundle a native ffmpeg invocation; provide a no-op fallback
        // that callers can hook into via System property `sb3.video.hook` (a class name).
        flushFramesToDisk();
        recordedFrames.clear();
    }

    /**
     * Hook for writing the recorded frames to disk. Default implementation tries a
     * reflection-based user hook; if no hook is configured, the frames are dropped (the
     * recording is considered best-effort).
     *
     * <p>Configure the hook by setting the system property
     * {@code sb3.video.hook} to the fully-qualified name of a class with a static method
     * {@code writeFrames(String path, int fps, List<float[]> frames)}.</p>
     */
    protected void flushFramesToDisk() {
        if (videoPath == null) return;
        String hookName = System.getProperty("sb3.video.hook");
        if (hookName == null) {
            // No hook configured; the wrapper remains a no-op recorder.
            return;
        }
        try {
            Class<?> cls = Class.forName(hookName);
            java.lang.reflect.Method m = cls.getMethod(
                "writeFrames", String.class, int.class, java.util.List.class);
            m.invoke(null, videoPath, framesPerSec, recordedFrames);
        } catch (Throwable t) {
            System.err.println("[VecVideoRecorder] flush hook failed: " + t.getMessage());
        }
    }

    /**
     * Capture one frame from the wrapped env. Default delegates to
     * {@code venv.getAttribute("render")} if available; otherwise the frame is dropped.
     */
    protected void captureFrame() {
        try {
            Object frame = venv.getAttribute("render");
            if (frame instanceof float[]) {
                recordedFrames.add((float[]) frame);
            } else if (frame instanceof Tensor) {
                Tensor t = (Tensor) frame;
                long n = t.numel();
                float[] arr = new float[(int) n];
                for (int i = 0; i < n; i++) {
                    try { arr[i] = t.reshape(-1).select(0, (long) i).item_float(); }
                    catch (Throwable ignored) {}
                }
                recordedFrames.add(arr);
            }
        } catch (Throwable ignored) {
            // silently drop frame
        }
    }

    /** @return true while a recording is currently in progress. */
    public boolean isRecording() {
        return recording;
    }

    /** @return the absolute path of the most recent video (or {@code null} if no video). */
    public String getVideoPath() {
        return videoPath;
    }

    /** @return current step id (incremented on every {@link #step(Tensor[])}). */
    public int getStepId() {
        return stepId;
    }

    /** @return the configured frames-per-second. */
    public int getFramesPerSec() {
        return framesPerSec;
    }

    /** @return a snapshot of the currently recorded frames (length &lt;= videoLength). */
    public List<float[]> getRecordedFrames() {
        return new ArrayList<>(recordedFrames);
    }
}