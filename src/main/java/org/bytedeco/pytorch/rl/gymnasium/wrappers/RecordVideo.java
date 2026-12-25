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

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.function.IntPredicate;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;

/**
 * Records videos of environment episodes using the environment's render
 * function.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/rendering.py}
 * {@code class RecordVideo}:</p>
 *
 * <pre>{@code
 * class RecordVideo(gym.Wrapper, gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, video_folder, episode_trigger=None, step_trigger=None,
 *                  video_length=0, name_prefix="rl-video", fps=None,
 *                  disable_logger=True, gc_trigger=lambda episode: True):
 *         gym.utils.RecordConstructorArgs.__init__(self, ...)
 *         gym.Wrapper.__init__(self, env)
 *
 *         if env.render_mode in {None, "human", "ansi"}:
 *             raise ValueError(...)
 *
 *         if episode_trigger is None and step_trigger is None:
 *             episode_trigger = capped_cubic_video_schedule
 *
 *         self.episode_trigger = episode_trigger
 *         self.step_trigger = step_trigger
 *         self.disable_logger = disable_logger
 *         self.gc_trigger = gc_trigger
 *
 *         self.video_folder = os.path.abspath(video_folder)
 *         os.makedirs(self.video_folder, exist_ok=True)
 *
 *         if fps is None:
 *             fps = self.metadata.get("render_fps", 30)
 *         self.frames_per_sec: int = fps
 *         self.name_prefix: str = name_prefix
 *         self._video_name: str | None = None
 *         self.video_length: int = video_length if video_length != 0 else float("inf")
 *         self.recording: bool = False
 *         self.recorded_frames: list[RenderFrame] = []
 *         self.render_history: list[RenderFrame] = []
 *
 *         self.step_id = -1
 *         self.episode_id = -1
 *
 *     def _capture_frame(self):
 *         assert self.recording
 *         frame = self.env.render()
 *         if isinstance(frame, list):
 *             if len(frame) == 0:
 *                 logger.warn(...)
 *                 return
 *             self.render_history += frame
 *             frame = frame[-1]
 *
 *         if isinstance(frame, np.ndarray):
 *             self.recorded_frames.append(frame)
 *         else:
 *             self.stop_recording()
 *             logger.warn(...)
 *
 *     def reset(self, *, seed=None, options=None):
 *         obs, info = super().reset(seed=seed, options=options)
 *         self.episode_id += 1
 *
 *         if self.recording and self.video_length == float("inf"):
 *             self.stop_recording()
 *
 *         if self.episode_trigger and self.episode_trigger(self.episode_id):
 *             self.start_recording(f"{self.name_prefix}-episode-{self.episode_id}")
 *         if self.recording:
 *             self._capture_frame()
 *             if len(self.recorded_frames) > self.video_length:
 *                 self.stop_recording()
 *
 *         return obs, info
 *
 *     def step(self, action):
 *         obs, rew, terminated, truncated, info = self.env.step(action)
 *         self.step_id += 1
 *
 *         if self.step_trigger and self.step_trigger(self.step_id):
 *             self.start_recording(f"{self.name_prefix}-step-{self.step_id}")
 *         if self.recording:
 *             self._capture_frame()
 *             if len(self.recorded_frames) > self.video_length:
 *                 self.stop_recording()
 *
 *         return obs, rew, terminated, truncated, info
 *
 *     def render(self):
 *         render_out = super().render()
 *         if self.recording and isinstance(render_out, list):
 *             self.recorded_frames += render_out
 *
 *         if len(self.render_history) > 0:
 *             tmp_history = self.render_history
 *             self.render_history = []
 *             return tmp_history + render_out
 *         else:
 *             return render_out
 *
 *     def close(self):
 *         super().close()
 *         if self.recording:
 *             self.stop_recording()
 *
 *     def start_recording(self, video_name: str):
 *         if self.recording:
 *             self.stop_recording()
 *         self.recording = True
 *         self._video_name = video_name
 *
 *     def stop_recording(self):
 *         assert self.recording
 *         if len(self.recorded_frames) == 0:
 *             logger.warn("Ignored saving a video as there were zero frames to save.")
 *         else:
 *             clip = ImageSequenceClip(self.recorded_frames, fps=self.frames_per_sec)
 *             path = os.path.join(self.video_folder, f"{self._video_name}.mp4")
 *             clip.write_videofile(path, logger=moviepy_logger)
 *             del clip
 *
 *         del self.recorded_frames
 *         self.recorded_frames = []
 *         self.recording = False
 *         self._video_name = None
 *
 *         if self.gc_trigger and self.gc_trigger(self.episode_id):
 *             gc.collect()
 * }</pre>
 *
 * <p>★ Java note ★ — Python relies on {@code moviepy} to mux the frames into
 * an {@code .mp4}.  The Java port keeps the exact same control flow and
 * frame bookkeeping, but writes the frames through a pluggable
 * {@link VideoWriter} so that the actual encoding is delegated to whatever
 * codec is available in the deployment (OpenCV's {@code VideoWriter} in this
 * repository, for instance).  When no writer is configured, the frames are
 * still collected and can be retrieved through
 * {@link #getRecordedFrames()}.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class RecordVideo<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** The trigger deciding whether an episode starts a recording. */
    private final IntPredicate episodeTrigger;

    /** The trigger deciding whether a step starts a recording. */
    private final IntPredicate stepTrigger;

    /** The trigger deciding whether a garbage collection is performed. */
    private final IntPredicate gcTrigger;

    /** Whether the video encoder's own logging is disabled. */
    private final boolean disableLogger;

    /** The absolute path of the folder the videos are written to. */
    private final String videoFolder;

    /** The target frame rate of the recorded video. */
    private final int framesPerSec;

    /** The prefix of the generated video file names. */
    private final String namePrefix;

    /** The maximum length of a recording; {@link Integer#MAX_VALUE} means "unlimited". */
    private final int videoLength;

    /** Whether a recording is currently in progress. */
    private boolean recording;

    /** The name of the video currently being recorded. */
    private String videoName;

    /** The frames captured for the current recording. */
    private final List<byte[]> recordedFrames = new ArrayList<>();

    /** The render history returned by the last {@code render} call. */
    private final List<byte[]> renderHistory = new ArrayList<>();

    /** The number of steps taken since the wrapper was created. */
    private int stepId = -1;

    /** The number of episodes seen since the wrapper was created. */
    private int episodeId = -1;

    /** The encoder used to mux the frames into a video file. */
    private VideoWriter videoWriter;

    /**
     * Create a record-video wrapper.
     *
     * @param env the environment to wrap
     * @param videoFolder the folder the recordings are stored in
     * @param episodeTrigger the episode trigger, or {@code null}
     * @param stepTrigger the step trigger, or {@code null}
     * @param videoLength the maximum recording length; {@code 0} means the
     *                   whole episode
     * @param namePrefix the prefix of the generated file names
     * @param fps the frame rate, or {@code null} to use the environment's
     *            {@code "render_fps"} metadata
     * @param disableLogger whether to disable the encoder's logging
     * @param gcTrigger the garbage-collection trigger
     * @throws IllegalArgumentException if the environment's render mode cannot
     *                                  be recorded
     */
    public RecordVideo(Env<ObsType, ActType> env, String videoFolder,
                       IntPredicate episodeTrigger, IntPredicate stepTrigger,
                       int videoLength, String namePrefix, Integer fps,
                       boolean disableLogger, IntPredicate gcTrigger) {
        super(env);
        String renderMode = env.getRenderMode();
        if (renderMode == null || renderMode.equals("human") || renderMode.equals("ansi")) {
            throw new IllegalArgumentException(
                    "Render mode is " + renderMode + ", which is incompatible with RecordVideo. "
                            + "Initialize your environment with a render_mode that returns an image, such as rgb_array.");
        }
        if (episodeTrigger == null && stepTrigger == null) {
            // ★ Python parity — upstream falls back to capped_cubic_video_schedule.
            episodeTrigger = RecordVideo::cappedCubicVideoSchedule;
        }
        this.episodeTrigger = episodeTrigger;
        this.stepTrigger = stepTrigger;
        this.gcTrigger = gcTrigger;
        this.disableLogger = disableLogger;
        this.videoFolder = new File(videoFolder).getAbsolutePath();
        this.namePrefix = namePrefix;
        this.videoLength = videoLength != 0 ? videoLength : Integer.MAX_VALUE;

        int effectiveFps = fps != null ? fps : 30;
        Object renderFps = env.getMetadata().get("render_fps");
        if (fps == null && renderFps instanceof Number) {
            effectiveFps = ((Number) renderFps).intValue();
        }
        this.framesPerSec = effectiveFps;

        // ★ Python parity — the video folder is created if it does not exist.
        new File(this.videoFolder).mkdirs();

        recordConstructorArgs("video_folder", videoFolder, "episode_trigger", episodeTrigger,
                "step_trigger", stepTrigger, "video_length", videoLength,
                "name_prefix", namePrefix, "fps", fps, "disable_logger", disableLogger,
                "gc_trigger", gcTrigger);
    }

    /**
     * Create a record-video wrapper with the upstream defaults.
     *
     * @param env the environment to wrap
     * @param videoFolder the folder the recordings are stored in
     */
    public RecordVideo(Env<ObsType, ActType> env, String videoFolder) {
        this(env, videoFolder, null, null, 0, "rl-video", null, true, episode -> true);
    }

    /**
     * Set the encoder used to mux the captured frames into a video file.
     *
     * @param videoWriter the encoder, or {@code null} to only collect frames
     */
    public void setVideoWriter(VideoWriter videoWriter) {
        this.videoWriter = videoWriter;
    }

    /**
     * The encoder used to mux the captured frames into a video file.
     *
     * @return the encoder, or {@code null}
     */
    public VideoWriter getVideoWriter() {
        return videoWriter;
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        ObsResult<ObsType> result = env.reset(seed, options);
        episodeId++;

        if (recording && videoLength == Integer.MAX_VALUE) {
            stopRecording();
        }

        if (episodeTrigger != null && episodeTrigger.test(episodeId)) {
            startRecording(namePrefix + "-episode-" + episodeId);
        }
        if (recording) {
            captureFrame();
            if (recordedFrames.size() > videoLength) {
                stopRecording();
            }
        }
        return result;
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        StepResult<ObsType> result = env.step(action);
        stepId++;

        if (stepTrigger != null && stepTrigger.test(stepId)) {
            startRecording(namePrefix + "-step-" + stepId);
        }
        if (recording) {
            captureFrame();
            if (recordedFrames.size() > videoLength) {
                stopRecording();
            }
        }
        return result;
    }

    @Override
    public Object render() {
        Object renderOut = env.render();
        if (recording && renderOut instanceof List) {
            for (Object frame : (List<?>) renderOut) {
                if (frame instanceof byte[]) {
                    recordedFrames.add((byte[]) frame);
                }
            }
        }
        if (!renderHistory.isEmpty()) {
            List<byte[]> tmpHistory = new ArrayList<>(renderHistory);
            renderHistory.clear();
            return tmpHistory;
        }
        return renderOut;
    }

    @Override
    public void close() {
        env.close();
        if (recording) {
            stopRecording();
        }
    }

    /**
     * Capture the current frame into the recording.
     *
     * <p>★ Python parity ★ — direct port of {@code RecordVideo._capture_frame}.</p>
     */
    public void captureFrame() {
        if (!recording) {
            throw new IllegalStateException("Cannot capture a frame, recording wasn't started.");
        }
        Object frame = env.render();
        if (frame instanceof List) {
            List<?> list = (List<?>) frame;
            if (list.isEmpty()) {
                // ★ Python parity — upstream warns and skips the frame.
                return;
            }
            for (Object f : list) {
                if (f instanceof byte[]) {
                    renderHistory.add((byte[]) f);
                }
            }
            frame = list.get(list.size() - 1);
        }
        if (frame instanceof byte[]) {
            recordedFrames.add((byte[]) frame);
        } else {
            stopRecording();
        }
    }

    /**
     * Start a new recording.
     *
     * <p>★ Python parity ★ — direct port of {@code RecordVideo.start_recording}.
     * If a recording is already in progress, it is stopped first.</p>
     *
     * @param videoName the name of the video (without the extension)
     */
    public void startRecording(String videoName) {
        if (recording) {
            stopRecording();
        }
        recording = true;
        this.videoName = videoName;
    }

    /**
     * Stop the current recording and save the video.
     *
     * <p>★ Python parity ★ — direct port of {@code RecordVideo.stop_recording}.</p>
     */
    public void stopRecording() {
        if (!recording) {
            throw new IllegalStateException("stop_recording was called, but no recording was started");
        }
        if (recordedFrames.isEmpty()) {
            // ★ Python parity — upstream warns and skips the empty video.
        } else if (videoWriter != null) {
            File target = new File(videoFolder, videoName + ".mp4");
            videoWriter.write(target.getAbsolutePath(), recordedFrames, framesPerSec);
        }
        recordedFrames.clear();
        recording = false;
        videoName = null;

        if (gcTrigger != null && gcTrigger.test(episodeId)) {
            System.gc();
        }
    }

    /**
     * The default episode trigger.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code gymnasium.utils.save_video.capped_cubic_video_schedule}: a
     * recording starts on every episode whose index is a power of three up to
     * 1000, and every 1000 episodes afterwards.</p>
     *
     * @param episode the episode index
     * @return {@code true} if a recording should start
     */
    public static boolean cappedCubicVideoSchedule(int episode) {
        if (episode < 1000) {
            int cubeRoot = (int) Math.cbrt(episode);
            return cubeRoot * cubeRoot * cubeRoot == episode;
        }
        return episode % 1000 == 0;
    }

    /**
     * The frames captured for the current recording.
     *
     * @return the recorded frames
     */
    public List<byte[]> getRecordedFrames() {
        return recordedFrames;
    }

    /**
     * Whether a recording is currently in progress.
     *
     * @return {@code true} while recording
     */
    public boolean isRecording() {
        return recording;
    }

    /**
     * The name of the video currently being recorded.
     *
     * @return the video name, or {@code null}
     */
    public String getVideoName() {
        return videoName;
    }

    /**
     * The absolute path of the folder the videos are written to.
     *
     * @return the video folder
     */
    public String getVideoFolder() {
        return videoFolder;
    }

    /**
     * The target frame rate of the recorded video.
     *
     * @return the frame rate
     */
    public int getFramesPerSec() {
        return framesPerSec;
    }

    /**
     * The prefix of the generated video file names.
     *
     * @return the name prefix
     */
    public String getNamePrefix() {
        return namePrefix;
    }

    /**
     * The maximum length of a recording.
     *
     * @return the video length, or {@link Integer#MAX_VALUE} for unlimited
     */
    public int getVideoLength() {
        return videoLength;
    }

    /**
     * The number of steps taken since the wrapper was created.
     *
     * @return the step id
     */
    public int getStepId() {
        return stepId;
    }

    /**
     * The number of episodes seen since the wrapper was created.
     *
     * @return the episode id
     */
    public int getEpisodeId() {
        return episodeId;
    }

    /**
     * Whether the encoder's logging is disabled.
     *
     * @return {@code true} when logging is disabled
     */
    public boolean isDisableLogger() {
        return disableLogger;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        switch (name) {
            case "episode_trigger":
                return episodeTrigger;
            case "step_trigger":
                return stepTrigger;
            case "gc_trigger":
                return gcTrigger;
            case "disable_logger":
                return disableLogger;
            case "video_folder":
                return videoFolder;
            case "frames_per_sec":
                return framesPerSec;
            case "name_prefix":
                return namePrefix;
            case "video_length":
                return videoLength;
            case "recording":
                return recording;
            case "recorded_frames":
                return recordedFrames;
            case "render_history":
                return renderHistory;
            case "step_id":
                return stepId;
            case "episode_id":
                return episodeId;
            default:
                return super.localWrapperAttr(name);
        }
    }

    /**
     * The interface for encoding a sequence of RGB frames into a video file.
     *
     * <p>★ Python parity ★ — upstream uses {@code moviepy}'s
     * {@code ImageSequenceClip}.  The Java port abstracts the codec away so
     * that the deployment can plug in whichever encoder is available.</p>
     */
    public interface VideoWriter {

        /**
         * Write the frames into a video file.
         *
         * @param path the output path
         * @param frames the row-major RGB frames
         * @param fps the frame rate
         */
        void write(String path, List<byte[]> frames, int fps);
    }
}
