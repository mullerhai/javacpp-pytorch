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
package org.bytedeco.pytorch.rl.gymnasium.wrappers.vector;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.function.IntPredicate;

import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.vector.AutoresetMode;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorStepResult;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorWrapper;

/**
 * Adds support for video recording for vector-based environments.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/vector/rendering.py}
 * {@code class RecordVideo}:</p>
 *
 * <pre>{@code
 * class RecordVideo(VectorWrapper, gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, video_folder, video_aspect_ratio=(1, 1),
 *                  record_first_only=False, episode_trigger=None, step_trigger=None,
 *                  video_length=0, name_prefix="rl-video", fps=None,
 *                  disable_logger=True, gc_trigger=lambda episode: True):
 *         VectorWrapper.__init__(self, env)
 *
 *         if env.render_mode in {None, "human", "ansi"}:
 *             raise ValueError(...)
 *
 *         if episode_trigger is None and step_trigger is None:
 *             episode_trigger = capped_cubic_video_schedule
 *
 *         autoreset_mode = env.metadata.get("autoreset_mode", None)
 *         if autoreset_mode is not None:
 *             self.autoreset_mode = autoreset_mode
 *         else:
 *             warn(f"{env} metadata doesn't specify its autoreset mode ...")
 *             self.autoreset_mode = gym.vector.AutoresetMode.NEXT_STEP
 *
 *         self.has_autoreset = False
 *
 *         self.episode_trigger = episode_trigger
 *         self.step_trigger = step_trigger
 *         self.disable_logger = disable_logger
 *         self.gc_trigger = gc_trigger
 *
 *         self.record_first_only = record_first_only
 *         self.video_aspect_ratio = video_aspect_ratio
 *         self.frame_cols = -1
 *         self.frame_rows = -1
 *
 *         self.video_folder = os.path.abspath(video_folder)
 *         os.makedirs(self.video_folder, exist_ok=True)
 *
 *         if fps is None:
 *             fps = self.metadata.get("render_fps", 30)
 *         self.frames_per_sec = fps
 *         self.name_prefix = name_prefix
 *         self._video_name = None
 *         self.video_length = video_length if video_length != 0 else float("inf")
 *         self.recording = False
 *         self.recorded_frames = []
 *         self.render_history = []
 *
 *         self.step_id = -1
 *         self.episode_id = -1
 *
 *     def _get_concat_frame_shape(self, n_frames, h, w):
 *         target_video_aspect_ratio = self.video_aspect_ratio[0] / self.video_aspect_ratio[1]
 *         best_rows, best_cols = 1, n_frames
 *         min_diff = np.inf
 *         for rows in range(1, int(n_frames**0.5) + 1):
 *             if n_frames % rows == 0:
 *                 cols = n_frames // rows
 *                 total_height = rows * h
 *                 total_width = cols * w
 *                 aspect = total_width / total_height
 *                 diff = abs(aspect - target_video_aspect_ratio)
 *                 if diff < min_diff:
 *                     min_diff = diff
 *                     best_rows, best_cols = rows, cols
 *         self.frame_rows = best_rows
 *         self.frame_cols = best_cols
 *
 *     def _concat_frames(self, frames):
 *         frames = np.array(frames)
 *         n_frames, h, w, c = frames.shape
 *         grid = np.zeros((self.frame_rows * h, self.frame_cols * w, c), dtype=frames.dtype)
 *         for idx in range(n_frames):
 *             r = idx // self.frame_cols
 *             c_ = idx % self.frame_cols
 *             grid[r * h : (r + 1) * h, c_ * w : (c_ + 1) * w] = frames[idx]
 *         return grid
 *
 *     def _capture_frame(self):
 *         envs_frame = self.env.render()
 *         assert len(envs_frame) == self.num_envs
 *
 *         if self.record_first_only:
 *             envs_frame = [envs_frame[0]]
 *
 *         if self.frame_cols == -1 or self.frame_rows == -1:
 *             n_frames = len(envs_frame)
 *             h, w, c = envs_frame[0].shape
 *             self._get_concat_frame_shape(n_frames, h, w)
 *
 *         concatenated_envs_frame = self._concat_frames(envs_frame)
 *         self.recorded_frames.append(concatenated_envs_frame)
 *
 *     def reset(self, *, seed=None, options=None):
 *         if options is None or "reset_mask" not in options or options["reset_mask"][0]:
 *             self.episode_id += 1
 *
 *             if self.recording and self.video_length == float("inf"):
 *                 self.stop_recording()
 *
 *             if self.episode_trigger and self.episode_trigger(self.episode_id):
 *                 self.start_recording(f"{self.name_prefix}-episode-{self.episode_id}")
 *
 *         obs, info = super().reset(seed=seed, options=options)
 *
 *         if self.recording:
 *             self._capture_frame()
 *             if len(self.recorded_frames) > self.video_length:
 *                 self.stop_recording()
 *
 *         self.has_autoreset = False
 *
 *         return obs, info
 *
 *     def step(self, actions):
 *         obs, rewards, terminations, truncations, info = self.env.step(actions)
 *         self.step_id += 1
 *
 *         if self.autoreset_mode == gym.vector.AutoresetMode.NEXT_STEP:
 *             if self.has_autoreset:
 *                 self.episode_id += 1
 *                 if self.recording and self.video_length == float("inf"):
 *                     self.stop_recording()
 *
 *                 if self.episode_trigger and self.episode_trigger(self.episode_id):
 *                     self.start_recording(f"{self.name_prefix}-episode-{self.episode_id}")
 *             self.has_autoreset = terminations[0] or truncations[0]
 *         elif self.autoreset_mode == gym.vector.AutoresetMode.SAME_STEP and (
 *             terminations[0] or truncations[0]
 *         ):
 *             self.episode_id += 1
 *             if self.recording and self.video_length == float("inf"):
 *                 self.stop_recording()
 *
 *             if self.episode_trigger and self.episode_trigger(self.episode_id):
 *                 self.start_recording(f"{self.name_prefix}-episode-{self.episode_id}")
 *
 *         if self.step_trigger and self.step_trigger(self.step_id):
 *             self.start_recording(f"{self.name_prefix}-step-{self.step_id}")
 *
 *         if self.recording:
 *             self._capture_frame()
 *
 *             if len(self.recorded_frames) > self.video_length:
 *                 self.stop_recording()
 *
 *         return obs, rewards, terminations, truncations, info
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
 *     def start_recording(self, video_name):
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
 * <p>★ Key behaviour ★ — the frames of the sub-environments are laid out in
 * a grid whose shape is chosen so that the grid's aspect ratio is as close
 * as possible to {@code video_aspect_ratio}.</p>
 *
 * <p>★ Java note ★ — as in the single-environment
 * {@link org.bytedeco.pytorch.rl.gymnasium.wrappers.RecordVideo}, the actual
 * encoding is delegated to a pluggable {@link VideoWriter}.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class RecordVideo<ObsType, ActType>
        extends VectorWrapper<ObsType, ActType, ObsType, ActType> {

    /** The trigger deciding whether an episode starts a recording. */
    private final IntPredicate episodeTrigger;

    /** The trigger deciding whether a step starts a recording. */
    private final IntPredicate stepTrigger;

    /** The trigger deciding whether a garbage collection is performed. */
    private final IntPredicate gcTrigger;

    /** Whether the video encoder's own logging is disabled. */
    private final boolean disableLogger;

    /** Whether only the first sub-environment is recorded. */
    private final boolean recordFirstOnly;

    /** The desired aspect ratio of the concatenated video. */
    private final double[] videoAspectRatio;

    /** The number of columns in the frame grid. */
    private int frameCols = -1;

    /** The number of rows in the frame grid. */
    private int frameRows = -1;

    /** The absolute path of the folder the videos are written to. */
    private final String videoFolder;

    /** The target frame rate of the recorded video. */
    private final int framesPerSec;

    /** The prefix of the generated video file names. */
    private final String namePrefix;

    /** The maximum length of a recording; {@link Integer#MAX_VALUE} means "unlimited". */
    private final int videoLength;

    /** The autoreset mode of the wrapped environment. */
    private AutoresetMode autoresetMode;

    /** Whether the previous step ended an episode (next-step autoreset). */
    private boolean hasAutoreset;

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
     * Create a vector record-video wrapper.
     *
     * @param env the vector environment to wrap
     * @param videoFolder the folder the recordings are stored in
     * @param videoAspectRatio the desired aspect ratio, {@code {width, height}}
     * @param recordFirstOnly whether only the first sub-environment is recorded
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
    public RecordVideo(VectorEnv<ObsType, ActType> env, String videoFolder,
                       double[] videoAspectRatio, boolean recordFirstOnly,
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
        this.recordFirstOnly = recordFirstOnly;
        this.videoAspectRatio = videoAspectRatio != null ? videoAspectRatio : new double[]{1.0, 1.0};
        this.videoFolder = new File(videoFolder).getAbsolutePath();
        this.namePrefix = namePrefix;
        this.videoLength = videoLength != 0 ? videoLength : Integer.MAX_VALUE;

        // ★ Python parity — the autoreset mode is read from the metadata.
        Object mode = env.getMetadata() == null ? null : env.getMetadata().get("autoreset_mode");
        if (mode instanceof AutoresetMode) {
            this.autoresetMode = (AutoresetMode) mode;
        } else if (mode instanceof String) {
            this.autoresetMode = AutoresetMode.fromValue((String) mode);
        } else {
            // ★ Python parity — upstream warns and defaults to NEXT_STEP.
            this.autoresetMode = AutoresetMode.NEXT_STEP;
        }

        int effectiveFps = fps != null ? fps : 30;
        Object renderFps = env.getMetadata() == null ? null : env.getMetadata().get("render_fps");
        if (fps == null && renderFps instanceof Number) {
            effectiveFps = ((Number) renderFps).intValue();
        }
        this.framesPerSec = effectiveFps;

        // ★ Python parity — the video folder is created if it does not exist.
        new File(this.videoFolder).mkdirs();

        recordConstructorArgs("video_folder", videoFolder,
                "video_aspect_ratio", this.videoAspectRatio,
                "record_first_only", recordFirstOnly,
                "episode_trigger", episodeTrigger,
                "step_trigger", stepTrigger,
                "video_length", videoLength,
                "name_prefix", namePrefix,
                "fps", fps,
                "disable_logger", disableLogger,
                "gc_trigger", gcTrigger);
    }

    /**
     * Create a vector record-video wrapper with the upstream defaults.
     *
     * @param env the vector environment to wrap
     * @param videoFolder the folder the recordings are stored in
     */
    public RecordVideo(VectorEnv<ObsType, ActType> env, String videoFolder) {
        this(env, videoFolder, new double[]{1.0, 1.0}, false, null, null, 0,
                "rl-video", null, true, episode -> true);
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
    public ObsType[] reset(int seed, Options options) {
        // ★ Python parity — the episode counter advances unless the reset
        //   explicitly targets a subset of the sub-environments.
        boolean advanceEpisode = options == null || !options.containsKey("reset_mask")
                || truthy(options.get("reset_mask"));
        if (advanceEpisode) {
            episodeId++;

            if (recording && videoLength == Integer.MAX_VALUE) {
                stopRecording();
            }

            if (episodeTrigger != null && episodeTrigger.test(episodeId)) {
                startRecording(namePrefix + "-episode-" + episodeId);
            }
        }

        ObsType[] obs = env.reset(seed, options);

        if (recording) {
            captureFrame();
            if (recordedFrames.size() > videoLength) {
                stopRecording();
            }
        }

        hasAutoreset = false;
        return obs;
    }

    @Override
    public VectorStepResult<ObsType> step(ActType[] actions) {
        VectorStepResult<ObsType> result = env.step(actions);
        stepId++;

        boolean[] terminations = result.terminations();
        boolean[] truncations = result.truncations();
        boolean firstTerminated = terminations != null && terminations.length > 0 && terminations[0];
        boolean firstTruncated = truncations != null && truncations.length > 0 && truncations[0];

        if (autoresetMode == AutoresetMode.NEXT_STEP) {
            if (hasAutoreset) {
                episodeId++;
                if (recording && videoLength == Integer.MAX_VALUE) {
                    stopRecording();
                }
                if (episodeTrigger != null && episodeTrigger.test(episodeId)) {
                    startRecording(namePrefix + "-episode-" + episodeId);
                }
            }
            hasAutoreset = firstTerminated || firstTruncated;
        } else if (autoresetMode == AutoresetMode.SAME_STEP
                && (firstTerminated || firstTruncated)) {
            episodeId++;
            if (recording && videoLength == Integer.MAX_VALUE) {
                stopRecording();
            }
            if (episodeTrigger != null && episodeTrigger.test(episodeId)) {
                startRecording(namePrefix + "-episode-" + episodeId);
            }
        }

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
    public Object[] render() {
        Object[] renderOut = env.render();
        if (recording && renderOut != null) {
            for (Object frame : renderOut) {
                if (frame instanceof byte[]) {
                    recordedFrames.add((byte[]) frame);
                }
            }
        }
        if (!renderHistory.isEmpty()) {
            List<byte[]> tmpHistory = new ArrayList<>(renderHistory);
            renderHistory.clear();
            Object[] merged = new Object[tmpHistory.size() + (renderOut == null ? 0 : renderOut.length)];
            int i = 0;
            for (byte[] frame : tmpHistory) {
                merged[i++] = frame;
            }
            if (renderOut != null) {
                for (Object frame : renderOut) {
                    merged[i++] = frame;
                }
            }
            return merged;
        }
        return renderOut;
    }

    @Override
    public void close() {
        super.close();
        if (recording) {
            stopRecording();
        }
    }

    /**
     * Capture the current frame of all sub-environments into the recording.
     *
     * <p>★ Python parity ★ — direct port of {@code RecordVideo._capture_frame}.</p>
     */
    public void captureFrame() {
        if (!recording) {
            throw new IllegalStateException("Cannot capture a frame, recording wasn't started.");
        }
        Object[] envsFrame = env.render();
        if (envsFrame == null) {
            return;
        }
        if (envsFrame.length != getNumEnvs()) {
            throw new IllegalStateException(
                    "Expected one frame per sub-environment, got " + envsFrame.length
                            + " for " + getNumEnvs() + " sub-environments");
        }

        byte[][] frames = new byte[envsFrame.length][];
        for (int i = 0; i < envsFrame.length; i++) {
            if (!(envsFrame[i] instanceof byte[])) {
                throw new IllegalStateException(
                        "Expected `env.render()` to return a numpy array, actually returned "
                                + envsFrame[i].getClass().getSimpleName());
            }
            frames[i] = (byte[]) envsFrame[i];
        }

        if (recordFirstOnly) {
            byte[][] first = new byte[1][];
            first[0] = frames[0];
            frames = first;
        }

        if (frameCols == -1 || frameRows == -1) {
            int nFrames = frames.length;
            int[] dims = frameDims(frames[0]);
            getConcatFrameShape(nFrames, dims[0], dims[1]);
        }

        recordedFrames.add(concatFrames(frames));
    }

    /**
     * Compute the grid shape used to concatenate the frames.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code RecordVideo._get_concat_frame_shape}: among all the grid shapes
     * whose row count divides the frame count, the one whose aspect ratio is
     * closest to the target is chosen.</p>
     *
     * @param nFrames the number of frames to concatenate
     * @param h the height of one frame
     * @param w the width of one frame
     */
    public void getConcatFrameShape(int nFrames, int h, int w) {
        double targetVideoAspectRatio = videoAspectRatio[0] / videoAspectRatio[1];
        int bestRows = 1;
        int bestCols = nFrames;
        double minDiff = Double.POSITIVE_INFINITY;
        for (int rows = 1; rows <= (int) Math.sqrt(nFrames); rows++) {
            if (nFrames % rows == 0) {
                int cols = nFrames / rows;
                double totalHeight = rows * (double) h;
                double totalWidth = cols * (double) w;
                double aspect = totalWidth / totalHeight;
                double diff = Math.abs(aspect - targetVideoAspectRatio);
                if (diff < minDiff) {
                    minDiff = diff;
                    bestRows = rows;
                    bestCols = cols;
                }
            }
        }
        this.frameRows = bestRows;
        this.frameCols = bestCols;
    }

    /**
     * The optimal grid shape for a video of {@code nFrames} frames.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code RecordVideo._get_concat_frame_shape}.  Python's leading
     * underscore marks a private method; this alias keeps the Python
     * visible name available.</p>
     *
     * @param nFrames the number of frames to concatenate
     * @param h the height of one frame
     * @param w the width of one frame
     */
    public void getconcatframeshape(int nFrames, int h, int w) {
        getConcatFrameShape(nFrames, h, w);
    }

    /**
     * Concatenate a list of frames into one large frame.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code RecordVideo._concat_frames}.</p>
     *
     * @param frames the frames to concatenate
     * @return the concatenated frame
     */
    public byte[] concatFrames(byte[][] frames) {
        int nFrames = frames.length;
        int[] dims = frameDims(frames[0]);
        int h = dims[0];
        int w = dims[1];
        int c = frames[0].length / Math.max(1, h * w);

        byte[] grid = new byte[frameRows * h * frameCols * w * c];
        for (int idx = 0; idx < nFrames; idx++) {
            int r = idx / frameCols;
            int cIdx = idx % frameCols;
            byte[] frame = frames[idx];
            int[] frameDims = frameDims(frame);
            int fh = frameDims[0];
            int fw = frameDims[1];
            int fc = frame.length / Math.max(1, fh * fw);
            for (int y = 0; y < fh; y++) {
                int dstRow = r * h + y;
                if (dstRow >= frameRows * h) {
                    break;
                }
                for (int x = 0; x < fw; x++) {
                    int dstCol = cIdx * w + x;
                    if (dstCol >= frameCols * w) {
                        break;
                    }
                    int srcBase = (y * fw + x) * fc;
                    int dstBase = (dstRow * frameCols * w + dstCol) * c;
                    for (int ch = 0; ch < Math.min(fc, c); ch++) {
                        grid[dstBase + ch] = frame[srcBase + ch];
                    }
                }
            }
        }
        return grid;
    }

    /**
     * Concatenate a list of frames into one large frame.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code RecordVideo._concat_frames}.  Python's leading underscore marks
     * a private method; this alias keeps the Python visible name
     * available.</p>
     *
     * @param frames the frames to concatenate
     * @return the concatenated frame
     */
    public byte[] concatframes(byte[][] frames) {
        return concatFrames(frames);
    }

    /**
     * Infer the height and the width of a flat RGB frame.
     *
     * <p>★ Python parity ★ — upstream reads the size off the frame
     * array's {@code shape}; the Java port flattens the frame, so the
     * authoritative size comes from
     * {@link VectorEnv#getRenderFrameSize()}.</p>
     *
     * @param frame the frame pixels
     * @return the {@code {height, width}} pair
     */
    private int[] frameDims(byte[] frame) {
        int[] declared = getRenderFrameSize();
        if (declared != null && declared.length == 2 && declared[0] > 0 && declared[1] > 0) {
            return new int[]{declared[1], declared[0]};
        }
        int pixels = frame.length / 3;
        int width = (int) Math.round(Math.sqrt(pixels));
        if (width < 1) {
            width = 1;
        }
        int height = Math.max(1, pixels / width);
        return new int[]{height, width};
    }

    /**
     * Start a new recording.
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
     * {@code gymnasium.utils.save_video.capped_cubic_video_schedule}.</p>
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
     * The autoreset mode of the wrapped environment.
     *
     * @return the autoreset mode
     */
    public AutoresetMode getAutoresetMode() {
        return autoresetMode;
    }

    /**
     * The number of rows in the frame grid.
     *
     * @return the row count
     */
    public int getFrameRows() {
        return frameRows;
    }

    /**
     * The number of columns in the frame grid.
     *
     * @return the column count
     */
    public int getFrameCols() {
        return frameCols;
    }

    /**
     * Whether only the first sub-environment is recorded.
     *
     * @return {@code true} when only the first sub-environment is recorded
     */
    public boolean isRecordFirstOnly() {
        return recordFirstOnly;
    }

    /**
     * Whether the encoder's logging is disabled.
     *
     * @return {@code true} when logging is disabled
     */
    public boolean isDisableLogger() {
        return disableLogger;
    }

    /**
     * Interpret an option value as a boolean.
     *
     * @param value the option value
     * @return the boolean value
     */
    private static boolean truthy(Object value) {
        if (value instanceof Boolean) {
            return (Boolean) value;
        }
        if (value instanceof Object[]) {
            Object[] array = (Object[]) value;
            return array.length > 0 && truthy(array[0]);
        }
        if (value instanceof List) {
            List<?> list = (List<?>) value;
            return !list.isEmpty() && truthy(list.get(0));
        }
        return value != null;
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
