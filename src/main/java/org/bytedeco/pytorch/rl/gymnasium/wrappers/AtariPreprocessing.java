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

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;

/**
 * Implements the common preprocessing techniques for Atari environments
 * (excluding frame stacking).
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/atari_preprocessing.py}
 * {@code class AtariPreprocessing}:</p>
 *
 * <pre>{@code
 * class AtariPreprocessing(gym.Wrapper, gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, noop_max=30, frame_skip=4, screen_size=84,
 *                  terminal_on_life_loss=False, grayscale_obs=True,
 *                  grayscale_newaxis=False, scale_obs=False):
 *         if frame_skip <= 0:
 *             raise ValueError(f"Expect the `frame_skip` to be positive, actually: {frame_skip}")
 *         if not ((isinstance(screen_size, int) and screen_size > 0)
 *                 or (isinstance(screen_size, tuple) and len(screen_size) == 2
 *                     and all(isinstance(size, int) and size > 0 for size in screen_size))):
 *             raise ValueError(f"Expect the `screen_size` to be positive, actually: {screen_size}")
 *         if frame_skip > 1 and getattr(env.unwrapped, "_frameskip", None) != 1:
 *             raise ValueError("Disable frame-skipping in the original env. ...")
 *         if noop_max < 0:
 *             raise ValueError(f"Expect the `noop_max` to be non-negative, actually: {noop_max}")
 *
 *         self.noop_max = noop_max
 *         if noop_max > 0:
 *             if env.unwrapped.get_action_meanings()[0] != "NOOP":
 *                 raise ValueError("When noop_max > 0, the first action meaning must be 'NOOP'")
 *
 *         self.frame_skip = frame_skip
 *         self.screen_size = (screen_size, screen_size) if isinstance(screen_size, int) else screen_size
 *         self.terminal_on_life_loss = terminal_on_life_loss
 *         self.grayscale_obs = grayscale_obs
 *         self.grayscale_newaxis = grayscale_newaxis
 *         self.scale_obs = scale_obs
 *
 *         if not isinstance(env.observation_space, Box):
 *             raise TypeError("AtariPreprocessing wrapper requires a Box observation space")
 *
 *         self.lives = 0
 *         self.game_over = False
 *
 *         _low, _high, _dtype = (0, 1, np.float32) if scale_obs else (0, 255, np.uint8)
 *         _shape = (self.screen_size[1], self.screen_size[0], 1 if grayscale_obs else 3)
 *         if grayscale_obs and not grayscale_newaxis:
 *             _shape = _shape[:-1]
 *         self.observation_space = Box(low=_low, high=_high, shape=_shape, dtype=_dtype)
 *
 *     def step(self, action):
 *         total_reward, terminated, truncated, info = 0.0, False, False, {}
 *
 *         for t in range(self.frame_skip):
 *             _, reward, terminated, truncated, info = self.env.step(action)
 *             total_reward += reward
 *             self.game_over = terminated
 *
 *             if self.terminal_on_life_loss:
 *                 new_lives = self.ale.lives()
 *                 terminated = terminated or new_lives < self.lives
 *                 self.game_over = terminated
 *                 self.lives = new_lives
 *
 *             if terminated or truncated:
 *                 break
 *             if t == self.frame_skip - 2:
 *                 self.ale.getScreenGrayscale(self.obs_buffer[1])  # or getScreenRGB
 *             elif t == self.frame_skip - 1:
 *                 self.ale.getScreenGrayscale(self.obs_buffer[0])  # or getScreenRGB
 *         return self._get_obs(), total_reward, terminated, truncated, info
 *
 *     def reset(self, *, seed=None, options=None):
 *         _, reset_info = self.env.reset(seed=seed, options=options)
 *
 *         noops = (self.env.unwrapped.np_random.integers(1, self.noop_max + 1)
 *                  if self.noop_max > 0 else 0)
 *         for _ in range(noops):
 *             _, _, terminated, truncated, step_info = self.env.step(0)
 *             reset_info.update(step_info)
 *             if terminated or truncated:
 *                 _, reset_info = self.env.reset(seed=seed, options=options)
 *
 *         self.lives = self.ale.lives()
 *         self.ale.getScreenGrayscale(self.obs_buffer[0])
 *         self.obs_buffer[1].fill(0)
 *
 *         return self._get_obs(), reset_info
 *
 *     def _get_obs(self):
 *         if self.frame_skip > 1:
 *             np.maximum(self.obs_buffer[0], self.obs_buffer[1], out=self.obs_buffer[0])
 *         obs = cv2.resize(self.obs_buffer[0], self.screen_size, interpolation=cv2.INTER_AREA)
 *         if self.scale_obs:
 *             obs = np.asarray(obs, dtype=np.float32) / 255.0
 *         else:
 *             obs = np.asarray(obs, dtype=np.uint8)
 *         if self.grayscale_obs and self.grayscale_newaxis:
 *             obs = np.expand_dims(obs, axis=-1)
 *         return obs
 * }</pre>
 *
 * <p>★ Java note ★ — upstream reads the frames straight out of the ALE
 * emulator ({@code ale.getScreenGrayscale}) and resizes them with OpenCV.
 * The Java port keeps the identical control flow but obtains the frames
 * through a pluggable {@link ScreenSource}, so that it works with the ALE
 * Java bindings as well as with any environment exposing the raw frame.
 * The resize uses the same <b>area-averaging</b> resampling as OpenCV's
 * {@code INTER_AREA}, implemented locally (see
 * {@link ResizeObservation}).</p>
 *
 * @param <ObsType> the observation type of the wrapped environment
 * @param <ActType> the action type
 */
public class AtariPreprocessing<ObsType, ActType> extends Wrapper<float[], ActType> {

    /** The maximum number of no-op actions taken on reset. */
    private final int noopMax;

    /** The number of frames stepped per agent action. */
    private final int frameSkip;

    /** The target screen width. */
    private final int screenWidth;

    /** The target screen height. */
    private final int screenHeight;

    /** Whether a lost life terminates the episode. */
    private final boolean terminalOnLifeLoss;

    /** Whether the observation is grayscale. */
    private final boolean grayscaleObs;

    /** Whether a channel axis is added to the grayscale observation. */
    private final boolean grayscaleNewaxis;

    /** Whether the observation is scaled to {@code [0, 1)}. */
    private final boolean scaleObs;

    /** The buffer holding the two most recent frames. */
    private final float[][] obsBuffer;

    /** The number of remaining lives. */
    private int lives;

    /** Whether the game is over. */
    private boolean gameOver;

    /** The source of the raw emulator frames. */
    private final ScreenSource screenSource;

    /** The wrapped environment, kept with its original observation type. */
    private final Env<ObsType, ActType> innerEnv;

    /**
     * The source of the raw emulator frames.
     *
     * <p>★ Python parity ★ — upstream uses the ALE emulator's
     * {@code getScreenGrayscale} / {@code getScreenRGB} methods.  The Java
     * port abstracts this behind an interface so that the wrapper can be
     * driven by the ALE Java bindings or by any environment exposing the
     * raw frame.</p>
     */
    public interface ScreenSource {

        /**
         * Get the number of remaining lives.
         *
         * @return the life count
         */
        int lives();

        /**
         * Get the current screen as a grayscale image.
         *
         * @param height the source height
         * @param width the source width
         * @return the row-major grayscale pixels
         */
        float[] getScreenGrayscale(int height, int width);

        /**
         * Get the current screen as an RGB image.
         *
         * @param height the source height
         * @param width the source width
         * @return the row-major RGB pixels
         */
        float[] getScreenRgb(int height, int width);

        /**
         * Get the meanings of the environment's actions.
         *
         * @return the action meanings
         */
        java.util.List<String> getActionMeanings();
    }

    /**
     * Create an Atari preprocessing wrapper.
     *
     * @param env the environment to wrap
     * @param screenSource the source of the raw emulator frames
     * @param noopMax the maximum number of no-op actions on reset
     * @param frameSkip the number of frames stepped per agent action
     * @param screenSize the target screen size, either a single number (a
     *                  square) or a {@code {width, height}} pair
     * @param terminalOnLifeLoss whether a lost life terminates the episode
     * @param grayscaleObs whether the observation is grayscale
     * @param grayscaleNewaxis whether a channel axis is added
     * @param scaleObs whether the observation is scaled to {@code [0, 1)}
     * @throws IllegalArgumentException if the parameters are invalid
     * @throws IllegalStateException if the observation space is not a
     *                               {@link Box}
     */
    @SuppressWarnings("unchecked")
    public AtariPreprocessing(Env<ObsType, ActType> env, ScreenSource screenSource,
                              int noopMax, int frameSkip, int[] screenSize,
                              boolean terminalOnLifeLoss, boolean grayscaleObs,
                              boolean grayscaleNewaxis, boolean scaleObs) {
        super((Env<float[], ActType>) env);
        this.innerEnv = env;
        this.screenSource = screenSource;

        if (frameSkip <= 0) {
            throw new IllegalArgumentException(
                    "Expect the `frame_skip` to be positive, actually: " + frameSkip);
        }
        if (screenSize == null || screenSize.length != 1 && screenSize.length != 2) {
            throw new IllegalArgumentException(
                    "Expect the `screen_size` to be positive, actually: " + java.util.Arrays.toString(screenSize));
        }
        int width;
        int height;
        if (screenSize.length == 1) {
            width = screenSize[0];
            height = screenSize[0];
        } else {
            width = screenSize[0];
            height = screenSize[1];
        }
        if (width <= 0 || height <= 0) {
            throw new IllegalArgumentException(
                    "Expect the `screen_size` to be positive, actually: " + java.util.Arrays.toString(screenSize));
        }
        if (noopMax < 0) {
            throw new IllegalArgumentException(
                    "Expect the `noop_max` to be non-negative, actually: " + noopMax);
        }
        this.noopMax = noopMax;
        if (noopMax > 0 && screenSource != null) {
            java.util.List<String> meanings = screenSource.getActionMeanings();
            if (meanings == null || meanings.isEmpty() || !"NOOP".equals(meanings.get(0))) {
                throw new IllegalArgumentException(
                        "When noop_max > 0, the first action meaning must be 'NOOP'");
            }
        }
        this.frameSkip = frameSkip;
        this.screenWidth = width;
        this.screenHeight = height;
        this.terminalOnLifeLoss = terminalOnLifeLoss;
        this.grayscaleObs = grayscaleObs;
        this.grayscaleNewaxis = grayscaleNewaxis;
        this.scaleObs = scaleObs;

        if (!(env.getObservationSpace() instanceof Box)) {
            throw new IllegalStateException(
                    "AtariPreprocessing wrapper requires a Box observation space, got "
                            + (env.getObservationSpace() == null ? "null"
                                    : env.getObservationSpace().getClass().getSimpleName()));
        }
        Box obsSpace = (Box) env.getObservationSpace();
        long[] obsShape = obsSpace.getShape();
        if (obsShape.length < 2) {
            throw new IllegalStateException(
                    "AtariPreprocessing requires an image observation space, got shape "
                            + java.util.Arrays.toString(obsShape));
        }
        this.sourceWidthField = (int) obsShape[obsShape.length - 2];
        this.sourceHeightField = (int) obsShape[obsShape.length - 3 >= 0 ? obsShape.length - 3 : 0];
        int sourceHeight = sourceHeightField;
        int sourceWidth = sourceWidthField;

        if (grayscaleObs) {
            obsBuffer = new float[][]{
                    new float[sourceHeight * sourceWidth],
                    new float[sourceHeight * sourceWidth]};
        } else {
            obsBuffer = new float[][]{
                    new float[sourceHeight * sourceWidth * 3],
                    new float[sourceHeight * sourceWidth * 3]};
        }

        long[] shape = grayscaleObs
                ? (grayscaleNewaxis ? new long[]{screenHeight, screenWidth, 1}
                                   : new long[]{screenHeight, screenWidth})
                : new long[]{screenHeight, screenWidth, 3};
        setObservationSpace(new Box(scaleObs ? 0f : 0f, scaleObs ? 1f : 255f, shape,
                scaleObs ? "float32" : "uint8"));

        recordConstructorArgs("noop_max", noopMax, "frame_skip", frameSkip,
                "screen_size", screenSize, "terminal_on_life_loss", terminalOnLifeLoss,
                "grayscale_obs", grayscaleObs, "grayscale_newaxis", grayscaleNewaxis,
                "scale_obs", scaleObs);
    }

    /**
     * Create an Atari preprocessing wrapper with the upstream defaults.
     *
     * @param env the environment to wrap
     * @param screenSource the source of the raw emulator frames
     */
    public AtariPreprocessing(Env<ObsType, ActType> env, ScreenSource screenSource) {
        this(env, screenSource, 30, 4, new int[]{84}, false, true, false, false);
    }

    @Override
    public StepResult<float[]> step(ActType action) {
        double totalReward = 0.0;
        boolean terminated = false;
        boolean truncated = false;
        Map<String, Object> info = new java.util.LinkedHashMap<>();

        for (int t = 0; t < frameSkip; t++) {
            StepResult<ObsType> result = innerEnv.step(action);
            totalReward += result.reward();
            terminated = result.terminated();
            truncated = result.truncated();
            info = result.info();
            gameOver = terminated;

            if (terminalOnLifeLoss) {
                int newLives = screenSource.lives();
                terminated = terminated || newLives < lives;
                gameOver = terminated;
                lives = newLives;
            }

            if (terminated || truncated) {
                break;
            }
            if (t == frameSkip - 2) {
                captureInto(obsBuffer[1]);
            } else if (t == frameSkip - 1) {
                captureInto(obsBuffer[0]);
            }
        }
        return new StepResult<>(getObs(), totalReward, terminated, truncated, info);
    }

    @Override
    public ObsResult<float[]> reset(int seed, Options options) {
        ObsResult<ObsType> result = innerEnv.reset(seed, options);
        Map<String, Object> resetInfo = new java.util.LinkedHashMap<>(result.info());

        // ★ Python parity — the no-op reset takes a random number of no-ops.
        int noops = noopMax > 0 ? innerEnv.getNpRandom().nextInt(1, noopMax + 1) : 0;
        for (int i = 0; i < noops; i++) {
            StepResult<ObsType> stepResult = innerEnv.step(actionZero());
            resetInfo.putAll(stepResult.info());
            if (stepResult.terminated() || stepResult.truncated()) {
                resetInfo = new java.util.LinkedHashMap<>(innerEnv.reset(seed, options).info());
            }
        }

        lives = screenSource.lives();
        captureInto(obsBuffer[0]);
        java.util.Arrays.fill(obsBuffer[1], 0f);

        return new ObsResult<>(getObs(), resetInfo);
    }

    /**
     * The zero action used for the no-op reset.
     *
     * <p>★ Python parity ★ — upstream uses the integer action {@code 0}.</p>
     *
     * @return the zero action
     */
    @SuppressWarnings("unchecked")
    private ActType actionZero() {
        return (ActType) Integer.valueOf(0);
    }

    /**
     * Capture the current screen into one of the observation buffers.
     *
     * @param buffer the target buffer
     */
    private void captureInto(float[] buffer) {
        float[] screen = grayscaleObs
                ? screenSource.getScreenGrayscale(sourceHeightField, sourceWidthField)
                : screenSource.getScreenRgb(sourceHeightField, sourceWidthField);
        System.arraycopy(screen, 0, buffer, 0, Math.min(screen.length, buffer.length));
    }

    /**
     * Build the observation from the buffers.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code AtariPreprocessing._get_obs}.</p>
     *
     * @return the preprocessed observation
     */
    public float[] getObs() {
        // ★ Python parity — more efficient in-place pooling.
        if (frameSkip > 1) {
            for (int i = 0; i < obsBuffer[0].length; i++) {
                obsBuffer[0][i] = Math.max(obsBuffer[0][i], obsBuffer[1][i]);
            }
        }

        float[] resized = resizeArea(obsBuffer[0], sourceHeight(), sourceWidth(), channels());

        if (scaleObs) {
            float[] out = new float[resized.length];
            for (int i = 0; i < resized.length; i++) {
                out[i] = resized[i] / 255f;
            }
            return out;
        }
        return resized;
    }

    /**
     * The preprocessed observation.
     *
     * <p>★ Python parity ★ — direct port of the {@code _get_obs} method
     * of {@code AtariPreprocessing}.  Python's leading underscore marks a
     * private method; the Java port exposes it under the same
     * underscore-free name, {@link #getObs()}, and keeps this alias so
     * that the class is a drop-in replacement.</p>
     *
     * @return the preprocessed observation
     */
    public float[] getobs() {
        return getObs();
    }

    /**
     * The number of channels of the buffered frame.
     *
     * @return {@code 1} for grayscale, {@code 3} for RGB
     */
    private int channels() {
        return grayscaleObs ? 1 : 3;
    }

    /**
     * The height of the source frame.
     *
     * @return the source height
     */
    private int sourceHeight() {
        return sourceHeightField;
    }

    /**
     * The width of the source frame.
     *
     * @return the source width
     */
    private int sourceWidth() {
        return sourceWidthField;
    }

    /** The source frame width. */
    private int sourceWidthField;

    /** The source frame height. */
    private int sourceHeightField;

    /**
     * The number of pixels of the source frame.
     *
     * @return the pixel count
     */
    private int sourcePixelCount() {
        return sourceHeightField * sourceWidthField;
    }

    /**
     * Resize an image using area averaging (OpenCV's {@code INTER_AREA}).
     *
     * @param src the source pixels
     * @param srcHeight the source height
     * @param srcWidth the source width
     * @param channels the number of channels
     * @return the resized pixels
     */
    private float[] resizeArea(float[] src, int srcHeight, int srcWidth, int channels) {
        float[] out = new float[screenHeight * screenWidth * channels];
        double scaleY = (double) srcHeight / screenHeight;
        double scaleX = (double) srcWidth / screenWidth;
        for (int ty = 0; ty < screenHeight; ty++) {
            int y0 = (int) Math.floor(ty * scaleY);
            int y1 = (int) Math.ceil((ty + 1) * scaleY);
            if (y1 <= y0) {
                y1 = y0 + 1;
            }
            if (y1 > srcHeight) {
                y1 = srcHeight;
            }
            for (int tx = 0; tx < screenWidth; tx++) {
                int x0 = (int) Math.floor(tx * scaleX);
                int x1 = (int) Math.ceil((tx + 1) * scaleX);
                if (x1 <= x0) {
                    x1 = x0 + 1;
                }
                if (x1 > srcWidth) {
                    x1 = srcWidth;
                }
                int count = (y1 - y0) * (x1 - x0);
                for (int c = 0; c < channels; c++) {
                    double sum = 0;
                    for (int y = y0; y < y1; y++) {
                        int rowBase = (y * srcWidth) * channels + c;
                        for (int x = x0; x < x1; x++) {
                            sum += src[rowBase + x * channels];
                        }
                    }
                    out[((ty * screenWidth) + tx) * channels + c] = (float) (sum / count);
                }
            }
        }
        return out;
    }

    /**
     * The ALE interface of the wrapped environment.
     *
     * <p>★ Python parity ★ — upstream exposes {@code self.ale} as a class
     * property to avoid a serialisation error.</p>
     *
     * @return the screen source
     */
    public ScreenSource getAle() {
        return screenSource;
    }

    /**
     * The ALE interface of the wrapped environment.
     *
     * <p>★ Python parity ★ — upstream exposes {@code self.ale} as a class
     * property to avoid a serialisation error.  This alias keeps the
     * Python-visible name available.</p>
     *
     * @return the screen source
     */
    public ScreenSource ale() {
        return screenSource;
    }

    /**
     * The maximum number of no-op actions taken on reset.
     *
     * @return the no-op maximum
     */
    public int getNoopMax() {
        return noopMax;
    }

    /**
     * The number of frames stepped per agent action.
     *
     * @return the frame skip
     */
    public int getFrameSkip() {
        return frameSkip;
    }

    /**
     * The target screen size.
     *
     * @return the {@code {width, height}} pair
     */
    public int[] getScreenSize() {
        return new int[]{screenWidth, screenHeight};
    }

    /**
     * Whether a lost life terminates the episode.
     *
     * @return {@code true} when a lost life terminates
     */
    public boolean isTerminalOnLifeLoss() {
        return terminalOnLifeLoss;
    }

    /**
     * Whether the observation is grayscale.
     *
     * @return {@code true} for grayscale
     */
    public boolean isGrayscaleObs() {
        return grayscaleObs;
    }

    /**
     * Whether a channel axis is added to the grayscale observation.
     *
     * @return {@code true} when the channel axis is added
     */
    public boolean isGrayscaleNewaxis() {
        return grayscaleNewaxis;
    }

    /**
     * Whether the observation is scaled to {@code [0, 1)}.
     *
     * @return {@code true} when scaled
     */
    public boolean isScaleObs() {
        return scaleObs;
    }

    /**
     * The number of remaining lives.
     *
     * @return the life count
     */
    public int getLives() {
        return lives;
    }

    /**
     * Whether the game is over.
     *
     * @return {@code true} when the game is over
     */
    public boolean isGameOver() {
        return gameOver;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        switch (name) {
            case "noop_max":
                return noopMax;
            case "frame_skip":
                return frameSkip;
            case "screen_size":
                return getScreenSize();
            case "terminal_on_life_loss":
                return terminalOnLifeLoss;
            case "grayscale_obs":
                return grayscaleObs;
            case "grayscale_newaxis":
                return grayscaleNewaxis;
            case "scale_obs":
                return scaleObs;
            case "lives":
                return lives;
            case "game_over":
                return gameOver;
            default:
                return super.localWrapperAttr(name);
        }
    }
}
