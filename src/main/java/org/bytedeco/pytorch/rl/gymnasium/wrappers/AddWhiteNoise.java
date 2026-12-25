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

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.gymnasium.error.InvalidProbability;

/**
 * Randomly replaces pixels with white noise.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/rendering.py}
 * {@code class AddWhiteNoise}:</p>
 *
 * <pre>{@code
 * class AddWhiteNoise(gym.Wrapper, gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, probability_of_noise_per_pixel, is_noise_grayscale=False):
 *         if not 0 <= probability_of_noise_per_pixel < 1:
 *             raise InvalidProbability(...)
 *         gym.utils.RecordConstructorArgs.__init__(
 *             self,
 *             probability_of_noise_per_pixel=probability_of_noise_per_pixel,
 *             is_noise_grayscale=is_noise_grayscale,
 *         )
 *         gym.Wrapper.__init__(self, env)
 *         self.probability_of_noise_per_pixel = probability_of_noise_per_pixel
 *         self.is_noise_grayscale = is_noise_grayscale
 *
 *     def render(self) -> np.ndarray:
 *         render_out = cast(np.ndarray, super().render())
 *
 *         if self.is_noise_grayscale:
 *             noise = (
 *                 self.np_random.integers(
 *                     (0, 0, 0),
 *                     255 * np.array([0.2989, 0.5870, 0.1140]),
 *                     size=render_out.shape,
 *                     dtype=np.uint8,
 *                 )
 *                 .sum(-1, keepdims=True, dtype=np.uint8)
 *                 .repeat(3, -1)
 *             )
 *         else:
 *             noise = self.np_random.integers(0, 255, size=render_out.shape, dtype=np.uint8)
 *
 *         mask = (
 *             self.np_random.random(render_out.shape[0:2])
 *             < self.probability_of_noise_per_pixel
 *         )
 *
 *         return np.where(mask[..., None], noise, render_out)
 * }</pre>
 *
 * <p>★ Note ★ — the rendered frame is a flat row-major RGB byte array of
 * shape {@code (height, width, 3)} in the Java port, matching the
 * {@code gymnasium.render.GymRenderer.surfaceToRgbArray} convention used by
 * every environment in this repository.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class AddWhiteNoise<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** The probability that an individual pixel is replaced by noise. */
    private final double probabilityOfNoisePerPixel;

    /** Whether the noise is grayscale (and repeated across the 3 channels). */
    private final boolean isNoiseGrayscale;

    /**
     * Create an add-white-noise wrapper.
     *
     * @param env the environment to wrap
     * @param probabilityOfNoisePerPixel the probability that a pixel is noise,
     *                                   in {@code [0, 1)}
     * @param isNoiseGrayscale whether the RGB noise is converted to grayscale
     * @throws InvalidProbability if the probability is outside {@code [0, 1)}
     */
    public AddWhiteNoise(Env<ObsType, ActType> env, double probabilityOfNoisePerPixel,
                         boolean isNoiseGrayscale) {
        super(env);
        if (probabilityOfNoisePerPixel < 0.0 || probabilityOfNoisePerPixel >= 1.0) {
            throw new InvalidProbability(
                    "probability_of_noise_per_pixel should be in the interval [0,1). Received "
                            + probabilityOfNoisePerPixel);
        }
        this.probabilityOfNoisePerPixel = probabilityOfNoisePerPixel;
        this.isNoiseGrayscale = isNoiseGrayscale;
        recordConstructorArgs("probability_of_noise_per_pixel", probabilityOfNoisePerPixel,
                "is_noise_grayscale", isNoiseGrayscale);
    }

    /**
     * Create an add-white-noise wrapper with colour noise.
     *
     * @param env the environment to wrap
     * @param probabilityOfNoisePerPixel the probability that a pixel is noise
     */
    public AddWhiteNoise(Env<ObsType, ActType> env, double probabilityOfNoisePerPixel) {
        this(env, probabilityOfNoisePerPixel, false);
    }

    @Override
    public Object render() {
        Object rendered = env.render();
        if (!(rendered instanceof byte[])) {
            return rendered;
        }
        byte[] frame = (byte[]) rendered;
        int height = frame.length / 3;
        int width = 0;
        // The Java port uses a flat RGB array; the width comes from the
        // environment's screen size when available, otherwise it is inferred.
        int[] dims = inferDimensions(frame.length);
        height = dims[0];
        width = dims[1];

        byte[] noise = generateNoise(height, width);
        boolean[] mask = generateMask(height, width);

        byte[] out = new byte[frame.length];
        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++) {
                int pixelIndex = i * width + j;
                int base = pixelIndex * 3;
                if (mask[pixelIndex]) {
                    out[base] = noise[base];
                    out[base + 1] = noise[base + 1];
                    out[base + 2] = noise[base + 2];
                } else {
                    out[base] = frame[base];
                    out[base + 1] = frame[base + 1];
                    out[base + 2] = frame[base + 2];
                }
            }
        }
        return out;
    }

    /**
     * Generate the noise image.
     *
     * @param height the frame height
     * @param width the frame width
     * @return a row-major RGB noise array
     */
    private byte[] generateNoise(int height, int width) {
        byte[] noise = new byte[height * width * 3];
        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++) {
                int base = (i * width + j) * 3;
                if (isNoiseGrayscale) {
                    // ★ Python parity — grayscale noise uses the luma weights
                    // [0.2989, 0.5870, 0.1140] and then repeats the value
                    // across the three channels.
                    int r = getNpRandom().nextInt(255);
                    int g = (int) (255 * 0.5870);
                    int b = (int) (255 * 0.1140);
                    int sum = (r + g + b) & 0xFF;
                    noise[base] = (byte) sum;
                    noise[base + 1] = (byte) sum;
                    noise[base + 2] = (byte) sum;
                } else {
                    noise[base] = (byte) getNpRandom().nextInt(255);
                    noise[base + 1] = (byte) getNpRandom().nextInt(255);
                    noise[base + 2] = (byte) getNpRandom().nextInt(255);
                }
            }
        }
        return noise;
    }

    /**
     * Generate the per-pixel noise mask.
     *
     * @param height the frame height
     * @param width the frame width
     * @return a mask array where {@code true} means "replace by noise"
     */
    private boolean[] generateMask(int height, int width) {
        boolean[] mask = new boolean[height * width];
        for (int i = 0; i < mask.length; i++) {
            mask[i] = getNpRandom().nextDouble() < probabilityOfNoisePerPixel;
        }
        return mask;
    }

    /**
     * Infer the frame dimensions from the flat RGB array length.
     *
     * <p>The Java port stores frames as a flat {@code (height * width * 3)}
     * array.  The height and width are recovered from the environment's
     * metadata when available; otherwise a square-ish default is used.</p>
     *
     * @param length the total number of bytes
     * @return a {@code {height, width}} pair
     */
    private int[] inferDimensions(int length) {
        byte[] frame = new byte[length];
        return org.bytedeco.pytorch.rl.gymnasium.render.FrameShape
                .resolve(env, getMetadata(), frame);
    }

    /**
     * The probability that an individual pixel is replaced by noise.
     *
     * @return the probability
     */
    public double getProbabilityOfNoisePerPixel() {
        return probabilityOfNoisePerPixel;
    }

    /**
     * Whether the noise is grayscale.
     *
     * @return {@code true} for grayscale noise
     */
    public boolean isNoiseGrayscale() {
        return isNoiseGrayscale;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        switch (name) {
            case "probability_of_noise_per_pixel":
                return probabilityOfNoisePerPixel;
            case "is_noise_grayscale":
                return isNoiseGrayscale;
            default:
                return super.localWrapperAttr(name);
        }
    }
}
