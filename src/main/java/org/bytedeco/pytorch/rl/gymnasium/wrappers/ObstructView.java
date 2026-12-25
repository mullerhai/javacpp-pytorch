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

/**
 * Randomly obstructs rendering with white noise patches.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/rendering.py}
 * {@code class ObstructView}:</p>
 *
 * <pre>{@code
 * class ObstructView(gym.Wrapper, gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, obstructed_pixels_ratio, obstruction_width, is_noise_grayscale=False):
 *         if not 0 <= obstructed_pixels_ratio < 1:
 *             raise ValueError(...)
 *         if obstruction_width < 1:
 *             raise ValueError(...)
 *         gym.utils.RecordConstructorArgs.__init__(self, ...)
 *         gym.Wrapper.__init__(self, env)
 *         self.obstruction_centers_ratio = obstructed_pixels_ratio / obstruction_width**2
 *         self.obstruction_width = obstruction_width
 *         self.is_noise_grayscale = is_noise_grayscale
 *
 *     def render(self) -> RenderFrame:
 *         render_out = cast(np.ndarray, super().render())
 *
 *         render_shape = render_out.shape
 *         n_pixels = render_shape[0] * render_shape[1]
 *         n_obstructions = int(n_pixels * self.obstruction_centers_ratio)
 *         centers = self.np_random.integers(0, n_pixels, n_obstructions)
 *         centers = np.unravel_index(centers, (render_shape[0], render_shape[1]))
 *         mask = np.zeros((render_shape[0], render_shape[1]), dtype=bool)
 *         low = self.obstruction_width // 2
 *         high = self.obstruction_width - low
 *         for x, y in zip(*centers, strict=True):
 *             mask[
 *                 max(x - low, 0) : min(x + high, render_shape[0]),
 *                 max(y - low, 0) : min(y + high, render_shape[1]),
 *             ] = True
 *
 *         if self.is_noise_grayscale:
 *             noise = (...)
 *         else:
 *             noise = self.np_random.integers(0, 255, size=render_out.shape, dtype=np.uint8)
 *
 *         return np.where(mask[..., None], noise, render_out)
 * }</pre>
 *
 * <p>★ Note ★ — the number of obstruction patches is
 * {@code int(n_pixels * obstructed_pixels_ratio / obstruction_width²)}, i.e.
 * the ratio is expressed in <i>covered pixels</i>, and the patch centres are
 * drawn uniformly from all pixel indices.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class ObstructView<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** The ratio of obstruction centres to pixels. */
    private final double obstructionCentersRatio;

    /** The width (and height) of the square obstruction patches. */
    private final int obstructionWidth;

    /** Whether the noise is grayscale (and repeated across the 3 channels). */
    private final boolean isNoiseGrayscale;

    /**
     * Create an obstruct-view wrapper.
     *
     * @param env the environment to wrap
     * @param obstructedPixelsRatio the ratio of obstructed pixels, in {@code [0, 1)}
     * @param obstructionWidth the width of the obstruction patches (at least 1)
     * @param isNoiseGrayscale whether the RGB noise is converted to grayscale
     * @throws IllegalArgumentException if the ratio or the width is invalid
     */
    public ObstructView(Env<ObsType, ActType> env, double obstructedPixelsRatio,
                        int obstructionWidth, boolean isNoiseGrayscale) {
        super(env);
        if (obstructedPixelsRatio < 0.0 || obstructedPixelsRatio >= 1.0) {
            throw new IllegalArgumentException(
                    "obstructed_pixels_ratio should be in the interval [0,1). Received "
                            + obstructedPixelsRatio);
        }
        if (obstructionWidth < 1) {
            throw new IllegalArgumentException(
                    "obstruction_width should be larger or equal than 1. Received " + obstructionWidth);
        }
        this.obstructionCentersRatio = obstructedPixelsRatio / ((double) obstructionWidth * obstructionWidth);
        this.obstructionWidth = obstructionWidth;
        this.isNoiseGrayscale = isNoiseGrayscale;
        recordConstructorArgs("obstructed_pixels_ratio", obstructedPixelsRatio,
                "obstruction_width", obstructionWidth, "is_noise_grayscale", isNoiseGrayscale);
    }

    /**
     * Create an obstruct-view wrapper with colour noise.
     *
     * @param env the environment to wrap
     * @param obstructedPixelsRatio the ratio of obstructed pixels
     * @param obstructionWidth the width of the obstruction patches
     */
    public ObstructView(Env<ObsType, ActType> env, double obstructedPixelsRatio, int obstructionWidth) {
        this(env, obstructedPixelsRatio, obstructionWidth, false);
    }

    @Override
    public Object render() {
        Object rendered = env.render();
        if (!(rendered instanceof byte[])) {
            return rendered;
        }
        byte[] frame = (byte[]) rendered;
        int[] dims = inferDimensions(frame.length);
        int height = dims[0];
        int width = dims[1];
        int nPixels = height * width;

        int nObstructions = (int) (nPixels * obstructionCentersRatio);
        boolean[] mask = new boolean[nPixels];

        int low = obstructionWidth / 2;
        int high = obstructionWidth - low;
        for (int i = 0; i < nObstructions; i++) {
            // ★ Python parity — the centre is a flat pixel index that is then
            // unravelled into (row, column).
            int center = getNpRandom().nextInt(Math.max(1, nPixels));
            int x = center / width;
            int y = center % width;
            for (int r = Math.max(x - low, 0); r < Math.min(x + high, height); r++) {
                for (int c = Math.max(y - low, 0); c < Math.min(y + high, width); c++) {
                    mask[r * width + c] = true;
                }
            }
        }

        byte[] out = new byte[frame.length];
        for (int i = 0; i < nPixels; i++) {
            int base = i * 3;
            if (mask[i]) {
                if (isNoiseGrayscale) {
                    int r = getNpRandom().nextInt(255);
                    int g = (int) (255 * 0.5870);
                    int b = (int) (255 * 0.1140);
                    int sum = (r + g + b) & 0xFF;
                    out[base] = (byte) sum;
                    out[base + 1] = (byte) sum;
                    out[base + 2] = (byte) sum;
                } else {
                    out[base] = (byte) getNpRandom().nextInt(255);
                    out[base + 1] = (byte) getNpRandom().nextInt(255);
                    out[base + 2] = (byte) getNpRandom().nextInt(255);
                }
            } else {
                out[base] = frame[base];
                out[base + 1] = frame[base + 1];
                out[base + 2] = frame[base + 2];
            }
        }
        return out;
    }

    /**
     * Infer the frame dimensions from the flat RGB array length.
     *
     * <p>★ Python parity ★ — upstream reads the size off the rendered
     * array's {@code shape}; the Java port flattens the frame, so the
     * authoritative size comes from {@link Env#getRenderFrameSize()}.</p>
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
     * The ratio of obstruction centres to pixels.
     *
     * @return the centres ratio
     */
    public double getObstructionCentersRatio() {
        return obstructionCentersRatio;
    }

    /**
     * The width of the obstruction patches.
     *
     * @return the obstruction width
     */
    public int getObstructionWidth() {
        return obstructionWidth;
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
            case "obstruction_centers_ratio":
                return obstructionCentersRatio;
            case "obstruction_width":
                return obstructionWidth;
            case "is_noise_grayscale":
                return isNoiseGrayscale;
            default:
                return super.localWrapperAttr(name);
        }
    }
}
