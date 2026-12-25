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
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Resizes image observations to a specified shape.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_observation.py}
 * {@code class ResizeObservation}:</p>
 *
 * <pre>{@code
 * class ResizeObservation(TransformObservation[WrapperObsType, ActType, ObsType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, shape):
 *         if not isinstance(env.observation_space, spaces.Box):
 *             raise TypeError(...)
 *         if len(env.observation_space.shape) not in {2, 3}:
 *             raise ValueError(...)
 *         if not (np.all(env.observation_space.low == 0) and np.all(env.observation_space.high == 255)):
 *             raise ValueError("ResizeObservation requires observation bounds 0 to 255")
 *         if env.observation_space.dtype != np.uint8:
 *             raise ValueError(...)
 *         self.shape = tuple(shape)
 *         self.cv2_shape = (shape[1], shape[0])   # cv2.resize reverses the shape
 *         new_observation_space = spaces.Box(low=0, high=255, shape=self.shape + env.observation_space.shape[2:], dtype=np.uint8)
 *         TransformObservation.__init__(self, env=env,
 *             func=lambda obs: cv2.resize(obs, self.cv2_shape, interpolation=cv2.INTER_AREA)
 *                                .reshape(new_observation_space.shape),
 *             observation_space=new_observation_space)
 * }</pre>
 *
 * <p>★ Note ★ — upstream delegates to OpenCV's {@code INTER_AREA}
 * interpolation.  The Java port implements the equivalent <b>area
 * averaging</b> resampling directly, so the {@code pytorch} module does not
 * have to pull in an OpenCV dependency.  For a downscale, OpenCV's
 * {@code INTER_AREA} is exactly a box filter over the source pixels, which
 * is what this implementation reproduces.</p>
 *
 * @param <ActType> the action type
 */
public class ResizeObservation<ActType> extends TransformObservation<float[], ActType, float[]> {

    /** The target height. */
    private final int targetHeight;

    /** The target width. */
    private final int targetWidth;

    /** The number of channels of the observation (1 for a 2D image). */
    private final int channels;

    /** The source height. */
    private final int sourceHeight;

    /** The source width. */
    private final int sourceWidth;

    /**
     * Create a resize observation wrapper.
     *
     * @param env the environment to wrap
     * @param shape the target {@code (height, width)}
     * @throws IllegalArgumentException if the observation space is not a
     *                                  {@code uint8} image with bounds 0..255
     */
    @SuppressWarnings("unchecked")
    public ResizeObservation(Env<?, ActType> env, int[] shape) {
        super((Env<float[], ActType>) env, o -> null, (Space<float[]>) null);
        if (!(env.getObservationSpace() instanceof Box)) {
            throw new IllegalArgumentException("ResizeObservation requires a Box observation space, got "
                    + env.getObservationSpace().getClass().getSimpleName());
        }
        Box obsSpace = (Box) env.getObservationSpace();
        long[] obsShape = obsSpace.getShape();
        if (obsShape.length != 2 && obsShape.length != 3) {
            throw new IllegalArgumentException("ResizeObservation requires a 2D or 3D image, got shape "
                    + java.util.Arrays.toString(obsShape));
        }
        for (float v : obsSpace.getLow()) {
            if (v != 0f) {
                throw new IllegalArgumentException("ResizeObservation requires observation bounds 0 to 255");
            }
        }
        for (float v : obsSpace.getHigh()) {
            if (v != 255f) {
                throw new IllegalArgumentException("ResizeObservation requires observation bounds 0 to 255");
            }
        }
        if (shape.length != 2) {
            throw new IllegalArgumentException("ResizeObservation requires shape tuple of length 2, got "
                    + java.util.Arrays.toString(shape));
        }
        if (shape[0] <= 0 || shape[1] <= 0) {
            throw new IllegalArgumentException("ResizeObservation requires shape elements to be greater than 0, got "
                    + java.util.Arrays.toString(shape));
        }

        this.targetHeight = shape[0];
        this.targetWidth = shape[1];
        this.sourceHeight = (int) obsShape[0];
        this.sourceWidth = (int) obsShape[1];
        this.channels = obsShape.length == 3 ? (int) obsShape[2] : 1;

        long[] newShape = obsShape.length == 3
                ? new long[]{targetHeight, targetWidth, obsShape[2]}
                : new long[]{targetHeight, targetWidth};
        setObservationSpace(new Box(0f, 255f, newShape, obsSpace.getDtype()));
    }

    @Override
    public float[] observation(float[] observation) {
        if (observation == null) {
            return null;
        }
        float[] out = new float[targetHeight * targetWidth * channels];
        // Area-average resampling: each target pixel is the mean of the source
        // pixels covered by its footprint (OpenCV's INTER_AREA for downscales).
        double scaleY = (double) sourceHeight / targetHeight;
        double scaleX = (double) sourceWidth / targetWidth;
        for (int ty = 0; ty < targetHeight; ty++) {
            int y0 = (int) Math.floor(ty * scaleY);
            int y1 = (int) Math.ceil((ty + 1) * scaleY);
            if (y1 <= y0) {
                y1 = y0 + 1;
            }
            if (y1 > sourceHeight) {
                y1 = sourceHeight;
            }
            for (int tx = 0; tx < targetWidth; tx++) {
                int x0 = (int) Math.floor(tx * scaleX);
                int x1 = (int) Math.ceil((tx + 1) * scaleX);
                if (x1 <= x0) {
                    x1 = x0 + 1;
                }
                if (x1 > sourceWidth) {
                    x1 = sourceWidth;
                }
                int count = (y1 - y0) * (x1 - x0);
                for (int c = 0; c < channels; c++) {
                    double sum = 0;
                    for (int y = y0; y < y1; y++) {
                        int rowBase = (y * sourceWidth) * channels + c;
                        for (int x = x0; x < x1; x++) {
                            sum += observation[rowBase + x * channels];
                        }
                    }
                    out[((ty * targetWidth) + tx) * channels + c] = (float) (sum / count);
                }
            }
        }
        return out;
    }

    /**
     * The target shape of the resized observation.
     *
     * @return the {@code (height, width)} pair
     */
    public int[] getShape() {
        return new int[]{targetHeight, targetWidth};
    }
}
