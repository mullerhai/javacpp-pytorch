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
package org.bytedeco.pytorch.rl.gymnasium.render;

import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;

/**
 * Resolves the {@code (height, width)} of a rendered RGB frame.
 *
 * <p>★ Python parity ★ — upstream's {@code rgb_array} render mode returns
 * an {@code np.uint8} array of shape {@code (H, W, 3)}, so every consumer
 * can read the frame size straight off the array's {@code shape}:</p>
 *
 * <pre>{@code
 *   rendered = self.env.render()
 *   video_size = (rendered.shape[1], rendered.shape[0])
 * }</pre>
 *
 * <p>The Java port flattens the frame into a {@code byte[]} of
 * {@code H * W * 3} bytes, so the shape has to be recovered separately.
 * Guessing it from the byte count alone is ambiguous whenever
 * {@code H * W} is not a perfect square — for a 600x400 CartPole frame the
 * square-root heuristic yields 489x490 instead of 600x400.</p>
 *
 * <p>This resolver therefore tries, in order:</p>
 * <ol>
 *   <li>{@link Env#getRenderFrameSize()} — the authoritative source;</li>
 *   <li>the {@code "screen_width"} / {@code "screen_height"} metadata keys;</li>
 *   <li>the ambiguous square-root heuristic as a last resort.</li>
 * </ol>
 */
public final class FrameShape {

    private FrameShape() {}

    /**
     * Resolve the frame size.
     *
     * @param env      the environment that produced the frame (may be null)
     * @param metadata the environment metadata (may be null)
     * @param frame    the flat RGB frame (may be null)
     * @return the {@code {height, width}} pair
     */
    public static int[] resolve(Env<?, ?> env, Map<String, Object> metadata, byte[] frame) {
        int pixels = frame == null ? 0 : frame.length / 3;

        if (env != null) {
            int[] declared = env.getRenderFrameSize();
            if (declared != null && declared.length == 2 && declared[0] > 0 && declared[1] > 0) {
                return new int[]{declared[1], declared[0]};
            }
        }

        if (metadata != null) {
            Object w = metadata.get("screen_width");
            Object h = metadata.get("screen_height");
            if (w instanceof Number && h instanceof Number) {
                return new int[]{((Number) h).intValue(), ((Number) w).intValue()};
            }
        }

        int side = (int) Math.round(Math.sqrt(pixels));
        if (side <= 0) {
            side = 1;
        }
        return new int[]{side, Math.max(1, pixels / side)};
    }

    /**
     * Resolve the frame size from the frame alone.
     *
     * @param frame the flat RGB frame
     * @return the {@code {height, width}} pair
     */
    public static int[] resolve(byte[] frame) {
        return resolve(null, null, frame);
    }
}
