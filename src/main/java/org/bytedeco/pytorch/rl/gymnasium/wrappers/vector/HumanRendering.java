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

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorStepResult;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorWrapper;
import org.bytedeco.pytorch.rl.pygame.display.Display;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Adds support for human-based rendering for vector-based environments.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/vector/rendering.py}
 * {@code class HumanRendering}:</p>
 *
 * <pre>{@code
 * class HumanRendering(VectorWrapper, gym.utils.RecordConstructorArgs):
 *     ACCEPTED_RENDER_MODES = [
 *         "rgb_array", "rgb_array_list", "depth_array", "depth_array_list",
 *     ]
 *
 *     def __init__(self, env, screen_size=None):
 *         VectorWrapper.__init__(self, env)
 *         gym.utils.RecordConstructorArgs.__init__(self, screen_size=screen_size)
 *
 *         self.screen_size = screen_size
 *         self.scaled_subenv_size, self.num_rows, self.num_cols = None, None, None
 *         self.window = None
 *         self.clock = None
 *
 *         if self.env.render_mode not in self.ACCEPTED_RENDER_MODES:
 *             raise ValueError(...)
 *         if "render_fps" not in self.env.metadata:
 *             raise ValueError(...)
 *
 *         if "human" not in self.metadata["render_modes"]:
 *             self.metadata = deepcopy(self.env.metadata)
 *             self.metadata["render_modes"].append("human")
 *
 *     def _render_frame(self):
 *         subenv_renders = self.env.render()
 *         subenv_renders = np.array(subenv_renders, dtype=np.uint8)
 *         subenv_renders = np.transpose(subenv_renders, axes=(0, 2, 1, 3))
 *         # shape = (num envs, width, height, channels)
 *
 *         if self.screen_size is None:
 *             self.screen_size = subenv_renders.shape[1:3]
 *
 *         if self.scaled_subenv_size is None:
 *             subenv_size = subenv_renders.shape[1:3]
 *             width_ratio = subenv_size[0] / self.screen_size[0]
 *             height_ratio = subenv_size[1] / self.screen_size[1]
 *
 *             num_rows, num_cols = 1, 1
 *             while num_rows * num_cols < self.num_envs:
 *                 row_ratio = num_rows * height_ratio
 *                 col_ratio = num_cols * width_ratio
 *                 if row_ratio == col_ratio:
 *                     num_rows, num_cols = num_rows + 1, num_cols + 1
 *                 elif row_ratio > col_ratio:
 *                     num_cols += 1
 *                 else:
 *                     num_rows += 1
 *
 *             scaling_factor = min(
 *                 self.screen_size[0] / (num_cols * subenv_size[0]),
 *                 self.screen_size[1] / (num_rows * subenv_size[1]),
 *             )
 *
 *             self.num_rows = num_rows
 *             self.num_cols = num_cols
 *             self.scaled_subenv_size = (
 *                 int(subenv_size[0] * scaling_factor),
 *                 int(subenv_size[1] * scaling_factor),
 *             )
 *
 *         merged_rgb_array = np.zeros(self.screen_size + (3,), dtype=np.uint8)
 *         cols, rows = np.meshgrid(np.arange(self.num_cols), np.arange(self.num_rows))
 *
 *         for i, col, row in zip(range(self.num_envs), cols.flatten(), rows.flatten()):
 *             scaled_render = cv2.resize(subenv_renders[i], self.scaled_subenv_size[::-1])
 *             x = col * self.scaled_subenv_size[0]
 *             y = row * self.scaled_subenv_size[1]
 *             merged_rgb_array[
 *                 x : x + self.scaled_subenv_size[0],
 *                 y : y + self.scaled_subenv_size[1],
 *             ] = scaled_render
 *
 *         if self.window is None:
 *             pygame.display.init()
 *             self.window = pygame.display.set_mode(self.screen_size)
 *         ...
 * }</pre>
 *
 * <p>★ Key behaviour ★ — the sub-environment frames are laid out in a grid
 * whose row/column count is chosen so that the grid's aspect ratio is as
 * close as possible to the screen's, and every frame is scaled to fit its
 * cell.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class HumanRendering<ObsType, ActType>
        extends VectorWrapper<ObsType, ActType, ObsType, ActType> {

    /** The render modes this wrapper accepts. */
    public static final List<String> ACCEPTED_RENDER_MODES =
            List.of("rgb_array", "rgb_array_list", "depth_array", "depth_array_list");

    /** The screen size, or {@code null} until the first frame is drawn. */
    private int[] screenSize;

    /** The scaled size of one sub-environment's frame. */
    private int[] scaledSubenvSize;

    /** The number of rows in the grid. */
    private int numRows = -1;

    /** The number of columns in the grid. */
    private int numCols = -1;

    /** The rendering window. */
    private Surface window;

    /** The frame clock. */
    private org.bytedeco.pytorch.rl.pygame.time.Clock clock;

    /**
     * Create a vector human rendering wrapper.
     *
     * @param env the vector environment to wrap
     * @param screenSize the screen size, or {@code null} to use the
     *                   sub-environment's size
     * @throws IllegalArgumentException if the render mode is not supported, or
     *                                  the metadata lacks {@code "render_fps"}
     */
    public HumanRendering(VectorEnv<ObsType, ActType> env, int[] screenSize) {
        super(env);
        this.screenSize = screenSize;

        if (env.getRenderMode() == null || !ACCEPTED_RENDER_MODES.contains(env.getRenderMode())) {
            throw new IllegalArgumentException(
                    "Expected env.render_mode to be one of " + ACCEPTED_RENDER_MODES
                            + " but got '" + env.getRenderMode() + "'");
        }
        if (env.getMetadata() == null || !env.getMetadata().containsKey("render_fps")) {
            throw new IllegalArgumentException(
                    "The base environment must specify 'render_fps' to be used with the HumanRendering wrapper");
        }

        // ★ Python parity — the metadata gains the "human" render mode.
        Map<String, Object> metadata = new LinkedHashMap<>(env.getMetadata());
        Object renderModes = metadata.get("render_modes");
        if (renderModes instanceof List) {
            @SuppressWarnings("unchecked")
            List<Object> modes = (List<Object>) renderModes;
            if (!modes.contains("human")) {
                modes.add("human");
            }
        }
        setMetadata(metadata);
    }

    /**
     * Create a vector human rendering wrapper with an automatic screen size.
     *
     * @param env the vector environment to wrap
     */
    public HumanRendering(VectorEnv<ObsType, ActType> env) {
        this(env, null);
    }

    @Override
    public VectorStepResult<ObsType> step(ActType[] actions) {
        VectorStepResult<ObsType> result = env.step(actions);
        renderFrame();
        return result;
    }

    @Override
    public ObsType[] reset(int seed, Options options) {
        ObsType[] obs = env.reset(seed, options);
        renderFrame();
        return obs;
    }

    @Override
    public String getRenderMode() {
        return "human";
    }

    /**
     * Fetch the frames of the sub-environments and render them to the screen.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code HumanRendering._render_frame}.</p>
     */
    public void renderFrame() {
        Object[] subenvRenders = env.render();
        if (subenvRenders == null) {
            return;
        }
        if (subenvRenders.length != getNumEnvs()) {
            throw new IllegalStateException(
                    "Expected one frame per sub-environment, got " + subenvRenders.length
                            + " for " + getNumEnvs() + " sub-environments");
        }

        // The Java port stores the frames as flat row-major RGB arrays.
        int[][] dims = new int[subenvRenders.length][];
        int[] declared = getRenderFrameSize();
        for (int i = 0; i < subenvRenders.length; i++) {
            if (!(subenvRenders[i] instanceof byte[])) {
                throw new IllegalStateException(
                        "Expected `env.render()` to return a numpy array, actually returned "
                                + subenvRenders[i].getClass().getSimpleName());
            }
            byte[] frame = (byte[]) subenvRenders[i];
            if (declared != null && declared.length == 2 && declared[0] > 0 && declared[1] > 0) {
                dims[i] = new int[]{declared[1], declared[0]};
            } else {
                int pixels = frame.length / 3;
                int width = (int) Math.round(Math.sqrt(pixels));
                int height = Math.max(1, pixels / Math.max(1, width));
                dims[i] = new int[]{height, width};
            }
        }

        int subenvHeight = dims[0][0];
        int subenvWidth = dims[0][1];

        if (screenSize == null) {
            screenSize = new int[]{subenvWidth, subenvHeight};
        }

        if (scaledSubenvSize == null) {
            // ★ Python parity — choose the grid layout whose aspect ratio is
            //   closest to the screen's.
            double widthRatio = (double) subenvWidth / screenSize[0];
            double heightRatio = (double) subenvHeight / screenSize[1];

            int rows = 1;
            int cols = 1;
            while (rows * cols < getNumEnvs()) {
                double rowRatio = rows * heightRatio;
                double colRatio = cols * widthRatio;
                if (rowRatio == colRatio) {
                    rows++;
                    cols++;
                } else if (rowRatio > colRatio) {
                    cols++;
                } else {
                    rows++;
                }
            }

            double scalingFactor = Math.min(
                    screenSize[0] / (double) (cols * subenvWidth),
                    screenSize[1] / (double) (rows * subenvHeight));

            this.numRows = rows;
            this.numCols = cols;
            this.scaledSubenvSize = new int[]{
                    (int) (subenvWidth * scalingFactor),
                    (int) (subenvHeight * scalingFactor)};
            if (this.scaledSubenvSize[0] < 1) {
                this.scaledSubenvSize[0] = 1;
            }
            if (this.scaledSubenvSize[1] < 1) {
                this.scaledSubenvSize[1] = 1;
            }
        }

        // ★ Python parity — merge the scaled frames into one big RGB array.
        byte[] merged = new byte[screenSize[0] * screenSize[1] * 3];
        for (int i = 0; i < subenvRenders.length; i++) {
            byte[] frame = (byte[]) subenvRenders[i];
            byte[] scaled = resizeNearest(frame, dims[i][0], dims[i][1],
                    scaledSubenvSize[1], scaledSubenvSize[0]);
            int col = i % numCols;
            int row = i / numCols;
            int x0 = col * scaledSubenvSize[0];
            int y0 = row * scaledSubenvSize[1];
            for (int y = 0; y < scaledSubenvSize[1]; y++) {
                int dstRow = y0 + y;
                if (dstRow >= screenSize[1]) {
                    break;
                }
                for (int x = 0; x < scaledSubenvSize[0]; x++) {
                    int dstCol = x0 + x;
                    if (dstCol >= screenSize[0]) {
                        break;
                    }
                    int srcBase = (y * scaledSubenvSize[0] + x) * 3;
                    int dstBase = (dstRow * screenSize[0] + dstCol) * 3;
                    merged[dstBase] = scaled[srcBase];
                    merged[dstBase + 1] = scaled[srcBase + 1];
                    merged[dstBase + 2] = scaled[srcBase + 2];
                }
            }
        }

        if (window == null) {
            Display.init();
            window = Display.set_mode(screenSize[0], screenSize[1]);
        }
        if (clock == null) {
            clock = new org.bytedeco.pytorch.rl.pygame.time.Clock();
        }
        for (int y = 0; y < screenSize[1]; y++) {
            for (int x = 0; x < screenSize[0]; x++) {
                int base = (y * screenSize[0] + x) * 3;
                int argb = 0xFF000000
                        | ((merged[base] & 0xFF) << 16)
                        | ((merged[base + 1] & 0xFF) << 8)
                        | (merged[base + 2] & 0xFF);
                window.set_at(x, y, argb);
            }
        }
        Display.flip();
        Object fps = getMetadata().get("render_fps");
        clock.tick(fps instanceof Number ? ((Number) fps).intValue() : 30);
    }

    /**
     * Resize an RGB frame with nearest-neighbour sampling.
     *
     * @param src the source pixels
     * @param srcHeight the source height
     * @param srcWidth the source width
     * @param dstHeight the target height
     * @param dstWidth the target width
     * @return the resized pixels
     */
    private static byte[] resizeNearest(byte[] src, int srcHeight, int srcWidth,
                                        int dstHeight, int dstWidth) {
        byte[] out = new byte[dstHeight * dstWidth * 3];
        for (int y = 0; y < dstHeight; y++) {
            int sy = Math.min(srcHeight - 1, y * srcHeight / dstHeight);
            for (int x = 0; x < dstWidth; x++) {
                int sx = Math.min(srcWidth - 1, x * srcWidth / dstWidth);
                int srcBase = (sy * srcWidth + sx) * 3;
                int dstBase = (y * dstWidth + x) * 3;
                out[dstBase] = src[srcBase];
                out[dstBase + 1] = src[srcBase + 1];
                out[dstBase + 2] = src[srcBase + 2];
            }
        }
        return out;
    }

    @Override
    public void close() {
        if (window != null) {
            Display.quit();
            window = null;
        }
        env.close();
    }

    /**
     * The current screen size.
     *
     * @return the {@code {width, height}} pair, or {@code null}
     */
    public int[] getScreenSize() {
        return screenSize == null ? null : screenSize.clone();
    }

    /**
     * The scaled size of one sub-environment's frame.
     *
     * @return the {@code {width, height}} pair, or {@code null}
     */
    public int[] getScaledSubenvSize() {
        return scaledSubenvSize == null ? null : scaledSubenvSize.clone();
    }

    /**
     * The number of rows in the grid.
     *
     * @return the row count
     */
    public int getNumRows() {
        return numRows;
    }

    /**
     * The number of columns in the grid.
     *
     * @return the column count
     */
    public int getNumCols() {
        return numCols;
    }
}
