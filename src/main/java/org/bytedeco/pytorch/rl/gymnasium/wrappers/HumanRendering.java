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

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.pygame.display.Display;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Allows human-like rendering for environments that support {@code "rgb_array"}
 * rendering.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/rendering.py}
 * {@code class HumanRendering}:</p>
 *
 * <pre>{@code
 * class HumanRendering(gym.Wrapper, gym.utils.RecordConstructorArgs):
 *     ACCEPTED_RENDER_MODES = [
 *         "rgb_array", "rgb_array_list", "depth_array", "depth_array_list",
 *     ]
 *
 *     def __init__(self, env):
 *         gym.utils.RecordConstructorArgs.__init__(self)
 *         gym.Wrapper.__init__(self, env)
 *
 *         self.screen_size = None
 *         self.window = None
 *         self.clock = None
 *
 *         if self.env.render_mode not in self.ACCEPTED_RENDER_MODES:
 *             raise ValueError(...)
 *         if "render_fps" not in self.env.metadata:
 *             raise ValueError(
 *                 "The base environment must specify 'render_fps' to be used with the HumanRendering wrapper"
 *             )
 *
 *         if "human" not in self.metadata["render_modes"]:
 *             self.metadata = deepcopy(self.env.metadata)
 *             self.metadata["render_modes"].append("human")
 *
 *     @property
 *     def render_mode(self):
 *         return "human"
 *
 *     def step(self, action):
 *         result = super().step(action)
 *         self._render_frame()
 *         return result
 *
 *     def reset(self, *, seed=None, options=None):
 *         result = super().reset(seed=seed, options=options)
 *         self._render_frame()
 *         return result
 *
 *     def render(self) -> None:
 *         return None
 *
 *     def _render_frame(self):
 *         assert self.env.render_mode is not None
 *         if self.env.render_mode.endswith("_list"):
 *             last_rgb_array = self.env.render()
 *             last_rgb_array = last_rgb_array[-1]
 *         else:
 *             last_rgb_array = self.env.render()
 *
 *         rgb_array = np.transpose(last_rgb_array, axes=(1, 0, 2))
 *
 *         if self.screen_size is None:
 *             self.screen_size = rgb_array.shape[:2]
 *
 *         if self.window is None:
 *             pygame.display.init()
 *             self.window = pygame.display.set_mode(self.screen_size)
 *
 *         if self.clock is None:
 *             self.clock = pygame.time.Clock()
 *
 *         surf = pygame.surfarray.make_surface(rgb_array)
 *         self.window.blit(surf, (0, 0))
 *         pygame.event.pump()
 *         self.clock.tick(self.metadata["render_fps"])
 *         pygame.display.flip()
 *
 *     def close(self):
 *         if self.window is not None:
 *             pygame.display.quit()
 *             pygame.quit()
 *         super().close()
 * }</pre>
 *
 * <p>★ Java note ★ — the Java port uses the repository's own pure-Java
 * {@code pygame} port ({@code org.bytedeco.pytorch.rl.pygame}) instead of
 * CPython's {@code pygame}, and the flat RGB byte array produced by the
 * environment is written directly into the window surface.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class HumanRendering<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** The render modes this wrapper accepts. */
    public static final List<String> ACCEPTED_RENDER_MODES =
            List.of("rgb_array", "rgb_array_list", "depth_array", "depth_array_list");

    /** The window size, or {@code null} until the first frame is drawn. */
    private int[] screenSize;

    /** The rendering window, or {@code null} until the first frame is drawn. */
    private Surface window;

    /** The frame clock, or {@code null} until the first frame is drawn. */
    private org.bytedeco.pytorch.rl.pygame.time.Clock clock;

    /**
     * Create a human rendering wrapper.
     *
     * @param env the environment to wrap
     * @throws IllegalArgumentException if the inner render mode is not
     *                                  supported, or the metadata lacks
     *                                  {@code "render_fps"}
     */
    public HumanRendering(Env<ObsType, ActType> env) {
        super(env);
        if (env.getRenderMode() == null || !ACCEPTED_RENDER_MODES.contains(env.getRenderMode())) {
            throw new IllegalArgumentException(
                    "Expected env.render_mode to be one of " + ACCEPTED_RENDER_MODES
                            + " but got '" + env.getRenderMode() + "'");
        }
        if (!env.getMetadata().containsKey("render_fps")) {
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

        recordConstructorArgs();
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        StepResult<ObsType> result = env.step(action);
        renderFrame();
        return result;
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        ObsResult<ObsType> result = env.reset(seed, options);
        renderFrame();
        return result;
    }

    @Override
    public Object render() {
        // ★ Python parity — actual rendering happens in step() / reset().
        return null;
    }

    @Override
    public String getRenderMode() {
        return "human";
    }

    /**
     * Fetch the last frame from the base environment and render it to the
     * screen.
     *
     * <p>★ Python parity ★ — direct port of {@code HumanRendering._render_frame}.</p>
     */
    public void renderFrame() {
        Object rendered = env.render();
        byte[] rgbArray = null;
        if (rendered instanceof byte[]) {
            rgbArray = (byte[]) rendered;
        } else if (rendered instanceof List) {
            List<?> list = (List<?>) rendered;
            if (!list.isEmpty()) {
                Object last = list.get(list.size() - 1);
                if (last instanceof byte[]) {
                    rgbArray = (byte[]) last;
                }
            }
        }
        if (rgbArray == null) {
            throw new IllegalStateException(
                    "Expected `env.render()` to return a numpy array, actually returned "
                            + (rendered == null ? "null" : rendered.getClass().getSimpleName()));
        }

        int[] dims = inferDimensions(rgbArray.length);
        int height = dims[0];
        int width = dims[1];

        if (screenSize == null) {
            screenSize = new int[]{height, width};
        }
        if (screenSize[0] != height || screenSize[1] != width) {
            throw new IllegalStateException(
                    "The shape of the rgb array has changed from " + screenSize[0] + "x" + screenSize[1]
                            + " to " + height + "x" + width);
        }

        if (window == null) {
            Display.init();
            window = Display.set_mode(width, height);
        }
        if (clock == null) {
            clock = new org.bytedeco.pytorch.rl.pygame.time.Clock();
        }

        // ★ Python parity — Python transposes to (width, height, 3) and then
        // builds a pygame surface from it; the Java port writes the row-major
        // RGB bytes straight into the window surface.
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int base = (y * width + x) * 3;
                int argb = 0xFF000000
                        | ((rgbArray[base] & 0xFF) << 16)
                        | ((rgbArray[base + 1] & 0xFF) << 8)
                        | (rgbArray[base + 2] & 0xFF);
                window.set_at(x, y, argb);
            }
        }
        Display.flip();
        Object fps = getMetadata().get("render_fps");
        clock.tick(fps instanceof Number ? ((Number) fps).intValue() : 30);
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
                .resolve(env, env.getMetadata(), frame);
    }

    /**
     * The current window size.
     *
     * @return the {@code {height, width}} pair, or {@code null}
     */
    public int[] getScreenSize() {
        return screenSize == null ? null : screenSize.clone();
    }

    @Override
    protected Object localWrapperAttr(String name) {
        switch (name) {
            case "screen_size":
                return screenSize;
            case "window":
                return window;
            case "clock":
                return clock;
            default:
                return super.localWrapperAttr(name);
        }
    }
}
