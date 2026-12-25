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

import org.bytedeco.pytorch.rl.pygame.color.Color;
import org.bytedeco.pytorch.rl.pygame.display.Display;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Base class for the Java ports of Gymnasium's Pygame renderers.
 *
 * <p>★ V5 (Python parity) ★ — Python Gymnasium's renderers all follow the
 * same shape:</p>
 *
 * <pre>{@code
 *   def render(self):
 *       if self.render_mode is None: warn; return
 *       if self.screen is None:
 *           pygame.display.init()
 *           if self.render_mode == "human":
 *               self.screen = pygame.display.set_mode((W, H))
 *           else:  # rgb_array
 *               self.screen = pygame.Surface((W, H))
 *       if self.clock is None:
 *           self.clock = pygame.time.Clock()
 *       ...
 *       if self.render_mode == "human":
 *           pygame.event.pump()
 *           pygame.display.update()
 *       else:  # rgb_array
 *           return np.transpose(
 *               np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2))
 * }</pre>
 *
 * <p>The Java port keeps the identical structure so that the rendered frame
 * is pixel-comparable with Python's {@code rgb_array} output.</p>
 */
public abstract class GymRenderer {

    /** The render mode: {@code null}, {@code "human"} or {@code "rgb_array"}. */
    protected final String renderMode;

    /** The window / off-screen surface, created lazily. */
    protected Surface screen;

    /** The frame clock, created lazily. */
    protected org.bytedeco.pytorch.rl.pygame.time.Clock clock;

    /**
     * Create a renderer.
     *
     * @param renderMode {@code "human"}, {@code "rgb_array"} or null
     */
    protected GymRenderer(String renderMode) {
        this.renderMode = renderMode;
    }

    /** @return the width of the rendered frame in pixels */
    public abstract int getScreenWidth();

    /** @return the height of the rendered frame in pixels */
    public abstract int getScreenHeight();

    /** @return the target frame rate, as in Python's {@code metadata} */
    public abstract int getRenderFps();

    /**
     * Draw the current environment state onto {@link #screen}.
     *
     * <p>Subclasses override this; it must <b>not</b> present the frame.</p>
     */
    protected abstract void drawFrame();

    /**
     * Render one frame.
     *
     * @return for {@code "rgb_array"} the rendered surface; for
     *         {@code "human"} {@code null}
     */
    public Surface render() {
        if (renderMode == null) {
            return null;
        }
        if (screen == null) {
            Display.init();
            if ("human".equals(renderMode)) {
                screen = Display.set_mode(getScreenWidth(), getScreenHeight());
            } else {
                // Python: `self.screen = pygame.Surface((W, H))`
                screen = new Surface(getScreenWidth(), getScreenHeight());
            }
        }
        if (clock == null) {
            clock = new org.bytedeco.pytorch.rl.pygame.time.Clock();
        }

        drawFrame();

        if ("human".equals(renderMode)) {
            Display.flip();
            clock.tick(getRenderFps());
            return null;
        }
        return screen;
    }

    /** Release the renderer resources. */
    public void close() {
        screen = null;
        clock = null;
    }

    // ── drawing helpers shared by the ported renderers ────────────────────

    /** Python's {@code (255, 255, 255)} — the usual background. */
    protected static Color white() {
        return new Color(255, 255, 255);
    }

    /** Python's {@code (0, 0, 0)} — the usual outline. */
    protected static Color black() {
        return new Color(0, 0, 0);
    }

    /**
     * Convert a surface into the RGB row-major array that Python's
     * {@code pygame.surfarray.pixels3d} produces (shape {@code (W, H, 3)}).
     *
     * <p>★ Note the axis order: Python's {@code pixels3d} returns
     * {@code (width, height, 3)} and Gymnasium transposes it to
     * {@code (height, width, 3)}.  This helper returns the already
     * transposed, row-major RGB byte array.</p>
     *
     * @param surf the surface
     * @return {@code height * width * 3} bytes, row-major, RGB
     */
    public static byte[] surfaceToRgbArray(Surface surf) {
        int w = surf.width;
        int h = surf.height;
        byte[] out = new byte[w * h * 3];
        int[] px = surf.pixels;
        int o = 0;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int argb = px[y * surf.stride + x];
                out[o++] = (byte) ((argb >> 16) & 0xFF);
                out[o++] = (byte) ((argb >> 8) & 0xFF);
                out[o++] = (byte) (argb & 0xFF);
            }
        }
        return out;
    }
}
