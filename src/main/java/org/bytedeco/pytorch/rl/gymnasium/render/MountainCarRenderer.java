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
import org.bytedeco.pytorch.rl.pygame.draw.Draw;
import org.bytedeco.pytorch.rl.pygame.gfxdraw.GfxDraw;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;
import org.bytedeco.pytorch.rl.pygame.transform.Transform;

/**
 * MountainCar Pygame renderer — a 1:1 port of
 * {@code gymnasium/envs/classic_control/mountain_car.py}'s {@code render()}.
 *
 * <p>★ The mountain profile, the car rotation
 * ({@code rotate_rad(cos(3 * pos))} — note the <i>cosine</i> of the
 * position, not the position itself), the goal flag and the vertical flip
 * are all taken verbatim from Python.</p>
 */
public class MountainCarRenderer extends GymRenderer {

    private static final int SCREEN_WIDTH = 600;
    private static final int SCREEN_HEIGHT = 400;
    private static final double MIN_POSITION = -1.2;
    private static final double MAX_POSITION = 0.6;

    /**
     * The x position of the goal flag.
     *
     * <p>★ Python parity ★ — the discrete {@code mountain_car.py} uses
     * {@code 0.5} while {@code continuous_mountain_car.py} uses {@code 0.45}
     * ("was 0.5 in gymnasium, 0.45 in Arnaud de Broissia's version"), so
     * the flag sits in a slightly different place.</p>
     */
    protected static final double GOAL_POSITION = 0.5;

    /**
     * The x position of the goal flag.
     *
     * <p>Subclasses override this when their Python environment uses a
     * different goal (e.g. {@code ContinuousMountainCarRenderer}).</p>
     *
     * @return the goal position
     */
    protected double getGoalPosition() {
        return GOAL_POSITION;
    }

    /** The current state {@code [position, velocity]}. */
    private double[] state;

    /**
     * Create the renderer.
     *
     * @param renderMode {@code "human"}, {@code "rgb_array"} or null
     */
    public MountainCarRenderer(String renderMode) {
        super(renderMode);
    }

    /**
     * Set the state to draw.
     *
     * @param state {@code [position, velocity]}
     */
    public void setState(double[] state) {
        this.state = state;
    }

    @Override
    public int getScreenWidth() {
        return SCREEN_WIDTH;
    }

    @Override
    public int getScreenHeight() {
        return SCREEN_HEIGHT;
    }

    @Override
    public int getRenderFps() {
        return 30;
    }

    /** Python's {@code _height()}: {@code sin(3 * xs) * 0.45 + 0.55}. */
    private static double height(double xs) {
        return Math.sin(3 * xs) * 0.45 + 0.55;
    }

    @Override
    protected void drawFrame() {
        if (state == null) {
            return;
        }

        Surface surf = new Surface(SCREEN_WIDTH, SCREEN_HEIGHT);
        surf.fill(white());

        double worldWidth = MAX_POSITION - MIN_POSITION;
        double scale = SCREEN_WIDTH / worldWidth;
        int carwidth = 40;
        int carheight = 20;

        double pos = state[0];

        // Python: `xs = np.linspace(min_position, max_position, 100)`
        //         `ys = self._height(xs)`
        //         `pygame.draw.aalines(self.surf, points=xys, closed=False, color=(0,0,0))`
        //
        // ★ The points are **floats** — Pygame's {@code aalines} handles
        // fractional coordinates with its own antialiasing.
        int n = 100;
        double[] lineXs = new double[n];
        double[] lineYs = new double[n];
        for (int i = 0; i < n; i++) {
            double xs = MIN_POSITION + (MAX_POSITION - MIN_POSITION) * i / (n - 1.0);
            lineXs[i] = (xs - MIN_POSITION) * scale;
            lineYs[i] = height(xs) * scale;
        }
        Draw.aalines(surf, black(), false, lineXs, lineYs);

        int clearance = 10;

        double l = -carwidth / 2.0, r = carwidth / 2.0;
        double t = carheight, b = 0;
        double[][] carCoords = {{l, b}, {l, t}, {r, t}, {r, b}};
        double[] xs = new double[4];
        double[] ys = new double[4];
        for (int i = 0; i < 4; i++) {
            // Python: `pygame.math.Vector2(c).rotate_rad(math.cos(3 * pos))`
            double cx = carCoords[i][0];
            double cy = carCoords[i][1];
            double a = Math.cos(3 * pos);
            double rx = cx * Math.cos(a) - cy * Math.sin(a);
            double ry = cx * Math.sin(a) + cy * Math.cos(a);
            xs[i] = rx + (pos - MIN_POSITION) * scale;
            ys[i] = ry + clearance + height(pos) * scale;
        }
        GfxDraw.aapolygon(surf, black(), toInt(xs), toInt(ys));
        GfxDraw.filledPolygon(surf, black(), toInt(xs), toInt(ys));

        // The wheels.
        double[][] wheels = {{carwidth / 4.0, 0}, {-carwidth / 4.0, 0}};
        Color wheelColor = new Color(128, 128, 128);
        for (double[] w : wheels) {
            double a = Math.cos(3 * pos);
            double rx = w[0] * Math.cos(a) - w[1] * Math.sin(a);
            double ry = w[0] * Math.sin(a) + w[1] * Math.cos(a);
            int wx = (int) (rx + (pos - MIN_POSITION) * scale);
            int wy = (int) (ry + clearance + height(pos) * scale);
            GfxDraw.aacircle(surf, wheelColor, wx, wy, (int) (carheight / 2.5));
            GfxDraw.filledCircle(surf, wheelColor, wx, wy, (int) (carheight / 2.5));
        }

        // The goal flag.
        double goalPosition = getGoalPosition();
        int flagx = (int) ((goalPosition - MIN_POSITION) * scale);
        int flagy1 = (int) (height(goalPosition) * scale);
        int flagy2 = flagy1 + 50;
        // Python: `gfxdraw.vline(self.surf, flagx, flagy1, flagy2, (0, 0, 0))`
        GfxDraw.vline(surf, black(), flagx, flagy1, flagy2);
        Color flagColor = new Color(204, 204, 0);
        GfxDraw.aapolygon(surf, flagColor,
                new int[]{flagx, flagx, flagx + 25},
                new int[]{flagy2, flagy2 - 10, flagy2 - 5});
        GfxDraw.filledPolygon(surf, flagColor,
                new int[]{flagx, flagx, flagx + 25},
                new int[]{flagy2, flagy2 - 10, flagy2 - 5});

        // Python: `self.surf = pygame.transform.flip(self.surf, False, True)`
        Surface flipped = Transform.flip(surf, false, true);
        screen.blit(flipped, 0, 0);
    }

    /** Convert a double array to an int array. */
    private static int[] toInt(double[] a) {
        int[] out = new int[a.length];
        for (int i = 0; i < a.length; i++) out[i] = (int) a[i];
        return out;
    }
}
