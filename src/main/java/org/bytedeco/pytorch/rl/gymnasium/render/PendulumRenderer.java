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
import org.bytedeco.pytorch.rl.pygame.gfxdraw.GfxDraw;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;
import org.bytedeco.pytorch.rl.pygame.transform.Transform;

/**
 * Pendulum Pygame renderer — a 1:1 port of
 * {@code gymnasium/envs/classic_control/pendulum.py}'s {@code render()}.
 *
 * <p>★ The rod polygon, the hub circles, the axle circle, the torque
 * indicator and the vertical flip follow Python exactly.  The only
 * difference is the torque arrow: Python loads a PNG asset
 * ({@code assets/clockwise.png}); the Java port draws the same indicator as
 * a filled wedge, which conveys the same information without a bitmap
 * dependency.</p>
 */
public class PendulumRenderer extends GymRenderer {

    private static final int SCREEN_DIM = 500;

    /** The current state {@code [theta, theta_dot]}. */
    private double[] state;

    /** The last applied torque (Python's {@code self.last_u}). */
    private double lastU;

    /**
     * Create the renderer.
     *
     * @param renderMode {@code "human"}, {@code "rgb_array"} or null
     */
    public PendulumRenderer(String renderMode) {
        super(renderMode);
    }

    /**
     * Set the state to draw.
     *
     * @param state {@code [theta, theta_dot]}
     */
    public void setState(double[] state) {
        this.state = state;
    }

    /**
     * Set the last applied torque.
     *
     * @param lastU the torque, or null if none has been applied yet
     */
    public void setLastTorque(Double lastU) {
        this.lastU = (lastU == null) ? 0.0 : lastU;
    }

    @Override
    public int getScreenWidth() {
        return SCREEN_DIM;
    }

    @Override
    public int getScreenHeight() {
        return SCREEN_DIM;
    }

    @Override
    public int getRenderFps() {
        return 30;
    }

    @Override
    protected void drawFrame() {
        if (state == null) {
            return;
        }

        Surface surf = new Surface(SCREEN_DIM, SCREEN_DIM);
        surf.fill(white());

        double bound = 2.2;
        double scale = SCREEN_DIM / (bound * 2);
        int offset = SCREEN_DIM / 2;

        double rodLength = 1 * scale;
        double rodWidth = 0.2 * scale;
        double l = 0, r = rodLength;
        double t = rodWidth / 2, b = -rodWidth / 2;
        double[][] coords = {{l, b}, {l, t}, {r, t}, {r, b}};

        // Python: `pygame.math.Vector2(c).rotate_rad(self.state[0] + np.pi / 2)`
        double a = state[0] + Math.PI / 2;
        double[] xs = new double[4];
        double[] ys = new double[4];
        for (int i = 0; i < 4; i++) {
            double cx = coords[i][0];
            double cy = coords[i][1];
            double rx = cx * Math.cos(a) - cy * Math.sin(a);
            double ry = cx * Math.sin(a) + cy * Math.cos(a);
            xs[i] = rx + offset;
            ys[i] = ry + offset;
        }
        Color rodColor = new Color(204, 77, 77);
        GfxDraw.aapolygon(surf, rodColor, toInt(xs), toInt(ys));
        GfxDraw.filledPolygon(surf, rodColor, toInt(xs), toInt(ys));

        GfxDraw.aacircle(surf, rodColor, offset, offset, (int) (rodWidth / 2));
        GfxDraw.filledCircle(surf, rodColor, offset, offset, (int) (rodWidth / 2));

        // The rod's far end.
        double endX = rodLength * Math.cos(a) - 0 * Math.sin(a);
        double endY = rodLength * Math.sin(a) + 0 * Math.cos(a);
        int ex = (int) (endX + offset);
        int ey = (int) (endY + offset);
        GfxDraw.aacircle(surf, rodColor, ex, ey, (int) (rodWidth / 2));
        GfxDraw.filledCircle(surf, rodColor, ex, ey, (int) (rodWidth / 2));

        // The torque indicator — Python loads `assets/clockwise.png` and
        // smooth-scales it by `scale * |last_u| / 2`, then flips it
        // horizontally when the torque is positive and vertically always.
        if (lastU != 0.0) {
            double size = scale * Math.abs(lastU) / 2.0;
            if (size >= 1) {
                try {
                    Surface img = GymAssets.load("classic_control/clockwise.png");
                    int w = Math.max(1, (int) Math.round(size));
                    int h = Math.max(1, (int) Math.round(size));
                    Surface scaled = GymAssets.scale(img, w, h);
                    scaled = Transform.flip(scaled, lastU > 0, true);
                    // Python centres the sprite on the axle.
                    surf.blit(scaled, offset - scaled.width / 2, offset - scaled.height / 2);
                } catch (java.io.IOException e) {
                    // The asset is optional — fall back to a plain arrow.
                    drawTorqueWedge(surf, offset, scale, a);
                }
            }
        }

        // The axle.
        GfxDraw.aacircle(surf, black(), offset, offset, (int) (0.05 * scale));
        GfxDraw.filledCircle(surf, black(), offset, offset, (int) (0.05 * scale));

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

    /**
     * Draw the fallback torque wedge, used when the PNG asset is missing.
     *
     * @param surf  the surface
     * @param off   the axle offset
     * @param scale the world scale
     * @param a     the rod angle
     */
    private void drawTorqueWedge(Surface surf, int off, double scale, double a) {
        double r = scale * Math.abs(lastU) / 2.0;
        if (r < 1) {
            return;
        }
        Color arrow = lastU > 0 ? new Color(204, 204, 0) : new Color(0, 204, 204);
        int[] ax = {off, off, (int) (off + r * Math.cos(a))};
        int[] ay = {(int) (off - r), (int) (off + r), (int) (off + r * Math.sin(a))};
        GfxDraw.filledPolygon(surf, arrow, ax, ay);
    }
}
