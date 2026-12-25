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
 * Acrobot Pygame renderer — a 1:1 port of
 * {@code gymnasium/envs/classic_control/acrobot.py}'s {@code render()}.
 *
 * <p>★ The two link polygons, the joint circles, the target line and the
 * vertical flip follow Python exactly.</p>
 */
public class AcrobotRenderer extends GymRenderer {

    private static final int SCREEN_DIM = 500;
    private static final double LINK_LENGTH_1 = 1.0;
    private static final double LINK_LENGTH_2 = 1.0;

    /** The current state {@code [theta1, theta2, dtheta1, dtheta2]}. */
    private double[] state;

    /**
     * Create the renderer.
     *
     * @param renderMode {@code "human"}, {@code "rgb_array"} or null
     */
    public AcrobotRenderer(String renderMode) {
        super(renderMode);
    }

    /**
     * Set the state to draw.
     *
     * @param state {@code [theta1, theta2, dtheta1, dtheta2]}
     */
    public void setState(double[] state) {
        this.state = state;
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
        return 15;
    }

    @Override
    protected void drawFrame() {
        if (state == null) {
            return;
        }

        Surface surf = new Surface(SCREEN_DIM, SCREEN_DIM);
        surf.fill(white());

        double bound = LINK_LENGTH_1 + LINK_LENGTH_2 + 0.2;
        double scale = SCREEN_DIM / (bound * 2);
        int offset = SCREEN_DIM / 2;

        double s0 = state[0];
        double s1 = state[1];

        double[] p1 = {-LINK_LENGTH_1 * Math.cos(s0) * scale,
                       LINK_LENGTH_1 * Math.sin(s0) * scale};

        // Python: `xys = np.array([[0, 0], p1])[:, ::-1]`
        //
        // ★ The `[:, ::-1]` reverses the **last** axis, so the origin stays
        // `(0, 0)` and the endpoint becomes `(p1[1], p1[0])`.
        double[][] xys = {{0, 0}, {p1[1], p1[0]}};
        double[] thetas = {s0 - Math.PI / 2, s0 + s1 - Math.PI / 2};
        double[] linkLengths = {LINK_LENGTH_1 * scale, LINK_LENGTH_2 * scale};

        // The target line.
        Draw.line(surf, black(),
                (int) (-2.2 * scale + offset), (int) (1 * scale + offset),
                (int) (2.2 * scale + offset), (int) (1 * scale + offset));

        Color linkColor = new Color(0, 204, 204);
        Color jointColor = new Color(204, 204, 0);

        for (int i = 0; i < 2; i++) {
            double x = xys[i][0] + offset;
            double y = xys[i][1] + offset;
            double th = thetas[i];
            double llen = linkLengths[i];

            double l = 0, r = llen, t = 0.1 * scale, b = -0.1 * scale;
            double[][] coords = {{l, b}, {l, t}, {r, t}, {r, b}};
            double[] xs = new double[4];
            double[] ys = new double[4];
            for (int k = 0; k < 4; k++) {
                double cx = coords[k][0];
                double cy = coords[k][1];
                double rx = cx * Math.cos(th) - cy * Math.sin(th);
                double ry = cx * Math.sin(th) + cy * Math.cos(th);
                xs[k] = rx + x;
                ys[k] = ry + y;
            }
            GfxDraw.aapolygon(surf, linkColor, toInt(xs), toInt(ys));
            GfxDraw.filledPolygon(surf, linkColor, toInt(xs), toInt(ys));

            GfxDraw.aacircle(surf, jointColor, (int) x, (int) y, (int) (0.1 * scale));
            GfxDraw.filledCircle(surf, jointColor, (int) x, (int) y, (int) (0.1 * scale));
        }

        // Python: `surf = pygame.transform.flip(surf, False, True)`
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
