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
 * CartPole Pygame renderer — a 1:1 port of
 * {@code gymnasium/envs/classic_control/cartpole.py}'s {@code render()}.
 *
 * <p>★ The geometry, colours and the vertical flip are taken verbatim from
 * Python so that the {@code rgb_array} frames can be compared pixel by
 * pixel:</p>
 *
 * <pre>{@code
 *   world_width = self.x_threshold * 2
 *   scale       = self.screen_width / world_width
 *   polewidth   = 10.0
 *   polelen     = scale * (2 * self.length)
 *   cartwidth   = 50.0
 *   cartheight  = 30.0
 *   cartx       = x[0] * scale + self.screen_width / 2.0
 *   carty       = 100
 *   ...
 *   self.surf = pygame.transform.flip(self.surf, False, True)
 * }</pre>
 */
public class CartPoleRenderer extends GymRenderer {

    private static final int SCREEN_WIDTH = 600;
    private static final int SCREEN_HEIGHT = 400;
    private static final double X_THRESHOLD = 2.4;
    private static final double LENGTH = 0.5;

    /** The current state {@code [x, x_dot, theta, theta_dot]}. */
    private double[] state;

    /**
     * Create the renderer.
     *
     * @param renderMode {@code "human"}, {@code "rgb_array"} or null
     */
    public CartPoleRenderer(String renderMode) {
        super(renderMode);
    }

    /**
     * Set the state to draw.
     *
     * @param state {@code [x, x_dot, theta, theta_dot]}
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
        return 50;
    }

    @Override
    protected void drawFrame() {
        if (state == null) {
            return;
        }

        // Python draws onto a scratch surface and then flips it vertically.
        Surface surf = new Surface(SCREEN_WIDTH, SCREEN_HEIGHT);
        surf.fill(white());

        double worldWidth = X_THRESHOLD * 2;
        double scale = SCREEN_WIDTH / worldWidth;
        double polewidth = 10.0;
        double polelen = scale * (2 * LENGTH);
        double cartwidth = 50.0;
        double cartheight = 30.0;

        double l = -cartwidth / 2, r = cartwidth / 2;
        double t = cartheight / 2, b = -cartheight / 2;
        double axleoffset = cartheight / 4.0;
        double cartx = state[0] * scale + SCREEN_WIDTH / 2.0;
        double carty = 100;

        double[] cartXs = new double[4];
        double[] cartYs = new double[4];
        double[][] cartCoords = {{l, b}, {l, t}, {r, t}, {r, b}};
        for (int i = 0; i < 4; i++) {
            cartXs[i] = cartCoords[i][0] + cartx;
            cartYs[i] = cartCoords[i][1] + carty;
        }
        GfxDraw.aapolygon(surf, black(), toInt(cartXs), toInt(cartYs));
        GfxDraw.filledPolygon(surf, black(), toInt(cartXs), toInt(cartYs));

        l = -polewidth / 2;
        r = polewidth / 2;
        t = polelen - polewidth / 2;
        b = -polewidth / 2;

        double[] poleXs = new double[4];
        double[] poleYs = new double[4];
        double[][] poleCoords = {{l, b}, {l, t}, {r, t}, {r, b}};
        for (int i = 0; i < 4; i++) {
            // Python: `pygame.math.Vector2(coord).rotate_rad(-x[2])`
            double cx = poleCoords[i][0];
            double cy = poleCoords[i][1];
            double a = -state[2];
            double rx = cx * Math.cos(a) - cy * Math.sin(a);
            double ry = cx * Math.sin(a) + cy * Math.cos(a);
            poleXs[i] = rx + cartx;
            poleYs[i] = ry + carty + axleoffset;
        }
        Color poleColor = new Color(202, 152, 101);
        GfxDraw.aapolygon(surf, poleColor, toInt(poleXs), toInt(poleYs));
        GfxDraw.filledPolygon(surf, poleColor, toInt(poleXs), toInt(poleYs));

        Color hubColor = new Color(129, 132, 203);
        GfxDraw.aacircle(surf, hubColor, (int) cartx, (int) (carty + axleoffset),
                (int) (polewidth / 2));
        GfxDraw.filledCircle(surf, hubColor, (int) cartx, (int) (carty + axleoffset),
                (int) (polewidth / 2));

        // The ground line.
        Draw.rect(surf, black(),
                new org.bytedeco.pytorch.rl.pygame.rect.Rect(0, (int) carty, SCREEN_WIDTH, 1));

        // Python: `self.surf = pygame.transform.flip(self.surf, False, True)`
        // — a vertical flip.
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
