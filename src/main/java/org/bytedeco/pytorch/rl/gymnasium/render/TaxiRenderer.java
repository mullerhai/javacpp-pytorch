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
import org.bytedeco.pytorch.rl.pygame.surface.Surface;
import org.bytedeco.pytorch.rl.pygame.transform.Transform;

/**
 * Taxi Pygame renderer — a 1:1 port of
 * {@code gymnasium/envs/toy_text/taxi.py}'s {@code _render_gui()}.
 *
 * <p>★ V5 (asset parity) ★ — the background, house, destination marker,
 * passenger and the four taxi orientations are the same PNG files Python
 * loads from {@code img/taxi/}, and the canvas geometry matches Python's
 * constants:</p>
 *
 * <pre>{@code
 *   WINDOW_SIZE      = (536, 456)
 *   CANVAS_COLOR     = (250, 250, 246)
 *   BACKGROUND_POS   = (0, 80)
 *   HOUSE_POS        = (403, 36)
 *   GRID_ORIGIN      = (48, 128)
 *   PASSENGER_OFFSET = (35, 19)
 *   TAXI_V_OFFSET    = (25, 0)
 *   TAXI_H_OFFSET    = (15, 9)
 * }</pre>
 */
public class TaxiRenderer extends GridRenderer {

    /** Python's {@code WINDOW_SIZE}. */
    private static final int WINDOW_WIDTH = 536;
    private static final int WINDOW_HEIGHT = 456;

    /** Python's {@code BACKGROUND_POS}. */
    private static final int BACKGROUND_POS_X = 0;
    private static final int BACKGROUND_POS_Y = 80;

    /** Python's {@code HOUSE_POS}. */
    private static final int HOUSE_POS_X = 403;
    private static final int HOUSE_POS_Y = 36;

    /** Python's {@code GRID_ORIGIN}. */
    private static final int GRID_ORIGIN_X = 48;
    private static final int GRID_ORIGIN_Y = 128;

    /** Python's {@code PASSENGER_OFFSET}. */
    private static final int PASSENGER_OFFSET_X = 35;
    private static final int PASSENGER_OFFSET_Y = 19;

    /** Python's {@code TAXI_V_OFFSET}. */
    private static final int TAXI_V_OFFSET_X = 25;
    private static final int TAXI_V_OFFSET_Y = 0;

    /** Python's {@code TAXI_H_OFFSET}. */
    private static final int TAXI_H_OFFSET_X = 15;
    private static final int TAXI_H_OFFSET_Y = 9;

    /** The current state index. */
    private int currentState = 0;

    /** The last action taken — determines the taxi's orientation. */
    private int lastAction = -1;

    /** The four pad locations, as in Python's {@code self.locs}. */
    private static final int[][] LOCATIONS = {{0, 0}, {0, 4}, {4, 0}, {4, 3}};

    /**
     * Create the renderer.
     *
     * @param renderMode {@code "human"}, {@code "rgb_array"} or null
     */
    public TaxiRenderer(String renderMode) {
        // Python's Taxi uses a non-square cell: `CELL_SIZE = (88, 56)`.
        super(renderMode, 5, 5, false, 88, 56);
    }

    @Override
    public int getScreenWidth() {
        return WINDOW_WIDTH;
    }

    @Override
    public int getScreenHeight() {
        return WINDOW_HEIGHT;
    }

    /**
     * Set the state to draw.
     *
     * @param state the flattened state index
     */
    public void setState(int state) {
        this.currentState = state;
    }

    /**
     * Set the last action, which drives the taxi's sprite orientation.
     *
     * @param action the action index, or -1 when there is none
     */
    public void setLastAction(int action) {
        this.lastAction = action;
    }

    @Override
    protected void drawFrame() {
        Surface surf = new Surface(WINDOW_WIDTH, WINDOW_HEIGHT);
        surf.fill(new Color(250, 250, 246));

        blit(surf, asset("toy_text/taxi/background.png"), BACKGROUND_POS_X, BACKGROUND_POS_Y);
        blit(surf, asset("toy_text/taxi/house.png"), HOUSE_POS_X, HOUSE_POS_Y);

        // Python: `taxi_row, taxi_col, pass_idx, dest_idx = self.decode(self.s)`
        int destIdx = currentState % 4;
        int i = currentState / 4;
        int passIdx = i % 5;
        i /= 5;
        int taxiCol = i % 5;
        int taxiRow = i / 5;

        blit(surf, asset("toy_text/taxi/marker_destination.png"),
                surfLoc(LOCATIONS[destIdx][0], LOCATIONS[destIdx][1])[0],
                surfLoc(LOCATIONS[destIdx][0], LOCATIONS[destIdx][1])[1]);

        if (passIdx < 4) {
            int px = surfLoc(LOCATIONS[passIdx][0], LOCATIONS[passIdx][1])[0];
            int py = surfLoc(LOCATIONS[passIdx][0], LOCATIONS[passIdx][1])[1];
            blit(surf, asset("toy_text/taxi/passenger.png"),
                    px + PASSENGER_OFFSET_X, py + PASSENGER_OFFSET_Y);
        }

        int orientation = (lastAction >= 0 && lastAction <= 3) ? lastAction : 0;
        Surface taxiImg = (passIdx == 4) ? taxiFull(orientation) : taxiEmpty(orientation);
        int dx = orientation < 2 ? TAXI_V_OFFSET_X : TAXI_H_OFFSET_X;
        int dy = orientation < 2 ? TAXI_V_OFFSET_Y : TAXI_H_OFFSET_Y;
        int[] loc = surfLoc(taxiRow, taxiCol);
        blit(surf, taxiImg, loc[0] + dx, loc[1] + dy);

        screen.blit(surf, 0, 0);
    }

    /**
     * Python's {@code get_surf_loc}.
     *
     * @param mapRow the map row
     * @param mapCol the map column
     * @return the {@code {x, y}} pixel location
     */
    private int[] surfLoc(int mapRow, int mapCol) {
        return new int[]{GRID_ORIGIN_X + mapCol * cellWidth,
                         GRID_ORIGIN_Y + mapRow * cellHeight};
    }

    /**
     * Load the taxi sprite for an orientation, optionally with a passenger.
     *
     * @param orientation 0 = south, 1 = north, 2 = east, 3 = west
     * @param full        whether the taxi carries the passenger
     * @return the sprite
     */
    private static Surface taxi(int orientation, boolean full) {
        String base = "toy_text/taxi/taxi_" + (orientation < 2 ? "v" : "h")
                + (full ? "_full" : "") + ".png";
        Surface s = asset(base);
        if (s == null) {
            return null;
        }
        // Python: `orientations()` returns
        // [flip(v, False, True), v, h, flip(h, True, False)].
        if (orientation == 0) {
            return Transform.flip(s, false, true);
        }
        if (orientation == 3) {
            return Transform.flip(s, true, false);
        }
        return s;
    }

    /**
     * @param orientation the orientation index
     * @return the empty taxi sprite
     */
    private static Surface taxiEmpty(int orientation) {
        return taxi(orientation, false);
    }

    /**
     * @param orientation the orientation index
     * @return the taxi sprite carrying the passenger
     */
    private static Surface taxiFull(int orientation) {
        return taxi(orientation, true);
    }
}
