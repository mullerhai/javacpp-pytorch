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
import org.bytedeco.pytorch.rl.pygame.rect.Rect;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * FrozenLake Pygame renderer — a 1:1 port of
 * {@code gymnasium/envs/toy_text/frozen_lake.py}'s {@code _render_gui()}.
 *
 * <p>★ V5 (asset parity) ★ — the ice, hole, crack, agent, flag and letter
 * sprites are the same PNG files Python loads, so the frames can be compared
 * pixel by pixel.</p>
 */
public class FrozenLakeRenderer extends GridRenderer {

    /** The current state index. */
    private int currentState = 0;

    /** The map description, one string per row — {@code "S"}, {@code "F"},
     * {@code "H"} or {@code "G"}. */
    private String[] desc;

    /**
     * Create the renderer.
     *
     * @param renderMode {@code "human"}, {@code "rgb_array"} or null
     * @param desc       the map description
     */
    public FrozenLakeRenderer(String renderMode, String[] desc) {
        super(renderMode, desc.length, desc[0].length());
        this.desc = desc;
    }

    /**
     * Set the state to draw.
     *
     * @param state the flattened state index
     */
    public void setState(int state) {
        this.currentState = state;
    }

    @Override
    protected void drawFrame() {
        Surface surf = new Surface(windowWidth, windowHeight);

        Surface ice = assetScaled("toy_text/tile_ice.png", cellWidth, cellHeight);
        Surface hole = assetScaled("toy_text/tile_hole.png", cellWidth, cellHeight);
        Surface crackA = assetScaled("toy_text/tile_ice_crack_a.png", cellWidth, cellHeight);
        Surface crackB = assetScaled("toy_text/tile_ice_crack_b.png", cellWidth, cellHeight);

        // Python: `scale = min(self.cell_size) / 64` — the overlays keep their
        // proportions relative to the 64-pixel reference cell.
        double scale = Math.min(cellWidth, cellHeight) / 64.0;
        Surface agent = assetScaled("toy_text/agent.png",
                Math.max(1, (int) Math.round(40 * scale)),
                Math.max(1, (int) Math.round(36 * scale)));
        Surface goalFlag = assetScaled("toy_text/goal_flag.png",
                Math.max(1, (int) Math.round(24 * scale)),
                Math.max(1, (int) Math.round(32 * scale)));
        Surface letterS = assetScaled("toy_text/letter_s.png",
                Math.max(1, (int) Math.round(12 * scale)),
                Math.max(1, (int) Math.round(20 * scale)));
        Surface letterG = assetScaled("toy_text/letter_g.png",
                Math.max(1, (int) Math.round(12 * scale)),
                Math.max(1, (int) Math.round(20 * scale)));

        for (int y = 0; y < numRows; y++) {
            for (int x = 0; x < numCols; x++) {
                int posX = x * cellWidth;
                int posY = y * cellHeight;
                String tile = desc[y].substring(x, x + 1);

                if ("H".equals(tile)) {
                    blit(surf, hole, posX, posY);
                } else {
                    blit(surf, ice, posX, posY);
                    if ("F".equals(tile)) {
                        // Python: `crack = (x * 3 + y * 5) % 7`
                        int crack = (x * 3 + y * 5) % 7;
                        if (crack < 2) {
                            blit(surf, crack < 1 ? crackA : crackB, posX, posY);
                        }
                    } else if ("S".equals(tile)) {
                        blitOverlay(surf, letterS, x, y, "corner");
                    } else if ("G".equals(tile)) {
                        blitOverlay(surf, goalFlag, x, y, "flag");
                        blitOverlay(surf, letterG, x, y, "corner");
                    }
                }

                Draw.rect(surf, new Color(180, 200, 230),
                        new Rect(posX, posY, cellWidth, cellHeight), 1);
            }
        }

        // The agent — hidden if it fell into a hole.
        int botRow = currentState / numCols;
        int botCol = currentState % numCols;
        if (!"H".equals(desc[botRow].substring(botCol, botCol + 1))) {
            blitOverlay(surf, agent, botCol, botRow, "center");
        }

        screen.blit(surf, 0, 0);
    }

    /**
     * Blit an overlay sprite with Python's three anchor modes.
     *
     * @param surf   the surface
     * @param img    the sprite
     * @param col    the column
     * @param row    the row
     * @param anchor {@code "corner"}, {@code "flag"} or {@code "center"}
     */
    private void blitOverlay(Surface surf, Surface img, int col, int row, String anchor) {
        if (img == null) {
            return;
        }
        int cx = col * cellWidth;
        int cy = row * cellHeight;
        int w = img.width;
        int h = img.height;
        int x;
        int y;
        if ("corner".equals(anchor)) {
            int margin = (int) Math.round(cellWidth * 0.06);
            x = cx + margin;
            y = cy + margin;
        } else if ("flag".equals(anchor)) {
            x = cx + (cellWidth - w) / 2;
            y = cy + cellHeight - h - (int) Math.round(cellHeight * 0.12);
        } else {
            x = cx + (cellWidth - w) / 2;
            y = cy + (cellHeight - h) / 2;
        }
        surf.blit(img, x, y);
    }
}
