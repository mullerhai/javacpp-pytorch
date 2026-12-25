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

import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * CliffWalking Pygame renderer — a 1:1 port of
 * {@code gymnasium/envs/toy_text/cliffwalking.py}'s {@code _render_gui()}.
 *
 * <p>★ V5 (asset parity) ★ — Python loads the ground, cliff, letter, flag and
 * agent sprites from {@code img/cliff_walking/}; the Java port loads the very
 * same PNG files and applies the same offsets:</p>
 *
 * <pre>{@code
 *   ART_CELL_SIZE = 64
 *   LETTER_OFFSET = (8, 8)
 *   FLAG_OFFSET   = (28, 16)
 *   AGENT_OFFSET  = (20, 20)
 * }</pre>
 */
public class CliffWalkingRenderer extends GridRenderer {

    /** Python's {@code ART_CELL_SIZE}. */
    private static final int ART_CELL_SIZE = 64;

    /** Python's {@code LETTER_OFFSET}. */
    private static final int[] LETTER_OFFSET = {8, 8};

    /** Python's {@code FLAG_OFFSET}. */
    private static final int[] FLAG_OFFSET = {28, 16};

    /** Python's {@code AGENT_OFFSET}. */
    private static final int[] AGENT_OFFSET = {20, 20};

    /** The current state index. */
    private int currentState = 0;

    /** Python's {@code self.start_state_index} — the {@code (3, 0)} tile. */
    private final int startStateIndex;

    /** The cliff mask, one boolean array per row. */
    private boolean[][] cliff;

    /**
     * Create the renderer.
     *
     * @param renderMode {@code "human"}, {@code "rgb_array"} or null
     * @param cliff      the cliff mask
     */
    public CliffWalkingRenderer(String renderMode, boolean[][] cliff) {
        // Python's CliffWalking does **not** cap the window at 512 pixels —
        // it uses a full 64-pixel cell for every tile.
        super(renderMode, cliff.length, cliff[0].length, false);
        this.cliff = cliff;
        this.startStateIndex = 3 * cliff[0].length;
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

        double scale = cellWidth / (double) ART_CELL_SIZE;
        Surface ground = assetScaled("toy_text/cliff_walking/tile_ground.png",
                (int) Math.round(asset("toy_text/cliff_walking/tile_ground.png").width * scale),
                (int) Math.round(asset("toy_text/cliff_walking/tile_ground.png").height * scale));
        Surface cliffLeft = scaledCliff("tile_cliff_left.png", scale);
        Surface cliffMidA = scaledCliff("tile_cliff_mid_a.png", scale);
        Surface cliffMidB = scaledCliff("tile_cliff_mid_b.png", scale);
        Surface cliffRight = scaledCliff("tile_cliff_right.png", scale);
        Surface letterS = scaledCliff("letter_s.png", scale);
        Surface letterG = scaledCliff("letter_g.png", scale);
        Surface goalFlag = scaledCliff("goal_flag.png", scale);
        Surface agent = scaledCliff("agent.png", scale);

        // Python: `cliff_cols = np.flatnonzero(self._cliff.any(axis=0))`
        int[] cliffCols = cliffColumns();

        int letterDx = (int) Math.round(LETTER_OFFSET[0] * scale);
        int letterDy = (int) Math.round(LETTER_OFFSET[1] * scale);
        int flagDx = (int) Math.round(FLAG_OFFSET[0] * scale);
        int flagDy = (int) Math.round(FLAG_OFFSET[1] * scale);
        int agentDx = (int) Math.round(AGENT_OFFSET[0] * scale);
        int agentDy = (int) Math.round(AGENT_OFFSET[1] * scale);

        int nS = numRows * numCols;
        for (int s = 0; s < nS; s++) {
            int row = s / numCols;
            int col = s % numCols;
            int posX = col * cellWidth;
            int posY = row * cellHeight;

            blit(surf, ground, posX, posY);

            if (cliff[row][col]) {
                Surface tile;
                if (col == cliffCols[0]) {
                    tile = cliffLeft;
                } else if (col == cliffCols[cliffCols.length - 1]) {
                    tile = cliffRight;
                } else {
                    tile = (col % 2 == 0) ? cliffMidA : cliffMidB;
                }
                blit(surf, tile, posX, posY);
            }

            int letterX = posX + letterDx;
            int letterY = posY + letterDy;
            if (s == startStateIndex) {
                blit(surf, letterS, letterX, letterY);
            }
            if (s == nS - 1) {
                blit(surf, letterG, letterX, letterY);
                blit(surf, goalFlag, posX + flagDx, posY + flagDy);
            }
            if (s == currentState) {
                blit(surf, agent, posX + agentDx, posY + agentDy);
            }
        }

        screen.blit(surf, 0, 0);
    }

    /**
     * Load a cliff-walking asset scaled by the cell ratio.
     *
     * @param name  the file name
     * @param scale the scale factor
     * @return the scaled surface
     */
    private static Surface scaledCliff(String name, double scale) {
        Surface s = asset("toy_text/cliff_walking/" + name);
        if (s == null) {
            return null;
        }
        return GymAssets.scale(s, (int) Math.round(s.width * scale),
                (int) Math.round(s.height * scale));
    }

    /**
     * Compute the columns that contain at least one cliff tile.
     *
     * @return the cliff columns, ascending
     */
    private int[] cliffColumns() {
        int n = 0;
        for (int c = 0; c < numCols; c++) {
            for (int r = 0; r < numRows; r++) {
                if (cliff[r][c]) {
                    n++;
                    break;
                }
            }
        }
        int[] cols = new int[n];
        int k = 0;
        for (int c = 0; c < numCols; c++) {
            for (int r = 0; r < numRows; r++) {
                if (cliff[r][c]) {
                    cols[k++] = c;
                    break;
                }
            }
        }
        return cols;
    }
}
