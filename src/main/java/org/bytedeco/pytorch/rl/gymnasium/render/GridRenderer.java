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

import java.io.IOException;
import java.util.logging.Level;
import java.util.logging.Logger;

import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Base class for the grid-world renderers (FrozenLake, CliffWalking, Taxi).
 *
 * <p>★ Python's toy-text renderers all use a 64-pixel cell size and lay the
 * world out on a grid:</p>
 *
 * <pre>{@code
 *   self.window_size = (min(64 * ncol, 512), min(64 * nrow, 512))
 *   self.cell_size   = (self.window_size[0] // self.ncol,
 *                        self.window_size[1] // self.nrow)
 * }</pre>
 *
 * <p>★ V5 (asset parity) ★ — the tile, agent and letter sprites are the very
 * same PNG files that Python loads from
 * {@code gymnasium/envs/toy_text/img/}, so the rendered frames are
 * pixel-comparable with Python's {@code rgb_array} output.</p>
 */
public abstract class GridRenderer extends GymRenderer {

    private static final Logger LOG = Logger.getLogger(GridRenderer.class.getName());

    /** The default cell size in pixels, as in Python. */
    public static final int CELL_SIZE = 64;

    /** The maximum window dimension, as in Python. */
    public static final int MAX_WINDOW = 512;

    /** Number of grid rows. */
    protected final int numRows;

    /** Number of grid columns. */
    protected final int numCols;

    /** The window width in pixels. */
    protected final int windowWidth;

    /** The window height in pixels. */
    protected final int windowHeight;

    /** The cell width in pixels. */
    protected final int cellWidth;

    /** The cell height in pixels. */
    protected final int cellHeight;

    /**
     * Create a grid renderer.
     *
     * @param renderMode {@code "human"}, {@code "rgb_array"} or null
     * @param numRows the number of rows
     * @param numCols the number of columns
     */
    protected GridRenderer(String renderMode, int numRows, int numCols) {
        this(renderMode, numRows, numCols, true);
    }

    /**
     * Create a grid renderer.
     *
     * @param renderMode {@code "human"}, {@code "rgb_array"} or null
     * @param numRows the number of rows
     * @param numCols the number of columns
     * @param capped whether the window size is capped at
     *               {@link #MAX_WINDOW} — Python's FrozenLake caps it, but
     *               CliffWalking does not.
     */
    protected GridRenderer(String renderMode, int numRows, int numCols, boolean capped) {
        this(renderMode, numRows, numCols, capped, CELL_SIZE, CELL_SIZE);
    }

    /**
     * Create a grid renderer with an explicit cell size.
     *
     * @param renderMode {@code "human"}, {@code "rgb_array"} or null
     * @param numRows the number of rows
     * @param numCols the number of columns
     * @param capped whether the window size is capped at {@link #MAX_WINDOW}
     * @param cellW the cell width in pixels
     * @param cellH the cell height in pixels
     */
    protected GridRenderer(String renderMode, int numRows, int numCols,
                           boolean capped, int cellW, int cellH) {
        super(renderMode);
        this.numRows = numRows;
        this.numCols = numCols;
        if (capped) {
            this.windowWidth = Math.min(cellW * numCols, MAX_WINDOW);
            this.windowHeight = Math.min(cellH * numRows, MAX_WINDOW);
        } else {
            this.windowWidth = cellW * numCols;
            this.windowHeight = cellH * numRows;
        }
        this.cellWidth = windowWidth / numCols;
        this.cellHeight = windowHeight / numRows;
    }

    @Override
    public int getScreenWidth() {
        return windowWidth;
    }

    @Override
    public int getScreenHeight() {
        return windowHeight;
    }

    @Override
    public int getRenderFps() {
        return 4;
    }

    /**
     * Load an asset, returning {@code null} when it is unavailable.
     *
     * @param path the path below the assets root
     * @return the surface or null
     */
    protected static Surface asset(String path) {
        try {
            return GymAssets.load(path);
        } catch (IOException e) {
            LOG.log(Level.FINE, "Gymnasium asset unavailable: " + path, e);
            return null;
        }
    }

    /**
     * Load and scale an asset to the given size.
     *
     * @param path  the path below the assets root
     * @param w     the target width
     * @param h     the target height
     * @return the scaled surface or null
     */
    protected static Surface assetScaled(String path, int w, int h) {
        Surface s = asset(path);
        return s == null ? null : GymAssets.scale(s, w, h);
    }

    /**
     * Blit a surface with a per-pixel alpha blend, mirroring Python's
     * {@code pygame.Surface.blit} for a non-colorkeyed source.
     *
     * @param dst    the destination
     * @param src    the source
     * @param destX  the destination x
     * @param destY  the destination y
     */
    protected static void blit(Surface dst, Surface src, int destX, int destY) {
        if (src != null) {
            dst.blit(src, destX, destY);
        }
    }
}
