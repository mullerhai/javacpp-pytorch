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

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.io.InputStream;
import java.util.HashMap;
import java.util.Map;

import javax.imageio.ImageIO;

import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Loads the Pygame sprite assets that Gymnasium's Python renderers use.
 *
 * <p>★ The PNG files are byte-for-byte copies of the assets shipped inside
 * {@code gymnasium/envs/**}.  Loading them from the classpath (rather than
 * re-drawing the sprites procedurally) is what makes the Java {@code
 * rgb_array} frames pixel-comparable with Python's.</p>
 *
 * <p>The assets live under
 * {@code org/bytedeco/pytorch/rl/gymnasium/assets/}.</p>
 */
public final class GymAssets {

    /** The classpath root of the bundled assets. */
    public static final String ROOT = "/org/bytedeco/pytorch/rl/gymnasium/assets";

    /** The cache of already-decoded surfaces, keyed by resource path. */
    private static final Map<String, Surface> CACHE = new HashMap<>();

    private GymAssets() {}

    /**
     * Load an asset from the bundled classpath resources.
     *
     * @param relativePath the path below {@link #ROOT}, e.g.
     *                     {@code "toy_text/agent.png"}
     * @return the decoded surface
     * @throws IOException if the asset is missing or cannot be decoded
     */
    public static synchronized Surface load(String relativePath) throws IOException {
        Surface cached = CACHE.get(relativePath);
        if (cached != null) {
            return cached;
        }
        String res = ROOT + "/" + relativePath;
        try (InputStream in = GymAssets.class.getResourceAsStream(res)) {
            if (in == null) {
                throw new IOException("Gymnasium asset not found on the classpath: " + res);
            }
            BufferedImage img = ImageIO.read(in);
            if (img == null) {
                throw new IOException("Unsupported image format: " + res);
            }
            BufferedImage argb = new BufferedImage(img.getWidth(null), img.getHeight(null),
                    BufferedImage.TYPE_INT_ARGB);
            Graphics2D g = argb.createGraphics();
            g.drawImage(img, 0, 0, null);
            g.dispose();
            Surface s = new Surface(argb.getWidth(), argb.getHeight());
            System.arraycopy(
                    ((java.awt.image.DataBufferInt) argb.getRaster().getDataBuffer()).getData(),
                    0, s.pixels, 0, s.pixels.length);
            CACHE.put(relativePath, s);
            return s;
        }
    }

    /**
     * Scale an asset to an exact size, as Python's
     * {@code pygame.transform.scale} does.
     *
     * @param src    the source surface
     * @param newW   the target width
     * @param newH   the target height
     * @return the scaled surface
     */
    public static Surface scale(Surface src, int newW, int newH) {
        if (src.width == newW && src.height == newH) {
            return src;
        }
        BufferedImage img = src.toBufferedImage();
        BufferedImage out = new BufferedImage(newW, newH, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g = out.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,
                RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.setRenderingHint(RenderingHints.KEY_RENDERING,
                RenderingHints.VALUE_RENDER_QUALITY);
        g.drawImage(img, 0, 0, newW, newH, null);
        g.dispose();
        Surface s = new Surface(newW, newH);
        System.arraycopy(
                ((java.awt.image.DataBufferInt) out.getRaster().getDataBuffer()).getData(),
                0, s.pixels, 0, s.pixels.length);
        return s;
    }

    /** Drop every cached asset — used by the tests. */
    public static synchronized void clearCache() {
        CACHE.clear();
    }
}
