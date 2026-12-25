/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame's pixel-format helpers. Translates Color
 * to/from packed ARGB ints and provides bit-shifting for the
 * standard 32-bit ARGB layout.
 */
package org.bytedeco.pytorch.rl.pygame.pixelformat;

import org.bytedeco.pytorch.rl.pygame.color.Color;

/**
 * Pure-Java port of the small portion of pygame.pixelformat needed by
 * the Java port (no SDL_PixelFormat struct; everything is 32-bit ARGB).
 */
public final class PixelFormat {

    /** Pack r/g/b/a into a 32-bit ARGB integer. */
    public static int mapRgba(int r, int g, int b, int a) {
        return ((a & 0xFF) << 24) | ((r & 0xFF) << 16)
             | ((g & 0xFF) << 8)  |  (b & 0xFF);
    }

    /** Pack a Color into a 32-bit ARGB integer. */
    public static int mapRgba(Color c) { return c.argb(); }

    /** Unpack ARGB into r/g/b/a. */
    public static Color unmapRgba(int argb) {
        return new Color(
            (argb >>> 16) & 0xFF,
            (argb >>>  8) & 0xFF,
            (argb      ) & 0xFF,
            (argb >>> 24) & 0xFF);
    }

    /** SDL-style byte order: returns B, G, R, A as bytes for use with
     *  {@code BufferedImage}. The Java port stores pixels in 32-bit ARGB. */
    public static byte[] toBytes(Color c) {
        return new byte[] {
            (byte) c.r, (byte) c.g, (byte) c.b, (byte) c.a
        };
    }

    /** Bits per pixel for the (only) supported surface format. */
    public static int getBitsPerPixel() { return 32; }

    /** Mask of the bits that encode the alpha channel. */
    public static int getAmask() { return 0xFF000000; }
    /** Mask of the bits that encode the red channel. */
    public static int getRmask() { return 0x00FF0000; }
    /** Mask of the bits that encode the green channel. */
    public static int getGmask() { return 0x0000FF00; }
    /** Mask of the bits that encode the blue channel. */
    public static int getBmask() { return 0x000000FF; }

    private PixelFormat() {}
}