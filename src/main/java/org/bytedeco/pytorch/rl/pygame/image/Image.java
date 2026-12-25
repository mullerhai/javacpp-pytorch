/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.image.
 */
package org.bytedeco.pytorch.rl.pygame.image;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;

import javax.imageio.ImageIO;

import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Pure-Java port of pygame.image: load/save PNG/JPG/BMP/GIF via AWT.
 */
public final class Image {

    private Image() {}

    public static Surface load(String filename) throws IOException {
        BufferedImage img = ImageIO.read(new File(filename));
        if (img == null) throw new IOException("Unsupported image format: " + filename);
        // Convert to TYPE_INT_ARGB.
        BufferedImage argb = new BufferedImage(img.getWidth(null), img.getHeight(null),
            BufferedImage.TYPE_INT_ARGB);
        Graphics2D g = argb.createGraphics();
        g.drawImage(img, 0, 0, null);
        g.dispose();
        Surface s = new Surface(argb.getWidth(), argb.getHeight());
        System.arraycopy(
            ((java.awt.image.DataBufferInt) argb.getRaster().getDataBuffer()).getData(),
            0, s.pixels, 0, s.pixels.length);
        return s;
    }

    public static boolean save(Surface s, String filename) throws IOException {
        String fmt = "png";
        int dot = filename.lastIndexOf('.');
        if (dot > 0 && dot < filename.length() - 1) {
            fmt = filename.substring(dot + 1).toLowerCase();
            if (fmt.equals("jpg")) fmt = "jpeg";
        }
        return ImageIO.write(s.toBufferedImage(), fmt, new File(filename));
    }

    public static Surface fromstring(int w, int h, String formatStr, byte[] data) {
        Surface s = new Surface(w, h);
        if (formatStr.equals("RGBA") || formatStr.equals("ARGB")) {
            for (int i = 0; i < s.pixels.length; i++) {
                int r = data[i * 4]     & 0xFF;
                int g = data[i * 4 + 1] & 0xFF;
                int b = data[i * 4 + 2] & 0xFF;
                int a = data[i * 4 + 3] & 0xFF;
                s.pixels[i] = (a << 24) | (r << 16) | (g << 8) | b;
            }
        } else if (formatStr.equals("RGB")) {
            for (int i = 0; i < s.pixels.length; i++) {
                int r = data[i * 3]     & 0xFF;
                int g = data[i * 3 + 1] & 0xFF;
                int b = data[i * 3 + 2] & 0xFF;
                s.pixels[i] = (0xFF << 24) | (r << 16) | (g << 8) | b;
            }
        }
        return s;
    }

    public static byte[] tostring(Surface s, String formatStr) {
        byte[] out = new byte[s.pixels.length * 4];
        for (int i = 0; i < s.pixels.length; i++) {
            int p = s.pixels[i];
            out[i * 4]     = (byte) ((p >>> 16) & 0xFF);
            out[i * 4 + 1] = (byte) ((p >>>  8) & 0xFF);
            out[i * 4 + 2] = (byte) ( p         & 0xFF);
            out[i * 4 + 3] = (byte) ((p >>> 24) & 0xFF);
        }
        return out;
    }
}