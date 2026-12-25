/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.transform.
 */
package org.bytedeco.pytorch.rl.pygame.transform;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.AffineTransform;
import java.awt.image.BufferedImage;

import org.bytedeco.pytorch.rl.pygame.rect.Rect;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Pure-Java port of pygame.transform: flip / rotate / scale /
 * smoothscale / scale_by / rotozoom / chop.
 */
public final class Transform {

    private Transform() {}

    public static Surface flip(Surface s, boolean flipX, boolean flipY) {
        Surface out = new Surface(s.width, s.height);
        for (int y = 0; y < s.height; y++) {
            int srcY = flipY ? (s.height - 1 - y) : y;
            for (int x = 0; x < s.width; x++) {
                int srcX = flipX ? (s.width - 1 - x) : x;
                out.pixels[y * s.width + x] =
                    s.pixels[srcY * s.width + srcX];
            }
        }
        return out;
    }

    public static Surface rotate(Surface s, double angle) {
        return rotozoom(s, angle, 1.0);
    }

    public static Surface scale(Surface s, int newW, int newH) {
        Surface out = new Surface(newW, newH);
        // Bilinear-ish nearest neighbor via BufferedImage SCALE_FAST.
        BufferedImage src = s.toBufferedImage();
        BufferedImage dst = new BufferedImage(newW, newH,
            BufferedImage.TYPE_INT_ARGB);
        Graphics2D g = dst.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,
                          RenderingHints.VALUE_INTERPOLATION_NEAREST_NEIGHBOR);
        g.drawImage(src, 0, 0, newW, newH, null);
        g.dispose();
        System.arraycopy(
            ((java.awt.image.DataBufferInt) dst.getRaster().getDataBuffer()).getData(),
            0, out.pixels, 0, out.pixels.length);
        return out;
    }

    public static Surface smoothscale(Surface s, int newW, int newH) {
        Surface out = new Surface(newW, newH);
        BufferedImage src = s.toBufferedImage();
        BufferedImage dst = new BufferedImage(newW, newH,
            BufferedImage.TYPE_INT_ARGB);
        Graphics2D g = dst.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,
                          RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(src, 0, 0, newW, newH, null);
        g.dispose();
        System.arraycopy(
            ((java.awt.image.DataBufferInt) dst.getRaster().getDataBuffer()).getData(),
            0, out.pixels, 0, out.pixels.length);
        return out;
    }

    public static Surface scale_by(Surface s, double factor) {
        int newW = (int) Math.round(s.width  * factor);
        int newH = (int) Math.round(s.height * factor);
        return scale(s, Math.max(1, newW), Math.max(1, newH));
    }

    public static Surface rotozoom(Surface s, double angle, double scale) {
        double rad = Math.toRadians(angle);
        double cos = Math.abs(Math.cos(rad));
        double sin = Math.abs(Math.sin(rad));
        int newW = (int) Math.ceil(s.width  * cos * scale
                                  + s.height * sin * scale);
        int newH = (int) Math.ceil(s.height * cos * scale
                                  + s.width  * sin * scale);
        Surface out = new Surface(newW, newH);
        BufferedImage src = s.toBufferedImage();
        BufferedImage dst = new BufferedImage(newW, newH,
            BufferedImage.TYPE_INT_ARGB);
        Graphics2D g = dst.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,
                          RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        AffineTransform at = new AffineTransform();
        at.translate(newW / 2.0, newH / 2.0);
        at.scale(scale, scale);
        at.rotate(rad);
        at.translate(-s.width / 2.0, -s.height / 2.0);
        g.drawImage(src, at, null);
        g.dispose();
        System.arraycopy(
            ((java.awt.image.DataBufferInt) dst.getRaster().getDataBuffer()).getData(),
            0, out.pixels, 0, out.pixels.length);
        return out;
    }

    public static Surface chop(Surface s, Rect r) {
        Surface out = new Surface(s.width, s.height);
        // Pixels outside the chop rect are zeroed.
        for (int y = 0; y < s.height; y++) {
            for (int x = 0; x < s.width; x++) {
                if (r.contains(x, y)) out.pixels[y * s.width + x] = 0;
                else                  out.pixels[y * s.width + x]
                    = s.pixels[y * s.width + x];
            }
        }
        return out;
    }
}