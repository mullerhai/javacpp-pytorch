/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.font.Font.
 */
package org.bytedeco.pytorch.rl.pygame.font;

import java.awt.FontMetrics;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;

import org.bytedeco.pytorch.rl.pygame.color.Color;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Pure-Java port of pygame.font.Font. Uses AWT {@link java.awt.Font} as
 * the underlying font and renders glyphs into a {@link Surface}.
 */
public final class Font {

    private final java.awt.Font awtFont;
    private boolean bold;
    private boolean italic;
    private boolean underline;

    public Font(java.awt.Font awtFont) {
        this.awtFont = awtFont;
    }

    public Font(java.awt.Font awtFont, boolean bold, boolean italic, boolean underline) {
        this.awtFont = awtFont;
        this.bold = bold;
        this.italic = italic;
        this.underline = underline;
    }

    public static Font sysFont(String name, int size) {
        java.awt.Font f = new java.awt.Font(
            name != null ? name : java.awt.Font.SANS_SERIF,
            java.awt.Font.PLAIN, size);
        return new Font(f);
    }

    public Font setBold(boolean b) {
        this.bold = b;
        return this;
    }
    public Font setItalic(boolean i) {
        this.italic = i;
        return this;
    }
    public Font setUnderline(boolean u) {
        this.underline = u;
        return this;
    }
    public boolean getBold()      { return bold; }
    public boolean getItalic()    { return italic; }
    public boolean getUnderline() { return underline; }
    public java.awt.Font getAwtFont() { return awtFont; }

    public int getHeight() {
        BufferedImage tmp = new BufferedImage(1, 1, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g = tmp.createGraphics();
        g.setFont(effectiveFont());
        FontMetrics fm = g.getFontMetrics();
        int h = fm.getHeight();
        g.dispose();
        return h;
    }

    public int[] size(String text) {
        BufferedImage tmp = new BufferedImage(1, 1, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g = tmp.createGraphics();
        g.setFont(effectiveFont());
        FontMetrics fm = g.getFontMetrics();
        int w = fm.stringWidth(text);
        int h = fm.getHeight();
        g.dispose();
        return new int[] { w, h };
    }

    public Surface render(String text, boolean antialias, Color color, Color background) {
        int[] sz = size(text);
        Surface s = (background == null)
            ? new Surface(Math.max(1, sz[0]), Math.max(1, sz[1]))
            : new Surface(Math.max(1, sz[0]), Math.max(1, sz[1]));
        BufferedImage img = s.toBufferedImage();
        Graphics2D g = img.createGraphics();
        if (background != null) {
            g.setColor(new java.awt.Color(background.r, background.g, background.b, background.a));
            g.fillRect(0, 0, img.getWidth(), img.getHeight());
        }
        g.setRenderingHint(java.awt.RenderingHints.KEY_TEXT_ANTIALIASING,
                           antialias ? java.awt.RenderingHints.VALUE_TEXT_ANTIALIAS_ON
                                     : java.awt.RenderingHints.VALUE_TEXT_ANTIALIAS_OFF);
        g.setFont(effectiveFont());
        g.setColor(new java.awt.Color(color.r, color.g, color.b, color.a));
        g.drawString(text, 0, g.getFontMetrics().getAscent());
        g.dispose();
        System.arraycopy(
            ((java.awt.image.DataBufferInt) img.getRaster().getDataBuffer()).getData(),
            0, s.pixels, 0, s.pixels.length);
        return s;
    }

    public Surface render(String text, boolean antialias, Color color) {
        return render(text, antialias, color, null);
    }

    public Surface render(String text, Color color) {
        return render(text, true, color, null);
    }

    private java.awt.Font effectiveFont() {
        int style = java.awt.Font.PLAIN;
        if (bold)   style |= java.awt.Font.BOLD;
        if (italic) style |= java.awt.Font.ITALIC;
        return awtFont.deriveFont(style, awtFont.getSize());
    }
}