/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.Color.
 * Supports RGBA, named colors, HSV/HSL conversions, and lerp.
 */
package org.bytedeco.pytorch.rl.pygame.color;

import java.util.HashMap;
import java.util.Map;

/**
 * Pure-Java port of pygame.Color. Stores r/g/b/a (0-255) and supports
 * HSV/HSL conversions, lerp, and named colors.
 */
public final class Color {
    public int r, g, b, a;

    public Color(int r, int g, int b, int a) {
        this.r = clamp(r); this.g = clamp(g);
        this.b = clamp(b); this.a = clamp(a);
    }
    public Color(int r, int g, int b) { this(r, g, b, 255); }
    public Color(int gray, int a)    { this(gray, gray, gray, a); }
    public Color(int gray)           { this(gray, gray, gray, 255); }
    public Color()                   { this(0, 0, 0, 255); }
    public Color(Color other)        { this(other.r, other.g, other.b, other.a); }

    private static int clamp(int v) {
        return v < 0 ? 0 : (v > 255 ? 255 : v);
    }

    /** Returns a packed ARGB int (0xAARRGGBB). */
    public int argb() {
        return ((a & 0xFF) << 24) | ((r & 0xFF) << 16)
             | ((g & 0xFF) << 8)  |  (b & 0xFF);
    }

    /** Sets components from a packed ARGB int. */
    public Color setArgb(int v) {
        a = (v >>> 24) & 0xFF;
        r = (v >>> 16) & 0xFF;
        g = (v >>>  8) & 0xFF;
        b = (v      ) & 0xFF;
        return this;
    }

    /** Lerp two colors (t in [0,1]). */
    public static Color lerp(Color a, Color b, double t) {
        int ri = (int) Math.round(a.r + (b.r - a.r) * t);
        int gi = (int) Math.round(a.g + (b.g - a.g) * t);
        int bi = (int) Math.round(a.b + (b.b - a.b) * t);
        int ai = (int) Math.round(a.a + (b.a - a.a) * t);
        return new Color(ri, gi, bi, ai);
    }

    /** Convert HSV (h:0-360, s/v:0-1) to RGB Color. */
    public static Color fromHSV(double h, double s, double v) {
        return fromHSVA(h, s, v, 1.0);
    }

    public static Color fromHSVA(double h, double s, double v, double alpha) {
        double r, g, b;
        int i = (int) Math.floor(h / 60.0) % 6;
        double f = h / 60.0 - Math.floor(h / 60.0);
        double p = v * (1 - s);
        double q = v * (1 - f * s);
        double t = v * (1 - (1 - f) * s);
        switch (i) {
            case 0: r = v; g = t; b = p; break;
            case 1: r = q; g = v; b = p; break;
            case 2: r = p; g = v; b = t; break;
            case 3: r = p; g = q; b = v; break;
            case 4: r = t; g = p; b = v; break;
            default: r = v; g = p; b = q; break;
        }
        return new Color(
            (int) Math.round(r * 255),
            (int) Math.round(g * 255),
            (int) Math.round(b * 255),
            (int) Math.round(alpha * 255));
    }

    /** Return (h, s, v) of this color, each in their typical ranges. */
    public double[] hsv() {
        double r = this.r / 255.0;
        double g = this.g / 255.0;
        double b = this.b / 255.0;
        double max = Math.max(r, Math.max(g, b));
        double min = Math.min(r, Math.min(g, b));
        double d = max - min;
        double v = max;
        double s = max == 0 ? 0 : d / max;
        double h;
        if (d == 0) h = 0;
        else if (max == r) h = ((g - b) / d) % 6;
        else if (max == g) h = (b - r) / d + 2;
        else                h = (r - g) / d + 4;
        h *= 60;
        if (h < 0) h += 360;
        return new double[] { h, s, v };
    }

    // ---- Named colors ----
    private static final Map<String, Color> NAMES = new HashMap<>();
    static {
        NAMES.put("black",   new Color(0, 0, 0));
        NAMES.put("white",   new Color(255, 255, 255));
        NAMES.put("red",     new Color(255, 0, 0));
        NAMES.put("green",   new Color(0, 255, 0));
        NAMES.put("blue",    new Color(0, 0, 255));
        NAMES.put("yellow",  new Color(255, 255, 0));
        NAMES.put("cyan",    new Color(0, 255, 255));
        NAMES.put("magenta", new Color(255, 0, 255));
        NAMES.put("gray",    new Color(128, 128, 128));
        NAMES.put("grey",    new Color(128, 128, 128));
        NAMES.put("orange",  new Color(255, 165, 0));
        NAMES.put("purple",  new Color(128, 0, 128));
        NAMES.put("brown",   new Color(165, 42, 42));
        NAMES.put("pink",    new Color(255, 192, 203));
        NAMES.put("lime",    new Color(0, 255, 0));
        NAMES.put("navy",    new Color(0, 0, 128));
        NAMES.put("maroon",  new Color(128, 0, 0));
        NAMES.put("olive",   new Color(128, 128, 0));
        NAMES.put("teal",    new Color(0, 128, 128));
        NAMES.put("silver",  new Color(192, 192, 192));
    }
    public static Color named(String name) {
        Color c = NAMES.get(name.toLowerCase());
        if (c == null) throw new IllegalArgumentException("Unknown color: " + name);
        return new Color(c);
    }

    @Override
    public boolean equals(Object o) {
        if (!(o instanceof Color)) return false;
        Color c = (Color) o;
        return r == c.r && g == c.g && b == c.b && a == c.a;
    }
    @Override public int hashCode() { return argb(); }
    @Override public String toString() {
        return "Color(" + r + ", " + g + ", " + b + ", " + a + ")";
    }
}