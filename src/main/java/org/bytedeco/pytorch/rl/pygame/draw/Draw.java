/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.draw (Bresenham line/circle,
 * midpoint ellipse, scanline polygon, Xiaolin-Wu antialiased line).
 */
package org.bytedeco.pytorch.rl.pygame.draw;

import org.bytedeco.pytorch.rl.pygame.color.Color;
import org.bytedeco.pytorch.rl.pygame.rect.Rect;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Pure-Java port of pygame.draw: rect / circle / polygon / line /
 * lines / ellipse / arc / aaline / aalines.
 */
public final class Draw {

    private Draw() {}

    public static Rect rect(Surface s, Color c, Rect r)           { return rect(s, c, r, 0); }
    public static Rect rect(Surface s, Color c, Rect r, int width) {
        int argb = c.argb();
        if (width <= 0 || (r.width <= 0 || r.height <= 0)) {
            // Filled rect.
            for (int y = r.top(); y < r.bottom(); y++) {
                if (y < 0 || y >= s.height) continue;
                for (int x = r.left(); x < r.right(); x++) {
                    if (x < 0 || x >= s.width) continue;
                    if (!s.clip.contains(x, y)) continue;
                    int idx = y * s.width + x;
                    s.pixels[idx] = s.blendPixel(argb, s.pixels[idx]);
                }
            }
            return new Rect(r);
        }
        // Outlined rectangle: top and bottom horizontal lines, left and right vertical lines.
        // Only draw the perimeter, not the interior.
        if (r.height >= 1) {
            hline(s, argb, r.left(), r.right() - 1, r.top());
            if (r.bottom() - 1 != r.top()) {
                hline(s, argb, r.left(), r.right() - 1, r.bottom() - 1);
            }
        }
        if (r.width >= 1) {
            vline(s, argb, r.left(), r.top(), r.bottom() - 1);
            if (r.right() - 1 != r.left()) {
                vline(s, argb, r.right() - 1, r.top(), r.bottom() - 1);
            }
        }
        return new Rect(r);
    }

    public static Rect circle(Surface s, Color c, int cx, int cy, int r) {
        return circle(s, c, new Rect(cx - r, cy - r, 2 * r + 1, 2 * r + 1), 0);
    }

    public static Rect circle(Surface s, Color c, Rect center, int width) {
        int argb = c.argb();
        int cx = center.centerx(), cy = center.centery();
        int radius = Math.min(center.width, center.height) / 2;

        if (width <= 0) {
            // Filled circle via horizontal scanlines.
            int x = 0, y = radius;
            int d = 1 - radius;
            while (x <= y) {
                hline(s, argb, cx - x, cx + x, cy + y);
                hline(s, argb, cx - x, cx + x, cy - y);
                hline(s, argb, cx - y, cx + y, cy + x);
                hline(s, argb, cx - y, cx + y, cy - x);
                if (d < 0) d = d + 2 * x + 3;
                else { d = d + 2 * (x - y) + 5; y--; }
                x++;
            }
        } else {
            int x = 0, y = radius;
            int d = 1 - radius;
            while (x <= y) {
                plot8(s, argb, cx + x, cy + y);
                plot8(s, argb, cx - x, cy + y);
                plot8(s, argb, cx + x, cy - y);
                plot8(s, argb, cx - x, cy - y);
                plot8(s, argb, cx + y, cy + x);
                plot8(s, argb, cx - y, cy + x);
                plot8(s, argb, cx + y, cy - x);
                plot8(s, argb, cx - y, cy - x);
                if (d < 0) d = d + 2 * x + 3;
                else { d = d + 2 * (x - y) + 5; y--; }
                x++;
            }
        }
        return new Rect(cx - radius, cy - radius, 2 * radius + 1, 2 * radius + 1);
    }

    public static Rect ellipse(Surface s, Color c, Rect r)         { return ellipse(s, c, r, 0); }

    public static Rect ellipse(Surface s, Color c, Rect r, int width) {
        int argb = c.argb();
        int x0 = r.x, y0 = r.y;
        int a = r.width  / 2;
        int b = r.height / 2;
        if (a == 0 || b == 0) return new Rect(r);
        int cx = x0 + a, cy = y0 + b;
        if (width <= 0) {
            int x = 0, y = b;
            int dx = 0, dy = 2 * a * a * b;
            int d = b * b - a * a * b + a * a / 4;
            while (dx < dy) {
                hline(s, argb, cx - x, cx + x, cy + y);
                hline(s, argb, cx - x, cx + x, cy - y);
                if (d < 0) {
                    x++; dx += 2 * b * b;
                    d += dx + b * b;
                } else {
                    x++; y--; dx += 2 * b * b; dy -= 2 * a * a;
                    d += dx - dy + b * b;
                }
            }
            d = b * b * (x + 1) * (x + 1) / 4
              + a * a * (y - 1) * (y - 1) - a * a * b * b;
            while (y >= 0) {
                hline(s, argb, cx - x, cx + x, cy + y);
                hline(s, argb, cx - x, cx + x, cy - y);
                if (d > 0) {
                    y--; dy -= 2 * a * a;
                    d += a * a - dy;
                } else {
                    y--; x++; dx += 2 * b * b; dy -= 2 * a * a;
                    d += dx - dy + a * a;
                }
            }
        } else {
            int x = 0, y = b;
            int dx = 0, dy = 2 * a * a * y;
            double d2 = b * b - a * a * b + 0.25 * a * a;
            while (dx < dy) {
                plot4(s, argb, cx, cy, x, y);
                if (d2 < 0) {
                    x++; dx += 2 * b * b;
                    d2 += dx + b * b;
                } else {
                    x++; y--; dx += 2 * b * b; dy -= 2 * a * a;
                    d2 += dx - dy + b * b;
                }
            }
            d2 = b * b * (x + 0.5) * (x + 0.5) + a * a * (y - 1) * (y - 1) - a * a * b * b;
            while (y >= 0) {
                plot4(s, argb, cx, cy, x, y);
                if (d2 > 0) {
                    y--; dy -= 2 * a * a;
                    d2 += a * a - dy;
                } else {
                    y--; x++; dx += 2 * b * b; dy -= 2 * a * a;
                    d2 += dx - dy + a * a;
                }
            }
        }
        return new Rect(r);
    }

    public static Rect polygon(Surface s, Color c, int[] xs, int[] ys) {
        return polygon(s, c, xs, ys, 0);
    }
    public static Rect polygon(Surface s, Color c, int[] xs, int[] ys, int width) {
        if (xs.length < 3) return new Rect(0, 0, 0, 0);
        int argb = c.argb();
        int minX = Integer.MAX_VALUE, minY = Integer.MAX_VALUE;
        int maxX = Integer.MIN_VALUE, maxY = Integer.MIN_VALUE;
        for (int i = 0; i < xs.length; i++) {
            minX = Math.min(minX, xs[i]); maxX = Math.max(maxX, xs[i]);
            minY = Math.min(minY, ys[i]); maxY = Math.max(maxY, ys[i]);
        }
        Rect bbox = new Rect(minX, minY, maxX - minX + 1, maxY - minY + 1);

        if (width <= 0) {
            // Scanline polygon fill (active edge table).
            int[] yMin = new int[s.height];
            int[] yMax = new int[s.height];
            double[] xAtYmin = new double[s.height];
            double[] invSlope = new double[s.height];
            for (int i = 0; i < s.height; i++) {
                yMin[i] = Integer.MAX_VALUE;
                yMax[i] = Integer.MIN_VALUE;
            }
            for (int i = 0; i < xs.length; i++) {
                int xa = xs[i], ya = ys[i];
                int xb = xs[(i + 1) % xs.length], yb = ys[(i + 1) % xs.length];
                if (ya == yb) continue;
                if (ya > yb) {
                    int t; t = xa; xa = xb; xb = t;
                    t  = ya; ya = yb; yb = t;
                }
                int idx = ya;
                if (idx < 0 || idx >= s.height) continue;
                if (ya < yMin[idx]) {
                    yMin[idx] = ya; xAtYmin[idx] = xa; yMax[idx] = yb;
                    invSlope[idx] = (double) (xb - xa) / (yb - ya);
                } else if (ya == yMin[idx]) {
                    yMax[idx] = Math.max(yMax[idx], yb);
                }
            }
            for (int y = 0; y < s.height; y++) {
                if (yMin[y] == Integer.MAX_VALUE) continue;
                int[] xsAtY = new int[2];
                int cnt = 0;
                // Walk edges that touch this scanline.
                for (int j = 0; j < xs.length; j++) {
                    int xa = xs[j], ya = ys[j];
                    int xb = xs[(j + 1) % xs.length], yb = ys[(j + 1) % xs.length];
                    if (ya == yb) continue;
                    int lo = Math.min(ya, yb);
                    int hi = Math.max(ya, yb);
                    if (y < lo || y >= hi) continue;
                    double xInt = xa + (double) (xb - xa) * (y - ya) / (yb - ya);
                    if (cnt < 2) xsAtY[cnt++] = (int) Math.round(xInt);
                }
                if (cnt == 2) {
                    int xL = Math.min(xsAtY[0], xsAtY[1]);
                    int xR = Math.max(xsAtY[0], xsAtY[1]);
                    hline(s, argb, xL, xR, y);
                }
            }
        } else {
            // Outlined polygon: connect consecutive points with line().
            for (int i = 0; i < xs.length; i++) {
                int xa = xs[i], ya = ys[i];
                int xb = xs[(i + 1) % xs.length], yb = ys[(i + 1) % xs.length];
                line(s, c, xa, ya, xb, yb, width);
            }
        }
        return bbox;
    }

    public static Rect line(Surface s, Color c, int x0, int y0, int x1, int y1) {
        return line(s, c, x0, y0, x1, y1, 1);
    }
    public static Rect line(Surface s, Color c, int x0, int y0, int x1, int y1, int width) {
        int argb = c.argb();
        if (width <= 1) {
            bresenham(s, argb, x0, y0, x1, y1);
        } else {
            // Thick line: draw a line slightly offset in 8 directions.
            int half = width / 2;
            for (int dx = -half; dx <= half; dx++) {
                for (int dy = -half; dy <= half; dy++) {
                    if (dx * dx + dy * dy <= half * half)
                        bresenham(s, argb, x0 + dx, y0 + dy, x1 + dx, y1 + dy);
                }
            }
        }
        int nx = Math.min(x0, x1), ny = Math.min(y0, y1);
        int nr = Math.max(x0, x1), nb = Math.max(y0, y1);
        return new Rect(nx, ny, nr - nx + 1, nb - ny + 1);
    }

    public static void lines(Surface s, Color c, boolean closed,
                             int[] xs, int[] ys) {
        if (xs.length < 2) return;
        int n = xs.length;
        for (int i = 0; i < n - 1; i++) {
            line(s, c, xs[i], ys[i], xs[i + 1], ys[i + 1]);
        }
        if (closed) line(s, c, xs[n - 1], ys[n - 1], xs[0], ys[0]);
    }

    public static Rect arc(Surface s, Color c, Rect r, double startAngle, double stopAngle) {
        return arc(s, c, r, startAngle, stopAngle, 1);
    }
    public static Rect arc(Surface s, Color c, Rect r, double startAngle, double stopAngle,
                           int width) {
        int argb = c.argb();
        int cx = r.centerx(), cy = r.centery();
        int radius = Math.min(r.width, r.height) / 2;
        // Convert pygame angle convention (degrees, 0=+x, counterclockwise)
        // to our internal: 0=+x, clockwise. So we negate.
        double start = -Math.toRadians(startAngle);
        double stop  = -Math.toRadians(stopAngle);
        int x0 = (int) Math.round(cx + radius * Math.cos(start));
        int y0 = (int) Math.round(cy + radius * Math.sin(start));
        int xPrev = x0, yPrev = y0;
        double step = Math.max(0.001, Math.abs(stop - start) / (4 * Math.PI * radius));
        for (double a = start; a <= stop; a += step) {
            int x = (int) Math.round(cx + radius * Math.cos(a));
            int y = (int) Math.round(cy + radius * Math.sin(a));
            line(s, c, xPrev, yPrev, x, y, width);
            xPrev = x; yPrev = y;
        }
        line(s, c, xPrev, yPrev,
             (int) Math.round(cx + radius * Math.cos(stop)),
             (int) Math.round(cy + radius * Math.sin(stop)),
             width);
        return new Rect(r);
    }

    // ---- Antialiased line (Xiaolin Wu) ----

    public static Rect aaline(Surface s, Color c, int x0, int y0, int x1, int y1) {
        return aaline(s, c, x0, y0, x1, y1, false);
    }
    public static Rect aaline(Surface s, Color c, int x0, int y0, int x1, int y1,
                              boolean blend) {
        int argb = c.argb();
        boolean steep = Math.abs(y1 - y0) > Math.abs(x1 - x0);
        if (steep) {
            int t; t = x0; x0 = y0; y0 = t; t = x1; x1 = y1; y1 = t;
        }
        if (x0 > x1) {
            int t; t = x0; x0 = x1; x1 = t; t = y0; y0 = y1; y1 = t;
        }
        double dx = x1 - x0;
        double dy = y1 - y0;
        double gradient = dx == 0 ? 1.0 : dy / dx;
        double intery = y0 + gradient;
        for (int x = x0 + 1; x < x1; x++) {
            int yA = (int) Math.floor(intery);
            double fA = intery - yA;
            double fB = 1.0 - fA;
            if (steep) plotAA(s, argb, yA,     x, fB);
            else       plotAA(s, argb, x,     yA, fB);
            if (steep) plotAA(s, argb, yA + 1, x, fA);
            else       plotAA(s, argb, x, yA + 1, fA);
            intery += gradient;
        }
        // Endpoints
        plotEndpoint(s, argb, steep, x0, y0);
        plotEndpoint(s, argb, steep, x1, y1);
        return new Rect(
            Math.min(x0, x1), Math.min(y0, y1),
            Math.abs(x1 - x0) + 1, Math.abs(y1 - y0) + 1);
    }

    public static void aalines(Surface s, Color c, boolean closed,
                               int[] xs, int[] ys) {
        for (int i = 0; i < xs.length - 1; i++) {
            aaline(s, c, xs[i], ys[i], xs[i + 1], ys[i + 1]);
        }
        if (closed && xs.length >= 2) {
            aaline(s, c, xs[xs.length - 1], ys[ys.length - 1], xs[0], ys[0]);
        }
    }

    /**
     * Draw an antialiased polyline with fractional coordinates.
     *
     * <p>★ V5 (Python parity) ★ — this is a pixel-exact port of Pygame's
     * {@code pygame.draw.aalines}, which accepts floating-point points and
     * applies its own endpoint and brightness handling.</p>
     *
     * @param s      the surface
     * @param c      the colour
     * @param closed whether the polyline is closed
     * @param xs     the point x coordinates
     * @param ys     the point y coordinates
     */
    public static void aalines(Surface s, Color c, boolean closed,
                               double[] xs, double[] ys) {
        AALine.aalines(s, c, xs, ys, closed);
    }

    // ---- Pixel primitives ----

    private static void plot(Surface s, int argb, int x, int y) {
        if (x < 0 || y < 0 || x >= s.width || y >= s.height) return;
        if (!s.clip.contains(x, y)) return;
        int idx = y * s.width + x;
        s.pixels[idx] = s.blendPixel(argb, s.pixels[idx]);
    }
    private static void plot8(Surface s, int argb, int x, int y) {
        plot(s, argb, x, y);
    }
    private static void plot4(Surface s, int argb, int cx, int cy, int x, int y) {
        plot(s, argb, cx + x, cy + y);
        plot(s, argb, cx - x, cy + y);
        plot(s, argb, cx + x, cy - y);
        plot(s, argb, cx - x, cy - y);
    }
    private static void plotAA(Surface s, int argb, int x, int y, double frac) {
        if (x < 0 || y < 0 || x >= s.width || y >= s.height) return;
        if (!s.clip.contains(x, y)) return;
        int idx = y * s.width + x;
        int alpha = (argb >>> 24) & 0xFF;
        int srcA = (int) Math.round(alpha * frac);
        int sArgb = (srcA << 24) | (argb & 0x00FFFFFF);
        s.pixels[idx] = s.blendPixel(sArgb, s.pixels[idx]);
    }
    private static void plotEndpoint(Surface s, int argb, boolean steep, int x, int y) {
        if (steep) plot(s, argb, y, x); else plot(s, argb, x, y);
    }

    /** Draw a horizontal line from (x0, y) to (x1, y) inclusive. */
    static void hline(Surface s, int argb, int x0, int x1, int y) {
        if (x0 > x1) { int t = x0; x0 = x1; x1 = t; }
        if (y < 0 || y >= s.height) return;
        if (x0 < 0) x0 = 0;
        if (x1 >= s.width) x1 = s.width - 1;
        for (int x = x0; x <= x1; x++) {
            if (!s.clip.contains(x, y)) continue;
            int idx = y * s.width + x;
            s.pixels[idx] = s.blendPixel(argb, s.pixels[idx]);
        }
    }
    /** Draw a vertical line from (x, y0) to (x, y1) inclusive. */
    static void vline(Surface s, int argb, int x, int y0, int y1) {
        if (y0 > y1) { int t = y0; y0 = y1; y1 = t; }
        if (x < 0 || x >= s.width) return;
        if (y0 < 0) y0 = 0;
        if (y1 >= s.height) y1 = s.height - 1;
        for (int y = y0; y <= y1; y++) {
            if (!s.clip.contains(x, y)) continue;
            int idx = y * s.width + x;
            s.pixels[idx] = s.blendPixel(argb, s.pixels[idx]);
        }
    }

    /** Midpoint Bresenham line algorithm. */
    static void bresenham(Surface s, int argb, int x0, int y0, int x1, int y1) {
        int dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0);
        int sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
        int err = dx + dy;
        while (true) {
            plot(s, argb, x0, y0);
            if (x0 == x1 && y0 == y1) break;
            int e2 = 2 * err;
            if (e2 >= dy) { err += dy; x0 += sx; }
            if (e2 <= dx) { err += dx; y0 += sy; }
        }
    }
}