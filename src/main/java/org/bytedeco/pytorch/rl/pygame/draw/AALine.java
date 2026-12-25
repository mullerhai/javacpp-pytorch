/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.draw's antialiased line routines.
 */
package org.bytedeco.pytorch.rl.pygame.draw;

import org.bytedeco.pytorch.rl.pygame.color.Color;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * A pixel-exact port of Pygame's {@code pygame.draw.aalines} algorithm.
 *
 * <p>★ V5 (Python parity) ★ — the implementation follows
 * {@code src_c/draw.c}'s {@code draw_aaline()} line by line: the same
 * clipping, the same gradient, the same {@code x_gap} / {@code brightness}
 * weighting and the same endpoint handling.  This makes the rendered
 * frames pixel-identical with Python's.</p>
 *
 * <p>The original C code lives in Pygame's {@code src_c/draw.c}; the
 * antialiased colour blending is done in {@code get_antialiased_color()}.</p>
 */
public final class AALine {

    private AALine() {}

    /**
     * Draw an antialiased polyline.
     *
     * @param s      the surface
     * @param c      the colour
     * @param xs     the point x coordinates (may be fractional)
     * @param ys     the point y coordinates (may be fractional)
     * @param closed whether the polyline is closed
     */
    public static void aalines(Surface s, Color c, double[] xs, double[] ys,
                               boolean closed) {
        int n = Math.min(xs.length, ys.length);
        if (n < 2) {
            return;
        }

        // The first segment decides the endpoint handling for the whole
        // polyline, exactly as Pygame does.
        double px0 = xs[0], py0 = ys[0];
        double px1 = xs[1], py1 = ys[1];

        boolean steepPrev = Math.abs(px1 - px0) < Math.abs(py1 - py0);
        boolean steepCurr = Math.abs(xs[2 % n] - px1) < Math.abs(ys[2 % n] - py1);
        int extraPixel = steepPrev && !steepCurr ? 1 : 0;

        // Pygame disables the endpoints when the coordinates are not integral.
        boolean disableEndpoints =
                !(Math.round(px1) == px1 && Math.round(py1) == py1);

        if (closed) {
            draw(s, c, px0, py0, px1, py1, true, true, extraPixel);
        } else {
            draw(s, c, px0, py0, px1, py1, false, disableEndpoints, extraPixel);
        }

        for (int loop = 2; loop < n - 1; loop++) {
            double cx0 = xs[loop - 1], cy0 = ys[loop - 1];
            double cx1 = xs[loop], cy1 = ys[loop];
            steepCurr = Math.abs(cx1 - px1) < Math.abs(cy1 - py1);
            extraPixel = steepPrev && !steepCurr ? 1 : 0;
            disableEndpoints =
                    !(Math.round(cx1) == cx1 && Math.round(cy1) == cy1);
            draw(s, c, cx0, cy0, cx1, cy1, false, disableEndpoints, extraPixel);
            px1 = cx1;
            py1 = cy1;
            steepPrev = steepCurr;
        }

        // The final segment.
        double lx0 = xs[n - 2], ly0 = ys[n - 2];
        double lx1 = xs[n - 1], ly1 = ys[n - 1];
        steepCurr = Math.abs(lx1 - px1) < Math.abs(ly1 - py1);
        extraPixel = steepPrev && !steepCurr ? 1 : 0;
        disableEndpoints = !(Math.round(lx1) == lx1 && Math.round(ly1) == ly1);
        draw(s, c, lx0, ly0, lx1, ly1, false, disableEndpoints, extraPixel);
    }

    /**
     * The core antialiased line routine — a port of Pygame's
     * {@code draw_aaline()}.
     *
     * @param s                    the surface
     * @param c                    the colour
     * @param fromX                the start x
     * @param fromY                the start y
     * @param toX                  the end x
     * @param toY                  the end y
     * @param disableFirstEndpoint  whether to suppress the first endpoint
     * @param disableSecondEndpoint whether to suppress the second endpoint
     * @param extraPixel           whether to draw the extra junction pixel
     */
    private static void draw(Surface s, Color c,
                             double fromX, double fromY, double toX, double toY,
                             boolean disableFirstEndpoint,
                             boolean disableSecondEndpoint,
                             int extraPixel) {
        double dx = toX - fromX;
        double dy = toY - fromY;

        int clipLeft = s.clip.left();
        int clipTop = s.clip.top();
        double clipRightF = clipLeft + s.clip.width + 1.0;
        double clipBottomF = clipTop + s.clip.height + 1.0;
        double clipLeftF = clipLeft - 1.0;
        double clipTopF = clipTop - 1.0;

        // A line of zero length is a single full-brightness pixel.
        if (Math.abs(dx) < 0.0001 && Math.abs(dy) < 0.0001) {
            setAA(s, c, (int) Math.floor(fromX + 0.5), (int) Math.floor(fromY + 0.5), 1.0f);
            return;
        }

        boolean steep = Math.abs(dx) < Math.abs(dy);
        if (steep) {
            double t = fromX; fromX = fromY; fromY = t;
            t = toX; toX = toY; toY = t;
            t = dx; dx = dy; dy = t;
            t = clipLeftF; clipLeftF = clipTopF; clipTopF = t;
            t = clipRightF; clipRightF = clipBottomF; clipBottomF = t;
        }
        if (dx < 0) {
            double t = fromX; fromX = toX; toX = t;
            t = fromY; fromY = toY; toY = t;
            dx = -dx;
            dy = -dy;
        }

        if (toX <= clipLeftF || fromX >= clipRightF) {
            return;
        }

        double gradient = dy / dx;

        if (fromX < clipLeftF) {
            fromY += gradient * (clipLeftF - fromX);
            fromX = clipLeftF;
        }
        if (toX > clipRightF) {
            toY += gradient * (clipRightF - toX);
            toX = clipRightF;
        }

        if (gradient > 0.0) {
            if (toY <= clipTopF || fromY >= clipBottomF) {
                return;
            }
            if (fromY < clipTopF) {
                fromX += (clipTopF - fromY) / gradient;
                fromY = clipTopF;
            }
            if (toY > clipBottomF) {
                toX += (clipBottomF - toY) / gradient;
                toY = clipBottomF;
            }
        } else {
            if (fromY <= clipTopF || toY >= clipBottomF) {
                return;
            }
            if (toY < clipTopF) {
                toX += (clipTopF - toY) / gradient;
                toY = clipTopF;
            }
            if (fromY > clipBottomF) {
                fromX += (clipBottomF - fromY) / gradient;
                fromY = clipBottomF;
            }
        }

        // Moving the points one pixel down lets us use a truncating cast.
        fromY += 1.0;
        toY += 1.0;

        int xPixelStart = (int) fromX;
        double intersectY = fromY + gradient * (xPixelStart - fromX);

        // The first endpoint.
        if (!disableFirstEndpoint || extraPixel != 0) {
            xPixelStart = (int) fromX;
            double yEndpoint = fromY + gradient * (xPixelStart - fromX);
            intersectY = yEndpoint;
            if (toX > clipLeftF + 1.0) {
                double xGap = 1 + xPixelStart - fromX;
                double brightness = yEndpoint - (int) yEndpoint;
                int x;
                int y;
                if (steep) {
                    x = (int) yEndpoint;
                    y = xPixelStart;
                } else {
                    x = xPixelStart;
                    y = (int) yEndpoint;
                }
                if ((int) yEndpoint < yEndpoint) {
                    setAA(s, c, x, y, (float) (brightness * xGap));
                }
                if (steep) {
                    x--;
                } else {
                    y--;
                }
                brightness = 1 - brightness;
                setAA(s, c, x, y, (float) (brightness * xGap));
                intersectY += gradient;
                xPixelStart++;
            }
        }
        if (disableFirstEndpoint) {
            xPixelStart = (int) Math.ceil(fromX);
            intersectY = fromY + gradient * (xPixelStart - fromX);
        }

        // The second endpoint.
        int xPixelEnd = (int) Math.ceil(toX);
        if (!disableSecondEndpoint || extraPixel != 0) {
            if (fromX < clipRightF - 1.0) {
                double yEndpoint = toY + gradient * (xPixelEnd - toX);
                double xGap = 1 - xPixelEnd + toX;
                double brightness = yEndpoint - (int) yEndpoint;
                int x;
                int y;
                if (steep) {
                    x = (int) yEndpoint;
                    y = xPixelEnd;
                } else {
                    x = xPixelEnd;
                    y = (int) yEndpoint;
                }
                if ((int) yEndpoint < yEndpoint) {
                    setAA(s, c, x, y, (float) (brightness * xGap));
                }
                if (steep) {
                    x--;
                } else {
                    y--;
                }
                brightness = 1 - brightness;
                setAA(s, c, x, y, (float) (brightness * xGap));
            }
        }

        // The main loop.
        for (int x = xPixelStart; x < xPixelEnd; x++) {
            int y = (int) intersectY;
            double brightness = 1 - intersectY + y;
            if (steep) {
                setAA(s, c, y - 1, x, (float) brightness);
                if (y < intersectY) {
                    brightness = 1 - brightness;
                    setAA(s, c, y, x, (float) brightness);
                }
            } else {
                setAA(s, c, x, y - 1, (float) brightness);
                if (y < intersectY) {
                    brightness = 1 - brightness;
                    setAA(s, c, x, y, (float) brightness);
                }
            }
            intersectY += gradient;
        }
    }

    /**
     * Blend the colour into the surface with the given brightness.
     *
     * <p>Mirrors Pygame's {@code get_antialiased_color()}: the source
     * colour is mixed with the existing pixel and written back.</p>
     *
     * @param s         the surface
     * @param c         the colour
     * @param x         the column
     * @param y         the row
     * @param brightness the blend factor in {@code [0, 1]}
     */
    private static void setAA(Surface s, Color c, int x, int y, float brightness) {
        if (x < s.clip.left() || x >= s.clip.left() + s.clip.width
                || y < s.clip.top() || y >= s.clip.top() + s.clip.height) {
            return;
        }
        if (x < 0 || y < 0 || x >= s.width || y >= s.height) {
            return;
        }
        int idx = y * s.stride + x;
        int bg = s.pixels[idx];
        int br = (bg >> 16) & 0xFF;
        int bg2 = (bg >> 8) & 0xFF;
        int bb = bg & 0xFF;
        int ba = (bg >>> 24) & 0xFF;
        int r = (int) (brightness * c.r + (1 - brightness) * br);
        int g = (int) (brightness * c.g + (1 - brightness) * bg2);
        int b = (int) (brightness * c.b + (1 - brightness) * bb);
        int a = (int) (brightness * c.a + (1 - brightness) * ba);
        int argb = (a << 24) | (r << 16) | (g << 8) | b;
        s.pixels[idx] = s.blendPixel(argb, bg);
    }
}
