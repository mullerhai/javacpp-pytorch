/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.gfxdraw.
 */
package org.bytedeco.pytorch.rl.pygame.gfxdraw;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;

import org.bytedeco.pytorch.rl.pygame.color.Color;
import org.bytedeco.pytorch.rl.pygame.rect.Rect;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Pure-Java port of pygame.gfxdraw: antialiased primitives implemented
 * via AWT's Graphics2D + RenderingHints for sub-pixel-accurate
 * rendering.
 *
 * <p>★ V5 (Python parity) ★ — every primitive writes its result back into
 * the target surface's pixel buffer.  Without this copy the drawing was
 * silently discarded, so the rendered frames came out blank.</p>
 *
 * <p>★ V5 (rasterizer parity) ★ — Pygame's {@code gfxdraw} primitives are
 * <b>not</b> antialiased: they are rasterised by SDL_gfx's integer scan-line
 * filler, which produces hard edges.  AWT's {@code fillPolygon} rounds the
 * edges differently, so the fill/stroke paths here implement SDL_gfx's
 * algorithm directly in order to be pixel-identical with Python.</p>
 */
public final class GfxDraw {

    private GfxDraw() {}

    /**
     * A drawing session bound to a surface.
     *
     * <p>The session owns the intermediate {@link BufferedImage}; the
     * {@link #commit()} method copies the rendered pixels back into the
     * surface.</p>
     */
    private static final class Session {
        /** The surface being drawn onto. */
        private final Surface surface;
        /** The intermediate image. */
        private final BufferedImage image;
        /** The graphics context. */
        private final Graphics2D g;

        /**
         * Start a drawing session.
         *
         * @param s the surface
         */
        Session(Surface s) {
            this.surface = s;
            this.image = s.toBufferedImage();
            this.g = image.createGraphics();
            this.g.setRenderingHint(RenderingHints.KEY_ANTIALIASING,
                                   RenderingHints.VALUE_ANTIALIAS_ON);
        }

        /**
         * Apply the colour.
         *
         * @param c the colour
         * @return this session
         */
        Session color(Color c) {
            g.setColor(new java.awt.Color(c.r, c.g, c.b, c.a));
            return this;
        }

        /**
         * Copy the rendered pixels back into the surface.
         */
        void commit() {
            g.dispose();
            System.arraycopy(
                ((java.awt.image.DataBufferInt) image.getRaster().getDataBuffer()).getData(),
                0, surface.pixels, 0, surface.pixels.length);
        }
    }

    // ── SDL_gfx-compatible rasterization ───────────────────────────────────

    /**
     * Set a pixel, honouring the surface's clip rectangle.
     *
     * <p>★ Python parity ★ — the blend is SDL_gfx's
     * {@code _putPixelAlpha}, which for a 32-bit surface computes</p>
     *
     * <pre>{@code
     * R = ((dc & Rmask) + (((((color & Rmask) - (dc & Rmask)) >> Rshift)
     *                       * alpha >> 8) << Rshift)) & Rmask;
     * }</pre>
     *
     * <p>which simplifies to {@code dst + ((src - dst) * alpha >> 8)} per
     * channel — <b>not</b> the premultiplied formula that
     * {@link Surface#blendPixel} uses.</p>
     *
     * @param s    the surface
     * @param argb the colour
     * @param x    the column
     * @param y    the row
     */
    private static void setPixel(Surface s, int argb, int x, int y) {
        if (x < 0 || y < 0 || x >= s.width || y >= s.height) {
            return;
        }
        if (!s.clip.contains(x, y)) {
            return;
        }
        int idx = y * s.stride + x;
        int alpha = (argb >>> 24) & 0xFF;
        if (alpha == 255) {
            s.pixels[idx] = argb;
            return;
        }
        int dst = s.pixels[idx];
        int sr = (argb >>> 16) & 0xFF;
        int sg = (argb >>> 8) & 0xFF;
        int sb = argb & 0xFF;
        int dr = (dst >>> 16) & 0xFF;
        int dg = (dst >>> 8) & 0xFF;
        int db = dst & 0xFF;
        int r = dr + (((sr - dr) * alpha) >> 8);
        int g = dg + (((sg - dg) * alpha) >> 8);
        int b = db + (((sb - db) * alpha) >> 8);
        r = r < 0 ? 0 : (r > 255 ? 255 : r);
        g = g < 0 ? 0 : (g > 255 ? 255 : g);
        b = b < 0 ? 0 : (b > 255 ? 255 : b);
        int da = (dst >>> 24) & 0xFF;
        int a = da + (((alpha - da) * alpha) >> 8);
        a = a < 0 ? 0 : (a > 255 ? 255 : a);
        s.pixels[idx] = (a << 24) | (r << 16) | (g << 8) | b;
    }

    /**
     * Set a pixel with an explicit alpha weight — SDL_gfx's
     * {@code pixelColorWeightNolock}.
     *
     * <p>★ Python parity ★ — SDL_gfx draws an antialiased primitive by
     * scaling the source alpha with the pixel's coverage weight:</p>
     *
     * <pre>{@code
     * a = (color & 0x000000ff);
     * a = ((a * weight) >> 8);
     * pixelColorNolock(dst, x, y, (color & 0xffffff00) | a);
     * }</pre>
     *
     * @param s      the surface
     * @param argb   the colour (alpha in the low byte)
     * @param x      the column
     * @param y      the row
     * @param weight the coverage weight, 0..255
     */
    private static void setPixelWeighted(Surface s, int argb, int x, int y, int weight) {
        if (weight == 0) {
            return;
        }
        int alpha = (argb >>> 24) & 0xFF;
        int weighted = ((alpha * weight) >> 8) & 0xFF;
        setPixel(s, (argb & 0x00FFFFFF) | (weighted << 24), x, y);
    }

    /**
     * Fill a horizontal run of pixels.
     *
     * @param s    the surface
     * @param argb the colour
     * @param x0   the first column
     * @param x1   the last column (inclusive)
     * @param y    the row
     */
    private static void hspan(Surface s, int argb, int x0, int x1, int y) {
        if (x1 < x0) {
            int t = x0; x0 = x1; x1 = t;
        }
        for (int x = x0; x <= x1; x++) {
            setPixel(s, argb, x, y);
        }
    }

    /**
     * Fill a convex polygon using SDL_gfx's scan-line algorithm.
     *
     * <p>★ The edges are drawn with an integer Bresenham line and each row
     * is then filled between the leftmost and rightmost touched pixel —
     * exactly what {@code gfxFilledPolygon} does.</p>
     *
     * @param s    the surface
     * @param argb the colour
     * @param xs   the vertex x coordinates
     * @param ys   the vertex y coordinates
     */
    public static void filledPolygon(Surface s, Color c, int[] xs, int[] ys) {
        int argb = c.argb();
        int n = Math.min(xs.length, ys.length);
        if (n < 3) {
            return;
        }

        // ★ Python parity ★ — direct port of SDL_gfx's
        // {@code gfxFilledPolygonColorMT}: a scan-line filler that computes
        // the intersections in 16.16 fixed point, sorts them and fills
        // between consecutive pairs.
        int miny = ys[0];
        int maxy = ys[0];
        for (int i = 1; i < n; i++) {
            if (ys[i] < miny) {
                miny = ys[i];
            } else if (ys[i] > maxy) {
                maxy = ys[i];
            }
        }

        int[] ints = new int[n];
        for (int y = miny; y <= maxy; y++) {
            int count = 0;
            for (int i = 0; i < n; i++) {
                int ind1 = (i == 0) ? n - 1 : i - 1;
                int ind2 = i;
                int y1 = ys[ind1];
                int y2 = ys[ind2];
                int x1;
                int x2;
                if (y1 < y2) {
                    x1 = xs[ind1];
                    x2 = xs[ind2];
                } else if (y1 > y2) {
                    y2 = ys[ind1];
                    y1 = ys[ind2];
                    x2 = xs[ind1];
                    x1 = xs[ind2];
                } else {
                    continue;
                }
                if (((y >= y1) && (y < y2)) || ((y == maxy) && (y > y1) && (y <= y2))) {
                    ints[count++] = ((65536 * (y - y1)) / (y2 - y1)) * (x2 - x1)
                            + (65536 * x1);
                }
            }
            if (count < 2) {
                continue;
            }
            // SDL_gfx uses `qsort` with `_gfxPrimitivesCompareInt`.
            java.util.Arrays.sort(ints, 0, count);
            for (int i = 0; i < count; i += 2) {
                int xa = ints[i] + 1;
                xa = (xa >> 16) + ((xa & 32768) >> 15);
                int xb = ints[i + 1] - 1;
                xb = (xb >> 16) + ((xb & 32768) >> 15);
                hspan(s, argb, xa, xb, y);
            }
        }
    }

    /**
     * Draw the outline of a polygon using SDL_gfx's antialiased line.
     *
     * <p>★ Python parity ★ — direct port of SDL_gfx's
     * {@code gfxAAPolygonColor}, which draws every edge with
     * {@code _aalineColor(..., draw_endpoint = 0)}: the endpoints are
     * <b>not</b> drawn with full intensity, they are covered by the
     * weighted pixels of the neighbouring segments.</p>
     *
     * @param s    the surface
     * @param argb the colour
     * @param xs   the vertex x coordinates
     * @param ys   the vertex y coordinates
     */
    public static void aapolygon(Surface s, Color c, int[] xs, int[] ys) {
        int argb = c.argb();
        int n = Math.min(xs.length, ys.length);
        if (n < 2) {
            return;
        }
        for (int i = 0; i < n; i++) {
            int j = (i + 1) % n;
            aalineInternal(s, argb, xs[i], ys[i], xs[j], ys[j], false);
        }
    }

    /**
     * SDL_gfx's {@code _aalineColor} — the antialiased line primitive.
     *
     * <p>★ Python parity ★ — the fixed-point accumulator and the
     * {@code (erracc >> intshift) & 255} weighting are reproduced
     * literally; the two pixels of each step receive complementary
     * weights ({@code 255 - wgt} and {@code wgt}).</p>
     *
     * @param s             the surface
     * @param argb          the colour
     * @param x1            the start x
     * @param y1            the start y
     * @param x2            the end x
     * @param y2            the end y
     * @param drawEndpoint  whether the final endpoint is drawn with full
     *                      intensity
     */
    private static void aalineInternal(Surface s, int argb,
                                       int x1, int y1, int x2, int y2,
                                       boolean drawEndpoint) {
        int xx0 = x1;
        int yy0 = y1;
        int xx1 = x2;
        int yy1 = y2;

        // Reorder the points so that yy0 <= yy1.
        if (yy0 > yy1) {
            int tmp = yy0; yy0 = yy1; yy1 = tmp;
            tmp = xx0; xx0 = xx1; xx1 = tmp;
        }

        int dx = xx1 - xx0;
        int dy = yy1 - yy0;

        if (dx == 0) {
            // Vertical line.
            if (drawEndpoint) {
                vline(s, argb, x1, y1, y2);
            } else if (dy > 0) {
                vline(s, argb, x1, yy0, yy0 + dy);
            } else {
                setPixel(s, argb, x1, y1);
            }
            return;
        }
        if (dy == 0) {
            // Horizontal line.
            if (drawEndpoint) {
                hline(s, argb, y1, x1, x2);
            } else if (dx != 0) {
                hline(s, argb, y1, xx0, xx0 + dx);
            } else {
                setPixel(s, argb, x1, y1);
            }
            return;
        }
        if ((dx == dy) && drawEndpoint) {
            // Diagonal line with endpoint.
            bresenhamLine(s, argb, x1, y1, x2, y2);
            return;
        }

        int xdir = 1;
        if (dx >= 0) {
            xdir = 1;
        } else {
            xdir = -1;
            dx = -dx;
        }

        // SDL_gfx uses a 32-bit unsigned fixed point accumulator; the
        // `<< 16` in the `erradj` computation therefore *wraps* at 32 bits.
        long erracc = 0L;
        int intshift = 32 - 8;   // AAbits == 8
        long erradj;

        // The initial pixel is drawn in the foreground colour.
        setPixel(s, argb, x1, y1);

        if (dy > dx) {
            // y-major: X advances every time Y advances one pixel.
            erradj = ((((long) dx << 16) / dy) << 16) & 0xFFFFFFFFL;
            int x0pxdir = xx0 + xdir;
            int remaining = dy;
            while (--remaining > 0) {
                long erracctmp = erracc;
                erracc = (erracc + erradj) & 0xFFFFFFFFL;
                if (erracc <= erracctmp) {
                    // The accumulator rolled over, so X advances.
                    xx0 = x0pxdir;
                    x0pxdir += xdir;
                }
                yy0++;

                int wgt = (int) ((erracc >>> intshift) & 255);
                setPixelWeighted(s, argb, xx0, yy0, 255 - wgt);
                setPixelWeighted(s, argb, x0pxdir, yy0, wgt);
            }
        } else {
            // x-major: Y advances every time X advances one pixel.
            erradj = ((((long) dy << 16) / dx) << 16) & 0xFFFFFFFFL;
            int y0p1 = yy0 + 1;
            int remaining = dx;
            while (--remaining > 0) {
                long erracctmp = erracc;
                erracc = (erracc + erradj) & 0xFFFFFFFFL;
                if (erracc <= erracctmp) {
                    // The accumulator rolled over, so Y advances.
                    yy0 = y0p1;
                    y0p1++;
                }
                xx0 += xdir;

                int wgt = (int) ((erracc >>> intshift) & 255);
                setPixelWeighted(s, argb, xx0, yy0, 255 - wgt);
                setPixelWeighted(s, argb, xx0, y0p1, wgt);
            }
        }

        if (drawEndpoint) {
            // The final pixel is exactly intersected and needs no weighting.
            setPixel(s, argb, x2, y2);
        }
    }

    /**
     * Draw an integer line using Bresenham's algorithm.
     *
     * @param s    the surface
     * @param argb the colour
     * @param x0   the start x
     * @param y0   the start y
     * @param x1   the end x
     * @param y1   the end y
     */
    private static void bresenhamLine(Surface s, int argb,
                                       int x0, int y0, int x1, int y1) {
        int dx = Math.abs(x1 - x0);
        int dy = Math.abs(y1 - y0);
        int sx = x0 < x1 ? 1 : -1;
        int sy = y0 < y1 ? 1 : -1;
        int err = dx - dy;
        while (true) {
            setPixel(s, argb, x0, y0);
            if (x0 == x1 && y0 == y1) {
                break;
            }
            int e2 = 2 * err;
            if (e2 > -dy) {
                err -= dy;
                x0 += sx;
            }
            if (e2 < dx) {
                err += dx;
                y0 += sy;
            }
        }
    }

    /**
     * Fill a circle using SDL_gfx's midpoint algorithm.
     *
     * <p>★ Python parity ★ — direct port of SDL_gfx's
     * {@code gfxFilledCircleColor}: the scan lines are drawn with
     * {@code hlineColor}, and the octant bookkeeping uses SDL_gfx's
     * {@code df} / {@code d_e} / {@code d_se} recurrence.</p>
     *
     * @param s    the surface
     * @param argb the colour
     * @param cx   the centre x
     * @param cy   the centre y
     * @param r    the radius
     */
    public static void filledCircle(Surface s, Color c, int cx, int cy, int r) {
        int argb = c.argb();
        if (r < 0) {
            return;
        }
        if (r == 0) {
            setPixel(s, argb, cx, cy);
            return;
        }

        int curX = 0;
        int curY = r;
        int oldCx = 0xffff;
        int oldCy = 0xffff;
        int df = 1 - r;
        int dE = 3;
        int dSE = -2 * r + 5;

        do {
            int xpcx = cx + curX;
            int xmcx = cx - curX;
            int xpcy = cx + curY;
            int xmcy = cx - curY;

            if (oldCy != curY) {
                if (curY > 0) {
                    int ypcy = cy + curY;
                    int ymcy = cy - curY;
                    hspan(s, argb, xmcx, xpcx, ypcy);
                    hspan(s, argb, xmcx, xpcx, ymcy);
                } else {
                    hspan(s, argb, xmcx, xpcx, cy);
                }
                oldCy = curY;
            }
            if (oldCx != curX) {
                if (curX != curY) {
                    if (curX > 0) {
                        int ypcx = cy + curX;
                        int ymcx = cy - curX;
                        hspan(s, argb, xmcy, xpcy, ymcx);
                        hspan(s, argb, xmcy, xpcy, ypcx);
                    } else {
                        hspan(s, argb, xmcy, xpcy, cy);
                    }
                }
                oldCx = curX;
            }

            if (df < 0) {
                df += dE;
                dE += 2;
                dSE += 2;
            } else {
                df += dSE;
                dE += 2;
                dSE += 4;
                curY--;
            }
            curX++;
        } while (curX <= curY);
    }

    /**
     * Draw the outline of a circle using SDL_gfx's antialiased ellipse.
     *
     * <p>★ Python parity ★ — direct port of SDL_gfx's
     * {@code gfxAACircleColor}, which delegates to
     * {@code gfxAAEllipseColor}: a midpoint walk that emits eight
     * antialiased pixels per step, each with a coverage weight derived
     * from the distance to the ideal curve.</p>
     *
     * @param s    the surface
     * @param argb the colour
     * @param cx   the centre x
     * @param cy   the centre y
     * @param r    the radius
     */
    public static void aacircle(Surface s, Color c, int cx, int cy, int r) {
        int argb = c.argb();
        if (r < 0) {
            return;
        }
        if (r == 0) {
            setPixel(s, argb, cx, cy);
            return;
        }
        aaEllipse(s, argb, cx, cy, r, r);
    }

    /**
     * SDL_gfx's {@code gfxAAEllipseColor} — the antialiased ellipse.
     *
     * @param s    the surface
     * @param argb the colour
     * @param x    the centre x
     * @param y    the centre y
     * @param rx   the x radius
     * @param ry   the y radius
     */
    private static void aaEllipse(Surface s, int argb, int x, int y, int rx, int ry) {
        if (rx == 0) {
            vline(s, argb, x, y - ry, y + ry);
            return;
        }
        if (ry == 0) {
            hline(s, argb, y, x - rx, x + rx);
            return;
        }

        int a2 = rx * rx;
        int b2 = ry * ry;

        int ds = 2 * a2;
        int dt = 2 * b2;

        int xc2 = 2 * x;
        int yc2 = 2 * y;

        double sab = Math.sqrt((double) (a2 + b2));
        int dxt = (int) Math.rint((double) a2 / sab);

        int t = 0;
        int sAcc = -2 * a2 * ry;
        int d = 0;

        int xp = x;
        int yp = y - ry;

        // The four "end points".
        setPixel(s, argb, xp, yp);
        setPixel(s, argb, xc2 - xp, yp);
        setPixel(s, argb, xp, yc2 - yp);
        setPixel(s, argb, xc2 - xp, yc2 - yp);

        for (int i = 1; i <= dxt; i++) {
            xp--;
            d += t - b2;

            int ys;
            if (d >= 0) {
                ys = yp - 1;
            } else if ((d - sAcc - a2) > 0) {
                if ((2 * d - sAcc - a2) >= 0) {
                    ys = yp + 1;
                } else {
                    ys = yp;
                    yp++;
                    d -= sAcc + a2;
                    sAcc += ds;
                }
            } else {
                yp++;
                ys = yp + 1;
                d -= sAcc + a2;
                sAcc += ds;
            }
            t -= dt;

            // Calculate the alpha.
            float cp;
            if (sAcc != 0) {
                cp = (float) Math.abs(d) / (float) Math.abs(sAcc);
                if (cp > 1.0f) {
                    cp = 1.0f;
                }
            } else {
                cp = 1.0f;
            }

            int weight = (int) (cp * 255);
            int iweight = 255 - weight;

            // Upper half.
            int xx = xc2 - xp;
            setPixelWeighted(s, argb, xp, yp, iweight);
            setPixelWeighted(s, argb, xx, yp, iweight);
            setPixelWeighted(s, argb, xp, ys, weight);
            setPixelWeighted(s, argb, xx, ys, weight);

            // Lower half.
            int yy = yc2 - yp;
            setPixelWeighted(s, argb, xp, yy, iweight);
            setPixelWeighted(s, argb, xx, yy, iweight);

            yy = yc2 - ys;
            setPixelWeighted(s, argb, xp, yy, weight);
            setPixelWeighted(s, argb, xx, yy, weight);
        }

        int dyt = (int) Math.rint((double) b2 / sab);

        for (int i = 1; i <= dyt; i++) {
            yp++;
            d -= sAcc + a2;

            int xs;
            if (d <= 0) {
                xs = xp + 1;
            } else if ((d + t - b2) < 0) {
                if ((2 * d + t - b2) <= 0) {
                    xs = xp - 1;
                } else {
                    xs = xp;
                    xp--;
                    d += t - b2;
                    t -= dt;
                }
            } else {
                xp--;
                xs = xp - 1;
                d += t - b2;
                t -= dt;
            }
            sAcc += ds;

            float cp;
            if (t != 0) {
                cp = (float) Math.abs(d) / (float) Math.abs(t);
                if (cp > 1.0f) {
                    cp = 1.0f;
                }
            } else {
                cp = 1.0f;
            }

            int weight = (int) (cp * 255);
            int iweight = 255 - weight;

            // Left half.
            int xx = xc2 - xp;
            int yy = yc2 - yp;
            setPixelWeighted(s, argb, xp, yp, iweight);
            setPixelWeighted(s, argb, xx, yp, iweight);
            setPixelWeighted(s, argb, xp, yy, iweight);
            setPixelWeighted(s, argb, xx, yy, iweight);

            // Right half.
            xx = xc2 - xs;
            setPixelWeighted(s, argb, xs, yp, weight);
            setPixelWeighted(s, argb, xx, yp, weight);
            setPixelWeighted(s, argb, xs, yy, weight);
            setPixelWeighted(s, argb, xx, yy, weight);
        }
    }

    public static Rect aacircle(Surface s, Color c, Rect center, int r) {
        aacircle(s, c, center.centerx(), center.centery(), r);
        return new Rect(center.x - r, center.y - r, 2 * r + 1, 2 * r + 1);
    }

    public static Rect aaellipse(Surface s, Color c, Rect r) {
        Session sess = new Session(s);
        sess.color(c);
        sess.g.drawOval(r.x, r.y, r.width, r.height);
        sess.commit();
        return new Rect(r);
    }

    public static Rect filledEllipse(Surface s, Color c, Rect r) {
        Session sess = new Session(s);
        sess.color(c);
        sess.g.fillOval(r.x, r.y, r.width + 1, r.height + 1);
        sess.commit();
        return new Rect(r);
    }

    public static Rect filledArc(Surface s, Color c, Rect r,
                                  int startAngle, int arcAngle) {
        Session sess = new Session(s);
        sess.color(c);
        sess.g.fillArc(r.x, r.y, r.width + 1, r.height + 1,
                  -startAngle, -arcAngle);
        sess.commit();
        return new Rect(r);
    }

    public static Rect aaarc(Surface s, Color c, Rect r,
                              int startAngle, int arcAngle) {
        Session sess = new Session(s);
        sess.color(c);
        sess.g.drawArc(r.x, r.y, r.width, r.height, -startAngle, -arcAngle);
        sess.commit();
        return new Rect(r);
    }

    public static void aaline(Surface s, Color c, int x0, int y0, int x1, int y1) {
        Session sess = new Session(s);
        sess.color(c);
        sess.g.setRenderingHint(RenderingHints.KEY_STROKE_CONTROL,
                                RenderingHints.VALUE_STROKE_PURE);
        sess.g.drawLine(x0, y0, x1, y1);
        sess.commit();
    }

    /**
     * Draw a vertical line, as Python's {@code gfxdraw.vline}.
     *
     * @param s the surface
     * @param c the colour
     * @param x the column
     * @param y0 the first row
     * @param y1 the last row
     */
    public static void vline(Surface s, Color c, int x, int y0, int y1) {
        vline(s, c.argb(), x, y0, y1);
    }

    /**
     * Draw a vertical line — the argb-level overload used internally.
     *
     * @param s    the surface
     * @param argb the colour
     * @param x    the column
     * @param y0   the first row
     * @param y1   the last row
     */
    private static void vline(Surface s, int argb, int x, int y0, int y1) {
        if (y1 < y0) {
            int t = y0; y0 = y1; y1 = t;
        }
        for (int y = y0; y <= y1; y++) {
            setPixel(s, argb, x, y);
        }
    }

    /**
     * Draw a horizontal line, as Python's {@code gfxdraw.hline}.
     *
     * @param s the surface
     * @param c the colour
     * @param y the row
     * @param x0 the first column
     * @param x1 the last column
     */
    public static void hline(Surface s, Color c, int y, int x0, int x1) {
        hline(s, c.argb(), y, x0, x1);
    }

    /**
     * Draw a horizontal line — the argb-level overload used internally.
     *
     * @param s    the surface
     * @param argb the colour
     * @param y    the row
     * @param x0   the first column
     * @param x1   the last column
     */
    private static void hline(Surface s, int argb, int y, int x0, int x1) {
        if (x1 < x0) {
            int t = x0; x0 = x1; x1 = t;
        }
        for (int x = x0; x <= x1; x++) {
            setPixel(s, argb, x, y);
        }
    }

    /** Render a textured polygon (u,v must match xs.length). */
    public static void texturedPolygon(Surface s, Surface texture,
                                       int[] xs, int[] ys,
                                       int[] us, int[] vs,
                                       int texWidth, int texHeight) {
        BufferedImage texImg = texture.toBufferedImage();
        BufferedImage canvas = s.toBufferedImage();
        java.awt.TexturePaint paint = new java.awt.TexturePaint(
            texImg, new java.awt.Rectangle(0, 0, texWidth, texHeight));
        Graphics2D g = canvas.createGraphics();
        g.setPaint(paint);
        java.awt.geom.Path2D path = new java.awt.geom.Path2D.Double();
        path.moveTo(xs[0], ys[0]);
        for (int i = 1; i < xs.length; i++) path.lineTo(xs[i], ys[i]);
        path.closePath();
        g.fill(path);
        // Copy back to surface pixels.
        System.arraycopy(
            ((java.awt.image.DataBufferInt) canvas.getRaster().getDataBuffer()).getData(),
            0, s.pixels, 0, s.pixels.length);
        g.dispose();
    }
}
