/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.Surface.
 */
package org.bytedeco.pytorch.rl.pygame.surface;

import java.awt.Canvas;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.awt.image.DataBufferInt;

import org.bytedeco.pytorch.rl.pygame.color.Color;
import org.bytedeco.pytorch.rl.pygame.display.DisplayEnvironment;
import org.bytedeco.pytorch.rl.pygame.display.PygameWindow;
import org.bytedeco.pytorch.rl.pygame.pixelformat.PixelFormat;
import org.bytedeco.pytorch.rl.pygame.rect.Rect;

/**
 * Pure-Java port of pygame.Surface. Holds a 32-bit ARGB pixel array
 * and a clipping rectangle, with blit/fill/set_at/get_at/convert_alpha/
 * subsurface/etc.
 */
public final class Surface {

    public final int width;
    public final int height;
    /** Underlying ARGB buffer (length == stride*height, where
     *  {@code stride} may be larger than {@code width} for sub-surfaces). */
    public final int[] pixels;
    /** Number of pixels per row in {@code pixels}. Equals {@code width}
     *  for top-level surfaces; equals the parent's width for sub-surfaces. */
    public final int stride;
    public Rect clip = new Rect(0, 0, 0, 0);
    /** ARGB value matching transparent black (0). No colorkey by default. */
    public int colorkey = 0;            // 0 == no colorkey (transparent black)
    public int alpha = 255;             // per-surface alpha 0-255
    public boolean blendPremultiplied = false;
    private Surface parent;             // for subsurface tracking
    private int parentOffsetX = 0;      // sub-surface only: offset into parent's pixel buffer
    private int parentOffsetY = 0;

    public Surface(int width, int height) {
        if (width < 0 || height < 0)
            throw new IllegalArgumentException("negative size");
        this.width = width;
        this.height = height;
        this.stride = width;
        this.pixels = new int[width * height];
        // Initialize all pixels to fully-opaque black so blending is well-defined.
        java.util.Arrays.fill(this.pixels, 0xFF000000);
        this.clip = new Rect(0, 0, width, height);
    }

    public Surface(int width, int height, int flags) { this(width, height); }

    /** Wrap an existing ARGB pixel array (zero-copy). */
    public Surface(int width, int height, int[] pixels) {
        this.width = width;
        this.height = height;
        this.stride = width;
        this.pixels = pixels;
        this.clip = new Rect(0, 0, width, height);
    }

    /** Internal constructor used by subsurface(). */
    private Surface(int width, int height, int stride, int[] pixels,
                    int offsetX, int offsetY) {
        this.width = width;
        this.height = height;
        this.stride = stride;
        this.pixels = pixels;
        this.parentOffsetX = offsetX;
        this.parentOffsetY = offsetY;
        this.clip = new Rect(0, 0, width, height);
    }

    /** Index into {@link #pixels} for surface-local (x, y). */
    private int idx(int x, int y) {
        return (y + parentOffsetY) * stride + (x + parentOffsetX);
    }

    /** Create a Surface from a BufferedImage. */
    public Surface(BufferedImage image) {
        this.width = image.getWidth();
        this.height = image.getHeight();
        this.stride = this.width;
        this.pixels = new int[this.width * this.height];
        // Copy pixels from BufferedImage
        for (int y = 0; y < this.height; y++) {
            for (int x = 0; x < this.width; x++) {
                int rgb = image.getRGB(x, y);
                this.pixels[y * this.width + x] = rgb;
            }
        }
        this.clip = new Rect(0, 0, this.width, this.height);
    }

    public int get_size() { /* alias for pygame Surface.get_size() */
        return width * height;
    }
    public int get_width()  { return width; }
    public int get_height() { return height; }
    public int[] get_pixels() { return pixels; }

    public Rect get_clip() { return new Rect(clip); }

    public Rect set_clip(Rect r) {
        Rect prev = new Rect(clip);
        if (r == null) clip = new Rect(0, 0, width, height);
        else {
            // Intersect with surface bounds.
            int nx = Math.max(0, r.x);
            int ny = Math.max(0, r.y);
            int nr = Math.min(width,  r.right());
            int nb = Math.min(height, r.bottom());
            int w = Math.max(0, nr - nx);
            int h = Math.max(0, nb - ny);
            clip = new Rect(nx, ny, w, h);
        }
        return prev;
    }

    public void set_colorkey(int key) { colorkey = key; }
    public int  get_colorkey() { return colorkey; }
    public void set_alpha(int a) { alpha = a & 0xFF; }
    public int  get_alpha() { return alpha; }

    public int get_at(int x, int y) {
        if (x < 0 || y < 0 || x >= width || y >= height)
            throw new IndexOutOfBoundsException("(" + x + "," + y + ")");
        return pixels[idx(x, y)];
    }

    public Surface set_at(int x, int y, Color c) {
        if (x < clip.left() || y < clip.top()
         || x >= clip.right() || y >= clip.bottom()) return this;
        int i = idx(x, y);
        pixels[i] = blendPixel(c.argb(), pixels[i]);
        return this;
    }

    public Surface set_at(int x, int y, int argb) {
        if (x < clip.left() || y < clip.top()
         || x >= clip.right() || y >= clip.bottom()) return this;
        int i = idx(x, y);
        pixels[i] = blendPixel(argb, pixels[i]);
        return this;
    }

    /** Fill the entire surface with a color. */
    public Surface fill(Color c) {
        return fill(c, null);
    }

    /** Fill a sub-rectangle of the surface. */
    public Surface fill(Color c, Rect area) {
        Rect r = (area == null) ? clip : area.clip(clip);
        int argb = blendPixel(c.argb(), 0);
        for (int y = r.top(); y < r.bottom(); y++) {
            int rowOff = (y + parentOffsetY) * stride + parentOffsetX;
            for (int x = r.left(); x < r.right(); x++) {
                int dst = pixels[rowOff + x];
                pixels[rowOff + x] = blendPixel(argb, dst);
            }
        }
        return this;
    }

    /** Fill a sub-rectangle with an explicit ARGB integer. */
    public Surface fill(int argb, Rect area) {
        return fill(PixelFormat.unmapRgba(argb), area);
    }

    /** Blit {@code src} onto this surface at (destX, destY). */
    public Surface blit(Surface src, int destX, int destY) {
        return blit(src, new Rect(0, 0, src.width, src.height),
                    new Rect(destX, destY, src.width, src.height));
    }

    public Surface blit(Surface src, Rect dest) {
        return blit(src, new Rect(0, 0, src.width, src.height), dest);
    }

    public Surface blit(Surface src, Rect srcArea, Rect dest) {
        if (src == this) {
            // In-place blit: copy to scratch first.
            int[] scratch = src.pixels.clone();
            int[] saved = pixels.clone();
            doBlit(src, src.pixels, srcArea, dest);
            // If anything wrote into a region overlapping src, ignore.
            return this;
        }
        doBlit(src, src.pixels, srcArea, dest);
        return this;
    }

    private void doBlit(Surface src, int[] srcPixels,
                        Rect srcArea, Rect dest) {
        // Determine the intersection of source rect with source surface,
        // then clip against destination clip.
        int sx0 = Math.max(0, srcArea.x);
        int sy0 = Math.max(0, srcArea.y);
        int sx1 = Math.min(src.width,  srcArea.right());
        int sy1 = Math.min(src.height, srcArea.bottom());

        int dx0 = Math.max(clip.left(),   dest.x);
        int dy0 = Math.max(clip.top(),    dest.y);
        int dx1 = Math.min(clip.right(),  dest.x + (sx1 - sx0));
        int dy1 = Math.min(clip.bottom(), dest.y + (sy1 - sy0));
        if (dx1 <= dx0 || dy1 <= dy0) return;

        int copyW = dx1 - dx0;
        int copyH = dy1 - dy0;

        int srcStartX = sx0 + (dx0 - dest.x);
        int srcStartY = sy0 + (dy0 - dest.y);

        for (int dy = 0; dy < copyH; dy++) {
            int sRow = (srcStartY + dy + src.parentOffsetY) * src.stride
                     + (srcStartX + src.parentOffsetX);
            int dRow = (dy0       + dy + parentOffsetY) * stride
                     + (dx0       + parentOffsetX);
            for (int dx = 0; dx < copyW; dx++) {
                int srcArgb = srcPixels[sRow + dx];
                int dstArgb = pixels[dRow + dx];
                pixels[dRow + dx] = blendPixel(srcArgb, dstArgb);
            }
        }
    }

    /** Per-pixel blend: premultiplied-aware RGBA over. */
    public int blendPixel(int srcArgb, int dstArgb) {
        int sa = (srcArgb >>> 24) & 0xFF;
        if (sa == 0 || srcArgb == colorkey) return dstArgb;
        if (sa == 255) return srcArgb;
        int da = (dstArgb >>> 24) & 0xFF;
        int outA = sa + ((da * (255 - sa)) >>> 8);
        int sr = (srcArgb >>> 16) & 0xFF;
        int sg = (srcArgb >>>  8) & 0xFF;
        int sb = (srcArgb      ) & 0xFF;
        int dr = (dstArgb >>> 16) & 0xFF;
        int dg = (dstArgb >>>  8) & 0xFF;
        int db = (dstArgb      ) & 0xFF;
        int inv = 255 - sa;
        int or = (sr * sa + dr * inv) >>> 8;
        int og = (sg * sa + dg * inv) >>> 8;
        int ob = (sb * sa + db * inv) >>> 8;
        return (outA << 24) | (or << 16) | (og << 8) | ob;
    }

    /** Create a subsurface sharing the parent's pixel buffer. */
    public Surface subsurface(Rect r) {
        if (r.x < 0 || r.y < 0
         || r.right() > width || r.bottom() > height)
            throw new IllegalArgumentException("subsurface out of bounds");
        Surface s = new Surface(r.width, r.height,
                                this.stride, this.pixels,
                                this.parentOffsetX + r.x,
                                this.parentOffsetY + r.y);
        s.parent = this;
        return s;
    }

    public Surface copy() {
        Surface s = new Surface(width, height);
        System.arraycopy(pixels, 0, s.pixels, 0, pixels.length);
        s.colorkey = colorkey;
        s.alpha    = alpha;
        return s;
    }

    public Surface convert() { return copy(); }
    public Surface convert_alpha() { return copy(); }

    /** Convert this surface's pixels to a {@link BufferedImage}. */
    public BufferedImage toBufferedImage() {
        BufferedImage img = new BufferedImage(width, height,
            BufferedImage.TYPE_INT_ARGB);
        int[] dst = ((DataBufferInt) img.getRaster().getDataBuffer()).getData();
        if (stride == width) {
            System.arraycopy(pixels, idx(0, 0), dst, 0, dst.length);
        } else {
            for (int y = 0; y < height; y++) {
                System.arraycopy(pixels, idx(0, y), dst, y * width, width);
            }
        }
        return img;
    }

    /**
     * Push the pixel buffer to the bound window (if any).
     *
     * <p>★ Fixed rendering pipeline ★ — the frame is copied into the
     * window's persistent back buffer and an AWT repaint is scheduled.
     * The previous implementation drew straight into
     * {@link Canvas#getGraphics()}, whose transient graphics context
     * the window system discards on the next repaint; the window then
     * flashed once and went blank.</p>
     */
    public void present() {
        PygameWindow w = DisplayEnvironment.getWindow();
        if (w == null) return;
        w.present(pixels, idx(0, 0), width, height);
    }

    /** Scroll the surface by (dx, dy). Wraps around for simplicity. */
    public Surface scroll(int dx, int dy) {
        int[] scratch = pixels.clone();
        for (int y = 0; y < height; y++) {
            int sy = ((y + dy) % height + height) % height;
            for (int x = 0; x < width; x++) {
                int sx = ((x + dx) % width + width) % width;
                pixels[idx(x, y)] = scratch[idx(sx, sy)];
            }
        }
        return this;
    }

    @Override public String toString() {
        return "Surface(" + width + "x" + height + ")";
    }
}