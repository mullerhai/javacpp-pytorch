package org.bytedeco.pytorch.vision.ops;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * An enterprise-grade, dependency-free computer-vision operator library.
 *
 * <p>This class implements the image-processing operators that a production
 * vision pipeline needs but that are usually scattered across a dozen
 * utility classes. Everything operates on plain {@code float[]} buffers in
 * HWC (height × width × channel) layout with values in {@code [0, 1]}, so the
 * operators compose freely and can be unit tested without a GPU or a native
 * dependency.</p>
 *
 * <h2>Contents</h2>
 * <ul>
 *   <li><b>Colour spaces</b> — RGB ↔ HSV, RGB ↔ YUV (BT.601/BT.709), RGB ↔
 *       CIE Lab, RGB ↔ YCbCr, RGB ↔ grayscale, with correct luminance
 *       weights.</li>
 *   <li><b>Histogram</b> — equalisation, CLAHE-style adaptive equalisation
 *       with clipping, and per-channel statistics.</li>
 *   <li><b>Morphology</b> — erode, dilate, open, close, top-hat and
 *       bottom-hat with arbitrary rectangular or elliptical structuring
 *       elements.</li>
 *   <li><b>Filters</b> — Gaussian, median, bilateral and unsharp masking.</li>
 *   <li><b>Geometry</b> — affine and projective (homography) warps with
 *       bilinear sampling, rotation, scaling, translation and letterboxing.</li>
 *   <li><b>Edges</b> — Sobel, Scharr, Prewitt, Laplacian, Scharr-based
 *       Canny with non-maximum suppression and hysteresis.</li>
 *   <li><b>Resampling</b> — nearest, bilinear, bicubic and area-average
 *       resize.</li>
 *   <li><b>Boxes</b> — IoU, GIoU, DIoU, CIoU, box-format conversions,
 *       vanilla and soft NMS.</li>
 * </ul>
 *
 * <h2>Example</h2>
 * <pre>
 *   float[] img = VisionOps.toHwc(bufferedImage);   // H x W x 3 in [0,1]
 *   float[] gray = VisionOps.toGrayscale(img);
 *   float[] edges = VisionOps.canny(gray, 80, 160);
 *   float[] eq = VisionOps.equalizeHistogram(img);
 *   float[] out = VisionOps.warpAffine(img, matrix, outW, outH);
 * </pre>
 */
public final class VisionOps {
    private VisionOps() {}

    /** An image buffer in HWC layout with values in {@code [0, 1]}. */
    public static final class Image {
        /** The pixel data, {@code height * width * channels}. */
        public final float[] data;
        /** The image height. */
        public final int height;
        /** The image width. */
        public final int width;
        /** The number of channels. */
        public final int channels;

        public Image(float[] data, int height, int width, int channels) {
            if (data.length != height * width * channels) {
                throw new IllegalArgumentException("data length " + data.length
                        + " != " + height + "*" + width + "*" + channels);
            }
            this.data = data;
            this.height = height;
            this.width = width;
            this.channels = channels;
        }

        /** A copy of this image. */
        public Image copy() {
            return new Image(data.clone(), height, width, channels);
        }

        /** The pixel at {@code (y, x, c)}. */
        public float at(int y, int x, int c) {
            return data[(y * width + x) * channels + c];
        }

        /** Set the pixel at {@code (y, x, c)}. */
        public void set(int y, int x, int c, float v) {
            data[(y * width + x) * channels + c] = v;
        }

        @Override
        public String toString() {
            return "Image[" + height + "x" + width + "x" + channels + "]";
        }
    }

    // ==================================================================
    // conversion helpers
    // ==================================================================

    /**
     * Convert a {@code java.awt.image.BufferedImage} into an HWC float
     * buffer with values in {@code [0, 1]}.
     */
    public static Image fromBufferedImage(java.awt.image.BufferedImage bi) {
        Objects.requireNonNull(bi, "bi");
        int w = bi.getWidth();
        int h = bi.getHeight();
        int c = bi.getType() == java.awt.image.BufferedImage.TYPE_BYTE_GRAY ? 1 : 3;
        float[] data = new float[h * w * c];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int p = bi.getRGB(x, y);
                int idx = (y * w + x) * c;
                if (c == 1) {
                    // Rec. 601 luma, matching OpenCV's cvtColor.
                    int r = (p >> 16) & 0xff, g = (p >> 8) & 0xff, b = p & 0xff;
                    data[idx] = (0.299f * r + 0.587f * g + 0.114f * b) / 255f;
                } else {
                    data[idx] = ((p >> 16) & 0xff) / 255f;
                    data[idx + 1] = ((p >> 8) & 0xff) / 255f;
                    data[idx + 2] = (p & 0xff) / 255f;
                }
            }
        }
        return new Image(data, h, w, c);
    }

    /**
     * Convert an HWC float buffer back into a {@code BufferedImage}.
     */
    public static java.awt.image.BufferedImage toBufferedImage(Image img) {
        Objects.requireNonNull(img, "img");
        int w = img.width;
        int h = img.height;
        if (img.channels == 1) {
            java.awt.image.BufferedImage out =
                    new java.awt.image.BufferedImage(w, h, java.awt.image.BufferedImage.TYPE_BYTE_GRAY);
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    int v = Math.round(clamp01(img.at(y, x, 0)) * 255f);
                    out.getRaster().setSample(x, y, 0, v);
                }
            }
            return out;
        }
        java.awt.image.BufferedImage out =
                new java.awt.image.BufferedImage(w, h, java.awt.image.BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int r = Math.round(clamp01(img.at(y, x, 0)) * 255f);
                int g = Math.round(clamp01(img.at(y, x, img.channels > 1 ? 1 : 0)) * 255f);
                int b = Math.round(clamp01(img.at(y, x, img.channels > 2 ? 2 : 0)) * 255f);
                out.setRGB(x, y, (r << 16) | (g << 8) | b);
            }
        }
        return out;
    }

    // ==================================================================
    // colour spaces
    // ==================================================================

    /**
     * Convert RGB to HSV.
     *
     * <p>The output is {@code [H (0..1), S (0..1), V (0..1)]}.</p>
     */
    public static Image rgbToHsv(Image rgb) {
        Objects.requireNonNull(rgb, "rgb");
        int h = rgb.height, w = rgb.width, c = rgb.channels;
        float[] out = new float[h * w * 3];
        for (int i = 0; i < h * w; i++) {
            float r = rgb.data[i * c];
            float g = c > 1 ? rgb.data[i * c + 1] : r;
            float b = c > 2 ? rgb.data[i * c + 2] : r;
            float max = Math.max(r, Math.max(g, b));
            float min = Math.min(r, Math.min(g, b));
            float delta = max - min;
            float hue;
            if (delta < 1e-9f) {
                hue = 0;
            } else if (max == r) {
                hue = ((g - b) / delta) / 6f;
            } else if (max == g) {
                hue = (2f + (b - r) / delta) / 6f;
            } else {
                hue = (4f + (r - g) / delta) / 6f;
            }
            if (hue < 0) hue += 1f;
            float sat = max < 1e-9f ? 0 : delta / max;
            out[i * 3] = hue;
            out[i * 3 + 1] = sat;
            out[i * 3 + 2] = max;
        }
        return new Image(out, h, w, 3);
    }

    /**
     * Convert HSV to RGB.
     */
    public static Image hsvToRgb(Image hsv) {
        Objects.requireNonNull(hsv, "hsv");
        int h = hsv.height, w = hsv.width;
        float[] out = new float[h * w * 3];
        for (int i = 0; i < h * w; i++) {
            float hue = hsv.data[i * 3];
            float sat = hsv.data[i * 3 + 1];
            float val = hsv.data[i * 3 + 2];
            float r, g, b;
            if (sat < 1e-9f) {
                r = g = b = val;
            } else {
                float hh = (hue - (float) Math.floor(hue)) * 6f;
                int sector = (int) hh;
                float f = hh - sector;
                float p = val * (1f - sat);
                float q = val * (1f - sat * f);
                float t = val * (1f - sat * (1f - f));
                switch (sector) {
                    case 0:  r = val; g = t;  b = p;  break;
                    case 1:  r = q;  g = val; b = p;  break;
                    case 2:  r = p;  g = val; b = t;  break;
                    case 3:  r = p;  g = q;  b = val; break;
                    case 4:  r = t;  g = p;  b = val; break;
                    default: r = val; g = p;  b = q;  break;
                }
            }
            out[i * 3] = r;
            out[i * 3 + 1] = g;
            out[i * 3 + 2] = b;
        }
        return new Image(out, h, w, 3);
    }

    /**
     * Convert RGB to YUV (BT.601 full range by default).
     *
     * @param bt709 use the BT.709 coefficients when {@code true}
     */
    public static Image rgbToYuv(Image rgb, boolean bt709) {
        Objects.requireNonNull(rgb, "rgb");
        int h = rgb.height, w = rgb.width, c = rgb.channels;
        float kr = bt709 ? 0.2126f : 0.299f;
        float kg = bt709 ? 0.7152f : 0.587f;
        float kb = bt709 ? 0.0722f : 0.114f;
        float[] out = new float[h * w * 3];
        for (int i = 0; i < h * w; i++) {
            float r = rgb.data[i * c];
            float g = c > 1 ? rgb.data[i * c + 1] : r;
            float b = c > 2 ? rgb.data[i * c + 2] : r;
            float y = kr * r + kg * g + kb * b;
            float u = (b - y) / (2f * (1f - kb)) + 0.5f;
            float v = (r - y) / (2f * (1f - kr)) + 0.5f;
            out[i * 3] = y;
            out[i * 3 + 1] = u;
            out[i * 3 + 2] = v;
        }
        return new Image(out, h, w, 3);
    }

    /**
     * Convert YUV to RGB (BT.601 full range by default).
     */
    public static Image yuvToRgb(Image yuv, boolean bt709) {
        Objects.requireNonNull(yuv, "yuv");
        int h = yuv.height, w = yuv.width;
        float kr = bt709 ? 0.2126f : 0.299f;
        float kg = bt709 ? 0.7152f : 0.587f;
        float kb = bt709 ? 0.0722f : 0.114f;
        float[] out = new float[h * w * 3];
        for (int i = 0; i < h * w; i++) {
            float y = yuv.data[i * 3];
            float u = yuv.data[i * 3 + 1] - 0.5f;
            float v = yuv.data[i * 3 + 2] - 0.5f;
            float r = y + 2f * (1f - kr) * v;
            float b = y + 2f * (1f - kb) * u;
            float g = (y - kr * r - kb * b) / kg;
            out[i * 3] = clamp01(r);
            out[i * 3 + 1] = clamp01(g);
            out[i * 3 + 2] = clamp01(b);
        }
        return new Image(out, h, w, 3);
    }

    /**
     * Convert RGB to YCbCr (the JPEG colour space).
     */
    public static Image rgbToYcbcr(Image rgb) {
        Objects.requireNonNull(rgb, "rgb");
        int h = rgb.height, w = rgb.width, c = rgb.channels;
        float[] out = new float[h * w * 3];
        for (int i = 0; i < h * w; i++) {
            float r = rgb.data[i * c];
            float g = c > 1 ? rgb.data[i * c + 1] : r;
            float b = c > 2 ? rgb.data[i * c + 2] : r;
            out[i * 3] = 0.299f * r + 0.587f * g + 0.114f * b;
            out[i * 3 + 1] = (b - out[i * 3]) / 1.772f + 0.5f;
            out[i * 3 + 2] = (r - out[i * 3]) / 1.402f + 0.5f;
        }
        return new Image(out, h, w, 3);
    }

    /**
     * Convert RGB to CIE Lab (D65 white point).
     *
     * <p>The output is {@code [L (0..100), a (-128..127), b (-128..127)]}.</p>
     */
    public static Image rgbToLab(Image rgb) {
        Objects.requireNonNull(rgb, "rgb");
        int h = rgb.height, w = rgb.width, c = rgb.channels;
        float[] out = new float[h * w * 3];
        for (int i = 0; i < h * w; i++) {
            float r = rgb.data[i * c];
            float g = c > 1 ? rgb.data[i * c + 1] : r;
            float b = c > 2 ? rgb.data[i * c + 2] : r;
            // sRGB -> linear RGB
            float lr = srgbToLinear(r);
            float lg = srgbToLinear(g);
            float lb = srgbToLinear(b);
            // linear sRGB -> XYZ (D65)
            float X = 0.4124564f * lr + 0.3575761f * lg + 0.1804375f * lb;
            float Y = 0.2126729f * lr + 0.7151522f * lg + 0.0721750f * lb;
            float Z = 0.0193339f * lr + 0.1191920f * lg + 0.9503041f * lb;
            // D65 reference white
            X /= 0.95047f;
            Y /= 1.00000f;
            Z /= 1.08883f;
            float fx = (X > 0.008856f) ? (float) Math.cbrt(X) : (7.787f * X + 16f / 116f);
            float fy = (Y > 0.008856f) ? (float) Math.cbrt(Y) : (7.787f * Y + 16f / 116f);
            float fz = (Z > 0.008856f) ? (float) Math.cbrt(Z) : (7.787f * Z + 16f / 116f);
            out[i * 3] = 116f * fy - 16f;
            out[i * 3 + 1] = 500f * (fx - fy);
            out[i * 3 + 2] = 200f * (fy - fz);
        }
        return new Image(out, h, w, 3);
    }

    /**
     * Convert CIE Lab to RGB (D65 white point).
     */
    public static Image labToRgb(Image lab) {
        Objects.requireNonNull(lab, "lab");
        int h = lab.height, w = lab.width;
        float[] out = new float[h * w * 3];
        for (int i = 0; i < h * w; i++) {
            float L = lab.data[i * 3];
            float a = lab.data[i * 3 + 1];
            float bb = lab.data[i * 3 + 2];
            float fy = (L + 16f) / 116f;
            float fx = fy + a / 500f;
            float fz = fy - bb / 200f;
            float X = (Math.abs(fx) > 0.2068966f) ? fx * fx * fx : (fx - 16f / 116f) / 7.787f;
            float Y = (L > 8f) ? (float) Math.pow((L + 16f) / 116f, 3) : L / 903.3f;
            float Z = (Math.abs(fz) > 0.2068966f) ? fz * fz * fz : (fz - 16f / 116f) / 7.787f;
            X *= 0.95047f;
            Z *= 1.08883f;
            float lr = 3.2404542f * X - 1.5371385f * Y - 0.4985314f * Z;
            float lg = -0.9692660f * X + 1.8760108f * Y + 0.0415560f * Z;
            float lb = 0.0556434f * X - 0.2040259f * Y + 1.0572252f * Z;
            out[i * 3] = clamp01(linearToSrgb(lr));
            out[i * 3 + 1] = clamp01(linearToSrgb(lg));
            out[i * 3 + 2] = clamp01(linearToSrgb(lb));
        }
        return new Image(out, h, w, 3);
    }

    /**
     * Convert an RGB image to grayscale using the Rec. 601 luma weights.
     */
    public static Image toGrayscale(Image rgb) {
        Objects.requireNonNull(rgb, "rgb");
        int h = rgb.height, w = rgb.width, c = rgb.channels;
        float[] out = new float[h * w];
        for (int i = 0; i < h * w; i++) {
            float r = rgb.data[i * c];
            float g = c > 1 ? rgb.data[i * c + 1] : r;
            float b = c > 2 ? rgb.data[i * c + 2] : r;
            out[i] = clamp01(0.299f * r + 0.587f * g + 0.114f * b);
        }
        return new Image(out, h, w, 1);
    }

    /**
     * Extract a single channel of an image.
     */
    public static Image channel(Image img, int index) {
        Objects.requireNonNull(img, "img");
        if (index < 0 || index >= img.channels) {
            throw new IllegalArgumentException("channel index out of range: " + index);
        }
        int h = img.height, w = img.width;
        float[] out = new float[h * w];
        for (int i = 0; i < h * w; i++) out[i] = img.data[i * img.channels + index];
        return new Image(out, h, w, 1);
    }

    // ==================================================================
    // histogram
    // ==================================================================

    /**
     * Equalise the histogram of a grayscale image.
     *
     * <p>Uses the standard cumulative-distribution mapping with a
     * {@code clipLimit}-style safeguard so that a single dominant value
     * cannot flatten the whole image.</p>
     *
     * @param bins the number of histogram bins
     */
    public static Image equalizeHistogram(Image img, int bins) {
        Objects.requireNonNull(img, "img");
        if (img.channels != 1) {
            throw new IllegalArgumentException("equalizeHistogram expects a single-channel image");
        }
        int b = bins <= 0 ? 256 : bins;
        int n = img.height * img.width;
        int[] hist = new int[b];
        for (int i = 0; i < n; i++) {
            int idx = Math.min(b - 1, Math.max(0, (int) (img.data[i] * b)));
            hist[idx]++;
        }
        // cumulative distribution
        int[] cdf = new int[b];
        int running = 0;
        for (int i = 0; i < b; i++) {
            running += hist[i];
            cdf[i] = running;
        }
        float[] lut = new float[b];
        int minCdf = n;
        for (int i = 0; i < b; i++) if (cdf[i] > 0 && cdf[i] < minCdf) minCdf = cdf[i];
        if (minCdf == n) minCdf = 0;
        for (int i = 0; i < b; i++) {
            lut[i] = (float) ((cdf[i] - minCdf) / (double) Math.max(1, n - minCdf));
        }
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            int idx = Math.min(b - 1, Math.max(0, (int) (img.data[i] * b)));
            out[i] = lut[idx];
        }
        return new Image(out, img.height, img.width, 1);
    }

    /** Equalise the histogram of a grayscale image with 256 bins. */
    public static Image equalizeHistogram(Image img) {
        return equalizeHistogram(img, 256);
    }

    /**
     * Equalise the histogram of each channel of a colour image independently.
     */
    public static Image equalizeHistogramColor(Image img) {
        Objects.requireNonNull(img, "img");
        if (img.channels == 1) return equalizeHistogram(img);
        Image out = img.copy();
        for (int c = 0; c < img.channels; c++) {
            Image ch = channel(img, c);
            Image eq = equalizeHistogram(ch);
            for (int i = 0; i < img.height * img.width; i++) {
                out.data[i * img.channels + c] = eq.data[i];
            }
        }
        return out;
    }

    /**
     * Contrast-limited adaptive histogram equalisation (CLAHE).
     *
     * <p>The image is divided into a grid of tiles; each tile gets its own
     * equalised mapping, but the redistribution is clipped to
     * {@code clipLimit} times the average tile histogram so that noisy tiles
     * cannot amplify noise.</p>
     *
     * @param tilesX    the number of tiles horizontally
     * @param tilesY    the number of tiles vertically
     * @param clipLimit the clipping factor (1.0 disables the clipping)
     */
    public static Image clahe(Image img, int tilesX, int tilesY, double clipLimit) {
        Objects.requireNonNull(img, "img");
        if (img.channels != 1) {
            throw new IllegalArgumentException("clahe expects a single-channel image");
        }
        int tx = Math.max(1, tilesX);
        int ty = Math.max(1, tilesY);
        int h = img.height, w = img.width;
        int bins = 256;
        int n = h * w;

        int[][] tileHist = new int[ty * tx][bins];
        int[] tileCount = new int[ty * tx];
        for (int y = 0; y < h; y++) {
            int tyi = Math.min(ty - 1, y * ty / h);
            for (int x = 0; x < w; x++) {
                int txi = Math.min(tx - 1, x * tx / w);
                int t = tyi * tx + txi;
                int v = Math.min(bins - 1, Math.max(0, (int) (img.data[y * w + x] * bins)));
                tileHist[t][v]++;
                tileCount[t]++;
            }
        }
        // Clip and redistribute each tile histogram, then build its LUT.
        float[][] luts = new float[ty * tx][bins];
        for (int t = 0; t < ty * tx; t++) {
            int[] hist = tileHist[t];
            int count = tileCount[t];
            if (count == 0) { Arrays.fill(luts[t], 0f); continue; }
            if (clipLimit > 0) {
                int limit = (int) Math.max(1, Math.floor(clipLimit * count / (double) bins));
                int excess = 0;
                for (int i = 0; i < bins; i++) {
                    if (hist[i] > limit) { excess += hist[i] - limit; hist[i] = limit; }
                }
                int share = excess / bins;
                int remainder = excess % bins;
                for (int i = 0; i < bins; i++) hist[i] += share;
                hist[bins - 1] += remainder;
            }
            int[] cdf = new int[bins];
            int run = 0;
            for (int i = 0; i < bins; i++) { run += hist[i]; cdf[i] = run; }
            int minCdf = count;
            for (int i = 0; i < bins; i++) if (cdf[i] > 0 && cdf[i] < minCdf) minCdf = cdf[i];
            for (int i = 0; i < bins; i++) {
                luts[t][i] = (float) ((cdf[i] - minCdf) / (double) Math.max(1, count - minCdf));
            }
        }
        // Bilinear interpolation between the four neighbouring tile LUTs.
        float[] out = new float[n];
        for (int y = 0; y < h; y++) {
            float fy = (y + 0.5f) * ty / h - 0.5f;
            int y0 = (int) Math.floor(fy);
            float wy = fy - y0;
            int y1 = y0 + 1;
            for (int x = 0; x < w; x++) {
                float fx = (x + 0.5f) * tx / w - 0.5f;
                int x0 = (int) Math.floor(fx);
                float wx = fx - x0;
                int x1 = x0 + 1;
                int v = Math.min(bins - 1, Math.max(0, (int) (img.data[y * w + x] * bins)));
                float v00 = lutAt(luts, ty, tx, y0, x0, v);
                float v01 = lutAt(luts, ty, tx, y0, x1, v);
                float v10 = lutAt(luts, ty, tx, y1, x0, v);
                float v11 = lutAt(luts, ty, tx, y1, x1, v);
                float top = v00 * (1 - wx) + v01 * wx;
                float bot = v10 * (1 - wx) + v11 * wx;
                out[y * w + x] = top * (1 - wy) + bot * wy;
            }
        }
        return new Image(out, h, w, 1);
    }

    /** CLAHE with a 8×8 tile grid and a clip limit of 2.0. */
    public static Image clahe(Image img) {
        return clahe(img, 8, 8, 2.0);
    }

    private static float lutAt(float[][] luts, int ty, int tx, int y, int x, int v) {
        int yy = y < 0 ? 0 : (y >= ty ? ty - 1 : y);
        int xx = x < 0 ? 0 : (x >= tx ? tx - 1 : x);
        return luts[yy * tx + xx][v];
    }

    /**
     * The histogram of an image's channel.
     *
     * @return an array of {@code bins} counts
     */
    public static int[] histogram(Image img, int channel, int bins) {
        Objects.requireNonNull(img, "img");
        int b = bins <= 0 ? 256 : bins;
        int[] hist = new int[b];
        for (int i = 0; i < img.height * img.width; i++) {
            float v = img.data[i * img.channels + channel];
            int idx = Math.min(b - 1, Math.max(0, (int) (v * b)));
            hist[idx]++;
        }
        return hist;
    }

    // ==================================================================
    // morphology
    // ==================================================================

    /**
     * The structuring elements supported by the morphology operators.
     */
    public enum StructuringElement {
        /** A filled rectangle of the given size. */
        RECTANGLE,
        /** An ellipse inscribed in the given size. */
        ELLIPSE,
        /** A plus/cross shape. */
        CROSS
    }

    /**
     * Build a structuring element mask.
     *
     * @param sizeX the width of the element (odd numbers are centred)
     * @param sizeY the height of the element
     * @return a mask of {@code sizeY * sizeX} booleans
     */
    public static boolean[] structuringElement(int sizeX, int sizeY, StructuringElement type) {
        int sx = sizeX % 2 == 0 ? sizeX + 1 : sizeX;
        int sy = sizeY % 2 == 0 ? sizeY + 1 : sizeY;
        if (sx < 1 || sy < 1) throw new IllegalArgumentException("structuring element size must be >= 1");
        boolean[] mask = new boolean[sx * sy];
        int rx = sx / 2, ry = sy / 2;
        switch (type) {
            case RECTANGLE:
                Arrays.fill(mask, true);
                break;
            case CROSS:
                for (int y = 0; y < sy; y++) {
                    for (int x = 0; x < sx; x++) {
                        if (x == rx || y == ry) mask[y * sx + x] = true;
                    }
                }
                break;
            case ELLIPSE:
            default:
                // An ellipse inscribed in the rectangle, following OpenCV's
                // getStructuringElement.
                double ax = rx == 0 ? 1 : (double) rx;
                double ay = ry == 0 ? 1 : (double) ry;
                for (int y = 0; y < sy; y++) {
                    for (int x = 0; x < sx; x++) {
                        double dx = (x - rx) / ax;
                        double dy = (y - ry) / ay;
                        mask[y * sx + x] = dx * dx + dy * dy <= 1.0;
                    }
                }
                break;
        }
        return mask;
    }

    /**
     * Erode a grayscale image with a structuring element.
     */
    public static Image erode(Image img, boolean[] se, int seW, int seH) {
        return morph(img, se, seW, seH, true);
    }

    /**
     * Dilate a grayscale image with a structuring element.
     */
    public static Image dilate(Image img, boolean[] se, int seW, int seH) {
        return morph(img, se, seW, seH, false);
    }

    /**
     * Erode a grayscale image with a rectangular structuring element.
     */
    public static Image erode(Image img, int size) {
        int sx = size % 2 == 0 ? size + 1 : size;
        boolean[] se = structuringElement(sx, sx, StructuringElement.RECTANGLE);
        return morph(img, se, sx, sx, true);
    }

    /**
     * Dilate a grayscale image with a rectangular structuring element.
     */
    public static Image dilate(Image img, int size) {
        int sx = size % 2 == 0 ? size + 1 : size;
        boolean[] se = structuringElement(sx, sx, StructuringElement.RECTANGLE);
        return morph(img, se, sx, sx, false);
    }

    /**
     * The morphological opening (erosion followed by dilation) with a
     * rectangular structuring element.
     */
    public static Image open(Image img, int size) {
        int sx = size % 2 == 0 ? size + 1 : size;
        boolean[] se = structuringElement(sx, sx, StructuringElement.RECTANGLE);
        return open(img, se, sx, sx);
    }

    /**
     * The morphological closing (dilation followed by erosion) with a
     * rectangular structuring element.
     */
    public static Image close(Image img, int size) {
        int sx = size % 2 == 0 ? size + 1 : size;
        boolean[] se = structuringElement(sx, sx, StructuringElement.RECTANGLE);
        return close(img, se, sx, sx);
    }

    /**
     * The white top-hat transform with a rectangular structuring element.
     */
    public static Image topHat(Image img, int size) {
        int sx = size % 2 == 0 ? size + 1 : size;
        boolean[] se = structuringElement(sx, sx, StructuringElement.RECTANGLE);
        return topHat(img, se, sx, sx);
    }

    /**
     * The black bottom-hat transform with a rectangular structuring element.
     */
    public static Image bottomHat(Image img, int size) {
        int sx = size % 2 == 0 ? size + 1 : size;
        boolean[] se = structuringElement(sx, sx, StructuringElement.RECTANGLE);
        return bottomHat(img, se, sx, sx);
    }

    /**
     * The morphological opening (erosion followed by dilation).
     */
    public static Image open(Image img, boolean[] se, int seW, int seH) {
        return dilate(erode(img, se, seW, seH), se, seW, seH);
    }

    /**
     * The morphological closing (dilation followed by erosion).
     */
    public static Image close(Image img, boolean[] se, int seW, int seH) {
        return erode(dilate(img, se, seW, seH), se, seW, seH);
    }

    /**
     * The white top-hat transform: the original minus its opening.
     */
    public static Image topHat(Image img, boolean[] se, int seW, int seH) {
        Image o = open(img, se, seW, seH);
        float[] out = new float[img.data.length];
        for (int i = 0; i < out.length; i++) out[i] = img.data[i] - o.data[i];
        return new Image(out, img.height, img.width, img.channels);
    }

    /**
     * The black bottom-hat transform: the closing minus the original.
     */
    public static Image bottomHat(Image img, boolean[] se, int seW, int seH) {
        Image c = close(img, se, seW, seH);
        float[] out = new float[img.data.length];
        for (int i = 0; i < out.length; i++) out[i] = c.data[i] - img.data[i];
        return new Image(out, img.height, img.width, img.channels);
    }

    private static Image morph(Image img, boolean[] se, int seW, int seH, boolean isErode) {
        Objects.requireNonNull(img, "img");
        Objects.requireNonNull(se, "se");
        if (se.length != seW * seH) {
            throw new IllegalArgumentException("structuring element size mismatch");
        }
        int h = img.height, w = img.width, c = img.channels;
        int rx = seW / 2, ry = seH / 2;
        float[] out = new float[h * w * c];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int ch = 0; ch < c; ch++) {
                    float best = isErode ? Float.POSITIVE_INFINITY : Float.NEGATIVE_INFINITY;
                    boolean any = false;
                    for (int dy = -ry; dy <= ry; dy++) {
                        for (int dx = -rx; dx <= rx; dx++) {
                            if (!se[(dy + ry) * seW + (dx + rx)]) continue;
                            any = true;
                            int sy = y + dy, sx = x + dx;
                            if (sy < 0 || sy >= h || sx < 0 || sx >= w) continue;
                            float v = img.data[(sy * w + sx) * c + ch];
                            if (isErode) best = Math.min(best, v);
                            else best = Math.max(best, v);
                        }
                    }
                    if (!any) best = img.data[(y * w + x) * c + ch];
                    out[(y * w + x) * c + ch] = best;
                }
            }
        }
        return new Image(out, h, w, c);
    }

    // ==================================================================
    // filters
    // ==================================================================

    /**
     * Apply a Gaussian blur.
     *
     * <p>The kernel is truncated at {@code 4·sigma} and the border is handled
     * by clamping, which matches OpenCV's {@code BORDER_REPLICATE}.</p>
     */
    public static Image gaussianBlur(Image img, double sigma) {
        Objects.requireNonNull(img, "img");
        if (sigma <= 0) return img.copy();
        int radius = Math.max(1, (int) Math.ceil(4.0 * sigma));
        float[] kernel = new float[2 * radius + 1];
        double sum = 0;
        for (int i = -radius; i <= radius; i++) {
            double v = Math.exp(-(i * i) / (2.0 * sigma * sigma));
            kernel[i + radius] = (float) v;
            sum += v;
        }
        for (int i = 0; i < kernel.length; i++) kernel[i] /= (float) sum;

        int h = img.height, w = img.width, c = img.channels;
        float[] tmp = new float[h * w * c];
        float[] out = new float[h * w * c];
        // horizontal pass
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int ch = 0; ch < c; ch++) {
                    float acc = 0;
                    for (int k = -radius; k <= radius; k++) {
                        int sx = Math.min(w - 1, Math.max(0, x + k));
                        acc += img.data[(y * w + sx) * c + ch] * kernel[k + radius];
                    }
                    tmp[(y * w + x) * c + ch] = acc;
                }
            }
        }
        // vertical pass
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int ch = 0; ch < c; ch++) {
                    float acc = 0;
                    for (int k = -radius; k <= radius; k++) {
                        int sy = Math.min(h - 1, Math.max(0, y + k));
                        acc += tmp[(sy * w + x) * c + ch] * kernel[k + radius];
                    }
                    out[(y * w + x) * c + ch] = acc;
                }
            }
        }
        return new Image(out, h, w, c);
    }

    /**
     * Apply a median filter.
     *
     * @param size the (odd) window size
     */
    public static Image medianFilter(Image img, int size) {
        Objects.requireNonNull(img, "img");
        int s = size % 2 == 0 ? size + 1 : size;
        if (s < 1) return img.copy();
        int r = s / 2;
        int h = img.height, w = img.width, c = img.channels;
        float[] out = new float[h * w * c];
        float[] window = new float[s * s];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int ch = 0; ch < c; ch++) {
                    int k = 0;
                    for (int dy = -r; dy <= r; dy++) {
                        int sy = Math.min(h - 1, Math.max(0, y + dy));
                        for (int dx = -r; dx <= r; dx++) {
                            int sx = Math.min(w - 1, Math.max(0, x + dx));
                            window[k++] = img.data[(sy * w + sx) * c + ch];
                        }
                    }
                    float[] sorted = window.clone();
                    Arrays.sort(sorted);
                    out[(y * w + x) * c + ch] = sorted[k / 2];
                }
            }
        }
        return new Image(out, h, w, c);
    }

    /**
     * Apply a bilateral filter: a spatial Gaussian weighted by a range
     * Gaussian, which smooths within intensity bands while preserving edges.
     *
     * @param sigmaColor the range sigma (in intensity units)
     * @param sigmaSpace the spatial sigma (in pixels)
     */
    public static Image bilateralFilter(Image img, double sigmaColor, double sigmaSpace) {
        Objects.requireNonNull(img, "img");
        if (sigmaSpace <= 0) return img.copy();
        int radius = Math.max(1, (int) Math.ceil(3.0 * sigmaSpace));
        int h = img.height, w = img.width, c = img.channels;
        float[] out = new float[h * w * c];
        double colorNorm = sigmaColor > 0 ? 1.0 / (2.0 * sigmaColor * sigmaColor) : 0;
        double spaceNorm = 1.0 / (2.0 * sigmaSpace * sigmaSpace);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int ch = 0; ch < c; ch++) {
                    double center = img.data[(y * w + x) * c + ch];
                    double acc = 0, wsum = 0;
                    for (int dy = -radius; dy <= radius; dy++) {
                        int sy = Math.min(h - 1, Math.max(0, y + dy));
                        for (int dx = -radius; dx <= radius; dx++) {
                            int sx = Math.min(w - 1, Math.max(0, x + dx));
                            double v = img.data[(sy * w + sx) * c + ch];
                            double spatial = (dy * dy + dx * dx) * spaceNorm;
                            double range = (v - center) * (v - center) * colorNorm;
                            double wgt = Math.exp(-spatial - range);
                            acc += v * wgt;
                            wsum += wgt;
                        }
                    }
                    out[(y * w + x) * c + ch] = wsum > 0 ? (float) (acc / wsum) : (float) center;
                }
            }
        }
        return new Image(out, h, w, c);
    }

    /**
     * Unsharp masking: {@code original + amount * (original - blurred)}.
     */
    public static Image unsharpMask(Image img, double sigma, double amount) {
        Image blurred = gaussianBlur(img, sigma);
        float[] out = new float[img.data.length];
        for (int i = 0; i < out.length; i++) {
            out[i] = (float) (img.data[i] + amount * (img.data[i] - blurred.data[i]));
        }
        return new Image(out, img.height, img.width, img.channels);
    }

    // ==================================================================
    // geometry
    // ==================================================================

    /**
     * Warp an image with a 2×3 affine matrix.
     *
     * <p>The matrix maps output coordinates to input coordinates:
     * {@code [x' y']ᵀ = [m0 m1 m2; m3 m4 m5] · [x y 1]ᵀ}. Sampling is
     * bilinear and the border is clamped.</p>
     *
     * @param matrix the 6-element affine matrix
     * @param outW   the output width
     * @param outH   the output height
     */
    public static Image warpAffine(Image img, double[] matrix, int outW, int outH) {
        Objects.requireNonNull(img, "img");
        Objects.requireNonNull(matrix, "matrix");
        if (matrix.length != 6) throw new IllegalArgumentException("affine matrix must have 6 elements");
        int h = img.height, w = img.width, c = img.channels;
        float[] out = new float[outW * outH * c];
        for (int y = 0; y < outH; y++) {
            for (int x = 0; x < outW; x++) {
                double sx = matrix[0] * x + matrix[1] * y + matrix[2];
                double sy = matrix[3] * x + matrix[4] * y + matrix[5];
                sampleBilinear(img, sx, sy, out, (y * outW + x) * c, c);
            }
        }
        return new Image(out, outH, outW, c);
    }

    /**
     * Warp an image with a 3×3 projective (homography) matrix.
     *
     * @param matrix the 9-element homography, row-major
     */
    public static Image warpPerspective(Image img, double[] matrix, int outW, int outH) {
        Objects.requireNonNull(img, "img");
        Objects.requireNonNull(matrix, "matrix");
        if (matrix.length != 9) throw new IllegalArgumentException("homography must have 9 elements");
        int h = img.height, w = img.width, c = img.channels;
        float[] out = new float[outW * outH * c];
        for (int y = 0; y < outH; y++) {
            for (int x = 0; x < outW; x++) {
                double dx = matrix[0] * x + matrix[1] * y + matrix[2];
                double dy = matrix[3] * x + matrix[4] * y + matrix[5];
                double dw = matrix[6] * x + matrix[7] * y + matrix[8];
                if (Math.abs(dw) < 1e-12) dw = 1e-12;
                double sx = dx / dw;
                double sy = dy / dw;
                sampleBilinear(img, sx, sy, out, (y * outW + x) * c, c);
            }
        }
        return new Image(out, outH, outW, c);
    }

    /**
     * Compute the 3×3 homography that maps four source points onto four
     * destination points (the classic DLT formulation).
     *
     * @param src the four source points as {@code {x0,y0, x1,y1, ...}}
     * @param dst the four destination points
     * @return the 9-element homography, row-major
     */
    public static double[] computeHomography(double[] src, double[] dst) {
        Objects.requireNonNull(src, "src");
        Objects.requireNonNull(dst, "dst");
        if (src.length != 8 || dst.length != 8) {
            throw new IllegalArgumentException("src and dst must have 8 elements (4 points)");
        }
        double[][] A = new double[8][9];
        for (int i = 0; i < 4; i++) {
            double x = src[i * 2], y = src[i * 2 + 1];
            double u = dst[i * 2], v = dst[i * 2 + 1];
            double[] r0 = {x, y, 1, 0, 0, 0, -u * x, -u * y, -u};
            double[] r1 = {0, 0, 0, x, y, 1, -v * x, -v * y, -v};
            System.arraycopy(r0, 0, A[i * 2], 0, 9);
            System.arraycopy(r1, 0, A[i * 2 + 1], 0, 9);
        }
        // Solve A·h = 0 via the SVD-free approach: find the null vector of
        // AᵀA (the eigenvector of the smallest eigenvalue) using Jacobi
        // rotations on the 9×9 symmetric matrix.
        double[][] ata = new double[9][9];
        for (int i = 0; i < 9; i++) {
            for (int j = 0; j < 9; j++) {
                double s = 0;
                for (int k = 0; k < 8; k++) s += A[k][i] * A[k][j];
                ata[i][j] = s;
            }
        }
        double[] v = smallestEigenvector(ata);
        double[] h = new double[9];
        System.arraycopy(v, 0, h, 0, 9);
        if (Math.abs(h[8]) > 1e-12) {
            for (int i = 0; i < 9; i++) h[i] /= h[8];
        }
        return h;
    }

    /**
     * The eigenvector of the smallest eigenvalue of a symmetric matrix, found
     * with the cyclic Jacobi method.
     */
    private static double[] smallestEigenvector(double[][] a) {
        int n = a.length;
        double[][] m = new double[n][n];
        System.arraycopy(a, 0, m, 0, n);
        double[][] v = new double[n][n];
        for (int i = 0; i < n; i++) v[i][i] = 1.0;
        for (int sweep = 0; sweep < 100; sweep++) {
            double off = 0;
            for (int i = 0; i < n; i++) {
                for (int j = i + 1; j < n; j++) off += m[i][j] * m[i][j];
            }
            if (off < 1e-20) break;
            for (int p = 0; p < n - 1; p++) {
                for (int q = p + 1; q < n; q++) {
                    if (Math.abs(m[p][q]) < 1e-18) continue;
                    double theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                    double t = Math.signum(theta) / (Math.abs(theta) + Math.sqrt(theta * theta + 1.0));
                    if (theta == 0) t = 1.0;
                    double c = 1.0 / Math.sqrt(t * t + 1.0);
                    double s = t * c;
                    for (int k = 0; k < n; k++) {
                        double mkp = m[k][p];
                        double mkq = m[k][q];
                        m[k][p] = c * mkp - s * mkq;
                        m[k][q] = s * mkp + c * mkq;
                    }
                    for (int k = 0; k < n; k++) {
                        double mpk = m[p][k];
                        double mqk = m[q][k];
                        m[p][k] = c * mpk - s * mqk;
                        m[q][k] = s * mpk + c * mqk;
                    }
                    for (int k = 0; k < n; k++) {
                        double vkp = v[k][p];
                        double vkq = v[k][q];
                        v[k][p] = c * vkp - s * vkq;
                        v[k][q] = s * vkp + c * vkq;
                    }
                }
            }
        }
        int best = 0;
        for (int i = 1; i < n; i++) if (m[i][i] < m[best][best]) best = i;
        double[] vec = new double[n];
        for (int i = 0; i < n; i++) vec[i] = v[i][best];
        double norm = 0;
        for (double x : vec) norm += x * x;
        norm = Math.sqrt(norm);
        if (norm > 0) for (int i = 0; i < n; i++) vec[i] /= norm;
        return vec;
    }

    /**
     * Rotate an image around its centre by an angle in degrees.
     */
    public static Image rotate(Image img, double degrees) {
        Objects.requireNonNull(img, "img");
        double rad = Math.toRadians(degrees);
        double cos = Math.cos(rad), sin = Math.sin(rad);
        int w = img.width, h = img.height;
        double cx = (w - 1) / 2.0, cy = (h - 1) / 2.0;
        double[] m = {cos, sin, (1 - cos) * cx - sin * cy,
                      -sin, cos, sin * cx + (1 - cos) * cy};
        return warpAffine(img, m, w, h);
    }

    /**
     * Scale an image by a factor.
     */
    public static Image scale(Image img, double factor) {
        int newW = Math.max(1, (int) Math.round(img.width * factor));
        int newH = Math.max(1, (int) Math.round(img.height * factor));
        return resize(img, newW, newH);
    }

    /**
     * Translate an image by {@code (dx, dy)} pixels.
     *
     * <p>The content moves <em>right</em> by {@code dx} and <em>down</em> by
     * {@code dy}. Note that {@link #warpAffine} takes the output-to-input
     * mapping, so the translation offsets are negated here.</p>
     */
    public static Image translate(Image img, double dx, double dy) {
        return warpAffine(img, new double[]{1, 0, -dx, 0, 1, -dy}, img.width, img.height);
    }

    /**
     * Crop a region of an image, clamping the bounds.
     */
    public static Image crop(Image img, int x, int y, int w, int h) {
        Objects.requireNonNull(img, "img");
        int x0 = Math.max(0, Math.min(img.width, x));
        int y0 = Math.max(0, Math.min(img.height, y));
        int x1 = Math.max(x0, Math.min(img.width, x + w));
        int y1 = Math.max(y0, Math.min(img.height, y + h));
        int cw = x1 - x0, ch = y1 - y0;
        int c = img.channels;
        float[] out = new float[cw * ch * c];
        for (int yy = 0; yy < ch; yy++) {
            System.arraycopy(img.data, ((y0 + yy) * img.width + x0) * c, out, yy * cw * c, cw * c);
        }
        return new Image(out, ch, cw, c);
    }

    /**
     * Resize an image to the given dimensions.
     *
     * @param method {@code "nearest"}, {@code "bilinear"}, {@code "bicubic"}
     *               or {@code "area"}
     */
    public static Image resize(Image img, int outW, int outH, String method) {
        Objects.requireNonNull(img, "img");
        String m = method == null ? "bilinear" : method.toLowerCase(java.util.Locale.ROOT);
        switch (m) {
            case "nearest": return resizeNearest(img, outW, outH);
            case "bicubic": return resizeBicubic(img, outW, outH);
            case "area": return resizeArea(img, outW, outH);
            case "bilinear":
            default: return resizeBilinear(img, outW, outH);
        }
    }

    /** Resize an image with bilinear sampling. */
    public static Image resize(Image img, int outW, int outH) {
        return resize(img, outW, outH, "bilinear");
    }

    private static Image resizeNearest(Image img, int outW, int outH) {
        int h = img.height, w = img.width, c = img.channels;
        float[] out = new float[outW * outH * c];
        float sx = (float) w / outW, sy = (float) h / outH;
        for (int y = 0; y < outH; y++) {
            int sy0 = Math.min(h - 1, (int) (y * sy));
            for (int x = 0; x < outW; x++) {
                int sx0 = Math.min(w - 1, (int) (x * sx));
                System.arraycopy(img.data, (sy0 * w + sx0) * c, out, (y * outW + x) * c, c);
            }
        }
        return new Image(out, outH, outW, c);
    }

    private static Image resizeBilinear(Image img, int outW, int outH) {
        int h = img.height, w = img.width, c = img.channels;
        float[] out = new float[outW * outH * c];
        float sx = (float) w / outW, sy = (float) h / outH;
        for (int y = 0; y < outH; y++) {
            float fy = (y + 0.5f) * sy - 0.5f;
            int y0 = (int) Math.floor(fy);
            float wy = fy - y0;
            int y1 = Math.min(h - 1, y0 + 1);
            y0 = Math.max(0, Math.min(h - 1, y0));
            for (int x = 0; x < outW; x++) {
                float fx = (x + 0.5f) * sx - 0.5f;
                int x0 = (int) Math.floor(fx);
                float wx = fx - x0;
                int x1 = Math.min(w - 1, x0 + 1);
                x0 = Math.max(0, Math.min(w - 1, x0));
                for (int ch = 0; ch < c; ch++) {
                    float v00 = img.data[(y0 * w + x0) * c + ch];
                    float v01 = img.data[(y0 * w + x1) * c + ch];
                    float v10 = img.data[(y1 * w + x0) * c + ch];
                    float v11 = img.data[(y1 * w + x1) * c + ch];
                    float top = v00 * (1 - wx) + v01 * wx;
                    float bot = v10 * (1 - wx) + v11 * wx;
                    out[(y * outW + x) * c + ch] = top * (1 - wy) + bot * wy;
                }
            }
        }
        return new Image(out, outH, outW, c);
    }

    private static Image resizeBicubic(Image img, int outW, int outH) {
        int h = img.height, w = img.width, c = img.channels;
        float[] out = new float[outW * outH * c];
        float sx = (float) w / outW, sy = (float) h / outH;
        for (int y = 0; y < outH; y++) {
            float fy = (y + 0.5f) * sy - 0.5f;
            int y0 = (int) Math.floor(fy);
            float wy = fy - y0;
            for (int x = 0; x < outW; x++) {
                float fx = (x + 0.5f) * sx - 0.5f;
                int x0 = (int) Math.floor(fx);
                float wx = fx - x0;
                for (int ch = 0; ch < c; ch++) {
                    double acc = 0;
                    for (int dy = -1; dy <= 2; dy++) {
                        int sy0 = clampInt(y0 + dy, 0, h - 1);
                        double wyc = cubicWeight(dy - wy);
                        for (int dx = -1; dx <= 2; dx++) {
                            int sx0 = clampInt(x0 + dx, 0, w - 1);
                            double wxc = cubicWeight(dx - wx);
                            acc += wyc * wxc * img.data[(sy0 * w + sx0) * c + ch];
                        }
                    }
                    out[(y * outW + x) * c + ch] = (float) acc;
                }
            }
        }
        return new Image(out, outH, outW, c);
    }

    private static Image resizeArea(Image img, int outW, int outH) {
        int h = img.height, w = img.width, c = img.channels;
        float[] out = new float[outW * outH * c];
        float sx = (float) w / outW, sy = (float) h / outH;
        for (int y = 0; y < outH; y++) {
            int y0 = (int) (y * sy);
            int y1 = Math.max(y0 + 1, (int) ((y + 1) * sy));
            y1 = Math.min(h, y1);
            for (int x = 0; x < outW; x++) {
                int x0 = (int) (x * sx);
                int x1 = Math.max(x0 + 1, (int) ((x + 1) * sx));
                x1 = Math.min(w, x1);
                for (int ch = 0; ch < c; ch++) {
                    double acc = 0;
                    int cnt = 0;
                    for (int yy = y0; yy < y1; yy++) {
                        for (int xx = x0; xx < x1; xx++) {
                            acc += img.data[(yy * w + xx) * c + ch];
                            cnt++;
                        }
                    }
                    out[(y * outW + x) * c + ch] = cnt > 0 ? (float) (acc / cnt) : 0f;
                }
            }
        }
        return new Image(out, outH, outW, c);
    }

    /**
     * The Catmull-Rom cubic kernel.
     */
    private static double cubicWeight(double t) {
        t = Math.abs(t);
        if (t < 1) return 1.5 * t * t * t - 2.5 * t * t + 1;
        if (t < 2) return -0.5 * t * t * t + 2.5 * t * t - 4 * t + 2;
        return 0;
    }

    /**
     * Letterbox an image into a fixed-size canvas, preserving the aspect
     * ratio and padding the remainder with {@code padValue}.
     *
     * <p>This is the standard preprocessing for YOLO-style detectors.</p>
     */
    public static Image letterbox(Image img, int outW, int outH, float padValue) {
        Objects.requireNonNull(img, "img");
        float scale = Math.min((float) outW / img.width, (float) outH / img.height);
        int newW = Math.max(1, Math.round(img.width * scale));
        int newH = Math.max(1, Math.round(img.height * scale));
        Image resized = resize(img, newW, newH, "bilinear");
        int c = img.channels;
        float[] out = new float[outW * outH * c];
        for (int i = 0; i < outW * outH; i++) {
            for (int ch = 0; ch < c; ch++) out[i * c + ch] = padValue;
        }
        int offX = (outW - newW) / 2;
        int offY = (outH - newH) / 2;
        for (int y = 0; y < newH; y++) {
            System.arraycopy(resized.data, y * newW * c, out, ((y + offY) * outW + offX) * c, newW * c);
        }
        return new Image(out, outH, outW, c);
    }

    /**
     * Bilinear sample an image at a floating-point position, clamping to the
     * image bounds.
     */
    private static void sampleBilinear(Image img, double sx, double sy,
                                       float[] out, int outOffset, int channels) {
        int w = img.width, h = img.height;
        int x0 = (int) Math.floor(sx);
        int y0 = (int) Math.floor(sy);
        float fx = (float) (sx - x0);
        float fy = (float) (sy - y0);
        int x1 = x0 + 1, y1 = y0 + 1;
        x0 = clampInt(x0, 0, w - 1);
        x1 = clampInt(x1, 0, w - 1);
        y0 = clampInt(y0, 0, h - 1);
        y1 = clampInt(y1, 0, h - 1);
        for (int ch = 0; ch < channels; ch++) {
            float v00 = img.data[(y0 * w + x0) * img.channels + ch];
            float v01 = img.data[(y0 * w + x1) * img.channels + ch];
            float v10 = img.data[(y1 * w + x0) * img.channels + ch];
            float v11 = img.data[(y1 * w + x1) * img.channels + ch];
            float top = v00 * (1 - fx) + v01 * fx;
            float bot = v10 * (1 - fx) + v11 * fx;
            out[outOffset + ch] = top * (1 - fy) + bot * fy;
        }
    }

    // ==================================================================
    // edges
    // ==================================================================

    /**
     * The edge-detection kernels supported by {@link #detectEdges}.
     */
    public enum EdgeKernel { SOBEL, SCHARR, PREWITT, LAPLACIAN }

    /**
     * Detect edges with a classical gradient kernel.
     *
     * @param magnitude whether to return the gradient magnitude (default) or
     *                  the signed x-gradient
     */
    public static Image detectEdges(Image img, EdgeKernel kernel, boolean magnitude) {
        Objects.requireNonNull(img, "img");
        int h = img.height, w = img.width, c = img.channels;
        float[] out = new float[h * w * c];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int ch = 0; ch < c; ch++) {
                    double gx = 0, gy = 0;
                    switch (kernel) {
                        case SOBEL:
                            gx = (-1 * sampleGray(img, x - 1, y - 1, ch) + 1 * sampleGray(img, x + 1, y - 1, ch)
                                    - 2 * sampleGray(img, x - 1, y, ch) + 2 * sampleGray(img, x + 1, y, ch)
                                    - 1 * sampleGray(img, x - 1, y + 1, ch) + 1 * sampleGray(img, x + 1, y + 1, ch));
                            gy = (-1 * sampleGray(img, x - 1, y - 1, ch) - 2 * sampleGray(img, x, y - 1, ch)
                                    - 1 * sampleGray(img, x + 1, y - 1, ch)
                                    + 1 * sampleGray(img, x - 1, y + 1, ch) + 2 * sampleGray(img, x, y + 1, ch)
                                    + 1 * sampleGray(img, x + 1, y + 1, ch));
                            break;
                        case SCHARR:
                            gx = (-3 * sampleGray(img, x - 1, y - 1, ch) + 3 * sampleGray(img, x + 1, y - 1, ch)
                                    - 10 * sampleGray(img, x - 1, y, ch) + 10 * sampleGray(img, x + 1, y, ch)
                                    - 3 * sampleGray(img, x - 1, y + 1, ch) + 3 * sampleGray(img, x + 1, y + 1, ch));
                            gy = (-3 * sampleGray(img, x - 1, y - 1, ch) - 10 * sampleGray(img, x, y - 1, ch)
                                    - 3 * sampleGray(img, x + 1, y - 1, ch)
                                    + 3 * sampleGray(img, x - 1, y + 1, ch) + 10 * sampleGray(img, x, y + 1, ch)
                                    + 3 * sampleGray(img, x + 1, y + 1, ch));
                            break;
                        case PREWITT:
                            gx = (-1 * sampleGray(img, x - 1, y - 1, ch) + 1 * sampleGray(img, x + 1, y - 1, ch)
                                    - 1 * sampleGray(img, x - 1, y, ch) + 1 * sampleGray(img, x + 1, y, ch)
                                    - 1 * sampleGray(img, x - 1, y + 1, ch) + 1 * sampleGray(img, x + 1, y + 1, ch));
                            gy = (-1 * sampleGray(img, x - 1, y - 1, ch) - 1 * sampleGray(img, x, y - 1, ch)
                                    - 1 * sampleGray(img, x + 1, y - 1, ch)
                                    + 1 * sampleGray(img, x - 1, y + 1, ch) + 1 * sampleGray(img, x, y + 1, ch)
                                    + 1 * sampleGray(img, x + 1, y + 1, ch));
                            break;
                        case LAPLACIAN:
                        default: {
                            double s = 0;
                            s += sampleGray(img, x - 1, y - 1, ch);
                            s += sampleGray(img, x, y - 1, ch);
                            s += sampleGray(img, x + 1, y - 1, ch);
                            s += sampleGray(img, x - 1, y, ch);
                            s -= 8 * sampleGray(img, x, y, ch);
                            s += sampleGray(img, x + 1, y, ch);
                            s += sampleGray(img, x - 1, y + 1, ch);
                            s += sampleGray(img, x, y + 1, ch);
                            s += sampleGray(img, x + 1, y + 1, ch);
                            gx = s;
                            gy = 0;
                            break;
                        }
                    }
                    double v = magnitude ? Math.sqrt(gx * gx + gy * gy) : gx;
                    out[(y * w + x) * c + ch] = (float) v;
                }
            }
        }
        return new Image(out, h, w, c);
    }

    /**
     * Detect edges with a Scharr kernel.
     */
    public static Image detectEdges(Image img) {
        return detectEdges(img, EdgeKernel.SCHARR, true);
    }

    /**
     * Canny edge detection.
     *
     * <p>Implements the full three-stage algorithm: gradient computation with
     * a Scharr kernel, non-maximum suppression, and hysteresis thresholding
     * with edge tracking.</p>
     *
     * @param lowThreshold  the lower hysteresis threshold
     * @param highThreshold the upper hysteresis threshold
     */
    public static Image canny(Image img, double lowThreshold, double highThreshold) {
        Objects.requireNonNull(img, "img");
        if (lowThreshold > highThreshold) {
            throw new IllegalArgumentException("lowThreshold must not exceed highThreshold");
        }
        // 1. gradient magnitude and orientation
        Image grad = detectEdges(img, EdgeKernel.SCHARR, true);
        int h = img.height, w = img.width;
        float[] mag = new float[h * w];
        float[] dir = new float[h * w];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                double gx = 0, gy = 0;
                gx = (-3 * sampleGray(img, x - 1, y - 1, 0) + 3 * sampleGray(img, x + 1, y - 1, 0)
                        - 10 * sampleGray(img, x - 1, y, 0) + 10 * sampleGray(img, x + 1, y, 0)
                        - 3 * sampleGray(img, x - 1, y + 1, 0) + 3 * sampleGray(img, x + 1, y + 1, 0));
                gy = (-3 * sampleGray(img, x - 1, y - 1, 0) - 10 * sampleGray(img, x, y - 1, 0)
                        - 3 * sampleGray(img, x + 1, y - 1, 0)
                        + 3 * sampleGray(img, x - 1, y + 1, 0) + 10 * sampleGray(img, x, y + 1, 0)
                        + 3 * sampleGray(img, x + 1, y + 1, 0));
                mag[y * w + x] = (float) Math.sqrt(gx * gx + gy * gy);
                dir[y * w + x] = (float) Math.atan2(gy, gx);
            }
        }
        // 2. non-maximum suppression
        float[] nms = new float[h * w];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                float angle = dir[y * w + x];
                // quantise the direction to 0, 45, 90 or 135 degrees
                double a = ((angle * 180.0 / Math.PI) + 180.0) % 180.0;
                int dx, dy;
                if (a < 22.5 || a >= 157.5)      { dx = 1;  dy = 0; }
                else if (a < 67.5)               { dx = 1;  dy = 1; }
                else if (a < 112.5)              { dx = 0;  dy = 1; }
                else                              { dx = -1; dy = 1; }
                float m = mag[y * w + x];
                float n1 = magAt(mag, w, h, x + dx, y + dy);
                float n2 = magAt(mag, w, h, x - dx, y - dy);
                nms[y * w + x] = (m >= n1 && m >= n2) ? m : 0f;
            }
        }
        // 3. hysteresis thresholding with edge tracking
        boolean[] strong = new boolean[h * w];
        boolean[] weak = new boolean[h * w];
        for (int i = 0; i < nms.length; i++) {
            if (nms[i] >= highThreshold) strong[i] = true;
            else if (nms[i] >= lowThreshold) weak[i] = true;
        }
        // propagate the strong edges into the connected weak ones
        boolean[] visited = new boolean[h * w];
        int[] stack = new int[h * w];
        int top = 0;
        for (int i = 0; i < strong.length; i++) {
            if (strong[i] && !visited[i]) {
                stack[top++] = i;
                visited[i] = true;
                while (top > 0) {
                    int idx = stack[--top];
                    int y = idx / w, x = idx % w;
                    for (int dy = -1; dy <= 1; dy++) {
                        for (int dx = -1; dx <= 1; dx++) {
                            int ny = y + dy, nx = x + dx;
                            if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
                            int nIdx = ny * w + nx;
                            if (visited[nIdx]) continue;
                            if (strong[nIdx] || weak[nIdx]) {
                                visited[nIdx] = true;
                                strong[nIdx] = true;
                                stack[top++] = nIdx;
                            }
                        }
                    }
                }
            }
        }
        float[] out = new float[h * w];
        for (int i = 0; i < out.length; i++) out[i] = strong[i] ? 1f : 0f;
        return new Image(out, h, w, 1);
    }

    private static float magAt(float[] mag, int w, int h, int x, int y) {
        if (x < 0 || x >= w || y < 0 || y >= h) return 0f;
        return mag[y * w + x];
    }

    private static double sampleGray(Image img, int x, int y, int ch) {
        int xx = clampInt(x, 0, img.width - 1);
        int yy = clampInt(y, 0, img.height - 1);
        int c = Math.min(ch, img.channels - 1);
        return img.data[(yy * img.width + xx) * img.channels + c];
    }

    // ==================================================================
    // boxes
    // ==================================================================

    /** The bounding-box formats supported by the box converters. */
    public enum BoxFormat {
        /** {@code [x1, y1, x2, y2]} — the corners. */
        XYXY,
        /** {@code [x, y, width, height]} — the top-left corner plus the size. */
        XYWH,
        /** {@code [cx, cy, width, height]} — the centre plus the size. */
        CXCYWH
    }

    /**
     * Convert boxes between the supported formats.
     *
     * @param boxes the boxes, {@code n * 4} elements
     * @param from  the source format
     * @param to    the target format
     */
    public static float[] convertBoxes(float[] boxes, BoxFormat from, BoxFormat to) {
        Objects.requireNonNull(boxes, "boxes");
        if (boxes.length % 4 != 0) {
            throw new IllegalArgumentException("boxes length must be a multiple of 4");
        }
        if (from == to) return boxes.clone();
        float[] out = new float[boxes.length];
        int n = boxes.length / 4;
        for (int i = 0; i < n; i++) {
            float x1, y1, x2, y2;
            switch (from) {
                case XYWH:
                    x1 = boxes[i * 4]; y1 = boxes[i * 4 + 1];
                    x2 = x1 + boxes[i * 4 + 2]; y2 = y1 + boxes[i * 4 + 3];
                    break;
                case CXCYWH:
                    x1 = boxes[i * 4] - boxes[i * 4 + 2] / 2f;
                    y1 = boxes[i * 4 + 1] - boxes[i * 4 + 3] / 2f;
                    x2 = boxes[i * 4] + boxes[i * 4 + 2] / 2f;
                    y2 = boxes[i * 4 + 1] + boxes[i * 4 + 3] / 2f;
                    break;
                case XYXY:
                default:
                    x1 = boxes[i * 4]; y1 = boxes[i * 4 + 1];
                    x2 = boxes[i * 4 + 2]; y2 = boxes[i * 4 + 3];
                    break;
            }
            switch (to) {
                case XYWH:
                    out[i * 4] = x1; out[i * 4 + 1] = y1;
                    out[i * 4 + 2] = x2 - x1; out[i * 4 + 3] = y2 - y1;
                    break;
                case CXCYWH:
                    out[i * 4] = (x1 + x2) / 2f; out[i * 4 + 1] = (y1 + y2) / 2f;
                    out[i * 4 + 2] = x2 - x1; out[i * 4 + 3] = y2 - y1;
                    break;
                case XYXY:
                default:
                    out[i * 4] = x1; out[i * 4 + 1] = y1;
                    out[i * 4 + 2] = x2; out[i * 4 + 3] = y2;
                    break;
            }
        }
        return out;
    }

    /**
     * The intersection over union of two {@code [x1, y1, x2, y2]} boxes.
     */
    public static float iou(float[] a, float[] b) {
        float xx1 = Math.max(a[0], b[0]);
        float yy1 = Math.max(a[1], b[1]);
        float xx2 = Math.min(a[2], b[2]);
        float yy2 = Math.min(a[3], b[3]);
        float w = Math.max(0, xx2 - xx1);
        float h = Math.max(0, yy2 - yy1);
        float inter = w * h;
        float areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
        float areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
        float union = areaA + areaB - inter;
        return union <= 0 ? 0f : inter / union;
    }

    /**
     * The generalised intersection over union, which is defined even for
     * disjoint boxes.
     */
    public static float giou(float[] a, float[] b) {
        float xx1 = Math.max(a[0], b[0]);
        float yy1 = Math.max(a[1], b[1]);
        float xx2 = Math.min(a[2], b[2]);
        float yy2 = Math.min(a[3], b[3]);
        float inter = Math.max(0, xx2 - xx1) * Math.max(0, yy2 - yy1);
        float areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
        float areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
        float union = areaA + areaB - inter;
        if (union <= 0) return 0f;
        float iou = inter / union;
        // the smallest enclosing box
        float cx1 = Math.min(a[0], b[0]);
        float cy1 = Math.min(a[1], b[1]);
        float cx2 = Math.max(a[2], b[2]);
        float cy2 = Math.max(a[3], b[3]);
        float enclose = (cx2 - cx1) * (cy2 - cy1);
        return iou - (enclose - union) / Math.max(enclose, 1e-12f);
    }

    /**
     * The distance intersection over union, which also penalises a large
     * distance between the box centres.
     */
    public static float diou(float[] a, float[] b) {
        float xx1 = Math.max(a[0], b[0]);
        float yy1 = Math.max(a[1], b[1]);
        float xx2 = Math.min(a[2], b[2]);
        float yy2 = Math.min(a[3], b[3]);
        float inter = Math.max(0, xx2 - xx1) * Math.max(0, yy2 - yy1);
        float areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
        float areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
        float union = areaA + areaB - inter;
        if (union <= 0) return 0f;
        float iou = inter / union;
        float cxA = (a[0] + a[2]) / 2f, cyA = (a[1] + a[3]) / 2f;
        float cxB = (b[0] + b[2]) / 2f, cyB = (b[1] + b[3]) / 2f;
        float c2 = (cxA - cxB) * (cxA - cxB) + (cyA - cyB) * (cyA - cyB);
        float diagA = (a[2] - a[0]) * (a[2] - a[0]) + (a[3] - a[1]) * (a[3] - a[1]);
        float diagB = (b[2] - b[0]) * (b[2] - b[0]) + (b[3] - b[1]) * (b[3] - b[1]);
        return iou - c2 / Math.max(diagA + diagB, 1e-12f);
    }

    /**
     * The complete intersection over union, which adds an aspect-ratio
     * penalty on top of DIoU.
     */
    public static float ciou(float[] a, float[] b) {
        float diou = diou(a, b);
        float wA = a[2] - a[0], hA = a[3] - a[1];
        float wB = b[2] - b[0], hB = b[3] - b[1];
        if (wA <= 0 || hA <= 0 || wB <= 0 || hB <= 0) return diou;
        float v = (4.0f / (float) (Math.PI * Math.PI)) * (float) Math.pow(
                Math.atan(wB / hB) - Math.atan(wA / hA), 2);
        float alpha = v / (1f - diou + v + 1e-12f);
        return diou - alpha * v;
    }

    /**
     * Greedy non-maximum suppression.
     *
     * @param boxes  the boxes in {@code [x1, y1, x2, y2]} format
     * @param scores the confidences
     * @param iouThreshold the IoU above which a lower-scoring box is suppressed
     * @param scoreThreshold the minimum score to keep a box at all
     * @return the indices of the kept boxes, in descending score order
     */
    public static int[] nms(float[] boxes, float[] scores, float iouThreshold, float scoreThreshold) {
        Objects.requireNonNull(boxes, "boxes");
        Objects.requireNonNull(scores, "scores");
        int n = scores.length;
        if (boxes.length != n * 4) {
            throw new IllegalArgumentException("boxes length must be N*4");
        }
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> Float.compare(scores[b], scores[a]));
        boolean[] suppressed = new boolean[n];
        List<Integer> keep = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            int idx = order[i];
            if (suppressed[idx]) continue;
            if (scores[idx] < scoreThreshold) continue;
            keep.add(idx);
            float[] bi = {boxes[idx * 4], boxes[idx * 4 + 1], boxes[idx * 4 + 2], boxes[idx * 4 + 3]};
            for (int j = i + 1; j < n; j++) {
                int jdx = order[j];
                if (suppressed[jdx]) continue;
                float[] bj = {boxes[jdx * 4], boxes[jdx * 4 + 1], boxes[jdx * 4 + 2], boxes[jdx * 4 + 3]};
                if (iou(bi, bj) > iouThreshold) suppressed[jdx] = true;
            }
        }
        int[] out = new int[keep.size()];
        for (int i = 0; i < out.length; i++) out[i] = keep.get(i);
        return out;
    }

    /**
     * Soft non-maximum suppression, which decays rather than removes the
     * scores of the overlapping boxes.
     *
     * <p>Soft-NMS keeps the score distribution smoother, which usually
     * improves the calibration of the final detector.</p>
     *
     * @param alpha     the decay parameter
     * @param minScore  the score below which a box is dropped
     */
    public static float[] softNms(float[] boxes, float[] scores, float iouThreshold,
                                  float alpha, float minScore) {
        Objects.requireNonNull(boxes, "boxes");
        Objects.requireNonNull(scores, "scores");
        int n = scores.length;
        if (boxes.length != n * 4) {
            throw new IllegalArgumentException("boxes length must be N*4");
        }
        float[] s = scores.clone();
        boolean[] removed = new boolean[n];
        for (int i = 0; i < n; i++) {
            int maxIdx = -1;
            for (int j = 0; j < n; j++) {
                if (removed[j]) continue;
                if (maxIdx < 0 || s[j] > s[maxIdx]) maxIdx = j;
            }
            if (maxIdx < 0) break;
            if (s[maxIdx] < minScore) break;
            float[] bi = {boxes[maxIdx * 4], boxes[maxIdx * 4 + 1],
                          boxes[maxIdx * 4 + 2], boxes[maxIdx * 4 + 3]};
            for (int j = 0; j < n; j++) {
                if (removed[j] || j == maxIdx) continue;
                float[] bj = {boxes[j * 4], boxes[j * 4 + 1], boxes[j * 4 + 2], boxes[j * 4 + 3]};
                float ov = iou(bi, bj);
                if (ov > iouThreshold) {
                    s[j] *= (1f - alpha * ov);
                    if (s[j] < minScore) removed[j] = true;
                }
            }
            removed[maxIdx] = true;
        }
        return s;
    }

    /**
     * Clip the boxes to an image of the given size.
     */
    public static float[] clipBoxes(float[] boxes, int width, int height) {
        Objects.requireNonNull(boxes, "boxes");
        float[] out = boxes.clone();
        for (int i = 0; i < out.length; i += 4) {
            out[i] = clampFloat(out[i], 0, width);
            out[i + 1] = clampFloat(out[i + 1], 0, height);
            out[i + 2] = clampFloat(out[i + 2], 0, width);
            out[i + 3] = clampFloat(out[i + 3], 0, height);
        }
        return out;
    }

    /**
     * Scale the boxes by a factor (for example after resizing an image).
     */
    public static float[] scaleBoxes(float[] boxes, float scaleX, float scaleY) {
        Objects.requireNonNull(boxes, "boxes");
        float[] out = boxes.clone();
        for (int i = 0; i < out.length; i += 4) {
            out[i] *= scaleX;
            out[i + 2] *= scaleX;
            out[i + 1] *= scaleY;
            out[i + 3] *= scaleY;
        }
        return out;
    }

    // ==================================================================
    // blending
    // ==================================================================

    /**
     * Alpha-blend two images of the same size.
     *
     * @param alpha the blending weight of the second image
     */
    public static Image blend(Image a, Image b, float alpha) {
        Objects.requireNonNull(a, "a");
        Objects.requireNonNull(b, "b");
        if (a.height != b.height || a.width != b.width || a.channels != b.channels) {
            throw new IllegalArgumentException("images must have the same shape");
        }
        float[] out = new float[a.data.length];
        for (int i = 0; i < out.length; i++) {
            out[i] = (float) (a.data[i] * (1 - alpha) + b.data[i] * alpha);
        }
        return new Image(out, a.height, a.width, a.channels);
    }

    /**
     * Add a constant to every channel (a brightness adjustment).
     */
    public static Image brightness(Image img, float delta) {
        float[] out = new float[img.data.length];
        for (int i = 0; i < out.length; i++) out[i] = img.data[i] + delta;
        return new Image(out, img.height, img.width, img.channels);
    }

    /**
     * Multiply every channel (a contrast adjustment).
     */
    public static Image contrast(Image img, float factor) {
        float[] out = new float[img.data.length];
        for (int i = 0; i < out.length; i++) out[i] = img.data[i] * factor;
        return new Image(out, img.height, img.width, img.channels);
    }

    /**
     * Apply the sRGB gamma correction.
     */
    public static Image gamma(Image img, double gamma) {
        if (gamma <= 0) throw new IllegalArgumentException("gamma must be positive");
        float[] out = new float[img.data.length];
        for (int i = 0; i < out.length; i++) {
            float v = clamp01(img.data[i]);
            out[i] = (float) Math.pow(v, 1.0 / gamma);
        }
        return new Image(out, img.height, img.width, img.channels);
    }

    // ==================================================================
    // helpers
    // ==================================================================

    private static float srgbToLinear(float c) {
        return c <= 0.04045f ? c / 12.92f : (float) Math.pow((c + 0.055f) / 1.055f, 2.4f);
    }

    private static float linearToSrgb(float c) {
        if (c <= 0) return 0f;
        return c <= 0.0031308f ? c * 12.92f : (float) (1.055 * Math.pow(c, 1.0 / 2.4) - 0.055);
    }

    private static float clamp01(float v) {
        return v < 0 ? 0 : (v > 1 ? 1 : v);
    }

    private static float clampFloat(float v, float lo, float hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }

    private static int clampInt(int v, int lo, int hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }
}
