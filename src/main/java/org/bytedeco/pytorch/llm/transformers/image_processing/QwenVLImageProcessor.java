/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided by the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.image_processing;

import org.bytedeco.pytorch.Tensor;

import java.util.List;

/**
 * Qwen-VL image processor (HF {@code Qwen2VLImageProcessor} semantics).
 *
 * <p>Responsible for the three things the Qwen-VL vision tower expects:
 * <ol>
 *   <li><b>smart resize</b> — the image is resized so that its height and
 *       width are multiples of {@code patch_size * merge_size}, while keeping
 *       the total number of patches inside {@code [min_pixels, max_pixels]}</li>
 *   <li><b>normalisation</b> — {@code (x - mean) / std} per channel</li>
 *   <li><b>patchification</b> — the image is cut into
 *       {@code [numPatches, C * tPatch * p * p]} patches, exactly the layout
 *       the HF Qwen2-VL vision tower consumes</li>
 * </ol>
 *
 * <p>The processor also reports the {@code grid_thw} metadata so the caller
 * knows how many merged visual tokens each image produces — this is the
 * number the {@code <|image_pad|>} placeholder must be expanded into.
 */
public class QwenVLImageProcessor {

    /** Default CLIP-style normalisation used by Qwen-VL. */
    public static final float[] QWEN_MEAN = {0.48145466f, 0.4578275f, 0.40821073f};
    public static final float[] QWEN_STD = {0.26862954f, 0.26130258f, 0.27577711f};

    private final int patchSize;
    private final int temporalPatchSize;
    private final int mergeSize;
    private final int minPixels;
    private final int maxPixels;
    private float[] mean;
    private float[] std;

    public QwenVLImageProcessor(int patchSize, int temporalPatchSize, int mergeSize,
                                int minPixels, int maxPixels) {
        this.patchSize = patchSize;
        this.temporalPatchSize = temporalPatchSize;
        this.mergeSize = mergeSize;
        this.minPixels = minPixels;
        this.maxPixels = maxPixels;
        this.mean = QWEN_MEAN.clone();
        this.std = QWEN_STD.clone();
    }

    /** Override mean/std from {@code preprocessor_config.json} (e.g. Qwen3-VL uses 0.5/0.5). */
    public void setNormalization(double[] mean, double[] std) {
        this.mean = new float[mean.length];
        this.std = new float[std.length];
        for (int i = 0; i < mean.length; i++) this.mean[i] = (float) mean[i];
        for (int i = 0; i < std.length; i++) this.std[i] = (float) std[i];
    }

    /** Default Qwen2-VL configuration (patch 14, merge 2). */
    public static QwenVLImageProcessor qwen2Vl() {
        return new QwenVLImageProcessor(14, 2, 2, 4 * 28 * 28, 16384 * 28 * 28);
    }

    /** Default Qwen3-VL configuration (patch 16, merge 2). */
    public static QwenVLImageProcessor qwen3Vl() {
        return new QwenVLImageProcessor(16, 2, 2, 4 * 32 * 32, 16384 * 32 * 32);
    }

    public int patchSize() { return patchSize; }
    public int temporalPatchSize() { return temporalPatchSize; }
    public int mergeSize() { return mergeSize; }

    /**
     * HF {@code smart_resize}: round the height/width to the nearest multiple
     * of {@code factor = patch_size * merge_size}, then clamp the total pixel
     * count into {@code [min_pixels, max_pixels]} by scaling both dimensions.
     */
    public int[] smartResize(int height, int width) {
        int factor = patchSize * mergeSize;
        double hBar = Math.round((double) height / factor) * factor;
        double wBar = Math.round((double) width / factor) * factor;
        if (hBar * wBar > maxPixels) {
            double beta = Math.sqrt((double) height * width / maxPixels);
            hBar = Math.floor((double) height / beta / factor) * factor;
            wBar = Math.floor((double) width / beta / factor) * factor;
        } else if (hBar * wBar < minPixels) {
            double beta = Math.sqrt(minPixels / ((double) height * width));
            hBar = Math.ceil((double) height * beta / factor) * factor;
            wBar = Math.ceil((double) width * beta / factor) * factor;
        }
        return new int[]{(int) hBar, (int) wBar};
    }

    /**
     * Patch grid of an image of the given pixel size.
     *
     * @return {@code int[]{t, h, w}} in patch units (before the spatial merge)
     */
    public int[] gridFor(int height, int width) {
        int[] target = smartResize(height, width);
        int h = (int) Math.ceil(target[0] / (double) patchSize);
        int w = (int) Math.ceil(target[1] / (double) patchSize);
        // HF: a single image has grid_t = 1 — the temporal patch dimension is
        // *inside* each patch (the frame is duplicated), not an extra grid axis.
        return new int[]{1, h, w};
    }

    /**
     * Number of <b>merged</b> visual tokens produced for an image of the given
     * pixel size — this is exactly how many {@code <|image_pad|>} slots the
     * placeholder must expand into.
     *
     * <p>Note: the count depends on the <b>smart-resized</b> image size, so the
     * placeholder expansion must use this value (not the original one).
     */
    public int numVisualTokens(int height, int width) {
        int[] g = gridFor(height, width);
        int m = mergeSize;
        int h = (int) Math.ceil(g[1] / (double) m);
        int w = (int) Math.ceil(g[2] / (double) m);
        return g[0] * h * w;
    }

    /**
     * Process one image into patchified pixels.
     *
     * @param image {@code [3, H, W]} float tensor in RGB order
     * @return {@link Patches} with the patchified values and the grid metadata
     */
    public Patches process(Tensor image) {
        if (image == null || !image.defined()) {
            throw new IllegalArgumentException("image must be defined");
        }
        Tensor chw = image.dim() == 4 ? image.squeeze(0) : image;
        long H = chw.size(1);
        long W = chw.size(2);

        int[] target = smartResize((int) H, (int) W);
        Tensor resized = resize(chw, target[0], target[1]);
        Tensor normalized = normalize(resized);
        return patchify(normalized);
    }

    /** Process a batch of images, concatenating the patches. */
    public Patches processBatch(List<Tensor> images) {
        if (images == null || images.isEmpty()) {
            throw new IllegalArgumentException("images cannot be empty");
        }
        java.util.List<Tensor> patchTensors = new java.util.ArrayList<>();
        int[] grids = new int[images.size() * 3];
        int i = 0;
        for (Tensor img : images) {
            Patches p = process(img);
            patchTensors.add(p.pixelValues());
            grids[i++] = p.grid()[0];
            grids[i++] = p.grid()[1];
            grids[i++] = p.grid()[2];
        }
        Tensor[] arr = patchTensors.toArray(new Tensor[0]);
        Tensor all = org.bytedeco.pytorch.global.torch.cat(
                new org.bytedeco.pytorch.TensorVector(arr), 0);
        return new Patches(all, grids.clone(), images.size());
    }

    // ---------------------------------------------------------------------

    private Tensor resize(Tensor chw, int height, int width) {
        long H = chw.size(1);
        long W = chw.size(2);
        if (H == height && W == width) return chw.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        try {
            return org.bytedeco.pytorch.vision.opencv.OpenCVIO.resize(
                    chw.to(org.bytedeco.pytorch.global.torch.ScalarType.Float), height, width);
        } catch (Throwable t) {
            return nearestResize(chw, height, width);
        }
    }

    private Tensor nearestResize(Tensor chw, int nh, int nw) {
        int C = (int) chw.size(0);
        int H = (int) chw.size(1);
        int W = (int) chw.size(2);
        float[] src = org.bytedeco.pytorch.llm.vllm.multimodal.encoders.ImagePreprocess.toFloatArray(chw);
        float[] dst = new float[C * nh * nw];
        int plane = H * W;
        int nplane = nh * nw;
        for (int c = 0; c < C; c++) {
            for (int y = 0; y < nh; y++) {
                int sy = Math.min(H - 1, (int) ((long) y * H / nh));
                for (int x = 0; x < nw; x++) {
                    int sx = Math.min(W - 1, (int) ((long) x * W / nw));
                    dst[c * nplane + y * nw + x] = src[c * plane + sy * W + sx];
                }
            }
        }
        return org.bytedeco.pytorch.llm.vllm.multimodal.encoders.ImagePreprocess
                .fromFloatArray(dst, C, nh, nw);
    }

    private Tensor normalize(Tensor chw) {
        Tensor t = chw.to(org.bytedeco.pytorch.global.torch.ScalarType.Float).contiguous();
        float[] data = org.bytedeco.pytorch.llm.vllm.multimodal.encoders.ImagePreprocess.toFloatArray(t);
        int C = (int) t.size(0);
        int plane = (int) (t.size(1) * t.size(2));
        for (int c = 0; c < C && c < mean.length; c++) {
            float m = mean[c];
            float s = std[c] == 0 ? 1f : std[c];
            int off = c * plane;
            for (int i = 0; i < plane; i++) {
                data[off + i] = (data[off + i] - m) / s;
            }
        }
        return org.bytedeco.pytorch.llm.vllm.multimodal.encoders.ImagePreprocess
                .fromFloatArray(data, C, (int) t.size(1), (int) t.size(2));
    }

    /**
     * Cut the image into patches, exactly like HF:
     * {@code [C, H, W] → [numPatches, C * tPatch * p * p]}.
     *
     * <p>HF builds the tensor as
     * {@code [grid_t, tPatch, C, gh/m, m, p, gw/m, m, p]} and then transposes it
     * with {@code (0, 3, 6, 4, 7, 2, 1, 5, 8)}, i.e. the patches are laid out
     * <b>merge-block-major</b>: for every merge block the {@code m × m} patches
     * are emitted consecutively.  This is exactly the ordering the spatial
     * merge inside the vision tower assumes, so it must be reproduced faithfully.
     *
     * <p>The inner dimension is ordered {@code (C, tPatch, p, p)} — the channel
     * is the <b>slowest</b>-varying axis, matching HF's
     * {@code channel * temporal_patch_size * patch_size * patch_size} flattening.
     */
    private Patches patchify(Tensor normalized) {
        int C = (int) normalized.size(0);
        int H = (int) normalized.size(1);
        int W = (int) normalized.size(2);
        int p = patchSize;
        int t = temporalPatchSize;
        int m = mergeSize;

        int gh = (int) Math.ceil(H / (double) p);
        int gw = (int) Math.ceil(W / (double) p);
        int ph = gh * p;
        int pw = gw * p;

        // pad to a multiple of the patch size
        Tensor padded = normalized;
        if (ph != H || pw != W) {
            padded = org.bytedeco.pytorch.global.torch.pad(normalized,
                    new long[]{0, 0, 0, pw - W, 0, ph - H});
        }

        float[] src = org.bytedeco.pytorch.llm.vllm.multimodal.encoders.ImagePreprocess
                .toFloatArray(padded);
        int numPatches = gh * gw;
        int patchSizeTotal = C * t * p * p;
        float[] out = new float[numPatches * patchSizeTotal];

        // Merge-block-major traversal: for each (bh, bw) block, for each of the
        // m² patches inside the block, in row-major order.  The inner dimension
        // is (C, t, p, p) with C slowest.
        int mh = (int) Math.ceil(gh / (double) m);
        int mw = (int) Math.ceil(gw / (double) m);
        int patchIdx = 0;
        for (int bh = 0; bh < mh; bh++) {
            for (int bw = 0; bw < mw; bw++) {
                for (int ih = 0; ih < m; ih++) {
                    for (int iw = 0; iw < m; iw++) {
                        int gi = bh * m + ih;
                        int gj = bw * m + iw;
                        if (gi >= gh || gj >= gw) continue;
                        int base = patchIdx * patchSizeTotal;
                        int off = 0;
                        for (int c = 0; c < C; c++) {
                            // The temporal patch dimension duplicates the frame
                            // (HF repeats the last frame to fill temporal_patch_size).
                            for (int tt = 0; tt < t; tt++) {
                                for (int y = 0; y < p; y++) {
                                    int sy = gi * p + y;
                                    int srcRow = (c * ph + sy) * pw + gj * p;
                                    for (int x = 0; x < p; x++) {
                                        out[base + off++] = src[srcRow + x];
                                    }
                                }
                            }
                        }
                        patchIdx++;
                    }
                }
            }
        }

        Tensor pixelValues = org.bytedeco.pytorch.global.torch.tensor(out,
                new org.bytedeco.pytorch.TensorOptions(
                        org.bytedeco.pytorch.global.torch.ScalarType.Float))
                .reshape(numPatches, patchSizeTotal);
        return new Patches(pixelValues, new int[]{1, gh, gw}, 1);
    }

    /**
     * Result of image processing: the patchified pixel values plus the grid.
     */
    public record Patches(Tensor pixelValues, int[] grid, int numImages) {

        public int numVisualTokens() {
            int m = 1;
            long total = grid[0] * grid[1] * grid[2];
            // The caller applies the merge size; keep the raw patch count here.
            return (int) total;
        }
    }
}
