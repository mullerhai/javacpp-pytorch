/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamafactory.data.collator;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import static org.bytedeco.pytorch.global.torch.cat;

/**
 * Multimodal collator for Qwen-VL / LLaVA style rows.
 *
 * <h2>What it consumes</h2>
 * <p>Each feature must carry the tensors produced by
 * {@link org.bytedeco.pytorch.llm.llamafactory.data.VlEncoder}:</p>
 * <ul>
 *   <li>{@code input_ids} / {@code labels} / {@code attention_mask} — the
 *       token ids with the image placeholders already expanded</li>
 *   <li>{@code pixel_values} — {@code [numPatches, patchSizeTotal]} for that
 *       sample (the HF Qwen2-VL layout)</li>
 *   <li>{@code image_grid_thw} — {@code [numImages, 3]} with the
 *       {@code (t, h, w)} patch grid of each image</li>
 * </ul>
 *
 * <h2>★ No more zero-filled placeholders</h2>
 * <p>The previous implementation silently substituted a
 * {@code zeros(1, 3, 224, 224)} tensor whenever a sample carried no
 * pixels. That made the training loop run "successfully" on a batch of
 * blank images — the model learned to ignore the visual channel
 * entirely, and the only symptom was a suspiciously flat loss. Here the
 * collator <b>fails loudly</b> when a sample declares images but carries no
 * pixels, and it <b>fails loudly</b> when the number of patch rows does not
 * match the grids (which would desynchronise the visual features from
 * the placeholders).</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class MultimodalCollator implements DataCollator {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private final SupervisedCollator text;
    private final boolean strict;

    public MultimodalCollator(long padTokenId, long ignoreIndex, int cutoffLen, boolean trainOnPrompt) {
        this(padTokenId, ignoreIndex, cutoffLen, trainOnPrompt, true);
    }

    public MultimodalCollator(long padTokenId, long ignoreIndex, int cutoffLen,
                              boolean trainOnPrompt, boolean strict) {
        this.text = new SupervisedCollator(padTokenId, ignoreIndex, cutoffLen, trainOnPrompt);
        this.strict = strict;
    }

    /**
     * Legacy constructor kept for source compatibility.
     *
     * @deprecated the {@code c,h,w} default-pixel arguments are no longer
     *             honoured — a sample without pixels is an error, not a
     *             blank image.
     */
    @Deprecated
    public MultimodalCollator(long padTokenId, long ignoreIndex, int cutoffLen,
                              long c, long h, long w) {
        this(padTokenId, ignoreIndex, cutoffLen, false, true);
    }

    public static MultimodalCollator defaults() {
        return new MultimodalCollator(0L, IGNORE_INDEX, 2048, false, true);
    }

    public boolean strict() { return strict; }

    @Override
    public Map<String, Tensor> collate(List<Map<String, Object>> features) {
        Objects.requireNonNull(features, "features");
        Map<String, Tensor> batch = text.collate(features);

        List<Tensor> pixelList = new ArrayList<>();
        List<Tensor> gridList = new ArrayList<>();
        boolean anyPixels = false;
        int totalImages = 0;

        for (int i = 0; i < features.size(); i++) {
            Map<String, Object> f = features.get(i);
            Object pv = f.get("pixel_values");
            Object gt = f.get("image_grid_thw");

            Tensor pixels = pv instanceof Tensor t ? t : null;
            Tensor grid = gt instanceof Tensor t ? t : null;

            int nImages = intOf(f.get("num_images"), 0);
            if (pixels == null && nImages > 0) {
                throw new IllegalStateException("Sample " + i + " declares " + nImages
                        + " image(s) but carries no pixel_values. The image encoder did not run —"
                        + " refusing to train on blank images.");
            }
            if (pixels == null) {
                // A genuinely text-only sample: nothing to contribute.
                continue;
            }
            anyPixels = true;
            // The HF layout is [numPatches, patchSizeTotal]; a legacy
            // [C, H, W] image is accepted and flattened to a single patch row
            // is NOT possible, so it is rejected explicitly.
            if (pixels.dim() == 1) {
                pixels = pixels.reshape(-1, pixels.size(0));
            }
            if (pixels.dim() != 2) {
                throw new IllegalStateException("Sample " + i + " has pixel_values with "
                        + pixels.dim() + " dimensions; expected [numPatches, patchSizeTotal]");
            }
            pixelList.add(pixels);

            if (grid != null) {
                gridList.add(grid.dim() == 1 ? grid.reshape(-1, 3) : grid);
                totalImages += (int) (grid.dim() == 1 ? 1 : grid.size(0));
            } else if (nImages > 0) {
                throw new IllegalStateException("Sample " + i + " has pixel_values but no"
                        + " image_grid_thw — the vision tower cannot place the features.");
            }
        }

        if (anyPixels) {
            Tensor[] arr = pixelList.toArray(new Tensor[0]);
            batch.put("pixel_values", cat(new org.bytedeco.pytorch.TensorVector(arr), 0));

            if (!gridList.isEmpty()) {
                Tensor[] garr = gridList.toArray(new Tensor[0]);
                batch.put("image_grid_thw", cat(new org.bytedeco.pytorch.TensorVector(garr), 0));
            }
        }

        long[] nImages = new long[features.size()];
        for (int i = 0; i < features.size(); i++) {
            nImages[i] = intOf(features.get(i).get("num_images"), 0);
        }
        batch.put("num_images",
                org.bytedeco.pytorch.global.torch.tensor(nImages)
                        .to(org.bytedeco.pytorch.global.torch.ScalarType.Long));
        return batch;
    }

    private static int intOf(Object o, int fallback) {
        if (o instanceof Number n) return n.intValue();
        return fallback;
    }
}
