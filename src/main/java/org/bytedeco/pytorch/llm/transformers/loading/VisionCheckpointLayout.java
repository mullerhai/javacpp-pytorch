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
package org.bytedeco.pytorch.llm.transformers.loading;

import org.bytedeco.pytorch.llm.transformers.safetensors_utils.SafeTensorsUtils;
import org.bytedeco.pytorch.llm.transformers.vision.QwenVisionTower;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * Detects the concrete on-disk layout of a vision-language checkpoint so the
 * module tree can be built to match it <b>exactly</b> (no renaming, no
 * "missing key" noise).
 *
 * <p>The Qwen-VL family changed both the patch-embed and the merger layout
 * between generations:
 * <ul>
 *   <li><b>Qwen2-VL / Qwen2.5-VL</b> — {@code merger.ln_q} + {@code merger.mlp.0/2}</li>
 *   <li><b>Qwen3-VL</b> — {@code merger.norm} + {@code merger.linear_fc1/2}</li>
 * </ul>
 *
 * <p>Detection only reads the safetensors <b>header</b>, so it is O(1) in the
 * checkpoint size.
 */
public final class VisionCheckpointLayout {

    private VisionCheckpointLayout() {}

    /** Detected layout of a VL checkpoint. */
    public record Layout(QwenVisionTower.PatchEmbed patchEmbed,
                         QwenVisionTower.Merger merger,
                         boolean hasVisionTower,
                         int visionHiddenSize,
                         int visionDepth,
                         int visionHeads,
                         int patchSize,
                         int temporalPatchSize,
                         int spatialMergeSize,
                         int outHiddenSize,
                         int numPositionEmbeddings) {

        public boolean isMultimodal() { return hasVisionTower; }
    }

    /** Default layout when nothing could be detected. */
    public static Layout defaultLayout() {
        return new Layout(QwenVisionTower.PatchEmbed.CONV3D_PROJ,
                QwenVisionTower.Merger.QWEN3, false, 0, 0, 0, 14, 2, 2, 0, 0);
    }

    /**
     * Inspect the safetensors headers under {@code dir} and infer the layout.
     */
    public static Layout detect(Path dir) {
        List<String> names = readAllTensorNames(dir);
        if (names.isEmpty()) return defaultLayout();

        boolean hasVisual = false;
        QwenVisionTower.Merger merger = QwenVisionTower.Merger.QWEN3;
        QwenVisionTower.PatchEmbed patchEmbed = QwenVisionTower.PatchEmbed.CONV3D_PROJ;
        int hidden = 0, depth = 0, heads = 16, patch = 14, tPatch = 2, merge = 2;
        int outHidden = 0, numPos = 0;

        for (String n : names) {
            if (n.startsWith("model.visual.") || n.startsWith("visual.")) {
                hasVisual = true;
            }
        }
        if (!hasVisual) return defaultLayout();

        for (String n : names) {
            if (n.contains("merger.ln_q") || n.contains("merger.mlp.0") || n.contains("merger.mlp.2")) {
                merger = QwenVisionTower.Merger.QWEN2;
            }
            if (n.contains("merger.norm") || n.contains("merger.linear_fc1")
                    || n.contains("merger.linear_fc2")) {
                merger = QwenVisionTower.Merger.QWEN3;
            }
            if (n.contains("patch_embed.projection")) {
                patchEmbed = QwenVisionTower.PatchEmbed.CONV2D_PROJECTION;
            }
            if (n.contains("patch_embed.proj")) {
                patchEmbed = QwenVisionTower.PatchEmbed.CONV3D_PROJ;
            }
        }

        // Count transformer blocks to infer the depth.
        depth = countBlocks(names, "blocks.");
        // Look for a Conv3d patch-embed to infer the hidden size / patch size.
        for (String n : names) {
            if (n.endsWith("patch_embed.proj.weight") || n.endsWith("patch_embed.projection.weight")) {
                // The tensor shape is not available from the header only; fall
                // back to the config.
                break;
            }
        }
        return new Layout(patchEmbed, merger, true, hidden, depth, heads,
                patch, tPatch, merge, outHidden, numPos);
    }

    /**
     * Refine the detected layout with values from the config (which carries the
     * authoritative {@code vision_config} hyper-parameters).
     */
    public static Layout refine(Layout layout,
                                org.bytedeco.pytorch.llm.transformers.PretrainedConfig cfg) {
        return new Layout(layout.patchEmbed(), layout.merger(),
                layout.hasVisionTower(),
                cfg.visionHiddenSize() > 0 ? cfg.visionHiddenSize() : layout.visionHiddenSize(),
                cfg.visionDepth() > 0 ? cfg.visionDepth() : layout.visionDepth(),
                cfg.visionNumHeads() > 0 ? cfg.visionNumHeads() : layout.visionHeads(),
                cfg.visionPatchSize() > 0 ? cfg.visionPatchSize() : layout.patchSize(),
                cfg.visionTemporalPatchSize() > 0 ? cfg.visionTemporalPatchSize()
                                                  : layout.temporalPatchSize(),
                cfg.visionSpatialMergeSize() > 0 ? cfg.visionSpatialMergeSize()
                                                : layout.spatialMergeSize(),
                cfg.visionOutputHiddenSize() > 0 ? cfg.visionOutputHiddenSize()
                                                 : layout.outHiddenSize(),
                cfg.visionNumPositionEmbeddings() > 0 ? cfg.visionNumPositionEmbeddings()
                                                     : layout.numPositionEmbeddings());
    }

    /** Read every tensor name from all safetensors files under {@code dir}. */
    public static List<String> readAllTensorNames(Path dir) {
        java.util.List<String> all = new java.util.ArrayList<>();
        try {
            for (Path p : SnapshotFiles.weightFiles(dir)) {
                try {
                    all.addAll(SafeTensorsUtils.readTensorNames(p));
                } catch (IOException ignored) {
                    // skip unreadable shard
                }
            }
        } catch (IOException ignored) {
            // no weights
        }
        return all;
    }

    private static int countBlocks(List<String> names, String marker) {
        int max = 0;
        for (String n : names) {
            int i = n.indexOf(marker);
            if (i < 0) continue;
            int j = i + marker.length();
            int k = j;
            while (k < n.length() && Character.isDigit(n.charAt(k))) k++;
            if (k > j) {
                try {
                    max = Math.max(max, Integer.parseInt(n.substring(j, k)));
                } catch (NumberFormatException ignored) {
                }
            }
        }
        return max + 1 > 0 && max > 0 ? max : 0;
    }
}
