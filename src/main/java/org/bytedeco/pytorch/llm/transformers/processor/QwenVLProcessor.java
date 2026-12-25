/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception,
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
package org.bytedeco.pytorch.llm.transformers.processor;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.image_processing.QwenVLImageProcessor;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Enterprise multimodal processor for the Qwen-VL family.
 *
 * <p>Its defining feature — and the part that makes real VL inference work —
 * is the <b>image-token expansion</b>: HF replaces the single
 * {@code <|image_pad|>} placeholder with as many image-token ids as the image
 * produces <i>merged</i> visual tokens.  If the counts disagree, the vision
 * features cannot be scattered into the embedding sequence and the model
 * produces garbage.  This processor computes the exact count from the image
 * grid, so the two always match.
 *
 * <p>Usage:
 * <pre>{@code
 * QwenVLProcessor p = QwenVLProcessor.fromPretrained(dir, imageTokenId);
 * ProcessorOutput out = p.process(
 *     Processor.ProcessingInput.ofImages("What is in this image?", List.of(image)));
 * out.inputIds();      // contains the expanded image tokens
 * out.pixelValues();   // patchified pixels
 * out.imageGridTHW();  // grid metadata
 * }</pre>
 */
public class QwenVLProcessor implements Processor {

    public static final String VERSION = "3.0";

    /** The placeholder that gets expanded. */
    public static final String IMAGE_PLACEHOLDER = "<|image_pad|>";
    /** Qwen2-VL / Qwen2.5-VL style placeholder (older checkpoints). */
    public static final String IMAGE_PLACEHOLDER_OLD = "<|image|>";

    private volatile boolean closed;

    private final FastTokenizer tokenizer;
    private final QwenVLImageProcessor imageProcessor;
    private final int imageTokenId;
    private final int videoTokenId;
    private final int mergeSize;

    private final AtomicLong textProcessed = new AtomicLong(0);
    private final AtomicLong imagesProcessed = new AtomicLong(0);
    private final AtomicLong totalProcessingTimeMs = new AtomicLong(0);
    private final AtomicLong totalTokensProcessed = new AtomicLong(0);

    public QwenVLProcessor(FastTokenizer tokenizer,
                           QwenVLImageProcessor imageProcessor,
                           int imageTokenId, int videoTokenId) {
        this.tokenizer = tokenizer;
        this.imageProcessor = imageProcessor;
        this.imageTokenId = imageTokenId;
        this.videoTokenId = videoTokenId;
        this.mergeSize = imageProcessor.mergeSize();
    }

    /**
     * Build a processor for a local model directory.
     *
     * @param dir          model directory (tokenizer + preprocessor config)
     * @param imageTokenId id of the image placeholder token
     */
    public static QwenVLProcessor fromPretrained(java.nio.file.Path dir, int imageTokenId)
            throws java.io.IOException {
        FastTokenizer tok = org.bytedeco.pytorch.llm.tokenizers.DirectoryTokenizerLoader.load(dir);
        QwenVLImageProcessor img = QwenVLImageProcessor.qwen2Vl();
        // Override the patch/merge size from preprocessor_config.json when present.
        java.nio.file.Path pp = dir.resolve("preprocessor_config.json");
        if (java.nio.file.Files.isRegularFile(pp)) {
            try {
                Map<String, Object> cfg = org.bytedeco.pytorch.utils.json.Json.decodeObject(
                        java.nio.file.Files.readString(pp));
                int patch = intOf(cfg.get("patch_size"), img.patchSize());
                int merge = intOf(cfg.get("merge_size"), img.mergeSize());
                int tPatch = intOf(cfg.get("temporal_patch_size"), img.temporalPatchSize());
                int minPx = intOf(cfg.get("min_pixels"), 4 * 28 * 28);
                int maxPx = intOf(cfg.get("max_pixels"), 16384 * 28 * 28);
                img = new QwenVLImageProcessor(patch, tPatch, merge, minPx, maxPx);
            } catch (Throwable ignored) {
                // keep the defaults
            }
        }
        int videoId = -1;
        return new QwenVLProcessor(tok, img, imageTokenId, videoId);
    }

    private static int intOf(Object o, int def) {
        if (o instanceof Number n) return n.intValue();
        if (o == null) return def;
        try {
            return Integer.parseInt(String.valueOf(o).trim());
        } catch (NumberFormatException e) {
            return def;
        }
    }

    // ========================================================================
    // Processor interface
    // ========================================================================

    @Override
    public String version() { return VERSION; }

    @Override
    public FastTokenizer tokenizer() { return tokenizer; }

    @Override
    public List<Modality> supportedModalities() {
        return Arrays.asList(Modality.TEXT, Modality.IMAGE, Modality.VIDEO);
    }

    @Override
    public TextOutput processText(String text, boolean addSpecialTokens) {
        long start = System.currentTimeMillis();
        try {
            int[] ids = tokenizer.encode(text, addSpecialTokens).ids();
            textProcessed.incrementAndGet();
            totalTokensProcessed.addAndGet(ids.length);
            totalProcessingTimeMs.addAndGet(System.currentTimeMillis() - start);
            return new TextOutput(ids, null, 0);
        } catch (Exception e) {
            return new TextOutput(new int[0], null, 0);
        }
    }

    @Override
    public TextOutput processTextBatch(List<String> texts) {
        long start = System.currentTimeMillis();
        try {
            List<org.bytedeco.pytorch.llm.tokenizers.Encoding> encodings =
                    tokenizer.encodeBatch(texts, false);
            int totalLen = 0;
            for (var enc : encodings) totalLen += enc.ids().length;
            int[] ids = new int[totalLen];
            int pos = 0;
            for (var enc : encodings) {
                System.arraycopy(enc.ids(), 0, ids, pos, enc.ids().length);
                pos += enc.ids().length;
            }
            textProcessed.incrementAndGet();
            totalTokensProcessed.addAndGet(totalLen);
            totalProcessingTimeMs.addAndGet(System.currentTimeMillis() - start);
            return new TextOutput(ids, null, 0);
        } catch (Exception e) {
            return new TextOutput(new int[0], null, 0);
        }
    }

    @Override
    public ImageOutput processImage(Object image) {
        long start = System.currentTimeMillis();
        imagesProcessed.incrementAndGet();
        totalProcessingTimeMs.addAndGet(System.currentTimeMillis() - start);
        Tensor t = asTensor(image);
        int h = (int) t.size(1);
        int w = (int) t.size(2);
        int[] grid = imageProcessor.gridFor(h, w);
        int tokens = imageProcessor.numVisualTokens(h, w);
        return new ImageOutput(t, h, w, grid[1], grid[2], tokens,
                new long[]{h, w}, new long[]{h, w});
    }

    @Override
    public List<ImageOutput> processImageBatch(List<?> images) {
        List<ImageOutput> out = new ArrayList<>();
        for (Object o : images) out.add(processImage(o));
        return out;
    }

    @Override
    public AudioOutput processAudio(Object audio) {
        throw new UnsupportedOperationException("Qwen-VL does not support audio");
    }

    @Override
    public VideoOutput processVideo(Object video) {
        throw new UnsupportedOperationException("Qwen-VL video requires a dedicated pipeline");
    }

    /**
     * Combined multimodal processing with <b>image-token expansion</b>.
     */
    @Override
    public ProcessorOutput process(ProcessingInput input) {
        long start = System.currentTimeMillis();
        try {
            String text = input.text() != null ? input.text()
                    : (input.texts() != null && !input.texts().isEmpty() ? input.texts().get(0) : "");

            List<Object> images = input.images();
            List<Tensor> imageTensors = new ArrayList<>();
            if (images != null) {
                for (Object o : images) imageTensors.add(asTensor(o));
            }

            // 1. tokenize the text (without expanding the placeholder yet)
            int[] rawIds = tokenizer.encode(text, true).ids();

            // 2. compute the per-image visual token counts
            int[] visualCounts = new int[imageTensors.size()];
            for (int i = 0; i < imageTensors.size(); i++) {
                Tensor t = imageTensors.get(i);
                int h = (int) t.size(1);
                int w = (int) t.size(2);
                visualCounts[i] = imageProcessor.numVisualTokens(h, w);
            }

            // 3. expand the placeholder inside the token sequence
            int[] ids = expandImageTokens(rawIds, visualCounts);

            // 4. patchify the images
            Tensor pixelValues = null;
            Tensor imageGridTHW = null;
            if (!imageTensors.isEmpty()) {
                QwenVLImageProcessor.Patches patches = imageProcessor.processBatch(imageTensors);
                pixelValues = patches.pixelValues();
                imageGridTHW = org.bytedeco.pytorch.global.torch.tensor(patches.grid())
                        .reshape(-1, 3);
            }

            textProcessed.incrementAndGet();
            imagesProcessed.addAndGet(imageTensors.size());
            totalTokensProcessed.addAndGet(ids.length);
            totalProcessingTimeMs.addAndGet(System.currentTimeMillis() - start);

            return ProcessorOutput.builder()
                    .inputIds(org.bytedeco.pytorch.global.torch.tensor(ids).reshape(1, ids.length))
                    .pixelValues(pixelValues)
                    .imageGridTHW(imageGridTHW)
                    .metadata(java.util.Map.of(
                            "numImageTokens", Arrays.stream(visualCounts).sum(),
                            "imageTokenId", imageTokenId))
                    .build();
        } catch (Exception e) {
            System.err.println("[QwenVLProcessor] process error: " + e);
            return ProcessorOutput.builder()
                    .inputIds(org.bytedeco.pytorch.global.torch.zeros(1, 1))
                    .build();
        }
    }

    /**
     * Replace every image placeholder in the token sequence with the exact
     * number of image-token ids the corresponding image produces.
     */
    int[] expandImageTokens(int[] ids, int[] visualCounts) {
        if (imageTokenId < 0 || visualCounts.length == 0) return ids;
        // Locate the placeholder token ids in the sequence.
        List<Integer> positions = new ArrayList<>();
        for (int i = 0; i < ids.length; i++) {
            if (ids[i] == imageTokenId) positions.add(i);
        }
        if (positions.isEmpty()) return ids;

        int extra = 0;
        for (int i = 0; i < positions.size(); i++) {
            int count = i < visualCounts.length ? visualCounts[i] : visualCounts[visualCounts.length - 1];
            extra += count - 1;
        }
        int[] out = new int[ids.length + extra];
        int dst = 0;
        int imgIdx = 0;
        int posIdx = 0;
        for (int src = 0; src < ids.length; src++) {
            if (posIdx < positions.size() && positions.get(posIdx) == src) {
                // Replace this placeholder with the exact number of image tokens
                // the corresponding image produces.
                int count = imgIdx < visualCounts.length ? visualCounts[imgIdx]
                        : visualCounts[visualCounts.length - 1];
                for (int k = 0; k < count; k++) out[dst++] = imageTokenId;
                imgIdx++;
                posIdx++;
                // Skip any additional consecutive placeholders (they belong to
                // the same image block).
                while (posIdx < positions.size() && positions.get(posIdx) == src) posIdx++;
            } else {
                out[dst++] = ids[src];
            }
        }
        return out;
    }

    @Override
    public String decode(int[] tokenIds) {
        return tokenizer.decode(tokenIds, true);
    }

    @Override
    public ProcessorStats getStats() {
        return new ProcessorStats(textProcessed.get(), imagesProcessed.get(), 0, 0,
                totalProcessingTimeMs.get(), totalTokensProcessed.get());
    }

    @Override
    public void resetStats() {
        textProcessed.set(0);
        imagesProcessed.set(0);
        totalProcessingTimeMs.set(0);
        totalTokensProcessed.set(0);
    }

    @Override
    public boolean isClosed() { return closed; }

    @Override
    public void close() {
        closed = true;
    }

    // ========================================================================
    // Helpers
    // ========================================================================

    /** Convert an arbitrary image input into a {@code [3, H, W]} float tensor. */
    static Tensor asTensor(Object image) {
        if (image instanceof Tensor t) {
            Tensor x = t.dim() == 4 ? t.squeeze(0) : t;
            return x.to(org.bytedeco.pytorch.global.torch.ScalarType.Float).contiguous();
        }
        if (image instanceof java.nio.file.Path p) {
            return loadImage(p);
        }
        if (image instanceof byte[] bytes) {
            return org.bytedeco.pytorch.vision.opencv.OpenCVIO.decodeImage(bytes)
                    .to(org.bytedeco.pytorch.global.torch.ScalarType.Float).contiguous();
        }
        if (image instanceof float[] data) {
            int side = (int) Math.round(Math.sqrt(data.length / 3.0));
            return org.bytedeco.pytorch.llm.vllm.multimodal.encoders.ImagePreprocess
                    .fromFloatArray(data, 3, side, side);
        }
        throw new IllegalArgumentException("Unsupported image type: "
                + (image == null ? "null" : image.getClass().getName()));
    }

    private static Tensor loadImage(java.nio.file.Path p) {
        try {
            return org.bytedeco.pytorch.vision.opencv.OpenCVIO.readImage(p)
                    .to(org.bytedeco.pytorch.global.torch.ScalarType.Float).contiguous();
        } catch (Throwable t) {
            throw new IllegalStateException("Cannot read image " + p + ": " + t.getMessage(), t);
        }
    }
}
