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
package org.bytedeco.pytorch.llm.llamafactory.data;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.llamafactory.data.template.Template;
import org.bytedeco.pytorch.llm.llamafactory.data.template.TemplateRegistry;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.image_processing.QwenVLImageProcessor;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Multimodal (vision-language) feature encoder.
 *
 * <h2>Why this class exists</h2>
 * <p>LLaMA-Factory's text pipeline is a plain
 * {@code prompt → token ids → labels} transform. For a vision-language
 * model that is not enough, because <b>the number of image tokens is not
 * known before the image is looked at</b>: the placeholder in the prompt
 * must expand into exactly as many {@code <|image_pad|>} slots as the
 * vision tower will produce rows for that image. If the two counts
 * disagree, the scatter that injects the visual features into the
 * embedding either misaligns every subsequent token or throws — and in
 * the worst case it silently shifts the text, which shows up as
 * "the model saw the image but answered as if it didn't".</p>
 *
 * <h2>The pipeline</h2>
 * <pre>
 *   messages + image paths
 *        │  template renders the conversation (ChatML framing)
 *        ▼
 *   prompt string ──split on &lt;image&gt;──► ordered (text | image) fragments
 *        │                                        │
 *        │                        each image ──► smart_resize ──► patchify
 *        │                                        │        [nPatches, C·t·p·p] + grid(t,h,w)
 *        │                                        │        visual tokens = t·⌈h/m⌉·⌈w/m⌉
 *        ▼                                        ▼
 *   tokenizer ──► ids         <|vision_start|> [N × image_pad] <|vision_end|>
 *        ▼
 *   input_ids / labels (prompt masked) / pixel_values / image_grid_thw
 * </pre>
 *
 * <h2>★ Strict placeholder accounting</h2>
 * <p>The encoder <b>refuses</b> to emit a sample whose image-token count
 * disagrees with the visual-feature count, and refuses to truncate a
 * sample in the middle of an image block. Upstream truncates the token
 * sequence after the expansion, which can cut an image block in half and
 * produce a batch the model cannot consume — the failure surfaces much
 * later, as an unrelated-looking shape error. Here it surfaces at
 * encode time, with the offending image named.</p>
 */
public final class VlEncoder {

    // =====================================================================
    //  Configuration
    // =====================================================================

    /** The encoder configuration. */
    public static final class Config {
        private int imageMaxPixels = 1280 * 28 * 28;
        private int imageMinPixels = 4 * 28 * 28;
        private int cutoffLen = 4096;
        private int patchSize = 14;
        private int temporalPatchSize = 2;
        private int mergeSize = 2;
        private int imageTokenId = 151655;
        private int videoTokenId = 151656;
        private int visionStartTokenId = 151652;
        private int visionEndTokenId = 151653;
        private String templateName = "qwen2_vl";
        private boolean trainOnPrompt;

        public Config imageMaxPixels(int v) { this.imageMaxPixels = v; return this; }
        public Config imageMinPixels(int v) { this.imageMinPixels = v; return this; }
        public Config cutoffLen(int v) { this.cutoffLen = v; return this; }
        public Config patchSize(int v) { this.patchSize = v; return this; }
        public Config temporalPatchSize(int v) { this.temporalPatchSize = v; return this; }
        public Config mergeSize(int v) { this.mergeSize = v; return this; }
        public Config imageTokenId(int v) { this.imageTokenId = v; return this; }
        public Config videoTokenId(int v) { this.videoTokenId = v; return this; }
        public Config visionStartTokenId(int v) { this.visionStartTokenId = v; return this; }
        public Config visionEndTokenId(int v) { this.visionEndTokenId = v; return this; }
        public Config templateName(String v) { this.templateName = v; return this; }
        public Config trainOnPrompt(boolean v) { this.trainOnPrompt = v; return this; }

        public int imageMaxPixels() { return imageMaxPixels; }
        public int imageMinPixels() { return imageMinPixels; }
        public int cutoffLen() { return cutoffLen; }
        public int patchSize() { return patchSize; }
        public int temporalPatchSize() { return temporalPatchSize; }
        public int mergeSize() { return mergeSize; }
        public int imageTokenId() { return imageTokenId; }
        public int videoTokenId() { return videoTokenId; }
        public int visionStartTokenId() { return visionStartTokenId; }
        public int visionEndTokenId() { return visionEndTokenId; }
        public String templateName() { return templateName; }
        public boolean trainOnPrompt() { return trainOnPrompt; }

        /** The image processor implied by this configuration. */
        public QwenVLImageProcessor imageProcessor() {
            return new QwenVLImageProcessor(patchSize, temporalPatchSize, mergeSize,
                    imageMinPixels, imageMaxPixels);
        }
    }

    // =====================================================================
    //  Fragment
    // =====================================================================

    /** One piece of a rendered prompt: either text or an image. */
    public static final class Fragment {
        /** The fragment kind. */
        public enum Kind { TEXT, IMAGE }

        final Kind kind;
        final String text;
        final Path imagePath;
        final byte[] imageBytes;

        private Fragment(Kind kind, String text, Path imagePath, byte[] imageBytes) {
            this.kind = kind;
            this.text = text;
            this.imagePath = imagePath;
            this.imageBytes = imageBytes;
        }

        static Fragment text(String t) {
            return new Fragment(Kind.TEXT, t == null ? "" : t, null, null);
        }

        static Fragment image(Path p) {
            return new Fragment(Kind.IMAGE, null, p, null);
        }

        /**
         * An image supplied as raw bytes (the OpenAI {@code data:} URL case).
         */
        public static Fragment imageBytes(byte[] bytes) {
            return new Fragment(Kind.IMAGE, null, null, bytes);
        }

        public Kind kind() { return kind; }
        public String text() { return text; }
        public Path imagePath() { return imagePath; }
    }

    // =====================================================================
    //  Result
    // =====================================================================

    /** The encoded sample. */
    public static final class Encoded {
        /** The token ids (image placeholders already expanded). */
        public final long[] inputIds;
        /** The labels — the prompt span is {@code -100}. */
        public final long[] labels;
        /** The attention mask. */
        public final long[] attentionMask;
        /** The patchified pixels, or {@code null} for a text-only sample. */
        public final Tensor pixelValues;
        /** The per-image {@code (t, h, w)} patch grids, or {@code null}. */
        public final Tensor imageGridThw;
        /** The number of images in this sample. */
        public final int numImages;
        /** The total number of visual tokens. */
        public final int numVisualTokens;

        Encoded(long[] inputIds, long[] labels, long[] attentionMask,
                Tensor pixelValues, Tensor imageGridThw,
                int numImages, int numVisualTokens) {
            this.inputIds = inputIds;
            this.labels = labels;
            this.attentionMask = attentionMask;
            this.pixelValues = pixelValues;
            this.imageGridThw = imageGridThw;
            this.numImages = numImages;
            this.numVisualTokens = numVisualTokens;
        }

        /** The feature map the collators consume. */
        public Map<String, Object> toFeatures() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("input_ids", inputIds);
            m.put("labels", labels);
            m.put("attention_mask", attentionMask);
            if (pixelValues != null) m.put("pixel_values", pixelValues);
            if (imageGridThw != null) m.put("image_grid_thw", imageGridThw);
            m.put("num_images", (long) numImages);
            m.put("num_visual_tokens", (long) numVisualTokens);
            return m;
        }
    }

    // =====================================================================
    //  The encoder
    // =====================================================================

    /** The image tag used in the dataset rows. */
    public static final String IMAGE_TAG = "<image>";

    private final Config config;
    private final FastTokenizer tokenizer;
    private final Template template;
    private final QwenVLImageProcessor imageProcessor;
    private String mmToken;

    /**
     * Creates an encoder.
     *
     * @param tokenizer the real tokenizer; must know the vision special tokens
     * @param config the encoder configuration
     */
    public VlEncoder(FastTokenizer tokenizer, Config config) {
        this.tokenizer = Objects.requireNonNull(tokenizer, "tokenizer");
        this.config = Objects.requireNonNull(config, "config");
        this.template = TemplateRegistry.getOrDefault(config.templateName());
        this.mmToken = template.mmToken() == null || template.mmToken().isEmpty()
                ? IMAGE_TAG : template.mmToken();
        this.imageProcessor = config.imageProcessor();
    }

    /**
     * Creates an encoder from a model directory.
     *
     * <p>The vision special token ids are read from the tokenizer's added
     * vocabulary when the checkpoint provides them; the defaults are the
     * Qwen2-VL / Qwen2.5-VL ids.</p>
     */
    public static VlEncoder fromModelDir(Path modelDir, Config config) throws IOException {
        FastTokenizer tok = org.bytedeco.pytorch.llm.tokenizers.DirectoryTokenizerLoader.load(modelDir);
        Config cfg = config == null ? new Config() : config;
        cfg.imageTokenId(resolveTokenId(tok, "<|image_pad|>", cfg.imageTokenId()));
        cfg.videoTokenId(resolveTokenId(tok, "<|video_pad|>", cfg.videoTokenId()));
        cfg.visionStartTokenId(resolveTokenId(tok, "<|vision_start|>", cfg.visionStartTokenId()));
        cfg.visionEndTokenId(resolveTokenId(tok, "<|vision_end|>", cfg.visionEndTokenId()));
        return new VlEncoder(tok, cfg);
    }

    private static int resolveTokenId(FastTokenizer tok, String token, int fallback) {
        try {
            int id = tok.tokenToId(token);
            return id >= 0 ? id : fallback;
        } catch (Throwable ignored) {
            return fallback;
        }
    }

    public Config config() { return config; }
    public FastTokenizer tokenizer() { return tokenizer; }
    public Template template() { return template; }
    public QwenVLImageProcessor imageProcessor() { return imageProcessor; }
    public String mmToken() { return mmToken; }

    // =====================================================================
    //  Fragment splitting
    // =====================================================================

    /**
     * Splits a rendered string into ordered text / image fragments.
     *
     * <p>The {@code <image>} tag in the content is replaced by an image
     * fragment, in the order the images are supplied. The number of tags
     * must match the number of images — a mismatch is the single most
     * common dataset bug and it must fail loudly.</p>
     *
     * @param rendered  the rendered prompt containing the tags
     * @param imagePaths the images, in the order their tags appear
     */
    public List<Fragment> split(String rendered, List<Path> imagePaths) throws IOException {
        List<Path> imgs = imagePaths == null ? List.of() : imagePaths;
        List<Fragment> out = new ArrayList<>();
        String tag = mmToken;
        int cursor = 0;
        int imgIdx = 0;
        while (true) {
            int at = rendered.indexOf(tag, cursor);
            if (at < 0) break;
            if (at > cursor) out.add(Fragment.text(rendered.substring(cursor, at)));
            if (imgIdx >= imgs.size()) {
                throw new IOException("The conversation has more " + tag + " tags than images ("
                        + (imgIdx + 1) + " tags, " + imgs.size() + " images)");
            }
            out.add(Fragment.image(imgs.get(imgIdx++)));
            cursor = at + tag.length();
        }
        if (cursor < rendered.length()) {
            out.add(Fragment.text(rendered.substring(cursor)));
        }
        if (imgIdx != imgs.size()) {
            throw new IOException("The row declares " + imgs.size()
                    + " images but the conversation only has " + imgIdx + " " + tag + " tags");
        }
        return out;
    }

    // =====================================================================
    //  Encoding
    // =====================================================================

    /**
     * Encodes a conversation with its images.
     *
     * @param messages the conversation; the <b>last assistant turn</b> is the
     *                 supervised target
     * @param imagePaths the images referenced by the {@code <image>} tags
     * @param system the system prompt, or {@code null}
     */
    public Encoded encode(List<Template.Message> messages, List<Path> imagePaths,
                          String system) throws IOException {
        Objects.requireNonNull(messages, "messages");

        // The template renders the ChatML framing: the prompt span ends with
        // the assistant prefix, the response span holds the answer plus the
        // end-of-turn token. The labels therefore mask the prompt.
        String[] pair = template.encodeSupervised(messages, system);
        String promptText = pair[0];
        String responseText = pair[1];
        boolean supervised = !responseText.isEmpty();

        List<Path> images = imagePaths == null ? List.of() : imagePaths;
        List<Fragment> promptFragments = split(promptText, images);

        // ---- encode the images -------------------------------------------
        List<Tensor> patchTensors = new ArrayList<>();
        List<int[]> grids = new ArrayList<>();
        List<Integer> visualCounts = new ArrayList<>();
        for (Fragment f : promptFragments) {
            if (f.kind != Fragment.Kind.IMAGE) continue;
            Tensor img = loadImage(f);
            QwenVLImageProcessor.Patches p = imageProcessor.process(img);
            patchTensors.add(p.pixelValues());
            int[] g = p.grid();
            grids.add(g);
            visualCounts.add(visualTokenCount(g));
        }

        // ---- encode the text ---------------------------------------------
        List<Long> promptIds = new ArrayList<>();
        List<Long> responseIds = new ArrayList<>();
        int imgIdx = 0;
        for (Fragment f : promptFragments) {
            if (f.kind == Fragment.Kind.TEXT) {
                for (int id : encodeText(f.text())) promptIds.add((long) id);
            } else {
                int n = visualCounts.get(imgIdx++);
                promptIds.add((long) config.visionStartTokenId());
                for (int k = 0; k < n; k++) promptIds.add((long) config.imageTokenId());
                promptIds.add((long) config.visionEndTokenId());
            }
        }
        if (supervised) {
            for (int id : encodeText(responseText)) responseIds.add((long) id);
        }

        // ---- assemble -----------------------------------------------------
        int total = promptIds.size() + responseIds.size();
        int cutoff = config.cutoffLen() > 0 ? config.cutoffLen() : total;

        // ★ The image blocks must survive the truncation intact. Cutting a
        //   block in half would leave the visual-feature count and the
        //   placeholder count inconsistent — the exact silent corruption
        //   this encoder exists to prevent.
        int lastVisionEnd = lastVisionEnd(promptIds);
        if (lastVisionEnd >= 0 && lastVisionEnd >= cutoff) {
            throw new IOException("The prompt needs " + (lastVisionEnd + 1)
                    + " tokens (the last image block ends at " + lastVisionEnd
                    + ") but cutoff_len is only " + cutoff
                    + ". Reduce image_max_pixels or raise cutoff_len.");
        }

        int keep = Math.min(total, cutoff);
        long[] inputIds = new long[keep];
        long[] labels = new long[keep];
        long[] attn = new long[keep];
        for (int i = 0; i < keep; i++) {
            if (i < promptIds.size()) {
                inputIds[i] = promptIds.get(i);
                // The prompt is masked out of the loss (unless the user
                // explicitly asked to train on it).
                labels[i] = config.trainOnPrompt() ? inputIds[i] : -100L;
            } else {
                int k = i - promptIds.size();
                inputIds[i] = responseIds.get(k);
                labels[i] = inputIds[i];
            }
            attn[i] = 1L;
        }

        // ---- pixels -------------------------------------------------------
        Tensor pixelValues = null;
        if (!patchTensors.isEmpty()) {
            Tensor[] arr = patchTensors.toArray(new Tensor[0]);
            pixelValues = org.bytedeco.pytorch.global.torch.cat(
                    new org.bytedeco.pytorch.TensorVector(arr), 0);
        }
        Tensor gridThw = null;
        if (!grids.isEmpty()) {
            int[] flat = new int[grids.size() * 3];
            for (int i = 0; i < grids.size(); i++) {
                flat[i * 3] = grids.get(i)[0];
                flat[i * 3 + 1] = grids.get(i)[1];
                flat[i * 3 + 2] = grids.get(i)[2];
            }
            gridThw = org.bytedeco.pytorch.global.torch.tensor(flat).reshape(-1, 3);
        }

        int visualTotal = 0;
        for (Integer c : visualCounts) visualTotal += c;

        // ★ Final accounting: the number of image placeholders in the token
        //   sequence must equal the number of visual feature rows the vision
        //   tower will produce. If they differ, the sample is unusable.
        int placeholderCount = 0;
        for (long id : inputIds) {
            if (id == config.imageTokenId()) placeholderCount++;
        }
        if (placeholderCount != visualTotal) {
            throw new IOException("Placeholder/feature mismatch: the token sequence holds "
                    + placeholderCount + " image tokens but the images produce "
                    + visualTotal + " visual features");
        }

        return new Encoded(inputIds, labels, attn, pixelValues, gridThw,
                grids.size(), visualTotal);
    }

    /** Finds the index of the last {@code vision_end} token, or {@code -1}. */
    private int lastVisionEnd(List<Long> ids) {
        int last = -1;
        for (int i = 0; i < ids.size(); i++) {
            if (ids.get(i) == config.visionEndTokenId()) last = i;
        }
        return last;
    }

    /** The number of merged visual tokens a grid produces. */
    public int visualTokenCount(int[] grid) {
        int m = config.mergeSize();
        int h = (int) Math.ceil(grid[1] / (double) m);
        int w = (int) Math.ceil(grid[2] / (double) m);
        return grid[0] * h * w;
    }

    private int[] encodeText(String text) {
        if (text == null || text.isEmpty()) return new int[0];
        try {
            return tokenizer.encode(text, false).ids();
        } catch (Throwable t) {
            throw new IllegalStateException("Failed to tokenize text: " + t.getMessage(), t);
        }
    }

    /** Loads an image as a {@code [3, H, W]} float tensor. */
    private Tensor loadImage(Fragment f) throws IOException {
        try {
            if (f.imageBytes != null) {
                return org.bytedeco.pytorch.vision.opencv.OpenCVIO.decodeImage(f.imageBytes);
            }
            if (f.imagePath != null) {
                if (!Files.isRegularFile(f.imagePath)) {
                    throw new IOException("Image not found: " + f.imagePath.toAbsolutePath());
                }
                return org.bytedeco.pytorch.vision.opencv.OpenCVIO.readImage(f.imagePath);
            }
        } catch (IOException e) {
            throw e;
        } catch (Throwable t) {
            throw new IOException("Failed to read image "
                    + (f.imagePath == null ? "<bytes>" : f.imagePath.toString())
                    + ": " + t.getMessage(), t);
        }
        throw new IOException("The fragment carries neither a path nor bytes");
    }

    // =====================================================================
    //  Convenience: encode from a raw dataset row
    // =====================================================================

    /**
     * Encodes a raw ShareGPT-style row.
     *
     * @param row    the row ({@code messages} + {@code images} + optional
     *               {@code system})
     * @param mediaDir the directory the relative image paths resolve against
     */
    public Encoded encodeRow(Map<String, Object> row, Path mediaDir) throws IOException {
        Objects.requireNonNull(row, "row");
        List<Template.Message> messages = messagesOf(row);
        List<Path> images = imagesOf(row, mediaDir);
        String system = row.get("system") == null ? null : String.valueOf(row.get("system"));
        return encode(messages, images, system);
    }

    /** Extracts the message list from a raw row. */
    @SuppressWarnings("unchecked")
    public static List<Template.Message> messagesOf(Map<String, Object> row) {
        List<Template.Message> out = new ArrayList<>();
        Object raw = row.get("messages");
        if (raw == null) raw = row.get("conversations");
        if (!(raw instanceof List<?> list)) return out;
        for (Object o : list) {
            if (o instanceof Map<?, ?> m) {
                Map<String, Object> mm = (Map<String, Object>) m;
                Object roleRaw = mm.get("role") != null ? mm.get("role") : mm.get("from");
                Object contentRaw = mm.get("content") != null
                        ? mm.get("content") : mm.get("value");
                out.add(new Template.Message(
                        roleRaw == null ? "user" : String.valueOf(roleRaw),
                        contentRaw == null ? "" : String.valueOf(contentRaw)));
            }
        }
        return out;
    }

    /** Extracts the image paths from a raw row, resolving them. */
    public static List<Path> imagesOf(Map<String, Object> row, Path mediaDir)
            throws IOException {
        List<Path> out = new ArrayList<>();
        Object raw = row.get("images");
        if (raw == null) raw = row.get("image");
        List<Object> items = new ArrayList<>();
        if (raw instanceof String s) {
            items.add(s);
        } else if (raw instanceof List<?> list) {
            items.addAll(list);
        }
        for (Object o : items) {
            if (o == null) continue;
            String s = String.valueOf(o);
            Path p = Path.of(s);
            if (!p.isAbsolute() && mediaDir != null) {
                Path candidate = mediaDir.resolve(s);
                if (Files.exists(candidate)) {
                    p = candidate;
                } else {
                    Path byName = mediaDir.resolve(p.getFileName().toString());
                    if (Files.exists(byName)) p = byName;
                }
            }
            if (!Files.exists(p)) {
                throw new IOException("Image not found: " + p.toAbsolutePath()
                        + " (referenced by the dataset row)");
            }
            out.add(p);
        }
        return out;
    }
}
