/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Herve Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception,
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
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
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.tokenizers.DirectoryTokenizerLoader;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.image_processing.QwenVLImageProcessor;
import org.bytedeco.pytorch.utils.json.Json;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * HF-compatible multimodal processor for the Qwen2.5-VL / Qwen3-VL / Qwen3.5
 * family ({@code Qwen3VLProcessor}).
 *
 * <p>Reproduces {@code AutoProcessor.from_pretrained(...).apply_chat_template(...)}
 * and {@code processor(text=..., images=..., return_tensors="pt")}:
 * <ul>
 *   <li>chat template with optional system turn, image blocks wrapped in
 *       {@code <|vision_start|><|image_pad|><|vision_end|>} and the Qwen3.5
 *       {@code <think>\n\n</think>\n\n} assistant prefix</li>
 *   <li>{@code smart_resize} using {@code size.shortest_edge} / {@code longest_edge}
 *       from {@code preprocessor_config.json}</li>
 *   <li>(x - mean) / std normalization with per-config {@code image_mean/std}</li>
 *   <li>merge-block-major patchification {@code [nPatches, C*t*p*p]}</li>
 *   <li>expansion of each {@code <|image_pad|>} into exactly the number of
 *       merged visual tokens produced by the corresponding image</li>
 *   <li>{@code attention_mask} and {@code mm_token_type_ids}</li>
 * </ul>
 */
public class Qwen3VLProcessor implements Processor {

    public static final String VERSION = "4.0";
    public static final String IMAGE_PLACEHOLDER = "<|image_pad|>";
    public static final String VISION_START = "<|vision_start|>";
    public static final String VISION_END = "<|vision_end|>";

    private final FastTokenizer tokenizer;
    private final QwenVLImageProcessor imageProcessor;
    private final int imageTokenId;
    private final int visionStartTokenId;
    private final int visionEndTokenId;
    private final int padTokenId;
    private final String modelType;
    private final boolean enableThinking;
    private volatile boolean closed;

    /** One content item in a chat message. */
    public record Content(String type, Object data) {
        public static Content text(String t) { return new Content("text", t); }
        public static Content image(Object img) { return new Content("image", img); }
    }

    /** One chat message. */
    public record Message(String role, List<Content> content) {
        public static Message of(String role, String text) {
            return new Message(role, List.of(Content.text(text)));
        }
        public static Message of(String role, Content... items) {
            return new Message(role, Arrays.asList(items));
        }
        public static Message user(Object image, String text) {
            return new Message("user", List.of(Content.image(image), Content.text(text)));
        }
    }

    /** Exact HF {@code BatchFeature} output. */
    public record BatchFeature(Tensor inputIds, Tensor attentionMask,
                               Tensor mmTokenTypeIds, Tensor pixelValues,
                               Tensor imageGridTHW, int[] visualCounts,
                               String chatText) {
        public long seqLen() { return inputIds.size(1); }
        public int numImageTokens() {
            int s = 0;
            for (int c : visualCounts) s += c;
            return s;
        }
    }

    public Qwen3VLProcessor(FastTokenizer tokenizer, QwenVLImageProcessor imageProcessor,
                         int imageTokenId, int visionStartTokenId, int visionEndTokenId,
                         int padTokenId, String modelType, boolean enableThinking) {
        this.tokenizer = tokenizer;
        this.imageProcessor = imageProcessor;
        this.imageTokenId = imageTokenId;
        this.visionStartTokenId = visionStartTokenId;
        this.visionEndTokenId = visionEndTokenId;
        this.padTokenId = padTokenId;
        this.modelType = modelType == null ? "" : modelType.toLowerCase();
        this.enableThinking = enableThinking;
    }

    /** Load tokenizer + preprocessor_config.json from a local model directory. */
    public static Qwen3VLProcessor fromPretrained(Path dir) throws Exception {
        FastTokenizer tok = DirectoryTokenizerLoader.load(dir);
        int patch = 16, tPatch = 2, merge = 2;
        int shortestEdge = 65536, longestEdge = 16777216;
        double[] mean = {0.5, 0.5, 0.5}, std = {0.5, 0.5, 0.5};
        String modelType = "";
        Path pp = dir.resolve("preprocessor_config.json");
        if (Files.isRegularFile(pp)) {
            Map<String, Object> cfg = Json.decodeObject(Files.readString(pp));
            patch = intOf(cfg.get("patch_size"), patch);
            tPatch = intOf(cfg.get("temporal_patch_size"), tPatch);
            merge = intOf(cfg.get("merge_size"), merge);
            if (cfg.get("size") instanceof Map<?, ?> sz) {
                shortestEdge = intOf(sz.get("shortest_edge"), shortestEdge);
                longestEdge = intOf(sz.get("longest_edge"), longestEdge);
            }
            mean = doubleArray(cfg.get("image_mean"), mean);
            std = doubleArray(cfg.get("image_std"), std);
            if (cfg.get("processor_class") instanceof String pc) modelType = pc;
        }
        // config.json carries the authoritative model_type ("qwen3_5_text" vs "qwen3_vl");
        // preprocessor_config.json's processor_class is "Qwen3VLProcessor" for both.
        Path cfgPath = dir.resolve("config.json");
        if (Files.isRegularFile(cfgPath)) {
            Map<String, Object> cfg = Json.decodeObject(Files.readString(cfgPath));
            if (cfg.get("model_type") instanceof String mt && !mt.isEmpty()) modelType = mt;
        }
        final int fPatch = patch, fMerge = merge;
        final int fShortest = shortestEdge, fLongest = longestEdge;
        QwenVLImageProcessor img = new QwenVLImageProcessor(patch, tPatch, merge,
                shortestEdge, longestEdge) {
            @Override
            public int[] smartResize(int height, int width) {
                return smartResizeEdges(height, width, fShortest, fLongest, fPatch * fMerge);
            }
        };
        img.setNormalization(mean, std);
        return new Qwen3VLProcessor(tok, img,
                tok.tokenToId(IMAGE_PLACEHOLDER),
                tok.tokenToId(VISION_START),
                tok.tokenToId(VISION_END),
                tok.tokenToId("<|endoftext|>"),
                modelType, modelType.contains("qwen3_5"));
    }

    /** HF smart_resize with shortest_edge / longest_edge pixel bounds. */
    public static int[] smartResizeEdges(int height, int width, int shortestEdge,
                                         int longestEdge, int factor) {
        if (shortestEdge <= 0 && longestEdge <= 0) {
            return new int[]{height, width};
        }
        double hBar = height, wBar = width;
        if (longestEdge > 0 && (hBar * wBar > longestEdge)) {
            double beta = Math.sqrt((double) height * width / longestEdge);
            hBar = Math.floor(height / beta / factor) * factor;
            wBar = Math.floor(width / beta / factor) * factor;
        } else if (shortestEdge > 0 && (hBar * wBar < shortestEdge)) {
            double beta = Math.sqrt((double) shortestEdge / ((double) height * width));
            hBar = Math.ceil(height * beta / factor) * factor;
            wBar = Math.ceil(width * beta / factor) * factor;
        } else {
            hBar = Math.floor(height / factor) * factor;
            wBar = Math.floor(width / factor) * factor;
        }
        hBar = Math.max(factor, hBar);
        wBar = Math.max(factor, wBar);
        return new int[]{(int) hBar, (int) wBar};
    }

    public boolean enableThinking() { return enableThinking; }
    public String modelType() { return modelType; }
    public FastTokenizer tokenizer() { return tokenizer; }
    public QwenVLImageProcessor imageProcessor() { return imageProcessor; }
    public int imageTokenId() { return imageTokenId; }
    public int padTokenId() { return padTokenId; }

    /**
     * Render the Qwen chat template exactly as HF {@code apply_chat_template}
     * does (tokenize=false).  For Qwen3.5 the assistant turn is prefixed with
     * {@code <think>\n\n</think>\n\n}.
     */
    public String applyChatTemplate(List<Message> messages, boolean addGenerationPrompt) {
        StringBuilder sb = new StringBuilder();
        for (Message msg : messages) {
            sb.append("<|im_start|>").append(msg.role()).append('\n');
            if (msg.role().equals("assistant") && enableThinking) {
                sb.append("<think>\n\n</think>\n\n");
            }
            for (Content c : msg.content()) {
                if ("image".equals(c.type()) || "image_url".equals(c.type()) || "video".equals(c.type())) {
                    sb.append(VISION_START).append(IMAGE_PLACEHOLDER).append(VISION_END);
                } else if (c.data() != null) {
                    sb.append(c.data());
                }
            }
            sb.append("<|im_end|>\n");
        }
        if (addGenerationPrompt) {
            sb.append("<|im_start|>assistant\n");
            if (enableThinking) sb.append("<think>\n\n</think>\n\n");
        }
        return sb.toString();
    }

    /** Encode raw chat text (with a single {@code <|image_pad|>} per image). */
    public int[] encodeChatText(String text) {
        return tokenizer.encode(text, false).ids();
    }

    /** One-call HF-equivalent processing of a chat + images. */
    public BatchFeature processChat(List<Message> messages, List<?> images) throws Exception {
        String chatText = applyChatTemplate(messages, false);
        return process(chatText, images, chatText);
    }

    /**
     * HF-equivalent {@code processor(text=[chatText], images=[...], return_tensors="pt")}.
     * The chat text may already contain 64 {@code <|image_pad|>} placeholders
     * (as produced by an external Jinja template) or a single placeholder per
     * image; both are supported.
     */
    public BatchFeature process(String chatText, List<?> images) throws Exception {
        return process(chatText, images, chatText);
    }

    private BatchFeature process(String text, List<?> images, String chatText) throws Exception {
        List<Tensor> imageTensors = new ArrayList<>();
        if (images != null) {
            for (Object o : images) imageTensors.add(QwenVLProcessor.asTensor(o));
        }

        int[] visualCounts = new int[imageTensors.size()];
        QwenVLImageProcessor.Patches[] patchList = new QwenVLImageProcessor.Patches[imageTensors.size()];
        for (int i = 0; i < imageTensors.size(); i++) {
            Tensor t = imageTensors.get(i);
            int h = (int) t.size(1), w = (int) t.size(2);
            visualCounts[i] = imageProcessor.numVisualTokens(h, w);
            patchList[i] = imageProcessor.process(t);
        }

        int[] rawIds = tokenizer.encode(text, false).ids();
        int[] ids = expandOrValidatePlaceholders(rawIds, visualCounts);

        int len = ids.length;
        long[] idsLong = new long[len];
        long[] attn = new long[len];
        long[] mmType = new long[len];
        int imgIdx = 0;
        int seenInBlock = 0;
        int blockRemaining = 0;
        if (visualCounts.length > 0) blockRemaining = visualCounts[0];
        boolean inVision = false;
        for (int i = 0; i < len; i++) {
            idsLong[i] = ids[i];
            attn[i] = 1;
            if (visionStartTokenId >= 0 && ids[i] == visionStartTokenId) {
                inVision = true;
                seenInBlock = 0;
            }
            if (inVision && ids[i] == imageTokenId) {
                mmType[i] = 1;
                seenInBlock++;
                if (seenInBlock >= blockRemaining) {
                    inVision = false;
                    imgIdx++;
                    if (imgIdx < visualCounts.length) blockRemaining = visualCounts[imgIdx];
                }
            }
        }

        Tensor inputIds = torch.tensor(idsLong, new org.bytedeco.pytorch.TensorOptions(torch.ScalarType.Long))
                .reshape(1, len);
        Tensor attentionMask = torch.tensor(attn, new org.bytedeco.pytorch.TensorOptions(torch.ScalarType.Long))
                .reshape(1, len);
        Tensor mmTypeIds = torch.tensor(mmType, new org.bytedeco.pytorch.TensorOptions(torch.ScalarType.Long))
                .reshape(1, len);
        Tensor pixelValues = null;
        Tensor gridTHW = null;
        if (patchList.length > 0) {
            TensorVector tvs = new TensorVector();
            long[] grid = new long[patchList.length * 3];
            for (int i = 0; i < patchList.length; i++) {
                tvs.push_back(patchList[i].pixelValues());
                grid[3 * i] = patchList[i].grid()[0];
                grid[3 * i + 1] = patchList[i].grid()[1];
                grid[3 * i + 2] = patchList[i].grid()[2];
            }
            pixelValues = torch.cat(tvs, 0);
            gridTHW = torch.tensor(grid, new org.bytedeco.pytorch.TensorOptions(torch.ScalarType.Long))
                    .reshape(patchList.length, 3);
        }
        return new BatchFeature(inputIds, attentionMask, mmTypeIds, pixelValues, gridTHW,
                visualCounts, chatText);
    }

    /**
     * Replace each single {@code <|image_pad|>} placeholder with exactly
     * {@code visualCounts[i]} consecutive tokens.  If the text already contains
     * the exact expanded count (e.g. from Python's chat template), keep it.
     */
    int[] expandOrValidatePlaceholders(int[] ids, int[] counts) {
        if (counts.length == 0) return ids;
        List<Integer> positions = new ArrayList<>();
        for (int i = 0; i < ids.length; i++) if (ids[i] == imageTokenId) positions.add(i);
        if (positions.isEmpty()) return ids;
        int totalExpected = Arrays.stream(counts).sum();
        if (positions.size() == totalExpected) return ids; // already expanded
        if (positions.size() != counts.length) {
            throw new IllegalArgumentException("Expected " + counts.length + " or " + totalExpected
                    + " image placeholders, found " + positions.size());
        }
        int extra = 0;
        for (int c : counts) extra += c - 1;
        int[] out = new int[ids.length + extra];
        int dst = 0, imgIdx = 0, posIdx = 0;
        for (int src = 0; src < ids.length; src++) {
            if (posIdx < positions.size() && positions.get(posIdx) == src) {
                int count = counts[Math.min(imgIdx, counts.length - 1)];
                for (int k = 0; k < count; k++) out[dst++] = imageTokenId;
                imgIdx++;
                posIdx++;
            } else {
                out[dst++] = ids[src];
            }
        }
        return out;
    }

    private static int intOf(Object o, int def) {
        if (o instanceof Number n) return n.intValue();
        if (o == null) return def;
        try { return Integer.parseInt(String.valueOf(o).trim()); }
        catch (NumberFormatException e) { return def; }
    }

    private static double[] doubleArray(Object o, double[] def) {
        if (!(o instanceof List<?> list) || list.size() != def.length) return def;
        double[] out = new double[def.length];
        for (int i = 0; i < def.length; i++) out[i] = ((Number) list.get(i)).doubleValue();
        return out;
    }

    @Override public String version() { return VERSION; }
    @Override public List<Modality> supportedModalities() {
        return Arrays.asList(Modality.TEXT, Modality.IMAGE, Modality.VIDEO);
    }
    @Override public TextOutput processText(String text, boolean addSpecialTokens) {
        return new TextOutput(tokenizer.encode(text, addSpecialTokens).ids(), null, 0);
    }
    @Override public TextOutput processTextBatch(List<String> texts) {
        List<org.bytedeco.pytorch.llm.tokenizers.Encoding> enc = tokenizer.encodeBatch(texts, false);
        int total = 0;
        for (var e : enc) total += e.ids().length;
        int[] ids = new int[total];
        int pos = 0;
        for (var e : enc) { System.arraycopy(e.ids(), 0, ids, pos, e.ids().length); pos += e.ids().length; }
        return new TextOutput(ids, null, 0);
    }
    @Override public ImageOutput processImage(Object image) {
        Tensor t = QwenVLProcessor.asTensor(image);
        int h = (int) t.size(1), w = (int) t.size(2);
        int[] g = imageProcessor.gridFor(h, w);
        return new ImageOutput(t, h, w, g[1], g[2], imageProcessor.numVisualTokens(h, w),
                new long[]{h, w}, new long[]{h, w});
    }
    @Override public List<ImageOutput> processImageBatch(List<?> images) {
        List<ImageOutput> out = new ArrayList<>();
        for (Object o : images) out.add(processImage(o));
        return out;
    }
    @Override public AudioOutput processAudio(Object audio) {
        throw new UnsupportedOperationException("Qwen3-VL does not support audio");
    }
    @Override public VideoOutput processVideo(Object video) {
        throw new UnsupportedOperationException("Qwen3-VL video requires a dedicated pipeline");
    }
    @Override public ProcessorOutput process(ProcessingInput input) {
        try {
            String text = input.text() != null ? input.text()
                    : (input.texts() != null && !input.texts().isEmpty() ? input.texts().get(0) : "");
            BatchFeature f = process(text, input.images());
            return ProcessorOutput.builder().inputIds(f.inputIds())
                    .pixelValues(f.pixelValues()).imageGridTHW(f.imageGridTHW())
                    .metadata(Map.of("numImageTokens", f.numImageTokens(),
                            "imageTokenId", imageTokenId, "chatText", f.chatText()))
                    .build();
        } catch (Exception e) {
            throw new RuntimeException("Qwen3VLProcessor.process failed", e);
        }
    }
    @Override public String decode(int[] tokenIds) { return tokenizer.decode(tokenIds, true); }
    @Override public ProcessorStats getStats() { return new ProcessorStats(0, 0, 0, 0, 0, 0); }
    @Override public void resetStats() { }
    @Override public boolean isClosed() { return closed; }
    @Override public void close() { closed = true; }
}
