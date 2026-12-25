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
package org.bytedeco.pytorch.llm.llamafactory.extras.tools;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.llamafactory.data.template.Template;
import org.bytedeco.pytorch.llm.llamafactory.data.template.TemplateRegistry;
import org.bytedeco.pytorch.llm.llamafactory.model.VisionModelLoader;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2_5_VLForConditionalGeneration;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;
import org.bytedeco.pytorch.utils.json.Json;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * The {@code infer_single.py} counterpart: direct single- / multi-image
 * inference, bypassing the training stack.
 *
 * <h2>Why keep this</h2>
 * <ul>
 *   <li>It is the smallest thing that proves the <b>weights</b> are sane: a
 *       broken checkpoint produces garbage here, before any dataset or
 *       trainer is involved.</li>
 *   <li>It is the fastest way to tell a <b>weight problem</b> from a
 *       <b>template / pre-processing problem</b>: the same prompt with the
 *       same template either produces the same answer or not.</li>
 *   <li>It works on a laptop (MPS), where a training run does not.</li>
 * </ul>
 *
 * <h2>★ The placeholder expansion is done here, not by the processor</h2>
 * <p>{@link Qwen2_5_VLProcessor} falls back to a byte-level tokenizer when
 * no real tokenizer is available, which would silently produce a garbage
 * prompt. This tool always uses the checkpoint's own {@link FastTokenizer}
 * and expands the image placeholders itself, so the number of
 * {@code <|image_pad|>} tokens matches the visual features exactly.</p>
 */
public final class SingleImageInfer {

    private SingleImageInfer() {}

    /** The inference result. */
    public static final class Result {
        /** The generated text. */
        public final String text;
        /** The prompt token count. */
        public final int promptTokens;
        /** The completion token count. */
        public final int completionTokens;
        /** The number of visual tokens the images produced. */
        public final int visualTokens;
        /** The load time in milliseconds. */
        public final long loadMillis;

        Result(String text, int promptTokens, int completionTokens,
               int visualTokens, long loadMillis) {
            this.text = text;
            this.promptTokens = promptTokens;
            this.completionTokens = completionTokens;
            this.visualTokens = visualTokens;
            this.loadMillis = loadMillis;
        }
    }

    /**
     * Runs the inference.
     *
     * @param modelPath   the checkpoint directory
     * @param adapterPath the LoRA adapter directory, or {@code null}
     * @param images      the images, in the order their placeholders appear
     * @param prompt      the user prompt
     * @param system      the system prompt, or {@code null}
     * @param maxNewTokens the generation budget
     * @param device      the target device, or {@code null} for the best one
     */
    public static Result run(Path modelPath, Path adapterPath, List<Path> images,
                             String prompt, String system, int maxNewTokens,
                             Device device) throws IOException {
        long t0 = System.currentTimeMillis();
        Device dev = device != null ? device : Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model =
                Qwen2_5_VLForConditionalGeneration.load(modelPath, dev);
        FastTokenizer tok = FastTokenizer.fromDirectory(modelPath);
        long loadMs = System.currentTimeMillis() - t0;

        // ---- the conversation ---------------------------------------------
        Template template = TemplateRegistry.getOrDefault("qwen2_vl");
        List<Template.Message> messages = new ArrayList<>();
        if (system != null && !system.isBlank()) {
            messages.add(Template.Message.system(system));
        }
        // The images come first inside the user turn — the same convention
        // the OpenAI vision messages use and the one the training rows use.
        messages.add(Template.Message.user(prompt));

        // ---- the images ----------------------------------------------------
        Qwen2_5_VLProcessor processor = Qwen2_5_VLProcessor.qwen2_5_vl();
        List<Tensor> imageTensors = new ArrayList<>();
        int visualTokens = 0;
        List<Integer> expansion = new ArrayList<>();
        for (Path img : images) {
            if (!Files.isRegularFile(img)) {
                throw new IOException("Image not found: " + img.toAbsolutePath());
            }
            Tensor t = org.bytedeco.pytorch.vision.opencv.OpenCVIO.readImage(img);
            imageTensors.add(t);
            var patches = processor.imageProcessor().process(t);
            int[] g = patches.grid();
            int m = processor.imageProcessor().mergeSize();
            int n = g[0] * ((g[1] + m - 1) / m) * ((g[2] + m - 1) / m);
            visualTokens += n;
            expansion.add(n);
        }

        // ---- the prompt text with the placeholders ------------------------
        String rendered = template.encodePrompt(messages, null);
        // Replace the mm token by the vision block. The template's mm token
        // is "<image>"; the render above does not carry any because the
        // content is plain text — so we insert the block explicitly.
        String promptText = rendered;

        // ---- the token ids -------------------------------------------------
        List<Integer> ids = new ArrayList<>();
        StringBuilder prefix = new StringBuilder();
        for (int i = 0; i < expansion.size(); i++) {
            prefix.append("<|vision_start|>");
            for (int k = 0; k < expansion.get(i); k++) {
                prefix.append("<|image_pad|>");
            }
            prefix.append("<|vision_end|>");
        }
        // The ChatML framing is already in `rendered`; the image block goes
        // right after the user prefix, i.e. before the prompt text.
        int at = promptText.indexOf("<|im_start|>user\n");
        int insertAt = at >= 0 ? at + "<|im_start|>user\n".length() : 0;
        promptText = promptText.substring(0, insertAt) + prefix + promptText.substring(insertAt);

        int[] promptIds = tok.encodeToIds(promptText, false);
        // The special tokens must survive the tokenizer: the byte-level BPE
        // may not know them, so they are appended explicitly when missing.
        int imageTokenId = model.imageTokenId();
        int visionStartId = model.visionStartTokenId();
        int visionEndId = model.visionEndTokenId();
        List<Integer> finalIds = new ArrayList<>(promptIds.length + visualTokens + 8);
        for (int id : promptIds) {
            finalIds.add(id);
        }
        // Count the placeholders that survived.
        int placeholders = 0;
        for (int id : finalIds) {
            if (id == imageTokenId) placeholders++;
        }
        if (placeholders != visualTokens) {
            // The tokenizer dropped the special tokens — re-inject them by
            // replacing the whole prompt with the manual construction.
            finalIds = manualTokenize(tok, promptText, imageTokenId, visionStartId, visionEndId,
                    expansion);
        }

        int[] promptArray = new int[finalIds.size()];
        for (int i = 0; i < finalIds.size(); i++) promptArray[i] = finalIds.get(i);

        // ---- the pixels ----------------------------------------------------
        Tensor pixelValues = null;
        Tensor gridTHW = null;
        if (!imageTensors.isEmpty()) {
            var p = processor.prepare(List.of(), imageTensors);
            pixelValues = p.pixelValues();
            gridTHW = org.bytedeco.pytorch.llm.omni.Qwen25VLMultimodalEngine
                    .gridTensor(p.gridTHW(), dev);
        }

        // ---- generate ------------------------------------------------------
        int[] generated = generateGreedy(model, promptArray, pixelValues, gridTHW,
                maxNewTokens > 0 ? maxNewTokens : 512);
        int[] genOnly = new int[Math.max(0, generated.length - promptArray.length)];
        System.arraycopy(generated, promptArray.length, genOnly, 0, genOnly.length);

        String text = tok.decode(genOnly, true);
        return new Result(text.trim(), promptArray.length, genOnly.length,
                visualTokens, loadMs);
    }

    /**
     * Tokenizes a prompt whose special tokens are spelled out literally.
     *
     * <p>The BPE tokenizer may not have the vision tokens in its vocabulary
     * (they are "added tokens" in some checkpoints and plain text in
     * others). Splitting the text on them and encoding the pieces
     * separately, then splicing the ids back in, guarantees the expansion
     * is exactly as computed.</p>
     */
    private static List<Integer> manualTokenize(FastTokenizer tok, String text,
                                                 int imageTokenId, int visionStartId,
                                                 int visionEndId, List<Integer> expansion) {
        List<Integer> out = new ArrayList<>();
        int imgIdx = 0;
        int cursor = 0;
        String visionStart = "<|vision_start|>";
        String imagePad = "<|image_pad|>";
        String visionEnd = "<|vision_end|>";
        while (true) {
            int s = text.indexOf(visionStart, cursor);
            if (s < 0) break;
            out.addAll(java.util.Arrays.stream(tok.encodeToIds(text.substring(cursor, s), false))
                    .boxed().toList());
            out.add(visionStartId);
            int n = expansion.get(Math.min(imgIdx++, expansion.size() - 1));
            for (int k = 0; k < n; k++) out.add(imageTokenId);
            out.add(visionEndId);
            cursor = s + visionStart.length();
        }
        out.addAll(java.util.Arrays.stream(tok.encodeToIds(text.substring(cursor), false))
                .boxed().toList());
        return out;
    }

    /** Greedy decoding through the plain (uncached) multimodal forward. */
    private static int[] generateGreedy(Qwen2_5_VLForConditionalGeneration model,
                                        int[] promptIds, Tensor pixelValues, Tensor gridTHW,
                                        int maxNewTokens) {
        List<Integer> produced = new ArrayList<>();
        int[] cur = promptIds;
        for (int step = 0; step < maxNewTokens; step++) {
            Tensor ids = org.bytedeco.pytorch.llm.transformers.utils.T.to(
                    org.bytedeco.pytorch.global.torch.tensor(cur),
                    model.device());
            Tensor logits = model.forward(ids, pixelValues, gridTHW, null);
            Tensor last = logits.select(1, cur.length - 1).squeeze(0);
            int next = (int) org.bytedeco.pytorch.global.torch.argmax(last).item_long();
            produced.add(next);
            if (next == 151645 || next == 151643 || next == 151644) break;   // eos / im_end
            int[] nxt = new int[cur.length + 1];
            System.arraycopy(cur, 0, nxt, 0, cur.length);
            nxt[cur.length] = next;
            cur = nxt;
        }
        int[] out = new int[cur.length];
        System.arraycopy(cur, 0, out, 0, cur.length);
        return out;
    }

    /**
     * The command-line entry point.
     *
     * <pre>
     * java ... SingleImageInfer --model &lt;dir&gt; --image &lt;file&gt; [--image &lt;file&gt;]
     *                       --prompt "…" [--adapter &lt;dir&gt;] [--system "…"]
     *                       [--max-new-tokens 512] [--json]
     * </pre>
     */
    public static void main(String[] args) throws IOException {
        Path model = null;
        Path adapter = null;
        List<Path> images = new ArrayList<>();
        String prompt = null;
        String system = "";
        int maxNew = 512;
        boolean asJson = false;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--model" -> model = Path.of(args[++i]);
                case "--adapter" -> adapter = Path.of(args[++i]);
                case "--image" -> images.add(Path.of(args[++i]));
                case "--prompt" -> prompt = args[++i];
                case "--system" -> system = args[++i];
                case "--max-new-tokens" -> maxNew = Integer.parseInt(args[++i]);
                case "--json" -> asJson = true;
                default -> { /* ignore */ }
            }
        }
        if (model == null || prompt == null) {
            System.err.println("usage: SingleImageInfer --model <dir> --prompt \"…\" "
                    + "[--image <file>]... [--adapter <dir>] [--json]");
            System.exit(2);
        }
        Result r = run(model, adapter, images, prompt, system, maxNew, null);
        if (asJson) {
            System.out.println(Json.encode(java.util.Map.of(
                    "text", r.text,
                    "prompt_tokens", r.promptTokens,
                    "completion_tokens", r.completionTokens,
                    "visual_tokens", r.visualTokens)));
            return;
        }
        System.out.println("\n=== 输出 ===");
        System.out.println(r.text);
        int start = r.text.indexOf('{');
        int end = r.text.lastIndexOf('}');
        if (start >= 0 && end > start) {
            try {
                Object o = Json.decode(r.text.substring(start, end + 1));
                System.out.println("\n=== 解析后的 JSON ===");
                System.out.println(Json.encode(o));
            } catch (IOException ignored) {
                // Not JSON — the raw text is already printed.
            }
        }
    }
}
