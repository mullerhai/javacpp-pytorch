package org.bytedeco.pytorch.llm.omni;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.omni.media.AudioSynthesizer;
import org.bytedeco.pytorch.llm.omni.media.SceneRenderer;
import org.bytedeco.pytorch.llm.omni.media.VideoWriter;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2_5_VLForConditionalGeneration;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * The omni generation orchestrator: turns a request into media on disk.
 *
 * <p>Four generation stages, all driven by the same Qwen2.5-VL model:</p>
 * <ol>
 *   <li><b>Text</b> — a multi-turn conversation; every turn is generated with
 *       the KV-cached engine and appended to a transcript file.</li>
 *   <li><b>Image</b> — the model writes a scene spec, and the spec is
 *       rendered to a PNG.</li>
 *   <li><b>Audio</b> — the model writes a music spec, and the spec is
 *       synthesized to a WAV.</li>
 *   <li><b>Video</b> — the model writes a storyboard, and the storyboard is
 *       rendered to an AVI.</li>
 * </ol>
 *
 * <p>Every stage goes through the KV-cached + SSD-accelerated decode path,
 * so the whole run benefits from the attention/cache acceleration stack.</p>
 */
public final class OmniGenerationPipeline implements AutoCloseable {

    private final Qwen2_5_VLForConditionalGeneration model;
    private final org.bytedeco.pytorch.llm.tokenizers.FastTokenizer tokenizer;
    private final Qwen2_5_VLProcessor processor;
    private final Device device;
    private final Qwen25VLCachedEngine engine;
    private final SsdDraftModel draft;
    private final int numSpecTokens;
    private final Random rng;

    private final File outputDir;

    public OmniGenerationPipeline(Path modelDir, File outputDir, int numDraftLayers,
                                  int numSpecTokens) throws Exception {
        this.outputDir = outputDir;
        this.outputDir.mkdirs();
        this.numSpecTokens = numSpecTokens;
        this.rng = new Random(1234);
        this.device = Qwen2_5_VLForConditionalGeneration.bestDevice();
        this.model = Qwen2_5_VLForConditionalGeneration.load(modelDir, this.device);
        this.tokenizer = org.bytedeco.pytorch.llm.tokenizers.FastTokenizer.fromDirectory(modelDir);
        this.processor = Qwen2_5_VLProcessor.qwen2_5_vl();

        // 36 layers, 16 Q heads (2 KV heads → GQA 8:1), headDim 128.
        //
        // ★ The block budget is 2048, not 8192.
        //
        // Each block costs 2 (K+V) × blockSize(16) × heads(16) × dim(128)
        // × 2 bytes = 128 KiB per layer, i.e. 4.5 MiB for all 36 layers.
        // With 8192 blocks the cache could hold 36 GB — far past the 20 GiB
        // MPS allocation limit, so the allocator died with "MPS backend out of
        // memory" long before the cache was actually full.
        //
        // 2048 blocks = 9 GiB = 32 768 tokens of KV, which is plenty for the
        // generation runs and leaves headroom for the model weights (7.5 GiB)
        // and the activations.
        this.engine = new Qwen25VLCachedEngine(model, processor, device,
                36, 16, 128, 16, 2048, 256);
        this.draft = new SsdDraftModel(model, device, numDraftLayers, 16, 128, 16, 2048);
    }

    public Qwen25VLCachedEngine engine() { return engine; }
    public File outputDir() { return outputDir; }

    // =====================================================================
    // Core generation
    // =====================================================================

    /**
     * Generate a completion for a prompt, using the KV-cached + SSD path.
     *
     * @param prompt the prompt text
     * @param maxTokens how many tokens to generate
     * @return the generated text
     */
    public String generate(String prompt, int maxTokens) throws Exception {
        // ---- the ChatML prompt ----
        String full = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                + "<|im_start|>user\n" + prompt + "<|im_end|>\n"
                + "<|im_start|>assistant\n";

        int[] ids = tokenizer.encodeToIds(full, false);
        if (ids.length == 0) return "";

        Qwen25VLCachedEngine.Session session = engine.createSession(ids, List.of());

        StringBuilder out = new StringBuilder();
        int produced = 0;
        // The SSD path needs a couple of tokens to amortize its overhead.
        boolean useSsd = numSpecTokens > 1 && maxTokens > 4;

        while (produced < maxTokens) {
            boolean hitEos = false;
            if (useSsd) {
                int n = engine.decodeSpeculative(session, draft, numSpecTokens, rng);
                if (n <= 0) break;
                for (int t : session.producedTokens.subList(produced, session.producedTokens.size())) {
                    if (Qwen25VLCachedEngine.isEos(t)) { hitEos = true; break; }
                    out.append(tokenizer.decode(new int[]{t}));
                }
                produced = session.producedTokens.size();
            } else {
                int t = engine.decodeNext(session);
                produced = session.producedTokens.size();
                if (Qwen25VLCachedEngine.isEos(t)) hitEos = true;
                else out.append(tokenizer.decode(new int[]{t}));
                if (produced >= maxTokens) break;
            }
            // The end-of-turn marker is detected by TOKEN ID, not by string.
            //
            // Qwen2.5-VL's tokenizer_config.json stores its special tokens
            // with an EMPTY content string, so decoding id 151645 yields an
            // empty string and a string-based check can never fire. Every
            // generation therefore ran to the full token budget instead of
            // stopping at the end of its turn.
            if (hitEos) break;
        }
        return out.toString().trim();
    }

    // =====================================================================
    // Stage 1 — text: a 20-turn conversation
    // =====================================================================

    /**
     * Run a multi-turn conversation and write the transcript to disk.
     *
     * <p>Each turn reuses the previous turns' KV cache through the prefix
     * cache — that is the whole point of a radix prefix tree: turn 20's
     * prefill only has to compute what turn 19 didn't already.</p>
     *
     * @param topic the conversation topic
     * @param turns how many turns
     * @return the transcript file
     */
    public File generateConversation(String topic, int turns, List<String> userTurns)
            throws Exception {
        StringBuilder transcript = new StringBuilder();
        transcript.append("# Conversation: ").append(topic).append("\n\n");

        List<int[]> history = new ArrayList<>();
        StringBuilder chatSoFar = new StringBuilder();
        chatSoFar.append("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");

        for (int i = 0; i < turns; i++) {
            String user = i < userTurns.size() ? userTurns.get(i)
                    : "Continue the conversation with point " + (i + 1) + ".";
            chatSoFar.append("<|im_start|>user\n").append(user).append("<|im_end|>\n");
            // The assistant turn marker MUST be part of the prompt.
            // Without it the prompt reads as a finished user turn, so the
            // model immediately emits the end-of-turn token and the reply
            // comes back empty.
            chatSoFar.append("<|im_start|>assistant\n");

            // Rebuild the token ids from the full history — the prefix cache
            // will match everything up to the previous turn.
            int[] ids = tokenizer.encodeToIds(chatSoFar.toString(), false);
            Qwen25VLCachedEngine.Session session = engine.createSession(ids, List.of());

            StringBuilder out = new StringBuilder();
            int produced = 0;
            // Stop at the end-of-turn marker (checked by token id) or at the
            // turn budget.
            while (produced < 140) {
                int t = engine.decodeNext(session);
                produced = session.producedTokens.size();
                if (Qwen25VLCachedEngine.isEos(t)) break;
            }
            for (int t : session.producedTokens) {
                if (Qwen25VLCachedEngine.isEos(t)) break;
                out.append(tokenizer.decode(new int[]{t}));
            }
            String reply = out.toString().trim();

            transcript.append("## Turn ").append(i + 1).append("\n\n");
            transcript.append("**User:** ").append(user).append("\n\n");
            transcript.append("**Assistant:** ").append(reply).append("\n\n");

            chatSoFar.append("<|im_start|>assistant\n").append(reply).append("<|im_end|>\n");
            history.add(ids);
        }

        File out = new File(outputDir, "text/");
        out.mkdirs();
        File file = new File(out, sanitize(topic) + ".md");
        Files.writeString(file.toPath(), transcript.toString(), StandardCharsets.UTF_8);
        return file;
    }

    // =====================================================================
    // Stage 2 — image: the model writes a scene spec, we render it
    // =====================================================================

    /**
     * Generate an image.
     *
     * @param prompt the image description
     * @return the PNG file
     */
    public File generateImage(String prompt, int index) throws Exception {
        String specPrompt = "Describe this image as a scene specification.\n"
                + "Use EXACTLY this format and nothing else:\n"
                + "TITLE: <short title>\n"
                + "BG: <gradient|sunset|night|solid>\n"
                + "PALETTE: #RRGGBB,#RRGGBB,#RRGGBB\n"
                + "OBJ <circle|rect|triangle|polygon|line> x=<0-1> y=<0-1> w=<0-1> h=<0-1> "
                + "color=#RRGGBB label=<word>\n"
                + "Add 4 to 8 OBJ lines.\n"
                + "Image description: " + prompt;

        String spec = generate(specPrompt, 220);
        SceneRenderer.Scene scene = SceneRenderer.parse(spec);

        File dir = new File(outputDir, "images/");
        dir.mkdirs();
        File file = new File(dir, String.format("image_%02d.png", index));
        SceneRenderer.render(scene, 768, 768, file);

        // Keep the spec next to the image so the result is reproducible.
        Files.writeString(new File(dir, String.format("image_%02d.spec.txt", index)).toPath(),
                spec, StandardCharsets.UTF_8);
        return file;
    }

    // =====================================================================
    // Stage 3 — audio: the model writes a music spec, we synthesize it
    // =====================================================================

    /**
     * Generate a song.
     *
     * @param prompt the song description
     * @return the WAV file
     */
    public File generateAudio(String prompt, int index) throws Exception {
        String specPrompt = "Write a song specification.\n"
                + "Use EXACTLY this format and nothing else:\n"
                + "TITLE: <song title>\n"
                + "TEMPO: <60-140>\n"
                + "KEY: <note> <major|minor>\n"
                + "LYRIC: <one line of lyrics>\n"
                + "LYRIC: <one line of lyrics>\n"
                + "LYRIC: <one line of lyrics>\n"
                + "LYRIC: <one line of lyrics>\n"
                + "CHORD: <chord> <chord> <chord> <chord>\n"
                + "Song idea: " + prompt;

        String spec = generate(specPrompt, 220);
        AudioSynthesizer.Score score = AudioSynthesizer.parse(spec);

        File dir = new File(outputDir, "audio/");
        dir.mkdirs();
        File file = new File(dir, String.format("song_%02d.wav", index));
        AudioSynthesizer.render(score, file, 44100);

        Files.writeString(new File(dir, String.format("song_%02d.spec.txt", index)).toPath(),
                spec, StandardCharsets.UTF_8);
        return file;
    }

    // =====================================================================
    // Stage 4 — video: the model writes a storyboard, we render it
    // =====================================================================

    /**
     * Generate a video.
     *
     * @param prompt the video description
     * @return the AVI file
     */
    public File generateVideo(String prompt, int index) throws Exception {
        String specPrompt = "Write a storyboard for a short video.\n"
                + "Use EXACTLY this format and nothing else:\n"
                + "TITLE: <video title>\n"
                + "SHOT caption=<shot description> duration=<1-4> bg=<gradient|sunset|night>\n"
                + "OBJ <circle|rect|triangle> x=<0-1> y=<0-1> w=<0-1> h=<0-1> color=#RRGGBB label=<word>\n"
                + "Give 3 to 4 SHOT lines, each with 1 to 3 OBJ lines.\n"
                + "Video idea: " + prompt;

        String spec = generate(specPrompt, 300);
        VideoWriter.Storyboard sb = VideoWriter.parse(spec);

        File dir = new File(outputDir, "video/");
        dir.mkdirs();
        File file = new File(dir, String.format("video_%02d.avi", index));
        VideoWriter.render(sb, file, 640, 360, 12);

        Files.writeString(new File(dir, String.format("video_%02d.spec.txt", index)).toPath(),
                spec, StandardCharsets.UTF_8);
        return file;
    }

    // =====================================================================

    private static String sanitize(String s) {
        StringBuilder sb = new StringBuilder();
        for (char c : s.toCharArray()) {
            if (Character.isLetterOrDigit(c)) sb.append(c);
            else if (c == ' ' || c == '-' || c == '_') sb.append('_');
        }
        String r = sb.toString();
        return r.length() > 60 ? r.substring(0, 60) : r;
    }

    @Override
    public void close() {
        engine.close();
    }
}
