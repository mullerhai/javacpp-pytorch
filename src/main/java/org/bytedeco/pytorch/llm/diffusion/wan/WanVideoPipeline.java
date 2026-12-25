/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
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
package org.bytedeco.pytorch.llm.diffusion.wan;

import org.bytedeco.pytorch.llm.hub.HfHub;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/**
 * ★ Wan2.2 video generation pipeline (text-to-video / image-to-video).
 *
 * <h2>★ Why this drives an external native backend</h2>
 * <p>Wan2.2-TI2V-5B is a <b>Video Diffusion Transformer</b>: a DiT with
 * cross-attention, 3D patch embeddings, modulation layers and MoE
 * high/low-noise experts. It is not an autoregressive causal LM, so the
 * project's {@code llamacpp} decoder loop cannot execute it at all — the
 * attention masks, the conditioning path and the sampling loop are all
 * different.</p>
 *
 * <p>The reference implementation that <i>does</i> support it is
 * {@code stable-diffusion.cpp}, which has native Wan2.2 support (including a
 * dedicated {@code wan22-ti2v-5b} server recipe) with Metal acceleration on
 * Apple Silicon. This class is the Java-side orchestration layer:</p>
 * <ul>
 *   <li>resolves the three required weights (diffusion GGUF, Wan2.2 VAE,
 *       UMT5-XXL) from the canonical model store;</li>
 *   <li>drives the native {@code sd-cli} binary;</li>
 *   <li>parses the produced frames back into an inspectable result.</li>
 * </ul>
 *
 * <h2>★ The three components</h2>
 * <table border="1">
 *   <caption>Required components</caption>
 *   <tr><th>Slot</th><th>File</th><th>Purpose</th></tr>
 *   <tr><td>diffusion_model</td><td>{@code Wan2.2-TI2V-5B-Q4_K_M.gguf}</td>
 *       <td>the DiT itself</td></tr>
 *   <tr><td>vae</td><td>{@code Wan2.2_VAE.safetensors}</td>
 *       <td>latent ↔ pixel (Wan2.2 flavour — <b>not</b> the Wan2.1 VAE)</td></tr>
 *   <tr><td>t5xxl</td><td>{@code umt5-xxl-encoder-Q4_K_M.gguf}</td>
 *       <td>UMT5-XXL text encoder</td></tr>
 * </table>
 *
 * <h2>★ Quantisation choice for a 16 GB Mac mini M6</h2>
 * <p>{@code Q4_K_M} is the sweet spot: the diffusion model lands at 3.2 GiB
 * and the text encoder at 3.4 GiB, so the resident set during generation
 * stays comfortably inside 16 GB even with the VAE (1.3 GiB) and the
 * Metal compute buffers. Going to {@code Q5_K_M} or {@code Q6_K} buys a
 * small quality gain but pushes the peak over the memory ceiling for
 * 1280×704×33 frames; {@code Q3_K_M} loses visible detail. If the machine
 * is tight, {@code Q3_K_M} is the fallback and the frame count / resolution
 * should be reduced first.</p>
 */
public final class WanVideoPipeline implements AutoCloseable {

    /** The canonical model store — every model lives here. */
    public static final Path MODEL_ROOT = Path.of("/Users/muller/Documents/javacpp-mini-torch/tools/models");

    /** The native backend binary. */
    private final Path sdCli;

    private WanVideoPipeline(Path sdCli) {
        this.sdCli = sdCli;
    }

    /** The native backend binary this pipeline drives. */
    public Path sdCliPath() {
        return sdCli;
    }

    // ------------------------------------------------------------------
    // Configuration
    // ------------------------------------------------------------------

    /** Generation parameters for a Wan2.2 video. */
    public static final class WanParams {
        private String prompt = "";
        private String negativePrompt = "";
        private int width = 1280;
        private int height = 704;
        private int frames = 33;
        private int steps = 20;
        private float cfgScale = 5f;
        private float flowShift = 5f;
        private String samplingMethod = "euler";
        private long seed = -1;
        private Path outputDir = Path.of(".");
        private String outputName = "wan22";
        private boolean verbose = true;

        public WanParams prompt(String v) { this.prompt = v; return this; }
        public WanParams negativePrompt(String v) { this.negativePrompt = v; return this; }
        public WanParams width(int v) { this.width = v; return this; }
        public WanParams height(int v) { this.height = v; return this; }
        public WanParams frames(int v) { this.frames = v; return this; }
        public WanParams steps(int v) { this.steps = v; return this; }
        public WanParams cfgScale(float v) { this.cfgScale = v; return this; }
        public WanParams flowShift(float v) { this.flowShift = v; return this; }
        public WanParams samplingMethod(String v) { this.samplingMethod = v; return this; }
        public WanParams seed(long v) { this.seed = v; return this; }
        public WanParams outputDir(Path v) { this.outputDir = v; return this; }
        public WanParams outputName(String v) { this.outputName = v; return this; }
        public WanParams verbose(boolean v) { this.verbose = v; return this; }

        public String prompt() { return prompt; }
        public String negativePrompt() { return negativePrompt; }
        public int width() { return width; }
        public int height() { return height; }
        public int frames() { return frames; }
        public int steps() { return steps; }
        public float cfgScale() { return cfgScale; }
        public float flowShift() { return flowShift; }
        public String samplingMethod() { return samplingMethod; }
        public long seed() { return seed; }
        public Path outputDir() { return outputDir; }
        public String outputName() { return outputName; }
        public boolean verbose() { return verbose; }
    }

    /** The three model files plus the backend binary. */
    public static final class WanModels {
        private Path diffusionModel;
        private Path vae;
        private Path t5xxl;
        private Path sdCli;

        public WanModels diffusionModel(Path v) { this.diffusionModel = v; return this; }
        public WanModels vae(Path v) { this.vae = v; return this; }
        public WanModels t5xxl(Path v) { this.t5xxl = v; return this; }
        public WanModels sdCli(Path v) { this.sdCli = v; return this; }

        public Path diffusionModel() { return diffusionModel; }
        public Path vae() { return vae; }
        public Path t5xxl() { return t5xxl; }
        public Path sdCli() { return sdCli; }

        /** Verifies that every required component is present. */
        public void requireAll() {
            require(diffusionModel, "diffusion model");
            require(vae, "VAE");
            require(t5xxl, "t5xxl text encoder");
            require(sdCli, "sd-cli binary");
        }

        private static void require(Path p, String what) {
            if (p == null || !Files.isRegularFile(p)) {
                throw new IllegalStateException("missing " + what + ": " + p);
            }
        }
    }

    // ------------------------------------------------------------------
    // Model resolution
    // ------------------------------------------------------------------

    /**
     * Locates the three model components in the canonical model store.
     *
     * <p>Searches {@link #MODEL_ROOT} for the file names the Wan2.2
     * pipeline needs, regardless of which sub-directory they landed in
     * (the HF cache layout puts them under
     * {@code unsloth__Wan2.2-TI2V-5B-GGUF/} and
     * {@code city96__umt5-xxl-encoder-gguf/}).</p>
     */
    public static WanModels resolveModels(Path sdCli) {
        WanModels m = new WanModels().sdCli(sdCli);
        m.diffusionModel(find("Wan2.2-TI2V-5B-Q4_K_M.gguf", "Wan2.2-TI2V-5B-*.gguf"));
        m.vae(find("Wan2.2_VAE.safetensors", "wan2.2_vae.safetensors"));
        m.t5xxl(find("umt5-xxl-encoder-Q4_K_M.gguf", "umt5-xxl-encoder-*.gguf"));
        return m;
    }

    /** Finds a file under the model store (and the HF cache) by name pattern. */
    public static Path find(String exact, String glob) {
        List<Path> roots = new ArrayList<>();
        roots.add(MODEL_ROOT);
        String hfHome = System.getenv("HF_HOME");
        if (hfHome != null && !hfHome.isBlank()) {
            roots.add(Path.of(hfHome, "hub"));
        }
        String userHome = System.getProperty("user.home");
        if (userHome != null) {
            roots.add(Path.of(userHome, ".cache", "huggingface", "hub"));
        }
        for (Path root : roots) {
            if (!Files.isDirectory(root)) continue;
            try (java.util.stream.Stream<Path> s = Files.walk(root, 4)) {
                for (Path p : s.filter(Files::isRegularFile).toList()) {
                    String n = p.getFileName().toString();
                    if (n.equals(exact)) return p;
                }
                if (glob != null) {
                    java.util.regex.Pattern pat = java.util.regex.Pattern.compile(
                            glob.replace(".", "\\.").replace("*", ".*"));
                    for (Path p : s.filter(Files::isRegularFile).toList()) {
                        if (pat.matcher(p.getFileName().toString()).matches()) return p;
                    }
                }
            } catch (IOException ignored) {
                // try the next root
            }
        }
        return null;
    }

    // ------------------------------------------------------------------
    // Construction
    // ------------------------------------------------------------------

    /** Creates a pipeline using the default native backend location. */
    public static WanVideoPipeline create() throws IOException {
        Path cli = findBackend();
        if (cli == null) {
            throw new IllegalStateException(
                    "sd-cli not found — build stable-diffusion.cpp first:\n"
                  + "  cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \\\n"
                  + "        -DGGML_METAL_EMBED_LIBRARY=ON\n"
                  + "  cmake --build build --config Release -j 8");
        }
        return new WanVideoPipeline(cli);
    }

    /** Creates a pipeline with an explicit backend binary. */
    public static WanVideoPipeline create(Path sdCli) {
        return new WanVideoPipeline(sdCli);
    }

    /** Locates the built {@code sd-cli} binary. */
    public static Path findBackend() {
        Path base = Path.of("/Users/muller/Documents/javacpp-mini-torch/third_party/stable-diffusion.cpp");
        String[] candidates = {
            "build/bin/sd-cli",
            "build/Release/sd-cli",
            "build/bin/Release/sd-cli",
            "build/sd-cli",
        };
        for (String c : candidates) {
            Path p = base.resolve(c);
            if (Files.isExecutable(p)) return p;
        }
        return null;
    }

    // ------------------------------------------------------------------
    // Execution
    // ------------------------------------------------------------------

    /** The result of a generation run. */
    public static final class WanResult {
        private final boolean ok;
        private final List<Path> frames;
        private final long elapsedMs;
        private final String command;

        WanResult(boolean ok, List<Path> frames, long elapsedMs, String command) {
            this.ok = ok;
            this.frames = List.copyOf(frames);
            this.elapsedMs = elapsedMs;
            this.command = command;
        }

        public boolean ok() { return ok; }
        public List<Path> frames() { return frames; }
        public long elapsedMs() { return elapsedMs; }
        public String command() { return command; }
    }

    /**
     * Builds the exact {@code sd-cli} argument list for a generation run.
     *
     * <p>Exposed publicly so the command can be inspected (and copied to a
     * terminal) without running it — useful when debugging a model
     * mismatch.</p>
     */
    public List<String> buildCommand(WanModels models, WanParams p) {
        List<String> a = new ArrayList<>();
        a.add(models.sdCli().toString());
        a.add("-M");
        a.add("vid_gen");
        a.add("--diffusion-model");
        a.add(models.diffusionModel().toString());
        a.add("--vae");
        a.add(models.vae().toString());
        a.add("--t5xxl");
        a.add(models.t5xxl().toString());
        a.add("-p");
        a.add(p.prompt());
        if (p.negativePrompt() != null && !p.negativePrompt().isBlank()) {
            a.add("-n");
            a.add(p.negativePrompt());
        }
        a.add("--cfg-scale");
        a.add(String.valueOf(p.cfgScale()));
        a.add("--sampling-method");
        a.add(p.samplingMethod());
        a.add("--flow-shift");
        a.add(String.valueOf(p.flowShift()));
        a.add("-W");
        a.add(String.valueOf(p.width()));
        a.add("-H");
        a.add(String.valueOf(p.height()));
        a.add("--video-frames");
        a.add(String.valueOf(p.frames()));
        a.add("--steps");
        a.add(String.valueOf(p.steps()));
        if (p.seed() >= 0) {
            a.add("-s");
            a.add(String.valueOf(p.seed()));
        }
        a.add("-o");
        a.add(p.outputDir().toString());
        if (p.verbose()) a.add("-v");
        return a;
    }

    /**
     * Runs a generation and returns the produced frames.
     *
     * @throws IOException          if the process cannot be started
     * @throws InterruptedException if the wait is interrupted
     */
    public WanResult generate(WanModels models, WanParams p)
            throws IOException, InterruptedException {
        models.requireAll();
        Files.createDirectories(p.outputDir());
        List<String> cmd = buildCommand(models, p);
        String cmdLine = String.join(" ", cmd);

        long t0 = System.nanoTime();
        ProcessBuilder pb = new ProcessBuilder(cmd);
        pb.redirectErrorStream(true);
        pb.redirectOutput(ProcessBuilder.Redirect.INHERIT);
        Process proc = pb.start();
        boolean done = proc.waitFor(30, TimeUnit.MINUTES);
        if (!done) {
            proc.destroyForcibly();
            throw new IllegalStateException("generation timed out after 30 min");
        }
        long elapsed = (System.nanoTime() - t0) / 1_000_000L;

        List<Path> frames = collectFrames(p.outputDir(), p.outputName());
        return new WanResult(proc.exitValue() == 0, frames, elapsed, cmdLine);
    }

    /** Collects the generated frame files from the output directory. */
    private static List<Path> collectFrames(Path dir, String name) {
        List<Path> out = new ArrayList<>();
        try (java.util.stream.Stream<Path> s = Files.list(dir)) {
            s.filter(Files::isRegularFile)
             .filter(p -> p.getFileName().toString().contains(name))
             .sorted()
             .forEach(out::add);
        } catch (IOException ignored) {
            // empty result
        }
        return out;
    }

    /**
     * The canonical model layout, for documentation and for scripts that
     * need to know where everything lives.
     */
    public static Map<String, String> canonicalLayout() {
        Map<String, String> m = new LinkedHashMap<>();
        m.put("diffusion_model", "tools/models/unsloth__Wan2.2-TI2V-5B-GGUF/Wan2.2-TI2V-5B-Q4_K_M.gguf");
        m.put("vae", "tools/models/unsloth__Wan2.2-TI2V-5B-GGUF/VAE/Wan2.2_VAE.safetensors");
        m.put("t5xxl", "tools/models/city96__umt5-xxl-encoder-gguf/umt5-xxl-encoder-Q4_K_M.gguf");
        return m;
    }

    @Override
    public void close() {
        // The native backend is a separate process; nothing to release here.
    }
}
