/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.diffusers;

import org.bytedeco.pytorch.llm.hub.HfHub;
import org.bytedeco.pytorch.llm.hub.HfToken;
import org.bytedeco.pytorch.llm.hub.HfTransfer;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/**
 * ★★★ The Wan2.2 video-generation loader — the transformers-module entry
 * point for the visual (video) model stack.
 *
 * <h2>★ What Wan2.2-TI2V-5B actually is</h2>
 * <p>Wan2.2-TI2V-5B is a <b>Video Diffusion Transformer</b> (DiT), not an
 * autoregressive causal LM. It is a <b>text-and-image conditioned</b>
 * model:</p>
 *
 * <pre>
 *   prompt ──▶ UMT5-XXL ──▶ text embeddings ─┐
 *                                            ├──▶ DiT (MoE, 30 layers) ──▶ latents
 *   image  ──▶ VAE encoder ──▶ image latent ─┘            │
 *                                                          ▼
 *                                            scheduler (flow-matching, euler)
 *                                                          │
 *                                                          ▼
 *                                            Wan2.2 VAE ──▶ video frames
 * </pre>
 *
 * <p>Because the sampling loop is <b>diffusion</b> (denoise 20 steps in
 * parallel) rather than autoregressive (one token at a time), none of the
 * causal-LM machinery in this project can execute it. The engine that can
 * is {@code stable-diffusion.cpp}, which has native Wan2.1/Wan2.2 support
 * with a Metal backend on Apple Silicon.</p>
 *
 * <p>This class is therefore the <b>Java-side model management layer</b>:
 * it resolves the three required weight files, downloads them through the
 * project's own {@link HfHub} (with the China mirror), and exposes them
 * in the shape the inference backend needs.</p>
 *
 * <h2>★ The three required components</h2>
 * <table border="1">
 *   <caption>Wan2.2-TI2V-5B components</caption>
 *   <tr><th>Slot</th><th>File</th><th>Purpose</th><th>Q4_K_M size</th></tr>
 *   <tr><td>diffusion_model</td><td>{@code Wan2.2-TI2V-5B-Q4_K_M.gguf}</td>
 *       <td>the DiT</td><td>3.43 GB</td></tr>
 *   <tr><td>vae</td><td>{@code VAE/Wan2.2_VAE.safetensors}</td>
 *       <td>latent ↔ pixel (the <b>Wan2.2</b> VAE — the Wan2.1 one is
 *           wrong for this model)</td><td>1.31 GB</td></tr>
 *   <tr><td>t5xxl</td><td>{@code umt5-xxl-encoder-Q4_K_M.gguf}</td>
 *       <td>UMT5-XXL text encoder</td><td>3.66 GB</td></tr>
 * </table>
 *
 * <h2>★ Why Q4_K_M on a 16 GB Mac mini M6</h2>
 * <p>The resident set during generation is roughly
 * {@code DiT + T5XXL + VAE + Metal compute buffers}. At
 * 1280&times;704&times;33 frames that is:</p>
 * <ul>
 *   <li>Q4_K_M → 3.43 + 3.66 + 1.31 = <b>8.4 GiB</b> → comfortable</li>
 *   <li>Q5_K_M → 3.81 + 4.15 + 1.31 = 9.3 GiB → tight</li>
 *   <li>Q6_K  → 4.21 + 4.67 + 1.31 = 10.2 GiB → too tight</li>
 *   <li>Q8_0  → 5.40 + 6.04 + 1.31 = 12.8 GiB → OOM</li>
 * </ul>
 *
 * <p>So Q4_K_M is the choice: the largest quantisation that still leaves
 * room for the Metal buffers and the OS on a 16 GB unified-memory
 * machine.</p>
 *
 * <h2>★ Downloading through the China mirror</h2>
 * <p>{@code huggingface.co} is unreachable from mainland networks. The
 * loader therefore defaults to {@code https://hf-mirror.com} and uses the
 * project's parallel ranged transfer, which survives the mirror's
 * congestion and <b>resumes</b> an interrupted multi-GB download.</p>
 */
public final class Wan22Loader {

    /** The diffusion-transformer repository. */
    public static final String DIFFUSION_REPO = "unsloth/Wan2.2-TI2V-5B-GGUF";

    /** The UMT5-XXL text-encoder repository. */
    public static final String TEXT_ENCODER_REPO = "city96/umt5-xxl-encoder-gguf";

    /** The quantisation that fits a 16 GB Mac mini M6. */
    public static final String DEFAULT_QUANT = "Q4_K_M";

    /** The China mirror — reachable from mainland networks. */
    public static final String MIRROR_CN = HfToken.MIRROR_CN;

    private Wan22Loader() {
    }

    // ---- the resolved weight set -----------------------------------------

    /** The three weight files plus the backend binary. */
    public static final class Wan22Models {
        private Path diffusionModel;
        private Path vae;
        private Path textEncoder;
        private Path backend;

        public Wan22Models diffusionModel(Path v) { this.diffusionModel = v; return this; }
        public Wan22Models vae(Path v) { this.vae = v; return this; }
        public Wan22Models textEncoder(Path v) { this.textEncoder = v; return this; }
        public Wan22Models backend(Path v) { this.backend = v; return this; }

        public Path diffusionModel() { return diffusionModel; }
        public Path vae() { return vae; }
        public Path textEncoder() { return textEncoder; }
        public Path backend() { return backend; }

        /** Verifies that every required component is present. */
        public void requireAll() {
            require(diffusionModel, "diffusion model");
            require(vae, "VAE");
            require(textEncoder, "text encoder (UMT5-XXL)");
        }

        private static void require(Path p, String what) {
            if (p == null || !Files.isRegularFile(p)) {
                throw new IllegalStateException("missing " + what + ": " + p);
            }
        }

        /** A human-readable summary of the weight set. */
        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("diffusion_model", diffusionModel == null ? null : diffusionModel.toString());
            m.put("vae", vae == null ? null : vae.toString());
            m.put("text_encoder", textEncoder == null ? null : textEncoder.toString());
            m.put("backend", backend == null ? null : backend.toString());
            return m;
        }
    }

    // ---- download ---------------------------------------------------------

    /**
     * Downloads the whole Wan2.2 stack.
     *
     * @param quant    the quantisation suffix ({@code Q4_K_M}, ...)
     * @param mirror   {@code true} to use the China mirror
     * @param cacheDir the HF cache root, or {@code null} for the default
     * @return the resolved weight set
     */
    public static Wan22Models download(String quant, boolean mirror, Path cacheDir)
            throws IOException {
        String q = quant == null || quant.isBlank() ? DEFAULT_QUANT : quant;
        String endpoint = mirror ? MIRROR_CN : HfToken.DEFAULT_ENDPOINT;

        HfTransfer transfer = HfTransfer.create()
                .maxWorkers(16)
                // 4 MiB chunks — small enough that a failed transfer resumes
                // quickly, large enough that the per-request overhead on the
                // mirror stays under 1%.
                .chunkSize(4 << 20)
                .connectTimeoutMs(20_000)
                .readTimeoutMs(180_000)
                .build();

        HfHub.Builder b = HfHub.create()
                .endpoint(endpoint)
                .token(HfToken.resolve())
                .transfer(transfer)
                .logger(s -> System.out.println("[wan22] " + s));
        if (cacheDir != null) b.cacheDir(cacheDir);
        HfHub hub = b.build();

        // ---- the diffusion transformer + the Wan2.2 VAE --------------------
        List<String> wantDiffusion = List.of(
                "Wan2.2-TI2V-5B-" + q + ".gguf",
                "VAE/Wan2.2_VAE.safetensors");
        List<String> remote = hub.listRepoFiles(DIFFUSION_REPO, "main", "models");
        List<String> have = new ArrayList<>();
        for (String f : wantDiffusion) {
            if (remote.contains(f)) have.add(f);
            else throw new IOException(f + " is not in " + DIFFUSION_REPO);
        }
        Path diffSnap = hub.downloadRepoFiles(
                DIFFUSION_REPO, "main", "models", remote, have);

        // ---- the UMT5-XXL text encoder -------------------------------------
        String t5File = "umt5-xxl-encoder-" + q + ".gguf";
        List<String> t5Remote = hub.listRepoFiles(TEXT_ENCODER_REPO, "main", "models");
        if (!t5Remote.contains(t5File)) {
            throw new IOException(t5File + " is not in " + TEXT_ENCODER_REPO);
        }
        Path t5Snap = hub.downloadRepoFiles(
                TEXT_ENCODER_REPO, "main", "models", t5Remote, List.of(t5File));

        Wan22Models models = new Wan22Models()
                .diffusionModel(diffSnap.resolve("Wan2.2-TI2V-5B-" + q + ".gguf"))
                .vae(diffSnap.resolve("VAE/Wan2.2_VAE.safetensors"))
                .textEncoder(t5Snap.resolve(t5File));
        models.requireAll();
        return models;
    }

    /** Downloads with the default quantisation through the China mirror. */
    public static Wan22Models download() throws IOException {
        return download(DEFAULT_QUANT, true, null);
    }

    // ---- inference --------------------------------------------------------

    /**
     * The generation parameters for a Wan2.2 video.
     *
     * <p>These map 1:1 onto {@code stable-diffusion.cpp}'s CLI flags.</p>
     */
    public static final class Wan22Params {
        private String prompt = "";
        private String negativePrompt = "";
        private int width = 480;
        private int height = 832;
        private int frames = 33;
        private int steps = 20;
        private float cfgScale = 6f;
        private float flowShift = 3f;
        private long seed = -1L;
        private Path outputDir = Path.of(".");
        private String outputName = "wan22";
        private boolean offloadToCpu = true;
        /** The VRAM budget in GiB ({@code 0} = use the live free VRAM). */
        private float maxVramGiB = 6f;
        /** Decode the VAE in spatial tiles (keeps the peak memory low). */
        private boolean vaeTiling = true;
        /** The VAE tile size in pixels. */
        private int vaeTileSize = 128;
        /** Decode the VAE in temporal chunks (Wan2.2's VAE is a 3D conv). */
        private boolean temporalTiling = true;

        public Wan22Params prompt(String v) { this.prompt = v; return this; }
        public Wan22Params negativePrompt(String v) { this.negativePrompt = v; return this; }
        public Wan22Params width(int v) { this.width = v; return this; }
        public Wan22Params height(int v) { this.height = v; return this; }
        public Wan22Params frames(int v) { this.frames = v; return this; }
        public Wan22Params steps(int v) { this.steps = v; return this; }
        public Wan22Params cfgScale(float v) { this.cfgScale = v; return this; }
        public Wan22Params flowShift(float v) { this.flowShift = v; return this; }
        public Wan22Params seed(long v) { this.seed = v; return this; }
        public Wan22Params outputDir(Path v) { this.outputDir = v; return this; }
        public Wan22Params outputName(String v) { this.outputName = v; return this; }
        public Wan22Params offloadToCpu(boolean v) { this.offloadToCpu = v; return this; }
        public Wan22Params maxVramGiB(float v) { this.maxVramGiB = v; return this; }
        public Wan22Params vaeTiling(boolean v) { this.vaeTiling = v; return this; }
        public Wan22Params vaeTileSize(int v) { this.vaeTileSize = v; return this; }
        public Wan22Params temporalTiling(boolean v) { this.temporalTiling = v; return this; }

        public String prompt() { return prompt; }
        public String negativePrompt() { return negativePrompt; }
        public int width() { return width; }
        public int height() { return height; }
        public int frames() { return frames; }
        public int steps() { return steps; }
        public float cfgScale() { return cfgScale; }
        public float flowShift() { return flowShift; }
        public long seed() { return seed; }
        public Path outputDir() { return outputDir; }
        public String outputName() { return outputName; }
        public float maxVramGiB() { return maxVramGiB; }
    }

    /** The result of a generation run. */
    public static final class Wan22Result {
        private final boolean ok;
        private final List<Path> frames;
        private final long elapsedMs;
        private final String command;

        Wan22Result(boolean ok, List<Path> frames, long elapsedMs, String command) {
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
     * Builds the exact backend argument list for a generation run.
     *
     * <p>Exposed publicly so the command can be inspected (and copied to a
     * terminal) without running it.</p>
     */
    public static List<String> buildCommand(Wan22Models models, Wan22Params p) {
        List<String> a = new ArrayList<>();
        a.add(models.backend().toString());
        a.add("-M");
        a.add("vid_gen");
        a.add("--diffusion-model");
        a.add(models.diffusionModel().toString());
        a.add("--vae");
        a.add(models.vae().toString());
        a.add("--t5xxl");
        a.add(models.textEncoder().toString());
        a.add("-p");
        a.add(p.prompt());
        if (p.negativePrompt() != null && !p.negativePrompt().isBlank()) {
            a.add("-n");
            a.add(p.negativePrompt());
        }
        a.add("--cfg-scale");
        a.add(String.valueOf(p.cfgScale()));
        a.add("--flow-shift");
        a.add(String.valueOf(p.flowShift()));
        a.add("--sampling-method");
        a.add("euler");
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
        // ★ 16 GB 统一内存上的关键配置（Mac mini M6 16GB 实测唯一能跑通的组合）：
        //
        //   --backend te=Metal,vae=cpu,diffusion=Metal
        //       T5（3.48GB）必须完整驻留 Metal。graph-cut 把 T5 切成 26 段后
        //       每段只分到 16MB 预算，会触发
        //       "execution engine cannot make enough memory available on MTL0"
        //       进而 GGML_ASSERT(!chunk_hidden_states.empty()) 崩溃。
        //       DiT（3.28GB）在 Metal 上跑 graph-cut（32 段），
        //       VAE（1.34GB）放 CPU，避开 Metal 显存竞争。
        //
        //   --max-vram
        //       给 Metal 划一条预算线，防止 auto-fit 把 8.1GB 权重全搬上 GPU
        //       从而顶爆物理内存（进程被内核 SIGKILL，日志里看不到任何 error）。
        //
        //   --mmap
        //       权重以 mmap 映射文件方式载入，页面是可回收的文件缓存而非匿名
        //       内存；系统内存紧张时内核可以丢弃干净页、需要时再从磁盘读回。
        a.add("--backend");
        a.add("te=Metal,vae=cpu,diffusion=Metal");
        a.add("--mmap");
        if (p.maxVramGiB > 0) {
            a.add("--max-vram");
            a.add(String.valueOf(p.maxVramGiB));
        }
        // ★ 输出路径：stable-diffusion.cpp 的视频最终落到 "-o" 指定的路径上
        //   （--preview-path 只是采样过程中预览帧的落盘位置）。
        //   扩展名决定容器格式：.avi / .webm / .webp。
        Path out = p.outputDir().resolve(p.outputName() + ".avi");
        a.add("--preview-path");
        a.add(out.toString());
        a.add("--preview");
        a.add("none");
        // ★ VAE 空间分块解码：Wan2.2 的 VAE 要把整个 latent 展开成全部帧，
        //   中间张量是「帧数 × 全分辨率 × 3 通道」，在 16GB 机器上这一步会
        //   瞬间吃掉几 GB 而被内核杀掉（日志里看不到任何 error）。
        //   256px 的 tile 覆盖整张图等于没分块，必须用 128 或更小。
        if (p.vaeTiling) {
            a.add("--vae-tiling");
            a.add("--vae-tile-size");
            a.add(String.valueOf(p.vaeTileSize));
            a.add("--vae-tile-overlap");
            a.add("0.5");
        }
        // ★ 时间维分块：Wan2.2 的 VAE 是 3D 时序卷积，空间分了块但时间维
        //   仍是全量激活，temporal-tiling 把时间维也切段。
        if (p.temporalTiling) {
            a.add("--temporal-tiling");
        }
        a.add("-o");
        a.add(out.toString());
        a.add("-v");
        return a;
    }

    /**
     * Runs the generation and returns the produced frames.
     */
    public static Wan22Result generate(Wan22Models models, Wan22Params p)
            throws IOException, InterruptedException {
        models.requireAll();
        if (models.backend() == null || !Files.isExecutable(models.backend())) {
            throw new IllegalStateException("backend is not executable: " + models.backend());
        }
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

        List<Path> frames = new ArrayList<>();
        try (var s = Files.list(p.outputDir())) {
            s.filter(Files::isRegularFile)
             .filter(f -> f.getFileName().toString().contains(p.outputName()))
             .sorted()
             .forEach(frames::add);
        }
        return new Wan22Result(proc.exitValue() == 0, frames, elapsed, cmdLine);
    }

    /**
     * The video file the backend produced, if any.
     *
     * <p>stable-diffusion.cpp writes the video to the {@code -o} path; the
     * extension picks the container (AVI / WebM / WebP).</p>
     */
    public static Path findVideo(Wan22Params p) {
        Path avi = p.outputDir().resolve(p.outputName() + ".avi");
        if (Files.isRegularFile(avi)) return avi;
        for (String ext : new String[]{".mp4", ".webm", ".webp", ".png"}) {
            Path f = p.outputDir().resolve(p.outputName() + ext);
            if (Files.isRegularFile(f)) return f;
        }
        try (var s = Files.list(p.outputDir())) {
            return s.filter(Files::isRegularFile)
                    .filter(f -> f.getFileName().toString().startsWith(p.outputName()))
                    .findFirst()
                    .orElse(null);
        } catch (Exception e) {
            return null;
        }
    }
}
