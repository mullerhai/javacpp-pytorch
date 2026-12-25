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
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.llm.hub.HfHub;
import org.bytedeco.pytorch.llm.hub.HfToken;
import org.bytedeco.pytorch.llm.hub.HfTransfer;
import org.bytedeco.pytorch.llm.transformers.diffusers.Wan22Loader;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * ★ Runs the Wan2.2-TI2V-5B visual (video) model end to end.
 *
 * <p>The whole flow goes through the project's own {@code llm} module:</p>
 * <ol>
 *   <li>{@link HfHub} + {@link HfTransfer} download the weights through the
 *       China mirror ({@code https://hf-mirror.com}) with parallel ranged
 *       GETs and resumable chunk markers;</li>
 *   <li>{@link Wan22Loader} resolves the three components (DiT / VAE /
 *       UMT5-XXL) and builds the backend argument list;</li>
 *   <li>the backend — {@code stable-diffusion.cpp}'s {@code sd-cli} with the
 *       native Metal backend — runs the diffusion sampling loop and writes
 *       the video frames.</li>
 * </ol>
 *
 * <h2>★ Why a diffusion backend</h2>
 * <p>Wan2.2 is a Video Diffusion Transformer, not an autoregressive causal
 * LM: the sampling loop denoises 20 steps in parallel rather than emitting
 * one token at a time. The causal-LM machinery in this project cannot
 * execute it, so {@code stable-diffusion.cpp} is the execution backend while
 * the Java layer owns weight management and orchestration.</p>
 *
 * <h2>★ Usage</h2>
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.Wan22Inference \
 *       --prompt "a cat walking on the beach" --frames 17 --steps 20 \
 *       --out /tmp/wan22
 * }</pre>
 */
public final class Wan22Inference {

    public static void main(String[] args) throws Exception {
        String prompt = "a cute panda eating bamboo in a bamboo forest, cinematic lighting";
        String negative = "blurry, low quality, watermark, text";
        int width = 480;
        int height = 832;
        int frames = 33;
        int steps = 20;
        long seed = 42L;
        Path out = Path.of("/tmp/wan22");
        String quant = Wan22Loader.DEFAULT_QUANT;
        boolean download = true;
        boolean dryRun = false;
        float maxVram = 6f;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--prompt": prompt = args[++i]; break;
                case "--negative": negative = args[++i]; break;
                case "--width": width = Integer.parseInt(args[++i]); break;
                case "--height": height = Integer.parseInt(args[++i]); break;
                case "--frames": frames = Integer.parseInt(args[++i]); break;
                case "--steps": steps = Integer.parseInt(args[++i]); break;
                case "--seed": seed = Long.parseLong(args[++i]); break;
                case "--out": out = Path.of(args[++i]); break;
                case "--quant": quant = args[++i]; break;
                case "--max-vram": maxVram = Float.parseFloat(args[++i]); break;
                case "--no-download": download = false; break;
                case "--dry-run": dryRun = true; break;
                default: break;
            }
        }

        System.out.println("=== Wan2.2-TI2V-5B 视觉（视频）推理 ===");
        System.out.println("提示词 : " + prompt);
        System.out.println("尺寸   : " + width + "x" + height + "x" + frames
                + "  步数=" + steps + "  种子=" + seed
                + "  显存预算=" + maxVram + " GiB");

        // ---- 1) the weights, through the project's own HF client ----------
        Path dit = resolveSnapshot("unsloth/Wan2.2-TI2V-5B-GGUF")
                .resolve("Wan2.2-TI2V-5B-" + quant + ".gguf");
        Path vae = resolveSnapshot("unsloth/Wan2.2-TI2V-5B-GGUF")
                .resolve("VAE/Wan2.2_VAE.safetensors");
        Path t5 = resolveSnapshot("city96/umt5-xxl-encoder-gguf")
                .resolve("umt5-xxl-encoder-" + quant + ".gguf");

        if (download && !(Files.isRegularFile(dit) && Files.isRegularFile(vae)
                && Files.isRegularFile(t5))) {
            System.out.println("\n--- downloading (China mirror) ---");
            Wan22Loader.download(quant, true, null);
            dit = resolveSnapshot("unsloth/Wan2.2-TI2V-5B-GGUF")
                    .resolve("Wan2.2-TI2V-5B-" + quant + ".gguf");
            vae = resolveSnapshot("unsloth/Wan2.2-TI2V-5B-GGUF")
                    .resolve("VAE/Wan2.2_VAE.safetensors");
            t5 = resolveSnapshot("city96/umt5-xxl-encoder-gguf")
                    .resolve("umt5-xxl-encoder-" + quant + ".gguf");
        }

        System.out.println("\n--- weights ---");
        report("DiT  ", dit);
        report("VAE  ", vae);
        report("T5XXL", t5);

        if (!Files.isRegularFile(dit) || !Files.isRegularFile(vae) || !Files.isRegularFile(t5)) {
            System.out.println("\n!! weights incomplete — nothing to run.");
            System.exit(2);
        }

        // ---- 2) the backend ------------------------------------------------
        Path backend = findBackend();
        if (backend == null) {
            System.out.println("\n!! stable-diffusion.cpp backend not found.");
            System.exit(3);
        }
        System.out.println("backend: " + backend);

        Wan22Loader.Wan22Models models = new Wan22Loader.Wan22Models()
                .diffusionModel(dit)
                .vae(vae)
                .textEncoder(t5)
                .backend(backend);

        Wan22Loader.Wan22Params params = new Wan22Loader.Wan22Params()
                .prompt(prompt)
                .negativePrompt(negative)
                .width(width)
                .height(height)
                .frames(frames)
                .steps(steps)
                .seed(seed)
                .maxVramGiB(maxVram)
                .outputDir(out)
                .outputName("wan22");

        List<String> cmd = Wan22Loader.buildCommand(models, params);
        System.out.println("\n--- 执行命令 ---");
        System.out.println(String.join(" \\\n    ", cmd));

        if (dryRun) {
            System.out.println("\n（dry run —— 不实际执行）");
            return;
        }

        // ---- 3) run it -----------------------------------------------------
        System.out.println("\n--- 开始生成 ---");
        System.out.flush();
        Wan22Loader.Wan22Result result = Wan22Loader.generate(models, params);
        System.out.println("\n退出码=" + result.ok()
                + "  耗时=" + (result.elapsedMs() / 1000.0) + " 秒"
                + "  产出文件=" + result.frames().size());
        for (Path f : result.frames()) {
            System.out.println("  " + f + "  (" + Files.size(f) + " B)");
        }
        Path video = Wan22Loader.findVideo(params);
        if (video != null) {
            System.out.println("★ 视频已生成: " + video
                    + "  (" + Files.size(video) + " 字节)");
        } else {
            System.out.println("!! 没有找到视频文件");
        }
        if (!result.ok()) System.exit(1);
    }

    // ------------------------------------------------------------------

    static void report(String label, Path p) {
        if (p == null || !Files.isRegularFile(p)) {
            System.out.println("  " + label + " MISSING  " + p);
            return;
        }
        try {
            System.out.println("  " + label + " " + (Files.size(p) / (1024 * 1024)) + " MiB  " + p);
        } catch (Exception e) {
            System.out.println("  " + label + " (size unavailable)  " + p);
        }
    }

    /** Finds the most recent snapshot directory of an HF repo in the cache. */
    static Path resolveSnapshot(String repo) {
        String cache = System.getenv("HF_HOME");
        Path root = Path.of(cache != null ? cache : System.getProperty("user.home") + "/.cache/huggingface")
                .resolve("hub")
                .resolve("models--" + repo.replaceFirst("/", "--"))
                .resolve("snapshots");        if (!Files.isDirectory(root)) return root.resolve("__missing__");
        try (var s = Files.list(root)) {
            return s.filter(Files::isDirectory)
                    .max((a, b) -> Long.compare(lastModified(a), lastModified(b)))
                    .orElse(root.resolve("__missing__"));
        } catch (Exception e) {
            return root.resolve("__missing__");
        }
    }

    static long lastModified(Path p) {
        try {
            return Files.getLastModifiedTime(p).toMillis();
        } catch (Exception e) {
            return 0L;
        }
    }

    /** Locates the {@code sd-cli} binary of the vendored backend. */
    static Path findBackend() {
        List<Path> candidates = new ArrayList<>();
        Path root = Path.of("..", "third_party", "stable-diffusion.cpp", "build", "bin");
        candidates.add(root.resolve("sd-cli"));
        candidates.add(Path.of("third_party", "stable-diffusion.cpp", "build", "bin", "sd-cli"));
        candidates.add(Path.of("sd-cli"));
        for (Path c : candidates) {
            if (Files.isExecutable(c)) return c.toAbsolutePath();
        }
        return null;
    }
}
