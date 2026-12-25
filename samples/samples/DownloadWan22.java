/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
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
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.llm.hub.HfHub;
import org.bytedeco.pytorch.llm.hub.HfToken;
import org.bytedeco.pytorch.llm.hub.HfTransfer;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * ★ Downloads the Wan2.2 video-generation stack with the project's own
 * Hugging Face client, through the China mirror.
 *
 * <p>Everything goes through {@link HfHub} / {@link HfTransfer} — no
 * curl, no wget, no Python. The mirror is selected explicitly
 * ({@code --mirror}) because {@code huggingface.co} is unreachable from
 * mainland networks.</p>
 *
 * <h2>★ Why Q4_K_M for a 16 GB Mac mini M6</h2>
 * <table border="1">
 *   <caption>Wan2.2-TI2V-5B resident set at 1280&times;704&times;33 frames</caption>
 *   <tr><th>Quant</th><th>DiT</th><th>UMT5-XXL</th><th>VAE</th><th>Total</th><th>Verdict</th></tr>
 *   <tr><td>Q2_K</td><td>1.85</td><td>2.85</td><td>1.31</td><td>6.0 GiB</td><td>usable, visible artefacts</td></tr>
 *   <tr><td>Q3_K_M</td><td>2.55</td><td>3.06</td><td>1.31</td><td>6.9 GiB</td><td>ok</td></tr>
 *   <tr><td><b>Q4_K_M</b></td><td><b>3.43</b></td><td><b>3.66</b></td><td><b>1.31</b></td>
 *       <td><b>8.4 GiB</b></td><td><b>the sweet spot</b></td></tr>
 *   <tr><td>Q5_K_M</td><td>3.81</td><td>4.15</td><td>1.31</td><td>9.3 GiB</td><td>tight</td></tr>
 *   <tr><td>Q6_K</td><td>4.21</td><td>4.67</td><td>1.31</td><td>10.2 GiB</td><td>too tight</td></tr>
 *   <tr><td>Q8_0</td><td>5.40</td><td>6.04</td><td>1.31</td><td>12.8 GiB</td><td>OOM</td></tr>
 * </table>
 *
 * <p>The DiT weights and the text encoder are both needed: Wan2.2
 * conditions on UMT5-XXL embeddings, so the encoder cannot be skipped.</p>
 *
 * <p>Usage:
 * <pre>{@code
 *   java -cp "$CP" org.bytedeco.pytorch.samples.DownloadWan22 --mirror
 * }</pre>
 */
public final class DownloadWan22 {

    /** The diffusion transformer (text+image → video). */
    public static final String WAN_REPO = "unsloth/Wan2.2-TI2V-5B-GGUF";
    /** The UMT5-XXL text encoder. */
    public static final String T5_REPO = "city96/umt5-xxl-encoder-gguf";

    /** The quantisation that fits a 16 GB Mac mini M6. */
    public static final String QUANT = "Q4_K_M";

    public static void main(String[] args) throws Exception {
        boolean mirror = true;
        String quant = QUANT;
        String cacheDir = null;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--mirror": mirror = true; break;
                case "--no-mirror": mirror = false; break;
                case "--quant": quant = args[++i]; break;
                case "--cache": cacheDir = args[++i]; break;
                default: break;
            }
        }

        String endpoint = mirror ? HfToken.MIRROR_CN : HfToken.DEFAULT_ENDPOINT;
        System.out.println("Endpoint : " + endpoint);
        System.out.println("Token    : " + HfToken.mask(HfToken.resolve()));

        HfTransfer transfer = HfTransfer.create()
                .maxWorkers(16)
                // ★ 4 MiB — matches the chunk size of the previous attempt,
                //   so the 144 already-downloaded chunks are reused instead
                //   of being thrown away.
                .chunkSize(4 << 20)
                .connectTimeoutMs(20_000)
                .readTimeoutMs(180_000)
                .build();

        // ---- 1) the diffusion transformer + the Wan2.2 VAE ----------------
        Path wan = download(WAN_REPO, transfer, endpoint, cacheDir,
                List.of("Wan2.2-TI2V-5B-" + quant + ".gguf", "VAE/Wan2.2_VAE.safetensors"));

        // ---- 2) the UMT5-XXL text encoder ---------------------------------
        Path t5 = download(T5_REPO, transfer, endpoint, cacheDir,
                List.of("umt5-xxl-encoder-" + quant + ".gguf"));

        System.out.println("\n=== Wan2.2 stack ready ===");
        System.out.println("DiT  : " + wan.resolve("Wan2.2-TI2V-5B-" + quant + ".gguf"));
        System.out.println("VAE  : " + wan.resolve("VAE/Wan2.2_VAE.safetensors"));
        System.out.println("T5XXL: " + t5.resolve("umt5-xxl-encoder-" + quant + ".gguf"));
    }

    private static Path download(String repo, HfTransfer transfer, String endpoint,
                                 String cacheDir, List<String> files) throws IOException {
        HfHub.Builder b = HfHub.create()
                .endpoint(endpoint)
                .token(HfToken.resolve())
                .transfer(transfer)
                .logger(s -> System.out.println("  " + s));
        if (cacheDir != null) b.cacheDir(Path.of(cacheDir));
        HfHub hub = b.build();

        System.out.println("\n--- " + repo + " ---");

        // ★ 逐文件直下，不依赖 tree API。
        //   镜像的 /api/models/.../tree/main 端点有时会 "Connection refused"，
        //   而文件端点正常 —— 明明知道要哪个文件，却因为列目录失败而卡住，
        //   是最冤的一种失败。
        Path snap = null;
        for (String f : files) {
            try {
                Path got = hub.hfHubDownloadFile(repo, f);
                if (snap == null) snap = got.getParent().getParent().getParent();
                System.out.println("  " + f + "  "
                        + (Files.isRegularFile(got) ? fmt(Files.size(got)) : "MISSING"));
            } catch (IOException e) {
                System.out.println("  !! 下载失败 " + f + ": " + e.getMessage());
                throw e;
            }
        }
        return snap != null ? snap : resolveLocalSnapshot(repo);
    }

    /** Finds the snapshot directory of a repo in the local cache. */
    private static Path resolveLocalSnapshot(String repo) {
        String cache = System.getenv("HF_HOME");
        Path root = Path.of(cache != null ? cache : System.getProperty("user.home") + "/.cache/huggingface")
                .resolve("hub")
                .resolve("models--" + repo.replaceFirst("/", "--"))
                .resolve("snapshots");
        if (!Files.isDirectory(root)) return root.resolve("__missing__");
        try (var s = Files.list(root)) {
            return s.filter(Files::isDirectory)
                    .max((a, b) -> Long.compare(mtime(a), mtime(b)))
                    .orElse(root.resolve("__missing__"));
        } catch (Exception e) {
            return root.resolve("__missing__");
        }
    }

    private static long mtime(Path p) {
        try {
            return Files.getLastModifiedTime(p).toMillis();
        } catch (Exception e) {
            return 0L;
        }
    }

    static String fmt(long b) {
        if (b < 1024) return b + " B";
        double v = b / 1024.0;
        if (v < 1024) return String.format(Locale.ROOT, "%.1f KiB", v);
        v /= 1024.0;
        if (v < 1024) return String.format(Locale.ROOT, "%.1f MiB", v);
        v /= 1024.0;
        return String.format(Locale.ROOT, "%.2f GiB", v);
    }
}
