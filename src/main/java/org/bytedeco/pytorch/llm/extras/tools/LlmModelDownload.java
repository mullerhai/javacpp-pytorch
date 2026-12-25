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
package org.bytedeco.pytorch.llm.extras.tools;

import org.bytedeco.pytorch.llm.hub.HfHub;
import org.bytedeco.pytorch.llm.hub.HfToken;
import org.bytedeco.pytorch.llm.hub.HfTransfer;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * Downloads a Hugging Face repository through the project's own
 * {@link HfHub} client, with the parallel ranged transfer enabled.
 *
 * <h2>★ Why this exists</h2>
 * <p>The canonical model store for this project is
 * {@code <repo>/tools/models}. This tool downloads a repository there and
 * then links the hub snapshot into that directory, so every model — base
 * checkpoint, fine-tuned export or quantization — ends up in one place.</p>
 *
 * <p>It exercises the same code path a training run uses
 * ({@code HfHub.snapshotDownload}), so a model fetched here is byte-for-byte
 * the model the trainer will load later.</p>
 *
 * <pre>{@code
 * java -cp ... LlmModelDownload \
 *      --repo unsloth/Wan2.2-TI2V-5B-GGUF \
 *      --dest tools/models \
 *      --include "*.gguf" "VAE/*"
 * }</pre>
 */
public final class LlmModelDownload {

    private LlmModelDownload() {}

    public static void main(String[] args) throws Exception {
        String repo = null;
        String revision = "main";
        String dest = "tools/models";
        String endpoint = null;
        List<String> include = List.of();
        int workers = 16;
        int chunkMb = 4;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--repo" -> repo = args[++i];
                case "--revision" -> revision = args[++i];
                case "--dest" -> dest = args[++i];
                case "--endpoint" -> endpoint = args[++i];
                case "--workers" -> workers = Integer.parseInt(args[++i]);
                case "--chunk-mb" -> chunkMb = Integer.parseInt(args[++i]);
                case "--include" -> {
                    List<String> pats = new java.util.ArrayList<>();
                    while (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                        pats.add(args[++i]);
                    }
                    include = pats;
                }
                default -> {
                    System.err.println("unknown arg: " + args[i]);
                    usage();
                    System.exit(2);
                }
            }
        }
        if (repo == null) {
            usage();
            System.exit(2);
        }

        HfHub.Builder b = HfHub.create()
                .transfer(HfTransfer.create()
                        .maxWorkers(workers)
                        .chunkSize(chunkMb << 20)
                        .connectTimeoutMs(30_000)
                        .readTimeoutMs(300_000)
                        .build())
                .logger(System.out::println);
        if (endpoint != null) {
            b = b.endpoint(endpoint);
        } else {
            // ★ Auto-detect: the official huggingface.co host is unreachable
            //   from mainland networks, so HfHub probes it once and falls
            //   back to the China mirror automatically.
            b = b.endpoint(HfToken.resolveEndpoint(true));
        }
        HfHub hub = b.build();

        System.out.println("[download] repo=" + repo + " revision=" + revision
                + " endpoint=" + hub.endpoint());

        // Resolve the wildcard patterns against the repository's real file
        // list (Hub tree API) so that "*.gguf" and "VAE/*" become concrete
        // file names — the download endpoint needs exact paths.
        List<String> files = hub.listRepoFiles(repo, revision, "models");
        if (files.isEmpty()) {
            throw new java.io.IOException("Cannot list files of " + repo);
        }
        List<String> wanted = new java.util.ArrayList<>();
        for (String f : files) {
            if (include.isEmpty()) {
                wanted.add(f);
                continue;
            }
            for (String pat : include) {
                if (matchGlob(f, pat)) {
                    wanted.add(f);
                    break;
                }
            }
        }
        System.out.println("[download] repo has " + files.size() + " files, selected " + wanted.size());
        for (String f : wanted) {
            System.out.println("[download]   * " + f);
        }
        if (wanted.isEmpty()) {
            throw new java.io.IOException("No files matched " + include + " in " + repo);
        }

        Path snap = hub.downloadRepoFiles(repo, revision, "models", wanted, null);
        System.out.println("[download] snapshot=" + snap);

        // Mirror the snapshot into the canonical model store.
        Path destRoot = Path.of(dest).toAbsolutePath().normalize();
        Files.createDirectories(destRoot);
        String folder = repo.replace('/', '_');
        Path target = destRoot.resolve(folder);
        linkInto(snap, target);
        System.out.println("[download] installed -> " + target);
    }

    /**
     * Glob matcher supporting {@code *}, {@code ?} and {@code **}.
     * A pattern without any wildcard matches exactly.
     */
    static boolean matchGlob(String path, String pattern) {
        if (pattern == null || pattern.isEmpty()) return false;
        if (pattern.indexOf('*') < 0 && pattern.indexOf('?') < 0) {
            return path.equals(pattern);
        }
        StringBuilder re = new StringBuilder();
        int i = 0;
        while (i < pattern.length()) {
            char c = pattern.charAt(i);
            if (c == '*') {
                if (i + 1 < pattern.length() && pattern.charAt(i + 1) == '*') {
                    re.append(".*");
                    i += 2;
                    if (i < pattern.length() && pattern.charAt(i) == '/') i++;
                    continue;
                }
                re.append("[^/]*");
                i++;
            } else if (c == '?') {
                re.append("[^/]");
                i++;
            } else {
                re.append(java.util.regex.Pattern.quote(String.valueOf(c)));
                i++;
            }
        }
        return path.matches(re.toString());
    }

    /**
     * Copies (or hard-links) the snapshot into the model store. Hard links
     * keep multi-GB checkpoints from being duplicated on disk.
     */
    private static void linkInto(Path snap, Path target) throws Exception {
        if (Files.exists(target)) {
            System.out.println("[download] already present: " + target);
            return;
        }
        Files.createDirectories(target);
        try (var walk = Files.walk(snap)) {
            for (Path p : walk.toList()) {
                Path rel = snap.relativize(p);
                Path out = target.resolve(rel.toString());
                if (Files.isDirectory(p)) {
                    Files.createDirectories(out);
                } else if (Files.isRegularFile(p)) {
                    Files.createDirectories(out.getParent());
                    try {
                        Files.createLink(out, p);
                    } catch (UnsupportedOperationException | java.io.IOException e) {
                        Files.copy(p, out, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
                    }
                }
            }
        }
    }

    private static void usage() {
        System.err.println("usage: LlmModelDownload --repo <org/name> [--revision main] "
                + "[--dest tools/models] [--endpoint https://hf-mirror.com] "
                + "[--workers 16] [--chunk-mb 4] [--include <glob>...]");
    }
}
