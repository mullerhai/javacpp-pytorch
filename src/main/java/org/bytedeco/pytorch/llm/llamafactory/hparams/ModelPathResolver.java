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
package org.bytedeco.pytorch.llm.llamafactory.hparams;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * ★ Canonical model-path resolution.
 *
 * <h2>Why this exists</h2>
 * <p>This repository keeps <b>every</b> model — the base checkpoints that
 * were downloaded, the adapters that were trained and the merged exports
 * that were produced — under one directory:
 *
 * <pre>{@code
 *   <repo>/tools/models/
 *       Qwen__Qwen2.5-VL-3B-Instruct/     ← downloaded base model
 *       Qwen__Qwen2.5-0.5B-Instruct/
 *       _onnx/                              ← exported ONNX graphs
 *       _synthetic_qwen2vl/                 ← the synthetic test checkpoint
 * }</pre>
 *
 * <p>Upstream LLaMA-Factory resolves a model name against the HuggingFace
 * cache, which on this machine is scattered across {@code ~/.cache/} and
 * {@code ~/Downloads/}. That made the same model reachable under three
 * different paths, and a checkpoint trained yesterday could not be found
 * today.</p>
 *
 * <h2>The resolution order</h2>
 * <ol>
 *   <li>An <b>absolute</b> path is used verbatim.</li>
 *   <li>An <b>existing</b> relative directory is used verbatim (so a
 *       config that points at {@code ./saves/lora} keeps working).</li>
 *   <li>A <b>directory name</b> that already exists under the models root
 *       is used.</li>
 *   <li>A <b>hub id</b> ({@code org/name}) maps to
 *       {@code <root>/org__name} — the same sanitisation the download
 *       script uses, so the id and the directory agree.</li>
 *   <li>Otherwise the name is treated as a hub id and the path is
 *       <i>reported</i>, not created: the caller decides whether to
 *       download or to fail.</li>
 * </ol>
 *
 * <h2>The root is configurable</h2>
 * <p>The environment variable {@code LLAMAFACTORY_MODELS_DIR} overrides the
 * default. This is what lets the same config run on a Linux training box
 * (where the models live on a fast local disk) and on the Mac.</p>
 */
public final class ModelPathResolver {

    /** The environment variable that overrides the models root. */
    public static final String MODELS_DIR_ENV = "LLAMAFACTORY_MODELS_DIR";

    /** The default models root, relative to the repository. */
    public static final String DEFAULT_MODELS_DIR = "tools/models";

    private ModelPathResolver() {}

    /**
     * The canonical models root.
     *
     * @return the absolute path of the models directory
     */
    public static Path modelsRoot() {
        String env = System.getenv(MODELS_DIR_ENV);
        if (env != null && !env.isBlank()) {
            return Path.of(env).toAbsolutePath().normalize();
        }
        return repositoryRoot().resolve(DEFAULT_MODELS_DIR).toAbsolutePath().normalize();
    }

    /**
     * Locates the repository root.
     *
     * <p>The search walks up from the working directory looking for the
     * {@code tools/models} marker, then falls back to the system property
     * {@code javacpp.mini.torch.root}, then to the current directory. The
     * walk-up is what makes the CLI work from any subdirectory of the
     * project — which is exactly how a training script invokes it.</p>
     */
    public static Path repositoryRoot() {
        String prop = System.getProperty("javacpp.mini.torch.root");
        if (prop != null && !prop.isBlank()) {
            return Path.of(prop).toAbsolutePath().normalize();
        }
        Path cur = Path.of("").toAbsolutePath().normalize();
        for (Path p = cur; p != null; p = p.getParent()) {
            if (Files.isDirectory(p.resolve(DEFAULT_MODELS_DIR))) {
                return p;
            }
            if (Files.isRegularFile(p.resolve("pom.xml"))
                    && Files.isDirectory(p.resolve("tools"))) {
                return p;
            }
        }
        return cur;
    }

    /**
     * Resolves a model name to a concrete path.
     *
     * @param name the model name: an absolute path, a relative directory, a
     *             directory name under the models root, or a hub id
     * @return the resolved path (absolute)
     */
    public static Path resolve(String name) {
        if (name == null || name.isBlank()) {
            throw new IllegalArgumentException("model name must be non-blank");
        }
        String trimmed = name.trim();
        Path p = Path.of(trimmed);

        // 1. Absolute path — verbatim.
        if (p.isAbsolute()) {
            return p.normalize();
        }

        // 2. An existing relative directory — verbatim (so "./saves/lora"
        //    and "saves/qwen/lora" keep pointing at the trained adapter).
        if (Files.isDirectory(p)) {
            return p.toAbsolutePath().normalize();
        }

        Path root = modelsRoot();

        // 3. A directory name that already exists under the models root.
        Path direct = root.resolve(trimmed);
        if (Files.isDirectory(direct)) {
            return direct.normalize();
        }

        // 4. A hub id → the sanitised directory name. The repository holds
        //    checkpoints under both the single-underscore convention
        //    (Qwen_Qwen2.5-VL-3B-Instruct) and the double-underscore one
        //    (Qwen__Qwen2.5-0.5B-Instruct), so both spellings are tried
        //    before the run is told the model is missing.
        for (String candidate : hubIdCandidates(trimmed)) {
            Path sanitised = root.resolve(candidate);
            if (Files.isDirectory(sanitised)) {
                return sanitised.normalize();
            }
        }

        // 5. Nothing exists yet — return the canonical location anyway so
        //    the caller can download into it or report the miss.
        return root.resolve(sanitise(trimmed)).normalize();
    }

    /**
     * The candidate directory names for a hub id.
     *
     * <p>The two conventions differ only in the separator between the
     * organisation and the model name, and the repository contains
     * checkpoints laid out both ways. Both are tried; the double-underscore
     * spelling comes first because it is the one the download script
     * writes.</p>
     */
    public static List<String> hubIdCandidates(String hubId) {
        List<String> out = new ArrayList<>();
        if (hubId == null || hubId.isBlank()) {
            return out;
        }
        String s = hubId.trim();
        while (s.startsWith("/")) s = s.substring(1);
        while (s.endsWith("/")) s = s.substring(0, s.length() - 1);
        int slash = s.indexOf('/');
        if (slash <= 0 || slash >= s.length() - 1) {
            // Not an org/name pair — the flat name is the only candidate.
            out.add(s.replace('/', '_'));
            return out;
        }
        String org = s.substring(0, slash).replace('/', '_');
        String rest = s.substring(slash + 1).replace('/', '_');
        out.add(org + "__" + rest);
        out.add(org + "_" + rest);
        return out;
    }

    /**
     * ★ Resolves an <b>artifact</b> path — a trained adapter, a checkpoint
     * directory or an export directory.
     *
     * <p>Unlike {@link #resolve(String)}, this method does <b>not</b> apply
     * the hub-id sanitisation: an artifact keeps its relative structure, so
     * {@code saves/qwen25vl-3b/lora} becomes
     * {@code <models>/saves/qwen25vl-3b/lora}. That is what makes every
     * produced artifact reachable from the one canonical models directory,
     * with a layout a human can read.</p>
     *
     * @param name the artifact path
     * @return the resolved absolute path
     */
    public static Path resolveArtifact(String name) {
        if (name == null || name.isBlank()) {
            throw new IllegalArgumentException("artifact path must be non-blank");
        }
        Path p = Path.of(name.trim());
        if (p.isAbsolute()) {
            return p.normalize();
        }
        if (Files.isDirectory(p)) {
            return p.toAbsolutePath().normalize();
        }
        return modelsRoot().resolve(p).normalize();
    }

    /**
     * Resolves a model name and reports whether it exists.
     *
     * @param name the model name
     * @return the resolution outcome
     */
    public static Resolution resolveChecked(String name) {
        Path resolved = resolve(name);
        boolean exists = Files.isDirectory(resolved);
        boolean isHubId = name != null && name.contains("/") && !name.startsWith("/");
        return new Resolution(resolved, exists, isHubId);
    }

    /**
     * The sanitised directory name of a hub id.
     *
     * <p>{@code Qwen/Qwen2.5-VL-3B-Instruct} becomes
     * {@code Qwen__Qwen2.5-VL-3B-Instruct} — the same convention the
     * download script uses, so the directory and the id always agree.</p>
     */
    public static String sanitise(String hubId) {
        Objects.requireNonNull(hubId, "hubId");
        String s = hubId.trim();
        while (s.startsWith("/")) s = s.substring(1);
        while (s.endsWith("/")) s = s.substring(0, s.length() - 1);
        s = s.replace('/', '_');
        s = s.replace("__", "_");
        // The convention is a double underscore between org and name.
        int first = hubId.indexOf('/');
        if (first > 0) {
            String org = hubId.substring(0, first).replace('/', '_');
            String rest = hubId.substring(first + 1).replace('/', '_');
            return org + "__" + rest;
        }
        return s;
    }

    /**
     * The canonical directory of a hub id under the models root.
     */
    public static Path hubPath(String hubId) {
        return modelsRoot().resolve(sanitise(hubId)).normalize();
    }

    /**
     * Lists the models available under the models root.
     *
     * @return a name → path map, sorted by name
     */
    public static Map<String, Path> available() {
        Map<String, Path> out = new LinkedHashMap<>();
        Path root = modelsRoot();
        if (!Files.isDirectory(root)) {
            return out;
        }
        try (java.util.stream.Stream<Path> s = Files.list(root)) {
            List<Path> dirs = new ArrayList<>();
            s.filter(Files::isDirectory).forEach(dirs::add);
            dirs.sort((a, b) -> a.getFileName().toString()
                    .compareToIgnoreCase(b.getFileName().toString()));
            for (Path d : dirs) {
                out.put(d.getFileName().toString(), d.toAbsolutePath().normalize());
            }
        } catch (IOException ignored) {
            // A missing or unreadable root simply yields an empty inventory.
        }
        return out;
    }

    /**
     * Whether the given directory looks like a model checkpoint.
     *
     * <p>The check is deliberately structural rather than name-based: a
     * directory must hold either a {@code config.json} (a HF checkpoint)
     * or a {@code model.safetensors} / {@code *.safetensors} file (an
     * exported model).</p>
     */
    public static boolean looksLikeCheckpoint(Path dir) {
        if (dir == null || !Files.isDirectory(dir)) return false;
        if (Files.isRegularFile(dir.resolve("config.json"))) return true;
        if (Files.isRegularFile(dir.resolve("model.safetensors"))) return true;
        try (java.util.stream.Stream<Path> s = Files.list(dir)) {
            return s.anyMatch(p -> p.getFileName().toString().endsWith(".safetensors"));
        } catch (IOException ignored) {
            return false;
        }
    }

    /**
     * The resolution outcome.
     *
     * @param path the resolved path
     * @param exists whether the path currently holds a directory
     * @param hubId whether the original name was a hub id
     */
    public record Resolution(Path path, boolean exists, boolean hubId) {
        /** A human-readable description used in the CLI's error messages. */
        public String describe() {
            if (exists) {
                return path.toString();
            }
            return path + " (does not exist yet; download it into "
                    + modelsRoot() + " first)";
        }
    }

    /** The lower-cased file extension of a path, or {@code ""}. */
    static String extension(Path p) {
        String n = p.getFileName().toString();
        int dot = n.lastIndexOf('.');
        return dot < 0 ? "" : n.substring(dot + 1).toLowerCase(Locale.ROOT);
    }
}
