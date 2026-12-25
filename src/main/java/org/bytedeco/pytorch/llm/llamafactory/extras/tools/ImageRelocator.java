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

import org.bytedeco.pytorch.llm.llamafactory.data.DatasetInfoRegistry;
import org.bytedeco.pytorch.utils.json.Json;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * The {@code relocate_images.py} counterpart: rewrites the absolute image
 * paths of a dataset so that they point at the local image root.
 *
 * <h2>Why this exists</h2>
 * <p>The dataset builder writes <b>absolute</b> paths (the safest choice —
 * a relative path breaks as soon as the working directory changes). But the
 * project travels between machines: a dataset built on Linux carries
 * {@code /home/user/...} paths that do not exist on a Mac, and the training
 * run dies with a {@code FileNotFoundError} on the first sample.</p>
 *
 * <p>This tool remaps by <b>file name</b> (and by the last two path
 * components, which cover the {@code images/DOC-0001_p1.png} layout), and
 * then verifies that every referenced image actually exists — a broken
 * reference is reported, not written silently.</p>
 */
public final class ImageRelocator {

    private ImageRelocator() {}

    /** The outcome of a relocation. */
    public static final class Result {
        /** The files that were rewritten. */
        public final Map<String, Integer> changedPerFile = new LinkedHashMap<>();
        /** The number of distinct paths that were remapped. */
        public int changedPaths;
        /** The images that could not be found under the image root. */
        public final Set<String> missing = new LinkedHashSet<>();
        /** The number of samples processed per file. */
        public final Map<String, Integer> samplesPerFile = new LinkedHashMap<>();

        /** Whether every referenced image was found. */
        public boolean ok() { return missing.isEmpty(); }
    }

    /**
     * Remaps one path.
     *
     * @param path      the original path
     * @param imageRoot the local image root
     * @return the remapped path (the original when it already exists)
     */
    public static String remap(String path, Path imageRoot) {
        if (path == null || path.isBlank()) return path;
        Path p = Path.of(path);
        if (Files.exists(p)) {
            return p.toAbsolutePath().normalize().toString();
        }
        Path byName = imageRoot.resolve(p.getFileName().toString());
        if (Files.exists(byName)) {
            return byName.toAbsolutePath().normalize().toString();
        }
        // The "images/DOC-0001_p1.png" layout: try the last two components.
        int n = p.getNameCount();
        if (n >= 2) {
            Path byTwo = imageRoot.resolve(p.getName(n - 2).toString())
                    .resolve(p.getName(n - 1).toString());
            if (Files.exists(byTwo)) {
                return byTwo.toAbsolutePath().normalize().toString();
            }
        }
        return byName.toAbsolutePath().normalize().toString();
    }

    /**
     * Relocates every dataset file of a directory.
     *
     * @param dataDir   the directory holding {@code dataset_info.json} and the
     *                  dataset JSON files
     * @param imageRoot the local image root
     * @param dryRun    when {@code true}, nothing is written
     */
    public static Result relocate(Path dataDir, Path imageRoot, boolean dryRun)
            throws IOException {
        Objects.requireNonNull(dataDir, "dataDir");
        Objects.requireNonNull(imageRoot, "imageRoot");
        Result result = new Result();
        if (!Files.isDirectory(imageRoot)) {
            throw new IOException("The image root does not exist: " + imageRoot.toAbsolutePath());
        }

        // The manifest tells us which files hold the rows; the other JSON
        // files (stats, gold) are not rewritten — the gold file holds the
        // answers, not the images.
        List<Path> datasetFiles = new ArrayList<>();
        Path manifest = dataDir.resolve("dataset_info.json");
        if (Files.isRegularFile(manifest)) {
            DatasetInfoRegistry.Registry registry = DatasetInfoRegistry.load(dataDir);
            for (DatasetInfoRegistry.Entry e : registry.entries().values()) {
                if (e.fileName() == null) continue;
                datasetFiles.add(dataDir.resolve(e.fileName()));
            }
        } else {
            try (java.util.stream.Stream<Path> s = Files.list(dataDir)) {
                s.filter(p -> p.getFileName().toString().endsWith(".json"))
                        .filter(p -> !p.getFileName().toString().equals("dataset_info.json"))
                        .filter(p -> !p.getFileName().toString().equals("stats.json"))
                        .forEach(datasetFiles::add);
            }
        }

        for (Path file : datasetFiles) {
            if (!Files.isRegularFile(file)) continue;
            String raw = Files.readString(file, StandardCharsets.UTF_8);
            Object decoded = Json.decode(raw);
            if (!(decoded instanceof List<?> rows)) continue;

            int changed = 0;
            for (Object o : rows) {
                if (!(o instanceof Map<?, ?> row)) continue;
                @SuppressWarnings("unchecked")
                Map<String, Object> r = (Map<String, Object>) row;
                Object imgs = r.get("images");
                if (!(imgs instanceof List<?> list)) continue;
                List<Object> remapped = new ArrayList<>(list.size());
                for (Object item : list) {
                    if (item == null) {
                        remapped.add(null);
                        continue;
                    }
                    String original = String.valueOf(item);
                    String next = remap(original, imageRoot);
                    if (!Files.exists(Path.of(next))) {
                        result.missing.add(Path.of(next).getFileName().toString());
                    }
                    if (!next.equals(original)) changed++;
                    remapped.add(next);
                }
                r.put("images", remapped);
            }
            result.changedPerFile.put(file.getFileName().toString(), changed);
            result.samplesPerFile.put(file.getFileName().toString(), rows.size());
            result.changedPaths += changed;
            if (!dryRun) {
                Files.writeString(file, Json.encode(rows), StandardCharsets.UTF_8);
            }
        }
        return result;
    }

    /**
     * Verifies that every image referenced by the dataset exists and that the
     * {@code <image>} tag count matches the number of images.
     *
     * <p>This is the check that prevents the single worst dataset bug: a
     * mismatch between the number of {@code <image>} placeholders and the
     * number of images makes the visual features land on the wrong
     * tokens.</p>
     */
    public static Verification verify(Path dataDir) throws IOException {
        Verification v = new Verification();
        Path manifest = dataDir.resolve("dataset_info.json");
        if (!Files.isRegularFile(manifest)) {
            throw new IOException("dataset_info.json not found in " + dataDir.toAbsolutePath());
        }
        DatasetInfoRegistry.Registry registry = DatasetInfoRegistry.load(dataDir);
        for (DatasetInfoRegistry.Entry e : registry.entries().values()) {
            List<Map<String, Object>> rows = DatasetInfoRegistry.readRows(registry, e);
            v.datasets.put(e.name(), rows.size());
            String convCol = e.conversationColumn();
            String imgCol = e.imageColumn();
            for (Map<String, Object> row : rows) {
                v.samples++;
                Object conv = row.get(convCol);
                int tags = DatasetInfoRegistry.countImageTags(
                        conv instanceof List<?> l ? castMessages(l) : null);
                Object imgs = row.get(imgCol);
                int nImages = imgs instanceof List<?> l ? l.size() : (imgs == null ? 0 : 1);
                if (tags != nImages) {
                    v.tagMismatches++;
                    v.mismatchSamples.add(e.name());
                }
                v.images += nImages;
                if (imgs instanceof List<?> l) {
                    for (Object item : l) {
                        if (item == null) continue;
                        if (!Files.exists(Path.of(String.valueOf(item)))) {
                            v.missingImages.add(String.valueOf(item));
                        }
                    }
                }
            }
        }
        return v;
    }

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> castMessages(List<?> raw) {
        List<Map<String, Object>> out = new java.util.ArrayList<>();
        for (Object o : raw) {
            if (o instanceof Map<?, ?> m) {
                out.add((Map<String, Object>) m);
            }
        }
        return out;
    }

    /** The verification report. */
    public static final class Verification {
        /** The number of samples per dataset. */
        public final Map<String, Integer> datasets = new LinkedHashMap<>();
        /** The total number of samples. */
        public int samples;
        /** The total number of referenced images. */
        public int images;
        /** The number of samples whose tag count disagrees with the image count. */
        public int tagMismatches;
        /** The datasets that hold a mismatching sample. */
        public final Set<String> mismatchSamples = new LinkedHashSet<>();
        /** The images that do not exist. */
        public final Set<String> missingImages = new LinkedHashSet<>();

        /** Whether the dataset is consistent. */
        public boolean ok() {
            return tagMismatches == 0 && missingImages.isEmpty();
        }
    }

    /**
     * The command-line entry point.
     *
     * <pre>
     * java ... ImageRelocator --data-dir &lt;dir&gt; --image-root &lt;dir&gt; [--dry-run] [--verify]
     * </pre>
     */
    public static void main(String[] args) throws IOException {
        Path dataDir = Path.of("data/finetune");
        Path imageRoot = Path.of("data/raw/images");
        boolean dryRun = false;
        boolean verifyOnly = false;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--data-dir" -> dataDir = Path.of(args[++i]);
                case "--image-root" -> imageRoot = Path.of(args[++i]);
                case "--dry-run" -> dryRun = true;
                case "--verify" -> verifyOnly = true;
                default -> { /* ignore */ }
            }
        }
        if (verifyOnly) {
            Verification v = verify(dataDir);
            System.out.println("[verify] datasets=" + v.datasets);
            System.out.println("[verify] samples=" + v.samples + " images=" + v.images);
            System.out.println("[verify] tag/image mismatches=" + v.tagMismatches
                    + " missing images=" + v.missingImages.size());
            if (!v.ok()) {
                v.missingImages.stream().limit(5).forEach(p -> System.out.println("  missing: " + p));
                System.exit(1);
            }
            System.out.println("[verify] OK");
            return;
        }
        Result r = relocate(dataDir, imageRoot, dryRun);
        r.changedPerFile.forEach((f, n) -> System.out.println(
                "[relocate] " + f + ": " + r.samplesPerFile.get(f) + " samples, "
                        + n + " image paths rewritten"));
        if (!r.ok()) {
            System.out.println("[relocate] " + r.missing.size()
                    + " images were not found under " + imageRoot.toAbsolutePath());
            System.exit(1);
        }
        System.out.println("[relocate] done (" + r.changedPaths + " distinct paths updated)"
                + (dryRun ? " [dry-run, nothing written]" : ""));
    }
}
