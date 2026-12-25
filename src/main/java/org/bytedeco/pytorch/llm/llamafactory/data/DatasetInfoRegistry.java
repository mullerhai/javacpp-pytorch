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
package org.bytedeco.pytorch.llm.llamafactory.data;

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
 * LLaMA-Factory {@code dataset_info.json} reader.
 *
 * <p>Upstream LLaMA-Factory describes every dataset in a directory through a
 * single {@code dataset_info.json} manifest. Each entry names the data file,
 * the row format ({@code alpaca} / {@code sharegpt} / …), the column names
 * and — for multimodal training — the image / video columns.</p>
 *
 * <p>The Java port had no reader for this file: the dataset directory was
 * read by scanning for JSON files and guessing the format, which meant a
 * typo in a column mapping silently produced an empty or mis-parsed
 * dataset. This class makes the manifest the single source of truth.</p>
 *
 * <pre>{@code
 * DatasetInfoRegistry reg = DatasetInfoRegistry.load(Path.of("data/finetune"));
 * DatasetInfoRegistry.Entry e = reg.get("invoice_sft");
 * List<Map<String, Object>> rows = reg.readRows(e);
 * }</pre>
 */
public final class DatasetInfoRegistry {

    /** One dataset declaration from the manifest. */
    public static final class Entry {
        private final String name;
        private final String fileName;
        private final String formatting;
        private final Map<String, String> columns;
        private final Map<String, String> tags;
        /** Extra per-dataset knobs upstream also supports. */
        private final Map<String, Object> extra;

        Entry(String name, Map<String, Object> raw) {
            Objects.requireNonNull(name, "name");
            Objects.requireNonNull(raw, "raw");
            this.name = name;
            Object fn = raw.get("file_name");
            this.fileName = fn == null ? null : String.valueOf(fn);
            Object fmt = raw.get("formatting");
            this.formatting = fmt == null ? "alpaca" : String.valueOf(fmt).toLowerCase(java.util.Locale.ROOT);
            this.columns = stringMap(raw.get("columns"));
            this.tags = stringMap(raw.get("tags"));
            Map<String, Object> rest = new LinkedHashMap<>(raw);
            rest.remove("file_name");
            rest.remove("formatting");
            rest.remove("columns");
            rest.remove("tags");
            this.extra = java.util.Collections.unmodifiableMap(rest);
        }

        public String name() { return name; }

        /** The data file, relative to the dataset directory. */
        public String fileName() { return fileName; }

        /**
         * The row format: {@code alpaca}, {@code sharegpt}, {@code openai},
         * {@code conversational} …
         */
        public String formatting() { return formatting; }

        /** The column mapping (logical name → column in the data file). */
        public Map<String, String> columns() { return columns; }

        /** The role tags for the sharegpt-style formats. */
        public Map<String, String> tags() { return tags; }

        /** The remaining per-dataset knobs. */
        public Map<String, Object> extra() { return extra; }

        /**
         * The column holding the conversation, e.g. {@code messages}.
         *
         * <p>Upstream defaults to {@code "conversations"} for the sharegpt
         * format and {@code "instruction"} for alpaca. The manifest usually
         * overrides it — the multimodal ShareGPT datasets in the wild use
         * {@code "messages"}.</p>
         */
        public String conversationColumn() {
            String c = columns.get("messages");
            if (c == null) c = columns.get("conversations");
            if (c == null) c = columns.get("conversation");
            if (c == null) {
                c = "sharegpt".equals(formatting) ? "conversations" : "instruction";
            }
            return c;
        }

        /** The column holding the image paths, or {@code null}. */
        public String imageColumn() {
            String c = columns.get("images");
            if (c == null) c = columns.get("image");
            if (c == null) c = columns.get("image_path");
            return c;
        }

        /** The column holding the video paths, or {@code null}. */
        public String videoColumn() {
            String c = columns.get("videos");
            if (c == null) c = columns.get("video");
            return c;
        }

        /** The column holding the system prompt, or {@code null}. */
        public String systemColumn() {
            String c = columns.get("system");
            if (c == null) c = columns.get("system_prompt");
            return c;
        }

        /** The role tag used for the user turn. */
        public String userTag() { return tags.getOrDefault("user_tag", "human"); }

        /** The role tag used for the assistant turn. */
        public String assistantTag() { return tags.getOrDefault("assistant_tag", "gpt"); }

        /** The role tag used for the system turn. */
        public String systemTag() { return tags.getOrDefault("system_tag", "system"); }

        /** Whether this dataset carries images (and is therefore multimodal). */
        public boolean isMultimodal() { return imageColumn() != null; }

        @Override
        public String toString() {
            return "Entry{" + name + " file=" + fileName + " fmt=" + formatting + "}";
        }
    }

    /** The parsed manifest. */
    public static final class Registry {
        private final Path datasetDir;
        private final Map<String, Entry> entries;

        Registry(Path datasetDir, Map<String, Entry> entries) {
            this.datasetDir = datasetDir;
            this.entries = java.util.Collections.unmodifiableMap(entries);
        }

        public Path datasetDir() { return datasetDir; }

        public Entry get(String name) {
            Entry e = entries.get(name);
            if (e == null) {
                throw new IllegalArgumentException("Unknown dataset '" + name
                        + "'; known=" + entries.keySet());
            }
            return e;
        }

        public Entry getOrNull(String name) { return entries.get(name); }

        public boolean contains(String name) { return entries.containsKey(name); }

        public Set<String> names() { return entries.keySet(); }

        public Map<String, Entry> entries() { return entries; }

        /**
         * The dataset names, in declaration order, joined by {@code ","}.
         *
         * <p>Upstream's {@code dataset} argument accepts a comma-separated
         * list of dataset names, so this is the exact string the manifest
         * should be asked for.</p>
         */
        public String joinedNames() {
            return String.join(",", entries.keySet());
        }
    }

    private DatasetInfoRegistry() {}

    /**
     * Loads {@code dataset_info.json} from the dataset directory.
     *
     * @throws IOException when the manifest is missing or malformed
     */
    public static Registry load(Path datasetDir) throws IOException {
        Objects.requireNonNull(datasetDir, "datasetDir");
        Path manifest = datasetDir.resolve("dataset_info.json");
        if (!Files.isRegularFile(manifest)) {
            throw new IOException("dataset_info.json not found in " + datasetDir.toAbsolutePath()
                    + " — LLaMA-Factory requires it to map dataset names to files");
        }
        String json = Files.readString(manifest, StandardCharsets.UTF_8);
        Object decoded;
        try {
            decoded = Json.decode(json);
        } catch (Throwable t) {
            throw new IOException("dataset_info.json is not valid JSON: " + t.getMessage(), t);
        }
        if (!(decoded instanceof Map<?, ?> m)) {
            throw new IOException("dataset_info.json must contain a mapping of "
                    + "dataset name → spec; got " + (decoded == null ? "null" : decoded.getClass()));
        }
        Map<String, Entry> entries = new LinkedHashMap<>();
        for (Map.Entry<?, ?> e : m.entrySet()) {
            String name = String.valueOf(e.getKey());
            if (!(e.getValue() instanceof Map<?, ?> spec)) {
                throw new IOException("dataset_info.json entry '" + name + "' must be a mapping");
            }
            @SuppressWarnings("unchecked")
            Map<String, Object> raw = (Map<String, Object>) spec;
            entries.put(name, new Entry(name, raw));
        }
        return new Registry(datasetDir, entries);
    }

    /**
     * Reads the rows of a dataset.
     *
     * @param entry the dataset declaration
     * @return the raw rows, each a map of column name → value
     */
    public static List<Map<String, Object>> readRows(Registry registry, Entry entry)
            throws IOException {
        Objects.requireNonNull(registry, "registry");
        Objects.requireNonNull(entry, "entry");
        if (entry.fileName() == null || entry.fileName().isBlank()) {
            throw new IOException("Dataset '" + entry.name() + "' has no file_name");
        }
        Path file = registry.datasetDir().resolve(entry.fileName());
        if (!Files.isRegularFile(file)) {
            throw new IOException("Dataset '" + entry.name() + "' file not found: "
                    + file.toAbsolutePath());
        }
        String json = Files.readString(file, StandardCharsets.UTF_8);
        Object decoded;
        try {
            decoded = Json.decode(json);
        } catch (Throwable t) {
            throw new IOException("Failed to parse " + file.getFileName() + ": " + t.getMessage(), t);
        }
        List<Map<String, Object>> out = new ArrayList<>();
        if (decoded instanceof List<?> list) {
            for (Object o : list) {
                if (o instanceof Map<?, ?> row) {
                    @SuppressWarnings("unchecked")
                    Map<String, Object> m = (Map<String, Object>) row;
                    out.add(m);
                }
            }
        } else if (decoded instanceof Map<?, ?> single) {
            @SuppressWarnings("unchecked")
            Map<String, Object> m = (Map<String, Object>) single;
            out.add(m);
        } else {
            throw new IOException("Expected a JSON array of rows in " + file.getFileName());
        }
        return out;
    }

    /** Convenience: load the manifest and read one dataset's rows. */
    public static List<Map<String, Object>> loadRows(Path datasetDir, String datasetName)
            throws IOException {
        Registry reg = load(datasetDir);
        return readRows(reg, reg.get(datasetName));
    }

    /**
     * Resolves an image path against the dataset directory.
     *
     * <p>Upstream stores image paths either absolutely or relative to the
     * dataset directory. A relative path that does not resolve is reported
     * as {@code null} so the caller can decide whether to fail or to skip
     * — a silently-dropped image produces a sample whose {@code <image>}
     * count no longer matches its image count, which is exactly the failure
     * the upstream pre-flight check exists to catch.</p>
     */
    public static Path resolveMediaPath(Path datasetDir, String raw) {
        if (raw == null || raw.isBlank()) return null;
        Path p = Path.of(raw);
        if (p.isAbsolute()) return Files.exists(p) ? p : null;
        Path candidate = datasetDir.resolve(p);
        if (Files.exists(candidate)) return candidate;
        // Fall back to the media_dir convention: <dataset_dir>/<file name>.
        Path byName = datasetDir.resolve(p.getFileName().toString());
        return Files.exists(byName) ? byName : null;
    }

    /** Counts the {@code <image>} placeholders in a row's messages. */
    public static int countImageTags(List<Map<String, Object>> messages) {
        if (messages == null) return 0;
        int n = 0;
        for (Map<String, Object> m : messages) {
            Object content = m.get("content");
            if (content instanceof String s) {
                n += countOccurrences(s, "<image>");
            }
        }
        return n;
    }

    private static int countOccurrences(String haystack, String needle) {
        if (haystack == null || needle == null || needle.isEmpty()) return 0;
        int n = 0;
        int i = haystack.indexOf(needle);
        while (i >= 0) {
            n++;
            i = haystack.indexOf(needle, i + needle.length());
        }
        return n;
    }

    /** All distinct media paths referenced by a set of rows. */
    public static Set<String> collectMediaPaths(List<Map<String, Object>> rows, String column) {
        Set<String> out = new LinkedHashSet<>();
        if (rows == null || column == null) return out;
        for (Map<String, Object> row : rows) {
            Object v = row.get(column);
            if (v instanceof String s) {
                out.add(s);
            } else if (v instanceof List<?> list) {
                for (Object o : list) {
                    if (o != null) out.add(String.valueOf(o));
                }
            }
        }
        return out;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, String> stringMap(Object o) {
        Map<String, String> out = new LinkedHashMap<>();
        if (o instanceof Map<?, ?> m) {
            for (Map.Entry<?, ?> e : m.entrySet()) {
                if (e.getValue() != null) {
                    out.put(String.valueOf(e.getKey()), String.valueOf(e.getValue()));
                }
            }
        }
        return java.util.Collections.unmodifiableMap(out);
    }
}
