package org.bytedeco.pytorch.data.multimodal;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Function;

/**
 * A dataset of {@link MultimodalSample}s, backed by a manifest and a set of
 * per-modality loaders.
 *
 * <h2>The manifest</h2>
 * <p>The dataset is described by a manifest: one JSON object per line, each
 * naming the files that make up a sample. This is the WebDataset
 * convention, generalised to several modalities:</p>
 * <pre>
 *   {"id": "0001", "image": "images/0001.png", "audio": "audio/0001.wav", "text": "caption/0001.txt"}
 *   {"id": "0002", "image": "images/0002.png", "text": "caption/0002.txt"}
 * </pre>
 * <p>Every value is a path relative to the manifest's directory. A sample
 * that lacks a modality is still valid; the collator pads it.</p>
 *
 * <h2>Loading and caching</h2>
 * <p>The dataset itself only parses the manifest. The actual decoding happens
 * lazily, through the per-modality {@link Loader}s, the first time a sample
 * is requested. An optional in-memory cache keeps the decoded payloads, so
 * that the second epoch does not pay the decoding cost again.</p>
 *
 * <h2>Example</h2>
 * <pre>
 *   MultimodalDataset dataset = MultimodalDataset.fromManifest("data/manifest.jsonl")
 *       .loader("image", path -&gt; loadImage(path))
 *       .loader("text", path -&gt; Files.readString(path))
 *       .cache(256);
 *
 *   MultimodalSample s = dataset.get(0);
 * </pre>
 */
public class MultimodalDataset {

    /** A loader that turns a file path into a modality payload. */
    public interface Loader {
        /**
         * Load the payload of the given file.
         *
         * @param path the absolute path of the file
         * @return the payload
         * @throws IOException when the file cannot be read
         */
        Object load(Path path) throws IOException;
    }

    /** The description of one sample: the modality to file mapping. */
    private static final class Entry {
        String id;
        final Map<String, String> files = new LinkedHashMap<>();

        Entry(String id) { this.id = id; }
    }

    private final Path root;
    private final List<Entry> entries;
    private final Map<String, Loader> loaders = new LinkedHashMap<>();
    private final Map<String, Function<Object, Object>> transformers = new LinkedHashMap<>();
    private final Map<String, Integer> cacheSizes = new LinkedHashMap<>();
    private final Map<String, Map<String, Object>> caches = new ConcurrentHashMap<>();
    private final Map<String, Object> metadata = new LinkedHashMap<>();

    /**
     * Creates an empty dataset.
     *
     * @param root the directory the manifest paths are relative to
     */
    public MultimodalDataset(Path root) {
        this.root = root;
        this.entries = new ArrayList<>();
    }

    /**
     * Load a dataset from a JSON-lines manifest.
     *
     * @param manifestPath the path of the manifest
     * @return the dataset
     * @throws IOException when the manifest cannot be read
     */
    public static MultimodalDataset fromManifest(String manifestPath) throws IOException {
        Path manifest = Path.of(manifestPath);
        Path root = manifest.toAbsolutePath().getParent();
        MultimodalDataset dataset = new MultimodalDataset(root);
        for (String line : Files.readAllLines(manifest, StandardCharsets.UTF_8)) {
            String trimmed = line.trim();
            if (trimmed.isEmpty() || trimmed.startsWith("#")) continue;
            dataset.entries.add(parseEntry(trimmed));
        }
        dataset.metadata.put("manifest", manifestPath);
        return dataset;
    }

    /**
     * Create a dataset from an in-memory list of samples.
     *
     * @param samples the samples
     */
    public static MultimodalDataset ofSamples(List<MultimodalSample> samples) {
        MultimodalDataset dataset = new MultimodalDataset(Path.of("."));
        for (MultimodalSample s : samples) {
            Entry e = new Entry(null);
            for (String m : s.modalities()) {
                e.files.put(m, null);
            }
            dataset.entries.add(e);
        }
        dataset.inMemory = samples;
        return dataset;
    }

    /** The in-memory samples, when the dataset was built from a list. */
    private List<MultimodalSample> inMemory;

    /**
     * Parse one manifest line into an entry.
     *
     * <p>A small, dependency-free JSON object parser is used, so that the
     * dataset does not force a JSON library onto the caller.</p>
     */
    private static Entry parseEntry(String line) {
        Entry entry = new Entry(null);
        int i = 0;
        int n = line.length();
        while (i < n) {
            while (i < n && line.charAt(i) != '"') i++;
            if (i >= n) break;
            int keyStart = ++i;
            while (i < n && line.charAt(i) != '"') {
                if (line.charAt(i) == '\\') i++;
                i++;
            }
            String key = line.substring(keyStart, i);
            i++;   // the closing quote
            while (i < n && line.charAt(i) != ':') i++;
            i++;   // the colon
            while (i < n && Character.isWhitespace(line.charAt(i))) i++;
            if (i >= n) break;
            if (line.charAt(i) == '"') {
                i++;
                StringBuilder sb = new StringBuilder();
                while (i < n && line.charAt(i) != '"') {
                    if (line.charAt(i) == '\\' && i + 1 < n) {
                        i++;
                        char c = line.charAt(i);
                        switch (c) {
                            case 'n': sb.append('\n'); break;
                            case 't': sb.append('\t'); break;
                            case 'r': sb.append('\r'); break;
                            default: sb.append(c); break;
                        }
                    } else {
                        sb.append(line.charAt(i));
                    }
                    i++;
                }
                i++;
                String value = sb.toString();
                if ("id".equals(key)) entry.id = value;
                else entry.files.put(key, value);
            } else {
                // A number or a boolean: read the literal.
                int start = i;
                while (i < n && line.charAt(i) != ',' && line.charAt(i) != '}') i++;
                String value = line.substring(start, i).trim();
                entry.files.put(key, value);
            }
            while (i < n && line.charAt(i) != ',') i++;
            i++;
        }
        return entry;
    }

    /**
     * Register the loader of a modality.
     *
     * @param modality the modality name
     * @param loader   the loader
     */
    public MultimodalDataset loader(String modality, Loader loader) {
        loaders.put(modality, loader);
        return this;
    }

    /**
     * Register a transformer that post-processes a modality payload.
     *
     * @param modality    the modality name
     * @param transformer the transformation
     */
    public MultimodalDataset transform(String modality, Function<Object, Object> transformer) {
        transformers.put(modality, transformer);
        return this;
    }

    /**
     * Enable an in-memory cache for a modality.
     *
     * @param modality the modality name
     * @param size     the number of entries to keep; the least recently used
     *                 are evicted
     */
    public MultimodalDataset cache(String modality, int size) {
        cacheSizes.put(modality, size);
        caches.put(modality, new ConcurrentHashMap<>());
        return this;
    }

    /**
     * The number of samples in the dataset.
     */
    public long size() {
        return entries.size();
    }

    /**
     * The identifier of the sample at the given index.
     */
    public String id(int index) {
        return entries.get(index).id;
    }

    /**
     * The metadata of the dataset.
     */
    public Map<String, Object> metadata() {
        return Collections.unmodifiableMap(metadata);
    }

    /**
     * The root directory the manifest paths are relative to.
     */
    public Path root() {
        return root;
    }

    /**
     * Get the sample at the given index, loading it if necessary.
     *
     * @param index the sample index
     * @return the sample
     * @throws IOException when a modality file cannot be read
     */
    public MultimodalSample get(int index) throws IOException {
        if (index < 0 || index >= entries.size()) {
            throw new IndexOutOfBoundsException("index " + index + " is outside [0, "
                    + entries.size() + ")");
        }
        if (inMemory != null) return inMemory.get(index);

        Entry entry = entries.get(index);
        MultimodalSample.Builder builder = MultimodalSample.builder();
        if (entry.id != null) builder.meta("id", entry.id);

        for (Map.Entry<String, String> e : entry.files.entrySet()) {
            String modality = e.getKey();
            String relative = e.getValue();
            if (relative == null) continue;

            // A numeric value is an inline scalar, not a file path.
            if (isNumericLiteral(relative)) {
                builder.add(modality, parseScalar(relative));
                continue;
            }

            Loader loader = loaders.get(modality);
            Object payload;
            Map<String, Object> cache = caches.get(modality);
            if (cache != null) {
                payload = cache.get(relative);
            } else {
                payload = null;
            }
            if (payload == null) {
                Path path = resolve(relative);
                if (loader != null) {
                    payload = loader.load(path);
                } else {
                    // Without a loader, read the file as text.
                    payload = Files.readString(path, StandardCharsets.UTF_8);
                }
                Function<Object, Object> transformer = transformers.get(modality);
                if (transformer != null) payload = transformer.apply(payload);
                if (cache != null) {
                    cache.put(relative, payload);
                    evictIfNeeded(modality, cache);
                }
            }
            if (payload instanceof float[]) {
                builder.add(modality, (float[]) payload, null);
            } else if (payload instanceof int[]) {
                builder.add(modality, (int[]) payload, null);
            } else if (payload instanceof String) {
                builder.add(modality, (String) payload);
            } else {
                builder.add(modality, payload);
            }
        }
        return builder.build();
    }

    /**
     * Resolve a manifest path against the dataset root.
     */
    private Path resolve(String relative) {
        Path p = Path.of(relative);
        if (p.isAbsolute()) return p;
        return root != null ? root.resolve(p) : p;
    }

    /**
     * Whether the value is a numeric literal rather than a path.
     */
    private static boolean isNumericLiteral(String s) {
        if (s == null || s.isEmpty()) return false;
        int i = 0;
        if (s.charAt(0) == '-' || s.charAt(0) == '+') i++;
        boolean digits = false;
        boolean dot = false;
        for (; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c >= '0' && c <= '9') { digits = true; continue; }
            if (c == '.' && !dot) { dot = true; continue; }
            return false;
        }
        return digits;
    }

    /**
     * Parse a numeric literal into a number.
     */
    private static Object parseScalar(String s) {
        if (s.indexOf('.') >= 0) {
            try { return Double.parseDouble(s); } catch (NumberFormatException e) { return s; }
        }
        try { return Integer.parseInt(s); } catch (NumberFormatException e) {
            try { return Long.parseLong(s); } catch (NumberFormatException e2) { return s; }
        }
    }

    /**
     * Evict the oldest entries when the cache grows beyond its limit.
     */
    private void evictIfNeeded(String modality, Map<String, Object> cache) {
        int limit = cacheSizes.getOrDefault(modality, Integer.MAX_VALUE);
        if (cache.size() <= limit) return;
        // The ConcurrentHashMap does not keep an insertion order, so the
        // eviction is approximate: the surplus entries are removed at random.
        int toRemove = cache.size() - limit;
        int removed = 0;
        for (String key : new ArrayList<>(cache.keySet())) {
            if (removed >= toRemove) break;
            cache.remove(key);
            removed++;
        }
    }

    /**
     * Get several samples at once.
     *
     * @param indices the sample indices
     * @return the samples
     */
    public List<MultimodalSample> getAll(List<Integer> indices) throws IOException {
        List<MultimodalSample> out = new ArrayList<>(indices.size());
        for (int i : indices) out.add(get(i));
        return out;
    }

    /**
     * The number of samples per modality, computed from the manifest.
     */
    public Map<String, Integer> modalityCounts() {
        Map<String, Integer> counts = new LinkedHashMap<>();
        for (Entry e : entries) {
            for (String m : e.files.keySet()) {
                counts.merge(m, 1, Integer::sum);
            }
        }
        return counts;
    }
}
