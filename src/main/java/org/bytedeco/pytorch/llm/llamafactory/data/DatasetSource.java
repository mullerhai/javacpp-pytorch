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

import org.bytedeco.pytorch.llm.llamafactory.data.DatasetInfoRegistry;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Loads the training rows a configuration asks for.
 *
 * <h2>★ The multi-dataset contract</h2>
 * <p>Upstream's {@code dataset} argument is a comma-separated list, and the
 * rows of the named datasets are concatenated (or interleaved, depending on
 * {@code mix_strategy}). This class implements that contract exactly:</p>
 *
 * <pre>{@code
 *   dataset: invoice_sft,ocr_sft
 * }</pre>
 *
 * <p>loads both datasets, in the declared order, and concatenates their
 * rows.</p>
 *
 * <h2>★ The multimodal integrity check</h2>
 * <p>Upstream validates the {@code <image>} placeholders against the image
 * list at start-up. This class does the same, and it is the check that
 * catches the single most common multimodal failure: a row whose
 * {@code <image>} count does not match its {@code images} length. The
 * check happens <b>before</b> the model is loaded, so a broken dataset
 * costs seconds instead of the time it takes to load a 3B checkpoint.</p>
 */
public final class DatasetSource {

    private DatasetSource() {}

    /**
     * Loads the rows of the named datasets.
     *
     * @param datasetDir the directory holding {@code dataset_info.json}
     * @param dataset    the comma-separated dataset names
     * @return the concatenated rows
     * @throws IOException when the manifest or a data file is missing
     */
    public static List<Map<String, Object>> load(String datasetDir, String dataset)
            throws IOException {
        List<Map<String, Object>> out = new ArrayList<>();
        if (dataset == null || dataset.isBlank()) {
            throw new IOException("No dataset configured (set 'dataset' in the config).");
        }
        Path dir = Path.of(datasetDir == null || datasetDir.isBlank()
                ? "data" : datasetDir);

        DatasetInfoRegistry.Registry registry = DatasetInfoRegistry.load(dir);
        for (String name : dataset.split(",")) {
            String n = name.trim();
            if (n.isEmpty()) continue;
            DatasetInfoRegistry.Entry entry = registry.get(n);
            List<Map<String, Object>> rows = DatasetInfoRegistry.readRows(registry, entry);
            // The multimodal check runs per dataset, so the error message
            // names the dataset that is broken.
            validateMultimodal(entry, rows);
            out.addAll(rows);
        }
        if (out.isEmpty()) {
            throw new IOException("The datasets named in '" + dataset
                    + "' produced no rows.");
        }
        return out;
    }

    /**
     * Loads the evaluation rows of the named datasets.
     *
     * @param datasetDir the directory holding {@code dataset_info.json}
     * @param dataset    the comma-separated dataset names
     * @return the concatenated rows
     */
    public static List<Map<String, Object>> loadEval(String datasetDir, String dataset)
            throws IOException {
        if (dataset == null || dataset.isBlank()) {
            return List.of();
        }
        return load(datasetDir, dataset);
    }

    /**
     * Validates the image placeholders of a multimodal dataset.
     *
     * <p>The rule is the upstream rule: <b>the number of {@code <image>}
     * tags must equal the number of images</b>. A row that violates it
     * cannot be encoded — the visual-feature count and the placeholder
     * count would disagree, and the model would silently misalign every
     * token after the image.</p>
     *
     * @param entry the dataset declaration
     * @param rows  the rows
     * @throws IOException when a row violates the contract
     */
    public static void validateMultimodal(DatasetInfoRegistry.Entry entry,
                                          List<Map<String, Object>> rows)
            throws IOException {
        String imageColumn = entry.imageColumn();
        if (imageColumn == null) {
            return;
        }
        int bad = 0;
        String firstBad = null;
        for (int i = 0; i < rows.size(); i++) {
            Map<String, Object> row = rows.get(i);
            int tags = DatasetInfoRegistry.countImageTags(messagesOf(row));
            int images = countImages(row.get(imageColumn));
            if (tags != images) {
                bad++;
                if (firstBad == null) {
                    firstBad = "row " + i + " has " + tags + " <image> tag(s) but "
                            + images + " image(s)";
                }
            }
        }
        if (bad > 0) {
            throw new IOException("Dataset '" + entry.name() + "' has " + bad
                    + " malformed row(s): " + firstBad
                    + ". The number of <image> tags must equal the number of images.");
        }
    }

    /**
     * The messages of a row, whatever the column is named.
     */
    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> messagesOf(Map<String, Object> row) {
        Object raw = row.get("messages");
        if (raw == null) raw = row.get("conversations");
        if (!(raw instanceof List<?> list)) return List.of();
        List<Map<String, Object>> out = new ArrayList<>(list.size());
        for (Object o : list) {
            if (o instanceof Map<?, ?> m) {
                out.add((Map<String, Object>) m);
            }
        }
        return out;
    }

    /**
     * The number of images in a cell.
     *
     * <p>The cell may be a single path (a string) or a list of paths.</p>
     */
    private static int countImages(Object cell) {
        if (cell == null) return 0;
        if (cell instanceof String s) return s.isBlank() ? 0 : 1;
        if (cell instanceof List<?> l) {
            int n = 0;
            for (Object o : l) {
                if (o != null && !String.valueOf(o).isBlank()) n++;
            }
            return n;
        }
        return 0;
    }

    /**
     * The dataset names declared in the manifest.
     *
     * @param datasetDir the directory holding {@code dataset_info.json}
     * @return the declared names
     */
    public static Set<String> available(String datasetDir) throws IOException {
        Path dir = Path.of(datasetDir == null || datasetDir.isBlank() ? "data" : datasetDir);
        if (!Files.isRegularFile(dir.resolve("dataset_info.json"))) {
            return new LinkedHashSet<>();
        }
        return new LinkedHashSet<>(
                DatasetInfoRegistry.load(dir).names());
    }

    /**
     * A summary of the loaded rows, used by the CLI's log line.
     *
     * @param rows the rows
     * @return a map with the row count and the multimodal row count
     */
    public static Map<String, Object> summarize(List<Map<String, Object>> rows) {
        int multimodal = 0;
        for (Map<String, Object> r : rows) {
            if (r.containsKey("images") || r.containsKey("image")) multimodal++;
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("rows", rows.size());
        out.put("multimodal_rows", multimodal);
        return out;
    }
}
