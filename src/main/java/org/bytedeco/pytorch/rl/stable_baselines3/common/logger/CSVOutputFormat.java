/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.RandomAccessFile;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Log to a file, in a CSV format.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:325-389}
 * （{@code class CSVOutputFormat(KVWriter)}）。</b></p>
 *
 * <p>关键语义：</p>
 * <ul>
 *   <li>表头会随着新 key 出现而<b>回填</b>：Python 用
 *       {@code file.seek(0) / readlines() / seek(0)} 重写整个文件，
 *       在已有的每一行后面补上若干个分隔符，使列数对齐。</li>
 *   <li>字符串值用 {@code quotechar} 包裹，且内部的 quotechar 会被双写转义。</li>
 *   <li>{@code Video} / {@code Figure} / {@code Image} / {@code HParam} 抛
 *       {@link FormatUnsupportedError}。</li>
 * </ul>
 *
 * <p>Java 侧用 {@link RandomAccessFile} + 内存镜像实现同等的回填语义。</p>
 */
public class CSVOutputFormat implements KVWriter {

    /** the file to write the log to。 */
    private final RandomAccessFile raf;

    /** the writer used for appending。 */
    private final Writer writer;

    /** the ordered list of keys (CSV header)。 */
    private final List<String> keys = new ArrayList<>();

    /** the separator between fields。 */
    public final String separator = ",";

    /** the character used to quote strings。 */
    public final String quotechar = "\"";

    /** 已有行的镜像内容，用于新增 key 时回填列。 */
    private final List<String> existingLines = new ArrayList<>();

    public CSVOutputFormat(String filename) {
        try {
            Path p = Paths.get(filename);
            Path parent = p.getParent();
            if (parent != null) {
                Files.createDirectories(parent);
            }
            this.raf = new RandomAccessFile(p.toFile(), "rw");
            this.raf.setLength(0);
            this.writer = new OutputStreamWriter(new FileOutputStream(p.toFile(), true), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new IllegalArgumentException("Cannot open CSV log file: " + filename, e);
        }
    }

    @Override
    public void write(Map<String, Object> keyValues, Map<String, String[]> keyExcluded, long step) {
        // Add our current row to the history
        Map<String, Object> filtered = LoggerUtils.filterExcludedKeys(keyValues, keyExcluded, "csv");

        // Python: extra_keys = key_values.keys() - self.keys  (set difference, order not guaranteed)
        Set<String> extraKeys = new LinkedHashSet<>(filtered.keySet());
        extraKeys.removeAll(keys);

        if (!extraKeys.isEmpty()) {
            keys.addAll(extraKeys);
            // Rewrite the whole file: new header + previous rows padded with extra separators.
            List<String> lines = new ArrayList<>();
            StringBuilder header = new StringBuilder();
            for (int i = 0; i < keys.size(); i++) {
                if (i > 0) {
                    header.append(separator);
                }
                header.append(keys.get(i));
            }
            lines.add(header.toString());
            for (String old : existingLines) {
                lines.add(old + separator.repeat(extraKeys.size()));
            }
            rewriteFile(lines);
        }

        StringBuilder row = new StringBuilder();
        for (int i = 0; i < keys.size(); i++) {
            if (i > 0) {
                row.append(separator);
            }
            String key = keys.get(i);
            Object value = filtered.get(key);

            if (value instanceof Video) {
                throw new FormatUnsupportedError(Arrays.asList("csv"), "video");
            } else if (value instanceof Figure) {
                throw new FormatUnsupportedError(Arrays.asList("csv"), "figure");
            } else if (value instanceof Image) {
                throw new FormatUnsupportedError(Arrays.asList("csv"), "image");
            } else if (value instanceof HParam) {
                throw new FormatUnsupportedError(Arrays.asList("csv"), "hparam");
            } else if (value instanceof String) {
                // escape quotechars by prepending them with another quotechar
                String s = ((String) value).replace(quotechar, quotechar + quotechar);
                // additionally wrap text with quotechars so that any delimiters are ignored by csv readers
                row.append(quotechar).append(s).append(quotechar);
            } else if (value != null) {
                row.append(value);
            }
        }
        row.append('\n');
        try {
            writer.write(row.toString());
            writer.flush();
            existingLines.add(row.toString().replace("\n", ""));
        } catch (IOException e) {
            throw new IllegalStateException("Failed to write CSV log", e);
        }
    }

    @Override
    public void close() {
        try {
            writer.flush();
            writer.close();
            raf.close();
        } catch (IOException ignored) {
            // best effort
        }
    }

    /** @return an unmodifiable view of the current CSV header */
    public List<String> getKeys() {
        return java.util.Collections.unmodifiableList(keys);
    }

    // ── internals ─────────────────────────────────────────────

    private void rewriteFile(List<String> lines) {
        try {
            writer.flush();
            raf.setLength(0);
            raf.seek(0);
            String content = String.join("\n", lines);
            if (!content.isEmpty()) {
                content = content + "\n";
            }
            raf.write(content.getBytes(StandardCharsets.UTF_8));
            raf.getFD().sync();
            existingLines.clear();
            for (int i = 1; i < lines.size(); i++) {
                existingLines.add(lines.get(i));
            }
        } catch (IOException e) {
            throw new IllegalStateException("Failed to rewrite CSV log", e);
        }
    }
}
