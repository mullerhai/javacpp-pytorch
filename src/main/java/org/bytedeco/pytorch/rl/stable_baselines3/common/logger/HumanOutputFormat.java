/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A human-readable output format producing ASCII tables of key-value pairs.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:150-263}
 * （{@code class HumanOutputFormat(KVWriter, SeqWriter)}）。</b></p>
 *
 * <p>关键语义：</p>
 * <ul>
 *   <li>{@code max_length} 默认 36，最大输出宽度 = {@code 2*max_length + 7}。</li>
 *   <li>key 中的第一个 {@code "/"} 之前部分被视为 <b>tag</b>，tag 会被剥离并缩进 3 空格。</li>
 *   <li>值类型为 {@code float} 时用 {@code %-8.3g} 对齐；其余用 {@code str(value)}。</li>
 *   <li>当 key 被截断后与已有 key 冲突时抛 {@link IllegalArgumentException}。</li>
 *   <li>{@link Video} / {@link Figure} / {@link Image} / {@link HParam} 会抛
 *       {@link FormatUnsupportedError}。</li>
 * </ul>
 */
public class HumanOutputFormat implements KVWriter, SeqWriter {

    /** the maximum length of keys and values to write to output。 */
    public final int maxLength;

    /** the target writer。 */
    private final Writer file;

    /** whether we own (and therefore close) {@link #file}。 */
    private final boolean ownFile;

    /**
     * @param filenameOrFile the file to write the log to
     * @param maxLength      the maximum length of keys and values to write to output
     */
    public HumanOutputFormat(String filenameOrFile) {
        this(filenameOrFile, 36);
    }

    /**
     * @param filenameOrFile the file to write the log to
     * @param maxLength      the maximum length of keys and values to write to output
     */
    public HumanOutputFormat(String filenameOrFile, int maxLength) {
        this.maxLength = maxLength;
        try {
            Path p = Paths.get(filenameOrFile);
            Path parent = p.getParent();
            if (parent != null) {
                Files.createDirectories(parent);
            }
            this.file = new OutputStreamWriter(new FileOutputStream(p.toFile()), StandardCharsets.UTF_8);
            this.ownFile = true;
        } catch (IOException e) {
            throw new IllegalArgumentException("Expected file or str, got " + filenameOrFile, e);
        }
    }

    /**
     * @param file      the writer to write the log to
     * @param maxLength the maximum length of keys and values to write to output
     */
    public HumanOutputFormat(Writer file, int maxLength) {
        this.maxLength = maxLength;
        this.file = file;
        this.ownFile = false;
    }

    @Override
    public void write(Map<String, Object> keyValues, Map<String, String[]> keyExcluded, long step) {
        // Create strings for printing
        // Python 用 (tag, truncated_key) 元组作为 key，这里用 Row 保持同样的分组语义，
        // 否则宽度计算（Python 用 len(x[1])，即截断后的 key 长度）会与上游不一致。
        java.util.LinkedHashMap<Row, String> key2str = new java.util.LinkedHashMap<>();
        String tag = "";

        List<String> sortedKeys = new ArrayList<>(keyValues == null ? java.util.Collections.emptySet() : keyValues.keySet());
        java.util.Collections.sort(sortedKeys);
        List<String> exclKeys = new ArrayList<>(keyExcluded == null ? java.util.Collections.emptySet() : keyExcluded.keySet());
        java.util.Collections.sort(exclKeys);

        // Python: zip(sorted(key_values.items()), sorted(key_excluded.items()), strict=True)
        if (sortedKeys.size() != exclKeys.size()) {
            throw new IllegalArgumentException(
                    "key_values and key_excluded must have the same number of entries (got "
                            + sortedKeys.size() + " vs " + exclKeys.size() + ").");
        }
        for (int i = 0; i < sortedKeys.size(); i++) {
            String key = sortedKeys.get(i);
            Object value = keyValues.get(key);
            String[] excluded = keyExcluded.get(exclKeys.get(i));

            if (excluded != null && (contains(excluded, "stdout") || contains(excluded, "log"))) {
                continue;
            }

            String valueStr;
            if (value instanceof Video) {
                throw new FormatUnsupportedError(Arrays.asList("stdout", "log"), "video");
            } else if (value instanceof Figure) {
                throw new FormatUnsupportedError(Arrays.asList("stdout", "log"), "figure");
            } else if (value instanceof Image) {
                throw new FormatUnsupportedError(Arrays.asList("stdout", "log"), "image");
            } else if (value instanceof HParam) {
                throw new FormatUnsupportedError(Arrays.asList("stdout", "log"), "hparam");
            } else if (value instanceof Float) {
                // Align left
                valueStr = String.format("%-8.3g", (Float) value);
            } else if (value instanceof Double) {
                valueStr = String.format("%-8.3g", (Double) value);
            } else {
                valueStr = String.valueOf(value);
            }

            int slash = key.indexOf('/');
            if (slash > 0) { // Find tag and add it to the dict
                tag = key.substring(0, slash + 1);
                key2str.put(new Row(tag, truncate(tag)), "");
            }
            // Remove tag from key and indent the key
            if (tag.length() > 0 && key.contains(tag)) {
                key = "   " + key.substring(tag.length());
            }

            String truncatedKey = truncate(key);
            Row lookup = new Row(tag, truncatedKey);
            if (key2str.containsKey(lookup)) {
                throw new IllegalArgumentException(
                        "Key '" + key + "' truncated to '" + truncatedKey + "' that already exists. "
                                + "Consider increasing `max_length`.");
            }
            key2str.put(lookup, truncate(valueStr));
        }

        // Find max widths
        if (key2str.isEmpty()) {
            return;
        }
        int keyWidth = 0;
        int valWidth = 0;
        for (Map.Entry<Row, String> e : key2str.entrySet()) {
            keyWidth = Math.max(keyWidth, e.getKey().truncatedKey.length());
            valWidth = Math.max(valWidth, e.getValue().length());
        }

        // Write out the data
        String dashes = repeat('-', keyWidth + valWidth + 7);
        List<String> lines = new ArrayList<>();
        lines.add(dashes);
        for (Map.Entry<Row, String> e : key2str.entrySet()) {
            String key = e.getKey().truncatedKey;
            String value = e.getValue();
            String keySpace = repeat(' ', keyWidth - key.length());
            String valSpace = repeat(' ', valWidth - value.length());
            lines.add("| " + key + keySpace + " | " + value + valSpace + " |");
        }
        lines.add(dashes);

        writeRaw(String.join("\n", lines) + "\n");
    }

    /** 对应 Python 的 {@code (tag, truncated_key)} 元组键。 */
    private static final class Row {
        final String tag;
        final String truncatedKey;

        Row(String tag, String truncatedKey) {
            this.tag = tag;
            this.truncatedKey = truncatedKey;
        }

        @Override
        public boolean equals(Object o) {
            if (this == o) {
                return true;
            }
            if (!(o instanceof Row)) {
                return false;
            }
            Row r = (Row) o;
            return java.util.Objects.equals(tag, r.tag) && java.util.Objects.equals(truncatedKey, r.truncatedKey);
        }

        @Override
        public int hashCode() {
            return java.util.Objects.hash(tag, truncatedKey);
        }
    }

    @Override
    public void writeSequence(List<String> sequence) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < sequence.size(); i++) {
            sb.append(sequence.get(i));
            if (i < sequence.size() - 1) { // add space unless this is the last one
                sb.append(' ');
            }
        }
        sb.append('\n');
        writeRaw(sb.toString());
    }

    @Override
    public void close() {
        try {
            file.flush();
        } catch (IOException ignored) {
            // best effort
        }
        if (ownFile) {
            try {
                file.close();
            } catch (IOException ignored) {
                // best effort
            }
        }
    }

    // ── internals ─────────────────────────────────────────────

    private void writeRaw(String s) {
        try {
            file.write(s);
            file.flush();
        } catch (IOException e) {
            throw new IllegalStateException("Failed to write log output", e);
        }
    }

    private String truncate(String string) {
        if (string.length() > maxLength) {
            return string.substring(0, maxLength - 3) + "...";
        }
        return string;
    }

    /**
     * Truncate a string to {@link #maxLength} characters.
     *
     * <p><b>对应 Python：{@code HumanOutputFormat._truncate}
     * （{@code common/logger.py:244-248}）。</b></p>
     *
     * <pre>{@code
     * def _truncate(self, string: str) -> str:
     *     if len(string) > self.max_length:
     *         string = string[: self.max_length - 3] + "..."
     *     return string
     * }</pre>
     *
     * @param string the string to truncate
     * @return the truncated string
     */
    public String truncateString(String string) {
        return truncate(string);
    }

    private static boolean contains(String[] arr, String v) {
        if (arr == null) {
            return false;
        }
        for (String s : arr) {
            if (v.equals(s)) {
                return true;
            }
        }
        return false;
    }

    private static String repeat(char c, int n) {
        StringBuilder sb = new StringBuilder(Math.max(0, n));
        for (int i = 0; i < n; i++) {
            sb.append(c);
        }
        return sb.toString();
    }

    /** Convenience: build a {@link PrintWriter}-free stdout format. */
    public static HumanOutputFormat stdout(int maxLength) {
        return new HumanOutputFormat(
                new OutputStreamWriter(new java.io.FileOutputStream(java.io.FileDescriptor.out), StandardCharsets.UTF_8),
                maxLength);
    }
}
