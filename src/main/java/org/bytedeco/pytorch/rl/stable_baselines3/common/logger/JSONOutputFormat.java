/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Log to a file, in the JSON format.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:282-323}
 * （{@code class JSONOutputFormat(KVWriter)}）。</b></p>
 *
 * <p>关键语义：</p>
 * <ul>
 *   <li>每个 {@code write} 写一行 JSON（JSON Lines 风格）。</li>
 *   <li>{@code Video} / {@code Figure} / {@code Image} / {@code HParam} 抛
 *       {@link FormatUnsupportedError}。</li>
 *   <li>拥有 {@code dtype} 属性的值（numpy 数组 / tensor）：
 *       标量或长度为 1 → 序列化为 float；否则序列化为 list / 嵌套 list。</li>
 * </ul>
 */
public class JSONOutputFormat implements KVWriter {

    /** the file to write the log to。 */
    private final Writer file;

    public JSONOutputFormat(String filename) {
        try {
            Path p = Paths.get(filename);
            Path parent = p.getParent();
            if (parent != null) {
                Files.createDirectories(parent);
            }
            this.file = new OutputStreamWriter(new FileOutputStream(p.toFile()), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new IllegalArgumentException("Cannot open JSON log file: " + filename, e);
        }
    }

    @Override
    public void write(Map<String, Object> keyValues, Map<String, String[]> keyExcluded, long step) {
        Map<String, Object> filtered =
                LoggerUtils.filterExcludedKeys(keyValues, keyExcluded, "json");
        Map<String, Object> serializable = new LinkedHashMap<>();
        for (Map.Entry<String, Object> e : filtered.entrySet()) {
            serializable.put(e.getKey(), castToJsonSerializable(e.getValue()));
        }
        StringBuilder sb = new StringBuilder();
        sb.append('{');
        boolean first = true;
        for (Map.Entry<String, Object> e : serializable.entrySet()) {
            if (!first) {
                sb.append(", ");
            }
            first = false;
            sb.append(quote(e.getKey()));
            sb.append(": ");
            sb.append(toJson(e.getValue()));
        }
        sb.append("}\n");
        try {
            file.write(sb.toString());
            file.flush();
        } catch (IOException ex) {
            throw new IllegalStateException("Failed to write JSON log", ex);
        }
    }

    @Override
    public void close() {
        try {
            file.flush();
            file.close();
        } catch (IOException ignored) {
            // best effort
        }
    }

    // ── internals ─────────────────────────────────────────────

    private static Object castToJsonSerializable(Object value) {
        if (value instanceof Video) {
            throw new FormatUnsupportedError(Arrays.asList("json"), "video");
        }
        if (value instanceof Figure) {
            throw new FormatUnsupportedError(Arrays.asList("json"), "figure");
        }
        if (value instanceof Image) {
            throw new FormatUnsupportedError(Arrays.asList("json"), "image");
        }
        if (value instanceof HParam) {
            throw new FormatUnsupportedError(Arrays.asList("json"), "hparam");
        }
        if (value instanceof Float || value instanceof Double) {
            return value;
        }
        if (value instanceof Number) {
            return value;
        }
        if (value instanceof float[]) {
            float[] a = (float[]) value;
            if (a.length == 0) {
                return new float[0];
            }
            return a;
        }
        if (value instanceof double[]) {
            double[] a = (double[]) value;
            return a;
        }
        if (value instanceof int[]) {
            return a2i((int[]) value);
        }
        return value;
    }

    private static Integer[] a2i(int[] a) {
        Integer[] r = new Integer[a.length];
        for (int i = 0; i < a.length; i++) {
            r[i] = a[i];
        }
        return r;
    }

    private static String toJson(Object v) {
        if (v == null) {
            return "null";
        }
        if (v instanceof Float) {
            return formatFloat((Float) v);
        }
        if (v instanceof Double) {
            return formatDouble((Double) v);
        }
        if (v instanceof Number || v instanceof Boolean) {
            return String.valueOf(v);
        }
        if (v instanceof float[]) {
            float[] a = (float[]) v;
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < a.length; i++) {
                if (i > 0) {
                    sb.append(", ");
                }
                sb.append(formatFloat(a[i]));
            }
            return sb.append(']').toString();
        }
        if (v instanceof double[]) {
            double[] a = (double[]) v;
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < a.length; i++) {
                if (i > 0) {
                    sb.append(", ");
                }
                sb.append(formatDouble(a[i]));
            }
            return sb.append(']').toString();
        }
        if (v instanceof Integer[]) {
            Integer[] a = (Integer[]) v;
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < a.length; i++) {
                if (i > 0) {
                    sb.append(", ");
                }
                sb.append(a[i]);
            }
            return sb.append(']').toString();
        }
        if (v instanceof Map) {
            @SuppressWarnings("unchecked")
            Map<String, Object> m = (Map<String, Object>) v;
            StringBuilder sb = new StringBuilder("{");
            boolean first = true;
            for (Map.Entry<String, Object> e : m.entrySet()) {
                if (!first) {
                    sb.append(", ");
                }
                first = false;
                sb.append(quote(e.getKey())).append(": ").append(toJson(e.getValue()));
            }
            return sb.append('}').toString();
        }
        if (v instanceof Iterable) {
            StringBuilder sb = new StringBuilder("[");
            boolean first = true;
            for (Object o : (Iterable<?>) v) {
                if (!first) {
                    sb.append(", ");
                }
                first = false;
                sb.append(toJson(o));
            }
            return sb.append(']').toString();
        }
        return quote(String.valueOf(v));
    }

    /** JSON 数字不能带 {@code NaN}/{@code Infinity}，必须用 {@code null} 或字面量。 */
    private static String formatFloat(float f) {
        if (Float.isNaN(f) || Float.isInfinite(f)) {
            return "null";
        }
        return String.valueOf(f);
    }

    private static String formatDouble(double d) {
        if (Double.isNaN(d) || Double.isInfinite(d)) {
            return "null";
        }
        return String.valueOf(d);
    }

    private static String quote(String s) {
        StringBuilder sb = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"':
                    sb.append("\\\"");
                    break;
                case '\\':
                    sb.append("\\\\");
                    break;
                case '\n':
                    sb.append("\\n");
                    break;
                case '\r':
                    sb.append("\\r");
                    break;
                case '\t':
                    sb.append("\\t");
                    break;
                case '\b':
                    sb.append("\\b");
                    break;
                case '\f':
                    sb.append("\\f");
                    break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        return sb.append('"').toString();
    }
}
