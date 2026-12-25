/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.monitor;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A result writer that saves the data from the {@link Monitor} class.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/monitor.py:164-219}
 * （{@code class ResultsWriter}）。</b></p>
 *
 * <p><b>Python 实现要点</b>：</p>
 * <ul>
 *   <li>文件名不以 {@code "monitor.csv"} 结尾时追加该后缀（若传入的是目录则直接放进去）；</li>
 *   <li>路径取 {@code realpath}，缺失目录会自动创建；</li>
 *   <li>{@code override_existing=true} 时以 {@code "w"} 模式覆盖写，并先写一行
 *       {@code #{"t_start": ..., "env_id": ...}} JSON 头，再写 CSV 表头
 *       {@code r,l,t,<extra_keys...>}；</li>
 *   <li>{@code override_existing=false} 时以 {@code "a"} 模式追加，<b>不写表头</b>；</li>
 *   <li>每次 {@code write_row} 后立即 flush。</li>
 * </ul>
 */
public class ResultsWriter implements AutoCloseable {

    /** The header dictionary object of the saved csv。 */
    protected final Map<String, Object> header;

    /** The extra information to log（reset_keywords + info_keywords）。 */
    protected final String[] extraKeys;

    /** The resolved absolute path of the log file。 */
    protected final String filename;

    /** The CSV field names: {@code r, l, t, *extra_keys}。 */
    protected final List<String> fieldNames;

    protected BufferedWriter fileHandler;
    protected boolean headerWritten = false;

    public ResultsWriter() {
        this("", null, new String[0], true);
    }

    public ResultsWriter(String filename) {
        this(filename, null, new String[0], true);
    }

    public ResultsWriter(String filename, Map<String, Object> header) {
        this(filename, header, new String[0], true);
    }

    /**
     * @param filename          the location to save a log file. When it does not end in
     *                         the string {@code "monitor.csv"}, this suffix will be appended
     * @param header            the header dictionary object of the saved csv
     * @param extraKeys         the extra information to log
     * @param overrideExisting  appends to file if {@code filename} exists, otherwise
     *                         override existing files (default)
     */
    public ResultsWriter(String filename, Map<String, Object> header, String[] extraKeys,
                         boolean overrideExisting) {
        this.header = (header == null) ? new LinkedHashMap<>() : new LinkedHashMap<>(header);
        this.extraKeys = (extraKeys == null) ? new String[0] : extraKeys.clone();

        String target = (filename == null) ? "" : filename;
        if (!target.endsWith(Monitor.EXT)) {
            File asDir = new File(target);
            if (asDir.isDirectory()) {
                target = new File(asDir, Monitor.EXT).getPath();
            } else {
                target = target + "." + Monitor.EXT;
            }
        }
        this.filename = new File(target).getAbsolutePath();

        List<String> fields = new ArrayList<>();
        fields.add("r");
        fields.add("l");
        fields.add("t");
        for (String k : this.extraKeys) {
            fields.add(k);
        }
        this.fieldNames = fields;

        try {
            File f = new File(this.filename);
            File parent = f.getParentFile();
            if (parent != null) {
                parent.mkdirs();
            }
            // Append mode when not overriding existing file
            this.fileHandler = new BufferedWriter(
                    new OutputStreamWriter(new FileOutputStream(f, !overrideExisting),
                            StandardCharsets.UTF_8));
            if (overrideExisting) {
                this.fileHandler.write("#" + toJson(this.header) + "\n");
                this.fileHandler.write(String.join(",", fieldNames));
                this.fileHandler.write("\n");
                this.headerWritten = true;
            }
            this.fileHandler.flush();
        } catch (IOException e) {
            throw new RuntimeException("ResultsWriter: cannot open " + this.filename, e);
        }
    }

    /**
     * Write row of monitor data to csv log file.
     *
     * <p><b>对应 Python：{@code common/monitor.py:201-210}。</b></p>
     *
     * @param epinfo the information on episodic return, length, and time
     */
    public void writeRow(Map<String, Object> epinfo) {
        if (fileHandler == null || epinfo == null) {
            return;
        }
        try {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < fieldNames.size(); i++) {
                if (i > 0) {
                    sb.append(',');
                }
                String key = fieldNames.get(i);
                Object v = epinfo.get(key);
                sb.append(formatValue(v));
            }
            sb.append('\n');
            fileHandler.write(sb.toString());
            fileHandler.flush();
        } catch (IOException e) {
            throw new RuntimeException("ResultsWriter: write error on " + filename, e);
        }
    }

    /**
     * Close the file handler.
     */
    @Override
    public void close() {
        if (fileHandler != null) {
            try {
                fileHandler.close();
            } catch (IOException ignored) {
            }
            fileHandler = null;
        }
    }

    public String getFilename() { return filename; }
    public Map<String, Object> getHeader() { return header; }
    public List<String> getFieldNames() { return fieldNames; }
    public boolean isHeaderWritten() { return headerWritten; }

    // ── helpers ──────────────────────────────────────────────

    private static String formatValue(Object v) {
        if (v == null) {
            return "";
        }
        if (v instanceof Number) {
            double d = ((Number) v).doubleValue();
            if (v instanceof Integer || v instanceof Long) {
                return Long.toString((long) d);
            }
            if (d == Math.rint(d) && !Double.isInfinite(d)) {
                return Long.toString((long) d);
            }
            return String.format(java.util.Locale.ROOT, "%.6f", d);
        }
        String s = String.valueOf(v);
        if (s.contains(",")) {
            return "\"" + s.replace("\"", "\"\"") + "\"";
        }
        return s;
    }

    /**
     * Minimal JSON serializer for the monitor header (string / number / boolean / null).
     *
     * @param map the map to serialize
     * @return the JSON text
     */
    public static String toJson(Map<String, Object> map) {
        if (map == null || map.isEmpty()) {
            return "{}";
        }
        StringBuilder sb = new StringBuilder("{");
        boolean first = true;
        for (Map.Entry<String, Object> e : map.entrySet()) {
            if (!first) {
                sb.append(", ");
            }
            first = false;
            sb.append('"').append(escapeJson(e.getKey())).append("\": ");
            Object v = e.getValue();
            if (v == null) {
                sb.append("null");
            } else if (v instanceof Number || v instanceof Boolean) {
                sb.append(v);
            } else {
                sb.append('"').append(escapeJson(String.valueOf(v))).append('"');
            }
        }
        sb.append('}');
        return sb.toString();
    }

    private static String escapeJson(String s) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"':  sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n");  break;
                case '\r': sb.append("\\r");  break;
                case '\t': sb.append("\\t");  break;
                default:   sb.append(c);
            }
        }
        return sb.toString();
    }
}
