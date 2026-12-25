/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.monitor;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Loader for {@code Monitor} CSV logs.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/monitor.py:222-284}
 * （{@code get_monitor_files} 与 {@code load_results}）。</b></p>
 *
 * <p>Python 用 pandas 读取并按 {@code t} 排序后返回一个 DataFrame。
 * Java 不引入 pandas 依赖，等价地返回一组按 {@code t} 排序的 {@link Row}。</p>
 *
 * <p><b>Python 语义要点</b>：</p>
 * <ul>
 *   <li>文件首行必须是 {@code #} 开头的 JSON header；</li>
 *   <li>每行的 {@code t} 加上 header 的 {@code t_start}；</li>
 *   <li>所有文件合并后按 {@code t} 排序，最后统一减去最小的 {@code t_start}。</li>
 * </ul>
 */
public final class MonitorResults {

    private MonitorResults() {
    }

    /**
     * One row of a monitor CSV file.
     */
    public static class Row {
        /** The episode return ({@code r})。 */
        public final double reward;
        /** The episode length ({@code l})。 */
        public final int length;
        /** The (rebased) wall-clock time ({@code t})。 */
        public final double time;
        /** Any extra columns。 */
        public final Map<String, String> extra;

        public Row(double reward, int length, double time, Map<String, String> extra) {
            this.reward = reward;
            this.length = length;
            this.time = time;
            this.extra = extra;
        }

        @Override
        public String toString() {
            return "Row{r=" + reward + ", l=" + length + ", t=" + time + ", extra=" + extra + '}';
        }
    }

    /**
     * Get all the monitor files in the given path.
     *
     * <p><b>对应 Python：{@code common/monitor.py:222-229}。</b></p>
     *
     * @param path the logging folder
     * @return the log files
     */
    public static List<File> getMonitorFiles(String path) {
        List<File> out = new ArrayList<>();
        File dir = new File(path);
        if (!dir.isDirectory()) {
            return out;
        }
        File[] files = dir.listFiles();
        if (files == null) {
            return out;
        }
        Arrays.sort(files, Comparator.comparing(File::getName));
        for (File f : files) {
            if (f.isFile() && f.getName().endsWith(Monitor.EXT)) {
                out.add(f);
            }
        }
        return out;
    }

    /**
     * Load all Monitor logs from a given directory path matching {@code *monitor.csv}.
     *
     * <p><b>对应 Python：{@code common/monitor.py:232-284}。</b></p>
     *
     * @param path the directory path containing the log file(s)
     * @return the logged data, sorted by {@code t}
     * @throws LoadMonitorResultsError when no monitor file is found
     */
    public static List<Row> loadResults(String path) {
        List<File> monitorFiles = getMonitorFiles(path);
        if (monitorFiles.isEmpty()) {
            throw new LoadMonitorResultsError(
                    "No monitor files of the form *" + Monitor.EXT + " found in " + path);
        }
        List<Row> rows = new ArrayList<>();
        double minTStart = Double.POSITIVE_INFINITY;
        List<Double> tStarts = new ArrayList<>();
        for (File f : monitorFiles) {
            List<String> lines = readLines(f);
            if (lines.isEmpty()) {
                continue;
            }
            String firstLine = lines.get(0);
            if (firstLine.isEmpty() || firstLine.charAt(0) != '#') {
                throw new LoadMonitorResultsError(
                        "Malformed monitor file (missing '#' header): " + f.getAbsolutePath());
            }
            Map<String, Object> header = parseJson(firstLine.substring(1));
            double tStart = header.get("t_start") instanceof Number
                    ? ((Number) header.get("t_start")).doubleValue() : 0.0;
            tStarts.add(tStart);
            minTStart = Math.min(minTStart, tStart);

            String[] columns = null;
            for (int i = 1; i < lines.size(); i++) {
                String line = lines.get(i);
                if (line == null || line.trim().isEmpty()) {
                    continue;
                }
                String[] cells = splitCsv(line);
                if (columns == null) {
                    columns = cells;
                    continue;
                }
                if (cells.length < 3) {
                    continue;
                }
                Map<String, String> extra = new LinkedHashMap<>();
                for (int c = 3; c < cells.length && c < columns.length; c++) {
                    extra.put(columns[c], cells[c]);
                }
                rows.add(new Row(
                        parseDouble(cells[0]),
                        (int) parseDouble(cells[1]),
                        parseDouble(cells[2]) + tStart,
                        extra));
            }
        }

        // data_frame["t"] -= min(header["t_start"] for header in headers)
        double base = tStarts.isEmpty() ? 0.0 : minTStart;
        List<Row> rebased = new ArrayList<>(rows.size());
        for (Row r : rows) {
            rebased.add(new Row(r.reward, r.length, r.time - base, r.extra));
        }
        // data_frame = data_frame.sort_values("t")
        rebased.sort(Comparator.comparingDouble(r -> r.time));
        return rebased;
    }

    // ── helpers ──────────────────────────────────────────────

    private static List<String> readLines(File f) {
        try {
            return Files.readAllLines(f.toPath(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            return new ArrayList<>();
        }
    }

    private static double parseDouble(String s) {
        try {
            return Double.parseDouble(s.trim());
        } catch (Throwable t) {
            return 0.0;
        }
    }

    private static String[] splitCsv(String line) {
        List<String> cells = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        boolean inQuotes = false;
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (inQuotes) {
                if (c == '"') {
                    if (i + 1 < line.length() && line.charAt(i + 1) == '"') {
                        cur.append('"');
                        i++;
                    } else {
                        inQuotes = false;
                    }
                } else {
                    cur.append(c);
                }
            } else if (c == '"') {
                inQuotes = true;
            } else if (c == ',') {
                cells.add(cur.toString());
                cur.setLength(0);
            } else {
                cur.append(c);
            }
        }
        cells.add(cur.toString());
        return cells.toArray(new String[0]);
    }

    /**
     * Minimal JSON object parser for the monitor header.
     *
     * @param json the JSON text
     * @return the parsed map
     */
    public static Map<String, Object> parseJson(String json) {
        Map<String, Object> out = new LinkedHashMap<>();
        String s = (json == null) ? "" : json.trim();
        if (s.startsWith("{")) {
            s = s.substring(1);
        }
        if (s.endsWith("}")) {
            s = s.substring(0, s.length() - 1);
        }
        int i = 0;
        while (i < s.length()) {
            int colon = s.indexOf(':', i);
            if (colon < 0) {
                break;
            }
            String key = s.substring(i, colon).trim();
            if (key.startsWith("\"")) {
                int end = key.lastIndexOf('"');
                key = key.substring(1, end);
            }
            int comma = s.indexOf(',', colon);
            String value = (comma < 0) ? s.substring(colon + 1) : s.substring(colon + 1, comma);
            value = value.trim();
            Object v;
            if (value.equals("null")) {
                v = null;
            } else if (value.startsWith("\"")) {
                v = value.substring(1, Math.max(1, value.length() - 1));
            } else if (value.equals("true") || value.equals("false")) {
                v = Boolean.parseBoolean(value);
            } else {
                try {
                    v = Double.parseDouble(value);
                } catch (Throwable t) {
                    v = value;
                }
            }
            out.put(key, v);
            if (comma < 0) {
                break;
            }
            i = comma + 1;
        }
        return out;
    }
}
