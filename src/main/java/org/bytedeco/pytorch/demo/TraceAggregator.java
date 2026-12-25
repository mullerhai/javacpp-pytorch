/*
 * Chrome trace (Kineto) 解析器：按算子名聚合 GPU 耗时。
 *
 * <p><b>为什么要自己解析</b>：Chrome trace 是 JSON，结构是：</p>
 * <pre>
 *   {
 *     "traceEvents": [
 *       {"ph":"X","name":"aten::mm","ts":123456,"dur":789,"cat":"kernel","args":{...}},
 *       ...
 *     ]
 *   }
 * </pre>
 *
 * <p>{@code ph:"X"} 是完整事件（complete event），带 {@code ts}（开始，µs）
 * 和 {@code dur}（耗时，µs）。我们要按 {@code name} 聚合 {@code dur}。</p>
 *
 * <p>只统计 {@code cat} 含 kernel / gpu 的事件 —— CPU 侧的 aten::xxx
 * 是「发起调用」，不是真实耗时。</p>
 */
package org.bytedeco.pytorch.demo;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class TraceAggregator {

    private TraceAggregator() {}

    /** 聚合结果：算子名 → 总耗时（µs）。 */
    public static void aggregate(File traceFile, int steps) {
        String json;
        try {
            json = Files.readString(traceFile.toPath(), StandardCharsets.UTF_8);
        } catch (Exception e) {
            System.err.println("读 trace 失败: " + e);
            return;
        }

        Map<String, long[]> byName = new LinkedHashMap<>();   // name → [totalDur, count]
        Map<String, long[]> byCat = new LinkedHashMap<>();

        // 逐个 "X" 事件解析（轻量扫描，不建完整 JSON 树 —— trace 可能几十 MB）
        int i = 0;
        int n = json.length();
        while (i < n) {
            int start = json.indexOf("\"ph\":\"X\"", i);
            if (start < 0) break;
            int end = json.indexOf('}', start);
            if (end < 0) break;
            String ev = json.substring(start, end);

            String name = extractStr(ev, "name");
            String cat = extractStr(ev, "cat");
            long dur = extractNum(ev, "dur");
            if (name != null && dur > 0) {
                // 只统计 GPU 侧事件
                if (cat == null || cat.toLowerCase(java.util.Locale.ROOT).contains("kernel")
                        || cat.toLowerCase(java.util.Locale.ROOT).contains("gpu")
                        || cat.toLowerCase(java.util.Locale.ROOT).contains("mps")
                        || cat.toLowerCase(java.util.Locale.ROOT).contains("cuda")) {
                    long[] agg = byName.computeIfAbsent(name, k -> new long[2]);
                    agg[0] += dur;
                    agg[1]++;
                    long[] c = byCat.computeIfAbsent(cat == null ? "?" : cat, k -> new long[2]);
                    c[0] += dur;
                    c[1]++;
                }
            }
            i = end + 1;
        }

        System.out.println("  --- 按类别 ---");
        List<Map.Entry<String, long[]>> cats = new ArrayList<>(byCat.entrySet());
        cats.sort(Comparator.comparingLong((Map.Entry<String, long[]> e) -> -e.getValue()[0]));
        for (Map.Entry<String, long[]> e : cats) {
            System.out.printf("    %-22s 总计 %9.1f ms  (%d 次)%n",
                    e.getKey(), e.getValue()[0] / 1000.0, e.getValue()[1]);
        }

        System.out.println();
        System.out.println("  --- 算子前 20 名（GPU 耗时）---");
        List<Map.Entry<String, long[]>> ops = new ArrayList<>(byName.entrySet());
        ops.sort(Comparator.comparingLong((Map.Entry<String, long[]> e) -> -e.getValue()[0]));
        int shown = 0;
        double totalUs = 0;
        for (long[] v : byName.values()) totalUs += v[0];
        for (Map.Entry<String, long[]> e : ops) {
            if (shown++ >= 20) break;
            long[] v = e.getValue();
            System.out.printf("    %-42s %8.2f ms  %6d 次  %5.1f%%  %6.3f ms/次%n",
                    trunc(e.getKey(), 42), v[0] / 1000.0, v[1],
                    totalUs > 0 ? 100.0 * v[0] / totalUs : 0,
                    v[0] / 1000.0 / Math.max(1, v[1]));
        }
        System.out.printf("%n    所有 GPU 算子总耗时: %.1f ms  (%.2f ms/token)%n",
                totalUs / 1000.0, totalUs / 1000.0 / Math.max(1, steps));
    }

    private static String trunc(String s, int n) {
        return s.length() <= n ? s : s.substring(0, n - 1) + "…";
    }

    private static String extractStr(String ev, String key) {
        String pat = "\"" + key + "\":\"";
        int a = ev.indexOf(pat);
        if (a < 0) return null;
        int b = ev.indexOf('"', a + pat.length());
        if (b < 0) return null;
        return ev.substring(a + pat.length(), b);
    }

    private static long extractNum(String ev, String key) {
        String pat = "\"" + key + "\":";
        int a = ev.indexOf(pat);
        if (a < 0) return 0;
        int b = a + pat.length();
        StringBuilder sb = new StringBuilder();
        while (b < ev.length()) {
            char c = ev.charAt(b);
            if (c == '-' || (c >= '0' && c <= '9')) {
                sb.append(c);
                b++;
            } else if (c == '.' || c == 'e' || c == 'E' || c == '+') {
                sb.append(c);
                b++;
            } else {
                break;
            }
        }
        try {
            return (long) Double.parseDouble(sb.toString());
        } catch (Exception e) {
            return 0;
        }
    }
}
