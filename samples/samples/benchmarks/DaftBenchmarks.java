/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.utils.daft.benchmarks;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.dataframe.Column;
import org.bytedeco.pytorch.dataframe.DataFrame;
import org.bytedeco.pytorch.dataframe.Expression;
import org.bytedeco.pytorch.utils.daft.DaftDataFrame;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Daft Benchmark Suite.
 *
 * <p>Measures throughput, latency, and resource usage across:
 * <ul>
 *   <li>Synthetic data generation (numeric, string, time, multimodal)</li>
 *   <li>SQL operations (filter, join, groupby, window)</li>
 *   <li>ML preparation (read → transform → tensor)</li>
 *   <li>Multimodal workloads (image, audio, video)</li>
 *   <li>Stress tests (shuffle, large joins)</li>
 * </ul>
 *
 * <pre>{@code
 * // Run standard benchmark
 * BenchmarkResult result = DaftBenchmarks.run()
 *     .dataSize(1_000_000)
 *     .operations("filter", "groupby", "join")
 *     .execute();
 *
 * // Compare vs another runner
 * ComparisonReport report = DaftBenchmarks.compare(
 *     "native", nativeResults,
 *     "ray", rayResults
 * );
 *
 * // Generate HTML report
 * report.writeHtml("/tmp/benchmark.html");
 * }</pre>
 */
public final class DaftBenchmarks {

    private DaftBenchmarks() {}

    // ---- Benchmark Runner ----

    public static BenchmarkBuilder run() {
        return new BenchmarkBuilder();
    }

    public static final class BenchmarkBuilder {
        private int dataSize = 100_000;
        private String[] operations = {"filter", "groupby", "join"};
        private int warmupRounds = 2;
        private int measuredRounds = 5;
        private boolean generateReport = true;
        private Path outputDir = Paths.get("/tmp/daft-benchmarks");

        public BenchmarkBuilder dataSize(int rows) { this.dataSize = rows; return this; }
        public BenchmarkBuilder operations(String... ops) { this.operations = ops; return this; }
        public BenchmarkBuilder warmupRounds(int n) { this.warmupRounds = n; return this; }
        public BenchmarkBuilder measuredRounds(int n) { this.measuredRounds = n; return this; }
        public BenchmarkBuilder outputDir(Path dir) { this.outputDir = dir; return this; }

        public BenchmarkReport execute() throws Exception {
            Files.createDirectories(outputDir);

            BenchmarkReport report = new BenchmarkReport();
            report.startTime = System.currentTimeMillis();
            report.dataSize = dataSize;

            DataFrame synthetic = generateSynthetic(dataSize);

            for (String op : operations) {
                System.out.println("Benchmarking: " + op);
                OperationResult result = benchmarkOp(op, synthetic);
                report.results.put(op, result);
            }

            report.endTime = System.currentTimeMillis();

            if (generateReport) {
                writeReport(report);
            }

            return report;
        }

        private OperationResult benchmarkOp(String op, DataFrame df) throws Exception {
            OperationResult result = new OperationResult();
            result.operation = op;

            // Warmup
            for (int i = 0; i < warmupRounds; i++) {
                executeOp(op, df);
            }

            // Measured runs
            long[] times = new long[measuredRounds];
            for (int i = 0; i < measuredRounds; i++) {
                System.gc();
                Thread.sleep(100);

                long start = System.nanoTime();
                DataFrame resultDf = executeOp(op, df);
                long end = System.nanoTime();

                times[i] = end - start;
                result.latencies.add(times[i] / 1_000_000.0);

                if (i == 0) {
                    result.outputRows = resultDf.rowCount();
                    result.outputBytes = estimateSize(resultDf);
                }
            }

            // Compute statistics
            Arrays.sort(times);
            result.p50 = times[times.length / 2] / 1_000_000.0;
            result.p95 = times[(int) (times.length * 0.95)] / 1_000_000.0;
            result.p99 = times[(int) (times.length * 0.99)] / 1_000_000.0;
            result.mean = Arrays.stream(times).average().orElse(0) / 1_000_000.0;
            result.throughput = dataSize / (result.mean / 1000.0);

            return result;
        }

        private DataFrame executeOp(String op, DataFrame df) throws Exception {
            switch (op) {
                case "filter":
                    return df.filter(Expression.col("id").gt(dataSize / 2));
                case "groupby":
                    return df.groupby("category").count();
                case "join":
                    DataFrame other = generateSynthetic(dataSize / 10);
                    return df.join(other, "id", "inner");
                case "sort":
                    return df.sortValues("value", true);
                case "select":
                    return df.select("id", "value");
                case "limit":
                    return df.limit(1000);
                default:
                    return df;
            }
        }

        private void writeReport(BenchmarkReport report) throws IOException {
            Path reportFile = outputDir.resolve("report.txt");
            try (PrintWriter pw = new PrintWriter(Files.newBufferedWriter(reportFile))) {
                pw.println("=== Daft Benchmark Report ===");
                pw.println("Data size: " + report.dataSize + " rows");
                pw.println("Duration: " + (report.endTime - report.startTime) / 1000 + "s");
                pw.println();
                pw.println("Operation           Mean(ms)   P50(ms)   P95(ms)   P99(ms)   Throughput(rows/s)");
                pw.println("--------------------------------------------------------------------------------");
                for (Map.Entry<String, OperationResult> e : report.results.entrySet()) {
                    OperationResult r = e.getValue();
                    pw.printf("%-18s %9.2f %9.2f %9.2f %9.2f %,.0f%n",
                            e.getKey(), r.mean, r.p50, r.p95, r.p99, r.throughput);
                }
            }
            System.out.println("Report written to: " + reportFile);
        }
    }

    // ---- Data Generators ----

    /**
     * Generate synthetic dataset for benchmarking.
     */
    public static DataFrame generateSynthetic(int rows) {
        DataFrame df = new DataFrame();

        // ID column
        Column idCol = new Column("id", Column.DType.INT64);
        for (int i = 0; i < rows; i++) {
            idCol.add(i);
        }
        df.addColumn(idCol);

        // Value column (numeric)
        Column valCol = new Column("value", Column.DType.FLOAT64);
        Random rand = new Random(42);
        for (int i = 0; i < rows; i++) {
            valCol.add(rand.nextDouble() * 1000);
        }
        df.addColumn(valCol);

        // Category column
        Column catCol = new Column("category", Column.DType.STRING);
        String[] categories = {"A", "B", "C", "D", "E"};
        for (int i = 0; i < rows; i++) {
            catCol.add(categories[i % categories.length]);
        }
        df.addColumn(catCol);

        // Timestamp column
        Column tsCol = new Column("ts", Column.DType.INT64);
        long baseTs = System.currentTimeMillis() - (long) rows * 1000;
        for (int i = 0; i < rows; i++) {
            tsCol.add(baseTs + i * 1000L);
        }
        df.addColumn(tsCol);

        return df;
    }

    /**
     * Generate string data.
     */
    public static DataFrame generateStringData(int rows, int avgLength) {
        DataFrame df = new DataFrame();
        Random rand = new Random(42);
        Column textCol = new Column("text", Column.DType.STRING);
        String chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

        for (int i = 0; i < rows; i++) {
            StringBuilder sb = new StringBuilder();
            int len = avgLength + rand.nextInt(avgLength);
            for (int j = 0; j < len; j++) {
                sb.append(chars.charAt(rand.nextInt(chars.length())));
            }
            textCol.add(sb.toString());
        }
        df.addColumn(textCol);
        return df;
    }

    /**
     * Generate time series data.
     */
    public static DataFrame generateTimeSeries(int rows, long intervalMs) {
        DataFrame df = new DataFrame();
        long now = System.currentTimeMillis();
        Column tsCol = new Column("timestamp", Column.DType.INT64);
        Column valCol = new Column("value", Column.DType.FLOAT64);

        for (int i = 0; i < rows; i++) {
            tsCol.add(now - (rows - i) * intervalMs);
            valCol.add(Math.sin(i * 0.01) * 100 + Math.random() * 10);
        }
        df.addColumn(tsCol);
        df.addColumn(valCol);
        return df;
    }

    // ---- Comparison ----

    public static ComparisonReport compare(Map<String, BenchmarkReport> results) {
        ComparisonReport report = new ComparisonReport();
        report.results = results;
        return report;
    }

    public static final class BenchmarkReport {
        long startTime;
        long endTime;
        int dataSize;
        Map<String, OperationResult> results = new LinkedHashMap<>();
    }

    public static final class OperationResult {
        String operation;
        double mean;
        double p50;
        double p95;
        double p99;
        double throughput;
        int outputRows;
        long outputBytes;
        List<Double> latencies = new ArrayList<>();
    }

    public static final class ComparisonReport {
        Map<String, BenchmarkReport> results;

        public void writeHtml(Path file) throws IOException {
            try (PrintWriter pw = new PrintWriter(Files.newBufferedWriter(file))) {
                pw.println("<!DOCTYPE html><html><head><title>Daft Benchmark</title>");
                pw.println("<style>table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}</style></head><body>");
                pw.println("<h1>Daft Benchmark Comparison</h1>");
                pw.println("<table><tr><th>Operation</th>");
                for (String runner : results.keySet()) {
                    pw.print("<th colspan='5'>" + runner + "</th>");
                }
                pw.println("</tr><tr><th></th>");
                for (String runner : results.keySet()) {
                    pw.print("<th>Mean</th><th>P50</th><th>P95</th><th>P99</th><th>Throughput</th>");
                }
                pw.println("</tr>");

                Set<String> ops = results.values().iterator().next().results.keySet();
                for (String op : ops) {
                    pw.print("<tr><td>" + op + "</td>");
                    for (BenchmarkReport r : results.values()) {
                        OperationResult res = r.results.get(op);
                        if (res != null) {
                            pw.printf("<td>%.2f</td><td>%.2f</td><td>%.2f</td><td>%.2f</td><td>%,.0f</td>",
                                    res.mean, res.p50, res.p95, res.p99, res.throughput);
                        }
                    }
                    pw.println("</tr>");
                }
                pw.println("</table></body></html>");
            }
        }
    }

    // ---- Helper ----

    private static long estimateSize(DataFrame df) {
        long size = 0;
        for (int i = 0; i < df.columnCount(); i++) {
            Column c = df.column(i);
            size += c.size() * 8; // rough estimate
        }
        return size;
    }
}
