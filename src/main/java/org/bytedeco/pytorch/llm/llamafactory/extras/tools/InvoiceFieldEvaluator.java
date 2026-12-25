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
package org.bytedeco.pytorch.llm.llamafactory.extras.tools;

import org.bytedeco.pytorch.utils.json.Json;

import java.io.IOException;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

/**
 * The {@code eval_extract.py} counterpart: field-level structured evaluation
 * against an OpenAI-compatible endpoint.
 *
 * <h2>★ Why the metrics are defined the way they are</h2>
 * <ul>
 *   <li><b>{@code json_parse_rate}</b> — the fraction of answers that could
 *       be parsed as a JSON object at all. It measures <b>structural
 *       compliance</b>: a model that answers in prose scores 0 here even if
 *       the prose contains the right number.</li>
 *   <li><b>{@code field_acc}</b> — the per-field accuracy. Amounts are
 *       compared as {@link BigDecimal} quantised to {@code 0.01}, so
 *       {@code "1,234.50"} and {@code 1234.5} are equal; strings are
 *       compared case-insensitively after trimming.</li>
 *   <li><b>{@code sample_em}</b> — the fraction of samples where <b>every</b>
 *       field matches. This is the number that actually correlates with
 *       "can this model be used in production".</li>
 * </ul>
 *
 * <h2>★ Money comparison uses {@link BigDecimal}, never {@code double}</h2>
 * <p>{@code double} cannot represent {@code 0.1} exactly, so
 * {@code 0.10 != 0.1} in the binary representation. The upstream Python
 * version uses {@code Decimal} for exactly this reason; the Java port uses
 * {@link BigDecimal} to match.</p>
 */
public final class InvoiceFieldEvaluator {

    private InvoiceFieldEvaluator() {}

    // =====================================================================
    //  Normalisation
    // =====================================================================

    /**
     * Normalises a value so that gold and prediction are comparable.
     *
     * <p>Numbers and numeric strings become a {@link BigDecimal} quantised
     * to two decimals; everything else becomes a trimmed, lower-cased
     * string.</p>
     */
    public static Object normalize(Object v) {
        if (v == null) return null;
        if (v instanceof Boolean b) return b;
        if (v instanceof Number n) {
            try {
                return new BigDecimal(n.toString()).setScale(2, RoundingMode.HALF_UP);
            } catch (NumberFormatException e) {
                return String.valueOf(v);
            }
        }
        if (v instanceof String s) {
            String t = s.strip().replace(",", "").replace("¥", "").replace("￥", "");
            if (t.isEmpty()) return "";
            try {
                return new BigDecimal(t).setScale(2, RoundingMode.HALF_UP);
            } catch (NumberFormatException e) {
                return t.toLowerCase(Locale.ROOT);
            }
        }
        return String.valueOf(v);
    }

    /**
     * Extracts the first JSON object from a model answer.
     *
     * <p>Tolerates a {@code ```json} fence and surrounding prose — the
     * model very often prefixes its JSON with "好的，抽取结果如下：".</p>
     *
     * @return the parsed map, or {@code null} when there is none
     */
    @SuppressWarnings("unchecked")
    public static Map<String, Object> parseJsonBlock(String text) {
        if (text == null || text.isEmpty()) return null;
        String t = text.strip();
        if (t.startsWith("```")) {
            String[] parts = t.split("```");
            if (parts.length > 1) {
                t = parts[1];
                if (t.startsWith("json")) t = t.substring(4);
            }
        }
        int start = t.indexOf('{');
        int end = t.lastIndexOf('}');
        if (start < 0 || end < 0 || end <= start) return null;
        try {
            Object o = Json.decode(t.substring(start, end + 1));
            return o instanceof Map<?, ?> m ? (Map<String, Object>) m : null;
        } catch (IOException e) {
            return null;
        }
    }

    // =====================================================================
    //  Samples
    // =====================================================================

    /** One evaluation sample. */
    public static final class Sample {
        /** The document id. */
        public String docId = "";
        /** The task name. */
        public String task = "";
        /** The image paths. */
        public final List<String> images = new ArrayList<>();
        /** The conversation ({@code role} / {@code content}). */
        public final List<Map<String, Object>> messages = new ArrayList<>();
        /** The gold answer, as a JSON string. */
        public String answer = "";
    }

    /** One evaluation result. */
    public static final class Result {
        /** Whether the request succeeded. */
        public boolean ok;
        /** The error message, when the request failed. */
        public String error = "";
        /** The document id. */
        public String docId = "";
        /** The task name. */
        public String task = "";
        /** Whether the answer could be parsed as JSON. */
        public boolean parsed;
        /** The per-field verdicts. */
        public final Map<String, Boolean> fields = new LinkedHashMap<>();
        /** Whether every field matched. */
        public boolean exact;
        /** The round-trip latency in milliseconds. */
        public long latencyMs;
        /** The prompt token count. */
        public int promptTokens;
        /** The completion token count. */
        public int completionTokens;
        /** The raw model answer (truncated). */
        public String predText = "";
        /** The gold answer. */
        public String goldText = "";
    }

    /** The aggregated summary. */
    public static final class Summary {
        /** The number of samples. */
        public int total;
        /** The number of failed requests. */
        public int failed;
        /** The JSON parse rate. */
        public double jsonParseRate;
        /** The sample-level exact-match rate. */
        public double sampleEm;
        /** The per-field accuracy. */
        public final Map<String, Double> fieldAcc = new LinkedHashMap<>();
        /** The per-field error count. */
        public final Map<String, Integer> fieldMiss = new LinkedHashMap<>();
        /** The median latency, in milliseconds. */
        public double latencyP50;
        /** The 90th-percentile latency, in milliseconds. */
        public double latencyP90;
        /** The exact-match rate per task. */
        public final Map<String, Double> byTask = new LinkedHashMap<>();
    }

    // =====================================================================
    //  Gold loading
    // =====================================================================

    /** Loads the gold samples from a JSON array. */
    public static List<Sample> loadGold(Path file) throws IOException {
        Object decoded = Json.decode(Files.readString(file, StandardCharsets.UTF_8));
        if (!(decoded instanceof List<?> list)) {
            throw new IOException("The gold file must contain a JSON array: " + file);
        }
        List<Sample> out = new ArrayList<>();
        for (Object o : list) {
            if (!(o instanceof Map<?, ?> row)) continue;
            @SuppressWarnings("unchecked")
            Map<String, Object> r = (Map<String, Object>) row;
            Sample s = new Sample();
            s.docId = str(r.get("doc_id"));
            s.task = str(r.get("task"));
            s.answer = str(r.get("answer"));
            Object imgs = r.get("images");
            if (imgs instanceof List<?> l) {
                for (Object i : l) if (i != null) s.images.add(String.valueOf(i));
            } else if (imgs != null) {
                s.images.add(String.valueOf(imgs));
            }
            Object msgs = r.get("messages");
            if (msgs instanceof List<?> l) {
                for (Object m : l) {
                    if (m instanceof Map<?, ?> mm) {
                        @SuppressWarnings("unchecked")
                        Map<String, Object> cast = (Map<String, Object>) mm;
                        s.messages.add(cast);
                    }
                }
            }
            out.add(s);
        }
        return out;
    }

    private static String str(Object o) { return o == null ? "" : String.valueOf(o); }

    // =====================================================================
    //  Request building
    // =====================================================================

    /**
     * Converts a sample into OpenAI vision messages.
     *
     * <p>The ShareGPT {@code <image>} tag is replaced by an
     * {@code image_url} content part carrying a {@code data:} URL, exactly
     * as the OpenAI vision API expects.</p>
     */
    public static List<Map<String, Object>> buildApiMessages(Sample s) throws IOException {
        List<Map<String, Object>> out = new ArrayList<>();
        int imgIdx = 0;
        // The last message is the answer — it must not be sent.
        int end = s.messages.isEmpty() ? 0 : s.messages.size() - 1;
        for (int i = 0; i < end; i++) {
            Map<String, Object> m = s.messages.get(i);
            String role = str(m.get("role"));
            String content = str(m.get("content"));
            if (!"user".equalsIgnoreCase(role) || !content.contains("<image>")) {
                Map<String, Object> simple = new LinkedHashMap<>();
                simple.put("role", role);
                simple.put("content", content);
                out.add(simple);
                continue;
            }
            List<Map<String, Object>> parts = new ArrayList<>();
            StringBuilder buf = new StringBuilder();
            String rest = content;
            while (rest.contains("<image>")) {
                int at = rest.indexOf("<image>");
                buf.append(rest, 0, at);
                rest = rest.substring(at + "<image>".length());
                if (imgIdx < s.images.size()) {
                    if (!buf.toString().isBlank()) {
                        Map<String, Object> textPart = new LinkedHashMap<>();
                        textPart.put("type", "text");
                        textPart.put("text", buf.toString());
                        parts.add(textPart);
                        buf.setLength(0);
                    }
                    Map<String, Object> imgPart = new LinkedHashMap<>();
                    imgPart.put("type", "image_url");
                    Map<String, Object> urlObj = new LinkedHashMap<>();
                    urlObj.put("url", toDataUrl(Path.of(s.images.get(imgIdx))));
                    imgPart.put("image_url", urlObj);
                    parts.add(imgPart);
                    imgIdx++;
                }
            }
            buf.append(rest);
            if (!buf.toString().isBlank()) {
                Map<String, Object> textPart = new LinkedHashMap<>();
                textPart.put("type", "text");
                textPart.put("text", buf.toString());
                parts.add(textPart);
            }
            Map<String, Object> userMsg = new LinkedHashMap<>();
            userMsg.put("role", "user");
            userMsg.put("content", parts);
            out.add(userMsg);
        }
        return out;
    }

    /** Encodes an image file into a {@code data:} URL. */
    public static String toDataUrl(Path path) throws IOException {
        if (!Files.isRegularFile(path)) {
            throw new IOException("Image not found: " + path.toAbsolutePath());
        }
        byte[] bytes = Files.readAllBytes(path);
        String mime = mimeOf(path.getFileName().toString());
        return "data:" + mime + ";base64,"
                + Base64.getEncoder().encodeToString(bytes);
    }

    private static String mimeOf(String name) {
        String n = name.toLowerCase(Locale.ROOT);
        if (n.endsWith(".jpg") || n.endsWith(".jpeg")) return "image/jpeg";
        if (n.endsWith(".png")) return "image/png";
        if (n.endsWith(".gif")) return "image/gif";
        if (n.endsWith(".webp")) return "image/webp";
        if (n.endsWith(".bmp")) return "image/bmp";
        return "image/png";
    }

    // =====================================================================
    //  Calling
    // =====================================================================

    /** The evaluation client. */
    public static final class Client {
        private final HttpClient http;
        private final String baseUrl;
        private final String model;
        private final int timeoutSeconds;

        public Client(String baseUrl, String model, int timeoutSeconds) {
            this.baseUrl = baseUrl.endsWith("/") ? baseUrl.substring(0, baseUrl.length() - 1)
                    : baseUrl;
            this.model = model;
            this.timeoutSeconds = timeoutSeconds > 0 ? timeoutSeconds : 120;
            this.http = HttpClient.newBuilder()
                    .connectTimeout(Duration.ofSeconds(30))
                    .followRedirects(HttpClient.Redirect.NORMAL)
                    .build();
        }

        /**
         * Runs one sample against the endpoint.
         */
        public Result runOne(Sample s) {
            Result r = new Result();
            r.docId = s.docId;
            r.task = s.task;
            r.goldText = s.answer;
            long t0 = System.nanoTime();
            try {
                Map<String, Object> body = new LinkedHashMap<>();
                body.put("model", model);
                body.put("messages", buildApiMessages(s));
                body.put("temperature", 0.0);
                body.put("top_p", 0.9);
                body.put("max_tokens", 512);

                HttpRequest req = HttpRequest.newBuilder()
                        .uri(URI.create(baseUrl + "/chat/completions"))
                        .timeout(Duration.ofSeconds(timeoutSeconds))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(
                                Json.encode(body), StandardCharsets.UTF_8))
                        .build();
                HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
                r.latencyMs = (System.nanoTime() - t0) / 1_000_000L;
                if (resp.statusCode() / 100 != 2) {
                    r.ok = false;
                    r.error = "HTTP " + resp.statusCode() + ": "
                            + resp.body().substring(0, Math.min(400, resp.body().length()));
                    return r;
                }
                Object decoded = Json.decode(resp.body());
                if (!(decoded instanceof Map<?, ?> m)) {
                    r.ok = false;
                    r.error = "the response is not a JSON object";
                    return r;
                }
                @SuppressWarnings("unchecked")
                Map<String, Object> obj = (Map<String, Object>) m;
                Object choices = obj.get("choices");
                if (!(choices instanceof List<?> list) || list.isEmpty()) {
                    r.ok = false;
                    r.error = "the response holds no choices";
                    return r;
                }
                @SuppressWarnings("unchecked")
                Map<String, Object> choice = (Map<String, Object>) list.get(0);
                Object msg = choice.get("message");
                String text = "";
                if (msg instanceof Map<?, ?> mm) {
                    @SuppressWarnings("unchecked")
                    Map<String, Object> msgMap = (Map<String, Object>) mm;
                    text = str(msgMap.get("content"));
                }
                Object usage = obj.get("usage");
                if (usage instanceof Map<?, ?> um) {
                    r.promptTokens = (int) num(um.get("prompt_tokens"));
                    r.completionTokens = (int) num(um.get("completion_tokens"));
                }
                r.ok = true;
                r.predText = text.length() > 800 ? text.substring(0, 800) : text;

                // ---- the field scoring ----
                Map<String, Object> gold = parseJsonBlock(s.answer);
                Map<String, Object> pred = parseJsonBlock(text);
                r.parsed = pred != null;
                if (gold != null) {
                    for (String k : gold.keySet()) {
                        Object g = normalize(gold.get(k));
                        Object p = normalize(pred == null ? null : pred.get(k));
                        r.fields.put(k, java.util.Objects.equals(g, p));
                    }
                    r.exact = !r.fields.isEmpty();
                    for (Boolean v : r.fields.values()) {
                        if (!Boolean.TRUE.equals(v)) {
                            r.exact = false;
                            break;
                        }
                    }
                }
            } catch (Exception e) {
                r.latencyMs = (System.nanoTime() - t0) / 1_000_000L;
                r.ok = false;
                r.error = e.getMessage() == null ? e.toString() : e.getMessage();
            }
            return r;
        }

        private static double num(Object o) {
            if (o instanceof Number n) return n.doubleValue();
            try {
                return Double.parseDouble(String.valueOf(o));
            } catch (Exception e) {
                return 0;
            }
        }
    }

    // =====================================================================
    //  Aggregation
    // =====================================================================

    /** Aggregates the per-sample results. */
    public static Summary summarize(List<Result> results) {
        Summary s = new Summary();
        s.total = results.size();
        List<Result> ok = new ArrayList<>();
        for (Result r : results) {
            if (r.ok) ok.add(r);
        }
        s.failed = results.size() - ok.size();
        if (ok.isEmpty()) return s;

        int parsed = 0;
        int exact = 0;
        Map<String, Integer> hits = new LinkedHashMap<>();
        Map<String, Integer> counts = new LinkedHashMap<>();
        Map<String, Integer> taskExact = new LinkedHashMap<>();
        Map<String, Integer> taskCount = new LinkedHashMap<>();
        List<Long> lat = new ArrayList<>();

        for (Result r : ok) {
            if (r.parsed) parsed++;
            if (r.exact) exact++;
            lat.add(r.latencyMs);
            for (Map.Entry<String, Boolean> e : r.fields.entrySet()) {
                counts.merge(e.getKey(), 1, Integer::sum);
                if (Boolean.TRUE.equals(e.getValue())) {
                    hits.merge(e.getKey(), 1, Integer::sum);
                }
            }
            taskCount.merge(r.task, 1, Integer::sum);
            if (r.exact) taskExact.merge(r.task, 1, Integer::sum);
        }

        s.jsonParseRate = round((double) parsed / ok.size());
        s.sampleEm = round((double) exact / ok.size());
        for (String k : new java.util.TreeSet<>(counts.keySet())) {
            s.fieldAcc.put(k, round((double) hits.getOrDefault(k, 0) / counts.get(k)));
            s.fieldMiss.put(k, counts.get(k) - hits.getOrDefault(k, 0));
        }
        Collections.sort(lat);
        s.latencyP50 = percentile(lat, 0.5);
        s.latencyP90 = percentile(lat, 0.9);
        for (String t : new java.util.TreeSet<>(taskCount.keySet())) {
            s.byTask.put(t, round((double) taskExact.getOrDefault(t, 0) / taskCount.get(t)));
        }
        return s;
    }

    private static double percentile(List<Long> sorted, double q) {
        if (sorted.isEmpty()) return 0;
        int idx = (int) Math.ceil(q * sorted.size()) - 1;
        idx = Math.max(0, Math.min(sorted.size() - 1, idx));
        return round(sorted.get(idx));
    }

    private static double round(double v) {
        return Math.round(v * 10000.0) / 10000.0;
    }

    // =====================================================================
    //  Report
    // =====================================================================

    /** Renders the Markdown report. */
    public static String renderReport(Summary s, List<Result> results, String model) {
        StringBuilder sb = new StringBuilder();
        sb.append("# 评测报告 · ").append(model).append('\n');
        sb.append('\n');
        sb.append("- 样本数：").append(s.total)
                .append("（失败 ").append(s.failed).append("）\n");
        sb.append(String.format(Locale.ROOT, "- JSON 可解析率：**%.2f%%**%n", s.jsonParseRate * 100));
        sb.append(String.format(Locale.ROOT, "- 整条样本全对率：**%.2f%%**%n", s.sampleEm * 100));
        sb.append(String.format(Locale.ROOT, "- 延迟 P50 / P90：%.0fms / %.0fms%n%n",
                s.latencyP50, s.latencyP90));
        sb.append("## 字段准确率\n\n| 字段 | 准确率 | 出错数 |\n| --- | --- | --- |\n");
        for (Map.Entry<String, Double> e : s.fieldAcc.entrySet()) {
            sb.append(String.format(Locale.ROOT, "| %s | %.2f%% | %d |%n",
                    e.getKey(), e.getValue() * 100, s.fieldMiss.get(e.getKey())));
        }
        sb.append("\n## 分任务整条全对率\n\n| 任务 | 全对率 |\n| --- | --- |\n");
        for (Map.Entry<String, Double> e : s.byTask.entrySet()) {
            sb.append(String.format(Locale.ROOT, "| %s | %.1f%% |%n",
                    e.getKey(), e.getValue() * 100));
        }
        sb.append("\n## 错例（最多 10 条样本级错误）\n");
        int shown = 0;
        for (Result r : results) {
            if (!r.ok || r.exact || shown >= 10) continue;
            shown++;
            List<String> wrong = new ArrayList<>();
            for (Map.Entry<String, Boolean> e : r.fields.entrySet()) {
                if (!Boolean.TRUE.equals(e.getValue())) wrong.add(e.getKey());
            }
            sb.append("### ").append(r.docId).append(" · ").append(r.task)
                    .append(" · 错字段：").append(String.join(", ", wrong)).append('\n');
            sb.append('\n');
            sb.append("- 期望：`").append(r.goldText).append("`\n");
            sb.append("- 实际：`").append(r.predText.strip()).append("`\n\n");
        }
        return sb.toString();
    }

    /**
     * Runs the whole evaluation.
     *
     * @param goldFile    the gold samples
     * @param baseUrl     the OpenAI-compatible base URL
     * @param model       the model name the server knows
     * @param outMd       the Markdown report destination
     * @param outJson     the JSON report destination
     * @param limit       the sample limit (0 = all)
     * @param concurrency the number of parallel requests
     * @param timeout     the per-request timeout, in seconds
     */
    public static Summary run(Path goldFile, String baseUrl, String model,
                              Path outMd, Path outJson, int limit, int concurrency,
                              int timeout) throws IOException {
        List<Sample> gold = loadGold(goldFile);
        if (limit > 0 && gold.size() > limit) {
            gold = gold.subList(0, limit);
        }
        System.out.println("[eval] " + gold.size() + " 条评测样本，并发 " + concurrency);

        Client client = new Client(baseUrl, model, timeout);
        List<Result> results = new ArrayList<>(gold.size());
        ExecutorService pool = Executors.newFixedThreadPool(Math.max(1, concurrency));
        try {
            List<Future<Result>> futures = new ArrayList<>();
            for (Sample s : gold) {
                futures.add(pool.submit(() -> client.runOne(s)));
            }
            int i = 0;
            for (Future<Result> f : futures) {
                Result r;
                try {
                    r = f.get(timeout + 60, TimeUnit.SECONDS);
                } catch (InterruptedException ie) {
                    // The evaluator thread was cancelled (Ctrl-C, or an
                    // enclosing timeout). Restore the interrupt flag and stop
                    // early — the partial results collected so far are still
                    // worth writing out.
                    Thread.currentThread().interrupt();
                    System.out.println("[eval] 被中断，已完成 " + i + "/" + gold.size() + " 条");
                    break;
                } catch (java.util.concurrent.ExecutionException ee) {
                    System.err.println("[eval] 样本执行失败：" + ee.getCause());
                    continue;
                } catch (java.util.concurrent.TimeoutException te) {
                    System.err.println("[eval] 样本超时（" + (timeout + 60) + "s）");
                    continue;
                }
                results.add(r);
                i++;
                String flag = !r.ok ? "FAIL"
                        : r.exact ? "ok  " : (r.parsed ? "miss" : "PARSE");
                System.out.println(String.format(Locale.ROOT, "  [%d/%d] %s %-18s %s",
                        i, gold.size(), r.docId, r.task, flag));
            }
        } finally {
            pool.shutdown();
        }

        Summary summary = summarize(results);
        if (outMd != null) {
            if (outMd.getParent() != null) Files.createDirectories(outMd.getParent());
            Files.writeString(outMd, renderReport(summary, results, model),
                    StandardCharsets.UTF_8);
            System.out.println("[eval] 报告：" + outMd);
        }
        if (outJson != null) {
            if (outJson.getParent() != null) Files.createDirectories(outJson.getParent());
            Map<String, Object> doc = new LinkedHashMap<>();
            doc.put("summary", summaryToMap(summary));
            doc.put("results", resultsToList(results));
            Files.writeString(outJson, Json.encode(doc), StandardCharsets.UTF_8);
            System.out.println("[eval] JSON：" + outJson);
        }

        System.out.println("\n== 摘要 ==");
        System.out.println(String.format(Locale.ROOT, "  json_parse_rate   %.4f", summary.jsonParseRate));
        System.out.println(String.format(Locale.ROOT, "  sample_em         %.4f", summary.sampleEm));
        System.out.println(String.format(Locale.ROOT, "  latency_p50       %.0f ms", summary.latencyP50));
        for (Map.Entry<String, Double> e : summary.fieldAcc.entrySet()) {
            System.out.println(String.format(Locale.ROOT, "  %-16s %.2f%%",
                    e.getKey(), e.getValue() * 100));
        }
        return summary;
    }

    private static Map<String, Object> summaryToMap(Summary s) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("total", s.total);
        m.put("failed", s.failed);
        m.put("json_parse_rate", s.jsonParseRate);
        m.put("sample_em", s.sampleEm);
        m.put("field_acc", s.fieldAcc);
        m.put("field_miss", s.fieldMiss);
        m.put("latency_p50", s.latencyP50);
        m.put("latency_p90", s.latencyP90);
        m.put("by_task", s.byTask);
        return m;
    }

    private static List<Object> resultsToList(List<Result> results) {
        List<Object> out = new ArrayList<>();
        for (Result r : results) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("ok", r.ok);
            m.put("error", r.error);
            m.put("doc_id", r.docId);
            m.put("task", r.task);
            m.put("parsed", r.parsed);
            m.put("fields", r.fields);
            m.put("exact", r.exact);
            m.put("latency_ms", r.latencyMs);
            m.put("prompt_tokens", r.promptTokens);
            m.put("completion_tokens", r.completionTokens);
            m.put("pred_text", r.predText);
            m.put("gold_text", r.goldText);
            out.add(m);
        }
        return out;
    }

    /**
     * The command-line entry point.
     *
     * <pre>
     * java ... InvoiceFieldEvaluator --gold &lt;file&gt; --base-url http://127.0.0.1:8000/v1
     *                             --model &lt;name&gt; [--out &lt;md&gt;] [--json-out &lt;json&gt;]
     *                             [--limit 0] [--concurrency 2] [--timeout 120]
     * </pre>
     */
    public static void main(String[] args) throws IOException {
        Path gold = Path.of("data/finetune/eval_gold.json");
        String baseUrl = "http://127.0.0.1:8000/v1";
        String model = null;
        Path outMd = Path.of("reports/eval.md");
        Path outJson = Path.of("reports/eval.json");
        int limit = 0;
        int concurrency = 2;
        int timeout = 120;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--gold" -> gold = Path.of(args[++i]);
                case "--base-url" -> baseUrl = args[++i];
                case "--model" -> model = args[++i];
                case "--out" -> outMd = Path.of(args[++i]);
                case "--json-out" -> outJson = Path.of(args[++i]);
                case "--limit" -> limit = Integer.parseInt(args[++i]);
                case "--concurrency" -> concurrency = Integer.parseInt(args[++i]);
                case "--timeout" -> timeout = Integer.parseInt(args[++i]);
                default -> { /* ignore */ }
            }
        }
        if (model == null) {
            System.err.println("usage: InvoiceFieldEvaluator --model <name> [--gold <file>] ...");
            System.exit(2);
        }
        Summary s = run(gold, baseUrl, model, outMd, outJson, limit, concurrency, timeout);
        System.exit(s.total > 0 ? 0 : 1);
    }
}
