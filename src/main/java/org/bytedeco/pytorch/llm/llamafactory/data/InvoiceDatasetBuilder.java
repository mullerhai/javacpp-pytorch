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

import org.bytedeco.pytorch.utils.json.Json;

import java.io.IOException;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * The {@code data/build_dataset.py} counterpart: turns raw document
 * annotations into a LLaMA-Factory-consumable multimodal ShareGPT dataset.
 *
 * <h2>★ What this reproduces (and why each part matters)</h2>
 * <ol>
 *   <li><b>Grouped split by {@code doc_id}.</b> The pages of one invoice must
 *       never land on both sides of the train/eval split — otherwise the
 *       evaluation score is a lie. The split is a <b>hash of the
 *       {@code doc_id}</b>, so it is deterministic and reproducible across
 *       machines (unlike Python's salted {@code hash()}).</li>
 *   <li><b>SHA-1 de-duplication of the first image.</b> Two documents whose
 *       first page has the same content are the same document; keeping both
 *       leaks the eval set into training.</li>
 *   <li><b>Five sample kinds per document</b> — full extraction, header-only,
 *       multi-page merge, multi-turn follow-up and <b>refusal</b>. The last
 *       one is the only sample that teaches the model to answer
 *       {@code null} instead of inventing a field.</li>
 *   <li><b>Strict {@code <image>} accounting.</b> A sample whose tag count
 *       differs from its image count is a guaranteed training failure, so it
 *       is caught here, before the trainer is ever built.</li>
 *   <li><b>{@code dataset_info.json} + {@code stats.json} + {@code eval_gold.json}</b>
 *       are produced alongside, so the training distribution is visible
 *       before the first step.</li>
 * </ol>
 *
 * <pre>{@code
 * InvoiceDatasetBuilder.Result r =
 *     InvoiceDatasetBuilder.builder()
 *         .labels(Path.of("data/raw/labels.jsonl"))
 *         .imageRoot(Path.of("data/raw"))
 *         .outDir(Path.of("data/finetune"))
 *         .evalRatio(0.12)
 *         .build()
 *         .run();
 * System.out.println(r.stats());
 * }</pre>
 */
public final class InvoiceDatasetBuilder {

    // =====================================================================
    //  Constants
    // =====================================================================

    /** The system prompt the reference project uses. */
    public static final String SYSTEM_PROMPT = """
            你是票据结构化抽取引擎，严格按以下规则作答：
            1. 只输出一个 JSON 对象，不要输出任何解释、前缀后缀或 Markdown 代码块。
            2. 字段定义：
               invoice_code: string，发票代码
               invoice_no: string，发票号码
               date: string，开票日期，格式 YYYY-MM-DD
               seller: string，销售方名称
               buyer: string，购买方名称
               currency: string，ISO-4217 币种代码
               subtotal: number，不含税金额，保留两位小数
               tax_amount: number，税额，保留两位小数
               total_amount: number，价税合计，保留两位小数
               item_count: integer，明细行数
            3. 金额只写数字，不带千分位分隔符、不带货币符号。
            4. 图中没有出现的字段一律填 null，严禁猜测或编造。
            5. 用户点名要求哪些字段，就只输出哪些字段。""";

    /** The header (抬头) fields — the subset the "extract_header" task asks for. */
    public static final List<String> HEADER_FIELDS = List.of(
            "invoice_code", "invoice_no", "date", "seller", "buyer", "currency");

    /** Every field. */
    public static final List<String> ALL_FIELDS = List.of(
            "invoice_code", "invoice_no", "date", "seller", "buyer", "currency",
            "subtotal", "tax_amount", "total_amount", "item_count");

    /** The task names. */
    public static final String TASK_EXTRACT_FULL = "extract_full";
    public static final String TASK_EXTRACT_HEADER = "extract_header";
    public static final String TASK_EXTRACT_MULTIPAGE = "extract_multipage";
    public static final String TASK_MULTI_TURN = "multi_turn";
    public static final String TASK_REFUSE_MISSING = "refuse_missing";

    /** The dataset names written into {@code dataset_info.json}. */
    public static final String DATASET_TRAIN = "invoice_sft";
    public static final String DATASET_EVAL = "invoice_eval";

    // =====================================================================
    //  Sample
    // =====================================================================

    /** One derived sample (before it is turned into a ShareGPT record). */
    public static final class Sample {
        /** The task kind. */
        public final String task;
        /** The document id. */
        public final String docId;
        /** The image paths. */
        public final List<String> images;
        /** The conversation turns ({@code role} / {@code content}). */
        public final List<Map<String, Object>> messages;
        /** The gold answer, as a compact JSON string. */
        public final String answer;

        Sample(String task, String docId, List<String> images,
               List<Map<String, Object>> messages, String answer) {
            this.task = task;
            this.docId = docId;
            this.images = List.copyOf(images);
            this.messages = List.copyOf(messages);
            this.answer = answer;
        }
    }

    // =====================================================================
    //  Result
    // =====================================================================

    /** The outcome of a build. */
    public static final class Result {
        /** The training records (ShareGPT rows). */
        public final List<Map<String, Object>> trainRecords;
        /** The evaluation records (ShareGPT rows). */
        public final List<Map<String, Object>> evalRecords;
        /** The gold file content — full conversations + answers, for replay. */
        public final List<Map<String, Object>> goldRecords;
        /** The statistics report. */
        public final Map<String, Object> stats;
        /** The problems found while reading the labels. */
        public final List<String> problems;
        /** The documents dropped because their first image was a duplicate. */
        public final List<String> duplicatesDropped;
        /** The output directory. */
        public final Path outDir;

        Result(List<Map<String, Object>> trainRecords, List<Map<String, Object>> evalRecords,
               List<Map<String, Object>> goldRecords, Map<String, Object> stats,
               List<String> problems, List<String> duplicatesDropped, Path outDir) {
            this.trainRecords = trainRecords;
            this.evalRecords = evalRecords;
            this.goldRecords = goldRecords;
            this.stats = stats;
            this.problems = problems;
            this.duplicatesDropped = duplicatesDropped;
            this.outDir = outDir;
        }

        /** The number of training samples. */
        public int trainSize() { return trainRecords.size(); }

        /** The number of evaluation samples. */
        public int evalSize() { return evalRecords.size(); }

        /** A human-readable summary. */
        public String summary() {
            StringBuilder sb = new StringBuilder();
            sb.append("train  样本 ").append(trainRecords.size())
                    .append("  单据 ").append(stats.get("documents")).append('\n');
            sb.append("eval   样本 ").append(evalRecords.size()).append('\n');
            sb.append("输出目录 ").append(outDir.toAbsolutePath()).append('\n');
            return sb.toString();
        }
    }

    // =====================================================================
    //  Builder
    // =====================================================================

    /** The build configuration. */
    public static final class Builder {
        private Path labels = Path.of("data/raw/labels.jsonl");
        private Path imageRoot = Path.of("data/raw");
        private Path outDir = Path.of("data/finetune");
        private double evalRatio = 0.12;
        private boolean relativeImages = false;
        private String systemPrompt = SYSTEM_PROMPT;

        public Builder labels(Path p) { this.labels = p; return this; }
        public Builder imageRoot(Path p) { this.imageRoot = p; return this; }
        public Builder outDir(Path p) { this.outDir = p; return this; }
        public Builder evalRatio(double v) { this.evalRatio = v; return this; }
        /** Write relative image paths (discouraged — breaks when the CWD changes). */
        public Builder relativeImages(boolean v) { this.relativeImages = v; return this; }
        public Builder systemPrompt(String v) { this.systemPrompt = v; return this; }

        public InvoiceDatasetBuilder build() { return new InvoiceDatasetBuilder(this); }
    }

    public static Builder builder() { return new Builder(); }

    private final Path labels;
    private final Path imageRoot;
    private final Path outDir;
    private final double evalRatio;
    private final boolean relativeImages;
    private final String systemPrompt;

    private InvoiceDatasetBuilder(Builder b) {
        this.labels = Objects.requireNonNull(b.labels, "labels");
        this.imageRoot = Objects.requireNonNull(b.imageRoot, "imageRoot");
        this.outDir = Objects.requireNonNull(b.outDir, "outDir");
        this.evalRatio = b.evalRatio;
        this.relativeImages = b.relativeImages;
        this.systemPrompt = b.systemPrompt;
    }

    // =====================================================================
    //  Run
    // =====================================================================

    /**
     * Runs the whole build.
     *
     * @throws IOException when the labels cannot be read or the output cannot
     *                     be written
     */
    public Result run() throws IOException {
        List<String> problems = new ArrayList<>();
        List<Doc> docs = readLabels(problems);
        System.out.println("[build] 读入单据 " + docs.size() + " 张，问题 " + problems.size() + " 条");
        for (int i = 0; i < Math.min(10, problems.size()); i++) {
            System.out.println("  ! " + problems.get(i));
        }

        List<String> dupReports = new ArrayList<>();
        docs = dedupByImage(docs, dupReports);
        for (int i = 0; i < Math.min(10, dupReports.size()); i++) {
            System.out.println("  ~ 去重丢弃：" + dupReports.get(i));
        }

        // ---- grouped split by doc_id ------------------------------------
        List<Doc> trainDocs = new ArrayList<>();
        List<Doc> evalDocs = new ArrayList<>();
        splitByDoc(docs, evalRatio, trainDocs, evalDocs);
        // Small datasets: keep at least two eval documents.
        if (evalDocs.size() < 2 && trainDocs.size() > 2) {
            List<Doc> moved = new ArrayList<>(trainDocs.subList(trainDocs.size() - 2, trainDocs.size()));
            trainDocs = new ArrayList<>(trainDocs.subList(0, trainDocs.size() - 2));
            evalDocs.addAll(moved);
        }

        // ---- derive the samples ------------------------------------------
        List<Sample> trainSamples = new ArrayList<>();
        List<Sample> evalSamples = new ArrayList<>();
        for (Doc d : trainDocs) trainSamples.addAll(makeSamples(d));
        for (Doc d : evalDocs) {
            // The refusal samples use a different field set, so they are
            // evaluated separately (see the upstream eval harness).
            for (Sample s : makeSamples(d)) {
                if (!TASK_REFUSE_MISSING.equals(s.task)) evalSamples.add(s);
            }
        }

        // ---- strict <image> accounting -----------------------------------
        verify(trainSamples, "train");
        verify(evalSamples, "eval");

        // ---- write the outputs -------------------------------------------
        Files.createDirectories(outDir);
        List<Map<String, Object>> trainRecords = toSharegpt(trainSamples);
        List<Map<String, Object>> evalRecords = toSharegpt(evalSamples);

        Files.writeString(outDir.resolve(DATASET_TRAIN + ".json"),
                pretty(trainRecords), StandardCharsets.UTF_8);
        Files.writeString(outDir.resolve(DATASET_EVAL + ".json"),
                pretty(evalRecords), StandardCharsets.UTF_8);
        Files.writeString(outDir.resolve("dataset_info.json"),
                pretty(datasetInfo()), StandardCharsets.UTF_8);

        List<Map<String, Object>> gold = new ArrayList<>();
        for (Sample s : evalSamples) {
            Map<String, Object> row = new LinkedHashMap<>();
            row.put("doc_id", s.docId);
            row.put("task", s.task);
            row.put("images", new ArrayList<>(s.images));
            row.put("messages", new ArrayList<>(s.messages));
            row.put("answer", s.answer);
            gold.add(row);
        }
        Files.writeString(outDir.resolve("eval_gold.json"),
                pretty(gold), StandardCharsets.UTF_8);

        Map<String, Object> stats = new LinkedHashMap<>();
        stats.put("train", summarize(trainSamples, "train"));
        stats.put("eval", summarize(evalSamples, "eval"));
        Map<String, Object> docStats = new LinkedHashMap<>();
        docStats.put("total", docs.size());
        docStats.put("train", trainDocs.size());
        docStats.put("eval", evalDocs.size());
        stats.put("documents", docStats);
        stats.put("problems", problems);
        stats.put("duplicates_dropped", dupReports);
        Files.writeString(outDir.resolve("stats.json"),
                pretty(stats), StandardCharsets.UTF_8);

        System.out.println("\n== 结果 ==");
        System.out.println(String.format(Locale.ROOT,
                "train  样本 %4d  单据 %3d  图片 %4d  任务分布 %s",
                trainSamples.size(), trainDocs.size(), countImages(trainSamples),
                byTask(trainSamples)));
        System.out.println(String.format(Locale.ROOT,
                "eval   样本 %4d  单据 %3d  图片 %4d  任务分布 %s",
                evalSamples.size(), evalDocs.size(), countImages(evalSamples),
                byTask(evalSamples)));
        System.out.println("输出目录：" + outDir.toAbsolutePath());

        return new Result(trainRecords, evalRecords, gold, stats,
                problems, dupReports, outDir);
    }

    // =====================================================================
    //  Labels
    // =====================================================================

    /** One annotated document. */
    private static final class Doc {
        String docId;
        List<String> images = new ArrayList<>();
        Map<String, Object> fields = new LinkedHashMap<>();
    }

    private List<Doc> readLabels(List<String> problems) throws IOException {
        List<Doc> out = new ArrayList<>();
        if (!Files.isRegularFile(labels)) {
            throw new IOException("labels file not found: " + labels.toAbsolutePath());
        }
        Set<String> seenIds = new LinkedHashSet<>();
        List<String> lines = Files.readAllLines(labels, StandardCharsets.UTF_8);
        for (int i = 0; i < lines.size(); i++) {
            String line = lines.get(i).strip();
            if (line.isEmpty()) continue;
            int lineno = i + 1;
            Object decoded;
            try {
                decoded = Json.decode(line);
            } catch (Throwable t) {
                problems.add("L" + lineno + " JSON 解析失败：" + t.getMessage());
                continue;
            }
            if (!(decoded instanceof Map<?, ?> m)) {
                problems.add("L" + lineno + " 不是 JSON 对象");
                continue;
            }
            @SuppressWarnings("unchecked")
            Map<String, Object> row = (Map<String, Object>) m;
            String docId = str(row.get("doc_id"));
            if (docId.isEmpty()) {
                problems.add("L" + lineno + " 缺少 doc_id");
                continue;
            }
            if (!seenIds.add(docId)) {
                problems.add("L" + lineno + " doc_id 重复：" + docId);
                continue;
            }
            Doc doc = new Doc();
            doc.docId = docId;
            List<String> missing = new ArrayList<>();
            for (Object relObj : listOf(row.get("images"))) {
                String rel = String.valueOf(relObj);
                Path p = imageRoot.resolve(rel).normalize();
                if (Files.exists(p)) doc.images.add(p.toString());
                else missing.add(p.toString());
            }
            if (!missing.isEmpty()) {
                problems.add("L" + lineno + " 图片缺失：" + missing);
                continue;
            }
            if (doc.images.isEmpty()) {
                problems.add("L" + lineno + " 没有图片");
                continue;
            }
            Object fieldsObj = row.get("fields");
            if (fieldsObj instanceof Map<?, ?> fm) {
                @SuppressWarnings("unchecked")
                Map<String, Object> f = (Map<String, Object>) fm;
                doc.fields = new LinkedHashMap<>(f);
            }
            Set<String> need = new LinkedHashSet<>(ALL_FIELDS);
            need.removeAll(doc.fields.keySet());
            if (!need.isEmpty()) {
                problems.add("L" + lineno + " 字段缺失：" + new java.util.TreeSet<>(need));
                continue;
            }
            out.add(doc);
        }
        return out;
    }

    // =====================================================================
    //  De-duplication
    // =====================================================================

    private static List<Doc> dedupByImage(List<Doc> docs, List<String> reports) {
        Map<String, String> seen = new LinkedHashMap<>();
        List<Doc> kept = new ArrayList<>();
        for (Doc d : docs) {
            String h;
            try {
                h = sha1Of(Path.of(d.images.get(0)));
            } catch (IOException e) {
                reports.add(d.docId + " 首图读取失败（" + e.getMessage() + "）");
                continue;
            }
            String prev = seen.get(h);
            if (prev != null) {
                reports.add(d.docId + " 与 " + prev + " 首图内容重复（sha1="
                        + h.substring(0, Math.min(10, h.length())) + "）");
                continue;
            }
            seen.put(h, d.docId);
            kept.add(d);
        }
        return kept;
    }

    /** The SHA-1 of a file, lower-case hex. */
    public static String sha1Of(Path path) throws IOException {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-1");
            try (java.io.InputStream in = Files.newInputStream(path)) {
                byte[] buf = new byte[1 << 20];
                int n;
                while ((n = in.read(buf)) > 0) md.update(buf, 0, n);
            }
            StringBuilder sb = new StringBuilder(40);
            for (byte b : md.digest()) sb.append(String.format("%02x", b));
            return sb.toString();
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IOException("SHA-1 is unavailable", e);
        }
    }

    // =====================================================================
    //  Split
    // =====================================================================

    /**
     * Splits the documents by a hash of their {@code doc_id}.
     *
     * <p>Deterministic across machines and runs — unlike Python's salted
     * {@code hash()}, which would silently reshuffle the split every time
     * the interpreter starts.</p>
     */
    private static void splitByDoc(List<Doc> docs, double ratio,
                                   List<Doc> train, List<Doc> eval) throws IOException {
        int mod = Math.max(2, (int) Math.round(1.0 / Math.max(ratio, 1e-6)));
        for (Doc d : docs) {
            // The whole 160-bit digest is folded into the bucket, exactly like
            // Python's int(hexdigest, 16) % mod — a truncated digest would
            // silently produce a different split.
            java.math.BigInteger h = new java.math.BigInteger(sha1OfString(d.docId), 16);
            int bucket = h.mod(java.math.BigInteger.valueOf(mod)).intValue();
            if (bucket == 0) eval.add(d);
            else train.add(d);
        }
    }

    /** The SHA-1 of a string, lower-case hex. */
    public static String sha1OfString(String s) throws IOException {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-1");
            byte[] d = md.digest(s.getBytes(StandardCharsets.UTF_8));
            StringBuilder sb = new StringBuilder(40);
            for (byte b : d) sb.append(String.format("%02x", b));
            return sb.toString();
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IOException("SHA-1 is unavailable", e);
        }
    }

    // =====================================================================
    //  Sample derivation
    // =====================================================================

    /** Derives the five sample kinds from one document. */
    public List<Sample> makeSamples(Doc doc) {
        Map<String, Object> f = doc.fields;
        String seller = str(f.get("seller"));
        String buyer = str(f.get("buyer"));
        String total = money(f.get("total_amount"));
        List<Sample> out = new ArrayList<>();
        List<String> images = doc.images;

        // ① Full extraction (single-page documents only).
        if (images.size() == 1) {
            out.add(new Sample(TASK_EXTRACT_FULL, doc.docId, images,
                    List.of(
                            turn("user", "<image>\n请抽取这张发票的全部字段，按 schema 输出 JSON。"),
                            turn("assistant", dumps(pick(f, ALL_FIELDS)))),
                    dumps(pick(f, ALL_FIELDS))));
        }

        // ② Header-only extraction — trains "answer only what was asked".
        out.add(new Sample(TASK_EXTRACT_HEADER, doc.docId, images.subList(0, 1),
                List.of(
                        turn("user", "<image>\n这是发票的第 1 页。只抽取抬头字段"
                                + "（invoice_code、invoice_no、date、seller、buyer、currency），输出 JSON。"),
                        turn("assistant", dumps(pick(f, HEADER_FIELDS)))),
                dumps(pick(f, HEADER_FIELDS))));

        // ③ Multi-page merge.
        if (images.size() >= 2) {
            out.add(new Sample(TASK_EXTRACT_MULTIPAGE, doc.docId, images.subList(0, 2),
                    List.of(
                            turn("user", "<image><image>\n这是同一张发票的第 1 页和第 2 页，"
                                    + "请合并两页信息，抽取全部字段并输出 JSON。"),
                            turn("assistant", dumps(pick(f, ALL_FIELDS)))),
                    dumps(pick(f, ALL_FIELDS))));

            // ④ Multi-turn follow-up: the first turn is prose, the second asks for JSON.
            out.add(new Sample(TASK_MULTI_TURN, doc.docId, images.subList(0, 2),
                    List.of(
                            turn("user", "<image><image>\n这张发票是由哪家公司开给哪家公司的？"
                                    + "价税合计是多少？用一句话回答。"),
                            turn("assistant", "由" + seller + "开给" + buyer
                                    + "，价税合计 " + total + " 元。"),
                            turn("user", "把这张发票的全部字段用 JSON 输出。"),
                            turn("assistant", dumps(pick(f, ALL_FIELDS)))),
                    dumps(pick(f, ALL_FIELDS))));
        }

        // ⑤ Refusal — the only sample that teaches the model to answer null.
        Map<String, Object> nulls = new LinkedHashMap<>();
        nulls.put("po_number", null);
        nulls.put("purchaser", null);
        out.add(new Sample(TASK_REFUSE_MISSING, doc.docId, images.subList(0, 1),
                List.of(
                        turn("user", "<image>\n这张单据上有没有采购订单号（po_number）"
                                + "和采购人（purchaser）？按 JSON 输出这两个字段。"),
                        turn("assistant", dumps(nulls))),
                dumps(nulls)));
        return out;
    }

    /** Picks the given keys from the field map, keeping missing keys as {@code null}. */
    static Map<String, Object> pick(Map<String, Object> fields, List<String> keys) {
        Map<String, Object> out = new LinkedHashMap<>();
        for (String k : keys) out.put(k, fields.get(k));
        return out;
    }

    private static Map<String, Object> turn(String role, String content) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("role", role);
        m.put("content", content);
        return m;
    }

    /** A compact JSON dump (no spaces, no escaping of non-ASCII). */
    static String dumps(Map<String, Object> m) {
        // Json.encode is already compact and keeps UTF-8 characters as-is.
        return Json.encode(m);
    }

    /**
     * A pretty JSON dump with 2-space indentation — the same layout the
     * reference script produces, so the files diff cleanly against it.
     */
    static String pretty(Object value) {
        StringBuilder sb = new StringBuilder(1024);
        pretty(sb, value, 0);
        sb.append('\n');
        return sb.toString();
    }

    private static void pretty(StringBuilder sb, Object value, int depth) {
        String pad = "  ".repeat(depth);
        String pad2 = "  ".repeat(depth + 1);
        if (value instanceof Map<?, ?> map) {
            if (map.isEmpty()) { sb.append("{}"); return; }
            sb.append("{\n");
            boolean first = true;
            for (Map.Entry<?, ?> e : map.entrySet()) {
                if (!first) sb.append(",\n");
                first = false;
                sb.append(pad2).append('"').append(Json.escape(String.valueOf(e.getKey()))).append("\": ");
                pretty(sb, e.getValue(), depth + 1);
            }
            sb.append('\n').append(pad).append('}');
        } else if (value instanceof Collection<?> col) {
            if (col.isEmpty()) { sb.append("[]"); return; }
            sb.append("[\n");
            boolean first = true;
            for (Object o : col) {
                if (!first) sb.append(",\n");
                first = false;
                sb.append(pad2);
                pretty(sb, o, depth + 1);
            }
            sb.append('\n').append(pad).append(']');
        } else if (value instanceof String str) {
            sb.append('"').append(Json.escape(str)).append('"');
        } else if (value instanceof Boolean b) {
            sb.append(b ? "true" : "false");
        } else if (value instanceof Number n) {
            sb.append(n.toString());
        } else if (value == null) {
            sb.append("null");
        } else {
            sb.append('"').append(Json.escape(String.valueOf(value))).append('"');
        }
    }

    /** Formats a money value with exactly two decimals. */
    static String money(Object v) {
        if (v == null) return "0.00";
        try {
            return new BigDecimal(String.valueOf(v)).setScale(2, RoundingMode.HALF_UP).toPlainString();
        } catch (NumberFormatException e) {
            return String.valueOf(v);
        }
    }

    // =====================================================================
    //  Verification / conversion
    // =====================================================================

    /** Verifies that the {@code <image>} tag count matches the image count. */
    public static void verify(List<Sample> samples, String where) {
        for (Sample s : samples) {
            int nTag = 0;
            for (Map<String, Object> m : s.messages) {
                nTag += countOccurrences(str(m.get("content")), "<image>");
            }
            if (nTag != s.images.size()) {
                throw new IllegalStateException(
                        "[" + where + "] " + s.docId + "/" + s.task + " 的 <image> 标签 "
                        + nTag + " 个，但 images 有 " + s.images.size()
                        + " 张，训练时会直接报错。");
            }
        }
    }

    /** Converts the samples into ShareGPT records. */
    public List<Map<String, Object>> toSharegpt(List<Sample> samples) {
        List<Map<String, Object>> records = new ArrayList<>(samples.size());
        for (Sample s : samples) {
            List<String> imgs = new ArrayList<>(s.images.size());
            for (String i : s.images) {
                imgs.add(relativeImages ? relativize(i) : i);
            }
            Map<String, Object> rec = new LinkedHashMap<>();
            rec.put("messages", new ArrayList<>(s.messages));
            rec.put("images", imgs);
            rec.put("system", systemPrompt);
            records.add(rec);
        }
        return records;
    }

    private String relativize(String absolute) {
        try {
            Path base = outDir.toAbsolutePath().normalize();
            Path p = Path.of(absolute).toAbsolutePath().normalize();
            return base.relativize(p).toString();
        } catch (IllegalArgumentException e) {
            return absolute;
        }
    }

    /** The {@code dataset_info.json} content. */
    public static Map<String, Object> datasetInfo() {
        Map<String, Object> info = new LinkedHashMap<>();
        info.put(DATASET_TRAIN, datasetSpec(DATASET_TRAIN + ".json"));
        info.put(DATASET_EVAL, datasetSpec(DATASET_EVAL + ".json"));
        return info;
    }

    private static Map<String, Object> datasetSpec(String fileName) {
        Map<String, Object> spec = new LinkedHashMap<>();
        spec.put("file_name", fileName);
        spec.put("formatting", "sharegpt");
        Map<String, Object> columns = new LinkedHashMap<>();
        columns.put("messages", "messages");
        columns.put("images", "images");
        columns.put("system", "system");
        spec.put("columns", columns);
        Map<String, Object> tags = new LinkedHashMap<>();
        tags.put("role_tag", "role");
        tags.put("content_tag", "content");
        tags.put("user_tag", "user");
        tags.put("assistant_tag", "assistant");
        tags.put("system_tag", "system");
        spec.put("tags", tags);
        return spec;
    }

    // =====================================================================
    //  Stats
    // =====================================================================

    private static Map<String, Object> summarize(List<Sample> samples, String name) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("split", name);
        m.put("samples", samples.size());
        m.put("by_task", byTask(samples));
        Set<String> docs = new LinkedHashSet<>();
        for (Sample s : samples) docs.add(s.docId);
        m.put("docs", docs.size());
        int total = 0;
        int max = 0;
        long lens = 0;
        int maxLen = 0;
        for (Sample s : samples) {
            total += s.images.size();
            max = Math.max(max, s.images.size());
            int len = s.answer.length();
            lens += len;
            maxLen = Math.max(maxLen, len);
        }
        m.put("images_total", total);
        m.put("images_per_sample_avg", samples.isEmpty() ? 0 : round2((double) total / samples.size()));
        m.put("images_per_sample_max", max);
        m.put("answer_chars_avg", samples.isEmpty() ? 0 : round1((double) lens / samples.size()));
        m.put("answer_chars_max", maxLen);
        return m;
    }

    private static Map<String, Object> byTask(List<Sample> samples) {
        // LinkedHashMap preserves first-appearance order, exactly like Python's
        // Counter — so the stats file diffs cleanly against the reference.
        Map<String, Object> m = new LinkedHashMap<>();
        for (Sample s : samples) {
            Object cur = m.get(s.task);
            int n = (cur instanceof Integer i) ? i : 0;
            m.put(s.task, n + 1);
        }
        return m;
    }

    private static int countImages(List<Sample> samples) {
        int n = 0;
        for (Sample s : samples) n += s.images.size();
        return n;
    }

    // =====================================================================
    //  Helpers
    // =====================================================================

    private static String str(Object o) { return o == null ? "" : String.valueOf(o); }

    private static List<Object> listOf(Object o) {
        if (o instanceof List<?> l) return new ArrayList<>(l);
        if (o == null) return List.of();
        return List.of(o);
    }

    private static int countOccurrences(String haystack, String needle) {
        if (haystack == null || needle == null || needle.isEmpty()) return 0;
        int n = 0;
        int i = haystack.indexOf(needle);
        while (i >= 0) {
            n++;
            i = haystack.indexOf(needle, i + needle.length());
        }
        return n;
    }

    private static double round1(double v) { return Math.round(v * 10.0) / 10.0; }
    private static double round2(double v) { return Math.round(v * 100.0) / 100.0; }

    // =====================================================================
    //  CLI
    // =====================================================================

    /**
     * The command-line entry point.
     *
     * <pre>
     * java ... InvoiceDatasetBuilder [--labels &lt;f&gt;] [--image-root &lt;d&gt;]
     *                                  [--out-dir &lt;d&gt;] [--eval-ratio 0.12]
     *                                  [--relative-images]
     * </pre>
     */
    public static void main(String[] args) throws IOException {
        Builder b = builder();
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--labels" -> b.labels(Path.of(args[++i]));
                case "--image-root" -> b.imageRoot(Path.of(args[++i]));
                case "--out-dir" -> b.outDir(Path.of(args[++i]));
                case "--eval-ratio" -> b.evalRatio(Double.parseDouble(args[++i]));
                case "--relative-images" -> b.relativeImages(true);
                default -> { /* ignore */ }
            }
        }
        Result r = b.build().run();
        if (!r.problems.isEmpty()) {
            System.out.println("[build] " + r.problems.size() + " 条问题需要人工确认");
        }
    }
}
