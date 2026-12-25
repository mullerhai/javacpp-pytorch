/*
 * ★ 四格式 × 110 题真实对话推理评测 worker ★
 *
 * 目的：把「四种模型文件格式」都跑成**真实生成**（不是只比对字节）：
 *
 *   safetensors : 加载 .safetensors 产物 + 重建模型骨架 → eager 真实生成
 *   gguf        : 项目自研 llamacpp 加载 .gguf → KV cache 增量解码生成
 *   onnx        : onnxruntime 加载 .onnx → 逐 token 生成
 *   aoti        : AOTIModelPackageLoader 加载 .pt2 → 逐 token 生成
 *
 * 每个格式都必须：
 *   1. 加载对应的 **tokenizer**（从原始模型目录）
 *   2. 用 **chat template** 拼 prompt（Qwen3 / DeepSeek-R1 关思考模式）
 *   3. **真实生成** max_new 个 token 并解码成中文
 *   4. 计算 Recall@4 / NDCG@4 / MRR / Hit Rate
 *
 * 用法：
 *   java ... FormatMatrixEvalWorker <format> <modelDir> <artifactDir> [qaLimit] [maxNew] [ckptTsv]
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.llamacpp.GgufModelLoader;
import org.bytedeco.pytorch.llm.llamacpp.LlamaModel;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;

import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

public final class FormatMatrixEvalWorker {

    /** 每题的评测结果写一行：题号 / recall / ndcg / mrr / hit / 摘要。 */
    public static final class Recorder {
        private final BufferedWriter w;
        private final int startAt;

        Recorder(Path ckpt, int startAt) throws Exception {
            this.startAt = startAt;
            if (ckpt == null) {
                this.w = null;
                return;
            }
            if (ckpt.getParent() != null) Files.createDirectories(ckpt.getParent());
            this.w = Files.newBufferedWriter(ckpt, StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        }

        void record(int idx, double recall, double ndcg, double mrr,
                    boolean hit, String snippet) throws Exception {
            if (w == null) return;
            if (idx < startAt) return;
            String s = snippet == null ? "" : snippet.replace("\t", " ").replace("\n", " ");
            if (s.length() > 200) s = s.substring(0, 200);
            w.write(String.format("%d\t%.6f\t%.6f\t%.6f\t%d\t%s%n",
                    idx, recall, ndcg, mrr, hit ? 1 : 0, s));
            w.flush();
        }

        void close() {
            if (w != null) {
                try { w.flush(); w.close(); } catch (Exception ignored) { }
            }
        }
    }

    /** ★ 全局推理设备："mps" 或 "cpu"。★ */
    static String DEV = "cpu";

    /** 把 DEV 转成 torch::Device。 */
    static org.bytedeco.pytorch.Device devObj() {
        if ("mps".equals(DEV)) {
            return new org.bytedeco.pytorch.Device(
                    org.bytedeco.pytorch.global.torch.kMPS());
        }
        return new org.bytedeco.pytorch.Device(
                org.bytedeco.pytorch.global.torch.kCPU());
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            System.err.println("usage: FormatMatrixEvalWorker <format> <modelDir> <artifactDir> "
                    + "[qaLimit] [maxNew] [ckptTsv]");
            System.exit(2);
        }
        String fmt = args[0];
        Path modelDir = Path.of(args[1]);
        Path artifactDir = Path.of(args[2]);
        int qaLimit = args.length > 3 ? Integer.parseInt(args[3]) : 110;
        int maxNew = args.length > 4 ? Integer.parseInt(args[4]) : 48;
        Path ckptPath = args.length > 5 ? Path.of(args[5]) : null;
        String device = args.length > 6 ? args[6] : "cpu";
        DEV = device;
        if ("mps".equals(device) && !org.bytedeco.pytorch.global.torch.is_available()) {
            System.out.println("  ✗ MPS 不可用，回退到 cpu");
            DEV = "cpu";
        }

        System.out.println("==================================================");
        System.out.println(" 格式评测: " + fmt);
        System.out.println(" 模型目录: " + modelDir);
        System.out.println(" 产物目录: " + artifactDir);
        System.out.println(" 推理设备: " + DEV);
        System.out.println("==================================================");

        // ---------- 1) 分词器 + chat template ----------
        FastTokenizer tok = FastTokenizer.fromDirectory(modelDir);
        ChatTemplate ct = ChatTemplate.detect(modelDir, null);
        if (ct == null) {
            ct = ChatTemplate.detectByModelName(modelDir.getFileName().toString());
        }
        if (ct != null) {
            ct.disableThinking(true);
        }
        System.out.println("  ✓ tokenizer vocab=" + tok.vocabSize()
                + ", chatTemplate=" + (ct != null ? "present(thinking off)" : "无"));

        // ---------- 2) 断点续跑 ----------
        //
        // ★ 为什么需要 ★：16GB 机器上长时间推理会被内核 OOM kill，
        //   被杀后从头跑会浪费几十分钟。每题写一行 tsv，重跑接着来。
        int startAt = 0;
        MultiBackendEval.Eval resumed = new MultiBackendEval.Eval();
        if (ckptPath != null && Files.exists(ckptPath)) {
            for (String line : Files.readAllLines(ckptPath)) {
                String[] p = line.split("\t");
                if (p.length < 6) continue;
                try {
                    int idx = Integer.parseInt(p[0]);
                    resumed.add(Double.parseDouble(p[1]), Double.parseDouble(p[2]),
                            Double.parseDouble(p[3]), "1".equals(p[4]), List.of());
                    startAt = Math.max(startAt, idx + 1);
                } catch (NumberFormatException ignored) { }
            }
            if (startAt > 0) {
                System.out.println("  ✓ 断点续跑：从第 " + (startAt + 1) + " 题继续"
                        + "（已有 " + resumed.n + " 题）");
            }
        }
        Recorder rec = new Recorder(ckptPath, startAt);

        long t0 = System.currentTimeMillis();
        MultiBackendEval.Eval eval = resumed;
        String detail;

        try {
            switch (fmt) {
                case "safetensors":
                    detail = evalSafetensors(modelDir, artifactDir, tok, ct, eval,
                            qaLimit, maxNew, startAt, rec);
                    break;
                case "gguf":
                    detail = evalGguf(artifactDir, tok, ct, eval, qaLimit, maxNew, startAt, rec);
                    break;
                case "onnx":
                    detail = evalOnnx(artifactDir, tok, ct, eval, qaLimit, maxNew, startAt, rec);
                    break;
                case "aoti":
                    detail = evalAoti(artifactDir, tok, ct, eval, qaLimit, maxNew, startAt, rec);
                    break;
                default:
                    System.err.println("unknown format: " + fmt);
                    System.exit(2);
                    return;
            }
        } finally {
            rec.close();
        }

        long ms = System.currentTimeMillis() - t0;
        System.out.println();
        System.out.println("=== 格式 " + fmt + " 评测汇总 ===");
        System.out.println("  " + detail);
        System.out.println("  耗时 " + ms + " ms");
        System.out.println("RESULT " + MultiBackendEval.resultJson(fmt, eval, detail, ms));
    }

    // ==================================================================
    // safetensors：产物权重 + 原始骨架 → eager 真实生成
    // ==================================================================
    private static String evalSafetensors(Path modelDir, Path artifactDir,
                                          FastTokenizer tok, ChatTemplate ct,
                                          MultiBackendEval.Eval eval,
                                          int qaLimit, int maxNew,
                                          int startAt, Recorder rec) throws Exception {
        Path stFile = findFile(artifactDir, ".safetensors");
        if (stFile == null) {
            throw new IllegalStateException("产物目录里没有 .safetensors: " + artifactDir);
        }
        // ★ 把产物目录里的权重**复制**到影子目录里，
        //   让 AutoModelForCausalLM 能按「标准 HF 布局」加载 ——
        //   这样加载路径和原生模型完全一致，
        //   唯一区别是权重来自 safetensors 产物。★
        Path shadow = Files.createTempDirectory("st_eval_");
        try {
            copyIfExists(modelDir.resolve("config.json"), shadow.resolve("config.json"));
            copyIfExists(modelDir.resolve("generation_config.json"), shadow.resolve("generation_config.json"));
            copyIfExists(modelDir.resolve("tokenizer.json"), shadow.resolve("tokenizer.json"));
            copyIfExists(modelDir.resolve("tokenizer_config.json"), shadow.resolve("tokenizer_config.json"));
            copyIfExists(modelDir.resolve("vocab.json"), shadow.resolve("vocab.json"));
            copyIfExists(modelDir.resolve("merges.txt"), shadow.resolve("merges.txt"));
            try (var s = Files.list(artifactDir)) {
                for (Path p : s.sorted().toList()) {
                    String n = p.getFileName().toString();
                    if (n.endsWith(".safetensors") || n.endsWith(".safetensors.index.json")) {
                        Files.copy(p, shadow.resolve(n));
                    }
                }
            }
            System.out.println("  ✓ 产物权重已就位: " + stFile.getFileName());

            AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
            if ("mps".equals(DEV)) {
                lopt.device("mps");
            }
            AutoModelForCausalLM.Bundle bundle =
                    AutoModelForCausalLM.fromDirectory(shadow, lopt);
            bundle.model().eval();
            try {
                org.bytedeco.pytorch.TensorVector ps = bundle.model().parameters();
                if (ps != null && !ps.isNull() && ps.size() > 0) {
                    System.out.println("  ✓ 权重设备 = " + ps.get(0).device());
                }
            } catch (Throwable ignored) { }
            PretrainedConfig cfg = bundle.config();
            System.out.println("  ✓ safetensors 加载成功 arch=" + cfg.modelType()
                    + " L=" + cfg.numHiddenLayers() + " H=" + cfg.hiddenSize());

            int nLayer = cfg.numHiddenLayers();
            int nCacheHeads = cfg.numAttentionHeads();
            int headDim = cfg.headDim() > 0 ? cfg.headDim()
                    : cfg.hiddenSize() / Math.max(1, cfg.numAttentionHeads());

            int limit = Math.min(qaLimit, MultiBackendEval.QA.length);
            for (int i = startAt; i < limit; i++) {
                String[] row = MultiBackendEval.QA[i];
                try {
                    String prompt = ct != null
                            ? ct.applyPrompt(List.of(Map.of("role", "user", "content", row[1])), true)
                            : row[1];
                    int[] ids = tok.encode(prompt, false).ids();
                    int[] gen = greedyCached(bundle.model(), ids, maxNew, nLayer, nCacheHeads, headDim);
                    String text = MultiBackendEval.stripThink(tok.decode(gen, true));
                    double[] m = MultiBackendEval.rankMetrics(text, row[2].split(","));
                    eval.add(m[0], m[1], m[2], m[3] > 0,
                            Arrays.stream(gen).limit(5).boxed().toList());
                    String sn = brief(text);
                    rec.record(i, m[0], m[1], m[2], m[3] > 0, sn);
                    System.out.printf("  [safetensors] %d/%d %s %s | %s%n",
                            eval.n, limit, row[0], m[3] > 0 ? "✓命中" : "✗未中", sn);
                    System.out.flush();
                } catch (Throwable t) {
                    eval.add(0, 0, 0, false, List.of());
                    rec.record(i, 0, 0, 0, false, "<失败: " + shortErr(t) + ">");
                    System.out.printf("  [safetensors] %d/%d %s ✗失败 | %s%n",
                            eval.n, limit, row[0], shortErr(t));
                    System.out.flush();
                }
            }
            return "safetensors 产物 → 骨架重建 → eager(KV cache) 生成, " + eval.summary();
        } finally {
            deleteTree(shadow);
        }
    }

    // ==================================================================
    // gguf：项目自研 llamacpp
    // ==================================================================
    private static String evalGguf(Path artifactDir, FastTokenizer tok, ChatTemplate ct,
                                   MultiBackendEval.Eval eval, int qaLimit, int maxNew,
                                   int startAt, Recorder rec) throws Exception {
        Path ggufFile = findFile(artifactDir, ".gguf");
        if (ggufFile == null) {
            throw new IllegalStateException("产物目录里没有 .gguf: " + artifactDir);
        }
        System.out.println("  ✓ GGUF: " + ggufFile.getFileName()
                + " (" + Files.size(ggufFile) / 1024 / 1024 + " MB)");
        LlamaModel lm = GgufModelLoader.load(ggufFile.toFile(), true)
                .floatCacheBudget(48L * 1024L * 1024L);
        if ("mps".equals(DEV)) {
            // ★ MPS 路径：GGUF 权重搬到 GPU，用 torch 算子做增量解码 ★
            MultiBackendEval.Eval e = MultiBackendEval.evalQuestionsGgufTorch(
                    lm, tok, ct, qaLimit, maxNew, devObj());
            eval.merge(e);
            return "GGUF 产物 → 项目自研 llamacpp(MPS torch 路径) 增量解码, " + eval.summary();
        }
        MultiBackendEval.Eval e = MultiBackendEval.evalQuestionsGgufPublic(
                lm, tok, ct, qaLimit, maxNew);
        eval.merge(e);
        return "GGUF 产物 → 项目自研 llamacpp 增量解码, " + eval.summary();
    }

    // ==================================================================
    // onnx：onnxruntime
    // ==================================================================
    private static String evalOnnx(Path artifactDir, FastTokenizer tok, ChatTemplate ct,
                                   MultiBackendEval.Eval eval, int qaLimit, int maxNew,
                                   int startAt, Recorder rec) throws Exception {
        Path onnxFile = findFile(artifactDir, ".onnx");
        if (onnxFile == null) {
            throw new IllegalStateException("产物目录里没有 .onnx: " + artifactDir);
        }
        System.out.println("  ✓ ONNX: " + onnxFile.getFileName()
                + " (" + Files.size(onnxFile) / 1024 + " KB)");
        // ★ 设备选择 ★
        //
        // ONNX Runtime 在 macOS 上唯一能吃 GPU 的路径是 CoreML EP
        // （Neural Engine / GPU）；MPS 不参与 ORT 计算。
        org.bytedeco.pytorch.nn.options.ONNXOptions oopt =
                new org.bytedeco.pytorch.nn.options.ONNXOptions();
        if ("mps".equals(DEV)) {
            oopt.addProvider("CoreMLExecutionProvider");
            System.out.println("  ✓ ONNX 执行后端: CoreMLExecutionProvider (Apple GPU)");
        }
        try (ONNXSession sess = ONNXSession.load(onnxFile, oopt)) {
            MultiBackendEval.Eval e = MultiBackendEval.evalQuestionsOnnxPublic(
                    sess, tok, ct, qaLimit, maxNew);
            eval.merge(e);
            return "ONNX 产物 → onnxruntime 逐 token 生成, " + eval.summary();
        }
    }

    // ==================================================================
    // aoti：AOTIModelPackageLoader
    // ==================================================================
    private static String evalAoti(Path artifactDir, FastTokenizer tok, ChatTemplate ct,
                                   MultiBackendEval.Eval eval, int qaLimit, int maxNew,
                                   int startAt, Recorder rec) throws Exception {
        Path pt2 = findFile(artifactDir, ".pt2");
        if (pt2 == null) {
            throw new IllegalStateException("产物目录里没有 .pt2: " + artifactDir);
        }
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        System.out.println("  ✓ AOTI: " + pt2.getFileName()
                + " (" + Files.size(pt2) / 1024 / 1024 + " MB)");

        final org.bytedeco.pytorch.inductor.AOTIModelPackageLoader loader =
                new org.bytedeco.pytorch.inductor.AOTIModelPackageLoader(
                        pt2.toAbsolutePath().toString(), modelName, false, 1L, (byte) -1, false);

        int limit = Math.min(qaLimit, MultiBackendEval.QA.length);
        for (int i = startAt; i < limit; i++) {
            String[] row = MultiBackendEval.QA[i];
            try {
                String prompt = ct != null
                        ? ct.applyPrompt(List.of(Map.of("role", "user", "content", row[1])), true)
                        : row[1];
                int[] promptIds = tok.encode(prompt, false).ids();
                int[] gen = generateAoti(loader, promptIds, maxNew);
                String text = MultiBackendEval.stripThink(tok.decode(gen, true));
                double[] m = MultiBackendEval.rankMetrics(text, row[2].split(","));
                eval.add(m[0], m[1], m[2], m[3] > 0,
                        Arrays.stream(gen).limit(5).boxed().toList());
                String sn = brief(text);
                rec.record(i, m[0], m[1], m[2], m[3] > 0, sn);
                System.out.printf("  [aoti] %d/%d %s %s | %s%n",
                        eval.n, limit, row[0], m[3] > 0 ? "✓命中" : "✗未中", sn);
                System.out.flush();
            } catch (Throwable t) {
                eval.add(0, 0, 0, false, List.of());
                rec.record(i, 0, 0, 0, false, "<失败: " + shortErr(t) + ">");
                System.out.printf("  [aoti] %d/%d %s ✗失败 | %s%n",
                        eval.n, limit, row[0], shortErr(t));
                System.out.flush();
            }
        }
        return "AOTI 产物 → AOTIModelPackageLoader 逐 token 生成, " + eval.summary();
    }

    // ---------------- AOTI 贪心生成 ----------------
    private static int[] generateAoti(
            org.bytedeco.pytorch.inductor.AOTIModelPackageLoader loader,
            int[] promptIds, int maxNew) {
        List<Integer> cur = new ArrayList<>();
        for (int id : promptIds) cur.add(id);

        TensorVector in = new TensorVector();
        in.push_back(buildIds(toArray(cur)));
        Tensor logits = loader.run(in).get(0);

        List<Integer> gen = new ArrayList<>();
        for (int step = 0; step < maxNew; step++) {
            int next = argmaxLast(logits);
            gen.add(next);
            if (next == 151645 || next == 151643) break;
            cur.add(next);
            if (step == maxNew - 1) break;
            TensorVector in2 = new TensorVector();
            in2.push_back(buildIds(toArray(cur)));
            logits = loader.run(in2).get(0);
        }
        int[] r = new int[gen.size()];
        for (int i = 0; i < r.length; i++) r[i] = gen.get(i);
        return r;
    }

    // ==================================================================
    // eager 贪心生成（走 forwardCached，自带 KV cache）
    //
    // ★ 与 HFGenerator.generate 的区别 ★：HFGenerator 那条路径在 bf16
    // 模型上每步只吐 1~3 个字（退化成复读输入）；forwardCached 是
    // 项目里已验证正确的增量解码路径。
    // ==================================================================
    static int[] greedyCached(Module model, int[] promptIds, int maxNew,
                              int nLayer, int nCacheHeads, int headDim) {
        int B = 1;
        Tensor[] pastKs = new Tensor[nLayer];
        Tensor[] pastVs = new Tensor[nLayer];
        for (int l = 0; l < nLayer; l++) {
            pastKs[l] = zeros(new long[]{B, nCacheHeads, 0, headDim});
            pastVs[l] = zeros(new long[]{B, nCacheHeads, 0, headDim});
        }
        List<Integer> cur = new ArrayList<>();
        for (int id : promptIds) cur.add(id);
        int[] gen = new int[maxNew];
        int n = 0;
        long pos = 0;
        for (int step = 0; step < maxNew; step++) {
            int[] feed = cur.stream().mapToInt(Integer::intValue).toArray();
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult res =
                    cachedForward(model, buildIds(feed), pos, pastKs, pastVs);
            for (int l = 0; l < nLayer; l++) {
                pastKs[l] = catDim2(pastKs[l], res.newKs[l]);
                pastVs[l] = catDim2(pastVs[l], res.newVs[l]);
            }
            pos += feed.length;
            int next = argmaxLast(res.hidden());
            gen[n++] = next;
            if (next == 151643 || next == 151645) break;
            cur.clear();
            cur.add(next);
        }
        return Arrays.copyOf(gen, n);
    }

    static org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult cachedForward(
            Module model, Tensor ids, long pos, Tensor[] pastKs, Tensor[] pastVs) {
        if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM q) {
            return q.forwardCached(ids, pos, pastKs, pastVs);
        }
        if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM q) {
            return q.forwardCached(ids, pos, pastKs, pastVs);
        }
        if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM q) {
            return q.forwardCached(ids, pos, pastKs, pastVs);
        }
        if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM q) {
            return q.forwardCached(ids, pos, pastKs, pastVs);
        }
        throw new UnsupportedOperationException(
                "不支持的模型架构（无 forwardCached）: " + model.getClass().getName());
    }

    static Tensor catDim2(Tensor a, Tensor b) {
        if (a == null || !a.defined() || a.size(2) == 0) return b;
        if (b == null || !b.defined() || b.size(2) == 0) return a;
        return org.bytedeco.pytorch.global.torch.cat(new TensorVector(a, b), 2);
    }

    static Tensor zeros(long[] shape) {
        // ★ KV cache 的空张量必须建在推理设备上 ★
        org.bytedeco.pytorch.TensorOptions opt =
                new org.bytedeco.pytorch.TensorOptions()
                        .device(new org.bytedeco.pytorch.DeviceOptional(devObj()))
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Float));
        return org.bytedeco.pytorch.global.torch.zeros(shape, opt);
    }

    // ==================================================================
    // 工具
    // ==================================================================
    static Path findFile(Path dir, String suffix) throws Exception {
        if (!Files.isDirectory(dir)) return null;
        List<Path> hits = new ArrayList<>();
        try (var s = Files.list(dir)) {
            for (Path p : s.sorted().toList()) {
                if (p.getFileName().toString().endsWith(suffix)) hits.add(p);
            }
        }
        if (hits.isEmpty()) return null;
        for (Path p : hits) {
            if (!p.getFileName().toString().contains("index")) return p;
        }
        return hits.get(0);
    }

    static void copyIfExists(Path src, Path dst) throws Exception {
        if (Files.exists(src)) Files.copy(src, dst);
    }

    static void deleteTree(Path dir) {
        if (dir == null || !Files.exists(dir)) return;
        try (var s = Files.walk(dir)) {
            s.sorted(Comparator.reverseOrder()).forEach(p -> {
                try { Files.deleteIfExists(p); } catch (Exception ignored) { }
            });
        } catch (Exception ignored) { }
    }

    static int[] toArray(List<Integer> l) {
        int[] r = new int[l.size()];
        for (int i = 0; i < r.length; i++) r[i] = l.get(i);
        return r;
    }

    static Tensor buildIds(int[] ids) {
        long[] l = new long[ids.length];
        for (int i = 0; i < ids.length; i++) l[i] = ids[i];
        // ★ 输入 token ids 必须建在推理设备上（否则 MPS 报
        //   "Passed CPU tensor to MPS op"）★
        org.bytedeco.pytorch.TensorOptions opt =
                new org.bytedeco.pytorch.TensorOptions()
                        .device(new org.bytedeco.pytorch.DeviceOptional(devObj()))
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Long));
        return org.bytedeco.pytorch.global.torch.tensor(l, opt)
                .reshape(new long[]{1, ids.length});
    }

    static int argmaxLast(Tensor logits) {
        long T = logits.size(1);
        Tensor row = logits.select(1, T - 1).select(0, 0);
        if (row.scalar_type() != org.bytedeco.pytorch.global.torch.ScalarType.Float) {
            row = row.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        }
        float[] data = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(row);
        int best = 0;
        for (int v = 1; v < data.length; v++) {
            if (data[v] > data[best]) best = v;
        }
        return best;
    }

    static String brief(String text) {
        String s = text.replace("\n", " ").trim();
        if (s.length() > 60) s = s.substring(0, 60) + "…";
        return s;
    }

    static String shortErr(Throwable t) {
        Throwable c = t;
        while (c.getCause() != null && c.getCause() != c) c = c.getCause();
        String m = c.getMessage();
        if (m == null) m = c.getClass().getSimpleName();
        if (m.length() > 140) m = m.substring(0, 140) + "…";
        return c.getClass().getSimpleName() + ": " + m;
    }
}
