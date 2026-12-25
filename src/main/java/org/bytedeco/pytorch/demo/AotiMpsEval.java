/*
 * AOTI · MPS 加速 —— 加载已导出的 .pt2，做 110 题真实对话推理评测。
 *
 * 与 AotiMpsExportAndEval 的区别：
 *   前者 = 导出 + 评测 一体（导出走 JNI 的 AOTIExporter，需要重编 dylib）；
 *   本类 = **只加载已导出的 .pt2** 并评测，导出由独立的
 *          /tmp/aoti_export_cli（直接 include 项目自己的
 *          aoti_export_impl.h）完成 —— 两者内存隔离，避免 JVM 堆叠加。
 *
 * 两条加载路径都试：
 *   a) AOTIModelPackageLoader      —— 走 .pt2 包，按 metadata 的
 *                                    AOTI_DEVICE_KEY 选 runner（"mps"）
 *   b) AOTIModelContainerRunnerMps  —— 直接吃解压出来的 .so
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.inductor.AOTIModelContainerRunnerMps;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

public final class AotiMpsEval {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path pt2 = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/genaoti_mps/Qwen__Qwen3-0.6B/Qwen__Qwen3_0_6B_mps.pt2");
        Path workDir = Path.of(args.length > 2 ? args[2]
                : "/Volumes/helen/tools/genaoti_mps/Qwen__Qwen3-0.6B/unpacked");
        int qaLimit = args.length > 3 ? Integer.parseInt(args[3]) : 110;
        int maxNew = args.length > 4 ? Integer.parseInt(args[4]) : 48;

        // ---------- 1) 分词器 + chat template ----------
        System.out.println("=== 1) 加载分词器 + chat template ===");
        FastTokenizer tok = FastTokenizer.fromDirectory(modelDir);
        ChatTemplate ct = ChatTemplate.detect(modelDir, null);
        if (ct == null) {
            ct = ChatTemplate.detectByModelName(modelDir.getFileName().toString());
        }
        if (ct != null) {
            ct.disableThinking(true);
        }
        System.out.println("  ✓ tokVocab=" + tok.vocabSize()
                + ", chatTemplate=" + (ct != null ? "present(thinking off)" : "无"));

        // ---------- 2) 加载 MPS AOTI 包 ----------
        System.out.println("=== 2) 加载 MPS AOTI 包 ===");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        AotiRunner runner = null;

        try {
            final AOTIModelPackageLoader pkgLoader =
                    new AOTIModelPackageLoader(pt2.toAbsolutePath().toString(), modelName,
                            false, 1L, (byte) -1, false);
            System.out.println("  [a] AOTIModelPackageLoader 加载成功");
            AotiRunner r = new AotiRunner() {
                @Override public TensorVector run(TensorVector in) { return pkgLoader.run(in); }
            };
            if (probeShapes(r)) {
                runner = r;
                System.out.println("  ✓ 采用路径 a: AOTIModelPackageLoader");
            }
        } catch (Throwable t) {
            System.out.println("  [a] AOTIModelPackageLoader 失败: " + shortErr(t));
        }

        if (runner == null) {
            try {
                Path soDir = extractPt2(pt2, workDir);
                Path so = findSo(soDir);
                System.out.println("  [b] 解压得到 .so: " + so);
                final AOTIModelContainerRunnerMps mpsRunner =
                        new AOTIModelContainerRunnerMps(so.toAbsolutePath().toString(),
                                1L, false);
                System.out.println("  [b] AOTIModelContainerRunnerMps 加载成功");
                AotiRunner r = new AotiRunner() {
                    @Override public TensorVector run(TensorVector in) { return mpsRunner.run(in); }
                };
                if (probeShapes(r)) {
                    runner = r;
                    System.out.println("  ✓ 采用路径 b: AOTIModelContainerRunnerMps");
                }
            } catch (Throwable t) {
                System.out.println("  [b] AOTIModelContainerRunnerMps 失败: " + shortErr(t));
            }
        }

        if (runner == null) {
            System.out.println("  ✗ 两条加载路径都失败");
            return;
        }
        final AotiRunner aoti = runner;

        // ---------- 3) 110 题真实对话推理 ----------
        System.out.println("=== 3) " + qaLimit + " 题真实对话推理（tokenizer + chat template）===");
        int limit = Math.min(qaLimit, MultiBackendEval.QA.length);
        double recallSum = 0, ndcgSum = 0, mrrSum = 0;
        int hit = 0, n = 0;
        long evalStart = System.currentTimeMillis();
        // ★ 断点续跑 ★
        //   MPS 用的是统一内存，16GB 机器上长时间推理会被内核 OOM kill。
        //   每题把结果追加到 checkpoint 文件，被杀后可以接着跑。
        Path ckpt = workDir.getParent().resolve("aoti_mps_ckpt.tsv");
        int startAt = 0;
        if (Files.exists(ckpt)) {
            List<String> lines = Files.readAllLines(ckpt);
            for (String line : lines) {
                String[] parts = line.split("\t");
                if (parts.length < 5) continue;
                try {
                    recallSum += Double.parseDouble(parts[1]);
                    ndcgSum += Double.parseDouble(parts[2]);
                    mrrSum += Double.parseDouble(parts[3]);
                    if ("1".equals(parts[4])) hit++;
                    n++;
                    startAt = Math.max(startAt, Integer.parseInt(parts[0]));
                } catch (NumberFormatException ignored) {
                }
            }
            if (n > 0) {
                System.out.println("  ✓ 断点续跑：从第 " + (startAt + 1) + " 题继续（已有 " + n + " 题）");
            }
        }
        final java.io.BufferedWriter ck = Files.newBufferedWriter(ckpt,
                java.nio.charset.StandardCharsets.UTF_8,
                java.nio.file.StandardOpenOption.CREATE,
                java.nio.file.StandardOpenOption.APPEND);
        for (int i = startAt; i < limit; i++) {
            String[] row = MultiBackendEval.QA[i];
            String question = row[1];
            String[] gold = row[2].split(",");
            try {
                String prompt = ct != null
                        ? ct.applyPrompt(List.of(Map.of("role", "user", "content", question)), true)
                        : question;
                int[] promptIds = tok.encode(prompt, false).ids();

                int[] gen = generateAoti(aoti, promptIds, maxNew);
                String text = MultiBackendEval.stripThink(tok.decode(gen, true));
                double[] m = MultiBackendEval.rankMetrics(text, gold);
                recallSum += m[0];
                ndcgSum += m[1];
                mrrSum += m[2];
                if (m[3] > 0) hit++;
                n++;
                String snippet = text.replace("\n", " ").trim();
                if (snippet.length() > 60) snippet = snippet.substring(0, 60) + "…";
                System.out.printf("  [aoti-mps] %d/%d %s %s | %s%n",
                        n, limit, row[0], m[3] > 0 ? "✓命中" : "✗未中", snippet);
                System.out.flush();
                ck.write(String.format("%d\t%.6f\t%.6f\t%.6f\t%d\t%s%n",
                        i, m[0], m[1], m[2], m[3] > 0 ? 1 : 0,
                        snippet.replace("\t", " ")));
                ck.flush();
            } catch (Throwable t) {
                n++;
                System.out.printf("  [aoti-mps] %d/%d %s ✗未中 | <失败: %s>%n",
                        n, limit, row[0], shortErr(t));
                System.out.flush();
            }
        }
        ck.close();
        long evalMs = System.currentTimeMillis() - evalStart;

        // ---------- 4) 指标汇总 ----------
        double recall = n == 0 ? 0 : recallSum / n;
        double ndcg = n == 0 ? 0 : ndcgSum / n;
        double mrr = n == 0 ? 0 : mrrSum / n;
        double hitRate = n == 0 ? 0 : (double) hit / n;
        System.out.println();
        System.out.println("=== AOTI·MPS 评测汇总 ===");
        System.out.printf("  题数        = %d%n", n);
        System.out.printf("  Recall@4    = %.4f%n", recall);
        System.out.printf("  NDCG@4      = %.4f%n", ndcg);
        System.out.printf("  MRR         = %.4f%n", mrr);
        System.out.printf("  Hit Rate    = %.4f  (%d/%d)%n", hitRate, hit, n);
        System.out.printf("  推理总耗时  = %d ms%n", evalMs);
        System.out.printf("RESULT {\"format\":\"aoti_mps\",\"n\":%d,\"recall\":%s,"
                        + "\"ndcg\":%s,\"mrr\":%s,\"hitRate\":%s,\"ms\":%d}%n",
                n, fmt(recall), fmt(ndcg), fmt(mrr), fmt(hitRate), evalMs);
    }

    // ---------------- AOTI 贪心生成（无 KV cache，每步重跑整段前缀） ----------------
    private static int[] generateAoti(AotiRunner loader, int[] promptIds, int maxNew) {
        List<Integer> cur = new ArrayList<>();
        for (int id : promptIds) cur.add(id);

        TensorVector in = new TensorVector();
        in.push_back(buildIds(toArray(cur)));
        Tensor logits = loader.run(in).get(0);

        List<Integer> gen = new ArrayList<>();
        for (int step = 0; step < maxNew; step++) {
            int next = argmaxLast(logits);
            gen.add(next);
            if (next == 151645 || next == 151643) break;   // eos / pad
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

    private static int argmaxLast(Tensor logits) {
        long T = logits.size(1);
        Tensor row = logits.select(1, T - 1).select(0, 0);   // [V]
        // ★ logits 可能是 BFloat16（Qwen3 是 bf16 权重）★
        //   toFloatArray 只支持 Float32，直接读会报
        //   "expected scalar type Float but found BFloat16"。
        //   这里统一先转成 float32 再读。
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

    interface AotiRunner {
        TensorVector run(TensorVector inputs);
    }

    /** 形状兼容性探测：各种长度的输入都要能跑通。 */
    private static boolean probeShapes(AotiRunner runner) {
        boolean dynOk = false;
        for (int len : new int[]{1, 2, 3, 4, 8, 16, 32}) {
            try {
                TensorVector in = new TensorVector();
                in.push_back(buildIds(new int[0], len));
                long t1 = System.currentTimeMillis();
                TensorVector out = runner.run(in);
                long[] sz = out.get(0).sizes().vec().get();
                System.out.println("    len=" + len + "  ✓ shape=" + Arrays.toString(sz)
                        + "  (" + (System.currentTimeMillis() - t1) + " ms)");
                if (len == 32) dynOk = true;
            } catch (Throwable t) {
                System.out.println("    len=" + len + "  ✗ " + shortErr(t));
            }
        }
        if (!dynOk) {
            System.out.println("    ! 动态形状未完全生效");
        }
        return dynOk;
    }

    private static Path extractPt2(Path pt2, Path dest) throws Exception {
        if (Files.isDirectory(dest)) {
            deleteRec(dest);
        }
        Files.createDirectories(dest);
        try (java.util.zip.ZipFile zf = new java.util.zip.ZipFile(pt2.toFile())) {
            var entries = zf.entries();
            while (entries.hasMoreElements()) {
                var e = entries.nextElement();
                Path target = dest.resolve(e.getName()).normalize();
                if (!target.startsWith(dest)) {
                    throw new IOException("非法条目路径: " + e.getName());
                }
                if (e.isDirectory()) {
                    Files.createDirectories(target);
                    continue;
                }
                Files.createDirectories(target.getParent());
                try (var in = zf.getInputStream(e);
                     var out = Files.newOutputStream(target)) {
                    in.transferTo(out);
                }
            }
        }
        return dest;
    }

    private static Path findSo(Path dir) throws IOException {
        try (var s = Files.walk(dir)) {
            return s.filter(p -> p.getFileName().toString().endsWith(".wrapper.so"))
                    .findFirst()
                    .orElseThrow(() -> new IOException("解压目录里没有 .wrapper.so: " + dir));
        }
    }

    private static void deleteRec(Path p) throws IOException {
        if (!Files.exists(p)) return;
        try (var s = Files.walk(p)) {
            s.sorted(java.util.Comparator.reverseOrder()).forEach(x -> {
                try {
                    Files.deleteIfExists(x);
                } catch (IOException ignored) {
                }
            });
        }
    }

    private static int[] toArray(List<Integer> list) {
        int[] r = new int[list.size()];
        for (int i = 0; i < r.length; i++) r[i] = list.get(i);
        return r;
    }

    private static Tensor buildIds(int[] ids) {
        long[] data = new long[ids.length];
        for (int i = 0; i < ids.length; i++) data[i] = ids[i];
        // ★ 输入必须与图常量同设备（MPS）★
        //   AOTI 的图常量（embedding 权重等）已经被搬到 MPS，
        //   若输入还是 CPU tensor，torch.embedding 会报
        //   "Passed CPU tensor to MPS op"。
        return org.bytedeco.pytorch.global.torch.tensor(data)
                .reshape(new long[]{1, ids.length})
                .to(mpsDevice(), org.bytedeco.pytorch.global.torch.ScalarType.Long);
    }

    private static Tensor buildIds(int[] ids, int len) {
        long[] data = new long[len];
        for (int i = 0; i < len && i < ids.length; i++) data[i] = ids[i];
        return org.bytedeco.pytorch.global.torch.tensor(data)
                .reshape(new long[]{1, len})
                .to(mpsDevice(), org.bytedeco.pytorch.global.torch.ScalarType.Long);
    }

    /** MPS 设备句柄（复用同一个对象，避免每次分配）。 */
    private static org.bytedeco.pytorch.Device mpsDevice() {
        if (MPS_DEV == null) {
            MPS_DEV = new org.bytedeco.pytorch.Device(
                    org.bytedeco.pytorch.global.torch.DeviceType.MPS);
        }
        return MPS_DEV;
    }

    private static org.bytedeco.pytorch.Device MPS_DEV;

    private static String fmt(double d) {
        return String.format("%.6f", d);
    }

    private static String shortErr(Throwable t) {
        Throwable c = t;
        while (c.getCause() != null) c = c.getCause();
        String m = c.getMessage();
        if (m == null) m = c.getClass().getName();
        m = m.replace("\n", " | ");
        return m.length() > 240 ? m.substring(0, 240) + "..." : m;
    }
}
