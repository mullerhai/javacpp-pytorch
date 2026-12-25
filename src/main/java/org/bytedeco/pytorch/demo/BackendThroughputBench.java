/*
 * ★ 五后端 × 三种权重格式 的解码吞吐与命中率评测 ★
 *
 * <p>这是本次优化的<b>验收测试</b>：</p>
 * <pre>
 *   权重格式:  bf16 (1.50 GB) / int8 (0.78 GB) / int4 (0.42 GB)
 *   后端:      native / vllm / sglang / strata / tensorfold
 *   设备:      MPS (Apple Silicon)
 * </pre>
 *
 * <p>输出每组的：</p>
 * <ul>
 *   <li><b>tok/s</b> —— 解码速度；</li>
 *   <li><b>命中率</b> —— 关键词命中比例；</li>
 *   <li><b>峰值内存</b> —— 加载后的 RSS。</li>
 * </ul>
 *
 * <p>用法：<code>BackendThroughputBench [modelDir] [quantInt8Dir] [quantInt4Dir] [qaLimit]</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.nn.Module;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public final class BackendThroughputBench {

    private static final String[] BACKENDS =
            {"native", "vllm", "sglang", "strata", "tensorfold"};

    public static void main(String[] args) throws Exception {
        String bf16Dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        String int8Dir = args.length > 1 ? args[1]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8";
        String int4Dir = args.length > 2 ? args[2]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int4";
        int qaLimit = args.length > 3 ? Integer.parseInt(args[3]) : 10;
        // 每题生成上限（压测时可调）
        int maxNew = Integer.getInteger("bench.maxNew", 48);
        boolean verbose = Boolean.getBoolean("bench.verbose");
        String only = System.getProperty("bench.only");   // 只跑某个格式
        String onlyBackend = System.getProperty("bench.backend");  // 只跑某个后端

        System.out.println("==========================================================");
        System.out.println("  五后端 × 三权重格式  解码吞吐评测 (MPS)");
        System.out.println("==========================================================");
        System.out.printf("  bf16: %s%n  int8: %s%n  int4: %s%n", bf16Dir, int8Dir, int4Dir);
        System.out.printf("  题数=%d  每题生成上限=%d%n", qaLimit, maxNew);
        System.out.println("==========================================================\n");

        String[][] variants = {
                {"bf16", bf16Dir},
                {"int8", int8Dir},
                {"int4", int4Dir},
        };

        // 结果表
        List<String> rows = new ArrayList<>();

        for (String[] v : variants) {
            String label = v[0];
            if (only != null && !only.equals(label)) continue;
            Path dir = Path.of(v[1]);
            if (!dir.resolve("model.safetensors").toFile().exists()) {
                System.out.println("跳过 " + label + "（模型不存在）");
                continue;
            }
            System.out.println("───── " + label + " ─────");
            for (String backend : BACKENDS) {
                if (onlyBackend != null && !onlyBackend.equals(backend)) continue;
                Result r = runOne(backend, dir, qaLimit, maxNew, verbose);
                if (r == null) {
                    System.out.printf("  %-11s 失败%n", backend);
                    rows.add(String.format("| %-6s | %-11s | 失败 | - | - |",
                            label, backend));
                    continue;
                }
                System.out.printf("  %-11s  %6.2f ms/tok  → %6.1f tok/s   命中 %d/%d   RSS %.0f MB%n",
                        backend, r.msPerTok, r.tokPerSec, r.hit, r.n, r.rssMb);
                rows.add(String.format("| %-6s | %-11s | %6.1f | %d/%d | %.0f |",
                        label, backend, r.tokPerSec, r.hit, r.n, r.rssMb));
            }
            System.out.println();
        }

        System.out.println("==========================================================");
        System.out.println("| 格式   | 后端        | tok/s  | 命中   | RSS(MB) |");
        System.out.println("|--------|-------------|--------|--------|---------|");
        for (String r : rows) System.out.println(r);
        System.out.println("==========================================================");
    }

    private static final class Result {
        double msPerTok, tokPerSec, rssMb;
        int hit, n;
    }

    private static Result runOne(String backend, Path dir, int qaLimit, int maxNew) {
        return runOne(backend, dir, qaLimit, maxNew, false);
    }

    private static Result runOne(String backend, Path dir, int qaLimit, int maxNew,
                                 boolean verbose) {
        ModelLoader.LoadedModel loaded = null;
        try {
            long rssBefore = rssMb();
            ModelLoader loader = ModelLoader.forBackend(backend, dir, "mps");
            loaded = loader.load();
            Module model = loaded.model();

            // ★ 用加载器带来的 tokenizer —— 不再单独 fromLocal ★
            //   单独 fromLocal 会把模型在 MPS 上再分配一份（显存翻倍），
            //   导致速度掉到 1/18。
            org.bytedeco.pytorch.llm.tokenizers.FastTokenizer tok = loaded.tokenizer();
            org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate ct = loaded.chatTemplate();
            if (tok == null) {
                System.err.println("  [" + backend + "] 没有 tokenizer，跳过");
                return null;
            }
            if (ct != null) ct.disableThinking(true);

            // KV cache 必须放得下：prompt 长度 + 生成上限 + 余量
            // （prompt 各题长度不同，这里按 promptIds.length 精确分配）
            //
            // ★ head 数必须与加载器决定的 cache 几何**完全一致**，
            //   否则 attention 层的 copy_ 会形状不匹配。
            //   resolveKvCacheHeads 是唯一的决策点（默认原生 GQA → nKvHeads）。
            org.bytedeco.pytorch.llm.transformers.PretrainedConfig bcfg = loaded.config();
            int cacheHeads = ModelLoader.resolveKvCacheHeads(model, bcfg);
            org.bytedeco.pytorch.llm.kvcache.DenseKvCache kv = new
                    org.bytedeco.pytorch.llm.kvcache.DenseKvCache(
                    bcfg.numHiddenLayers(),
                    cacheHeads,
                    bcfg.headDim() > 0 ? bcfg.headDim()
                            : bcfg.hiddenSize()
                                    / Math.max(1, bcfg.numAttentionHeads()),
                    maxNew + 512, loaded.device(), torch.kBFloat16());

            TensorOptions i64 = new TensorOptions(torch.kLong())
                    .device(new DeviceOptional(loaded.device()));

            int hit = 0, n = 0;
            long totalTok = 0;
            long t0 = System.nanoTime();

            int limit = Math.min(qaLimit, MultiBackendEval.QA.length);
            for (int i = 0; i < limit; i++) {
                String[] row = MultiBackendEval.QA[i];
                int[] ids = SixBackendRealGenBridge.encodePrompt(tok, ct, row[1]);

                // ★ 每题重置 KV cache ★
                //   否则 position 一直累加 → 触发反复扩容 → 重新分配几 GB → 速度崩塌。
                kv.rewind();

                long q0 = System.nanoTime();
                int[] gen = generate(model, ids, maxNew, kv, i64);
                long q1 = System.nanoTime();
                String text = tok.decode(gen, true);
                long q2 = System.nanoTime();
                double[] m = MultiBackendEval.rankMetrics(text, row[2].split(","));
                totalTok += gen.length;
                n++;
                if (m[3] > 0) hit++;
                if (verbose) {
                    System.out.printf("      题%2d: prompt=%d tok, 生成=%d tok, "
                                    + "推理 %6.0f ms, 分词 %5.0f ms%n",
                            i, ids.length, gen.length,
                            (q1 - q0) / 1e6, (q2 - q1) / 1e6);
                }
            }
            double dt = (System.nanoTime() - t0) / 1e9;

            Result r = new Result();
            r.msPerTok = totalTok > 0 ? dt * 1000.0 / totalTok : 0;
            r.tokPerSec = totalTok > 0 ? totalTok / dt : 0;
            r.hit = hit;
            r.n = n;
            r.rssMb = rssMb() - rssBefore;
            kv.close();
            return r;
        } catch (Throwable t) {
            System.err.println("  [" + backend + "] 异常: " + t);
            Throwable c = t;
            int d = 0;
            while (c != null && d < 6) {
                StackTraceElement[] st = c.getStackTrace();
                for (int i = 0; i < Math.min(4, st.length); i++) {
                    System.err.println("      at " + st[i]);
                }
                c = c.getCause();
                if (c != null) System.err.println("    Caused by: " + c);
                d++;
            }
            return null;
        } finally {
            if (loaded != null) loaded.close();
            // ★ 关键：清理显存残留 ★
            //   前一个后端的权重必须真正还给系统，否则下一个后端加载时
            //   显存累积 → swap → 速度崩塌（实测 30ms → 245ms/token）。
            try {
                org.bytedeco.pytorch.global.torch.emptyCache();
            } catch (Throwable ignored) {
            }
            try { System.gc(); } catch (Throwable ignored) {}
            try { Thread.sleep(150); } catch (InterruptedException ignored) {}
        }
    }

    /** 稠密 KV cache 贪心生成。 */
    private static int[] generate(Module model, int[] promptIds, int maxNew,
                                  org.bytedeco.pytorch.llm.kvcache.DenseKvCache kv,
                                  TensorOptions i64) {
        int[] gen = new int[maxNew];
        int n = 0;
        long pos = 0;
        List<Integer> cur = new ArrayList<>();
        for (int id : promptIds) cur.add(id);

        for (int step = 0; step < maxNew; step++) {
            int[] feed = cur.stream().mapToInt(Integer::intValue).toArray();

            // ★ 先扩容再 forward ★
            //   注意力层直接往 buffer 里写；扩容会替换 buffer，
            //   所以必须保证 forward 之前容量已经够。
            kv.ensureCapacity(feed.length);

            long[] feedLong = new long[feed.length];
            for (int i = 0; i < feed.length; i++) feedLong[i] = feed[i];
            Tensor ids = torch.tensor(new long[][]{feedLong}, i64);
            CachedForwardResult r = SixBackendRealGenBridge.cachedForward(model, ids, pos,
                    kv.rawKViews(), kv.rawVViews());
            kv.advance(feed.length);
            pos += feed.length;
            int next = SixBackendRealGenBridge.argmaxLast(r.hidden());
            gen[n++] = next;
            if (next == 151643 || next == 151645 || next == 151644) break;
            cur.clear();
            cur.add(next);
        }
        int[] out = new int[n];
        System.arraycopy(gen, 0, out, 0, n);
        return out;
    }

    private static long rssMb() {
        try {
            java.io.BufferedReader br = new java.io.BufferedReader(
                    new java.io.FileReader("/proc/self/statm"));
            String[] parts = br.readLine().split("\\s+");
            br.close();
            long pages = Long.parseLong(parts[1]);
            return pages * 4096L / (1024 * 1024);
        } catch (Exception e) {
            // macOS 没有 /proc/self/statm，用「进程物理内存」API 兜底
            try {
                Process p = new ProcessBuilder("ps", "-o", "rss=", "-p",
                        String.valueOf(ProcessHandle.current().pid())).start();
                java.io.BufferedReader br = new java.io.BufferedReader(
                        new java.io.InputStreamReader(p.getInputStream()));
                String line = br.readLine();
                br.close();
                p.waitFor();
                if (line != null) return Long.parseLong(line.trim()) / 1024;
            } catch (Exception ignored) {
            }
            return 0;
        }
    }
}
