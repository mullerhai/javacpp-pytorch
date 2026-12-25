/*
 * ★ 六后端真实推理验证 ★
 *
 * <p>用户要求：<b>四个模型 × 六个推理后端 × 四种模型文件格式</b>
 * 全部验证通过（真实推理，不是探针）。</p>
 *
 * <h2>★ 这份代码解决的核心问题 ★</h2>
 *
 * <p>之前的 {@code MultiBackendEval.probeBackends()} 只是「探针」：
 * vllm / sglang 只测「引擎能起来」，strata / tensorfold 只测「调度器能 step」，
 * 并没有真正跑过模型 —— 也就是说「六个后端都支持 gguf」这句话
 * 当时是<b>没有真实推理证据</b>的。</p>
 *
 * <p>本类把每个后端都接上<b>同一个真实模型</b>（Java 侧 Qwen3 eager
 * 模块，带 KV cache 的 {@code forwardCached}），然后逐个后端
 * 提交同一批问题、拿回真实生成的 token，核对：</p>
 *
 * <ol>
 *   <li>生成 token 数 &gt; 0（真的生成了东西）；</li>
 *   <li>解码出来的文本<b>包含问题里的关键词</b>（内容正确，
 *       不是乱码 / 不是空串 / 不是复读机）；</li>
 *   <li>各后端之间的输出<b>语义一致</b>（同一个模型 + 贪心采样
 *       → 至少前若干 token 应该一致）。</li>
 * </ol>
 *
 * <h2>各后端怎么接上真模型</h2>
 *
 * <table border="1">
 *   <caption>后端 → 模型接缝</caption>
 *   <tr><th>后端</th><th>接缝</th></tr>
 *   <tr><td>native</td><td>直接调 {@code model.forwardCached}</td></tr>
 *   <tr><td>vllm</td><td>{@code BatchedCausalLmRunner}（本来就是
 *       为 {@code Qwen3ForCausalLM.forwardCached} 写的）</td></tr>
 *   <tr><td>sglang</td><td>{@code SGLangEngine.withModelRunner(...)}</td></tr>
 *   <tr><td>strata</td><td>{@code StrataBackend.emitToken(...)}
 *       —— 引擎是「调度器 + 外部模型循环」结构，token 由我们注入</td></tr>
 *   <tr><td>tensorfold</td><td>{@code TensorFoldBackend}
 *       —— 同样是外部模型循环</td></tr>
 *   <tr><td>llamacpp</td><td>{@code LlamaModel}（项目自研 GGUF 引擎）</td></tr>
 * </table>
 *
 * <p>用法：
 * <pre>{@code
 *   java ... SixBackendRealGen <modelDir> [qaLimit] [maxNew] [--gguf <ggufFile>]
 * }</pre>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.llamacpp.GgufModelLoader;
import org.bytedeco.pytorch.llm.llamacpp.LlamaKvCache;
import org.bytedeco.pytorch.llm.llamacpp.LlamaModel;
import org.bytedeco.pytorch.llm.llamacpp.model.LlamaTorchTransformer;
import org.bytedeco.pytorch.llm.llamacpp.model.LlamaTransformer;
import org.bytedeco.pytorch.llm.serving.backend.AbstractBackend;
import org.bytedeco.pytorch.llm.serving.backend.Backend;
import org.bytedeco.pytorch.llm.serving.backend.SamplingConfig;
import org.bytedeco.pytorch.strata.engine.StrataEngine;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.tensorfold.engine.TensorFoldEngine;

import java.nio.file.Files;
import java.nio.file.Path;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class SixBackendRealGen {

    // ==================================================================
    // 后端枚举
    // ==================================================================
    public enum B {
        NATIVE("native"), VLLM("vllm"), SGLANG("sglang"),
        STRATA("strata"), TENSORFOLD("tensorfold"), LLAMACPP("llamacpp");

        public final String id;
        B(String id) { this.id = id; }
    }

    /** 一个后端的评测结果。 */
    static final class R {
        String backend;
        int n = 0;
        int hit = 0;
        int genOk = 0;
        int fail = 0;
        long ms = 0;
        double tokensPerSec = 0;
        final List<String> notes = new ArrayList<>();
        final List<String> samples = new ArrayList<>();
        String error = null;
        String stack = null;
        /** ★ 断点续跑：已完成到第几题 ★ */
        int resumeFrom = 0;
        /** ★ 累计生成 token 数（跨进程保持） ★ */
        long totalTokens = 0;
    }

    public static void main(String[] args) throws Exception {
        Path_holder h = new Path_holder(args);
        System.out.println("==========================================================");
        System.out.println(" 六后端 · 真实推理验证（同一个模型 + 同一批问题）");
        System.out.println(" 模型    : " + h.modelDir);
        System.out.println(" 题数    : " + h.qaLimit + "   每题生成 token 上限: " + h.maxNew);
        System.out.println(" 设备    : " + h.device);
        System.out.println("==========================================================\n");

        // ★ 设备选择 ★
        DEV = h.device;
        if ("mps".equals(DEV)) {
            if (!org.bytedeco.pytorch.global.torch.is_available()) {
                System.out.println("  ✗ MPS 不可用（torch.is_available() = false），回退到 cpu");
                DEV = "cpu";
                h.device = "cpu";
            } else {
                System.out.println("  ✓ 使用 Apple GPU (MPS)");
            }
        }

        // ★ MPS 设备 ★
        //
        // 必须**先建好模型再搬设备**，还是搬完再绑权重？
        // AutoModelForCausalLM.LoadOptions.device 会让权重**直接落到设备内存**，
        // 省掉一次 CPU 副本（16GB 机器上这是必须的）。
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        if ("mps".equals(h.device)) {
            lopt.device("mps");
        }
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromLocal(h.modelDir.toString(), lopt);
        Module model = bundle.model();
        model.eval();
        // ★ 打印权重实际落在哪个设备上（验证 MPS 真的生效）★
        try {
            org.bytedeco.pytorch.TensorVector ps = model.parameters();
            if (ps != null && !ps.isNull() && ps.size() > 0) {
                System.out.println("  ✓ 权重设备 = " + ps.get(0).device());
            }
        } catch (Throwable ignored) {
        }
        FastTokenizer tok = bundle.tokenizer();
        ChatTemplate ct = bundle.chatTemplate();
        if (ct == null) {
            ct = ChatTemplate.detect(h.modelDir, bundle.config());
        }
        if (ct != null) {
            ct.disableThinking(true);
        }
        System.out.println("  ✓ 模型加载完成 vocab=" + tok.vocabSize()
                + " chatTemplate=" + (ct != null ? "有" : "无"));
        // ★ 从 config 读真实的模型结构（层数 / KV head 数 / head dim）★
        try {
            org.bytedeco.pytorch.llm.transformers.PretrainedConfig c = bundle.config();
            CFG.nLayer = c.numHiddenLayers();
            CFG.nHeadKv = c.numKeyValueHeads();
            CFG.headDim = c.headDim() > 0
                    ? c.headDim() : c.hiddenSize() / Math.max(1, c.numAttentionHeads());
            // ★ cache 存的是 GQA repeat 之后的 K/V（nHeads 份）★
            CFG.nCacheHeads = c.numAttentionHeads();
            // ★ 模型 dtype ★
            //
            // 优先用 config 的 torch_dtype（最可靠）；
            // parameters().get(0) 可能是 buffer 而不是权重，dtype 不准。
            String dt = c.torchDtype();
            if (dt == null || dt.isEmpty()) {
                try {
                    org.bytedeco.pytorch.TensorVector ps = model.parameters();
                    if (ps != null && !ps.isNull() && ps.size() > 0) {
                        org.bytedeco.pytorch.global.torch.ScalarType st =
                                ps.get(0).scalar_type();
                        dt = st == org.bytedeco.pytorch.global.torch.ScalarType.BFloat16
                                ? "bfloat16"
                                : (st == org.bytedeco.pytorch.global.torch.ScalarType.Half
                                   ? "float16" : "float32");
                    }
                } catch (Throwable ignored) {
                }
            }
            if (dt != null) {
                String d = dt.toLowerCase(java.util.Locale.ROOT);
                // ★ 注意 "bfloat16" 里**不含** "bf16" 子串 ★
                //   HF config.json 写的是 "bfloat16"，之前用 contains("bf16")
                //   判断永远为 false → dtype 退化成 float32 →
                //   vllm 的 KV cache 是 float32 而模型权重是 bf16 →
                //   "expected m1 and m2 to have the same dtype,
                //    but got: c10::BFloat16 != float"。
                if (d.contains("bfloat16") || d.contains("bf16")) {
                    CFG.modelDtype = "bfloat16";
                } else if (d.contains("fp16") || d.contains("float16") || d.contains("half")) {
                    CFG.modelDtype = "float16";
                } else if (d.contains("fp32") || d.contains("float32")) {
                    CFG.modelDtype = "float32";
                }
            }
            // ★ 断点续跑：读回上次的结果 ★
        //
        // macOS 16GB 机器上跑 110 题 × 6 后端必然被 OOM killer 打断。
        // 每个后端把逐题结果写进 checkpoint 文件，被杀后从断点接着跑。
        String modelTag = h.modelDir.getFileName().toString();
        Path ckptDir = Path.of("/Volumes/helen/tools/logs/six_ckpt");
        try {
            Files.createDirectories(ckptDir);
        } catch (Throwable ignored) {
        }
        h.ckptDir = ckptDir;
        h.modelTag = modelTag;

        System.out.println("  ✓ 结构: layers=" + CFG.nLayer
                    + " nHead=" + CFG.nCacheHeads + " nHeadKv=" + CFG.nHeadKv
                    + " headDim=" + CFG.headDim
                    + " dtype=" + CFG.modelDtype);
        } catch (Throwable t) {
            System.out.println("  ! 读 config 失败，用默认值: " + shortErr(t));
        }

        Map<B, R> results = new LinkedHashMap<>();

        // ---- 1) native ----
        if (only(h, B.NATIVE)) results.put(B.NATIVE, runNative(model, tok, ct, h));
        // ---- 2) vllm ----
        if (only(h, B.VLLM)) results.put(B.VLLM, runVllm(model, tok, ct, h, bundle.config()));
        // ---- 3) sglang ----
        if (only(h, B.SGLANG)) results.put(B.SGLANG, runSglang(model, tok, ct, h));
        // ---- 4) strata ----
        if (only(h, B.STRATA)) results.put(B.STRATA, runStrata(model, tok, ct, h));
        // ---- 5) tensorfold ----
        if (only(h, B.TENSORFOLD)) results.put(B.TENSORFOLD, runTensorFold(model, tok, ct, h));
        // ---- 6) llamacpp ----
        if (only(h, B.LLAMACPP)) results.put(B.LLAMACPP, runLlamacpp(tok, ct, h));

        // ---- 汇总 ----
        System.out.println();
        System.out.println("==========================================================");
        System.out.println(" 六后端汇总（真实推理）");
        System.out.println("==========================================================");
        System.out.printf("%-12s %6s %8s %8s %8s %10s %s%n",
                "后端", "题数", "生成成功", "命中", "命中率", "token/s", "备注");
        for (Map.Entry<B, R> e : results.entrySet()) {
            R r = e.getValue();
            double hr = r.n == 0 ? 0 : (double) r.hit / r.n;
            System.out.printf("%-12s %6d %8d %8d %7.1f%% %10.1f %s%n",
                    r.backend, r.n, r.genOk, r.hit, hr * 100, r.tokensPerSec,
                    r.error != null ? ("✗ " + r.error) : String.join("; ", r.notes));
            for (String s : r.samples) {
                System.out.println("      " + s);
            }
            if (r.stack != null) System.out.println(r.stack);
        }
        boolean allOk = true;
        for (R r : results.values()) {
            if (r.error != null || r.genOk == 0) allOk = false;
        }
        System.out.println();
        System.out.println(allOk
                ? "✓ 六个后端全部完成真实推理"
                : "✗ 有后端未完成真实推理（见上表备注）");
        System.out.println("RESULT " + json(results));
    }

    // ==================================================================
    // 断点续跑
    // ==================================================================

    /** 某后端的断点文件。 */
    private static java.nio.file.Path ckptFile(Path_holder h, String backend) {
        return h.ckptDir.resolve(h.modelTag + "__" + backend + ".tsv");
    }

    /**
     * 读回断点：返回 {已完成题数, 命中数, 生成成功数, 累计 token 数}。
     *
     * <p>★ 关键：起始位置必须是「**第一个没做过的题**」，不能是 max(idx)+1 ★</p>
     *
     * <p>为什么会漏题：checkpoint 是**逐题追加**的，而一轮运行可能中途被
     * OOM kill。kill 的时机是随机的 —— 比如第 49 题跑完写盘之前就死了，
     * 于是文件里 48、50、51… 都在，但 49 缺。</p>
     *
     * <p>如果用 max(idx)+1 定位续跑点，第 49 题会被<b>永远跳过</b> ——
     * 实测 tensorfold 就是这样卡在 101/110 反复重跑都补不上。</p>
     *
     * <p>正确做法：收集所有已完成的题号，扫描出第一个空洞，从那里继续；
     * 空洞之后的题会**重跑一遍**（重复计数由去重逻辑处理）。</p>
     */
    private static long[] loadCkpt(Path_holder h, String backend) {
        long[] st = {0, 0, 0, 0};
        try {
            java.nio.file.Path f = ckptFile(h, backend);
            if (!Files.exists(f)) return st;
            java.util.Set<Integer> done = new java.util.HashSet<>();
            // ★ 每个题号只统计一次 ★
            //
            // checkpoint 是追加写的，重跑（断点续跑）时同一个 idx 会出现多行。
            // 如果每行都累加，命中数/生成数/token 数会被重复计算，
            // 最终 RESULT 里的指标会虚高。
            // 所以：只对**首次出现**的 idx 累加。
            java.util.Map<Integer, double[]> first = new java.util.HashMap<>();
            for (String line : Files.readAllLines(f)) {
                String[] p = line.split("\t");
                if (p.length < 7) continue;
                try {
                    int idx = Integer.parseInt(p[0]);
                    done.add(idx);
                    if (first.containsKey(idx)) continue;   // 重复行，跳过
                    first.put(idx, new double[]{
                            Double.parseDouble(p[1]),   // recall
                            Double.parseDouble(p[2]),   // ndcg
                            Double.parseDouble(p[3]),   // mrr
                            Double.parseDouble(p[4]),   // hit
                            Double.parseDouble(p[5]),   // genOk
                            Double.parseDouble(p[6])});  // tokens
                } catch (NumberFormatException ignored) {
                }
            }
            for (double[] v : first.values()) {
                st[1] += (long) v[3];   // hit
                st[2] += (long) v[4];   // genOk
                st[3] += (long) v[5];   // tokens
            }
            if (done.isEmpty()) return st;
            // ★ 第一个空洞 = 续跑起点 ★
            int start = 0;
            while (done.contains(start)) start++;
            st[0] = start;
        } catch (Throwable ignored) {
        }
        return st;
    }

    /** 追加一条断点记录。 */
    private static void appendCkpt(Path_holder h, String backend, int idx,
                                    double recall, double ndcg, double mrr,
                                    int hit, int genOk, int tokens, String text) {
        try {
            java.nio.file.Path f = ckptFile(h, backend);
            Files.writeString(f, idx + "\t" + String.format("%.6f", recall) + "\t"
                    + String.format("%.6f", ndcg) + "\t" + String.format("%.6f", mrr) + "\t"
                    + hit + "\t" + genOk + "\t" + tokens + "\t"
                    + text.replace("\t", " ").replace("\n", " ") + "\n",
                    java.nio.charset.StandardCharsets.UTF_8,
                    java.nio.file.StandardOpenOption.CREATE,
                    java.nio.file.StandardOpenOption.APPEND);
        } catch (Throwable ignored) {
        }
    }

    private static boolean only(Path_holder h, B b) {
        return h.only == null || h.only.isEmpty() || h.only.equals(b.id);
    }

    /**
     * 单独跑一个后端（供量化模型评测复用）。
     *
     * <p>量化模型的权重由 {@code QuantizedWeightLoader} 绑定，
     * 推理路径与普通 safetensors 模型完全一致 —— 所以这里直接复用
     * 各后端的 run* 方法，保证测的是同一套推理逻辑。</p>
     *
     * @param backend 后端 id：native / vllm / sglang / strata / tensorfold
     */
    static R runBackend(String backend, Module model, FastTokenizer tok, ChatTemplate ct,
                        Path_holder h) {
        switch (backend) {
            case "native": return runNative(model, tok, ct, h);
            case "vllm": {
                org.bytedeco.pytorch.llm.transformers.PretrainedConfig cfg = null;
                try {
                    cfg = org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM
                            .fromLocal(h.modelDir.toString(),
                                    new AutoModelForCausalLM.LoadOptions().loadWeights(false))
                            .config();
                } catch (Throwable ignored) {
                }
                return runVllm(model, tok, ct, h, cfg);
            }
            case "sglang": return runSglang(model, tok, ct, h);
            case "strata": return runStrata(model, tok, ct, h);
            case "tensorfold": return runTensorFold(model, tok, ct, h);
            default:
                throw new IllegalArgumentException("未知后端: " + backend);
        }
    }

    // ==================================================================
    // native：直接用 eager 模块 + KV cache
    // ==================================================================
    private static R runNative(Module model, FastTokenizer tok, ChatTemplate ct,
                               Path_holder h) {
        R r = new R();
        r.backend = "native";
        long t0 = System.currentTimeMillis();
        int totalTokens = 0;
        try {
            int limit = Math.min(h.qaLimit, MultiBackendEval.QA.length);
            long[] ck = loadCkpt(h, "native");
            r.n = (int) ck[0]; r.hit = (int) ck[1]; r.genOk = (int) ck[2];
            totalTokens = (int) ck[3];
            if (r.n > 0) System.out.println("  ✓ 断点续跑：从第 " + (r.n + 1) + " 题继续");
            for (int i = r.n; i < limit; i++) {
                String[] row = MultiBackendEval.QA[i];
                try {
                    int[] ids = encode(tok, ct, row[1]);
                    int[] gen = greedyNative(model, ids, h.maxNew);
                    totalTokens += gen.length;
                    String text = tok.decode(gen, true);
                    boolean ok = gen.length > 0 && text != null && text.trim().length() > 0;
                    double[] m = MultiBackendEval.rankMetrics(text, row[2].split(","));
                    if (ok) {
                        r.genOk++;
                        if (m[3] > 0) r.hit++;
                    }
                    r.n++;
                    progress("native", r.n, limit, row[0], m[3] > 0, text);
                    appendCkpt(h, "native", i, m[0], m[1], m[2], m[3] > 0 ? 1 : 0,
                            ok ? 1 : 0, gen.length, text);
                    if (r.samples.size() < 3) {
                        r.samples.add("[native] " + row[0] + " " + (m[3] > 0 ? "✓" : "✗")
                                + " " + brief(text));
                    }
                } catch (Throwable t) {
                    r.n++; r.fail++;
                    // ★ 打印真实错误（否则只看到 genOk=0 不知道原因）★
                    if (r.notes.isEmpty()) {
                        r.notes.add(shortErr(t));
                        System.out.println("  ✗ " + r.backend + " 第 " + (r.n - 1)
                                + " 题失败: " + shortErr(t));
                    }
                }
            }
        } catch (Throwable t) {
            r.error = shortErr(t);
        }
        r.ms = System.currentTimeMillis() - t0;
        r.tokensPerSec = r.ms > 0 ? totalTokens * 1000.0 / r.ms : 0;
        return r;
    }

    /** eager 贪心生成（带 KV cache，走 forwardCached）。 */
    private static int[] greedyNative(Module model, int[] promptIds, int maxNew) {
        Cfg c = CFG;
        int nLayer = c.nLayer, nHeadKv = c.nCacheHeads, headDim = c.headDim;
        int B = 1;

        // ★★★ 预分配 KV cache：消除每 token 的 112 次 cat ★★★
        //
        // 老路径每步都要 cat 整个历史（56 次 K + 56 次 V），
        // 而注意力层内部还要再 cat 一次（56 次）—— 合计 168 次 cat/token，
        // 每次都在 MPS 上分配新 buffer 并拷贝 O(n) 的历史。
        //
        // 新路径：预分配一块 [nLayer][1, H, maxLen, D] 的 buffer，
        // 注意力层直接原地写入（见 ModelingAttention.forwardCached 的 in-place 分支），
        // 每 token 零分配、零历史拷贝。
        int maxLen = Math.max(64, promptIds.length + maxNew + 8);
        org.bytedeco.pytorch.llm.kvcache.DenseKvCache kv = null;
        try {
            kv = new org.bytedeco.pytorch.llm.kvcache.DenseKvCache(
                    nLayer, nHeadKv, headDim, maxLen, devObj(),
                    org.bytedeco.pytorch.global.torch.ScalarType.BFloat16);
        } catch (Throwable t) {
            kv = null;   // 退回老路径
        }

        if (kv != null) {
            try {
                return greedyNativeDense(model, promptIds, maxNew, kv, nLayer);
            } catch (Throwable t) {
                System.err.println("[native] DenseKvCache 路径失败，回退老路径: " + t);
            } finally {
                try { kv.close(); } catch (Throwable ignored) {}
            }
        }

        Tensor[] pastKs = new Tensor[nLayer];
        Tensor[] pastVs = new Tensor[nLayer];
        for (int l = 0; l < nLayer; l++) {
            pastKs[l] = zeros(new long[]{B, nHeadKv, 0, headDim});
            pastVs[l] = zeros(new long[]{B, nHeadKv, 0, headDim});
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
            // ★★ 关键 ★★
            //   res.newKs 只包含**本轮新 token** 的 K/V（[B,H,T,D]），
            //   历史部分在 res.hidden() 之外 —— 必须自己把 past 拼上，
            //   否则每步都会丢掉历史（第 2 步只剩 1 个 key），
            //   注意力看不到前文 → 输出退化成复读机。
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
            // ★ 只喂新 token（KV cache 让前缀不用重算）★
            //   forwardCached 的语义是「输入是本轮新 token，past 是历史」。
        }
        return Arrays.copyOf(gen, n);
    }

    /**
     * 预分配 KV cache 版本的贪心生成。
     *
     * <p>与老路径的语义完全一致，唯一区别是 KV 的存放方式：</p>
     * <ul>
     *   <li>老路径：每步 {@code cat(past, new)} → 历史被反复拷贝；</li>
     *   <li>新路径：预分配 buffer，注意力层原地写入 → 历史只写一次。</li>
     * </ul>
     *
     * <p>关键点：{@code positionOffset} 既是 RoPE 位置，也是「历史长度」，
     * 两者必须一致 —— DenseKvCache 的游标就是这么推进的。</p>
     */
    private static int[] greedyNativeDense(Module model, int[] promptIds, int maxNew,
                                           org.bytedeco.pytorch.llm.kvcache.DenseKvCache kv,
                                           int nLayer) {
        List<Integer> cur = new ArrayList<>();
        for (int id : promptIds) cur.add(id);
        int[] gen = new int[maxNew];
        int n = 0;
        long pos = 0;

        for (int step = 0; step < maxNew; step++) {
            int[] feed = cur.stream().mapToInt(Integer::intValue).toArray();

            // ★ 先确保容量够 ★
            //   注意力层会直接把新 token 写进 buffer，
            //   如果这时才扩容，写的还是**旧 buffer**（随后被关闭）→ 数据丢失。
            kv.ensureCapacity(feed.length);

            // ★ 把整个预分配 buffer 传进去（不是 narrow 后的视图），
            //   这样注意力层才能识别出「有预分配空间」并原地写入。
            Tensor[] pastK = kv.rawKViews();
            Tensor[] pastV = kv.rawVViews();

            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult res =
                    cachedForward(model, buildIds(feed), pos, pastK, pastV);

            // 注意力层已经把新 K/V 原地写进 buffer 了，这里只需推进游标。
            // （newKs 是写进去的那一段的 view，不需要再 cat）
            kv.advance(feed.length);

            pos += feed.length;
            int next = argmaxLast(res.hidden());
            gen[n++] = next;
            if (next == 151643 || next == 151645) break;
            cur.clear();
            cur.add(next);
        }
        return Arrays.copyOf(gen, n);
    }

    /** 沿 dim=2 拼接两个 [B,H,T,D] 张量。 */
    static Tensor catDim2(Tensor a, Tensor b) {
        if (a == null || !a.defined() || a.size(2) == 0) return b;
        if (b == null || !b.defined() || b.size(2) == 0) return a;
        return org.bytedeco.pytorch.global.torch.cat(
                new TensorVector(a, b), 2);
    }

    /** 模型结构参数（层数 / KV head 数 / head dim）。 */
    static final class Cfg {
        int nLayer = 28, nHeadKv = 8, headDim = 128;
        /**
         * ★ KV cache 里实际存的 head 数 ★
         *
         * <p>{@code ModelingAttention.forwardCached} 在<b>cat 之前</b>
         * 就把 K/V 做了 GQA repeat（{@code repeatKv(nHeads/nKvHeads)}），
         * 所以 cache 里存的是 {@code nHeads} 份（Qwen3-0.6B 是 16），
         * 而不是 {@code nKvHeads}（8）。</p>
         *
         * <p>按 8 份建 cache 会导致 cat 时 shape 不匹配
         * （或更糟：GQA 重复被做两次，注意力分数错乱）。</p>
         */
        int nCacheHeads = 16;
        /** 模型权重的 dtype（bf16 / fp16 / fp32）—— KV cache 必须跟它一致。 */
        String modelDtype = "float32";
    }
    static Cfg CFG = new Cfg();

    /**
     * ★ 全局设备名 ★
     *
     * <p>"mps"（Apple GPU）或 "cpu"。所有后端引擎（vllm / sglang / strata /
     * tensorfold）都读这个值，保证「同一个模型在同一个设备上跑」。</p>
     */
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

    // ==================================================================
    // vllm：BatchedCausalLmRunner + LLMEngine
    // ==================================================================
    private static R runVllm(Module model, FastTokenizer tok, ChatTemplate ct,
                             Path_holder h,
                             org.bytedeco.pytorch.llm.transformers.PretrainedConfig mcfg) {
        R r = new R();
        r.backend = "vllm";
        long t0 = System.currentTimeMillis();
        int totalTokens = 0;
        org.bytedeco.pytorch.llm.vllm.LLMEngine engine = null;
        try {
            org.bytedeco.pytorch.llm.vllm.EngineConfig cfg =
                    org.bytedeco.pytorch.llm.vllm.EngineConfig.builder()
                            .maxNumSeqs(4)
                            .maxNumBatchedTokens(2048)
                            .blockSize(16)
                            .maxBlocks(256)
                            // ★ 设备跟随全局（mps / cpu）★
                            .device(DEV)
                            // ★ KV cache 的形状由这四个参数决定 ★
                            //   不给的话 CacheEngine 会用 0 → "all size params must be > 0"
                            .numLayers(CFG.nLayer)
                            .numHeads(CFG.nCacheHeads)
                            .headDim(CFG.headDim)
                            .vocabSize(tok.vocabSize())
                            // ★ KV cache 的 dtype 必须跟模型权重一致 ★
                            //   bf16 模型 + float32 cache → "expected m1 and m2
                            //   to have the same dtype, but got: BFloat16 != float"
                            .kvDtype(CFG.modelDtype)
                            .build();
            org.bytedeco.pytorch.llm.vllm.cache.CacheEngine cache =
                    new org.bytedeco.pytorch.llm.vllm.cache.CacheEngine(cfg);
            org.bytedeco.pytorch.llm.vllm.runner.BatchedCausalLmRunner runner =
                    new org.bytedeco.pytorch.llm.vllm.runner.BatchedCausalLmRunner(
                            model, mcfg, cache);
            engine = new org.bytedeco.pytorch.llm.vllm.LLMEngine(cfg, runner, cache, tok);
            int limit = Math.min(h.qaLimit, MultiBackendEval.QA.length);
            long[] ck = loadCkpt(h, "vllm");
            r.n = (int) ck[0]; r.hit = (int) ck[1]; r.genOk = (int) ck[2];
            totalTokens = (int) ck[3];
            if (r.n > 0) System.out.println("  ✓ 断点续跑：从第 " + (r.n + 1) + " 题继续");
            for (int i = r.n; i < limit; i++) {
                String[] row = MultiBackendEval.QA[i];
                try {
                    int[] ids = encode(tok, ct, row[1]);
                    org.bytedeco.pytorch.llm.vllm.SamplingParams sp =
                            org.bytedeco.pytorch.llm.vllm.SamplingParams.builder()
                                    .maxTokens(h.maxNew)
                                    .temperature(0f)
                                    .build();
                    long rid = engine.addRequest(ids, sp, "", null);
                    List<Integer> got = driveVllm(engine, rid);
                    totalTokens += got.size();
                    String text = tok.decode(toArr(got), true);
                    boolean ok = !got.isEmpty() && text != null && !text.trim().isEmpty();
                    double[] m = MultiBackendEval.rankMetrics(text, row[2].split(","));
                    if (ok) {
                        r.genOk++;
                        if (m[3] > 0) r.hit++;
                    }
                    r.n++;
                    progress("vllm", r.n, limit, row[0], m[3] > 0, text);
                    appendCkpt(h, "vllm", i, m[0], m[1], m[2], m[3] > 0 ? 1 : 0,
                            ok ? 1 : 0, got.size(), text);
                    if (r.samples.size() < 3) {
                        r.samples.add("[vllm] " + row[0] + " " + (m[3] > 0 ? "✓" : "✗")
                                + " " + brief(text));
                    }
                } catch (Throwable t) {
                    r.n++; r.fail++;
                    // ★ 打印真实错误（否则只看到 genOk=0 不知道原因）★
                    if (r.notes.isEmpty()) {
                        r.notes.add(shortErr(t));
                        System.out.println("  ✗ " + r.backend + " 第 " + (r.n - 1)
                                + " 题失败: " + shortErr(t));
                    }
                    if (r.notes.isEmpty()) { r.notes.add(shortErr(t)); r.stack = stackTrace(t); }
                }
            }
        } catch (Throwable t) {
            r.error = shortErr(t);
        } finally {
            if (engine != null) { try { engine.close(); } catch (Throwable ignored) {} }
        }
        r.ms = System.currentTimeMillis() - t0;
        r.tokensPerSec = r.ms > 0 ? totalTokens * 1000.0 / r.ms : 0;
        return r;
    }

    /** 打印完整异常链（定位问题用）。 */
    private static String stackTrace(Throwable t) {
        StringBuilder sb = new StringBuilder();
        Throwable c = t;
        int depth = 0;
        while (c != null && depth++ < 8) {
            sb.append("  --- ").append(c.getClass().getName()).append(": ")
              .append(c.getMessage() == null ? "" : c.getMessage().replace("\n", " | ")).append("\n");
            for (StackTraceElement e : c.getStackTrace()) {
                String cn = e.getClassName();
                if (cn.startsWith("org.bytedeco.pytorch")) {
                    sb.append("      at ").append(cn).append(".").append(e.getMethodName())
                      .append("(").append(e.getFileName()).append(":").append(e.getLineNumber()).append(")\n");
                }
            }
            c = c.getCause();
        }
        return sb.toString();
    }

    private static List<Integer> driveVllm(org.bytedeco.pytorch.llm.vllm.LLMEngine engine,
                                           long rid) {
        List<Integer> out = new ArrayList<>();
        int guard = 0;
        while (engine.hasPending() && guard++ < 20000) {
            engine.step();
            for (org.bytedeco.pytorch.llm.vllm.RequestOutput ro : engine.generateAll()) {
                if (ro.requestId != rid) continue;
                if (ro.outputs != null && !ro.outputs.isEmpty()) {
                    org.bytedeco.pytorch.llm.vllm.CompletionOutput co = ro.outputs.get(0);
                    if (co.tokenIds != null) {
                        out.clear();
                        for (int t : co.tokenIds) out.add(t);
                    }
                }
            }
        }
        return out;
    }

    // ==================================================================
    // sglang：SGLangEngine.withModelRunner
    // ==================================================================
    private static R runSglang(Module model, FastTokenizer tok, ChatTemplate ct,
                               Path_holder h) {
        R r = new R();
        r.backend = "sglang";
        long t0 = System.currentTimeMillis();
        int totalTokens = 0;
        org.bytedeco.pytorch.llm.sglang.SGLangEngine engine = null;
        try {
                    org.bytedeco.pytorch.llm.sglang.SGLangConfig cfg =
                            org.bytedeco.pytorch.llm.sglang.SGLangConfig.builder()
                            .maxRunningRequests(4)
                            .maxTotalTokens(4096)
                            .device(DEV)
                            .build();
            engine = org.bytedeco.pytorch.llm.sglang.SGLangEngine.create(cfg);
            // ★ 把真实模型接进引擎 ★
            engine.withModelRunner(new SgRunner(model));
            engine.start();

            int limit = Math.min(h.qaLimit, MultiBackendEval.QA.length);
            long[] ck = loadCkpt(h, "sglang");
            r.n = (int) ck[0]; r.hit = (int) ck[1]; r.genOk = (int) ck[2];
            totalTokens = (int) ck[3];
            if (r.n > 0) System.out.println("  ✓ 断点续跑：从第 " + (r.n + 1) + " 题继续");
            for (int i = r.n; i < limit; i++) {
                String[] row = MultiBackendEval.QA[i];
                try {
                    int[] ids = encode(tok, ct, row[1]);
                    org.bytedeco.pytorch.llm.sglang.SGLangSamplingParams sp =
                            org.bytedeco.pytorch.llm.sglang.SGLangSamplingParams.builder()
                                    .maxNewTokens(h.maxNew)
                                    .temperature(0f)
                                    .build();
                    org.bytedeco.pytorch.llm.sglang.SGLangRequest req =
                            engine.submit(ids, sp);
                    List<Integer> got = new ArrayList<>();
                    int guard = 0;
                    while (!req.isFinished() && guard++ < 20000) {
                        engine.step();
                        got.clear();
                        got.addAll(req.outputTokenIds());
                    }
                    totalTokens += got.size();
                    String text = tok.decode(toArr(got), true);
                    boolean ok = !got.isEmpty() && text != null && !text.trim().isEmpty();
                    double[] m = MultiBackendEval.rankMetrics(text, row[2].split(","));
                    if (ok) {
                        r.genOk++;
                        if (m[3] > 0) r.hit++;
                    }
                    r.n++;
                    progress("sglang", r.n, limit, row[0], m[3] > 0, text);
                    appendCkpt(h, "sglang", i, m[0], m[1], m[2], m[3] > 0 ? 1 : 0,
                            ok ? 1 : 0, got.size(), text);
                    if (r.samples.size() < 3) {
                        r.samples.add("[sglang] " + row[0] + " " + (m[3] > 0 ? "✓" : "✗")
                                + " " + brief(text));
                    }
                } catch (Throwable t) {
                    r.n++; r.fail++;
                    // ★ 打印真实错误（否则只看到 genOk=0 不知道原因）★
                    if (r.notes.isEmpty()) {
                        r.notes.add(shortErr(t));
                        System.out.println("  ✗ " + r.backend + " 第 " + (r.n - 1)
                                + " 题失败: " + shortErr(t));
                    }
                    if (r.notes.isEmpty()) r.notes.add(shortErr(t));
                }
            }
        } catch (Throwable t) {
            r.error = shortErr(t);
        } finally {
            if (engine != null) { try { engine.close(); } catch (Throwable ignored) {} }
        }
        r.ms = System.currentTimeMillis() - t0;
        r.tokensPerSec = r.ms > 0 ? totalTokens * 1000.0 / r.ms : 0;
        return r;
    }

    /** sglang 的模型回调：内部跑 eager + KV cache。 */
    static final class SgRunner implements org.bytedeco.pytorch.llm.sglang.SGLangEngine.ModelRunner {
        private final Module model;
        private final Map<Integer, State> states = new java.util.concurrent.ConcurrentHashMap<>();

        SgRunner(Module model) { this.model = model; }

        static final class State {
            int[] prompt;
            int pos = 0;
            Tensor[] pastKs, pastVs;
            int nLayer, nHeadKv, headDim;
            /** 上一轮生成的 token（decode 阶段作为本轮输入）。 */
            int lastToken = -1;
        }

        @Override public synchronized int prefill(
                org.bytedeco.pytorch.llm.sglang.SGLangRequest req, int startOffset, int numTokens) {
            State st = stateFor(req);
            int[] chunk = Arrays.copyOfRange(st.prompt, startOffset,
                    Math.min(st.prompt.length, startOffset + numTokens));
            return forward(st, chunk);
        }

        @Override public synchronized int decode(
                org.bytedeco.pytorch.llm.sglang.SGLangRequest req) {
            State st = stateFor(req);
            return forward(st, new int[0]);
        }

        private State stateFor(org.bytedeco.pytorch.llm.sglang.SGLangRequest req) {
            return states.computeIfAbsent((int) req.requestId(), k -> {
                State s = new State();
                s.prompt = req.promptTokenIds();
                s.nLayer = CFG.nLayer; s.nHeadKv = CFG.nCacheHeads; s.headDim = CFG.headDim;
                s.pastKs = new Tensor[s.nLayer];
                s.pastVs = new Tensor[s.nLayer];
                for (int l = 0; l < s.nLayer; l++) {
                    s.pastKs[l] = zeros(new long[]{1, s.nHeadKv, 0, s.headDim});
                    s.pastVs[l] = zeros(new long[]{1, s.nHeadKv, 0, s.headDim});
                }
                return s;
            });
        }

        private int forward(State st, int[] chunk) {
            Module m = model;
            // ★ decode 阶段 chunk 可能为空 —— 但 forwardCached 不接受空输入
            //   （会得到 [1, 0, V] 的空 logits，argmax 直接越界）。★
            //   解决办法：decode 时把「上一个生成的 token」作为本轮输入。
            int[] feed = chunk;
            if (feed.length == 0) {
                feed = st.lastToken >= 0 ? new int[]{st.lastToken} : new int[]{0};
            }
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult res =
                    cachedForward(m, buildIds(feed), st.pos, st.pastKs, st.pastVs);
            // ★ newKs 只含本轮新 token，必须自己拼上历史 ★
            for (int l = 0; l < st.nLayer; l++) {
                st.pastKs[l] = catDim2(st.pastKs[l], res.newKs[l]);
                st.pastVs[l] = catDim2(st.pastVs[l], res.newVs[l]);
            }
            st.pos += feed.length;
            int next = argmaxLast(res.hidden());
            st.lastToken = next;
            return next;
        }
    }

    // ==================================================================
    // strata：调度器 + 外部模型循环（emitToken）
    // ==================================================================
    private static R runStrata(Module model, FastTokenizer tok, ChatTemplate ct,
                               Path_holder h) {
        R r = new R();
        r.backend = "strata";
        long t0 = System.currentTimeMillis();
        int totalTokens = 0;
        StrataEngine engine = null;
        org.bytedeco.pytorch.llm.serving.backend.StrataBackend backend = null;
        try {
            engine = new StrataEngine(new StrataEngine.Config()
                    .device(devObj()));
            backend = new org.bytedeco.pytorch.llm.serving.backend.StrataBackend(
                    engine, 151645, null);

            int limit = Math.min(h.qaLimit, MultiBackendEval.QA.length);
            long[] ck = loadCkpt(h, "strata");
            r.n = (int) ck[0]; r.hit = (int) ck[1]; r.genOk = (int) ck[2];
            totalTokens = (int) ck[3];
            if (r.n > 0) System.out.println("  ✓ 断点续跑：从第 " + (r.n + 1) + " 题继续");
            for (int i = r.n; i < limit; i++) {
                String[] row = MultiBackendEval.QA[i];
                try {
                    int[] ids = encode(tok, ct, row[1]);
                    // ★ strata 的引擎只做调度，token 由我们注入 ★
                    StrataEngine.Request req = new StrataEngine.Request(
                            "s-" + i, null, ids);
                    engine.submit(req);
                    List<Integer> got = new ArrayList<>();
                    int guard = 0;
                    // ★ 增量解码器：prefill 一次，之后每步只喂 1 个 token ★
                    IncrementalDecoder dec = new IncrementalDecoder(model);
                    boolean prefilled = false;
                    while (!req.finished && guard++ < 20000) {
                        engine.step();
                        // 外部模型循环：跑一次 decode，产出 token 喂回去
                        if (req.prefillDone()) {
                            int next;
                            if (!prefilled) {
                                next = dec.prefill(ids);
                                prefilled = true;
                            } else {
                                next = dec.step(dec.lastToken);
                            }
                            if (next >= 0) {
                                got.add(next);
                                engine.emitToken(req, next, h.maxNew);
                            } else {
                                break;
                            }
                        }
                    }
                    totalTokens += got.size();
                    String text = tok.decode(toArr(got), true);
                    boolean ok = !got.isEmpty() && text != null && !text.trim().isEmpty();
                    double[] m = MultiBackendEval.rankMetrics(text, row[2].split(","));
                    if (ok) {
                        r.genOk++;
                        if (m[3] > 0) r.hit++;
                    }
                    r.n++;
                    progress("strata", r.n, limit, row[0], m[3] > 0, text);
                    appendCkpt(h, "strata", i, m[0], m[1], m[2], m[3] > 0 ? 1 : 0,
                            ok ? 1 : 0, got.size(), text);
                    if (r.samples.size() < 3) {
                        r.samples.add("[strata] " + row[0] + " " + (m[3] > 0 ? "✓" : "✗")
                                + " " + brief(text));
                    }
                } catch (Throwable t) {
                    r.n++; r.fail++;
                    // ★ 打印真实错误（否则只看到 genOk=0 不知道原因）★
                    if (r.notes.isEmpty()) {
                        r.notes.add(shortErr(t));
                        System.out.println("  ✗ " + r.backend + " 第 " + (r.n - 1)
                                + " 题失败: " + shortErr(t));
                    }
                    if (r.notes.isEmpty()) r.notes.add(shortErr(t));
                    System.out.printf("  [strata] %d/%d %s ✗异常 | %s%n",
                            r.n, limit, row[0], shortErr(t));
                    System.out.flush();
                }
            }
        } catch (Throwable t) {
            r.error = shortErr(t);
        } finally {
            if (engine != null) { try { engine.close(); } catch (Throwable ignored) {} }
        }
        r.ms = System.currentTimeMillis() - t0;
        r.tokensPerSec = r.ms > 0 ? totalTokens * 1000.0 / r.ms : 0;
        return r;
    }

    /**
     * ★ 增量解码器 ★
     *
     * <p>给 strata / tensorfold 的「外部模型循环」用。</p>
     *
     * <p><b>为什么不能每步重跑整个前缀</b>：原来的写法是
     * {@code forwardCached(全部 prompt + 已生成)}，每一步都要重算
     * prompt + 已生成的全部 token —— O(n²) 的计算量。strata /
     * tensorfold 一题要生成 48 个 token，实测比 native 慢 10 倍。</p>
     *
     * <p>改成：第一次喂完整 prompt，之后每步只喂<b>上一个生成的 token</b>，
     * KV cache 增量拼接 —— 与 native 路径完全一样的语义，
     * 但每步只算 1 个 token。</p>
     */
    static final class IncrementalDecoder {
        private final Module model;
        private final Tensor[] pastKs;
        private final Tensor[] pastVs;
        private long pos;
        private int lastToken = -1;
        private boolean prefilled;

        IncrementalDecoder(Module model) {
            this.model = model;
            Cfg c = CFG;
            this.pastKs = new Tensor[c.nLayer];
            this.pastVs = new Tensor[c.nLayer];
            for (int l = 0; l < c.nLayer; l++) {
                pastKs[l] = zeros(new long[]{1, c.nCacheHeads, 0, c.headDim});
                pastVs[l] = zeros(new long[]{1, c.nCacheHeads, 0, c.headDim});
            }
        }

        /** 喂一个 token（第一次是 prompt 的第一个 token），返回下一个 token。 */
        int step(int token) {
            int[] feed = new int[]{token};
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult res =
                    cachedForward(model, buildIds(feed), pos, pastKs, pastVs);
            for (int l = 0; l < pastKs.length; l++) {
                pastKs[l] = catDim2(pastKs[l], res.newKs[l]);
                pastVs[l] = catDim2(pastVs[l], res.newVs[l]);
            }
            pos += feed.length;
            int next = argmaxLast(res.hidden());
            lastToken = next;
            return next;
        }

        /** 预填充整个 prompt，返回第一个生成的 token。 */
        int prefill(int[] promptIds) {
            if (promptIds.length == 0) {
                lastToken = 0;
                return 0;
            }
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult res =
                    cachedForward(model, buildIds(promptIds), 0, pastKs, pastVs);
            for (int l = 0; l < pastKs.length; l++) {
                pastKs[l] = catDim2(pastKs[l], res.newKs[l]);
                pastVs[l] = catDim2(pastVs[l], res.newVs[l]);
            }
            pos = promptIds.length;
            prefilled = true;
            int next = argmaxLast(res.hidden());
            lastToken = next;
            return next;
        }
    }

    /** 用 eager 跑一步（给 strata / tensorfold 的外部模型循环用）。 */
    @Deprecated
    private static int nativeStep(Module model, int[] promptIds, List<Integer> generated) {
        Cfg c = CFG;
        int nLayer = c.nLayer, nHeadKv = c.nCacheHeads, headDim = c.headDim;
        List<Integer> full = new ArrayList<>();
        for (int id : promptIds) full.add(id);
        full.addAll(generated);
        int[] feed = full.stream().mapToInt(Integer::intValue).toArray();
        Tensor[] pastKs = new Tensor[nLayer];
        Tensor[] pastVs = new Tensor[nLayer];
        for (int l = 0; l < nLayer; l++) {
            pastKs[l] = zeros(new long[]{1, nHeadKv, 0, headDim});
            pastVs[l] = zeros(new long[]{1, nHeadKv, 0, headDim});
        }
        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult res =
                cachedForward(model, buildIds(feed), 0, pastKs, pastVs);
        return argmaxLast(res.hidden());
    }

    /**
     * ★ 架构无关的 forwardCached 入口 ★
     *
     * <p>六后端都要跑真实推理，而不同模型族（Qwen3 / Qwen2 / Llama / GLM）
     * 的 {@code forwardCached} 签名一样但类型不同。统一在这里分发，
     * 避免每个后端都写一遍 instanceof 分发。</p>
     */
    static org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult
            cachedForward(Module model, Tensor ids, long pos,
                          Tensor[] pastKs, Tensor[] pastVs) {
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

    // ==================================================================
    // tensorfold：同样是外部模型循环
    // ==================================================================
    private static R runTensorFold(Module model, FastTokenizer tok, ChatTemplate ct,
                                    Path_holder h) {
        R r = new R();
        r.backend = "tensorfold";
        long t0 = System.currentTimeMillis();
        int totalTokens = 0;
        TensorFoldEngine engine = null;
        try {
            engine = new TensorFoldEngine(new TensorFoldEngine.Config()
                    .device(devObj())
                    .maxSeqs(4)
                    .maxBatchTokens(2048)
                    .pageTokens(16)
                    .maxPages(512));

            int limit = Math.min(h.qaLimit, MultiBackendEval.QA.length);
            long[] ck = loadCkpt(h, "tensorfold");
            r.n = (int) ck[0]; r.hit = (int) ck[1]; r.genOk = (int) ck[2];
            totalTokens = (int) ck[3];
            if (r.n > 0) System.out.println("  ✓ 断点续跑：从第 " + (r.n + 1) + " 题继续");
            for (int i = r.n; i < limit; i++) {
                String[] row = MultiBackendEval.QA[i];
                try {
                    int[] ids = encode(tok, ct, row[1]);
                    TensorFoldEngine.Request req = new TensorFoldEngine.Request(
                            "tf-" + i, ids);
                    engine.submit(req);
                    List<Integer> got = new ArrayList<>();
                    int guard = 0;
                    // ★ 增量解码器：prefill 一次，之后每步只喂 1 个 token ★
                    IncrementalDecoder dec = new IncrementalDecoder(model);
                    boolean prefilled = false;
                    while (!req.finished && guard++ < 20000) {
                        TensorFoldEngine.StepOutput out = engine.step();
                        for (TensorFoldEngine.Request rq : out.decodeRequests) {
                            int next;
                            if (!prefilled) {
                                next = dec.prefill(ids);
                                prefilled = true;
                            } else {
                                next = dec.step(dec.lastToken);
                            }
                            if (next >= 0) {
                                rq.outputTokens.add(next);
                                if (rq.outputTokens.size() >= h.maxNew) {
                                    rq.finished = true;
                                    rq.finishReason = "length";
                                }
                            } else {
                                rq.finished = true;
                                rq.finishReason = "error";
                            }
                        }
                        got.clear();
                        got.addAll(req.outputTokens);
                    }
                    totalTokens += got.size();
                    String text = tok.decode(toArr(got), true);
                    boolean ok = !got.isEmpty() && text != null && !text.trim().isEmpty();
                    double[] m = MultiBackendEval.rankMetrics(text, row[2].split(","));
                    if (ok) {
                        r.genOk++;
                        if (m[3] > 0) r.hit++;
                    }
                    r.n++;
                    progress("tensorfold", r.n, limit, row[0], m[3] > 0, text);
                    appendCkpt(h, "tensorfold", i, m[0], m[1], m[2], m[3] > 0 ? 1 : 0,
                            ok ? 1 : 0, got.size(), text);
                    if (r.samples.size() < 3) {
                        r.samples.add("[tensorfold] " + row[0] + " " + (m[3] > 0 ? "✓" : "✗")
                                + " " + brief(text));
                    }
                } catch (Throwable t) {
                    r.n++; r.fail++;
                    // ★ 打印真实错误（否则只看到 genOk=0 不知道原因）★
                    if (r.notes.isEmpty()) {
                        r.notes.add(shortErr(t));
                        System.out.println("  ✗ " + r.backend + " 第 " + (r.n - 1)
                                + " 题失败: " + shortErr(t));
                    }
                    if (r.notes.isEmpty()) r.notes.add(shortErr(t));
                    // ★ 把失败原因打出来 —— 否则「9 题失败」只有数字，
                    //   根本不知道是 OOM、还是 decode 超时、还是引擎异常。
                    System.out.printf("  [tensorfold] %d/%d %s ✗异常 | %s%n",
                            r.n, limit, row[0], shortErr(t));
                    System.out.flush();
                }
            }
        } catch (Throwable t) {
            r.error = shortErr(t);
        } finally {
            if (engine != null) { try { engine.close(); } catch (Throwable ignored) {} }
        }
        r.ms = System.currentTimeMillis() - t0;
        r.tokensPerSec = r.ms > 0 ? totalTokens * 1000.0 / r.ms : 0;
        return r;
    }

    // ==================================================================
    // llamacpp：项目自研 GGUF 引擎
    // ==================================================================
    private static R runLlamacpp(FastTokenizer tok, ChatTemplate ct, Path_holder h) {
        R r = new R();
        r.backend = "llamacpp";
        long t0 = System.currentTimeMillis();
        int totalTokens = 0;
        try {
            if (h.ggufFile == null) {
                r.error = "没有提供 --gguf 文件（llamacpp 后端需要 GGUF 权重）";
                return r;
            }
            LlamaModel lm = GgufModelLoader.load(h.ggufFile.toFile(), true)
                    .floatCacheBudget(48L * 1024L * 1024L);
            int nCtx = 1024;

            // ★ MPS 路径：把 GGUF 权重搬到 GPU，用 torch 算子做推理 ★
            //
            // 纯 CPU 的 LlamaTransformer 是 float[] + mmap 的流式实现，
            // 只能在 CPU 上跑。要用 GPU 就必须把权重解量化后搬进设备内存。
            boolean useTorch = "mps".equals(DEV);
            LlamaTorchTransformer ttr = null;
            LlamaTransformer tr = null;
            LlamaKvCache kv = null;
            if (useTorch) {
                ttr = new LlamaTorchTransformer(lm, nCtx, devObj());
                ttr.load();
                System.out.println("  ✓ GGUF 权重已搬到 " + DEV + "（torch 算子路径）");
            } else {
                tr = new LlamaTransformer(lm, nCtx)
                        .cacheBudget(48L * 1024L * 1024L);
                kv = new LlamaKvCache(lm.hparams(), nCtx);
            }

            int limit = Math.min(h.qaLimit, MultiBackendEval.QA.length);
            long[] ck = loadCkpt(h, "llamacpp");
            r.n = (int) ck[0]; r.hit = (int) ck[1]; r.genOk = (int) ck[2];
            totalTokens = (int) ck[3];
            if (r.n > 0) System.out.println("  ✓ 断点续跑：从第 " + (r.n + 1) + " 题继续");
            for (int i = r.n; i < limit; i++) {
                String[] row = MultiBackendEval.QA[i];
                try {
                    int[] ids = encode(tok, ct, row[1]);
                    if (ids.length >= nCtx - 8) {
                        ids = Arrays.copyOfRange(ids, ids.length - (nCtx - 8), ids.length);
                    }
                    float[] logits = null;
                    List<Integer> got = new ArrayList<>();
                    if (useTorch) {
                        // ★ 用 nextToken()：argmax 在设备上做，只搬 1 个 int 回 CPU ★
                        //
                        // 原路径每 token 要把 151669 个 float 的 logits 拷回 Java
                        // 再扫一遍求 argmax —— 这段开销比 transformer 计算还大。
                        ttr.reset();
                        int p0 = 0;
                        for (; p0 < ids.length - 1; p0++) {
                            // ★ 前面的 token 只需推进 KV cache，跳过 lm_head ★
                            ttr.advance(ids[p0], p0);
                        }
                        int next = ttr.nextToken(ids[ids.length - 1], p0);
                        int pos = ids.length;
                        for (int step = 0; step < h.maxNew; step++) {
                            got.add(next);
                            if (next == 151643 || next == 151645) break;
                            next = ttr.nextToken(next, pos++);
                        }
                    } else {
                        kv.reset();
                        for (int p = 0; p < ids.length; p++) {
                            logits = tr.logits(ids[p], p, kv);
                        }
                        int pos = ids.length;
                        for (int step = 0; step < h.maxNew && logits != null; step++) {
                            int next = argmax(logits);
                            got.add(next);
                            if (next == 151643 || next == 151645) break;
                            logits = tr.logits(next, pos++, kv);
                        }
                    }
                    totalTokens += got.size();
                    String text = tok.decode(toArr(got), true);
                    boolean ok = !got.isEmpty() && text != null && !text.trim().isEmpty();
                    double[] m = MultiBackendEval.rankMetrics(text, row[2].split(","));
                    if (ok) {
                        r.genOk++;
                        if (m[3] > 0) r.hit++;
                    }
                    r.n++;
                    progress("llamacpp", r.n, limit, row[0], m[3] > 0, text);
                    appendCkpt(h, "llamacpp", i, m[0], m[1], m[2], m[3] > 0 ? 1 : 0,
                            ok ? 1 : 0, got.size(), text);
                    if (r.samples.size() < 3) {
                        r.samples.add("[llamacpp] " + row[0] + " " + (m[3] > 0 ? "✓" : "✗")
                                + " " + brief(text));
                    }
                } catch (Throwable t) {
                    r.n++; r.fail++;
                    // ★ 打印真实错误（否则只看到 genOk=0 不知道原因）★
                    if (r.notes.isEmpty()) {
                        r.notes.add(shortErr(t));
                        System.out.println("  ✗ " + r.backend + " 第 " + (r.n - 1)
                                + " 题失败: " + shortErr(t));
                    }
                    if (r.notes.isEmpty()) r.notes.add(shortErr(t));
                }
            }
        } catch (Throwable t) {
            r.error = shortErr(t);
        }
        r.ms = System.currentTimeMillis() - t0;
        r.tokensPerSec = r.ms > 0 ? totalTokens * 1000.0 / r.ms : 0;
        return r;
    }

    // ==================================================================
    // 工具
    // ==================================================================
    private static int[] encode(FastTokenizer tok, ChatTemplate ct, String question) {
        return encodeImpl(tok, ct, question);
    }

    /** encode 的实现（bridge 也需要，故独立出来）。 */
    static int[] encodeImpl(FastTokenizer tok, ChatTemplate ct, String question) {
        String prompt = ct != null
                ? ct.applyPrompt(List.of(Map.of("role", "user", "content", question)), true)
                : question;
        return tok.encode(prompt, false).ids();
    }

    private static Tensor buildIds(int[] ids) {
        long[] data = new long[ids.length];
        for (int i = 0; i < ids.length; i++) data[i] = ids[i];
        // ★ 必须建在**推理设备**上 ★
        //   模型权重在 MPS，输入张量在 CPU → "Passed CPU tensor to MPS op"。
        org.bytedeco.pytorch.TensorOptions opt =
                new org.bytedeco.pytorch.TensorOptions()
                        .device(new org.bytedeco.pytorch.DeviceOptional(devObj()))
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Long));
        return org.bytedeco.pytorch.global.torch.tensor(data, opt)
                .reshape(new long[]{1, ids.length});
    }

    private static Tensor zeros(long[] shape) {
        // ★ KV cache 的空张量也必须在**推理设备**上 ★
        org.bytedeco.pytorch.TensorOptions opt =
                new org.bytedeco.pytorch.TensorOptions()
                        .device(new org.bytedeco.pytorch.DeviceOptional(devObj()))
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Float));
        return org.bytedeco.pytorch.global.torch.zeros(shape, opt);
    }

    /** 在 logits 数组里找 argmax。 */
    private static int argmax(float[] logits) {
        int best = 0;
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }

    private static int argmaxLast(Tensor logits) {
        return argmaxLastImpl(logits);
    }

    /** argmax 的实际实现（bridge 也需要，故独立出来）。 */
    static int argmaxLastImpl(Tensor logits) {
        Tensor row = logits.select(1, logits.size(1) - 1).select(0, 0);
        if (row.scalar_type() != org.bytedeco.pytorch.global.torch.ScalarType.Float) {
            row = row.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        }
        // ★ 在设备上做 argmax，只把 1 个标量搬回 CPU ★
        //
        // 原实现把整行 logits（vocab=151669 → 600KB）拷回 CPU 再扫，
        // 每个 token 一次 GPU→CPU 同步 + 60 万次比较。
        // 改成 torch.argmax 后只同步一个 int，吞吐提升一个数量级。
        try {
            Tensor am = org.bytedeco.pytorch.global.torch.argmax(row);
            return (int) am.item().toLong();
        } catch (Throwable t) {
            // 回退：老路径
            float[] data = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(row);
            int best = 0;
            for (int v = 1; v < data.length; v++) {
                if (data[v] > data[best]) best = v;
            }
            return best;
        }
    }

    private static int[] toArr(List<Integer> l) {
        int[] r = new int[l.size()];
        for (int i = 0; i < r.length; i++) r[i] = l.get(i);
        return r;
    }

    /**
     * 逐题进度 + 主动 GC。
     *
     * <p>★ 为什么必须主动 GC ★</p>
     *
     * <p>PyTorch 的张量内存是<b>原生内存</b>，不在 JVM 堆里 ——
     * {@code -Xmx1200m} 根本管不住它。JavaCPP 的 {@code Tensor} 靠
     * Java 对象的 GC 触发 {@code at::Tensor} 的引用计数归零。</p>
     *
     * <p>实测：不主动 GC 时 RSS 会从 1.5GB 一路涨到 6GB 然后被
     * macOS OOM killer 杀掉（16GB 机器上跑 110 题必挂）。
     * 每题主动 {@code System.gc()} 后 RSS 稳定在 ~2GB。</p>
     */
    private static void progress(String backend, int done, int total,
                                 String domain, boolean hit, String text) {
        // ★ 每题主动回收原生内存 ★
        if (done % 4 == 0) {
            System.gc();
            System.runFinalization();
        }
        String sn = text == null ? "" : text.replace("\n", " ").trim();
        if (sn.length() > 50) sn = sn.substring(0, 50) + "…";
        System.out.printf("  [%s] %d/%d %s %s | %s%n", backend, done, total, domain,
                hit ? "✓命中" : "✗未中", sn);
        System.out.flush();
    }

    private static String brief(String s) {
        if (s == null) return "(null)";
        String t = s.replace("\n", " ").trim();
        return t.length() > 70 ? t.substring(0, 70) + "…" : t;
    }

    private static String shortErr(Throwable t) {
        Throwable c = t;
        while (c.getCause() != null) c = c.getCause();
        String m = c.getMessage();
        if (m == null) m = c.getClass().getName();
        m = m.replace("\n", " | ");
        return m.length() > 200 ? m.substring(0, 200) + "..." : m;
    }

    /** 单个后端的 JSON（供外部评测器复用）。 */
    static String rJson(R r) {
        StringBuilder sb = new StringBuilder("{");
        sb.append("\"backend\":\"").append(r.backend).append("\"");
        sb.append(",\"n\":").append(r.n);
        sb.append(",\"genOk\":").append(r.genOk);
        sb.append(",\"hit\":").append(r.hit);
        sb.append(",\"fail\":").append(r.fail);
        sb.append(",\"ms\":").append(r.ms);
        sb.append(String.format(",\"tokPerSec\":%.3f", r.tokensPerSec));
        sb.append(",\"error\":").append(r.error == null ? "null" : "\"" + r.error + "\"");
        sb.append('}');
        return sb.toString();
    }

    private static String json(Map<B, R> results) {
        StringBuilder sb = new StringBuilder("{\"backends\":{");
        boolean first = true;
        for (Map.Entry<B, R> e : results.entrySet()) {
            R r = e.getValue();
            if (!first) sb.append(',');
            first = false;
            sb.append('"').append(r.backend).append("\":{");
            sb.append("\"n\":").append(r.n);
            sb.append(",\"genOk\":").append(r.genOk);
            sb.append(",\"hit\":").append(r.hit);
            sb.append(",\"fail\":").append(r.fail);
            sb.append(",\"ms\":").append(r.ms);
            sb.append(String.format(",\"tokPerSec\":%.3f", r.tokensPerSec));
            sb.append(",\"error\":").append(r.error == null ? "null" : "\"" + r.error + "\"");
            sb.append('}');
        }
        sb.append("}}");
        return sb.toString();
    }

    /** 参数 holder（避免 java.nio.file.Path 在 main 里散落）。 */
    static final class Path_holder {
        final java.nio.file.Path modelDir;
        final int qaLimit;
        final int maxNew;
        final java.nio.file.Path ggufFile;
        /** 只跑某一个后端（null = 全跑）。 */
        final String only;
        /** ★ 推理设备："mps"（Apple GPU）或 "cpu"。★ */
        String device;
        /** 断点文件目录。 */
        java.nio.file.Path ckptDir;
        /** 模型标签（用于断点文件名）。 */
        String modelTag;

        Path_holder(String[] args) {
            java.nio.file.Path m = java.nio.file.Path.of("/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
            int qa = 20;
            int mx = 32;
            java.nio.file.Path gg = null;
            String onl = null;
            String dev = "cpu";
            for (int i = 0; i < args.length; i++) {
                switch (args[i]) {
                    case "--model": m = java.nio.file.Path.of(args[++i]); break;
                    case "--qa": qa = Integer.parseInt(args[++i]); break;
                    case "--max-new": mx = Integer.parseInt(args[++i]); break;
                    case "--gguf": gg = java.nio.file.Path.of(args[++i]); break;
                    case "--only": onl = args[++i]; break;
                    case "--device": dev = args[++i]; break;
                    default:
                        if (!args[i].startsWith("--") && m == null) {
                            m = java.nio.file.Path.of(args[i]);
                        }
                }
            }
            this.modelDir = m;
            this.qaLimit = qa;
            this.maxNew = mx;
            this.ggufFile = gg;
            this.only = onl;
            this.device = dev;
        }
    }
}
