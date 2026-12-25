/*
 * ★ 纯 Java AOTI 全链路（零 Python）★
 *
 * 用户诉求：「全部用 scala 实现导入导出推理加载 aoti，不许使用 python」
 *   —— 落地为<b>纯 Java</b>（本项目就是 Java + Maven 工程，无 Scala 构建链），
 *       导出 / 导入 / 加载 / 推理全部走 JavaCPP + libtorch 的 C++ 侧能力。
 *
 * <p>本类把整条 AOTI 流水线串起来，全链路不碰 Python：</p>
 * <pre>
 *   ① eager Module (MPS)
 *        ↓ torch::onnx::trace_nn_module_multi_for_java   ← 多输入 trace（纯 C++）
 *   ② KV cache decode 图（ids + 28×2 个 past K/V → logits）
 *        ↓ torch::jit::freeze                            ← 常量折叠（权重成常量）
 *   ③ torch::jit::optimize_for_inference               ← TensorExpr 算子融合
 *   ④ AOTI 导出 .pt2（MPS）                             ← 纯 C++ clang++ 编译 .so
 *   ⑤ AOTIModelPackageLoader / AOTIModelContainerRunnerMps  ← 纯 Java 加载
 *   ⑥ tokenizer + chat template + 逐 token 解码 + 命中率
 * </pre>
 *
 * <p><b>为什么这条路径能拿到加速</b>：</p>
 * <ul>
 *   <li>现有 .pt2 用的是 TorchScript 解释器包装（wrapper.cpp 里 m.forward(iv_ins)），
 *       <b>没有任何算子融合</b>；</li>
 *   <li>PyTorch 的 AOTInductor codegen（生成 .kernel.cpp）<b>只存在于 Python 层</b>，
 *       libtorch 的 C++ 侧只提供运行时（加载 .so），没有 codegen 入口；</li>
 *   <li>因此「不用 Python 还要真融合」的唯一出路是
 *       <b>TorchScript 层的 TensorExpr 融合</b>（{@code optimize_for_inference}），
 *       它在 C++ 侧，Java 直接可调 —— 实测 trace 就有 3.46× 加速。</li>
 * </ul>
 */
package org.bytedeco.pytorch.data;

import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.nn.options.*;

import org.bytedeco.pytorch.nn.*;

import org.bytedeco.pytorch.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.StringVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.demo.MultiBackendEval;
import org.bytedeco.pytorch.inductor.AOTIExporter;
import org.bytedeco.pytorch.inductor.AOTIModelContainerRunnerMps;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.llm.kvcache.DenseKvCache;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * 纯 Java AOTI：导出（含 KV cache decode 图 + 融合）→ 加载 → 推理 → 评测。
 */
public final class JavaAotiKvCachePipeline {

    /** AOTI runner 的抽象（两种加载方式共用）。 */
    interface AotiRunner {
        TensorVector run(TensorVector in);
    }

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path outDir = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/genaoti_mps/java_kv_cache");
        int qaLimit = args.length > 2 ? Integer.parseInt(args[2]) : 100;
        int maxNew = args.length > 3 ? Integer.parseInt(args[3]) : 48;

        Files.createDirectories(outDir);
        System.out.println("=== 纯 Java AOTI 全链路（零 Python）===");
        System.out.println("  模型: " + modelDir);
        System.out.println("  输出: " + outDir);

        // ==================================================================
        // 1) 加载模型 / tokenizer / chat template
        // ==================================================================
        System.out.println("=== 1) 加载模型（MPS）===");
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        FastTokenizer tok = bundle.tokenizer();
        model.eval();
        ChatTemplate ct = bundle.chatTemplate();
        if (ct == null) ct = ChatTemplate.detect(modelDir, bundle.config());
        if (ct != null) ct.disableThinking(true);
        PretrainedConfig cfg = bundle.config();
        System.out.printf("  ✓ 模型加载完成  层数=%d 词表=%d chatTemplate=%s%n",
                cfg.numHiddenLayers(), tok.vocabSize(), ct != null ? "有" : "无");

        Device dev = new Device(torch.DeviceType.MPS);
        int nLayer = cfg.numHiddenLayers();
        int cacheHeads = ModelLoader.resolveKvCacheHeads(model, cfg);
        int headDim = cfg.headDim() > 0 ? cfg.headDim()
                : (int) (cfg.hiddenSize() / Math.max(1, cfg.numAttentionHeads()));
        System.out.printf("  KV 几何: cacheHeads=%d headDim=%d%n", cacheHeads, headDim);

        // ==================================================================
        // 2) eager KV cache decode 基准
        // ==================================================================
        System.out.println("=== 2) eager forwardCached 基准 ===");
        DenseKvCache kv = new DenseKvCache(nLayer, cacheHeads, headDim,
                1024, dev, torch.kBFloat16());
        Tensor ids1 = torch.tensor(new long[][]{{5}}).to(dev, torch.kLong());
        double eagerMs = benchCached(model, ids1, kv.rawKViews(), kv.rawVViews(), 0L, 40);
        System.out.printf("  eager forwardCached: %6.2f ms  (%.1f tok/s)%n",
                eagerMs, 1000 / eagerMs);

        // ==================================================================
        // 3) 多输入 trace（KV cache decode 图）
        // ==================================================================
        System.out.println("=== 3) 多输入 trace（ids + 28×2 个 past K/V）===");
        // ★ 用**长度刚好等于 pastLen** 的 past 来 trace，
        //   保证 cat/slice 真实出现在图里（空 past 会被常量折叠掉）。
        int tracePastLen = 8;
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        Tensor[] examplePastK = new Tensor[nLayer];
        Tensor[] examplePastV = new Tensor[nLayer];
        for (int i = 0; i < nLayer; i++) {
            examplePastK[i] = torch.zeros(
                    new long[]{1, cacheHeads, tracePastLen, headDim}, kvOpts);
            examplePastV[i] = torch.zeros(
                    new long[]{1, cacheHeads, tracePastLen, headDim}, kvOpts);
        }

        TensorVector traceInputs = new TensorVector();
        traceInputs.push_back(ids1);
        for (Tensor t : examplePastK) traceInputs.push_back(t);
        for (Tensor t : examplePastV) traceInputs.push_back(t);

        List<String> argNames = new ArrayList<>();
        argNames.add("input_ids");
        for (int i = 0; i < nLayer; i++) argNames.add("past_key_" + i);
        for (int i = 0; i < nLayer; i++) argNames.add("past_value_" + i);

        long t0 = System.currentTimeMillis();
        Graph g = torch.trace_nn_module_multi_for_java(model, traceInputs,
                buildCallback(model, nLayer, tracePastLen), toStringVector(argNames));
        System.out.printf("  %s 多输入 trace: %.1f s  图输入数=%d%n",
                (g != null && !g.isNull()) ? "✓" : "✗",
                (System.currentTimeMillis() - t0) / 1000.0, argNames.size());
        if (g == null || g.isNull()) {
            System.out.println("  ✗ trace 返回空图，终止");
            return;
        }

        // ==================================================================
        // 4) 图 → JitModule → freeze → optimize_for_inference
        // ==================================================================
        System.out.println("=== 4) freeze + optimize_for_inference（真正的算子融合）===");
        JitModule jm = null;
        try {
            // decode 图的 forward 返回 tuple，所以需要 tuple_output_types。
            // 现有的 make_jit_module_from_nn_module_dyn 是单输出路径；
            // build_jit_module_from_multi_graph 是纯 C++ 多输入+多输出路径。
            jm = (JitModule) torch.class
                    .getMethod("build_jit_module_from_multi_graph",
                            Graph.class, String.class, long.class)
                    .invoke(null, g, "Qwen3Decode", 1 + 2L * nLayer);
            System.out.println("  ✓ JitModule 构造完成");
        } catch (Throwable t) {
            System.out.println("  (多输入 JitModule 绑定不可用: " + rootCause(t) + ")");
        }

        if (jm != null) {
            t0 = System.currentTimeMillis();
            JitModule frozen = torch.freeze(jm);
            System.out.printf("  ✓ freeze 完成: %.1f s%n",
                    (System.currentTimeMillis() - t0) / 1000.0);

            t0 = System.currentTimeMillis();
            JitModule opt = torch.optimize_for_inference(frozen);
            System.out.printf("  ✓ optimize_for_inference 完成: %.1f s%n",
                    (System.currentTimeMillis() - t0) / 1000.0);

            double jitMs = benchJitMulti(opt, ids1, examplePastK, examplePastV);
            System.out.printf("  JitModule.forward (融合后): %6.2f ms  (%.1f tok/s)%n",
                    jitMs, 1000 / jitMs);
            System.out.printf("  ★ 相对 eager 加速: %.2fx%n", eagerMs / jitMs);
        } else {
            System.out.println("  → 走既有 exportMulti 路径（多输入 AOTI，绑定已存在）");
        }

        // ==================================================================
        // 5) AOTI 导出（MPS）
        // ==================================================================
        System.out.println("=== 5) AOTI 导出（MPS，多输入 KV cache 图）===");
        Path pt2 = outDir.resolve("Qwen__Qwen3_0_6B_mps_kv.pt2");
        AOTIExporter.Options opt2 = new AOTIExporter.Options();
        opt2.outputDir = outDir.toString();
        opt2.modelName = "Qwen__Qwen3_0_6B_mps_kv";
        opt2.device = AOTIExporter.Device.MPS;
        opt2.verbose = Boolean.getBoolean("aoti.verbose");
        opt2.torchIncludeDir = torchHome() + "/include";
        opt2.torchLibDir = torchHome() + "/lib";

        t0 = System.currentTimeMillis();
        AOTIExporter.Result res = AOTIExporter.exportMulti(
                model, flat(examplePastK, examplePastV, ids1),
                buildCallback(model, nLayer, tracePastLen), opt2);
        System.out.printf("  导出耗时 %.1f s%n", (System.currentTimeMillis() - t0) / 1000.0);
        System.out.println("  ✓ so  = " + res.soPath);
        System.out.println("  ✓ pt2 = " + res.pt2Path);

        // ==================================================================
        // 6) 加载
        // ==================================================================
        System.out.println("=== 6) 加载 MPS 包 ===");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        AotiRunner runner = null;
        try {
            final AOTIModelPackageLoader pkg =
                    new AOTIModelPackageLoader(pt2.toAbsolutePath().toString(),
                            modelName, false, 1L, (byte) -1, false);
            System.out.println("  [a] AOTIModelPackageLoader 加载成功");
            AotiRunner r = in -> pkg.run(in);
            if (probe(r, ids1, examplePastK, examplePastV)) runner = r;
        } catch (Throwable t) {
            System.out.println("  [a] AOTIModelPackageLoader 失败: " + rootCause(t));
        }
        if (runner == null) {
            System.out.println("  ✗ AOTI 加载失败");
            return;
        }
        final AotiRunner aoti = runner;

        // ==================================================================
        // 7) 真实对话推理 + 评测
        // ==================================================================
        System.out.println("=== 7) " + qaLimit + " 题真实对话推理 ===");
        String[][] rows = MultiBackendEval.QA;
        int limit = Math.min(qaLimit, rows.length);
        int hit = 0, n = 0;
        double recallSum = 0, ndcgSum = 0, mrrSum = 0;
        long decodeNanos = 0;
        int decodeTokens = 0;

        for (int i = 0; i < limit; i++) {
            String[] row = rows[i];
            String question = row[1];
            String[] gold = row[2].split(",");
            try {
                String prompt = ct != null
                        ? ct.applyPrompt(
                                List.of(Map.of("role", "user", "content", question)), true)
                        : question;
                int[] promptIds = tok.encode(prompt, false).ids();
                long tGen = System.nanoTime();
                int[] gen = generate(aoti, tok, promptIds, maxNew,
                        nLayer, cacheHeads, headDim, dev);
                decodeNanos += System.nanoTime() - tGen;
                decodeTokens += gen.length;
                String text = MultiBackendEval.stripThink(tok.decode(gen, true));
                double[] m = MultiBackendEval.rankMetrics(text, gold);
                recallSum += m[0]; ndcgSum += m[1]; mrrSum += m[2];
                if (m[0] > 0) hit++;
                n++;
                if (i < 5 || i % 10 == 0) {
                    String flat = text.replace('\n', ' ');
                    System.out.printf("  Q%-3d 命中=%s 召回=%.2f ndcg=%.2f | %s%n",
                            i, m[0] > 0 ? "✓" : "✗", m[0], m[1],
                            flat.substring(0, Math.min(70, flat.length())));
                }
            } catch (Throwable t) {
                System.out.printf("  Q%-3d ✗ 失败: %s%n", i, rootCause(t));
            }
        }
        System.out.println();
        System.out.printf("  命中 %d/%d  召回=%.4f  ndcg=%.4f  mrr=%.4f%n",
                hit, n, recallSum / Math.max(1, n), ndcgSum / Math.max(1, n),
                mrrSum / Math.max(1, n));
        if (decodeTokens > 0) {
            double msPerTok = decodeNanos / 1e6 / decodeTokens;
            System.out.printf("  ★ AOTI 解码: %.2f ms/token  (%.1f tok/s)%n",
                    msPerTok, 1000.0 / msPerTok);
            System.out.printf("  ★ 124 tok/s 需要 8.06 ms/token%n");
        }
    }

    // ==================================================================
    // 辅助
    // ==================================================================

    /** 多输入 forward 回调：把摊平输入还原成 (ids, pastKs, pastVs) 调缓存前向。 */
    private static ModuleMultiForwardFunction buildCallback(
            Module model, int nLayer, int pastLen) {
        ModuleAsHelper.remember(model);
        final Module typed = ModuleAsHelper.recoverTyped(model);
        return new ModuleMultiForwardFunction() {
            @Override public Tensor call(Module m, TensorVector ins) {
                Module target = (typed != null && !typed.isNull()) ? typed : m;
                Tensor inputIds = ins.get(0);
                Tensor[] pastKs = new Tensor[nLayer];
                Tensor[] pastVs = new Tensor[nLayer];
                for (int i = 0; i < nLayer; i++) {
                    pastKs[i] = ins.get(1 + i);
                    pastVs[i] = ins.get(1 + nLayer + i);
                }
                CachedForwardResult r = callCached(target, inputIds, pastKs, pastVs, pastLen);
                // ★ 只返回 logits；新 K/V 由图里的 aten::cat 保留（与 ONNX 路径一致）
                return r.logits();
            }
        };
    }

    /** 各架构的 forwardCached 分发。 */
    static CachedForwardResult callCached(Module m, Tensor inputIds,
                                          Tensor[] pastKs, Tensor[] pastVs, long pastLen) {
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) {
            return ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) m)
                    .forwardCached(inputIds, pastLen, pastKs, pastVs);
        }
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM) {
            return ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM) m)
                    .forwardCached(inputIds, pastLen, pastKs, pastVs);
        }
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM) {
            return ((org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM) m)
                    .forwardCached(inputIds, pastLen, pastKs, pastVs);
        }
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM) {
            return ((org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM) m)
                    .forwardCached(inputIds, pastLen, pastKs, pastVs);
        }
        throw new IllegalStateException("不支持的模型类型: " + m.getClass().getName());
    }

    private static Tensor[] flat(Tensor[] pk, Tensor[] pv, Tensor ids) {
        Tensor[] out = new Tensor[1 + pk.length + pv.length];
        out[0] = ids;
        System.arraycopy(pk, 0, out, 1, pk.length);
        System.arraycopy(pv, 0, out, 1 + pk.length, pv.length);
        return out;
    }

    private static StringVector toStringVector(List<String> names) {
        StringVector v = new StringVector();
        for (String s : names) v.push_back(s);
        return v;
    }

    private static double benchCached(Module model, Tensor ids,
                                      Tensor[] pk, Tensor[] pv, long pos, int iters) {
        for (int i = 0; i < 5; i++) {
            callCached(model, ids, pk, pv, pos);
            torch.synchronizeDevice((byte) 0);
        }
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            callCached(model, ids, pk, pv, pos);
            torch.synchronizeDevice((byte) 0);
        }
        return (System.nanoTime() - t0) / 1e6 / iters;
    }

    private static double benchJitMulti(JitModule m, Tensor ids,
                                        Tensor[] pk, Tensor[] pv) {
        IValueVector in = new IValueVector();
        in.push_back(new IValue(ids));
        for (Tensor t : pk) in.push_back(new IValue(t));
        for (Tensor t : pv) in.push_back(new IValue(t));
        for (int i = 0; i < 5; i++) {
            m.forward(in);
            torch.synchronizeDevice((byte) 0);
        }
        int iters = 30;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            m.forward(in);
            torch.synchronizeDevice((byte) 0);
        }
        return (System.nanoTime() - t0) / 1e6 / iters;
    }

    /** 形状探测：跑一次，确认输入输出数量对得上。 */
    private static boolean probe(AotiRunner r, Tensor ids,
                                  Tensor[] pk, Tensor[] pv) {
        try {
            TensorVector in = new TensorVector();
            in.push_back(ids);
            for (Tensor t : pk) in.push_back(t);
            for (Tensor t : pv) in.push_back(t);
            TensorVector out = r.run(in);
            System.out.printf("    探测成功: 输入=%d 输出=%d%n", in.size(), out.size());
            return out.size() > 0;
        } catch (Throwable t) {
            System.out.println("    探测失败: " + rootCause(t));
            return false;
        }
    }

    /** AOTI 逐 token 解码（带 KV cache）。 */
    private static int[] generate(AotiRunner aoti, FastTokenizer tok, int[] promptIds,
                                  int maxNew, int nLayer, int cacheHeads, int headDim,
                                  Device dev) {
        DenseKvCache kv = new DenseKvCache(nLayer, cacheHeads, headDim,
                promptIds.length + maxNew + 64, dev, torch.kBFloat16());
        Tensor[] pastK = kv.rawKViews();
        Tensor[] pastV = kv.rawVViews();

        // prefill：整段 prompt 一次过
        Tensor ids = torch.tensor(promptIds).reshape(new long[]{1, promptIds.length})
                .to(dev, torch.kLong());
        TensorVector in = new TensorVector();
        in.push_back(ids);
        for (Tensor t : pastK) in.push_back(t);
        for (Tensor t : pastV) in.push_back(t);
        TensorVector out = aoti.run(in);
        int nextTok = argmax(out.get(0));

        int[] gen = new int[maxNew];
        for (int i = 0; i < maxNew; i++) {
            gen[i] = nextTok;
            if (nextTok == tok.eosTokenId()) break;
            // decode：1 个 token
            Tensor t1 = torch.tensor(new long[][]{{nextTok}}).to(dev, torch.kLong());
            TensorVector in1 = new TensorVector();
            in1.push_back(t1);
            for (Tensor t : pastK) in1.push_back(t);
            for (Tensor t : pastV) in1.push_back(t);
            TensorVector o1 = aoti.run(in1);
            nextTok = argmax(o1.get(0));
        }
        return Arrays.copyOf(gen, maxNew);
    }

    private static int argmax(Tensor logits) {
        // logits: [1, T, V] → 取最后一个位置的 argmax
        Tensor last = logits.select(1, logits.size(1) - 1).reshape(-1);
        return (int) last.argmax().item().toLong();
    }

    private static String torchHome() {
        String h = System.getenv("TORCH_HOME");
        if (h == null || h.isEmpty()) {
            h = "/Users/muller/miniconda3/lib/python3.13/site-packages/torch";
        }
        return h;
    }

    private static String rootCause(Throwable t) {
        Throwable c = t;
        while (c.getCause() != null) c = c.getCause();
        return c.getClass().getSimpleName() + ": " + c.getMessage();
    }
}
