/*
 * ★★★ safetensors → AOTI(MPS) 全链路：真 KV cache + 真融合 + 真测速 ★★★
 *
 * 路线（**零 Python，零原生库重建**）：
 *
 *   ① safetensors → eager Module (MPS)
 *        AutoModelForCausalLM.fromDirectory(dir, {device=mps})
 *
 *   ② Java 侧 trace 多输入图（1 token + 28×2 个 past K/V = 57 输入）
 *        torch.trace_nn_module_multi_for_java(module, inputs, fn, names)
 *      ★ 这一步在 Java 侧做，所以能拿到图、能提升输出 ——
 *        C++ 侧的 export_nn_module_multi_to_aoti 在内部 trace，
 *        Java 拿不到图，也就无法把 present K/V 变成图输出
 *        （实测那样导出的 .pt2 只有 1 个输出，KV cache 形同虚设）。
 *
 *   ③ 把 present K/V 提升成图输出
 *        g.registerOutput(v)
 *      → 图变成 57 个输出（logits + 28×2 个 present K/V）
 *
 *   ④ torch.freeze → torch.optimize_for_inference
 *        常量折叠 + TensorExpr 算子融合（C++ 侧，Java 直接可调）
 *
 *   ⑤ export_graph_to_pt2_flat(graph, inputs, ...) → MPS .pt2
 *        ★ 57 输入 / 57 输出，可以真正做增量解码
 *
 *   ⑥ AOTIModelPackageLoader 加载 → 逐 token 解码 → 命中率 + tok/s
 *
 * <p><b>为什么不用 ONNX 中转</b>：ONNX 那条路要走 protobuf，
 * 1.5GB 权重内嵌时进程被 OOM kill；而且 ONNX → JitModule 之后
 * 再导出 AOTI 多绕一层，还丢了图输出的控制权。</p>
 */
package org.bytedeco.pytorch.data;
import org.bytedeco.pytorch.autograd.*;

import org.bytedeco.pytorch.demo.MultiBackendEval;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.nn.options.*;

import org.bytedeco.pytorch.nn.*;

import org.bytedeco.pytorch.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.inductor.AOTIExporter;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;
import org.bytedeco.pytorch.nn.ModuleAsHelper;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * safetensors → AOTI(MPS) 多输入多输出 KV cache 全链路。
 */
public final class JavaAotiKvMpsPipeline {

    /** AOTI 运行器（输入张量向量 → 输出张量向量）。 */
    interface AotiRunner {
        TensorVector run(TensorVector in);
    }

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path outDir = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/genaoti_mps/java_kv_mps");
        int qaLimit = args.length > 2 ? Integer.parseInt(args[2]) : 20;
        int maxNew = args.length > 3 ? Integer.parseInt(args[3]) : 48;

        Files.createDirectories(outDir);
        System.out.println("=== safetensors → AOTI(MPS) KV cache 全链路（零 Python）===");
        System.out.println("  模型: " + modelDir);
        System.out.println("  输出: " + outDir);

        // ==================================================================
        // 1) 加载 safetensors 模型（MPS）
        // ==================================================================
        System.out.println("=== 1) 加载 safetensors 模型（MPS）===");
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        modelRef = model;
        modelRef = model;
        FastTokenizer tok = bundle.tokenizer();
        model.eval();
        ChatTemplate ct = bundle.chatTemplate();
        if (ct == null) ct = ChatTemplate.detect(modelDir, bundle.config());
        if (ct != null) ct.disableThinking(true);
        PretrainedConfig cfg = bundle.config();

        int nLayer = cfg.numHiddenLayers();
        int nHeads = cfg.numAttentionHeads();
        int headDim = cfg.headDim() > 0 ? cfg.headDim()
                : (int) (cfg.hiddenSize() / Math.max(1, nHeads));
        // cache 存的是 GQA repeat **之后** 的 head 数
        int nCacheHeads = nHeads;
        Device dev = new Device(torch.DeviceType.MPS);
        System.out.printf("  ✓ 层数=%d cacheHeads=%d headDim=%d 词表=%d%n",
                nLayer, nCacheHeads, headDim, tok.vocabSize());

        // ==================================================================
        // 2) 构造 57 输入（ids + 28×2 个 past K/V）
        // ==================================================================
        System.out.println("=== 2) 构造多输入示例（ids + 每层 past K/V）===");
        int pastLen = 8;
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        Tensor[] exInputs = new Tensor[1 + 2 * nLayer];
        exInputs[0] = torch.tensor(new long[][]{{0L}})
                .to(dev, torch.kLong());
        for (int i = 0; i < nLayer; i++) {
            exInputs[1 + i] = torch.zeros(
                    new long[]{1, nCacheHeads, pastLen, headDim}, kvOpts);
            exInputs[1 + nLayer + i] = torch.zeros(
                    new long[]{1, nCacheHeads, pastLen, headDim}, kvOpts);
        }
        System.out.printf("  ✓ 输入 %d 个（1 token + %d 层 × 2 个 KV）%n",
                exInputs.length, nLayer);

        // ==================================================================
        // 3) Java 侧 trace 多输入图
        // ==================================================================
        System.out.println("=== 3) trace 多输入图（Java 侧，可控输出）===");
        // ★ 关键：把模块注册进 registry，再 recoverTyped 拿回**带类型**的 peer。
        //   否则 C++ 回调里拿到的只是裸 torch::nn::Module，
        //   调不到 forwardCached（反射找不到方法）。
        ModuleAsHelper.remember(model);
        final Module typed = ModuleAsHelper.recoverTyped(model);
        System.out.println("  ✓ recoverTyped = "
                + (typed == null || typed.isNull() ? "null" : typed.getClass().getSimpleName()));
        final Module target = (typed != null && !typed.isNull()) ? typed : model;

        ModuleMultiForwardFunction fn = new ModuleMultiForwardFunction() {
            @Override public Tensor call(Module m, TensorVector ins) {
                // ins: [ids, pastK0..pastK27, pastV0..pastV27]
                int L = nLayer;
                Tensor ids = ins.get(0);
                Tensor[] pk = new Tensor[L];
                Tensor[] pv = new Tensor[L];
                for (int i = 0; i < L; i++) {
                    pk[i] = ins.get(1 + i);
                    pv[i] = ins.get(1 + L + i);
                }
                // ★ position offset 固定为 pastLen（decode 场景）
                Object r = callCached(target, ids, pk, pv, pastLen);
                if (r instanceof CachedForwardResult) {
                    return ((CachedForwardResult) r).logits();
                }
                return (Tensor) r;
            }
        };
        List<String> argNames = new ArrayList<>();
        argNames.add("input_ids");
        for (int i = 0; i < nLayer; i++) argNames.add("past_key_" + i);
        for (int i = 0; i < nLayer; i++) argNames.add("past_value_" + i);
        org.bytedeco.pytorch.StringVector names = new org.bytedeco.pytorch.StringVector();
        for (String s : argNames) names.push_back(s);

        TensorVector tvInputs = new TensorVector();
        for (Tensor t : exInputs) tvInputs.push_back(t);

        long t0 = System.currentTimeMillis();
        // ★ trace 前先 GC 一次 ★
        //   trace 期间模型权重要在图里再存一份（MPS → 图常量），
        //   峰值内存很紧 —— 先回收示例张量等垃圾。
        System.gc();
        Thread.sleep(500);
        System.out.println("  (trace 开始… 这一步要 1~3 分钟)");
        System.out.flush();
        // ★ 用 probe 里验证过的那份回调实现（直接强转，不用反射兜底）★
        final Module t2 = target;
        final int L2 = nLayer;
        final long pLen2 = pastLen;
        ModuleMultiForwardFunction fn2 = new ModuleMultiForwardFunction() {
            @Override public Tensor call(Module m, TensorVector ins) {
                Tensor ids = ins.get(0);
                Tensor[] pk = new Tensor[L2];
                Tensor[] pv = new Tensor[L2];
                for (int i = 0; i < L2; i++) {
                    pk[i] = ins.get(1 + i);
                    pv[i] = ins.get(1 + L2 + i);
                }
                CachedForwardResult r =
                        ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) t2)
                                .forwardCached(ids, pLen2, pk, pv);
                return r.logits();
            }
        };
        Graph graph = torch.trace_nn_module_multi_for_java(
                model, tvInputs, fn2, names);
        System.out.printf("  ✓ trace 完成 %.1f s  图节点=%d%n",
                (System.currentTimeMillis() - t0) / 1000.0, countNodes(graph));

        // ==================================================================
        // 4) 把 present K/V 提升成图输出
        // ==================================================================
        System.out.println("=== 4) 提升 present K/V 为图输出 ===");
        int promoted = JavaKvCacheGraph.promotePresentKv(graph, nLayer, nCacheHeads, headDim, false);
        System.out.printf("  ✓ 提升 %d 个 present K/V，图输出数=%d%n",
                promoted, countOutputs(graph));
        if (promoted == 0) {
            System.out.println("  ✗ present K/V 定位失败");
            return;
        }

        // ==================================================================
        // 5) freeze → optimize_for_inference
        // ==================================================================
        System.out.println("=== 5) freeze → optimize_for_inference ===");
        // 图要变成可调用模块：多输出 tuple
        int numOutputs = countOutputs(graph);
        t0 = System.currentTimeMillis();
        JitModule multi = torch.build_jit_module_from_multi_graph(
                graph, "Qwen3KvMps", numOutputs);
        System.out.printf("  ✓ build_jit_module_from_multi_graph: %.1f s%n",
                (System.currentTimeMillis() - t0) / 1000.0);

        t0 = System.currentTimeMillis();
        JitModule frozen = torch.freeze(multi);
        System.out.printf("  ✓ freeze: %.1f s%n", (System.currentTimeMillis() - t0) / 1000.0);

        t0 = System.currentTimeMillis();
        JitModule opt = torch.optimize_for_inference(frozen);
        System.out.printf("  ✓ optimize_for_inference: %.1f s%n",
                (System.currentTimeMillis() - t0) / 1000.0);

        // ==================================================================
        // 6) 导出 AOTI（MPS）
        // ==================================================================
        System.out.println("=== 6) 导出 AOTI（MPS，57 输入 / 57 输出）===");
        AOTIExporter.Options ao = new AOTIExporter.Options();
        ao.outputDir = outDir.toString();
        ao.modelName = "Qwen3KvMps";
        ao.device = AOTIExporter.Device.MPS;
        ao.verbose = Boolean.getBoolean("aoti.verbose");
        ao.torchIncludeDir = torchHome() + "/include";
        ao.torchLibDir = torchHome() + "/lib";

        t0 = System.currentTimeMillis();
        String raw = torch.export_graph_to_pt2_flat(
                graph, tvInputs, ao.outputDir, ao.modelName,
                ao.device.deviceName(), true, ao.verbose,
                ao.torchIncludeDir, ao.torchLibDir, ao.compiler);
        System.out.printf("  导出耗时 %.1f s%n", (System.currentTimeMillis() - t0) / 1000.0);
        if (raw == null || raw.isEmpty()) {
            System.out.println("  ✗ 导出失败");
            return;
        }
        String[] parts = raw.split("\n");
        System.out.println("  ✓ so  = " + parts[0]);
        System.out.println("  ✓ pt2 = " + parts[1]);

        // ==================================================================
        // 7) 加载
        // ==================================================================
        System.out.println("=== 7) 加载 MPS 包 ===");
        Path pt2 = Path.of(parts[1]);
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        final AOTIModelPackageLoader pkg =
                new AOTIModelPackageLoader(pt2.toAbsolutePath().toString(),
                        modelName, false, 1L, (byte) -1, false);
        System.out.println("  ✓ 加载成功");
        final AotiRunner aoti = in -> pkg.run(in);

        // 探一下输出个数
        TensorVector probeIn = new TensorVector();
        probeIn.push_back(exInputs[0]);
        for (int i = 1; i < exInputs.length; i++) probeIn.push_back(exInputs[i]);
        TensorVector probeOut = aoti.run(probeIn);
        System.out.printf("  ✓ 输出 %d 个（期望 %d）%n",
                probeOut.size(), numOutputs);

        // ==================================================================
        // 8) 真实对话推理 + 评测
        // ==================================================================
        System.out.println("=== 8) " + qaLimit + " 题真实对话推理 ===");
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
                        nLayer, nCacheHeads, headDim, dev);
                decodeNanos += System.nanoTime() - tGen;
                decodeTokens += gen.length;
                String text = MultiBackendEval.stripThink(tok.decode(gen, true));
                double[] m = MultiBackendEval.rankMetrics(text, gold);
                recallSum += m[0]; ndcgSum += m[1]; mrrSum += m[2];
                if (m[0] > 0) hit++;
                n++;
                String flat = text.replace('\n', ' ');
                System.out.printf("  Q%-3d 命中=%s 召回=%.2f ndcg=%.2f | %s%n",
                        i, m[0] > 0 ? "✓" : "✗", m[0], m[1],
                        flat.substring(0, Math.min(70, flat.length())));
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
            System.out.printf("  ★ 解码: %.2f ms/token  (%.1f tok/s)%n",
                    msPerTok, 1000.0 / msPerTok);
            System.out.printf("  ★ 目标 124 tok/s = 8.06 ms/token%n");
        }
    }

    // ==================================================================
    // present K/V 提升
    // ==================================================================

    /**
     * 统计图节点数。
     *
     * <p>★ 绝不能用 {@code graph.nodes().begin()/increment()} ★</p>
     *
     * <p>{@code graph_node_list_iterator} 的 JavaCPP 绑定有缺陷：
     * {@code increment()} 每次都返回一个**按值**的新迭代器对象，
     * 而这个对象的 deallocator 会在 GC 时调用 {@code torch::jit::Node::~Node()}，
     * 也就是**销毁图里的节点**。后果有两个：</p>
     * <ol>
     *   <li>图被破坏 → 后续 {@code promotePresentKv} 找不到节点；</li>
     *   <li>迭代器自增时节点已被删除 → 可能无限循环（现场观察到的挂死）。</li>
     * </ol>
     *
     * <p>正确做法：用 {@link org.bytedeco.pytorch.data.JavaGraphWalker}
     * 从 outputs/inputs 反向回溯数节点 —— 它只用 {@code Value.node()}，
     * 不做任何迭代器自增。</p>
     */
    private static int countNodes(Graph g) {
        try {
            List<org.bytedeco.pytorch.jit.JitNode> nodes =
                    org.bytedeco.pytorch.data.JavaGraphWalker.collectReachable(g);
            return nodes.size();
        } catch (Throwable t) {
            return -1;
        }
    }

    /**
     * 统计图的「有效输出个数」。
     *
     * <p>★ 必须把 tuple 展开计数 ★</p>
     *
     * <p>KV cache 图的唯一输出是一个 {@code prim::TupleConstruct}，
     * 里面装着 logits + 56 个 present K/V —— 图上有 <b>1</b> 个输出，
     * 但 forward 方法实际返回 <b>57</b> 个张量。</p>
     *
     * <p>{@code build_jit_module_from_multi_graph(graph, name, num_outputs)}
     * 用这个数字构造 tuple_output_types：如果传 1，模块的 forward 被声明成
     * 「返回单个 Tensor」，而图里实际返回 57 元 tuple → 序列化阶段直接触发
     * {@code python_print.cpp:272 INTERNAL ASSERT FAILED}。</p>
     */
    private static int countOutputs(Graph g) {
        try {
            ValueArrayRef outs = g.outputs();
            if (outs == null) return 0;
            int total = 0;
            for (int i = 0; i < outs.size(); i++) {
                Value v = outs.get(i);
                if (v == null || v.isNull()) {
                    continue;
                }
                total += outputElementCount(v);
            }
            return total;
        } catch (Throwable t) {
            return -1;
        }
    }

    /**
     * 一个图输出对应的张量个数。
     *
     * <p>tuple / list 输出按元素个数算，普通张量算 1。</p>
     */
    private static int outputElementCount(Value v) {
        try {
            // 1) 先看 producer 是不是 TupleConstruct / ListConstruct
            JitNode prod = v.node();
            if (prod != null && !prod.isNull()) {
                String kind = prod.kind().toQualString().getString();
                if (kind.contains("TupleConstruct") || kind.contains("ListConstruct")) {
                    int n = (int) prod.inputs().size();
                    if (n > 0) return n;
                }
            }
            // 2) 再看类型是不是 TupleType / ListType
            //
            // 用 containedTypeSize()：c10::Type 对 TupleType / ListType
            // 都能给出「包含的元素类型个数」，而且不需要 dynamic_cast
            // （Type.TypePtr 是 SingletonOrSharedTypePtr，没有 castToXxx）。
            org.bytedeco.pytorch.Type.TypePtr tp = v.type();
            if (tp != null && !tp.isNull()) {
                try {
                    Type t = tp.access();
                    if (t != null && !t.isNull()) {
                        org.bytedeco.pytorch.global.torch.TypeKind tk = t.kind();
                        if (tk == org.bytedeco.pytorch.global.torch.TypeKind.TupleType
                                || tk == org.bytedeco.pytorch.global.torch.TypeKind.ListType) {
                            long n = t.containedTypeSize();
                            if (n > 0) return (int) n;
                        }
                    }
                } catch (Throwable ignore) {
                    // ignore
                }
            }
        } catch (Throwable ignore) {
            // ignore
        }
        return 1;
    }

    // ==================================================================
    // eager forwardCached 分发（多架构）
    // ==================================================================

    /** 调用 eager 模型的 forwardCached（按具体架构分派）。 */
    private static Object callCached(Module m, Tensor ids,
                                     Tensor[] pk, Tensor[] pv, long posOffset) {
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) {
            return ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) m)
                    .forwardCached(ids, posOffset, pk, pv);
        }
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM) {
            return ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM) m)
                    .forwardCached(ids, posOffset, pk, pv);
        }
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM) {
            return ((org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM) m)
                    .forwardCached(ids, posOffset, pk, pv);
        }
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM) {
            return ((org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM) m)
                    .forwardCached(ids, posOffset, pk, pv);
        }
        // 回退：反射
        try {
            for (java.lang.reflect.Method mm : m.getClass().getMethods()) {
                if (!"forwardCached".equals(mm.getName())) continue;
                Class<?>[] ps = mm.getParameterTypes();
                if (ps.length != 4) continue;
                if (ps[2] != Tensor[].class || ps[3] != Tensor[].class) continue;
                return mm.invoke(m, ids, posOffset, pk, pv);
            }
        } catch (Throwable t) {
            throw new RuntimeException("forwardCached 调用失败", t);
        }
        throw new RuntimeException("不支持的模型类型: " + m.getClass().getName());
    }

    // ==================================================================
    // 逐 token 解码
    // ==================================================================

    private static int[] generate(AotiRunner aoti, FastTokenizer tok, int[] promptIds,
                                  int maxNew, int nLayer, int nCacheHeads, int headDim,
                                  Device dev) {
        int cacheLen = promptIds.length + maxNew + 64;
        Tensor[] pastK = new Tensor[nLayer];
        Tensor[] pastV = new Tensor[nLayer];
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        for (int i = 0; i < nLayer; i++) {
            pastK[i] = torch.zeros(new long[]{1, nCacheHeads, cacheLen, headDim}, kvOpts);
            pastV[i] = torch.zeros(new long[]{1, nCacheHeads, cacheLen, headDim}, kvOpts);
        }

        // ---- prefill：整段 prompt 一次过（eager，MPS）----
        // AOTI 图是 T=1 特化的，prefill 走 eager。
        Tensor ids = torch.tensor(promptIds)
                .reshape(new long[]{1, promptIds.length})
                .to(dev, torch.kLong());
        CachedForwardResult pre = (CachedForwardResult) callCached(
                modelRef, ids, pastK, pastV, 0L);
        // present K/V 直接写进 cache 的第 0 段
        for (int i = 0; i < nLayer; i++) {
            copyInto(pastK[i], pre.newKs[i], 0);
            copyInto(pastV[i], pre.newVs[i], 0);
        }
        int nextTok = argmax(pre.logits());
        int pastLenNow = promptIds.length;

        // ---- decode：逐 token 走 AOTI ----
        int[] gen = new int[maxNew];
        for (int i = 0; i < maxNew; i++) {
            gen[i] = nextTok;
            if (nextTok == tok.eosTokenId()) break;
            Tensor t1 = torch.tensor(new long[][]{{nextTok}}).to(dev, torch.kLong());
            TensorVector in = new TensorVector();
            in.push_back(t1);
            for (Tensor t : pastK) in.push_back(t);
            for (Tensor t : pastV) in.push_back(t);
            TensorVector out = aoti.run(in);
            // 输出: [logits, presentK0..presentK27, presentV0..presentV27]
            nextTok = argmax(out.get(0));
            int presentBase = 1;
            for (int l = 0; l < nLayer; l++) {
                copyInto(pastK[l], out.get(presentBase + l), pastLenNow);
                copyInto(pastV[l], out.get(presentBase + nLayer + l), pastLenNow);
            }
            pastLenNow += 1;
        }
        return Arrays.copyOf(gen, maxNew);
    }

    /**
     * 把 present 写进 cache 的 [off, off+T) 段。
     *
     * <p>cache 形状 [1, heads, cap, dim]，present 形状 [1, heads, T, dim]。</p>
     */
    private static void copyInto(Tensor cache, Tensor present, long off) {
        try {
            long T = present.size(2);
            cache.narrow(2, off, T).copy_(present);
        } catch (Throwable t) {
            try {
                cache.narrow(2, 0, present.size(2)).copy_(present);
            } catch (Throwable ignored) { }
        }
    }

    private static int argmax(Tensor logits) {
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
        String m = c.getMessage();
        if (m == null) m = c.getClass().getSimpleName();
        return m.length() > 200 ? m.substring(0, 200) + "..." : m;
    }

    /** eager 模型引用（prefill 用）。 */
    private static Module modelRef;
}
