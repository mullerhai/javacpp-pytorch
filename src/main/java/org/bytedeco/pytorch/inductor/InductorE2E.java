/*
 * ★★★ Java Inductor 端到端验证（零 Python）★★★
 *
 * 路线：
 *   ① safetensors → eager Module (MPS)
 *   ② Java 侧 trace 多输入图（1 token + 28×2 KV = 57 输入）
 *   ③ 图 → Inductor IR
 *   ④ IR → C++ (直线 aoti_torch_* 调用) → clang++ → model.so → .pt2
 *   ⑤ AOTIModelPackageLoader 加载 → MPS 推理 → tok/s
 */
package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.autograd.*;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.StringVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;

public final class InductorE2E {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        String outDir = args.length > 1 ? args[1] : "target/inductor-out";

        // ================= 1. 加载模型 =================
        System.out.println("=== 1) 加载模型 (MPS) ===");
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        model.eval();
        PretrainedConfig cfg = bundle.config();
        final int L = cfg.numHiddenLayers();
        final int NH = cfg.numAttentionHeads();
        final int HD = cfg.headDim() > 0 ? cfg.headDim()
                : (int) (cfg.hiddenSize() / Math.max(1, NH));
        System.out.printf("  ✓ L=%d NH=%d HD=%d%n", L, NH, HD);

        ModuleAsHelper.remember(model);
        Module typed = ModuleAsHelper.recoverTyped(model);
        // ★ 不用 final ★
        // 加载 .pt2 之前要把 eager 模型的权重从 MPS 上释放掉
        // （统一内存下两份 1.5GB 会 OOM），所以后面要把引用置 null。
        Module target = (typed != null && !typed.isNull()) ? typed : model;

        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        final int pastLen = 8;

        // ================= 2. 构造 57 输入 =================
        System.out.println("=== 2) 构造多输入示例 ===");
        Tensor[] exInputs = new Tensor[1 + 2 * L];
        exInputs[0] = torch.tensor(new long[][]{{0L}}).to(dev, torch.kLong());
        for (int i = 0; i < L; i++) {
            exInputs[1 + i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
            exInputs[1 + L + i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
        }
        TensorVector tvInputs = new TensorVector();
        for (Tensor t : exInputs) tvInputs.push_back(t);

        // ================= 3. trace =================
        System.out.println("=== 3) trace 多输入图 ===");
        List<String> argNames = new ArrayList<>();
        argNames.add("input_ids");
        for (int i = 0; i < L; i++) argNames.add("past_key_" + i);
        for (int i = 0; i < L; i++) argNames.add("past_value_" + i);
        StringVector names = new StringVector();
        for (String s : argNames) names.push_back(s);

        final Module targetMod = target;
        final int L2 = L;
        final long pLen2 = pastLen;
        ModuleMultiForwardFunction fn = new ModuleMultiForwardFunction() {
            @Override public Tensor call(Module m, TensorVector ins) {
                Tensor ids = ins.get(0);
                Tensor[] pk = new Tensor[L2];
                Tensor[] pv = new Tensor[L2];
                for (int i = 0; i < L2; i++) {
                    pk[i] = ins.get(1 + i);
                    pv[i] = ins.get(1 + L2 + i);
                }
                org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                        ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) targetMod)
                                .forwardCached(ids, pLen2, pk, pv);
                return r.logits();
            }
        };

        long t0 = System.currentTimeMillis();
        System.gc();
        Thread.sleep(300);
        System.out.println("  (trace 中，1~3 分钟)…");
        System.out.flush();
        Graph graph = torch.trace_nn_module_multi_for_java(model, tvInputs, fn, names);
        System.out.printf("  ✓ trace 完成 %.1f s%n",
                (System.currentTimeMillis() - t0) / 1000.0);

        // ================= 4. 捕获 IR =================
        System.out.println("=== 4) 图 → IR ===");
        List<int[]> inShapes = new ArrayList<>();
        List<InductorIr.DType> inDtypes = new ArrayList<>();
        inShapes.add(new int[]{1, 1});
        inDtypes.add(InductorIr.DType.INT64);
        for (int i = 0; i < L; i++) {
            inShapes.add(new int[]{1, NH, pastLen, HD});
            inDtypes.add(InductorIr.DType.BFLOAT16);
        }
        for (int i = 0; i < L; i++) {
            inShapes.add(new int[]{1, NH, pastLen, HD});
            inDtypes.add(InductorIr.DType.BFLOAT16);
        }

        t0 = System.nanoTime();
        // ★ 磁盘后备：常量直接流式写盘，堆里不落地 1.5GB 权重 ★
        java.io.File outDirFile = new java.io.File(outDir);
        InductorGraphCapture.Capture cap =
                InductorGraphCapture.captureToDisk(graph, inShapes, inDtypes,
                        outDirFile, "Qwen3InductorMps");
        System.out.printf("  ✓ 捕获: %d 节点, %d 输入, %d 输出, %d 常量 (%.0f ms)%n",
                cap.graph.nodes.size(), cap.numInputs, cap.numOutputs,
                cap.graph.constants.size(), (System.nanoTime() - t0) / 1e6);
        System.out.printf("  ✓ 常量 blob: %s (%.1f MB)%n",
                cap.constStore.file().getAbsolutePath(),
                cap.constStore.size() / 1048576.0);

        Map<String, Integer> hist = new TreeMap<>();
        for (InductorIr.Node n : cap.graph.nodes) {
            hist.merge(n.kind, 1, Integer::sum);
        }
        System.out.println("  算子分布 (" + hist.size() + " 种):");
        for (Map.Entry<String, Integer> e : hist.entrySet()) {
            System.out.printf("    %-34s %d%n", e.getKey(), e.getValue());
        }
        System.out.println("  常量捕获失败 (" + InductorGraphCapture.constantFailures.size() + "):");
        for (int i = 0; i < Math.min(6, InductorGraphCapture.constantFailures.size()); i++) {
            System.out.println("    " + InductorGraphCapture.constantFailures.get(i));
        }

        // ================= 5. codegen + 编译 =================
        System.out.println("=== 5) IR → C++ → .so → .pt2 ===");
        InductorCompiler.Options o = new InductorCompiler.Options();
        o.outputDir(outDir);
        o.modelName("Qwen3InductorMps");
        o.device("mps");
        o.verbose(true);
        t0 = System.currentTimeMillis();
        // ★ 先关闭常量 store，再编译 ★
        // store 写的文件就是 outDir/<model>.constants.bin，编译阶段要
        // 读它（打包进 .pt2）。不先 close 的话，读到的是**写了一半**的
        // 文件（.pt2 里 constants.bin 长度不对 / 为 0）。
        cap.constStore.close();
        InductorCompiler.Result r = InductorCompiler.compile(
                cap.graph, cap.constStore, o);
        // ★ 释放源模型占用的内存 ★
        //
        // 加载 .pt2 时要把 751MB 的常量从 zip 解到临时目录、再拷到 MPS，
        // 峰值内存很高。如果 traced 的源模型（1.5GB 权重，还在 MPS 上）
        // 还活着，系统就会 OOM 把进程杀掉 —— 表现为「加载 .pt2 时无输出、
        // 进程消失」，没有任何 Java 异常，非常难查。
        //
        // TorchScript 的 Graph 是 JavaCPP 的原生指针，显式释放引用 +
        // 建议 GC，让 MPS 的缓存尽快归还给系统。
        //
        // 注意：**只关 Graph**。Module 还要给 ModuleAsHelper 用
        // （keyOf / forget），提前 close 会让后续 "This pointer address
        // is NULL"。
        try { graph.close(); } catch (Throwable ignore) { }
        System.gc();
        Thread.sleep(1500);
        System.out.println("  ✓ 已释放源模型内存");        System.out.printf("  ✓ 编译完成 (%.1f s)%n", (System.currentTimeMillis() - t0) / 1000.0);
        System.out.println("  " + r);
        System.out.println("  原生算子: " + r.nativeOps);
        System.out.println("  dispatcher 兜底: " + r.fallbackOps);
        System.out.println("  跳过: " + r.skipped);

        // ================= 6. 加载 .pt2 并推理 =================
        System.out.println("=== 6) 加载 .pt2 并推理 ===");
        // ★ 释放 eager 模型的显存 ★
        // eager 模型的权重还在 MPS 上占着 1.5GB，.pt2 加载时还要再
        // 拷一份 —— 统一内存下这一步会把机器压到 OOM。
        //
        // 注意：forget() 里会调 native 的 moduleObjectId()，如果对象
        // 已经被 GC 掉（address 变 0）会抛 NPE，所以要 try/catch。
        try {
            ModuleAsHelper.forget(target);
        } catch (Throwable ignore) {
            // 对象已被回收 —— 无所谓，本来就是要释放它。
        }
        target = null;
        typed = null;
        model = null;
        System.gc();
        try {
            Thread.sleep(2000);
        } catch (InterruptedException ignore) {
            Thread.currentThread().interrupt();
        }
        AOTIModelContainerRunner runner = AOTIPackageLoader.load(r.pt2Path, "Qwen3InductorMps");
        

        TensorVector warm = new TensorVector();
        warm.push_back(exInputs[0]);
        for (int i = 1; i < exInputs.length; i++) warm.push_back(exInputs[i]);
        TensorVector out = runner.run(warm);
        System.out.println("  ✓ 输出个数: " + out.size());

        // ================= 7. 压测 =================
        System.out.println("=== 7) 压测 (30 步) ===");
        int steps = 30;
        long tBench = System.nanoTime();
        for (int s = 0; s < steps; s++) {
            TensorVector iv = new TensorVector();
            iv.push_back(exInputs[0]);
            for (int i = 1; i < exInputs.length; i++) iv.push_back(exInputs[i]);
            runner.run(iv);
        }
        double ms = (System.nanoTime() - tBench) / 1e6 / steps;
        System.out.printf("  ✓ 每步 %.2f ms → %.1f tok/s%n", ms, 1000.0 / ms);
        System.out.printf("  ★ 目标 124 tok/s = %.2f ms/token%n", 1000.0 / 124);
        System.out.println("[完成]");
    }
}
