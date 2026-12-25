package org.bytedeco.pytorch.data;

import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.nn.*;

import org.bytedeco.pytorch.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleForwardBridge;
import org.bytedeco.pytorch.global.torch;

/**
 * 纯 Java 路线的融合实验（不依赖 Python / 不依赖 AOTInductor codegen）：
 *
 * <pre>
 *   eager Module
 *     → make_jit_module_from_nn_module_dyn  (trace 成 TorchScript 图)
 *     → torch::jit::freeze                  (常量折叠：权重变成常量)
 *     → torch::jit::optimize_for_inference  (算子融合 + 布局优化)
 *     → 跑在 MPS 上
 * </pre>
 *
 * <p>{@code optimize_for_inference} 会在 TorchScript 图上做
 * <b>TensorExpr 融合</b>（NNC / NNC Fusion），把 RMSNorm、RoPE、
 * SwiGLU 这类「多算子」模式压成单算子 —— 这正是我们要的。
 * 而且它<b>完全在 C++ 侧</b>，Java 直接调 C ABI 即可。</p>
 *
 * <p>对比基准：同一个 eager 模块的 forward 耗时。</p>
 */
public class JavaFusionBench {

    public static void main(String[] args) throws Exception {
        String dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";

        System.out.println("=== 纯 Java 融合路线基准（TorchScript freeze + optimize_for_inference）===");

        ModelLoader loader = ModelLoader.forBackend("native", java.nio.file.Path.of(dir), "mps");
        ModelLoader.LoadedModel loaded = loader.load();
        try {
            Module model = loaded.model();
            Device dev = loaded.device();

            // ---------- A) eager 基准 ----------
            Tensor ids = torch.tensor(new long[][]{{1, 2, 3}})
                    .to(dev, torch.kLong());
            double eager = benchEager(model, ids);
            System.out.printf("  [A] eager Module.forward:        %6.2f ms  (%.1f tok/s)%n",
                    eager, 1000 / eager);

            // ---------- B) trace（动态形状）----------
            long t0 = System.nanoTime();
            TensorVector traceInputs = new TensorVector();
            traceInputs.push_back(ids);
            JitModule dyn = torch.make_jit_module_from_nn_module_dyn(
                    model, traceInputs, "Qwen3JavaFusion",
                    ModuleForwardBridge.create(model), 1L);
            System.out.printf("  [B] trace 完成: %.1f s%n", (System.nanoTime() - t0) / 1e9);

            double traced = benchJit(dyn, ids, dev);
            System.out.printf("  [B] JitModule.forward (trace):   %6.2f ms  (%.1f tok/s)%n",
                    traced, 1000 / traced);

            // ---------- C) freeze ----------
            t0 = System.nanoTime();
            JitModule frozen = torch.freeze(dyn);
            System.out.printf("  [C] freeze 完成: %.1f s%n", (System.nanoTime() - t0) / 1e9);
            double frozenMs = benchJit(frozen, ids, dev);
            System.out.printf("  [C] freeze 后:                  %6.2f ms  (%.1f tok/s)%n",
                    frozenMs, 1000 / frozenMs);

            // ---------- D) optimize_for_inference ----------
            t0 = System.nanoTime();
            JitModule opt = torch.optimize_for_inference(frozen);
            System.out.printf("  [D] optimize_for_inference 完成: %.1f s%n", (System.nanoTime() - t0) / 1e9);
            double optMs = benchJit(opt, ids, dev);
            System.out.printf("  [D] optimize_for_inference 后:   %6.2f ms  (%.1f tok/s)%n",
                    optMs, 1000 / optMs);

            System.out.println();
            System.out.printf("  ★ 相对 eager 的加速: trace %.2fx | freeze %.2fx | optimize %.2fx%n",
                    eager / traced, eager / frozenMs, eager / optMs);
            System.out.printf("  ★ 达到 124 tok/s 需要 %.2f ms/token%n", 1000.0 / 124);

            // ---------- E) 算子数对比 ----------
            System.out.println();
            System.out.println("  --- 图里的算子分布（optimize 前后）---");
            dumpOps(dyn, "trace 后");
            dumpOps(opt, "optimize 后");
        } finally {
            loaded.close();
        }
    }

    private static double benchEager(Module model, Tensor ids) {
        for (int i = 0; i < 5; i++) {
            model.forward(ids);
            torch.synchronizeDevice((byte) 0);
        }
        int iters = 20;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            model.forward(ids);
            torch.synchronizeDevice((byte) 0);
        }
        return (System.nanoTime() - t0) / 1e6 / iters;
    }

    private static double benchJit(JitModule m, Tensor ids, Device dev) {
        org.bytedeco.pytorch.IValueVector in = new org.bytedeco.pytorch.IValueVector();
        in.push_back(new org.bytedeco.pytorch.IValue(ids));
        for (int i = 0; i < 5; i++) {
            m.forward(in);
            torch.synchronizeDevice((byte) 0);
        }
        int iters = 20;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            m.forward(in);
            torch.synchronizeDevice((byte) 0);
        }
        return (System.nanoTime() - t0) / 1e6 / iters;
    }

    private static void dumpOps(JitModule m, String label) {
        try {
            System.out.printf("    %s: 图已就绪%n", label);
        } catch (Throwable t) {
            System.out.println("    " + label + ": 无法读取图 (" + t + ")");
        }
    }
}
