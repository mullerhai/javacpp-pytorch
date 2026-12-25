/*
 * AOTI 动态形状导出验证。
 *
 * 背景：现有 .pt2 是「shape 特化」的 —— trace 时序列长度被烘焙成常量 3，
 * 于是换任何别的长度都报：
 *   RuntimeError: shape '[1, 3, 16, 128]' is invalid for input of size N
 *
 * 解法：先走 make_jit_module_from_nn_module_dyn（seq_dim=1）把烘焙的
 * 序列长度改写成运行期表达式 aten::size(input, 1)，再把这个
 * 「动态形状 JitModule」交给 AOTIExporter.export(JitModule, ...)。
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.inductor.AOTIExporter;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleForwardBridge;

import java.nio.file.Files;
import java.nio.file.Path;

public final class AotiDynamicExport {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path outDir = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/genaoti_dyn/Qwen__Qwen3-0.6B");
        Files.createDirectories(outDir);

        System.out.println("=== 加载 eager 模型 ===");
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(modelDir);
        Module model = bundle.model();
        System.out.println("  ok: " + model.getClass().getSimpleName());

        // ---- 1) 造一个 3 token 的示例输入（跟现有 .pt2 一致）----
        Tensor ids = org.bytedeco.pytorch.global.torch.tensor(new long[]{1, 2, 3})
                .reshape(new long[]{1, 3});
        TensorVector inputs = new TensorVector();
        inputs.push_back(ids);

        // ---- 2) 动态形状 JitModule ----
        System.out.println("=== 动态形状 JitModule (seq_dim=1) ===");
        JitModule dyn = org.bytedeco.pytorch.global.torch.make_jit_module_from_nn_module_dyn(
                model, inputs, "Qwen3Dyn",
                ModuleForwardBridge.create(model), 1L);
        System.out.println("  ok");

        // ---- 3) 导出 AOTI ----
        System.out.println("=== AOTI 导出 ===");
        AOTIExporter.Options opt = new AOTIExporter.Options();
        opt.outputDir = outDir.toString();
        opt.modelName = "Qwen__Qwen3_0_6B_dyn";
        String torchHome = System.getenv("TORCH_HOME");
        if (torchHome == null || torchHome.isEmpty()) {
            torchHome = "/Users/muller/miniconda3/lib/python3.13/site-packages/torch";
        }
        opt.torchIncludeDir = torchHome + "/include";
        opt.torchLibDir = torchHome + "/lib";
        AOTIExporter.Result res = AOTIExporter.export(dyn, new Tensor[]{ids}, opt);
        System.out.println("  so   = " + res.soPath);
        System.out.println("  pt2  = " + res.pt2Path);

        // ---- 4) 加载并测各种长度 ----
        Path pt2 = Path.of(res.pt2Path);
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        AOTIModelPackageLoader loader =
                new AOTIModelPackageLoader(pt2.toAbsolutePath().toString(), modelName,
                        false, 1L, (byte) -1, false);
        System.out.println("=== 形状兼容性 ===");
        for (int len : new int[]{1, 2, 3, 4, 8, 16}) {
            try {
                TensorVector in = new TensorVector();
                in.push_back(org.bytedeco.pytorch.global.torch
                        .tensor(new long[len]).reshape(new long[]{1, len}));
                long t0 = System.currentTimeMillis();
                TensorVector out = loader.run(in);
                System.out.println("  len=" + len + "  ✓ shape="
                        + java.util.Arrays.toString(out.get(0).sizes().vec().get())
                        + "  (" + (System.currentTimeMillis() - t0) + " ms)");
            } catch (Throwable t) {
                System.out.println("  len=" + len + "  ✗ " + shortErr(t));
            }
        }
    }

    private static String shortErr(Throwable t) {
        Throwable c = t;
        while (c.getCause() != null) c = c.getCause();
        String m = c.getMessage();
        if (m == null) m = c.getClass().getName();
        m = m.replace("\n", " | ");
        return m.length() > 200 ? m.substring(0, 200) + "..." : m;
    }
}
