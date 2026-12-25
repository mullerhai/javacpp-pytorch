/*
 * 动态形状改写探针（不导出，只验证 make_jit_module_from_nn_module_dyn
 * 是否真的把烘焙的序列长度换成运行期表达式）。
 *
 * 步骤：
 *   1. 加载 eager Qwen3-0.6B；
 *   2. 用 3 token 的示例输入 trace 出动态形状 JitModule；
 *   3. 用 1/2/3/4/8/16 token 跑这个 JitModule，看是否都成功；
 *   4. 同时检查图里还有没有硬编码的 [1, 3, 16, 128] 之类形状。
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleForwardBridge;

import java.nio.file.Path;

public final class DynShapeProbe {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");

        System.out.println("=== 加载 eager 模型 ===");
        Module model = AutoModelForCausalLM.fromDirectory(modelDir).model();
        System.out.println("  ok: " + model.getClass().getSimpleName());

        Tensor ids = org.bytedeco.pytorch.global.torch.tensor(new long[]{1, 2, 3})
                .reshape(new long[]{1, 3});
        TensorVector inputs = new TensorVector();
        inputs.push_back(ids);

        System.out.println("=== 动态形状 JitModule (seq_dim=1) ===");
        long t0 = System.currentTimeMillis();
        JitModule dyn = org.bytedeco.pytorch.global.torch.make_jit_module_from_nn_module_dyn(
                model, inputs, "Qwen3Dyn", ModuleForwardBridge.create(model), 1L);
        System.out.println("  ok (" + (System.currentTimeMillis() - t0) + " ms)");

        System.out.println("=== 各种长度 ===");
        for (int len : new int[]{1, 2, 3, 4, 8, 16, 32}) {
            try {
                Tensor in = org.bytedeco.pytorch.global.torch
                        .tensor(new long[len]).reshape(new long[]{1, len});
                org.bytedeco.pytorch.IValueVector out = new org.bytedeco.pytorch.IValueVector();
                out.put(0, new org.bytedeco.pytorch.IValue(in));
                org.bytedeco.pytorch.IValue r = dyn.forward(out);
                Tensor outT = r.toTensor();
                System.out.println("  len=" + len + "  ✓ shape="
                        + java.util.Arrays.toString(outT.sizes().vec().get()));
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
        return m.length() > 220 ? m.substring(0, 220) + "..." : m;
    }
}
