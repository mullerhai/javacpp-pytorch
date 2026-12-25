/*
 * 探针：确认 Qwen3 模型权重与示例输入各自在哪个设备上。
 *
 * 背景：AOTI MPS 导出时 trace 报 "Passed CPU tensor to MPS op"
 * （栈在 index_select_out_mps = embedding lookup），
 * 说明「权重在 MPS、输入在 CPU」或反过来。
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.nn.Module;

import java.nio.file.Path;

public final class DeviceProbe {
    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        boolean wantMps = args.length > 1 && "mps".equals(args[1]);

        AutoModelForCausalLM.LoadOptions opts = new AutoModelForCausalLM.LoadOptions();
        if (wantMps) {
            opts.device = "mps";
        }
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromDirectory(modelDir, opts);
        Module model = bundle.model();
        model.eval();

        System.out.println("=== 权重设备 ===");
        var params = model.parameters(true);
        for (long i = 0; i < Math.min(3, params.size()); i++) {
            Tensor p = params.get(i);
            System.out.println("  param[" + i + "] device = "
                    + p.device().str().getString()
                    + "  dtype=" + p.scalar_type());
        }
        params.close();

        System.out.println("=== 默认新建张量的设备 ===");
        Tensor ids = org.bytedeco.pytorch.global.torch.tensor(new long[]{1, 2, 3})
                .reshape(new long[]{1, 3});
        System.out.println("  torch.tensor(...) device = " + ids.device().str().getString());

        System.out.println("=== 前向 ===");
        try {
            Tensor out = model.forward(ids);
            System.out.println("  ✓ forward ok, out device = "
                    + out.device().str().getString()
                    + " shape=" + java.util.Arrays.toString(out.sizes().vec().get()));
        } catch (Throwable t) {
            Throwable c = t;
            while (c.getCause() != null) c = c.getCause();
            System.out.println("  ✗ forward 失败: " + c.getMessage());
        }
    }
}
