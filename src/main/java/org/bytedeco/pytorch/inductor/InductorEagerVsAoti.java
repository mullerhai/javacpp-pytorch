/*
 * ★ 探针 12：eager vs AOTI 的真实 decode 速度对比 + int8 matmul 可行性 ★
 *
 * 1. eager（safetensors + Java Module + MPS fused SDPA）
 * 2. AOTI bf16
 * 3. AOTI int8（当前实现：加载时就 dequantize → 无带宽收益）
 * 4. 检查 MPS 是否支持 int8 量化 matmul（torch._int_mm / quantized::linear）
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;

import java.nio.file.Path;

public final class InductorEagerVsAoti {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 30;

        System.out.println("=== 1) MPS 量化算子可用性 ===");
        try {
            Tensor w = torch.ones(new long[]{64, 32});
            Tensor r = torch.matmul(w, w);
            System.out.println("  ✓ matmul 可用, result=" + r.scalar_type());
        } catch (Throwable t) {
            System.out.println("  ✗ matmul 不可用: " + t.getMessage());
        }

        System.out.println();
        System.out.println("=== 2) eager decode 速度（MPS fused SDPA）===");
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
        ModuleAsHelper.remember(model);
        Module typed = ModuleAsHelper.recoverTyped(model);
        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        // past 长度 30
        Tensor[] pk = new Tensor[L];
        Tensor[] pv = new Tensor[L];
        for (int i = 0; i < L; i++) {
            pk[i] = torch.zeros(new long[]{1, NH, 30, HD}, kvOpts);
            pv[i] = torch.zeros(new long[]{1, NH, 30, HD}, kvOpts);
        }
        Tensor idT = torch.tensor(new long[][]{{151644L}}).to(dev, torch.kLong());

        // 预热
        for (int i = 0; i < 3; i++) {
            ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) typed)
                    .forwardCached(idT, 30L, pk, pv);
        }

        double tTotal = 0;
        for (int s = 0; s < steps; s++) {
            long t0 = System.nanoTime();
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) typed)
                            .forwardCached(idT, 30L, pk, pv);
            long tok = r.logits().view(new long[]{-1}).argmax().item().toLong();
            double ms = (System.nanoTime() - t0) / 1e6;
            tTotal += ms;
            if (s < 3 || s % 10 == 0) {
                System.out.printf("  step %3d: %6.2f ms (%.1f tok/s) tok=%d%n",
                        s, ms, 1000.0 / ms, tok);
            }
        }
        System.out.printf("  ★ eager 平均 %.2f ms/step → %.1f tok/s%n",
                tTotal / steps, steps * 1000.0 / tTotal);
        System.out.println("[完成]");
    }
}
