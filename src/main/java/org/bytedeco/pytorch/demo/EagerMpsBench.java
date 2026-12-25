/*
 * 对照实验：eager MPS forwardCached  vs  AOTI(MPS) 容器 run
 * 同一个模型、同一份 KV cache、同样 20 步增量解码。
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM;
import org.bytedeco.pytorch.nn.ModuleAsHelper;

import java.nio.file.Path;

public final class EagerMpsBench {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of("/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        int nLayer = 28, nHeads = 16, headDim = 128, pastLen = 8, steps = 20;

        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        model.eval();
        ModuleAsHelper.remember(model);
        Module typed = ModuleAsHelper.recoverTyped(model);
        final Qwen3ForCausalLM q = (Qwen3ForCausalLM) typed;
        System.out.println("✓ 模型 = " + typed.getClass().getSimpleName());

        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        Tensor ids = torch.tensor(new long[][]{{0L}}).to(dev, torch.kLong());

        Tensor[] pk = new Tensor[nLayer], pv = new Tensor[nLayer];
        for (int i = 0; i < nLayer; i++) {
            pk[i] = torch.zeros(new long[]{1, nHeads, pastLen, headDim}, kvOpts);
            pv[i] = torch.zeros(new long[]{1, nHeads, pastLen, headDim}, kvOpts);
        }

        // 预热
        CachedForwardResult w = q.forwardCached(ids, pastLen, pk, pv);

        long t0 = System.nanoTime();
        for (int s = 0; s < steps; s++) {
            CachedForwardResult r = q.forwardCached(ids, pastLen + s, pk, pv);
        }
        double ms = (System.nanoTime() - t0) / 1e6 / steps;
        System.out.printf("  eager MPS forwardCached: %.2f ms/步 → %.1f tok/s%n",
                ms, 1000.0 / ms);
        System.out.printf("  logits dtype=%s device=%s%n",
                w.logits().dtype(), w.logits().device());
    }
}
