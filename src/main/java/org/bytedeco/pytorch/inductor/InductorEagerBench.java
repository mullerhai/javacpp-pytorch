/*
 * ★ eager 对照基准：eager 模型的 decode 吞吐（MPS）★
 *
 * 用途：
 *   1) 回答「eager 是什么、怎么实现的、用什么后端」
 *   2) 建立对比基准 —— 编译图要跟 eager 比，不是跟 124 tok/s 空口比
 *
 * eager 的实现（本项目）：
 *   - 模型文件格式：**safetensors**（HF 原始权重），由
 *     AutoModelForCausalLM.fromDirectory() 加载
 *   - 推理后端：**纯 Java eager**（自己实现的
 *     Qwen3ForCausalLM / ModelingAttention / RMSNorm / SwiGLU），
 *     底层调 libtorch 的 at:: 算子（aten::matmul / aten::mul /
 *     aten::scaled_dot_product_attention …），设备 = MPS
 *   - 没有图捕获、没有编译、没有 kernel fusion
 *
 * ★ 与编译图的关键差别 ★
 *   eager 的 KV cache 走「**预分配 buffer + copy_**」路径
 *   （ModelingAttention.forwardCached 里的 preallocated 分支）：
 *     kBuf = pastK.narrow(2, pastLen, T); kBuf.copy_(k);
 *     k = pastK.narrow(2, 0, pastLen + T);
 *   → 每步只写 T 个 token，**零历史拷贝**，且不分配新的大张量。
 *
 *   而编译图里是 aten::cat(pastK, newK) → 每步重新分配并拷贝
 *   **整个历史**（O(n) 流量 + O(n) 分配）。
 *   → 这就是编译图反而比 eager 慢的根因之一。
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

public final class InductorEagerBench {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 50;
        int maxLen = args.length > 2 ? Integer.parseInt(args[2]) : 256;

        System.out.println("=== eager 模型加载 (safetensors, MPS) ===");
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
        System.out.printf("  ✓ L=%d NH=%d HD=%d%n", L, NH, HD);

        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        // ★ 预分配 KV buffer（eager 的快路径）★
        Tensor[] pastK = new Tensor[L];
        Tensor[] pastV = new Tensor[L];
        for (int i = 0; i < L; i++) {
            pastK[i] = torch.zeros(new long[]{1, NH, maxLen, HD}, kvOpts);
            pastV[i] = torch.zeros(new long[]{1, NH, maxLen, HD}, kvOpts);
        }

        long tok = 151644L;
        double[] ms = new double[steps];
        long pastLen = 0;

        System.out.println("=== eager decode 循环 ===");
        for (int s = 0; s < steps; s++) {
            Tensor idT = torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong());

            long t0 = System.nanoTime();
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) typed)
                            .forwardCached(idT, pastLen, pastK, pastV);
            Tensor logits = r.logits();
            // argmax 强制同步
            long next = logits.view(new long[]{-1}).argmax().item().toLong();
            ms[s] = (System.nanoTime() - t0) / 1e6;

            pastLen++;
            tok = next;

            if (s < 6 || s % 10 == 0) {
                System.out.printf("  step %3d: pastLen=%3d  %7.2f ms  (%.1f tok/s)%n",
                        s, pastLen, ms[s], 1000.0 / ms[s]);
            }
        }

        double sum = 0;
        int n = 0;
        for (int s = 5; s < steps; s++) { sum += ms[s]; n++; }
        System.out.println("=== eager 汇总 ===");
        System.out.printf("  平均 %.2f ms/step → %.1f tok/s%n",
                sum / n, n * 1000.0 / sum);
        System.out.println("[完成]");
    }
}
