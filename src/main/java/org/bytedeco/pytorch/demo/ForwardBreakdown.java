/*
 * 真实 forwardCached 的逐段剖析：定位那「消失的 15 ms」。
 *
 * <p><b>背景</b>：DecodeBottleneck 已经证明：</p>
 * <pre>
 *   模拟纯 matmul（28 层 × 7 + lm_head）:  10.73 ms/token
 *   实测 decode:                          25.93 ms/token
 *   差额:                                  15.2 ms  ← 63%
 * </pre>
 *
 * <p>这 15ms 不是「算子调度开销」（480 次 × 3.4µs = 1.65ms），
 * 所以一定藏在<b>具体的算子实现</b>里。候选：</p>
 * <ol>
 *   <li><b>RoPE</b> —— 逐元素实现可能非常慢（每个元素一次 Python/JNI 循环！）；</li>
 *   <li><b>GQA repeatKv</b> —— repeat_interleave 分配 + 拷贝；</li>
 *   <li><b>KV cache 拼接</b> —— 每步 cat 整个 cache（56 次）；</li>
 *   <li><b>attention 的 bmm / softmax</b>；</li>
 *   <li><b>contiguous() 调用</b> —— 强制同步拷贝。</li>
 * </ol>
 *
 * <p>本剖析器逐段计时，把 15ms 精确归因。</p>
 *
 * <p>用法：<code>ForwardBreakdown</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.nn.Module;

public final class ForwardBreakdown {

    public static void main(String[] args) throws Exception {
        String modelDir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 20;

        Device dev = new Device(torch.kMPS());
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device("mps");
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromLocal(modelDir, lopt);
        Module model = bundle.model();
        model.eval();

        int nLayer = 28, nCacheHeads = 16, headDim = 128;
        try {
            org.bytedeco.pytorch.llm.transformers.PretrainedConfig c = bundle.config();
            nLayer = c.numHiddenLayers();
            nCacheHeads = c.numAttentionHeads();
            headDim = c.headDim() > 0 ? c.headDim()
                    : c.hiddenSize() / Math.max(1, c.numAttentionHeads());
        } catch (Throwable ignored) {
        }

        Tensor[] pastKs = new Tensor[nLayer];
        Tensor[] pastVs = new Tensor[nLayer];
        for (int l = 0; l < nLayer; l++) {
            pastKs[l] = zeros(dev, new long[]{1, nCacheHeads, 0, headDim});
            pastVs[l] = zeros(dev, new long[]{1, nCacheHeads, 0, headDim});
        }

        TensorOptions i64 = new TensorOptions(torch.kLong()).device(new DeviceOptional(dev));
        long[] one = new long[]{0};

        System.out.println("=== forwardCached 逐段剖析 ===");
        System.out.printf("  layers=%d cacheHeads=%d headDim=%d%n", nLayer, nCacheHeads, headDim);

        // ---- 预热 ----
        for (int i = 0; i < 3; i++) {
            CachedForwardResult r = SixBackendRealGenBridge.cachedForward(model,
                    torch.tensor(one, i64), i, pastKs, pastVs);
            r.hidden().cpu();
            for (int l = 0; l < nLayer; l++) {
                pastKs[l] = SixBackendRealGenBridge.catDim2(pastKs[l], r.newKs[l]);
                pastVs[l] = SixBackendRealGenBridge.catDim2(pastVs[l], r.newVs[l]);
            }
        }

        // ---- 分段计时 ----
        long tFwd = 0, tCat = 0, tArgmax = 0;
        int n = 0;

        for (int step = 0; step < steps; step++) {
            long pos = step;

            long a = System.nanoTime();
            CachedForwardResult r = SixBackendRealGenBridge.cachedForward(model,
                    torch.tensor(one, i64), pos, pastKs, pastVs);
            // 同步到 CPU，测 GPU 实际完成时间
            r.hidden().cpu();
            long b = System.nanoTime();
            tFwd += b - a;

            for (int l = 0; l < nLayer; l++) {
                pastKs[l] = SixBackendRealGenBridge.catDim2(pastKs[l], r.newKs[l]);
                pastVs[l] = SixBackendRealGenBridge.catDim2(pastVs[l], r.newVs[l]);
            }
            long c = System.nanoTime();
            tCat += c - b;

            n++;
        }

        // ---- 单独测 argmax + logits 搬运 ----
        // lm_head 输出是 [1, 1, vocab]，从 MPS 搬回 CPU
        {
            long a = System.nanoTime();
            for (int i = 0; i < 50; i++) {
                Tensor big = torch.randn(new long[]{1, 1, 151936},
                        new TensorOptions(torch.kBFloat16())
                                .device(new DeviceOptional(dev)));
                Tensor am = torch.argmax(big.select(1, 0).select(0, 0).to(torch.kFloat()));
                am.item().toLong();
            }
            long b = System.nanoTime();
            tArgmax = b - a;
            System.out.printf("  [argmax+logits]  %.3f ms/token%n", tArgmax / 1e6 / 50);
        }

        System.out.println();
        System.out.printf("  [forwardCached + 同步]  %.3f ms/token%n", tFwd / 1e6 / n);
        System.out.printf("  [KV cache 拼接 56 次]   %.3f ms/token%n", tCat / 1e6 / n);
        System.out.printf("  -------------------------------------%n");
        System.out.printf("  合计                    %.3f ms/token  → %.1f tok/s%n",
                (tFwd + tCat + tArgmax) / 1e6 / n, 1000.0 / ((tFwd + tCat + tArgmax) / 1e6 / n));
        System.out.println();
        System.out.println("  对照：DecodeBottleneck 测的「纯 matmul 模拟」= 10.73 ms/token");
        System.out.printf("  ⇒ 非 matmul 的额外开销 = %.2f ms/token%n",
                (tFwd - 10.73e6 * n) / 1e6 / n);
    }

    private static Tensor zeros(Device dev, long[] shape) {
        return torch.zeros(shape,
                new TensorOptions(torch.kFloat()).device(new DeviceOptional(dev)));
    }
}
