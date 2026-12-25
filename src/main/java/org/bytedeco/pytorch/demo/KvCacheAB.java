/*
 * ★ 决定性 A/B 测试 ★：KV cache 的「每步 cat」到底吃掉多少时间。
 *
 * <p><b>问题</b>：解码第 n 个 token 时，{@code greedyNative} 会做：</p>
 * <pre>
 *   for (int l = 0; l < nLayer; l++) {
 *       pastKs[l] = catDim2(pastKs[l], res.newKs[l]);   // 拷贝整个历史
 *       pastVs[l] = catDim2(pastVs[l], res.newVs[l]);
 *   }
 * </pre>
 *
 * <p>每一步都要把<b>整个 KV cache 复制一遍</b>。pastLen = n 时：</p>
 * <pre>
 *   每层每次 cat: n × 16 heads × 128 dim × 2 bytes = n × 4KB
 *   28 层 × 2 (K和V) = 56 次
 *   每 token 拷贝量  = 56 × n × 4KB
 *   n=512  →  117 MB/token  ←  比模型权重本身（1.2GB）只小一个数量级
 *   n=2048 →  470 MB/token
 * </pre>
 *
 * <p>这是<b>纯浪费</b>：标准做法是预分配一个 [B,H,maxLen,D] 的缓冲区，
 * 每次只写第 n 个位置（{@code copy_} 到一个 view），完全不拷贝历史。</p>
 *
 * <p>本测试做严格 A/B：</p>
 * <ol>
 *   <li><b>A</b>：当前实现（每步 cat 整个 cache）</li>
 *   <li><b>B</b>：预分配 buffer + 原地写入（只写 1 个 token 的位置）</li>
 * </ol>
 * 两者跑同样的 token 数、同样的同步方式，比较总耗时。</p>
 *
 * <p>用法：<code>KvCacheAB</code></p>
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

public final class KvCacheAB {

    public static void main(String[] args) throws Exception {
        String modelDir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 60;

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

        System.out.println("=== KV cache A/B 测试 ===");
        System.out.printf("  layers=%d heads=%d headDim=%d steps=%d%n",
                nLayer, nCacheHeads, headDim, steps);

        TensorOptions i64 = new TensorOptions(torch.kLong()).device(new DeviceOptional(dev));
        long[] one = new long[]{0};

        // =============================================================
        // A) 当前实现：每步 cat 整个 cache
        // =============================================================
        double aMs = runA(model, dev, i64, one, nLayer, nCacheHeads, headDim, steps);
        System.out.printf("%n  A) 每步 cat 整个 cache:      %7.2f ms/token  → %6.1f tok/s%n",
                aMs, 1000.0 / aMs);

        // =============================================================
        // B) 预分配 buffer + 原地写
        // =============================================================
        double bMs = runB(model, dev, i64, one, nLayer, nCacheHeads, headDim, steps);
        System.out.printf("  B) 预分配 buffer 原地写:    %7.2f ms/token  → %6.1f tok/s%n",
                bMs, 1000.0 / bMs);

        System.out.println();
        System.out.printf("  ⇒ KV cache 优化带来 %.2fx 提速（省掉 %.2f ms/token）%n",
                aMs / bMs, aMs - bMs);
    }

    /** A：当前实现。 */
    private static double runA(Module model, Device dev, TensorOptions i64, long[] one,
                               int nLayer, int nCacheHeads, int headDim, int steps) {
        Tensor[] pastKs = new Tensor[nLayer];
        Tensor[] pastVs = new Tensor[nLayer];
        for (int l = 0; l < nLayer; l++) {
            pastKs[l] = zeros(dev, new long[]{1, nCacheHeads, 0, headDim});
            pastVs[l] = zeros(dev, new long[]{1, nCacheHeads, 0, headDim});
        }
        long t0 = System.nanoTime();
        int done = 0;
        for (int s = 0; s < steps; s++) {
            CachedForwardResult r = SixBackendRealGenBridge.cachedForward(model,
                    torch.tensor(one, i64), s, pastKs, pastVs);
            for (int l = 0; l < nLayer; l++) {
                pastKs[l] = SixBackendRealGenBridge.catDim2(pastKs[l], r.newKs[l]);
                pastVs[l] = SixBackendRealGenBridge.catDim2(pastVs[l], r.newVs[l]);
            }
            r.hidden().cpu();       // 同步：这会吸收所有 cat 的 GPU 工作
            done++;
        }
        long dt = System.nanoTime() - t0;
        return dt / 1e6 / done;
    }

    /**
     * B：预分配 [1, H, maxLen, D] buffer，每步只把新 token 写到第 n 个位置。
     *
     * <p>但 forwardCached 需要「只含新 token 的 past」语义，所以这里用
     * {@code narrow} 取出有效前缀 —— <b>view，不是拷贝</b>。</p>
     */
    private static double runB(Module model, Device dev, TensorOptions i64, long[] one,
                               int nLayer, int nCacheHeads, int headDim, int steps) {
        int maxLen = steps + 8;
        Tensor[] bufK = new Tensor[nLayer];
        Tensor[] bufV = new Tensor[nLayer];
        // ★ dtype 必须跟模型一致（bf16）★
        //   用 float32 会报 "Expected query, key, and value to have the same dtype,
        //   but got query.dtype: c10::BFloat16 key.dtype: float"。
        TensorOptions cacheOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        for (int l = 0; l < nLayer; l++) {
            bufK[l] = torch.zeros(new long[]{1, nCacheHeads, maxLen, headDim}, cacheOpts);
            bufV[l] = torch.zeros(new long[]{1, nCacheHeads, maxLen, headDim}, cacheOpts);
        }
        long t0 = System.nanoTime();
        int done = 0;
        for (int s = 0; s < steps; s++) {
            // past = buffer 的前 s 个位置（view，零拷贝）
            Tensor[] pastKs = new Tensor[nLayer];
            Tensor[] pastVs = new Tensor[nLayer];
            for (int l = 0; l < nLayer; l++) {
                pastKs[l] = bufK[l].narrow(2, 0, s);
                pastVs[l] = bufV[l].narrow(2, 0, s);
            }
            CachedForwardResult r = SixBackendRealGenBridge.cachedForward(model,
                    torch.tensor(one, i64), s, pastKs, pastVs);
            // 只把新的 1 个 token 写进 buffer 的第 s 个位置（原地，不拷贝历史）
            for (int l = 0; l < nLayer; l++) {
                bufK[l].narrow(2, s, 1).copy_(r.newKs[l]);
                bufV[l].narrow(2, s, 1).copy_(r.newVs[l]);
            }
            r.hidden().cpu();
            done++;
        }
        long dt = System.nanoTime() - t0;
        return dt / 1e6 / done;
    }

    private static Tensor zeros(Device dev, long[] shape) {
        return torch.zeros(shape,
                new TensorOptions(torch.kFloat()).device(new DeviceOptional(dev)));
    }
}
