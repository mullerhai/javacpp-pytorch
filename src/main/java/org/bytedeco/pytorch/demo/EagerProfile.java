/*
 * 逐层剖析 eager MPS 解码路径：定位 36 tok/s 的真正瓶颈。
 *
 * <p><b>为什么需要这个</b>：用户问「量化到 int4/int8 后能不能到 300 tok/s」。
 * 要回答这个问题，必须先知道当前 BF16 的 36 tok/s 是被什么限制的：</p>
 * <ul>
 *   <li>如果是<b>权重读取带宽</b>限制 → 量化能线性提速（4bit ≈ 4×）。</li>
 *   <li>如果是<b>Java/JNI 调用开销</b>限制（每 token 上百次 JNI 往返）→
 *       量化一点用都没有，必须改批处理或 TorchScript。</li>
 *   <li>如果是<b>kernel launch 开销</b>限制（eager 模式几十层 × 多个算子）
 *       → 同样与量化无关。</li>
 * </ul>
 *
 * <p>所以本剖析器分别测量：</p>
 * <ol>
 *   <li>纯 {@code torch.mmm} 的 MPS 带宽（排除所有其他因素）；</li>
 *   <li>完整 {@code forwardCached} 单步耗时（含所有层、注意力、采样）；</li>
 *   <li>两者比值 → 得出「有效带宽」和「开销占比」。</li>
 * </ol>
 *
 * <p>用法：<code>EagerProfile [modelDir] [maxNew]</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.nn.Module;

public final class EagerProfile {

    public static void main(String[] args) throws Exception {
        String modelDir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        int maxNew = args.length > 1 ? Integer.parseInt(args[1]) : 32;

        Device dev = new Device(torch.kMPS());
        System.out.println("=== eager MPS 解码剖析 ===");

        long t0 = System.nanoTime();
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device("mps");
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromLocal(modelDir, lopt);
        Module model = bundle.model();
        model.eval();
        FastTokenizer tok = bundle.tokenizer();
        long tLoad = System.nanoTime() - t0;
        System.out.printf("  加载 + 分词器: %.2f s%n", tLoad / 1e9);

        int[] ids = tok.encodeToIds("请简要介绍人工智能的发展历史。", false);
        System.out.println("  prompt tokens = " + ids.length);

        // ---- 纯 matmul 带宽（作为上限参考）----
        double mmGbPerSec = benchPureMatmul(dev);

        // ---- 模型结构参数 ----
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
        long[] data = new long[ids.length];
        for (int i = 0; i < ids.length; i++) data[i] = ids[i];

        // prefill（一次性喂完整 prompt）
        long tp0 = System.nanoTime();
        CachedForwardResult res = SixBackendRealGenBridge.cachedForward(model,
                torch.tensor(data, i64), 0, pastKs, pastVs);
        res.hidden().cpu();
        long tPrefill = System.nanoTime() - tp0;
        for (int l = 0; l < nLayer; l++) {
            pastKs[l] = SixBackendRealGenBridge.catDim2(pastKs[l], res.newKs[l]);
            pastVs[l] = SixBackendRealGenBridge.catDim2(pastVs[l], res.newVs[l]);
        }
        System.out.printf("  prefill (%d tok): %.1f ms  → %.1f tok/s%n",
                ids.length, tPrefill / 1e6, ids.length / (tPrefill / 1e9));

        // decode（逐 token）
        long pos = ids.length;
        long[] one = new long[]{0};
        int steps = 0;
        long td0 = System.nanoTime();
        for (int step = 0; step < maxNew; step++) {
            res = SixBackendRealGenBridge.cachedForward(model,
                    torch.tensor(one, i64), pos, pastKs, pastVs);
            res.hidden().cpu();          // 同步
            for (int l = 0; l < nLayer; l++) {
                pastKs[l] = SixBackendRealGenBridge.catDim2(pastKs[l], res.newKs[l]);
                pastVs[l] = SixBackendRealGenBridge.catDim2(pastVs[l], res.newVs[l]);
            }
            pos++;
            steps++;
        }
        long tDecode = System.nanoTime() - td0;
        double tokPerSec = steps / (tDecode / 1e9);
        double msPerTok = tDecode / 1e6 / steps;

        System.out.printf("  decode: %d tok, %.2f ms/tok → %.2f tok/s%n",
                steps, msPerTok, tokPerSec);

        // ---- 推导结论 ----
        double weightBytes = 1.40e9;   // bf16 权重
        System.out.println();
        System.out.println("=== 瓶颈判定 ===");
        System.out.printf("  实测 decode:        %.2f tok/s  (%.2f ms/tok)%n", tokPerSec, msPerTok);
        System.out.printf("  纯 matmul 带宽:     %.1f GB/s%n", mmGbPerSec);
        double impliedGb = weightBytes * tokPerSec / 1e9;
        System.out.printf("  decode 若纯带宽受限，隐含有效带宽 = %.1f GB/s%n", impliedGb);
        System.out.printf("  → 权重读取只占理论峰值的 %.0f%%，其余 %.0f%% 是非权重开销%n",
                100.0 * impliedGb / mmGbPerSec, 100.0 * (1.0 - impliedGb / mmGbPerSec));
        System.out.println();
        System.out.println("  结论：若非权重开销占比高，则 int4/int8 量化对 tok/s 的提升远小于理论 4×/2×。");
    }

    /** 纯 matmul 带宽：把模型等效成一个 [15000 x 1024] 的大矩阵。 */
    private static double benchPureMatmul(Device dev) {
        TensorOptions bf16 = new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev));
        Tensor w = torch.randn(new long[]{15000, 1024}, bf16);
        Tensor x = torch.randn(new long[]{1024, 1}, bf16);
        for (int i = 0; i < 20; i++) torch.mm(w, x).cpu();
        long t0 = System.nanoTime();
        int iters = 200;
        for (int i = 0; i < iters; i++) torch.mm(w, x).cpu();
        long dt = System.nanoTime() - t0;
        double bytes = 15000.0 * 1024 * 2;
        return bytes * iters / (dt / 1e9) / 1e9;
    }

    private static Tensor zeros(Device dev, long[] shape) {
        return torch.zeros(shape,
                new TensorOptions(torch.kFloat()).device(new DeviceOptional(dev)));
    }
}
