/*
 * ★ 端到端验证：优化前 vs 优化后 的解码速度与正确性 ★
 *
 * <p>对比两条路径生成<b>完全相同</b>的 token：</p>
 * <ol>
 *   <li><b>老路径</b>：每步 cat 整个 KV cache（168 次 cat/token）；</li>
 *   <li><b>新路径</b>：预分配 DenseKvCache，注意力层原地写入（0 次 cat/token）。</li>
 * </ol>
 *
 * <p>验证两件事：</p>
 * <ul>
 *   <li><b>正确性</b>：两条路径生成的 token 序列必须完全一致；</li>
 *   <li><b>速度</b>：新路径的 tok/s 必须显著更高。</li>
 * </ul>
 *
 * <p>用法：<code>KvOptVerify [modelDir] [steps]</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.kvcache.DenseKvCache;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.nn.Module;

import java.util.Arrays;

public final class KvOptVerify {

    public static void main(String[] args) throws Exception {
        String modelDir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 40;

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
            // ★ 用 numAttentionHeads（16），不是 numKeyValueHeads（8）★
            //   KV cache 存的是 **GQA repeat 之后** 的 K/V（head 数 = q head 数），
            //   因为 forwardCached 在 repeatKv 之后才返回 newK/newV。
            //   用 8 会在 cat 时报 "Expected size 8 but got size 16"。
            nCacheHeads = c.numAttentionHeads();
            headDim = c.headDim() > 0 ? c.headDim()
                    : c.hiddenSize() / Math.max(1, c.numAttentionHeads());
        } catch (Throwable ignored) {
        }

        System.out.println("=== KV cache 优化验证 ===");
        System.out.printf("  模型=%s layers=%d heads=%d dim=%d steps=%d%n",
                modelDir, nLayer, nCacheHeads, headDim, steps);

        TensorOptions i64 = new TensorOptions(torch.kLong()).device(new DeviceOptional(dev));
        long[] one = new long[]{0};

        // ---------------- A) 老路径 ----------------
        Tensor[] pastKs = new Tensor[nLayer];
        Tensor[] pastVs = new Tensor[nLayer];
        for (int l = 0; l < nLayer; l++) {
            pastKs[l] = torch.zeros(new long[]{1, nCacheHeads, 0, headDim},
                    new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));
            pastVs[l] = torch.zeros(new long[]{1, nCacheHeads, 0, headDim},
                    new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));
        }
        int[] outA = new int[steps];
        long t0 = System.nanoTime();
        for (int s = 0; s < steps; s++) {
            CachedForwardResult r = SixBackendRealGenBridge.cachedForward(model,
                    torch.tensor(one, i64), s, pastKs, pastVs);
            for (int l = 0; l < nLayer; l++) {
                pastKs[l] = SixBackendRealGenBridge.catDim2(pastKs[l], r.newKs[l]);
                pastVs[l] = SixBackendRealGenBridge.catDim2(pastVs[l], r.newVs[l]);
            }
            outA[s] = SixBackendRealGenBridge.argmaxLast(r.hidden());
            r.hidden().cpu();
        }
        double aMs = (System.nanoTime() - t0) / 1e6 / steps;

        // ---------------- B) 新路径（预分配 + 原地写）----------------
        int[] outB = new int[steps];
        double bMs;
        try (DenseKvCache kv = new DenseKvCache(nLayer, nCacheHeads, headDim,
                steps + 64, dev, torch.kBFloat16())) {
            long t1 = System.nanoTime();
            for (int s = 0; s < steps; s++) {
                Tensor[] pk = kv.rawKViews();
                Tensor[] pv = kv.rawVViews();
                CachedForwardResult r = SixBackendRealGenBridge.cachedForward(model,
                        torch.tensor(one, i64), s, pk, pv);
                kv.advance(1);
                outB[s] = SixBackendRealGenBridge.argmaxLast(r.hidden());
                r.hidden().cpu();
            }
            bMs = (System.nanoTime() - t1) / 1e6 / steps;
        } catch (Throwable t) {
            System.out.println("  新路径失败: " + t);
            return;
        }

        System.out.println();
        System.out.printf("  A) cat 路径      : %7.2f ms/token  → %6.1f tok/s%n", aMs, 1000.0 / aMs);
        System.out.printf("  B) 预分配原地写  : %7.2f ms/token  → %6.1f tok/s%n", bMs, 1000.0 / bMs);
        System.out.printf("  ⇒ 提速 %.2fx  (省 %.2f ms/token)%n", aMs / bMs, aMs - bMs);
        System.out.println();

        // ---------------- 正确性 ----------------
        boolean same = Arrays.equals(outA, outB);
        System.out.println("  正确性: " + (same ? "✓ 两条路径生成的 token 完全一致" : "✗ token 序列不一致"));
        if (!same) {
            System.out.println("    A: " + Arrays.toString(outA));
            System.out.println("    B: " + Arrays.toString(outB));
            int diff = 0;
            for (int i = 0; i < steps; i++) if (outA[i] != outB[i]) diff++;
            System.out.println("    差异位置数: " + diff + "/" + steps);
        }
    }
}
