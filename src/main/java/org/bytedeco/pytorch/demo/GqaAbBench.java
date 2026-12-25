package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.kvcache.DenseKvCache;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM;

/**
 * A/B 基准：MPS 原生 GQA（enable_gqa=true）vs 手工 repeatKv。
 *
 * <p>在<b>真实模型</b>上测，用 DenseKvCache（预分配、原地写）。</p>
 */
public class GqaAbBench {

    public static void main(String[] args) throws Exception {
        String dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 40;
        int ctx = args.length > 2 ? Integer.parseInt(args[2]) : 512;

        System.out.println("=== MPS 原生 GQA A/B 基准 ===");
        for (String flag : new String[]{"1", "0"}) {
            System.setProperty("pytorch.nativeGqa", flag);
            run(flag, dir, steps, ctx);
        }
        System.out.println();
        System.out.println("  (nativeGqa=1 → 用 MPS enable_gqa；nativeGqa=0 → 手工 repeatKv)");
    }

    private static void run(String flag, String dir, int steps, int ctx) throws Exception {
        System.out.println();
        System.out.printf("  --- nativeGqa=%s ---%n", flag);

        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device("mps");
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromLocal(dir, lopt);
        org.bytedeco.pytorch.nn.Module model = bundle.model();
        model.eval();

        var cfg = bundle.config();
        int nLayer = cfg.numHiddenLayers();
        int nHeads = cfg.numAttentionHeads();
        int nKv = cfg.numKeyValueHeads() > 0 ? cfg.numKeyValueHeads() : nHeads;
        int headDim = cfg.headDim() > 0 ? cfg.headDim()
                : cfg.hiddenSize() / Math.max(1, nHeads);

        Device dev = new Device(torch.kMPS());
        org.bytedeco.pytorch.global.torch.ScalarType dt =
                org.bytedeco.pytorch.global.torch.kBFloat16();

        // 设置 KV cache 的 head 数
        // ★ 注意：两条路径的 cache head 数必须与 attention 的 repeat 行为匹配 ★
        //   nativeGqa=1 → cache 存 nKvHeads 个头，SDPA 用 enable_gqa 广播
        //   nativeGqa=0 → cache 存 nHeads 个头，attention 手工 repeatKv
        int cacheHeads = "1".equals(flag) ? nKv : nHeads;
        if (model instanceof Qwen3ForCausalLM q3) {
            try {
                q3.model().layers.forEach(l -> l.self_attn.setKvCacheHeads(cacheHeads));
                System.out.printf("    kvCacheHeads=%d (nHeads=%d, nKv=%d)%n",
                        cacheHeads, nHeads, nKv);
            } catch (Throwable t) {
                System.out.println("    setKvCacheHeads 失败: " + t);
            }
        }

        try (DenseKvCache kv = new DenseKvCache(nLayer, cacheHeads, headDim, ctx, dev, dt)) {
            TensorOptions i64 = new TensorOptions(torch.kLong()).device(new DeviceOptional(dev));
            long[] one = new long[]{0};

            // 预热
            for (int i = 0; i < 5; i++) {
                CachedForwardResult r = SixBackendRealGenBridge.cachedForward(model,
                        torch.tensor(one, i64), 0, kv.rawKViews(), kv.rawVViews());
                kv.advance(1);
                r.hidden().cpu();
            }
            kv.rewind();

            int n = 0;
            long total = 0;
            for (int step = 0; step < steps; step++) {
                long t0 = System.nanoTime();
                CachedForwardResult r = SixBackendRealGenBridge.cachedForward(model,
                        torch.tensor(one, i64), kv.position(), kv.rawKViews(), kv.rawVViews());
                r.hidden().cpu();
                total += System.nanoTime() - t0;
                kv.advance(1);
                n++;
            }
            double ms = total / 1e6 / n;
            System.out.printf("    decode: %.3f ms/token  →  %.1f tok/s%n", ms, 1000 / ms);
        }
        model.close();
    }
}
