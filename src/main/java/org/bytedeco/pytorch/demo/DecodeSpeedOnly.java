package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.kvcache.DenseKvCache;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.nn.Module;

import java.nio.file.Path;

/**
 * ★ 纯 decode 速度测量（不含 prefill / 分词 / QA 评分）★
 *
 * <p>用于精确比较优化前后的 decode 吞吐。</p>
 */
public class DecodeSpeedOnly {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 60;
        int ctx = args.length > 2 ? Integer.parseInt(args[2]) : 512;

        String backend = System.getProperty("bench.backend", "native");

        System.out.println("=== 纯 decode 速度测量 ===");
        System.out.printf("  backend=%s  dir=%s  steps=%d  ctx=%d%n",
                backend, dir.getFileName(), steps, ctx);

        ModelLoader loader = ModelLoader.forBackend(backend, dir, "mps");
        ModelLoader.LoadedModel loaded = loader.load();
        Module model = loaded.model();
        var cfg = loaded.config();

        int nLayer = cfg.numHiddenLayers();
        int headDim = cfg.headDim() > 0 ? cfg.headDim()
                : cfg.hiddenSize() / Math.max(1, cfg.numAttentionHeads());
        int cacheHeads = ModelLoader.resolveKvCacheHeads(model, cfg);

        Device dev = loaded.device();
        TensorOptions i64 = new TensorOptions(torch.kLong()).device(new DeviceOptional(dev));

        try (DenseKvCache kv = new DenseKvCache(nLayer, cacheHeads, headDim,
                ctx + steps + 16, dev, torch.kBFloat16())) {

            // ---- prefill（不计入 decode 计时）----
            long[] prompt = new long[32];
            for (int i = 0; i < prompt.length; i++) prompt[i] = 1000 + i;
            Tensor ids = torch.tensor(new long[][]{prompt}, i64);
            CachedForwardResult r = SixBackendRealGenBridge.cachedForward(
                    model, ids, 0, kv.rawKViews(), kv.rawVViews());
            kv.advance(prompt.length);
            r.hidden().cpu();  // 同步 prefill

            // ---- 预热 ----
            for (int i = 0; i < 5; i++) {
                CachedForwardResult w = SixBackendRealGenBridge.cachedForward(
                        model, torch.tensor(new long[][]{new long[]{1000}}, i64),
                        kv.position(), kv.rawKViews(), kv.rawVViews());
                kv.advance(1);
                w.hidden().cpu();
            }

            // ---- 纯 decode 计时 ----
            long total = 0;
            int n = 0;
            for (int i = 0; i < steps; i++) {
                long t0 = System.nanoTime();
                CachedForwardResult d = SixBackendRealGenBridge.cachedForward(
                        model, torch.tensor(new long[][]{new long[]{1000}}, i64),
                        kv.position(), kv.rawKViews(), kv.rawVViews());
                d.hidden().cpu();
                total += System.nanoTime() - t0;
                kv.advance(1);
                n++;
            }
            double ms = total / 1e6 / n;
            System.out.printf("  ★ decode: %.3f ms/token  →  %.1f tok/s%n", ms, 1000 / ms);
            System.out.printf("    (cacheHeads=%d, nLayer=%d, headDim=%d)%n",
                    cacheHeads, nLayer, headDim);
        }

        loaded.close();
    }
}
