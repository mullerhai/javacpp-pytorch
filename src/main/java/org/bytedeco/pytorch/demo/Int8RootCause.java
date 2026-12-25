package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader;
import org.bytedeco.pytorch.global.torch;

import java.util.Map;

/**
 * int8 比 bf16 慢 1.6 倍的根因排查（三查）：
 *
 * <ol>
 *   <li><b>数值</b>：反量化后的权重里有没有 NaN / Inf / 非规格化数（denormal）？
 *       Metal 的浮点单元遇到 denormal 会走慢路径 —— 这是「MPS 神秘变慢」的经典原因。</li>
 *   <li><b>非参数 buffer</b>：RoPE 的 cos/sin 缓存、norm 的 running stats 等
 *       如果留在 CPU，每步都要 CPU→MPS 搬。</li>
 *   <li><b>分配方式</b>：把权重在 MPS 上重新 clone 一遍（换新 storage）会不会变快。</li>
 * </ol>
 */
public class Int8RootCause {

    public static void main(String[] args) throws Exception {
        String[] dirs = {"/Volumes/helen/tools/models/Qwen__Qwen3-0.6B",
                "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8"};
        String[] tags = {"bf16", "int8"};

        for (int di = 0; di < dirs.length; di++) {
            String dir = dirs[di], tag = tags[di];
            System.out.println();
            System.out.println("════ " + tag + " ════");

            ModelLoader loader = ModelLoader.forBackend("native", java.nio.file.Path.of(dir), "mps");
            ModelLoader.LoadedModel loaded = loader.load();
            try {
                var model = (org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM)
                        loaded.model();
                Map<String, Tensor> ps = WeightLoader.collectNamedParameters(model);

                // ---------- 查 1: NaN / Inf / denormal ----------
                int nanCount = 0, infCount = 0, denormCount = 0, checked = 0;
                int worstDenorm = 0;
                String worstName = "";
                for (Map.Entry<String, Tensor> e : ps.entrySet()) {
                    Tensor t = e.getValue();
                    if (t == null || !t.defined() || t.numel() == 0) continue;
                    if (t.dim() != 2) continue;   // 只查权重矩阵
                    checked++;
                    try {
                        Tensor flat = t.reshape(new long[]{-1}).to(torch.kFloat()).cpu();
                        org.bytedeco.javacpp.FloatPointer fp = flat.data_ptr_float();
                        int total = (int) flat.numel();
                        int nd = 0, nn = 0, ni = 0;
                        for (int fi = 0; fi < total; fi++) {
                            float f = fp.get(fi);
                            if (Float.isNaN(f)) { nn++; continue; }
                            if (Float.isInfinite(f)) { ni++; continue; }
                            float a = Math.abs(f);
                            if (a > 0 && a < 1.17549435e-38f) nd++;   // denormal
                        }
                        if (nn > 0 || ni > 0) {
                            System.out.printf("  ⚠ %s: NaN=%d Inf=%d (共 %d)%n",
                                    e.getKey(), nn, ni, total);
                        }
                        nanCount += nn; infCount += ni; denormCount += nd;
                        if (nd > worstDenorm) { worstDenorm = nd; worstName = e.getKey(); }
                    } catch (Throwable ex) {
                        // ignore
                    }
                }
                System.out.printf("  查1 数值: 检查 %d 个矩阵 | NaN=%d Inf=%d denormal=%d%n",
                        checked, nanCount, infCount, denormCount);
                if (worstDenorm > 0) {
                    System.out.printf("       denormal 最多: %s (%d 个)%n", worstName, worstDenorm);
                }

                // ---------- 查 2: 非参数 buffer 的设备 ----------
                int bufOnCpu = 0, bufOnMps = 0;
                java.util.List<String> cpuBufs = new java.util.ArrayList<>();
                for (Map.Entry<String, Tensor> e : ps.entrySet()) {
                    Tensor t = e.getValue();
                    if (t == null || !t.defined()) continue;
                    String dev = String.valueOf(t.device().type());
                    if ("CPU".equalsIgnoreCase(dev)) { bufOnCpu++; cpuBufs.add(e.getKey()); }
                    else bufOnMps++;
                }
                System.out.printf("  查2 buffer: MPS=%d CPU=%d%n", bufOnMps, bufOnCpu);
                for (int i = 0; i < Math.min(8, cpuBufs.size()); i++) {
                    System.out.println("       CPU: " + cpuBufs.get(i));
                }

                // ---------- 查 3: forward 基线 ----------
                int cacheHeads = ModelLoader.resolveKvCacheHeads(model, loaded.config());
                var kv = new org.bytedeco.pytorch.llm.kvcache.DenseKvCache(
                        loaded.config().numHiddenLayers(), cacheHeads,
                        loaded.config().headDim(), 560, loaded.device(), torch.kBFloat16());
                Tensor one = torch.tensor(new long[][]{{9999}})
                        .to(loaded.device(), torch.kLong());
                long pos = 32;
                double base = decodeMs(model, kv, one, pos);
                System.out.printf("  查3 forward 基线: %.2f ms/step%n", base);

                // ---------- 查 3b: 在 MPS 上重新 clone 所有权重 ----------
                int cloned = 0;
                for (Map.Entry<String, Tensor> e : ps.entrySet()) {
                    Tensor t = e.getValue();
                    if (t == null || !t.defined() || t.dim() != 2) continue;
                    try {
                        t.set_data(t.clone());
                        cloned++;
                    } catch (Throwable ex) { }
                }
                double after = decodeMs(model, kv, one, pos);
                System.out.printf("  查3b 重新 clone %d 个权重后: %.2f ms/step  (%.2fx)%n",
                        cloned, after, after / base);
                if (after < base * 0.8) {
                    System.out.println("       ⇒ 是【分配/storage 方式】问题");
                } else {
                    System.out.println("       ⇒ 不是分配方式");
                }
            } finally {
                loaded.close();
            }
        }
    }

    private static double decodeMs(
            org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM model,
            org.bytedeco.pytorch.llm.kvcache.DenseKvCache kv,
            Tensor one, long pos) {
        for (int i = 0; i < 3; i++) {
            var r = model.forwardCached(one, pos, kv.rawKViews(), kv.rawVViews());
            kv.advance(1); pos++;
            r.logits().argmax(new org.bytedeco.pytorch.LongOptional(-1L), false).item().toLong();
        }
        torch.synchronizeDevice((byte) 0);
        int iters = 20;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            var r = model.forwardCached(one, pos, kv.rawKViews(), kv.rawVViews());
            kv.advance(1); pos++;
            r.logits().argmax(new org.bytedeco.pytorch.LongOptional(-1L), false).item().toLong();
        }
        torch.synchronizeDevice((byte) 0);
        return (System.nanoTime() - t0) / 1e6 / iters;
    }
}
