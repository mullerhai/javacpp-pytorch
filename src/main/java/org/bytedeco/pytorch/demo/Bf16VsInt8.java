/*
 * bf16 vs int8 的<b>逐项</b>耗时对比。
 *
 * <p>目的：int8 在评测里是 275 ms/token，但单独测 forward 只有 27 ms ——
 * 差 10 倍。必须把「建模块 / 加载权重 / 前向 / 分词」各环节分开计时。</p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.nn.Module;

import java.nio.file.Path;

public final class Bf16VsInt8 {

    public static void main(String[] args) throws Exception {
        String bf16 = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        String int8 = args.length > 1 ? args[1]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8";

        run("bf16", bf16);
        System.out.println();
        run("int8", int8);
    }

    private static void run(String label, String dir) throws Exception {
        System.out.println("=== " + label + " (" + dir + ") ===");

        long t0 = System.nanoTime();
        ModelLoader.LoadedModel lm =
                ModelLoader.forBackend("native", Path.of(dir), "mps").load();
        double loadMs = (System.nanoTime() - t0) / 1e6;
        Module model = lm.model();
        System.out.printf("  加载: %.0f ms%n", loadMs);

        // ---- 参数是否都在 MPS 上？----
        java.util.Map<String, Tensor> params =
                org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
                        .collectNamedParameters(model);
        int onMps = 0, onCpu = 0, other = 0;
        for (Tensor t : params.values()) {
            if (t == null || !t.defined()) continue;
            try {
                org.bytedeco.pytorch.global.torch.DeviceType dt = t.device().type();
                if (dt == org.bytedeco.pytorch.global.torch.DeviceType.MPS) onMps++;
                else if (dt == org.bytedeco.pytorch.global.torch.DeviceType.CPU) onCpu++;
                else other++;
            } catch (Throwable ignored) {
                other++;
            }
        }
        System.out.printf("  参数设备: MPS=%d  CPU=%d  其他=%d  (共 %d)%n",
                onMps, onCpu, other, params.size());

        // ---- forward 计时（用新实例，避免历史长度影响）----
        Device dev = lm.device();
        TensorOptions i64 = new TensorOptions(torch.kLong()).device(new DeviceOptional(dev));
        long[] one = {0};
        Tensor ids = torch.tensor(new long[][]{one}, i64);

        org.bytedeco.pytorch.llm.kvcache.DenseKvCache kv =
                new org.bytedeco.pytorch.llm.kvcache.DenseKvCache(
                        lm.config().numHiddenLayers(),
                        lm.config().numAttentionHeads(),
                        lm.config().headDim() > 0 ? lm.config().headDim()
                                : lm.config().hiddenSize()
                                        / Math.max(1, lm.config().numAttentionHeads()),
                        256, dev, torch.kBFloat16());

        // 预热
        for (int i = 0; i < 3; i++) {
            kv.ensureCapacity(1);
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    SixBackendRealGenBridge.cachedForward(model, ids, i,
                            kv.rawKViews(), kv.rawVViews());
            kv.advance(1);
            r.hidden().cpu();
        }

        int N = 10;
        long t1 = System.nanoTime();
        for (int i = 0; i < N; i++) {
            kv.ensureCapacity(1);
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    SixBackendRealGenBridge.cachedForward(model, ids, 10 + i,
                            kv.rawKViews(), kv.rawVViews());
            kv.advance(1);
            int next = SixBackendRealGenBridge.argmaxLast(r.hidden());
            r.hidden().cpu();
        }
        System.out.printf("  forward+argmax: %.2f ms/step%n",
                (System.nanoTime() - t1) / 1e6 / N);

        // ---- 只测 forward，不测 argmax ----
        long t2 = System.nanoTime();
        for (int i = 0; i < N; i++) {
            kv.ensureCapacity(1);
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    SixBackendRealGenBridge.cachedForward(model, ids, 30 + i,
                            kv.rawKViews(), kv.rawVViews());
            kv.advance(1);
            r.hidden().cpu();
        }
        System.out.printf("  仅 forward:      %.2f ms/step%n",
                (System.nanoTime() - t2) / 1e6 / N);

        kv.close();
        lm.close();
        System.out.println();
    }
}
