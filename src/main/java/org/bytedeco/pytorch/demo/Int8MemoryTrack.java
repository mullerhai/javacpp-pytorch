package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * 追踪 int8 模型解码过程中 MPS 显存的增长，找出「越跑越慢」的根因。
 *
 * <p>现象：int8 native 每题耗时 2980 → 8616 → 20332 ms，<b>逐题翻倍</b>。
 * 这不是常数开销，是<b>随步数累积</b>的东西 —— 典型嫌疑：</p>
 * <ul>
 *   <li>MPS 缓存分配器不停涨（但 high_watermark=0.0 应该会还）；</li>
 *   <li>每次 forward 都<b>新建</b>一份权重（绑定被破坏 → 每次重新分配）；</li>
 *   <li>KV cache 每次都在扩容/复制。</li>
 * </ul>
 */
public class Int8MemoryTrack {

    public static void main(String[] args) throws Exception {
        String dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8";

        Device dev = new Device(torch.kMPS());
        System.out.println("=== int8 解码内存追踪 ===");
        System.out.println("  加载前: MPS alloc = " + mpsAllocMb() + " MB");

        org.bytedeco.pytorch.llm.loading.ModelLoader loader =
                org.bytedeco.pytorch.llm.loading.ModelLoader.forBackend("native",
                        java.nio.file.Path.of(dir), "mps");
        org.bytedeco.pytorch.llm.loading.ModelLoader.LoadedModel loaded = loader.load();
        try {
            org.bytedeco.pytorch.nn.Module raw = loaded.model();
            org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM model =
                    (org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) raw;

            System.out.println("  加载后: MPS alloc = " + mpsAllocMb() + " MB");

            // 打印几层的权重张量身份，确认**没有**每次 forward 都换存储
            var l0 = model.model().layers.get(0);
            Object p0 = l0.self_attn.q_proj.weight();
            long ptr0 = ptrOf(l0.self_attn.q_proj.weight());
            System.out.println("  q_proj[0] 指针 = " + ptr0);

            int ctx = 512;
            org.bytedeco.pytorch.llm.kvcache.DenseKvCache kv =
                    new org.bytedeco.pytorch.llm.kvcache.DenseKvCache(
                            loaded.config().numHiddenLayers(),
                            org.bytedeco.pytorch.llm.loading.ModelLoader.resolveKvCacheHeads(model, loaded.config()),
                            loaded.config().headDim(),
                            ctx, loaded.device(), torch.kBFloat16());

            TensorOptions i64 = new TensorOptions(torch.kLong())
                    .device(new DeviceOptional(loaded.device()));

            int[] ids = new int[]{151644, 8948, 198, 109589, 30, 151645, 151643};
            long[] idsL = new long[ids.length];
            for (int i = 0; i < ids.length; i++) idsL[i] = ids[i];
            Tensor input = torch.tensor(new long[][]{idsL}, i64);

            long pos = 0;
            System.out.println();
            System.out.println("  步   耗时(ms)   MPS alloc(MB)   q_proj 指针");
            for (int step = 0; step < 24; step++) {
                long t0 = System.nanoTime();
                kv.ensureCapacity(1);
                Tensor[] pk = kv.rawKViews();
                Tensor[] pv = kv.rawVViews();
                org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                        model.forwardCached(input.select(1, 0).reshape(new long[]{1, 1}),
                                pos, pk, pv);
                kv.advance(1);
                pos++;
                int next = (int) r.logits().select(0, 0).select(0, 0)
                        .argmax(new org.bytedeco.pytorch.LongOptional(-1L), false)
                        .item().toLong();
                torch.synchronizeDevice((byte) 0);
                double ms = (System.nanoTime() - t0) / 1e6;
                if (step < 4 || step % 4 == 0) {
                    System.out.printf("  %3d  %8.2f   %10.1f   %d%n",
                            step, ms, mpsAllocMb(), ptrOf(l0.self_attn.q_proj.weight()));
                }
            }
        } finally {
            loaded.close();
        }
    }

    private static long ptrOf(Tensor t) {
        try { return t.data_ptr().address(); } catch (Throwable e) { return -1; }
    }

    /** 进程 RSS（MB）—— 统一内存下 MPS 显存也计入 RSS。 */
    private static double mpsAllocMb() {
        try {
            java.io.BufferedReader br = new java.io.BufferedReader(
                    new java.io.FileReader("/proc/self/statm"));
            String[] parts = br.readLine().split("\\s+");
            br.close();
            long pages = Long.parseLong(parts[1]);
            return pages * 4096L / (1024.0 * 1024.0);
        } catch (Exception e) {
            return -1;
        }
    }
}
