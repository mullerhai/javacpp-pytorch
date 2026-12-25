package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader;
import org.bytedeco.pytorch.global.torch;

import java.util.Map;

/**
 * 关键假设：<b>量化路径的参数 requires_grad 还是 true</b>。
 *
 * <p>原生路径（{@code WeightLoader.bindInto}）在 ZERO_COPY 分支里显式调用了
 * {@code dest.requires_grad_(false)}，再 set_data。</p>
 *
 * <p>量化路径（{@code ModelLoader.bindAll}）直接 {@code dst.set_data(...)}，
 * <b>没有关 requires_grad</b>。</p>
 *
 * <p>后果：参数 requires_grad=true ⇒ forward 里每个 mm 都挂上 autograd 节点 ⇒
 * ① 每次 forward 额外构建图（算子开销 + 显存）；</li>
 * ② 图持有所有中间张量 ⇒ <b>显存随步数单调增长 ⇒ 越跑越慢</b>
 * （实测：题0=2385ms → 题1=4792ms → 题2=8066ms，正是这个形状）。</li>
 */
public class RequiresGradProbe {

    public static void main(String[] args) throws Exception {
        String[] dirs = {"/Volumes/helen/tools/models/Qwen__Qwen3-0.6B",
                "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8"};
        String[] tags = {"bf16", "int8"};

        for (int di = 0; di < dirs.length; di++) {
            System.out.println();
            System.out.println("════ " + tags[di] + " ════");
            ModelLoader loader = ModelLoader.forBackend("native",
                    java.nio.file.Path.of(dirs[di]), "mps");
            ModelLoader.LoadedModel loaded = loader.load();
            try {
                var model = (org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM)
                        loaded.model();
                Map<String, Tensor> ps = WeightLoader.collectNamedParameters(model);

                int gradTrue = 0, gradFalse = 0;
                for (Tensor t : ps.values()) {
                    if (t == null || !t.defined()) continue;
                    try {
                        if (t.requires_grad()) gradTrue++; else gradFalse++;
                    } catch (Throwable e) { gradFalse++; }
                }
                System.out.printf("  参数 requires_grad: true=%d  false=%d%n",
                        gradTrue, gradFalse);

                // logits 是否带 grad_fn（= 是否建图）
                int cacheHeads = ModelLoader.resolveKvCacheHeads(model, loaded.config());
                var kv = new org.bytedeco.pytorch.llm.kvcache.DenseKvCache(
                        loaded.config().numHiddenLayers(), cacheHeads,
                        loaded.config().headDim(), 560, loaded.device(), torch.kBFloat16());
                Tensor one = torch.tensor(new long[][]{{9999}})
                        .to(loaded.device(), torch.kLong());

                var r0 = model.forwardCached(one, 32, kv.rawKViews(), kv.rawVViews());
                Tensor logits = r0.logits();
                System.out.printf("  logits.requires_grad = %s%n", logits.requires_grad());
                System.out.printf("  logits.grad_fn      = %s%n", String.valueOf(logits.grad_fn()));

                // 逐步看显存/时间是否单调恶化
                long pos = 32;
                System.out.println("  --- 逐步耗时（看是否单调恶化）---");
                for (int i = 0; i < 40; i++) {
                    long t0 = System.nanoTime();
                    var r = model.forwardCached(one, pos, kv.rawKViews(), kv.rawVViews());
                    torch.synchronizeDevice((byte) 0);
                    kv.advance(1); pos++;
                    int next = (int) r.logits().select(0, 0).select(0, 0)
                            .argmax(new org.bytedeco.pytorch.LongOptional(-1L), false)
                            .item().toLong();
                    double ms = (System.nanoTime() - t0) / 1e6;
                    if (i < 3 || i % 8 == 0) {
                        System.out.printf("    step %2d: %7.2f ms   (logits.grad=%s)%n",
                                i, ms, r.logits().requires_grad());
                    }
                }
            } finally {
                loaded.close();
            }
        }
    }
}
