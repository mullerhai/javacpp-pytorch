package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader;
import org.bytedeco.pytorch.global.torch;

import java.util.Map;

/**
 * 决定性判别实验：<b>把 int8 模型的所有权重换成原生 bf16 权重</b>，再测 forward。
 *
 * <p>这能把「权重张量本身」与「加载管线的副作用」彻底分开：</p>
 * <ul>
 *   <li>换完就快 ⇒ 问题出在<b>反量化产出的张量</b>（分配方式 / 布局 / 数值位型）；</li>
 *   <li>换完还是慢 ⇒ 问题出在<b>加载管线</b>（绑定方式把模块搞坏了，
 *       比如某个算子退化成 per-tensor 的慢路径）。</li>
 * </ul>
 */
public class Int8SwapTest {

    public static void main(String[] args) throws Exception {
        String bf16Dir = "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        String int8Dir = "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8";

        System.out.println("=== int8 慢：权重 vs 管线 判别实验 ===");

        // ---------- 基线：int8 模型 ----------
        ModelLoader l8 = ModelLoader.forBackend("native", java.nio.file.Path.of(int8Dir), "mps");
        ModelLoader.LoadedModel m8 = l8.load();
        try {
            var model8 = (org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) m8.model();
            double t8 = timeForward(model8);
            System.out.printf("  [A] int8 模型（反量化权重）:   %.2f ms/step%n", t8);

            // ---------- 把 bf16 权重换进去 ----------
            Map<String, Tensor> ps8 = WeightLoader.collectNamedParameters(model8);
            // 加载 bf16 权重（只取张量，不建模块），并做同样的名字映射
            Map<String, Tensor> bf16Raw = org.bytedeco.pytorch.data.safetensors.SafeTensors
                    .loadAsTensors(new java.io.File(bf16Dir + "/model.safetensors"), false);
            Map<String, Tensor> bf16Weights =
                    org.bytedeco.pytorch.llm.transformers.mapping.WeightMap.identity()
                            .apply(bf16Raw);

            int swapped = 0, missing = 0;
            java.util.List<String> missingNames = new java.util.ArrayList<>();
            for (Map.Entry<String, Tensor> e : ps8.entrySet()) {
                Tensor src = bf16Weights.get(e.getKey());
                if (src == null) {
                    missing++;
                    if (missingNames.size() < 5) missingNames.add(e.getKey());
                    continue;
                }
                try {
                    Tensor dev = src.to(m8.device(), torch.kBFloat16()).contiguous();
                    e.getValue().set_data(dev);
                    swapped++;
                } catch (Throwable t) {
                    System.err.println("  换 " + e.getKey() + " 失败: " + t);
                }
            }
            System.out.printf("  已换成原生 bf16 权重 %d 个（缺 %d 个）%n", swapped, missing);
            if (!missingNames.isEmpty()) {
                System.out.println("    缺失样例: " + missingNames);
            }

            double t8b = timeForward(model8);
            System.out.printf("  [B] 同一模块 + 原生 bf16 权重: %.2f ms/step  (%.2fx vs A)%n",
                    t8b, t8b / t8);

            if (t8b < t8 * 0.6) {
                System.out.println("  ⇒ 结论：慢在【反量化产出的张量】，不在加载管线");
            } else {
                System.out.println("  ⇒ 结论：慢在【加载管线】，不在权重张量");
            }
        } finally {
            m8.close();
        }

        // ---------- 对照：原生 bf16 模型 ----------
        System.out.println();
        ModelLoader lb = ModelLoader.forBackend("native", java.nio.file.Path.of(bf16Dir), "mps");
        ModelLoader.LoadedModel mb = lb.load();
        try {
            var modelB = (org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) mb.model();
            System.out.printf("  [C] 原生 bf16 模型:            %.2f ms/step%n",
                    timeForward(modelB));
        } finally {
            mb.close();
        }
    }

    private static double timeForward(
            org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM model) {
        org.bytedeco.pytorch.Device dev = new org.bytedeco.pytorch.Device(torch.kMPS());
        Tensor ids = torch.tensor(new long[][]{{1, 2, 3}})
                .to(dev, torch.kLong());
        for (int i = 0; i < 5; i++) {
            model.forwardCached(ids, 0, null, null);
            torch.synchronizeDevice((byte) 0);
        }
        int iters = 20;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            model.forwardCached(ids, 0, null, null);
            torch.synchronizeDevice((byte) 0);
        }
        return (System.nanoTime() - t0) / 1e6 / iters;
    }
}
