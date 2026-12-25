/*
 * 五个后端加载器的统一验证。
 *
 * <p>验证三件事：</p>
 * <ol>
 *   <li><b>加载成功</b>：每个后端都能建模块 + 加载权重 + 建自己的 KV cache；</li>
 *   <li><b>特色生效</b>：每个后端拿到的是<b>不同的</b> KV cache 实现
 *       （native=稠密 / vllm=分页 / sglang=radix / strata=分层 / tensorfold=分页+4bit）；</li>
 *   <li><b>显存占用</b>：量化模型 vs 普通模型的加载后占用对比
 *       —— 验证分块反量化确实把内存降下来了。</li>
 * </ol>
 *
 * <p>用法：<code>BackendLoaderVerify [modelDir] [quantDir]</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;

import java.nio.file.Path;

public final class BackendLoaderVerify {

    public static void main(String[] args) throws Exception {
        String modelDir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        String quantDir = args.length > 1 ? args[1] : null;

        String[] backends = {"native", "vllm", "sglang", "strata", "tensorfold"};

        System.out.println("=== 五后端加载器验证 ===");
        System.out.println("  模型: " + modelDir);
        System.out.println();

        // ---- 普通模型 ----
        System.out.println("[1] 普通 bf16 模型");
        for (String b : backends) {
            runOne(b, Path.of(modelDir));
        }
        System.out.println();

        // ---- 量化模型 ----
        if (quantDir != null && !quantDir.isEmpty()) {
            System.out.println("[2] 量化模型: " + quantDir);
            for (String b : backends) {
                runOne(b, Path.of(quantDir));
            }
        }
    }

    private static void runOne(String backend, Path dir) {
        long t0 = System.nanoTime();
        try {
            ModelLoader loader = ModelLoader.forBackend(backend, dir, "mps");
            ModelLoader.LoadedModel m = loader.load();
            long dt = System.nanoTime() - t0;

            Object res = m.backendResource();
            String resName = res == null ? "无" : res.getClass().getSimpleName();

            // 数一下权重，确认真的绑上了
            int nParams = 0;
            try {
                nParams = org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
                        .collectNamedParameters(m.model()).size();
            } catch (Throwable ignored) {
            }

            // 权重设备 / dtype
            String devInfo = "?";
            try {
                org.bytedeco.pytorch.TensorVector ps = m.model().parameters();
                if (ps != null && !ps.isNull() && ps.size() > 0) {
                    devInfo = ps.get(0).device() + "/" + ps.get(0).scalar_type();
                }
            } catch (Throwable ignored) {
            }

            System.out.printf("  ✓ %-11s 加载 %6.2f s  参数=%-4d  KV=%-22s 权重=%s%n",
                    backend, dt / 1e3, nParams, resName, devInfo);
            System.out.printf("      %s%n", m.stats());

            m.close();
        } catch (Throwable t) {
            System.out.printf("  ✗ %-11s 失败: %s%n", backend, brief(t));
        }
    }

    private static String brief(Throwable t) {
        String msg = t.getMessage();
        if (msg == null) msg = t.getClass().getSimpleName();
        int i = msg.indexOf('\n');
        return i > 0 ? msg.substring(0, i) : msg;
    }
}
