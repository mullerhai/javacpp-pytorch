package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader;

/**
 * 检查量化加载路径里，模型的<b>每个参数在哪个设备上</b>。
 *
 * <p>假设：量化路径用 {@code loadWeights=false} 建模块，
 * 模块可能建在 <b>CPU</b> 上；随后 {@code set_data()} 只把「量化过的」参数
 * 换成 MPS 张量，<b>没被量化的参数（norm / bias / embed）仍留在 CPU</b>。
 * 那样每次 forward 都会在 CPU/MPS 之间来回搬数据 —— 慢 4 倍。</p>
 */
public class QuantDeviceAudit {

    public static void main(String[] args) throws Exception {
        String dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8";

        System.out.println("=== 量化加载：参数设备审计 ===");

        ModelLoader loader = ModelLoader.forBackend("native", java.nio.file.Path.of(dir), "mps");
        ModelLoader.LoadedModel loaded = loader.load();
        try {
            org.bytedeco.pytorch.nn.Module model = loaded.model();
            java.util.Map<String, Tensor> ps =
                    WeightLoader.collectNamedParameters(model);

            int onMps = 0, onCpu = 0, onOther = 0;
            java.util.List<String> cpuParams = new java.util.ArrayList<>();
            for (java.util.Map.Entry<String, Tensor> e : ps.entrySet()) {
                Tensor t = e.getValue();
                if (t == null || !t.defined()) continue;
                String dev;
                try {
                    dev = String.valueOf(t.device().type());
                } catch (Throwable ex) {
                    dev = "?";
                }
                if ("MPS".equalsIgnoreCase(dev)) onMps++;
                else if ("CPU".equalsIgnoreCase(dev)) { onCpu++; cpuParams.add(e.getKey()); }
                else onOther++;
            }
            System.out.printf("  参数总数: %d%n", ps.size());
            System.out.printf("  在 MPS 上: %d%n", onMps);
            System.out.printf("  在 CPU 上: %d  ← 这些会导致 CPU/MPS 来回搬%n", onCpu);
            System.out.printf("  其他:      %d%n", onOther);

            if (!cpuParams.isEmpty()) {
                System.out.println("  --- 留在 CPU 的参数（前 25 个）---");
                for (int i = 0; i < Math.min(25, cpuParams.size()); i++) {
                    System.out.println("    " + cpuParams.get(i));
                }
            }

            // 顺便看 dtype
            System.out.println("  --- dtype 分布 ---");
            java.util.Map<String, Integer> dtCount = new java.util.LinkedHashMap<>();
            for (Tensor t : ps.values()) {
                if (t == null || !t.defined()) continue;
                String k = t.scalar_type() + "@" + t.device().type();
                dtCount.merge(k, 1, Integer::sum);
            }
            dtCount.forEach((k, v) -> System.out.printf("    %-24s %d 个%n", k, v));
        } finally {
            loaded.close();
        }
    }
}
