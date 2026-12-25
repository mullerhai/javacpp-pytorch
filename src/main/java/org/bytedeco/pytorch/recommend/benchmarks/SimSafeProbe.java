/*
 * 定位 SIM safetensors 路径的报错：
 *   "output with shape [] doesn't match the broadcast shape [1]"
 *
 * 假设：BatchNorm 的 num_batches_tracked 是 0 维 Long buffer，
 * 零拷贝 set_data 后与目标形状/dtype 不符，前向时广播失败。
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.export.HfModelConfig;

import java.io.File;
import java.util.Map;

public class SimSafeProbe {

    static void dump(String tag, Tensor t) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < t.dim(); i++) sb.append(t.size(i)).append(",");
        System.out.printf("  %s shape=[%s] dtype=%s%n", tag, sb, t.scalar_type().intern());
    }

    public static void main(String[] args) throws Exception {
        File stDir = new File(args.length > 0 ? args[0] : "/tmp/mf_fix2/ranking_SIM/st");
        System.out.println("=== SIM safetensors 回填探针 ===");

        // 1) 文件里的张量
        Map<String, Tensor> w = HfModelConfig.loadTensorsZeroCopy(stDir);
        for (Map.Entry<String, Tensor> e : w.entrySet()) {
            if (e.getKey().contains("bn.") || e.getKey().contains("diceAct")) {
                System.out.print("  文件  " + e.getKey());
                dump("", e.getValue());
            }
        }

        // 2) 回填到新实例并前向
        MultiFormatExportVerify.Case kase = null;
        for (Map.Entry<String, MultiFormatExportVerify.Case> e
                : MultiFormatExportVerify.cases()) {
            if (e.getKey().equals("ranking/SIM")) {
                kase = e.getValue();
                break;
            }
        }
        if (kase == null) {
            System.out.println("找不到 ranking/SIM 用例");
            return;
        }
        Module model = kase.build();
        model.eval();
        int n = HfModelConfig.loadAsModuleZeroCopy(model, stDir, false);
        System.out.println("  零拷贝回填张量数 = " + n);

        try {
            Tensor out = kase.forward(model, kase.inputs(model));
            System.out.println("  前向成功, 输出维度 = " + out.dim());
        } catch (Throwable t) {
            System.out.println("  前向失败，完整堆栈：");
            t.printStackTrace(System.out);
        }
    }
}
