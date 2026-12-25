/*
 * StableKT 的 PT（JIT）回读偏差定位探针。
 *
 * 检查三件事：
 *   1) eager 前向跑两次是否一致（判断 dropout 是否还开着）
 *   2) JIT 前向跑两次是否一致
 *   3) eager 与 JIT 的差异
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;

import java.util.Map;

public class StableKtJitProbe {

    static double maxDiff(Tensor a, Tensor b) {
        return org.bytedeco.pytorch.global.torch.amax(a.sub(b).abs()).item_float();
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== StableKT JIT 一致性探针 ===");

        MultiFormatExportVerify.Case kase = null;
        for (Map.Entry<String, MultiFormatExportVerify.Case> e
                : MultiFormatExportVerify.cases()) {
            if (e.getKey().equals("knowledge_tracing/StableKT")) {
                kase = e.getValue();
                break;
            }
        }
        if (kase == null) { System.out.println("找不到用例"); return; }

        Module model = kase.build();
        model.eval();
        Map<String, Tensor> inputs = kase.inputs(model);

        Tensor e1 = kase.forward(model, inputs);
        Tensor e2 = kase.forward(model, inputs);
        System.out.println("  eager 两次之间 maxDiff = " + maxDiff(e1, e2)
                + (maxDiff(e1, e2) == 0 ? "  ✓ 确定" : "  ★ 不确定（dropout 还开着？）"));

        Module exportable = kase.exportable(model);
        exportable.eval();
        Tensor[] argv = MultiFormatExportVerify.exportableInputsFor(exportable, inputs, kase);
        JitModule jm = MultiFormatExportVerify.toJitPublic(exportable, argv);

        IValueVector iv = new IValueVector();
        for (Tensor t : argv) iv.push_back(new IValue(t));

        Tensor j1 = jm.forward(iv).toTensor();
        Tensor j2 = jm.forward(iv).toTensor();
        System.out.println("  jit   两次之间 maxDiff = " + maxDiff(j1, j2));
        System.out.println("  eager vs jit   maxDiff = " + maxDiff(e1, j1));

        // save → reload 之后是否还一致
        java.io.File pt = new java.io.File("/tmp/stablekt_probe.pt");
        jm.save(pt.getAbsolutePath());
        JitModule reloaded = MultiFormatExportVerify.loadJitPublic(pt);
        Tensor r1 = reloaded.forward(iv).toTensor();
        System.out.println("  reload 后 vs eager  maxDiff = " + maxDiff(e1, r1));
        System.out.println("  reload 后 vs 原 jit maxDiff = " + maxDiff(j1, r1));

        // 对照：Python 侧读同一个文件，看常量是否还在
        System.out.println("  模型 training 标志 = " + model.is_training());
    }
}
