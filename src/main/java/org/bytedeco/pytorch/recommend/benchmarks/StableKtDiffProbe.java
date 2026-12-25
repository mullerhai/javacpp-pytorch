/*
 * 定位 StableKT / SKVMN 的 eager ↔ TorchScript 数值偏差来源。
 *
 * <p>做法：同一个模型实例、同一份输入，逐一比对
 *   (a) eager 前向
 *   (b) trace 出来的 TorchScript 前向
 * 并把 dropout / LayerNorm 等子模块的 training 标志打出来。
 * </p>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;

import java.util.Map;

public class StableKtDiffProbe {

    public static void main(String[] args) throws Exception {
        String key = args.length > 0 ? args[0] : "knowledge_tracing/StableKT";
        System.out.println("=== 探针 " + key + " ===");

        MultiFormatExportVerify.Case kase = null;
        for (Map.Entry<String, MultiFormatExportVerify.Case> e
                : MultiFormatExportVerify.catalog()) {
            if (e.getKey().equals(key)) { kase = e.getValue(); break; }
        }
        if (kase == null) {
            System.out.println("!! 找不到模型 " + key);
            return;
        }

        Module model = kase.build();
        model.eval();
        System.out.println("top-level training = " + model.is_training());
        dumpTraining(model, "  ");

        Map<String, Tensor> inputs = kase.inputs(model);
        if (inputs == null || inputs.isEmpty()) {
            System.out.println("!! 没有输入");
            return;
        }
        Tensor eager = kase.forward(model, inputs);
        System.out.println("eager shape = " + java.util.Arrays.toString(eager.shape())
                + " numel=" + eager.numel());

        // ★ 和验证器走同一条路：包成单张量入口的适配器 ★
        Module exportable = kase.exportable(model);
        exportable.eval();
        Tensor[] argv = MultiFormatExportVerify.exportableInputsFor(
                exportable, inputs, kase);
        System.out.println("argv.length = " + argv.length);
        JitModule jm = MultiFormatExportVerify.toJitPublic(exportable, argv);
        IValueVector iv = new IValueVector();
        for (Tensor t : argv) iv.push_back(new IValue(t));
        Tensor got = jm.forward(iv).toTensor();

        System.out.println("jit   shape = " + java.util.Arrays.toString(got.shape()));
        System.out.println("maxAbsDiff(eager, jit) = " + maxDiff(got, eager));

        // 再跑一次 eager，看是否每次都一样（dropout 未关闭就会每次不同）
        Tensor eager2 = kase.forward(model, inputs);
        System.out.println("maxAbsDiff(eager, eager2) = " + maxDiff(eager2, eager)
                + "   (0 表示 eager 本身是确定的)");

        Tensor got2 = jm.forward(iv).toTensor();
        System.out.println("maxAbsDiff(jit, jit2) = " + maxDiff(got2, got));
    }

    private static double maxDiff(Tensor a, Tensor b) {
        return org.bytedeco.pytorch.global.torch.amax(a.sub(b).abs()).item_float();
    }

    private static void dumpTraining(Module m, String indent) {
        System.out.println(indent + m.getClass().getSimpleName()
                + " training=" + m.is_training());
        org.bytedeco.pytorch.nn.modules.container.SharedModuleVector kids = m.children();
        for (int i = 0; i < kids.size(); i++) {
            dumpTraining(kids.get(i), indent + "  ");
        }
    }
}
