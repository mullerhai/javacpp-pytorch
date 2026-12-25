/*
 * StableKT 数值偏差定位探针（eager ↔ TorchScript）。
 *
 * <p>做法：把 StableKT 包装成「单张量入口」的模块（把 conceptIds / responses
 * 拼成一个 [B, 2, S] 的张量再拆开），然后逐级比较：</p>
 *
 * <ol>
 *   <li>numBlocks = 0 / 1 / 2 —— 看偏差是不是随 Transformer 块数放大；</li>
 *   <li>同一份输入下 eager 连跑两次 —— 证明 eager 本身是确定的；</li>
 *   <li>jit 连跑两次 —— 证明 jit 本身是确定的。</li>
 * </ol>
 *
 * <p>如果 eager / jit 各自确定、但两者不同，就说明是<b>trace 改变了计算</b>，
 * 而不是随机性。</p>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.models.knowledge_tracing.StableKT;

public class StableKtBisectProbe {

    /** 把 (conceptIds, responses) 拼成单张量入口的包装器。 */
    static class Wrap extends Module {
        final StableKT inner;
        Wrap(StableKT inner) { super("Wrap"); this.inner = inner; register_module("inner", inner); }
        @Override public Tensor forward(Tensor packed) {
            Tensor c = packed.select(1, 0);
            Tensor r = packed.select(1, 1);
            return inner.forward(c, r);
        }
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== StableKT 逐块二分探针（eager ↔ TorchScript）===");
        for (int blocks : new int[]{0, 1, 2}) {
            try {
                run(blocks);
            } catch (Throwable t) {
                System.out.println("numBlocks=" + blocks + " 失败: " + t.getMessage());
                t.printStackTrace();
            }
        }
    }

    private static void run(int numBlocks) throws Exception {
        StableKT m = new StableKT(10, 64, 8, numBlocks, 1.0f, 1.0f, 0.2f, "cpu");
        m.eval();
        Wrap w = new Wrap(m);
        w.eval();

        // 固定输入（不用随机，避免每次权重/输入都变）
        float[] cf = new float[4 * 8];
        float[] rf = new float[4 * 8];
        for (int i = 0; i < cf.length; i++) {
            cf[i] = (float) (i % 10);
            rf[i] = (float) (i % 2);
        }
        // 拼成 [4,2,8]：第 0 个通道是 concept，第 1 个通道是 response
        float[] all = new float[4 * 2 * 8];
        for (int b = 0; b < 4; b++) {
            for (int s = 0; s < 8; s++) {
                all[(b * 2) * 8 + s] = cf[b * 8 + s];
                all[(b * 2 + 1) * 8 + s] = rf[b * 8 + s];
            }
        }
        Tensor p = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                all, new long[]{4, 2, 8});
        Tensor eager = w.forward(p);
        Tensor eager2 = w.forward(p);

        Tensor[] argv = {p};
        JitModule jm = org.bytedeco.pytorch.onnx.ONNXExporter.script(w, argv, "Wrap");
        IValueVector iv = new IValueVector();
        iv.push_back(new IValue(p));
        Tensor got = jm.forward(iv).toTensor();
        Tensor got2 = jm.forward(iv).toTensor();

        System.out.printf("numBlocks=%d  eager=%s%n", numBlocks,
                java.util.Arrays.toString(eager.shape()));
        System.out.printf("   maxAbsDiff(eager, eager2) = %-24s  (0 = eager 确定)%n",
                maxDiff(eager2, eager));
        System.out.printf("   maxAbsDiff(jit,   jit2)   = %-24s  (0 = jit 确定)%n",
                maxDiff(got2, got));
        System.out.printf("   maxAbsDiff(eager, jit)    = %-24s  ★ 要定位的就是这个%n",
                maxDiff(got, eager));
    }

    private static double maxDiff(Tensor a, Tensor b) {
        return org.bytedeco.pytorch.global.torch.amax(a.sub(b).abs()).item_float();
    }
}
