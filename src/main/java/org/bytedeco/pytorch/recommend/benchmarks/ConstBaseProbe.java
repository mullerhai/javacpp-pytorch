/*
 * 决定性探针：常量被 lift 进 TorchScript 图后数据被改写，
 * 判定是「视图的 base 被释放」还是别的机制。
 *
 * <p>对照 4 条路径，数值必须完全一致：</p>
 * <ol>
 *   <li>裸 tensor（1-D，不 reshape）；</li>
 *   <li>reshape 出来的视图（base 是临时张量）；</li>
 *   <li>reshape 视图 + .clone()（断开 base 引用）；</li>
 *   <li>reshape 视图 + .contiguous()（物化）。</li>
 * </ol>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.global.torch;

public class ConstBaseProbe {

    static final int IN = 64, OUT = 64;

    static class M extends Module {
        final int mode;
        final float[] wf;
        M(int mode, float[] wf) { super("m" + mode); this.mode = mode; this.wf = wf; }

        @Override public Tensor forward(Tensor x) {
            Tensor flat = torch.tensor(wf,
                    new org.bytedeco.pytorch.TensorOptions().dtype(
                            new org.bytedeco.pytorch.ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.ScalarType.Float)));
            Tensor weight;
            switch (mode) {
                case 0: weight = flat.reshape(new long[]{OUT, IN}); break;      // reshape
                case 1: weight = flat.reshape(new long[]{OUT, IN}); break;      // 视图（base=flat）
                case 2: weight = flat.reshape(new long[]{OUT, IN}).clone(); break; // 断开 base
                case 3: weight = flat.reshape(new long[]{OUT, IN}).contiguous(); break;
                default: weight = flat.reshape(new long[]{OUT, IN});
            }
            Tensor x2 = x.view(-1, IN);
            return torch.addmm(
                    org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                            new float[OUT], new long[]{OUT}),
                    x2, weight.t()).view(x.size(0), x.size(1), -1);
        }
    }

    static void report(String name, M m, Tensor x) throws Exception {
        Tensor eager = m.forward(x);
        JitModule jm = org.bytedeco.pytorch.onnx.ONNXExporter.script(m, new Tensor[]{x}, "M");
        IValueVector iv = new IValueVector();
        iv.push_back(new IValue(x));
        Tensor got = jm.forward(iv).toTensor();
        double d = org.bytedeco.pytorch.global.torch.amax(got.sub(eager).abs()).item_float();
        System.out.printf("  %-40s maxAbsDiff = %-24s %s%n", name, d,
                d == 0.0 ? "逐位相同" : "★ 有差异");
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== 常量 base / 物化 探针 ===");
        int B = 4, S = 8;
        float[] wf = new float[OUT * IN];
        for (int i = 0; i < wf.length; i++) wf[i] = (float) (Math.sin(i * 0.017) * 0.2);
        float[] xf = new float[B * S * IN];
        for (int i = 0; i < xf.length; i++) xf[i] = (float) Math.sin(i * 0.13);
        Tensor x = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(xf, new long[]{B, S, IN});

        String[] names = {
                "0: reshape 视图（base = 临时张量）",
                "1: reshape 视图（base = 临时张量）",
                "2: reshape 视图 + clone()（断开 base）",
                "3: reshape 视图 + contiguous()（物化）"};
        for (int mode = 0; mode < 4; mode++) {
            M m = new M(mode, wf);
            m.eval();
            report(names[mode], m, x);
        }
    }
}
