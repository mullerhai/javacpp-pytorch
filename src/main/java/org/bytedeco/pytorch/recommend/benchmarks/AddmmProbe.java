/*
 * 精确定位：eager 与 TorchScript 在「addmm + 转置权重」上的差异。
 *
 * <p>StableTransformerBlock 的第一个 Linear 就是
 * {@code torch.addmm(bias, x.view(-1,in), weight.t())}，
 * 而 nn.Linear（3D 输入）走的是 {@code matmul + add} 通路（逐位相同）。
 * 本探针把这两条通路放在一起对比，确认差异到底来自哪一侧。</p>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.global.torch;

public class AddmmProbe {

    static class M extends Module {
        final int mode;
        final Tensor weight;
        final Tensor bias;
        M(int mode, Tensor weight, Tensor bias) {
            super("m" + mode); this.mode = mode; this.weight = weight; this.bias = bias;
        }
        @Override public Tensor forward(Tensor x) {
            Tensor x2 = x.view(-1, weight.size(1));
            switch (mode) {
                case 0:  // addmm(bias, x, W.t())
                    return torch.addmm(bias, x2, weight.t()).view(x.size(0), x.size(1), -1);
                case 1:  // matmul(x, W.t()) + bias
                    return torch.matmul(x, weight.t()).add(bias).view(x.size(0), x.size(1), -1);
                case 2:  // addmm(bias, x, Wt_contiguous)  —— Wt 提前物化
                    return torch.addmm(bias, x2, weight.t().contiguous())
                            .view(x.size(0), x.size(1), -1);
                case 3:  // matmul(x, W.t().contiguous()) + bias
                    return torch.matmul(x, weight.t().contiguous()).add(bias)
                            .view(x.size(0), x.size(1), -1);
                default:
                    throw new IllegalStateException();
            }
        }
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== addmm / 转置权重 探针（eager ↔ TorchScript）===");
        int B = 4, S = 8, IN = 64, OUT = 64;
        float[] wf = new float[OUT * IN];
        for (int i = 0; i < wf.length; i++) wf[i] = (float) (Math.sin(i * 0.017) * 0.2);
        float[] bf = new float[OUT];
        for (int i = 0; i < bf.length; i++) bf[i] = (float) (Math.sin(i * 0.031) * 0.1);
        Tensor weight = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(wf, new long[]{OUT, IN});
        Tensor bias = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(bf, new long[]{OUT});

        float[] xf = new float[B * S * IN];
        for (int i = 0; i < xf.length; i++) xf[i] = (float) Math.sin(i * 0.13);
        Tensor x = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(xf, new long[]{B, S, IN});

        String[] names = {
                "0: addmm(bias, x2d, W.t())",
                "1: matmul(x, W.t()) + bias",
                "2: addmm(bias, x2d, W.t().contiguous())",
                "3: matmul(x, W.t().contiguous()) + bias"};

        for (int mode = 0; mode < names.length; mode++) {
            M m = new M(mode, weight, bias);
            m.eval();
            Tensor eager = m.forward(x);
            try {
                JitModule jm = org.bytedeco.pytorch.onnx.ONNXExporter.script(m, new Tensor[]{x}, "M");
                IValueVector iv = new IValueVector();
                iv.push_back(new IValue(x));
                Tensor got = jm.forward(iv).toTensor();
                double d = org.bytedeco.pytorch.global.torch.amax(got.sub(eager).abs()).item_float();
                System.out.printf("  %-46s maxAbsDiff=%-24s %s%n", names[mode], d,
                        d == 0.0 ? "逐位相同" : "★ 有差异");
            } catch (Throwable t) {
                System.out.printf("  %-46s 失败: %s%n", names[mode], t.getMessage());
            }
        }
    }
}
