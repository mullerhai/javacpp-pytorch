/*
 * 判定探针：TorchScript 与 eager 的数值差异，到底是
 *   (a) 「trace 改变了计算」（结构 bug），还是
 *   (b) 「浮点累加顺序不同」（正常误差）。
 *
 * <p>做法：同一个数学表达式，用三种方式跑：
 *   1. eager（Java 直接调 ATen）
 *   2. TorchScript trace（权重作为<b>注册 buffer</b>，图输入）
 *   3. TorchScript trace（权重是<b>常量</b>，被折进图里）
 *
 * 如果 (1) vs (2) 逐位相同、而 (1) vs (3) 差很多，说明差异来自
 * 「常量折叠 / 权重捕获」这条路径 —— 属于 trace 的固有行为，
 * 而不是模型代码的 bug。</p>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.global.torch;

public class ConstVsBufferProbe {

    /** 权重是注册 buffer（图输入）。 */
    static class AsBuffer extends Module {
        final Tensor weight;
        final Tensor bias;
        AsBuffer(Tensor w, Tensor b) {
            super("asBuffer");
            this.weight = w; this.bias = b;
            register_buffer("weight", weight);
            register_buffer("bias", bias);
        }
        @Override public Tensor forward(Tensor x) {
            Tensor x2 = x.view(-1, weight.size(1));
            return torch.addmm(bias, x2, weight.t())
                    .view(x.size(0), x.size(1), -1).transpose(1, 2);
        }
    }

    /** 权重是 forward 内部新建的常量。 */
    static class AsConst extends Module {
        final float[] wf, bf;
        final int IN, OUT;
        AsConst(float[] wf, float[] bf, int in, int out) {
            super("asConst"); this.wf = wf; this.bf = bf; this.IN = in; this.OUT = out;
        }
        @Override public Tensor forward(Tensor x) {
            Tensor weight = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                    wf, new long[]{OUT, IN});
            Tensor bias = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(bf, new long[]{OUT});
            Tensor x2 = x.view(-1, IN);
            return torch.addmm(bias, x2, weight.t())
                    .view(x.size(0), x.size(1), -1).transpose(1, 2);
        }
    }

    static double run(Module m, Tensor x) throws Exception {
        Tensor eager = m.forward(x);
        JitModule jm = org.bytedeco.pytorch.onnx.ONNXExporter.script(m, new Tensor[]{x}, "M");
        IValueVector iv = new IValueVector();
        iv.push_back(new IValue(x));
        Tensor got = jm.forward(iv).toTensor();
        return org.bytedeco.pytorch.global.torch.amax(got.sub(eager).abs()).item_float();
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== 常量 vs Buffer 探针（eager ↔ TorchScript）===");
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

        AsBuffer m1 = new AsBuffer(weight, bias);
        m1.eval();
        System.out.printf("  %-52s maxAbsDiff=%-24s%n",
                "权重=注册 buffer（addmm + view + transpose）", run(m1, x));

        AsConst m2 = new AsConst(wf, bf, IN, OUT);
        m2.eval();
        System.out.printf("  %-52s maxAbsDiff=%-24s%n",
                "权重=forward 内常量（addmm + view + transpose）", run(m2, x));
    }
}
