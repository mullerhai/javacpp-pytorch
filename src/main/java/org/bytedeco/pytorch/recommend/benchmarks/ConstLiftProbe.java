/*
 * 决定性探针：TorchScript 图里被 lift 的常量张量，数值是否与原张量一致。
 *
 * <p>做法：模块的 forward 直接返回「在 forward 内部新建的权重张量」。
 * 比较 eager 输出与 jit 输出 —— 如果 jit 的值变了，就说明
 * <b>常量 lift 进图时数据被改写了</b>。</p>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.global.torch;

public class ConstLiftProbe {

    static class ReturnConst extends Module {
        final float[] wf;
        final int IN, OUT;
        ReturnConst(float[] wf, int in, int out) {
            super("retConst"); this.wf = wf; this.IN = in; this.OUT = out;
        }
        @Override public Tensor forward(Tensor x) {
            return org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                    wf, new long[]{OUT, IN});
        }
    }

    static class ReturnBuffer extends Module {
        final Tensor weight;
        ReturnBuffer(Tensor w) {
            super("retBuf"); this.weight = w; register_buffer("weight", weight);
        }
        @Override public Tensor forward(Tensor x) {
            return weight;
        }
    }

    static void report(String name, Module m, Tensor x, Tensor eager) throws Exception {
        JitModule jm = org.bytedeco.pytorch.onnx.ONNXExporter.script(m, new Tensor[]{x}, "M");
        IValueVector iv = new IValueVector();
        iv.push_back(new IValue(x));
        Tensor got = jm.forward(iv).toTensor();
        double d = org.bytedeco.pytorch.global.torch.amax(got.sub(eager).abs()).item_float();
        System.out.printf("  %-46s eager[0,0]=%.8f jit[0,0]=%.8f  maxAbsDiff=%s%n",
                name,
                eager.data_ptr_float().get(0), got.data_ptr_float().get(0), d);

        // 逐元素定位差异
        if (d != 0.0) {
            int n = (int) eager.numel();
            float[] a = new float[n];
            float[] b = new float[n];
            eager.data_ptr_float().get(a);
            got.data_ptr_float().get(b);
            int shown = 0;
            int bad = 0;
            for (int i = 0; i < n; i++) {
                if (a[i] != b[i]) {
                    bad++;
                    if (shown < 12) {
                        System.out.printf("      idx=%d (row=%d,col=%d)  eager=%.8f  jit=%.8f%n",
                                i, i / 64, i % 64, a[i], b[i]);
                        shown++;
                    }
                }
            }
            System.out.println("      差异元素总数 = " + bad + " / " + n);
        }
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== 常量 lift 探针 ===");
        int IN = 64, OUT = 64;
        float[] wf = new float[OUT * IN];
        for (int i = 0; i < wf.length; i++) wf[i] = (float) (Math.sin(i * 0.017) * 0.2);
        Tensor weight = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(wf, new long[]{OUT, IN});
        Tensor x = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                new float[16], new long[]{4, 4});

        ReturnConst mc = new ReturnConst(wf, IN, OUT);
        mc.eval();
        report("forward 内常量 tensor(float[])", mc, x, mc.forward(x));

        ReturnBuffer mb = new ReturnBuffer(weight);
        mb.eval();
        report("注册 buffer", mb, x, mb.forward(x));

        // 再看：常量路径下，eager 的数据本身对不对？
        System.out.println("\n  原始 Java 数组 wf[0] = " + wf[0]);
        System.out.println("  TensorHelpers 造出来的张量 [0,0] = "
                + weight.data_ptr_float().get(0));
        System.out.println("  torch.tensor(float[]) 直接造的张量 [0,0] = "
                + torch.tensor(wf, new org.bytedeco.pytorch.TensorOptions().dtype(
                        new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Float)))
                        .data_ptr_float().get(0));
    }
}
