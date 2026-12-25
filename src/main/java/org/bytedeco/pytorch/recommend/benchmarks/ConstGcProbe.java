/*
 * 验证「forward 内新建的常量张量」在 TorchScript 里被改写的根因。
 *
 * <p>已观测到：图里的常量张量<b>前 16 字节被清零</b>（idx 1/2/3 变 0），
 * 其余部分完好 —— 典型的「数据指针指向已释放内存」指纹。</p>
 *
 * <p>本探针在 trace 之后强制 {@code System.gc()}，看数值是否随之损坏，
 * 从而判定是 <b>GC 释放了 Java 侧数组 / 临时张量</b> 还是别的机制。</p>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.global.torch;

public class ConstGcProbe {

    static class AsConst extends Module {
        final float[] wf;
        final int IN, OUT;
        AsConst(float[] wf, int in, int out) {
            super("asConst"); this.wf = wf; this.IN = in; this.OUT = out;
        }
        @Override public Tensor forward(Tensor x) {
            Tensor weight = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                    wf, new long[]{OUT, IN});
            Tensor bias = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                    new float[]{0.1f}, new long[]{1});
            Tensor x2 = x.view(-1, IN);
            return torch.addmm(bias, x2, weight.t()).view(x.size(0), x.size(1), -1);
        }
    }

    static double diff(Tensor a, Tensor b) {
        return org.bytedeco.pytorch.global.torch.amax(a.sub(b).abs()).item_float();
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== 常量 + GC 探针 ===");
        int B = 4, S = 8, IN = 64, OUT = 64;
        float[] wf = new float[OUT * IN];
        for (int i = 0; i < wf.length; i++) wf[i] = (float) (Math.sin(i * 0.017) * 0.2);
        float[] xf = new float[B * S * IN];
        for (int i = 0; i < xf.length; i++) xf[i] = (float) Math.sin(i * 0.13);
        Tensor x = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(xf, new long[]{B, S, IN});

        AsConst m = new AsConst(wf, IN, OUT);
        m.eval();
        Tensor eager = m.forward(x);

        JitModule jm = org.bytedeco.pytorch.onnx.ONNXExporter.script(m, new Tensor[]{x}, "C");
        IValueVector iv = new IValueVector();
        iv.push_back(new IValue(x));

        Tensor jit1 = jm.forward(iv).toTensor();
        System.out.printf("  trace 后立即 forward      maxAbsDiff = %s%n", diff(jit1, eager));

        for (int i = 0; i < 5; i++) {
            System.gc();
            try { Thread.sleep(60); } catch (InterruptedException ignored) {}
        }
        Tensor jit2 = jm.forward(iv).toTensor();
        System.out.printf("  强制 GC 后 forward        maxAbsDiff = %s%n", diff(jit2, eager));

        // 造内存压力
        java.util.List<Tensor> junk = new java.util.ArrayList<>();
        for (int i = 0; i < 5000; i++) {
            junk.add(org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                    new float[4096], new long[]{64, 64}));
        }
        junk.clear();
        for (int i = 0; i < 3; i++) {
            System.gc();
            try { Thread.sleep(60); } catch (InterruptedException ignored) {}
        }
        Tensor jit3 = jm.forward(iv).toTensor();
        System.out.printf("  GC + 内存压力后 forward   maxAbsDiff = %s%n", diff(jit3, eager));

        System.out.println("\n  逐元素对比（eager vs 第一次 jit）：");
        int n = (int) eager.numel();
        float[] a = new float[n];
        float[] b = new float[n];
        eager.data_ptr_float().get(a);
        jit1.data_ptr_float().get(b);
        int shown = 0, bad = 0;
        for (int i = 0; i < n; i++) {
            if (a[i] != b[i]) {
                bad++;
                if (shown < 8) {
                    System.out.printf("      idx=%d eager=%.8f jit=%.8f%n", i, a[i], b[i]);
                    shown++;
                }
            }
        }
        System.out.println("      差异元素 = " + bad + " / " + n);
    }
}
