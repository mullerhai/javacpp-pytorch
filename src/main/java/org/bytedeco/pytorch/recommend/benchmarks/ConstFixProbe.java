/*
 * 验证 Java 侧的替代构造方式能否避开 dispatcher：
 *
 *   A) torch.tensor(float[])                 —— 现状，会被记成 aten::empty
 *   B) torch.from_blob(...) + clone()        —— 候选
 *   C) torch.zeros(...) + copy_(...)         —— 候选（copy_ 走 dispatcher，会被记录）
 *
 * 判断标准：traced 图里是否出现 aten::empty。
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;

public class ConstFixProbe {

    static final int IN = 64, OUT = 64;

    static class M extends Module {
        final int mode;
        final float[] wf;
        M(int mode, float[] wf) { super("m" + mode); this.mode = mode; this.wf = wf; }

        @Override public Tensor forward(Tensor x) {
            Tensor weight;
            switch (mode) {
                case 0:  // 现状
                    weight = torch.tensor(wf, new TensorOptions().dtype(
                            new ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.ScalarType.Float)))
                            .reshape(new long[]{OUT, IN});
                    break;
                case 1: {  // from_blob + clone
                    FloatPointer buf = new FloatPointer(wf.length);
                    buf.put(wf, 0, wf.length);
                    Tensor blob = torch.from_blob(buf, new long[]{OUT, IN});
                    weight = blob.clone();
                    break;
                }
                case 2: {  // zeros + copy_
                    weight = torch.zeros(new long[]{OUT, IN},
                            new TensorOptions().dtype(new ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.ScalarType.Float)));
                    FloatPointer buf = new FloatPointer(wf.length);
                    buf.put(wf, 0, wf.length);
                    weight.copy_(torch.from_blob(buf, new long[]{OUT, IN}));
                    break;
                }
                default:
                    throw new IllegalStateException();
            }
            Tensor bias = torch.zeros(new long[]{OUT},
                    new TensorOptions().dtype(new ScalarTypeOptional(
                            org.bytedeco.pytorch.global.torch.ScalarType.Float)));
            Tensor x2 = x.view(-1, IN);
            return torch.addmm(bias, x2, weight.t()).view(x.size(0), x.size(1), -1);
        }
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== Java 侧常量构造方式对比 ===");
        int B = 4, S = 8;
        float[] wf = new float[OUT * IN];
        for (int i = 0; i < wf.length; i++) wf[i] = (float) (Math.sin(i * 0.017) * 0.2);
        float[] xf = new float[B * S * IN];
        for (int i = 0; i < xf.length; i++) xf[i] = (float) Math.sin(i * 0.13);
        Tensor x = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(xf, new long[]{B, S, IN});

        String[] names = {
                "0: torch.tensor(float[])  【现状】",
                "1: torch.from_blob + clone()",
                "2: torch.zeros + copy_(from_blob)"};
        for (int mode = 0; mode < names.length; mode++) {
            M m = new M(mode, wf);
            m.eval();
            try {
                Tensor eager = m.forward(x);
                org.bytedeco.pytorch.jit.JitModule jm =
                        org.bytedeco.pytorch.onnx.ONNXExporter.script(m, new Tensor[]{x}, "M");
                org.bytedeco.pytorch.IValueVector iv = new org.bytedeco.pytorch.IValueVector();
                iv.push_back(new org.bytedeco.pytorch.IValue(x));
                Tensor got = jm.forward(iv).toTensor();
                double d = org.bytedeco.pytorch.global.torch.amax(got.sub(eager).abs()).item_float();
                System.out.printf("  %-40s maxAbsDiff = %-24s %s%n", names[mode], d,
                        d == 0.0 ? "逐位相同 ✓" : "★ 有差异");
            } catch (Throwable t) {
                System.out.printf("  %-40s 失败: %s%n", names[mode], t.getMessage());
            }
        }
    }
}
