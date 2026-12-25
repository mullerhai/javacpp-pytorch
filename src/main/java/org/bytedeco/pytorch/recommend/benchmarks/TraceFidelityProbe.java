/*
 * 找出「eager 前向」与「torch.jit.trace 后的前向」之间不再逐位相等的算子。
 *
 * <p>逐个把候选算子单独 trace 一次，比较 eager 与 jit 的输出是否逐位相同。
 * 这能把「数值偏差的来源」定位到具体算子，而不是靠猜。</p>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.LongVector;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.LayerNormImpl;
import org.bytedeco.pytorch.nn.options.LayerNormOptions;

import java.util.function.Function;

public class TraceFidelityProbe {

    static float[] data(int n) {
        float[] v = new float[n];
        for (int i = 0; i < n; i++) v[i] = (float) Math.sin(i * 0.37) * 1.5f;
        return v;
    }

    static Tensor t(float[] v, long... shape) {
        return org.bytedeco.pytorch.recommend.TensorHelpers.tensor(v, shape);
    }

    interface Op {
        Tensor apply(Module m, Tensor x);
    }

    static void check(String name, Module m, Tensor x) {
        try {
            Tensor eager = m.forward(x);
            Tensor[] argv = {x};
            JitModule jm = org.bytedeco.pytorch.onnx.ONNXExporter.script(m, argv, "T");
            IValueVector iv = new IValueVector();
            iv.push_back(new IValue(x));
            Tensor got = jm.forward(iv).toTensor();
            double d = org.bytedeco.pytorch.global.torch.amax(got.sub(eager).abs()).item_float();
            System.out.printf("  %-42s maxAbsDiff=%-14s %s%n", name, d,
                    d == 0.0 ? "逐位相同" : "★ 有差异");
        } catch (Throwable t) {
            System.out.printf("  %-42s 失败: %s%n", name, t.getMessage());
        }
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== trace 保真度探针（eager vs jit）===");
        LongVector shape = new LongVector(3);
        shape.put(0, 4L);
        shape.put(1, 8L);
        shape.put(2, 64L);

        // ---- 1. Linear (2D / 3D) ----
        LinearImpl lin = new LinearImpl(64L, 64L);
        lin.eval();
        Tensor x3 = t(data(4 * 8 * 64), 4, 8, 64);
        check("Linear 3D", lin, x3);

        // ---- 2. LayerNorm ----
        LongVector ns = new LongVector(1);
        ns.put(0, 64L);
        LayerNormImpl ln = new LayerNormImpl(new LayerNormOptions(ns));
        ln.eval();
        check("LayerNorm", ln, x3);

        // ---- 3. matmul + softmax (attention-like) ----
        Module attn = new Module("attn") {
            public Tensor forward(Tensor x) {
                Tensor q = x.view(4, 8, 8, 8).transpose(1, 2);
                Tensor k = x.view(4, 8, 8, 8).transpose(1, 2);
                Tensor s = torch.matmul(q, k.transpose(2, 3)).div(new Scalar(2.828427));
                return s.softmax(-1);
            }
        };
        attn.eval();
        check("matmul+softmax", attn, x3);

        // ---- 4. narrow + transpose + matmul ----
        Module narrowMod = new Module("narrow") {
            public Tensor forward(Tensor x) {
                Tensor q = x.view(4, 8, 8, 8).transpose(1, 2);
                return torch.matmul(q.narrow(1, 0, 4), q.narrow(1, 0, 4).transpose(2, 3));
            }
        };
        narrowMod.eval();
        check("narrow+transpose+matmul", narrowMod, x3);

        // ---- 5. sum(-1) + sqrt (penumbral 的核心) ----
        Module pen = new Module("pen") {
            public Tensor forward(Tensor x) {
                Tensor q = x.view(4, 8, 4, 2, 8).transpose(1, 2);
                Tensor k = x.view(4, 8, 4, 2, 8).transpose(1, 2);
                Tensor diff = q.unsqueeze(3).sub(k.unsqueeze(2));
                Tensor pd = diff.mul(diff).sum(new long[]{-1L}).sqrt();
                return torch.exp(pd.mul(new Scalar(-1.0)));
            }
        };
        pen.eval();
        check("penumbral (sub/mul/sum/sqrt/exp)", pen, x3);

        // ---- 6. cat + add ----
        Module catMod = new Module("cat") {
            public Tensor forward(Tensor x) {
                return torch.cat(new org.bytedeco.pytorch.TensorVector(x, x), 1);
            }
        };
        catMod.eval();
        check("cat", catMod, x3);

        // ---- 7. clamp + embedding ----
        Module emb = new Module("emb") {
            private final org.bytedeco.pytorch.nn.modules.EmbeddingImpl e =
                    new org.bytedeco.pytorch.nn.modules.EmbeddingImpl(
                            new org.bytedeco.pytorch.nn.options.EmbeddingOptions(20, 64));
            public Tensor forward(Tensor x) {
                return e.forward(x);
            }
        };
        emb.eval();
        Tensor ids = torch.randint(
                0L, 20L, new long[]{4, 8, 64},
                new TensorOptions().dtype(
                        new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Long)));
        check("embedding", emb, ids);

        // ---- 8. sigmoid (输出层) ----
        Module sig = new Module("sig") {
            public Tensor forward(Tensor x) {
                return x.sigmoid().squeeze(2);
            }
        };
        sig.eval();
        check("sigmoid+squeeze", sig, t(data(4 * 8 * 1), 4, 8, 1));

        // ---- 9. Linear + LayerNorm + residual (Transformer block 片段) ----
        Module block = new Module("block") {
            private final LinearImpl l1 = new LinearImpl(64L, 64L);
            private final LinearImpl l2 = new LinearImpl(64L, 256L);
            private final LinearImpl l3 = new LinearImpl(256L, 64L);
            public Tensor forward(Tensor x) {
                Tensor h = l1.forward(x);
                h = torch.relu(l2.forward(h));
                h = l3.forward(h);
                return l1.forward(x).add(h);
            }
        };
        block.eval();
        check("Linear x3 + relu + residual", block, x3);
    }
}
