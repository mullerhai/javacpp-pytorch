/*
 * 在 StableTransformerBlock 内部逐算子二分：
 * 把块的 forward 拆成若干「前缀步骤」，每一���单独 trace 一次，
 * 比较 eager 与 TorchScript 的最大绝对偏差，找出<b>第一个</b>出现偏差的步骤。
 *
 * <p>结论用于判断：偏差是「trace 改变了计算」（真 bug），
 * 还是「浮点累加顺序不同」（正常误差）。</p>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.TensorOptional;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.global.torch;

public class BlockStepProbe {

    static final int B = 4, S = 8, H = 8, D = 8, E = 64;
    static final int HALF = H / 2;

    /** 第 n 步：返回块 forward 的第 n 个中间结果。 */
    static class Step extends Module {
        final int n;
        Step(int n) { super("step" + n); this.n = n; }

        @Override public Tensor forward(Tensor x) {
            // x: [B, S, E]
            Tensor q = linear(x, 0, E, E).view(B, S, H, D).transpose(1, 2);
            Tensor k = linear(x, 1, E, E).view(B, S, H, D).transpose(1, 2);
            Tensor v = linear(x, 2, E, E).view(B, S, H, D).transpose(1, 2);
            if (n == 0) return q;
            if (n == 1) return k;

            Scalar scale = new Scalar((float) Math.sqrt(D));
            Tensor stdScores = torch.matmul(
                    q.narrow(1, 0, HALF), k.narrow(1, 0, HALF).transpose(2, 3)).div(scale);
            if (n == 2) return stdScores;

            Tensor pen = penumbral(q.narrow(1, HALF, HALF), k.narrow(1, HALF, HALF));
            if (n == 3) return pen;

            Tensor scores = torch.cat(new TensorVector(stdScores, pen), 1);
            if (n == 4) return scores;

            Tensor alibi = alibiBias();
            Tensor biased = scores.add(alibi);
            if (n == 5) return biased;

            Tensor causal = torch.triu(
                    torch.ones(new long[]{S, S},
                            new TensorOptions().dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.ScalarType.Float))),
                    1).mul(new Scalar(-1e9)).unsqueeze(0).unsqueeze(0);
            Tensor masked = biased.add(causal);
            if (n == 6) return masked;

            Tensor attn = masked.softmax(-1);
            if (n == 7) return attn;

            Tensor attended = torch.matmul(attn, v);
            if (n == 8) return attended;

            Tensor reshaped = attended.transpose(1, 2).contiguous().view(B, S, E);
            if (n == 9) return reshaped;

            Tensor outProj = linear(reshaped, 3, E, E);
            if (n == 10) return outProj;

            Tensor withRes = x.add(outProj);
            if (n == 11) return withRes;

            Tensor normed1 = layerNorm(withRes);
            if (n == 12) return normed1;

            Tensor ff = torch.relu(linear(normed1, 4, E, E * 4));
            if (n == 13) return ff;

            Tensor ff2 = linear(ff, 5, E * 4, E);
            if (n == 14) return ff2;

            return layerNorm(normed1.add(ff2));
        }
    }

    // 确定性权重（不依赖随机数）
    static float[] w(int seed, int n) {
        float[] v = new float[n];
        for (int i = 0; i < n; i++) v[i] = (float) (Math.sin((i + 1) * (seed + 1) * 0.017) * 0.2);
        return v;
    }

    static Tensor linear(Tensor x, int seed, int in, int out) {
        float[] wb = w(seed * 2, out * in);
        float[] bb = w(seed * 2 + 1, out);
        Tensor weight = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(wb, new long[]{out, in});
        Tensor bias = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(bb, new long[]{out});
        return torch.addmm(bias, x.view(-1, in), weight.t()).view(x.size(0), x.size(1), out);
    }

    static Tensor layerNorm(Tensor x) {
        return torch.layer_norm(x, new long[]{E},
                new TensorOptional(), new TensorOptional(), 1e-5, true);
    }

    static Tensor alibiBias() {
        int total = H * S * S;
        float[] flat = new float[total];
        for (int h = 0; h < H; h++) {
            float slope = (float) Math.pow(2, -8.0 * (h + 1) / H);
            for (int i = 0; i < S; i++) {
                for (int j = 0; j < S; j++) {
                    int idx = ((0 * H + h) * S + i) * S + j;
                    flat[idx] = slope * (j - i);
                }
            }
        }
        return org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                flat, new long[]{1, H, S, S});
    }

    static Tensor penumbral(Tensor q, Tensor k) {
        Tensor diff = q.unsqueeze(3).sub(k.unsqueeze(2));
        Tensor pd = diff.mul(diff).sum(new long[]{-1L}).sqrt();
        Tensor pen = torch.exp(pd.mul(new Scalar(-1.0)));
        return pen.div(new Scalar((float) Math.sqrt(D)));
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== StableTransformerBlock 逐步二分（eager ↔ TorchScript）===");
        float[] xf = new float[B * S * E];
        for (int i = 0; i < xf.length; i++) xf[i] = (float) Math.sin(i * 0.13);
        Tensor x = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(xf, new long[]{B, S, E});

        String[] names = {
                "0: q = Linear(x).view().transpose()",
                "1: k = Linear(x).view().transpose()",
                "2: stdScores = matmul(narrow, narrow.T) / sqrt",
                "3: penumbralScores = exp(-||q-k||) / sqrt",
                "4: scores = cat(stdScores, penumbralScores)",
                "5: biasedScores = scores + alibiBias",
                "6: maskedScores = biasedScores + causalMask",
                "7: attnWeights = softmax(maskedScores)",
                "8: attended = matmul(attnWeights, v)",
                "9: reshaped = attended.T.contiguous().view()",
                "10: outProj = Linear(reshaped)",
                "11: withRes = x + outProj",
                "12: normed1 = LayerNorm(withRes)",
                "13: ff = relu(Linear(normed1))",
                "14: ff2 = Linear(ff)",
                "15: out = LayerNorm(normed1 + ff2)"};

        for (int n = 0; n < names.length; n++) {
            Step m = new Step(n);
            m.eval();
            Tensor eager = m.forward(x);
            try {
                JitModule jm = org.bytedeco.pytorch.onnx.ONNXExporter.script(m, new Tensor[]{x}, "S");
                IValueVector iv = new IValueVector();
                iv.push_back(new IValue(x));
                Tensor got = jm.forward(iv).toTensor();
                double d = org.bytedeco.pytorch.global.torch.amax(got.sub(eager).abs()).item_float();
                System.out.printf("  %-52s maxAbsDiff=%-24s %s%n", names[n], d,
                        d == 0.0 ? "逐位相同" : "★ 有差异");
            } catch (Throwable t) {
                System.out.printf("  %-52s 失败: %s%n", names[n], t.getMessage());
            }
        }
    }
}
