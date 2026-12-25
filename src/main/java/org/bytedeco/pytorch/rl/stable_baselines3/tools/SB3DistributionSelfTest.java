/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.tools;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.BernoulliDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.CategoricalDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.DiagGaussianDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.MultiCategoricalDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.SquashedDiagGaussianDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.TanhBijector;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;

/**
 * 分布层的<b>自包含</b>数值验证（不需要 Python 环境）。
 *
 * <p><b>为什么需要这个。</b>
 * {@link SB3ParityTest} 需要 Python 侧的黄金向量才能跑，
 * 但 CI 环境里未必有 torch。这个类用<b>纯 Java 解析公式</b>算出期望值，
 * 用来验证实现的<b>数学正确性</b>，随时可跑。</p>
 *
 * <p><b>验证的内容：</b></p>
 * <ul>
 *   <li>{@code DiagGaussianDistribution.logProb}：
 *       对角高斯的对数似然 {@code Σ[-0.5((a-μ)/σ)² - log σ - 0.5 log 2π]}；</li>
 *   <li>{@code DiagGaussianDistribution.entropy}：
 *       {@code Σ[log σ + 0.5 log 2πe]}；</li>
 *   <li>{@code SquashedDiagGaussianDistribution.logProb}：
 *       高斯对数似然 <b>减去</b> {@code Σ log(1 - a² + ε)}；</li>
 *   <li>{@code TanhBijector.atanh}：与 {@code 0.5*ln((1+x)/(1-x))} 等价；</li>
 *   <li>{@code TanhBijector.inverse}：与 {@code atanh} 互逆；</li>
 *   <li>{@code CategoricalDistribution.logProb}：{@code log_softmax} 后 gather；</li>
 *   <li>{@code CategoricalDistribution.entropy}：{@code -Σ p log p}；</li>
 *   <li>{@code BernoulliDistribution.logProb}：
 *       {@code Σ[a log p + (1-a) log(1-p)]}；</li>
 *   <li>{@code MultiCategoricalDistribution.logProb}：各子空间之和。</li>
 * </ul>
 */
public final class SB3DistributionSelfTest {

    private static int passed;
    private static int failed;

    public static void main(String[] args) {
        System.out.println("=========================================================");
        System.out.println(" SB3 分布层自包含数值验证");
        System.out.println("=========================================================");

        testDiagGaussian();
        testSquashedGaussian();
        testTanhBijector();
        testCategorical();
        testMultiCategorical();
        testBernoulli();

        System.out.println();
        System.out.printf("通过: %d   失败: %d%n", passed, failed);
        if (failed > 0) {
            System.exit(1);
        }
        System.out.println("✅ 分布层数学正确");
    }

    // ──────────────────────────────────────────────────────────

    private static void testDiagGaussian() {
        double[][] mean = {{0.5, -1.0}, {0.0, 0.25}, {-0.75, 2.0}};
        double[][] logStd = {{-1.0, 0.0}, {-0.5, -1.5}, {0.5, -0.25}};
        double[][] actions = {{0.3, -0.4}, {1.2, 0.1}, {-0.2, 1.5}};

        Tensor meanT = toTensor(mean);
        Tensor logStdT = toTensor(logStd);
        Tensor actionsT = toTensor(actions);

        DiagGaussianDistribution dist = new DiagGaussianDistribution(2);
        dist.probaDistribution(meanT, logStdT);

        // 参考值（纯 Java 解析公式）
        double[] expectedLogProb = new double[3];
        double[] expectedEntropy = new double[3];
        for (int b = 0; b < 3; b++) {
            double lp = 0;
            double ent = 0;
            for (int d = 0; d < 2; d++) {
                double sigma = Math.exp(logStd[b][d]);
                double diff = (actions[b][d] - mean[b][d]) / sigma;
                lp += -0.5 * diff * diff - logStd[b][d]
                        - 0.5 * Math.log(2 * Math.PI);
                ent += logStd[b][d] + 0.5 * Math.log(2 * Math.PI * Math.E);
            }
            expectedLogProb[b] = lp;
            expectedEntropy[b] = ent;
        }

        check("DiagGaussian.logProb",
                expectedLogProb, toDoubleArray(dist.logProb(actionsT)), 1e-4);
        check("DiagGaussian.entropy",
                expectedEntropy, toDoubleArray(dist.entropy()), 1e-4);
    }

    // ──────────────────────────────────────────────────────────

    private static void testSquashedGaussian() {
        double[][] mean = {{0.2, -0.3}, {0.5, 0.1}};
        double[][] logStd = {{-0.8, -0.4}, {-1.2, 0.3}};
        // 固定动作（已经过 tanh 压缩）
        double[][] actions = {{0.19, -0.29}, {0.46, 0.10}};

        Tensor meanT = toTensor(mean);
        Tensor logStdT = toTensor(logStd);
        Tensor actionsT = toTensor(actions);

        SquashedDiagGaussianDistribution dist = new SquashedDiagGaussianDistribution(2, 1e-6f);
        dist.probaDistribution(meanT, logStdT);

        // 参考值：高斯对数似然（用反 tanh 回到高斯空间） - Σ log(1 - a² + ε)
        double[] expected = new double[2];
        for (int b = 0; b < 2; b++) {
            // 反 tanh
            double x0 = 0.5 * Math.log((1 + actions[b][0]) / (1 - actions[b][0]));
            double x1 = 0.5 * Math.log((1 + actions[b][1]) / (1 - actions[b][1]));
            double[] xs = {x0, x1};

            double lp = 0;
            for (int d = 0; d < 2; d++) {
                double sigma = Math.exp(logStd[b][d]);
                double diff = (xs[d] - mean[b][d]) / sigma;
                lp += -0.5 * diff * diff - logStd[b][d]
                        - 0.5 * Math.log(2 * Math.PI);
            }
            // 压缩修正项
            for (int d = 0; d < 2; d++) {
                lp -= Math.log(1 - actions[b][d] * actions[b][d] + 1e-6);
            }
            expected[b] = lp;
        }

        check("SquashedDiagGaussian.logProb",
                expected, toDoubleArray(dist.logProb(actionsT)), 1e-4);

        // 熵没有解析式 → 必须返回 null（与 Python 的 None 对应）
        if (dist.entropy() != null) {
            fail("SquashedDiagGaussian.entropy", "应为 null（Python 返回 None），实际: "
                    + dist.entropy());
        } else {
            pass("SquashedDiagGaussian.entropy == null");
        }
    }

    // ──────────────────────────────────────────────────────────

    private static void testTanhBijector() {
        double[] xs = {-0.9, -0.5, -0.1, 0.0, 0.1, 0.5, 0.9, 0.999};
        Tensor t = Utils.fromArray(toFloat(xs));

        double[] expectedAtanh = new double[xs.length];
        double[] expectedInverse = new double[xs.length];
        for (int i = 0; i < xs.length; i++) {
            expectedAtanh[i] = 0.5 * Math.log((1 + xs[i]) / (1 - xs[i]));
            // inverse 会先 clip 到 [-1+eps, 1-eps]
            double eps = 1.1920929e-07;
            double clipped = Math.max(-1 + eps, Math.min(1 - eps, xs[i]));
            expectedInverse[i] = 0.5 * Math.log((1 + clipped) / (1 - clipped));
        }

        check("TanhBijector.atanh",
                expectedAtanh, toDoubleArray(TanhBijector.atanh(t)), 1e-4);
        check("TanhBijector.inverse",
                expectedInverse, toDoubleArray(TanhBijector.inverse(t)), 1e-4);

        // forward(atanh(x)) == x
        Tensor roundTrip = TanhBijector.forward(TanhBijector.atanh(t));
        double[] expectedRoundTrip = xs.clone();
        check("TanhBijector.forward(atanh(x)) == x",
                expectedRoundTrip, toDoubleArray(roundTrip), 1e-4);

        // log_prob_correction = log(1 - tanh(x)^2 + eps)
        double[] expectedCorr = new double[xs.length];
        for (int i = 0; i < xs.length; i++) {
            double th = Math.tanh(xs[i]);
            expectedCorr[i] = Math.log(1 - th * th + 1e-6);
        }
        check("TanhBijector.logProbCorrection",
                expectedCorr,
                toDoubleArray(new TanhBijector().logProbCorrection(t)), 1e-4);
    }

    // ──────────────────────────────────────────────────────────

    private static void testCategorical() {
        double[][] logits = {{1.0, 2.0, -1.0}, {0.1, 0.2, 0.3}, {-1.0, -2.0, 3.0}};
        long[][] actions = {{2}, {1}, {0}};

        Tensor logitsT = toTensor(logits);
        Tensor actionsT = org.bytedeco.pytorch.global.torch.tensor(actions);

        CategoricalDistribution dist = new CategoricalDistribution(3);
        dist.probaDistribution(logitsT);

        double[] expectedLogProb = new double[3];
        double[] expectedEntropy = new double[3];
        for (int b = 0; b < 3; b++) {
            // softmax
            double max = -Double.MAX_VALUE;
            for (double l : logits[b]) {
                max = Math.max(max, l);
            }
            double sum = 0;
            double[] p = new double[3];
            for (int d = 0; d < 3; d++) {
                p[d] = Math.exp(logits[b][d] - max);
                sum += p[d];
            }
            for (int d = 0; d < 3; d++) {
                p[d] /= sum;
            }
            expectedLogProb[b] = Math.log(p[(int) actions[b][0]]);
            double ent = 0;
            for (int d = 0; d < 3; d++) {
                ent -= p[d] * Math.log(p[d]);
            }
            expectedEntropy[b] = ent;
        }

        check("Categorical.logProb",
                expectedLogProb, toDoubleArray(dist.logProb(actionsT)), 1e-4);
        check("Categorical.entropy",
                expectedEntropy, toDoubleArray(dist.entropy()), 1e-4);
    }

    // ──────────────────────────────────────────────────────────

    private static void testMultiCategorical() {
        // 两个子空间，维度分别是 3 和 2
        double[][] logits = {{1.0, 2.0, -1.0, 0.5, -0.5}, {0.1, 0.2, 0.3, -1.0, 1.0}};
        long[][] actions = {{2, 1}, {0, 0}};

        Tensor logitsT = toTensor(logits);
        Tensor actionsT = org.bytedeco.pytorch.global.torch.tensor(actions);

        MultiCategoricalDistribution dist = new MultiCategoricalDistribution(new int[]{3, 2});
        dist.probaDistribution(logitsT);

        int[] split = {3, 2};
        int[] offset = {0, 3};
        double[] expectedLogProb = new double[2];
        double[] expectedEntropy = new double[2];
        for (int b = 0; b < 2; b++) {
            double lp = 0;
            double ent = 0;
            for (int s = 0; s < split.length; s++) {
                double max = -Double.MAX_VALUE;
                for (int d = 0; d < split[s]; d++) {
                    max = Math.max(max, logits[b][offset[s] + d]);
                }
                double sum = 0;
                double[] p = new double[split[s]];
                for (int d = 0; d < split[s]; d++) {
                    p[d] = Math.exp(logits[b][offset[s] + d] - max);
                    sum += p[d];
                }
                for (int d = 0; d < split[s]; d++) {
                    p[d] /= sum;
                }
                lp += Math.log(p[(int) actions[b][s]]);
                for (int d = 0; d < split[s]; d++) {
                    ent -= p[d] * Math.log(p[d]);
                }
            }
            expectedLogProb[b] = lp;
            expectedEntropy[b] = ent;
        }

        check("MultiCategorical.logProb",
                expectedLogProb, toDoubleArray(dist.logProb(actionsT)), 1e-4);
        check("MultiCategorical.entropy",
                expectedEntropy, toDoubleArray(dist.entropy()), 1e-4);
    }

    // ──────────────────────────────────────────────────────────

    private static void testBernoulli() {
        double[][] logits = {{0.5, -0.5, 1.0}, {2.0, -2.0, 0.0}};
        double[][] actions = {{1.0, 0.0, 1.0}, {1.0, 0.0, 0.0}};

        Tensor logitsT = toTensor(logits);
        Tensor actionsT = toTensor(actions);

        BernoulliDistribution dist = new BernoulliDistribution(3);
        dist.probaDistribution(logitsT);

        double[] expectedLogProb = new double[2];
        double[] expectedEntropy = new double[2];
        for (int b = 0; b < 2; b++) {
            double lp = 0;
            double ent = 0;
            for (int d = 0; d < 3; d++) {
                double p = 1.0 / (1.0 + Math.exp(-logits[b][d]));
                double a = actions[b][d];
                lp += a * Math.log(p) + (1 - a) * Math.log(1 - p);
                ent += -(p * Math.log(p) + (1 - p) * Math.log(1 - p));
            }
            expectedLogProb[b] = lp;
            expectedEntropy[b] = ent;
        }

        check("Bernoulli.logProb",
                expectedLogProb, toDoubleArray(dist.logProb(actionsT)), 1e-4);
        check("Bernoulli.entropy",
                expectedEntropy, toDoubleArray(dist.entropy()), 1e-4);
    }

    // ──────────────────────────────────────────────────────────
    // 辅助
    // ──────────────────────────────────────────────────────────

    private static Tensor toTensor(double[][] data) {
        float[] flat = new float[data.length * data[0].length];
        int k = 0;
        for (double[] row : data) {
            for (double v : row) {
                flat[k++] = (float) v;
            }
        }
        return Utils.fromArray(flat, new long[]{data.length, data[0].length});
    }

    private static double[] toDoubleArray(Tensor t) {
        float[] f = Utils.tensorToFloatArray(t.detach().reshape(new long[]{-1}));
        double[] d = new double[f.length];
        for (int i = 0; i < f.length; i++) {
            d[i] = f[i];
        }
        return d;
    }

    private static float[] toFloat(double[] d) {
        float[] f = new float[d.length];
        for (int i = 0; i < d.length; i++) {
            f[i] = (float) d[i];
        }
        return f;
    }

    private static void check(String label, double[] expected, double[] actual, double tol) {
        if (expected.length != actual.length) {
            fail(label, "长度不一致: expected=" + expected.length + " actual=" + actual.length);
            return;
        }
        double maxErr = 0;
        int idx = -1;
        for (int i = 0; i < expected.length; i++) {
            double e = Math.abs(expected[i] - actual[i]);
            if (e > maxErr) {
                maxErr = e;
                idx = i;
            }
        }
        if (maxErr > tol) {
            fail(label, String.format("最大误差 %.3e @ %d (期望 %.8f, 实际 %.8f, 容差 %.1e)",
                    maxErr, idx, expected[idx], actual[idx], tol));
        } else {
            pass(label);
        }
    }

    private static void pass(String label) {
        passed++;
        System.out.println("  ✓ " + label);
    }

    private static void fail(String label, String msg) {
        failed++;
        System.out.println("  ✗ " + label + ": " + msg);
    }
}
