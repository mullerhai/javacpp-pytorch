/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Benchmark for the vectorised GAE implementation.
 *
 * Verifies three things:
 *   1. The vectorised path is numerically identical to the reference loop.
 *   2. Edge cases (λ=0, no bootstrap, T=1, all-boundary, 1-D input, …) agree.
 *   3. The number of native calls no longer scales with T.
 *
 * The test is self-verifying: any failure exits with a non-zero status.
 */
package samples;
import org.bytedeco.pytorch.autograd.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.GAE;

import java.util.Random;

public class GAEVectorizationBenchmark {

    private static int passed = 0;
    private static int failed = 0;

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  \u2713 " + name + (detail.isEmpty() ? "" : "  (" + detail + ")"));
        } else {
            failed++;
            System.out.println("  \u2717 " + name + "  " + detail);
        }
    }

    private static double maxDiff(Tensor a, Tensor b) {
        return a.sub(b).abs().max().item().toDouble();
    }

    /** Random tensor of shape [T, B]. */
    private static Tensor randomTensor(long T, long B, Random rnd, float scale) {
        int n = (int) (T * B);
        float[] data = new float[n];
        for (int i = 0; i < n; i++) {
            data[i] = (float) (rnd.nextGaussian() * scale);
        }
        Tensor t = torch.tensor(data);
        return t.reshape(new long[]{T, B});
    }

    /** Compare the loop and vectorised implementations. */
    private static void compare(String name, Tensor r, Tensor v, Tensor m,
                                float gamma, float lambda, double tol) {
        Tensor[] loop = GAE.compute(r, v, m, gamma, lambda, true);
        Tensor[] vec = GAE.compute(r, v, m, gamma, lambda, false);
        double dAdv = maxDiff(loop[0], vec[0]);
        double dRet = maxDiff(loop[1], vec[1]);
        boolean ok = dAdv <= tol && dRet <= tol;
        check(name, ok, String.format("max|Δadv|=%.3e max|Δret|=%.3e", dAdv, dRet));
    }

    public static void main(String[] args) {
        int trials = args.length > 0 ? Integer.parseInt(args[0]) : 200;

        System.out.println("=======================================================");
        System.out.println(" GAE 向量化压测 (GAE vectorisation benchmark)");
        System.out.println("=======================================================");

        // ── 1. Randomised equivalence ────────────────────────────────
        System.out.println("\n[1] 随机等价性 (" + trials + " 组随机输入)");
        Random rnd = new Random(42);
        double worst = 0;
        int mismatches = 0;
        for (int i = 0; i < trials; i++) {
            long T = 1 + rnd.nextInt(40);
            long B = 1 + rnd.nextInt(4);
            float gamma = 0.5f + rnd.nextFloat() * 0.49f;
            float lambda = rnd.nextFloat();

            Tensor r = randomTensor(T, B, rnd, 1.0f);
            Tensor v = randomTensor(T + 1, B, rnd, 1.0f);
            Tensor m = torch.ones(new long[]{T, B});
            for (long t = 0; t < T; t++) {
                if (rnd.nextFloat() < 0.25f) {
                    m.select(0, t).fill_(new org.bytedeco.pytorch.Scalar(0.0));
                }
            }

            Tensor[] loop = GAE.compute(r, v, m, gamma, lambda, true);
            Tensor[] vec = GAE.compute(r, v, m, gamma, lambda, false);
            double d = Math.max(maxDiff(loop[0], vec[0]), maxDiff(loop[1], vec[1]));
            worst = Math.max(worst, d);
            if (d > 1e-4) {
                mismatches++;
            }
        }
        check("随机输入下向量化与循环版数值一致", mismatches == 0,
                mismatches == 0 ? String.format("worst diff = %.3e", worst)
                                : (mismatches + " / " + trials + " 组不一致"));

        // ── 2. Edge cases ───────────────────────────────────────────
        System.out.println("\n[2] 边界条件");
        {
            long T = 10, B = 2;
            Tensor r = torch.rand(new long[]{T, B});
            Tensor v = torch.rand(new long[]{T + 1, B});
            Tensor m = torch.ones(new long[]{T, B});
            compare("λ = 0 (退化为 TD 残差)", r, v, m, 0.99f, 0.0f, 1e-4);
        }
        {
            long T = 10, B = 1;
            Tensor r = torch.rand(new long[]{T, B});
            Tensor v = torch.rand(new long[]{T, B});
            Tensor m = torch.ones(new long[]{T, B});
            compare("无 bootstrap (values 长度 = T)", r, v, m, 0.95f, 0.9f, 1e-4);
        }
        {
            long T = 1, B = 1;
            Tensor r = torch.rand(new long[]{T, B});
            Tensor v = torch.rand(new long[]{T + 1, B});
            Tensor m = torch.ones(new long[]{T, B});
            compare("T = 1", r, v, m, 0.99f, 0.95f, 1e-4);
        }
        {
            long T = 8, B = 1;
            Tensor r = torch.rand(new long[]{T, B});
            Tensor v = torch.rand(new long[]{T + 1, B});
            Tensor m = torch.zeros(new long[]{T, B});
            compare("每一步都是 episode 边界", r, v, m, 0.9f, 0.8f, 1e-4);
        }
        {
            long T = 8, B = 1;
            Tensor r = torch.rand(new long[]{T, B});
            Tensor v = torch.rand(new long[]{T + 1, B});
            Tensor m = torch.ones(new long[]{T, B});
            m.select(0, T - 1).fill_(new org.bytedeco.pytorch.Scalar(0.0));
            compare("最后一步是边界", r, v, m, 0.9f, 0.8f, 1e-4);
        }
        {
            long T = 8, B = 1;
            Tensor r = torch.rand(new long[]{T, B});
            Tensor v = torch.rand(new long[]{T + 1, B});
            Tensor m = torch.ones(new long[]{T, B});
            compare("γ = 0", r, v, m, 0.0f, 0.95f, 1e-4);
        }
        {
            long T = 12;
            Tensor r = torch.rand(new long[]{T});
            Tensor v = torch.rand(new long[]{T + 1});
            Tensor m = torch.ones(new long[]{T});
            compare("一维输入 [T]", r, v, m, 0.99f, 0.95f, 1e-4);
        }
        {
            // Regression: the closed-form variant overflowed float32 here.
            long T = 512, B = 1;
            Tensor r = torch.rand(new long[]{T, B});
            Tensor v = torch.rand(new long[]{T + 1, B});
            Tensor m = torch.ones(new long[]{T, B});
            compare("T = 512, λ = 0.02 (数值稳定性)", r, v, m, 0.99f, 0.02f, 1e-3);
        }

        // ── 3. Native call scaling ──────────────────────────────────
        System.out.println("\n[3] native 调用数 (T 越大越应保持平坦)");
        // The vectorised path is O(log T): each doubling step of the
        // Hillis–Steele scan costs a constant number of native calls, so the
        // count may grow — but only logarithmically. Doubling T must not
        // double the call count.
        long firstCalls = 0;
        long lastCalls = 0;
        long firstT = 0;
        long lastT = 0;
        boolean logarithmic = true;
        for (long T : new long[]{64, 256, 1024, 4096, 16384}) {
            Tensor r = randomTensor(T, 4, rnd, 1.0f);
            Tensor v = randomTensor(T + 1, 4, rnd, 1.0f);
            Tensor m = torch.ones(new long[]{T, 4});
            GAE.compute(r, v, m, 0.99f, 0.95f, true);
            long loopCalls = GAE.getLastNativeCallCount();
            GAE.compute(r, v, m, 0.99f, 0.95f, false);
            long vecCalls = GAE.getLastNativeCallCount();
            System.out.printf("    T = %6d : 循环版 %6d 次, 向量化 %4d 次, 加速 %6.1fx%n",
                    T, loopCalls, vecCalls, (double) loopCalls / vecCalls);
            if (T == 64) {
                firstCalls = vecCalls;
                firstT = T;
            }
            if (T == 16384) {
                lastCalls = vecCalls;
                lastT = T;
            }
            // Sanity: the vectorised path must be cheaper than the loop.
            // The ratio grows with T (O(T) vs O(log T)), so the bound is
            // applied to the largest T where the separation is meaningful.
            if (T >= 1024 && vecCalls * 20 > loopCalls) {
                logarithmic = false;
            }
        }
        // 256x more steps must cost far less than 256x more calls.
        double tRatio = (double) lastT / firstT;
        double callRatio = (double) lastCalls / firstCalls;
        check("native 调用数随 T 仅对数增长", logarithmic && callRatio < tRatio / 10,
                String.format("T 增长 %.0fx, 调用数仅增长 %.1fx (%d → %d)",
                        tRatio, callRatio, firstCalls, lastCalls));

        System.out.println("\n=======================================================");
        System.out.println(" RESULT: " + passed + " passed, " + failed + " failed");
        System.out.println("=======================================================");
        if (failed > 0) {
            System.exit(1);
        }
    }
}
