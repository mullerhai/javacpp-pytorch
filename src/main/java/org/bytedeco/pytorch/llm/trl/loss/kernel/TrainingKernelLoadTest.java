/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.trl.loss.kernel;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.data.preference.PreferenceDataPipeline;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * The pressure test for the training kernels.
 *
 * <p>This is not a unit test — it is a load test. It answers the questions
 * that a production training run actually raises:</p>
 *
 * <ul>
 *   <li><b>Throughput</b> — how many loss evaluations per second can the
 *       kernel sustain, and how does that scale with the batch size?</li>
 *   <li><b>Memory</b> — does the kernel leak? (A loss kernel that allocates
 *       per call and never frees will OOM after a few thousand steps.)</li>
 *   <li><b>Numerical stability</b> — does the loss stay finite at extreme
 *       log-probabilities? A loss that returns NaN on a confident batch will
 *       silently destroy a training run.</li>
 *   <li><b>Scaling</b> — is the cost linear in the batch size, or is there a
 *       hidden quadratic?</li>
 * </ul>
 *
 * <p>Every threshold is a hard assertion: the test fails (non-zero exit) when
 * a regression crosses it.</p>
 */
public final class TrainingKernelLoadTest {

    private static int failures = 0;
    private static int checks = 0;

    /** The minimum acceptable loss evaluations per second. */
    private static final double MIN_THROUGHPUT = 200.0;

    public static void main(String[] args) throws InterruptedException {
        System.out.println("══════════════════════════════════════════════════════════════");
        System.out.println("  TRAINING KERNEL LOAD TEST");
        System.out.println("══════════════════════════════════════════════════════════════");

        throughputScaling();
        memoryStability();
        numericalStability();
        pipelineThroughput();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("LOAD TEST = FAILED");
            System.exit(1);
        }
        System.out.println("LOAD TEST = OK");
    }

    // =====================================================================
    // 1. Throughput and scaling
    // =====================================================================

    private static void throughputScaling() {
        System.out.println();
        System.out.println("── 1. throughput scaling ──────────────────────────────────");

        int[] batchSizes = {8, 64, 256, 1024};
        double prevPerSample = 0;

        for (int b : batchSizes) {
            Tensor pC = randLogps(b);
            Tensor pR = randLogps(b);
            Tensor rC = randLogps(b);
            Tensor rR = randLogps(b);
            LossContext ctx = LossContext.builder().beta(0.1).build();

            // Warm-up (the first call pays the lazy-init cost).
            for (int i = 0; i < 20; i++) {
                PreferenceKernel.sigmoidLoss(pC, pR, rC, rR, ctx);
            }

            int iters = 500;
            long t0 = System.nanoTime();
            for (int i = 0; i < iters; i++) {
                PreferenceKernel.sigmoidLoss(pC, pR, rC, rR, ctx);
            }
            long dt = System.nanoTime() - t0;

            double perCallMs = dt / 1e6 / iters;
            double perSec = iters / (dt / 1e9);
            double perSampleUs = dt / 1e3 / iters / b;

            System.out.printf(Locale.US,
                    "  batch=%-6d %8.3f ms/call  %10.1f eval/s  %8.4f µs/sample%n",
                    b, perCallMs, perSec, perSampleUs);

            checks++;
            if (perSec < MIN_THROUGHPUT) {
                failures++;
                System.out.printf(Locale.US,
                        "    *** FAIL: %.1f eval/s is below the %.0f eval/s floor%n",
                        perSec, MIN_THROUGHPUT);
            }

            // The per-sample cost must not grow super-linearly. A 128x
            // increase in the batch must not cost more than ~256x the time.
            if (prevPerSample > 0) {
                double ratio = perSampleUs / prevPerSample;
                checks++;
                if (ratio > 2.0) {
                    failures++;
                    System.out.printf(Locale.US,
                            "    *** FAIL: per-sample cost grew %.2fx when the batch grew 4x%n",
                            ratio);
                }
            }
            prevPerSample = perSampleUs;
        }
    }

    // =====================================================================
    // 2. Memory stability
    // =====================================================================

    private static void memoryStability() throws InterruptedException {
        System.out.println();
        System.out.println("── 2. memory stability (leak check) ──────────────────────");

        Runtime rt = Runtime.getRuntime();
        System.gc();
        Thread.sleep(200);
        long before = rt.totalMemory() - rt.freeMemory();

        int b = 256;
        Tensor pC = randLogps(b);
        Tensor pR = randLogps(b);
        Tensor rC = randLogps(b);
        Tensor rR = randLogps(b);
        LossContext ctx = LossContext.builder().beta(0.1).build();

        // 20k iterations — a real training run does this many.
        for (int i = 0; i < 20_000; i++) {
            PreferenceKernel.sigmoidLoss(pC, pR, rC, rR, ctx);
            if (i % 5000 == 0) {
                System.gc();
                Thread.sleep(20);
                long used = rt.totalMemory() - rt.freeMemory();
                System.out.printf(Locale.US, "  iter %6d  heap used = %6.1f MB%n",
                        i, used / 1024.0 / 1024.0);
            }
        }
        System.gc();
        Thread.sleep(300);
        long after = rt.totalMemory() - rt.freeMemory();
        double growthMb = (after - before) / 1024.0 / 1024.0;

        System.out.printf(Locale.US, "  heap growth over 20k iterations = %+.2f MB%n", growthMb);

        checks++;
        // The JIT + ATen caches account for a few MB. A real leak of even a
        // single 4-byte tensor per call would be 80 kB here.
        if (growthMb > 64.0) {
            failures++;
            System.out.printf(Locale.US,
                    "    *** FAIL: the heap grew by %.2f MB over 20k iterations — possible leak%n",
                    growthMb);
        }
    }

    // =====================================================================
    // 3. Numerical stability
    // =====================================================================

    private static void numericalStability() {
        System.out.println();
        System.out.println("── 3. numerical stability ────────────────────────────────");

        double beta = 0.1;

        // --- Confident policies: the log-probabilities are near 0 ---
        {
            Tensor pC = tensor(new float[]{-1e-4f, -1e-4f});
            Tensor pR = tensor(new float[]{-1e-4f, -1e-4f});
            Tensor rC = tensor(new float[]{-1e-4f, -1e-4f});
            Tensor rR = tensor(new float[]{-1e-4f, -1e-4f});
            LossContext ctx = LossContext.builder().beta(beta).build();
            double v = PreferenceKernel.sigmoidLoss(pC, pR, rC, rR, ctx).item_double();
            checkFinite("sigmoid with near-zero logps", v);
            check("sigmoid with near-zero logps == log 2", Math.log(2.0), v);
        }

        // --- Very negative log-probabilities (the underflow regime) ---
        {
            Tensor pC = tensor(new float[]{-500f, -800f});
            Tensor pR = tensor(new float[]{-900f, -1200f});
            Tensor rC = tensor(new float[]{-600f, -900f});
            Tensor rR = tensor(new float[]{-1000f, -1300f});
            LossContext ctx = LossContext.builder().beta(beta).build();
            double v = PreferenceKernel.sigmoidLoss(pC, pR, rC, rR, ctx).item_double();
            checkFinite("sigmoid with extreme logps", v);
        }

        // --- ORPO with p → 1 (the odds ratio diverges) ---
        {
            Tensor pC = tensor(new float[]{-1e-8f, -1e-9f});
            Tensor pR = tensor(new float[]{-10f, -20f});
            LossContext ctx = LossContext.builder().beta(beta).eps(1e-8).build();
            double v = PreferenceKernel.orpoLoss(pC, pR, ctx).item_double();
            checkFinite("orpo with p -> 1", v);
        }

        // --- The DFT loss on a confident policy ---
        {
            // logits [1, 4, 3]: the target token has probability ~1.
            Tensor logits = tensor(new float[]{
                    0f, 20f, 0f,
                    0f, 20f, 0f,
                    0f, 20f, 0f,
                    0f, 20f, 0f}).reshape(new long[]{1, 4, 3});
            Tensor labels = tensor(new long[][]{{1L, 1L, 1L, -100L}});
            double v = SftKernel.dftLoss(logits, labels, null, -100L).item_double();
            checkFinite("dft on a confident policy", v);
        }

        // --- The RNCE loss with large rewards ---
        {
            Tensor rewards = tensor(new float[][]{{50f, 40f, 30f}, {-50f, -40f, -30f}});
            double v = ContrastiveDivergenceKernel.rnceLoss(rewards, beta, 0L).item_double();
            checkFinite("rnce with extreme rewards", v);
        }

        // --- The MC Kernel weights must stay a valid distribution ---
        {
            Tensor rewards = tensor(new float[][]{{100f, 0f, -100f}, {-100f, 0f, 100f}});
            Tensor w = ContrastiveDivergenceKernel.mcKernelWeights(rewards, beta);
            float[] wv = T.toFloatArray(w);
            double rowSum0 = wv[0] + wv[1] + wv[2];
            double rowSum1 = wv[3] + wv[4] + wv[5];
            check("mcKernelWeights extreme row 0 sums to 1", 1.0, rowSum0);
            check("mcKernelWeights extreme row 1 sums to 1", 1.0, rowSum1);
            boolean nonNegative = true;
            for (float v : wv) if (v < 0 || Float.isNaN(v)) nonNegative = false;
            check("mcKernelWeights extreme are non-negative", true, nonNegative);
        }
    }

    // =====================================================================
    // 4. The data pipeline throughput
    // =====================================================================

    private static void pipelineThroughput() {
        System.out.println();
        System.out.println("── 4. preference data pipeline throughput ─────────────────");

        int n = 50_000;
        List<Map<String, Object>> rows = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("prompt", "question number " + i + " about machine learning");
            m.put("chosen", "the answer is " + i);
            m.put("rejected", "wrong");
            rows.add(m);
        }

        PreferenceDataPipeline pipeline = PreferenceDataPipeline.create();
        long t0 = System.nanoTime();
        PreferenceDataPipeline.Result result = pipeline.run(rows);
        long dt = System.nanoTime() - t0;

        double perSec = n / (dt / 1e9);
        System.out.printf(Locale.US, "  %d pairs in %.1f ms → %.0f pairs/s%n",
                n, dt / 1e6, perSec);
        System.out.println("  " + result.stats());

        check("pipeline accepted every valid pair", n, result.stats().acceptedPairs());
        checks++;
        if (perSec < 20_000) {
            failures++;
            System.out.printf(Locale.US,
                    "    *** FAIL: %.0f pairs/s is below the 20k pairs/s floor%n", perSec);
        }
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    /** A tensor of random log-probabilities in a realistic range. */
    private static Tensor randLogps(int n) {
        float[] a = new float[n];
        java.util.Random rng = new java.util.Random(1234);
        for (int i = 0; i < n; i++) {
            a[i] = -(float) (rng.nextDouble() * 20.0 + 1.0);
        }
        return tensor(a);
    }

    private static void checkFinite(String name, double v) {
        checks++;
        boolean ok = Double.isFinite(v);
        if (!ok) failures++;
        System.out.printf("  %-44s value=%14.8f %s%n", name, v, ok ? "OK" : "*** FAIL (not finite) ***");
    }

    private static void check(String name, double expected, double actual) {
        checks++;
        double diff = Math.abs(expected - actual);
        boolean ok = diff < 1e-4;
        if (!ok) failures++;
        System.out.printf("  %-44s expected=%12.8f actual=%12.8f diff=%.3e %s%n",
                name, expected, actual, diff, ok ? "OK" : "*** FAIL ***");
    }

    private static void check(String name, boolean expected, boolean actual) {
        checks++;
        boolean ok = expected == actual;
        if (!ok) failures++;
        System.out.printf("  %-44s expected=%-12s actual=%-12s %s%n",
                name, expected, actual, ok ? "OK" : "*** FAIL ***");
    }
}
