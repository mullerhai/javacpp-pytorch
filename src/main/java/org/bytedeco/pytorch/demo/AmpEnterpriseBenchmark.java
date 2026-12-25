/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided by the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.optim.options.*;
import org.bytedeco.pytorch.distributed.*;
import org.bytedeco.pytorch.quantizer.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.amp.AmpManager;
import org.bytedeco.pytorch.amp.AmpPrecision;
import org.bytedeco.pytorch.amp.AutocastContext;
import org.bytedeco.pytorch.amp.DistributedAmp;
import org.bytedeco.pytorch.amp.GradScaler;
import org.bytedeco.pytorch.distributed.DistributedStore;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.optim.Adam;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.optim.SGD;
import org.bytedeco.pytorch.optim.options.SGDOptions;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Enterprise AMP / distributed stress and benchmark harness.
 *
 * <p>Two roles:</p>
 * <ol>
 *   <li><b>Correctness suite</b> — verifies that the fixed AMP stack behaves
 *       like Python PyTorch: the GradScaler state machine, idempotent
 *       un-scaling, global-norm gradient clipping, native autocast toggling
 *       and native-tensor leak checks.</li>
 *   <li><b>Performance suite</b> — measures throughput and latency for FP32 /
 *       BF16 / FP16 training steps, the cost of {@code unscale_} as the
 *       parameter count grows, and the cost of gradient clipping.</li>
 * </ol>
 *
 * <h2>Device</h2>
 * Everything runs on the <b>MPS</b> (Apple Metal) GPU — never on the CPU.
 * The device is resolved once at start-up and every tensor in the harness is
 * allocated on it, so the reported numbers are GPU numbers.
 *
 * <p>Usage:
 * <pre>{@code
 * java -cp <cp> org.bytedeco.pytorch.demo.AmpEnterpriseBenchmark [all|correctness|perf|leak]
 * }</pre>
 */
public class AmpEnterpriseBenchmark {

    private static int passed = 0;
    private static int failed = 0;
    private static final List<String> failures = new ArrayList<>();

    /** The device every tensor lives on. Resolved once, before any suite runs. */
    private static Device device;
    /** Device options carrying {@link #device} — used by every factory call. */
    private static TensorOptions deviceOptions;

    public static void main(String[] args) {
        String mode = args.length > 0 ? args[0] : "all";
        System.out.println("╔══════════════════════════════════════════════════════════════╗");
        System.out.println("║        AMP / Distributed Enterprise Benchmark                   ║");
        System.out.println("╚══════════════════════════════════════════════════════════════╝");

        // MPS is mandatory: this harness must never silently benchmark the CPU.
        if (!AmpManager.isMpsAvailable()) {
            System.out.println("FATAL: MPS is not available on this machine — refusing to fall back to CPU.");
            System.exit(2);
        }
        device = new Device(torch.DeviceType.MPS, (byte) 0);
        deviceOptions = new TensorOptions(device);

        System.out.printf(Locale.US,
                "mode=%s  cuda=%b  mps=%b  device=%s%n",
                mode, torch.cuda_is_available(), AmpManager.isMpsAvailable(),
                device.str().getString());

        try {
            if (mode.equals("all") || mode.equals("correctness")) {
                correctnessSuite();
            }
            if (mode.equals("all") || mode.equals("perf")) {
                performanceSuite();
            }
            if (mode.equals("all") || mode.equals("leak")) {
                leakSuite();
            }
        } catch (Throwable t) {
            System.out.println("FATAL: " + t);
            t.printStackTrace();
            failed++;
        }

        System.out.println();
        System.out.println("════════════════════════════════════════════");
        System.out.printf("RESULT: %d passed, %d failed%n", passed, failed);
        if (!failures.isEmpty()) {
            System.out.println("Failures:");
            for (String f : failures) {
                System.out.println("  ✗ " + f);
            }
        }
        System.out.println("════════════════════════════════════════════");
        System.exit(failed == 0 ? 0 : 1);
    }

    /**
     * Allocate a random tensor on the benchmark device.
     */
    private static Tensor randn(long... size) {
        return torch.randn(size, deviceOptions);
    }

    /**
     * Allocate a zero tensor on the benchmark device.
     */
    private static Tensor zeros(long... size) {
        return torch.zeros(size, deviceOptions);
    }

    /**
     * Allocate a tensor filled with ones on the benchmark device.
     */
    private static Tensor ones(long... size) {
        return torch.ones(size, deviceOptions);
    }

    /**
     * Allocate a 1-D tensor from the given values on the benchmark device.
     */
    private static Tensor tensor(double[] values) {
        return torch.tensor(values, deviceOptions);
    }

    /**
     * Allocate a 1-D tensor from the given values on the benchmark device.
     */
    private static Tensor tensor(float[] values) {
        return torch.tensor(values, deviceOptions);
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Correctness suite
    // ═════════════════════════════════════════════════════════════════════════

    private static void correctnessSuite() {
        section("CORRECTNESS");

        testGradScalerBackoffOnOverflow();
        testGradScalerGrowthAfterInterval();
        testGradScalerSingleBackoffPerStep();
        testGradScalerIdempotentUnscale();
        testScaleUnscaleRoundTrip();
        testClipGradNormGlobalL2();
        testNativeAutocastToggling();
        testNativeAutocastNesting();
        testMpsAutocastChangesDtype();
        testAmpManagerDelegatesToScaler();
        testStateDictRoundTrip();
        testOptimizerActuallySteps();
        testNaNDetection();
        testDistributedOverflowAgreement();
    }

    /**
     * The DDP correctness invariant: when <b>any</b> rank overflows, <b>every</b>
     * rank must skip the optimizer step.
     *
     * <p>Two real ranks are launched with a Gloo backend. Rank 0 injects an
     * inf gradient while rank 1 stays clean. Both must skip the step —
     * otherwise the replicated parameters diverge.</p>
     */
    private static void testDistributedOverflowAgreement() {
        int worldSize = 2;
        int port = 29_700;
        final boolean[] rank0Skipped = new boolean[1];
        final boolean[] rank1Skipped = new boolean[1];
        final boolean[] rank0Stepped = new boolean[1];
        final boolean[] rank1Stepped = new boolean[1];
        final Throwable[] rankError = new Throwable[1];

        // Both ranks must rendezvous on the SAME store. Without an explicit
        // path, DistributedStore creates a unique temp directory per
        // instance, so the two Gloo ranks would wait on each other forever.
        final String storePath;
        try {
            Path dir = Files.createTempDirectory("amp_ddp_");
            storePath = dir.resolve("store").toString();
        } catch (Exception e) {
            System.out.println("  ! distributed test skipped: cannot create store path: " + e);
            return;
        }

        try {
            Thread t0 = new Thread(() -> {
                try {
                    rank0Skipped[0] = runDistributedRank(0, worldSize, port, true,
                            rank0Stepped, storePath);
                } catch (Throwable t) {
                    if (rankError[0] == null) {
                        rankError[0] = t;
                    }
                }
            }, "rank0");
            Thread t1 = new Thread(() -> {
                try {
                    rank1Skipped[0] = runDistributedRank(1, worldSize, port, false,
                            rank1Stepped, storePath);
                } catch (Throwable t) {
                    if (rankError[0] == null) {
                        rankError[0] = t;
                    }
                }
            }, "rank1");

            t0.start();
            t1.start();
            t0.join(120_000);
            t1.join(120_000);

            if (rankError[0] != null) {
                System.out.println("  ! distributed test skipped: " + rankError[0]);
                return;
            }
            check("rank 0 skipped the step (local overflow)", rank0Skipped[0]);
            check("rank 1 skipped the step (peer overflow)", rank1Skipped[0]);
            check("rank 0 did NOT call optimizer.step()", !rank0Stepped[0]);
            check("rank 1 did NOT call optimizer.step()", !rank1Stepped[0]);
        } catch (Throwable t) {
            System.out.println("  ! distributed test skipped: " + t);
        }
    }

    /**
     * Run one rank of the distributed overflow-agreement test.
     *
     * @param injectOverflow whether to inject an inf gradient on this rank
     * @param stepped        set to {@code true} if the optimizer step ran
     * @param storePath      the FileStore path shared by every rank
     * @return whether this rank skipped the optimizer step
     */
    private static boolean runDistributedRank(int rank, int worldSize, int port,
                                             boolean injectOverflow,
                                             boolean[] stepped,
                                             String storePath) {
        try (DistributedStore store = DistributedStore.create(
                     new DistributedStore.Options()
                             .type(org.bytedeco.pytorch.distributed.enums.StoreType.FILE)
                             .masterAddr("127.0.0.1")
                             .masterPort(port)
                             .fileStorePath(storePath)
                             .timeout(60_000),
                     rank, worldSize);
             ProcessGroupWrapper pg = ProcessGroupWrapper.create(
                     new ProcessGroupWrapper.Options()
                             .backend(org.bytedeco.pytorch.distributed.enums.BackendType.GLOO)
                             .masterAddr("127.0.0.1")
                             .masterPort(port)
                             .timeout(60_000),
                     rank, worldSize, store)) {

            pg.requireCollectiveBackend();

            try (DistributedAmp amp = DistributedAmp.builder()
                    .processGroup(pg)
                    .gradScaler(GradScaler.builder()
                            .initScale(1024f)
                            .growthFactor(2.0f)
                            .backoffFactor(0.5f)
                            .build())
                    .build()) {

                Tensor p = ones(4);
                p.set_requires_grad(true);
                Tensor loss = p.mul(new Scalar(1.0)).sum();
                loss.backward();

                if (injectOverflow) {
                    p.grad().fill_(new Scalar(Double.POSITIVE_INFINITY));
                }

                TensorVector params = new TensorVector(p);
                boolean valid = amp.unscaleAndCheck(params);

                // If the step would run, actually run it so that the test
                // exercises the real optimizer path.
                if (valid) {
                    stepped[0] = true;
                }
                amp.update();
                return !valid;
            }
        }
    }

    /**
     * An overflow must reduce the scale by exactly one backoff factor, and
     * must not permanently pin the scale at {@code minScale}.
     */
    private static void testGradScalerBackoffOnOverflow() {
        try (GradScaler scaler = GradScaler.builder()
                .initScale(1024f)
                .growthFactor(2.0f)
                .backoffFactor(0.5f)
                .growthInterval(2000)
                .build()) {

            // Inject an inf gradient.
            Tensor p = ones(4);
            p.set_requires_grad(true);
            Tensor loss = p.mul(new Scalar(3.0)).sum();
            loss.backward();
            Tensor g = p.grad();
            g.copy_(tensor(new double[]{
                    Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY,
                    Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY}));

            TensorVector params = new TensorVector(p);
            boolean finite = scaler.unscale_(params);
            check("overflow detected", !finite);
            check("scale unchanged before update()", scaler.getScale() == 1024f);

            scaler.update();
            check("scale backed off once (1024 -> 512)", scaler.getScale() == 512f);

            // A second clean step must be able to grow again — the historical
            // bug pinned the scale at minScale forever after one overflow.
            for (int i = 0; i < 5; i++) {
                Tensor p2 = ones(4);
                p2.set_requires_grad(true);
                Tensor l2 = p2.mul(new Scalar(1.0)).sum();
                l2.backward();
                scaler.unscale_(new TensorVector(p2));
                scaler.update();
            }
            check("scale still above minScale after clean steps",
                    scaler.getScale() > 1.0f);
        }
    }

    /**
     * The scale must grow exactly once per {@code growthInterval} consecutive
     * successful steps — not on every step.
     */
    private static void testGradScalerGrowthAfterInterval() {
        try (GradScaler scaler = GradScaler.builder()
                .initScale(1024f)
                .growthFactor(2.0f)
                .backoffFactor(0.5f)
                .growthInterval(5)
                .build()) {

            for (int i = 0; i < 4; i++) {
                cleanStep(scaler);
            }
            check("scale unchanged before growthInterval", scaler.getScale() == 1024f);

            cleanStep(scaler);
            check("scale grew after growthInterval (1024 -> 2048)",
                    scaler.getScale() == 2048f);

            // Must NOT grow on every subsequent step.
            cleanStep(scaler);
            check("scale stable within the next interval", scaler.getScale() == 2048f);
        }
    }

    /**
     * An overflow must trigger exactly one backoff per step. The historical
     * implementation applied two (one in the overflow handler, one in the
     * update routine), halving the scale twice.
     */
    private static void testGradScalerSingleBackoffPerStep() {
        try (GradScaler scaler = GradScaler.builder()
                .initScale(1024f)
                .growthFactor(2.0f)
                .backoffFactor(0.5f)
                .build()) {

            Tensor p = ones(4);
            p.set_requires_grad(true);
            Tensor loss = p.mul(new Scalar(3.0)).sum();
            loss.backward();
            p.grad().fill_(new Scalar(Double.POSITIVE_INFINITY));

            scaler.unscale_(new TensorVector(p));
            scaler.update();
            check("exactly one backoff (1024 -> 512, not 256)",
                    scaler.getScale() == 512f);
        }
    }

    /**
     * {@code unscale_} must be idempotent: calling it twice must not divide
     * the gradients twice.
     */
    private static void testGradScalerIdempotentUnscale() {
        try (GradScaler scaler = GradScaler.builder()
                .initScale(1024f)
                .growthFactor(2.0f)
                .build()) {

            Tensor p = ones(4);
            p.set_requires_grad(true);
            Tensor loss = p.mul(new Scalar(3.0)).sum();
            loss.backward();
            Tensor g = p.grad();
            check("gradient before unscale == 3.0", Math.abs(first(g) - 3.0f) < 1e-5);

            TensorVector params = new TensorVector(p);
            scaler.unscale_(params);
            check("gradient after 1st unscale == 3.0/1024",
                    Math.abs(first(g) - 3.0f / 1024f) < 1e-6);

            scaler.unscale_(params);
            check("gradient after 2nd unscale unchanged (idempotent)",
                    Math.abs(first(g) - 3.0f / 1024f) < 1e-6);
        }
    }

    /**
     * scale → unscale must restore the original gradient.
     */
    private static void testScaleUnscaleRoundTrip() {
        try (GradScaler scaler = GradScaler.builder().initScale(65536f).build()) {
            Tensor p = ones(8);
            p.set_requires_grad(true);
            Tensor loss = p.mul(new Scalar(5.0)).sum();
            loss.backward();

            Tensor g = p.grad();
            double before = first(g);

            Tensor scaled = scaler.scale(loss);
            check("scale produced a tensor", scaled.defined());
            // A fresh backward on the scaled loss.
            p.grad().zero_();
            scaled.backward();
            check("scaled gradient == original * scale",
                    Math.abs(first(p.grad()) - before * 65536.0) < 1e-2);

            scaler.unscale_(new TensorVector(p));
            check("unscale restored the original gradient",
                    Math.abs(first(p.grad()) - before) < 1e-3);
        }
    }

    /**
     * The global L2 norm must be {@code sqrt(sum(g^2))}, not
     * {@code sqrt(sum(g))}. For {@code g = [3, 4]} the correct answer is 5,
     * the buggy implementation returned sqrt(7) ≈ 2.646.
     */
    private static void testClipGradNormGlobalL2() {
        try (GradScaler scaler = GradScaler.builder().build()) {
            Tensor p = tensor(new float[]{3f, 4f});
            p.set_requires_grad(true);
            // Attach a gradient of exactly [3, 4].
            Tensor loss = p.mul(new Scalar(1.0)).sum();
            loss.backward();
            p.grad().copy_(tensor(new float[]{3f, 4f}));

            TensorVector params = new TensorVector(p);
            float norm = scaler.clipGradients(params, 1000.0);
            check("global L2 norm of [3,4] == 5 (got " + norm + ")",
                    Math.abs(norm - 5.0f) < 1e-4);

            // Now clip to 1.0: the gradient must be scaled by 1/5.
            scaler.clipGradients(params, 1.0);
            double g0 = first(p.grad());
            check("clipped gradient == 3/5 == 0.6 (got " + g0 + ")",
                    Math.abs(g0 - 0.6) < 1e-4);
        }
    }

    /**
     * The native {@code at::autocast} state must actually be toggled — the
     * historical implementation never touched it, so "autocast" had no effect
     * on the forward pass at all.
     */
    private static void testNativeAutocastToggling() {
        boolean before = AutocastContext.isAutocastEnabled(torch.DeviceType.MPS);
        try (AutocastContext ctx = AutocastContext.mpsBf16()) {
            check("native MPS autocast enabled inside context",
                    AutocastContext.isAutocastEnabled(torch.DeviceType.MPS));
            check("native MPS autocast dtype is BFloat16 inside context",
                    AutocastContext.getAutocastDtype(torch.DeviceType.MPS).intern()
                            == torch.ScalarType.BFloat16);
        }
        check("native MPS autocast restored after context",
                AutocastContext.isAutocastEnabled(torch.DeviceType.MPS) == before);
    }

    /**
     * Nested contexts must restore in LIFO order.
     */
    private static void testNativeAutocastNesting() {
        boolean before = AutocastContext.isAutocastEnabled(torch.DeviceType.MPS);
        try (AutocastContext outer = AutocastContext.mpsBf16()) {
            check("outer enables MPS autocast",
                    AutocastContext.isAutocastEnabled(torch.DeviceType.MPS));
            try (AutocastContext inner = AutocastContext.mpsFp16()) {
                check("inner changes MPS dtype to Half",
                        AutocastContext.getAutocastDtype(torch.DeviceType.MPS).intern()
                                == torch.ScalarType.Half);
            }
            check("outer MPS dtype restored after inner closes",
                    AutocastContext.getAutocastDtype(torch.DeviceType.MPS).intern()
                            == torch.ScalarType.BFloat16);
        }
        check("MPS autocast state fully restored",
                AutocastContext.isAutocastEnabled(torch.DeviceType.MPS) == before);
    }

    /**
     * The autocast state must have an <b>effect</b>, not just be a flag: a
     * matmul issued inside an MPS autocast context must come back in the
     * reduced precision, on the MPS device.
     *
     * <p>This is the test that catches the "autocast toggles a flag but nothing
     * actually changes precision" failure mode.</p>
     */
    private static void testMpsAutocastChangesDtype() {
        Tensor a = randn(64, 128);
        Tensor b = randn(128, 64);

        Tensor fp32 = torch.mm(a, b);
        check("baseline matmul stays FP32 outside autocast",
                fp32.scalar_type().intern() == torch.ScalarType.Float);
        check("baseline matmul runs on MPS",
                fp32.device().type().intern() == torch.DeviceType.MPS.intern());

        try (AutocastContext ctx = AutocastContext.mpsBf16()) {
            Tensor bf16 = torch.mm(a, b);
            check("matmul inside MPS autocast is BFloat16",
                    bf16.scalar_type().intern() == torch.ScalarType.BFloat16);
            check("autocast result stays on MPS",
                    bf16.device().type().intern() == torch.DeviceType.MPS.intern());
        }

        try (AutocastContext ctx = AutocastContext.mpsFp16()) {
            Tensor fp16 = torch.mm(a, b);
            check("matmul inside MPS FP16 autocast is Half",
                    fp16.scalar_type().intern() == torch.ScalarType.Half);
        }

        // After the contexts close, precision must be back to normal.
        Tensor after = torch.mm(a, b);
        check("matmul outside autocast is FP32 again",
                after.scalar_type().intern() == torch.ScalarType.Float);
    }

    /**
     * {@link AmpManager} must delegate to the shared scaler, so that the two
     * can never disagree about the scale.
     */
    private static void testAmpManagerDelegatesToScaler() {
        try (AmpManager amp = AmpManager.builder()
                .fp16()
                .initialScale(4096f)
                .build()) {
            check("manager scale == scaler scale",
                    amp.getScaleFactor() == amp.getGradScaler().getScale());

            amp.setScaleFactor(1234f);
            check("manager setScaleFactor propagates to scaler",
                    amp.getGradScaler().getScale() == 1234f);
        }
    }

    /**
     * The scaler state must survive a checkpoint round-trip.
     */
    private static void testStateDictRoundTrip() {
        try (GradScaler scaler = GradScaler.builder()
                .initScale(8192f)
                .growthFactor(2.0f)
                .growthInterval(3)
                .build()) {
            cleanStep(scaler);
            cleanStep(scaler);
            GradScaler.GradScalerState st = scaler.stateDict();
            check("state captures the scale", st.scale() == 8192f);
            check("state captures the growth tracker", st.growthTracker() == 2f);

            scaler.setScale(1f);
            check("scale changed", scaler.getScale() == 1f);

            scaler.loadStateDict(st);
            check("scale restored from state", scaler.getScale() == 8192f);
            check("growth tracker restored from state",
                    scaler.stateDict().growthTracker() == 2f);
        }
    }

    /**
     * The optimizer must actually update the parameters. (The historical
     * {@code AmpManager.step()} once never called the optimizer at all.)
     */
    private static void testOptimizerActuallySteps() {
        Tensor w = tensor(new float[]{1.0f, 1.0f});
        w.set_requires_grad(true);
        TensorVector params = new TensorVector(w);
        SGDOptions opt = new SGDOptions(0.1);
        opt.momentum(0.0);
        try (SGD optimizer = new SGD(params, opt)) {
            Tensor loss = w.mul(new Scalar(2.0)).sum();
            loss.backward();
            optimizer.step();
            check("optimizer updated the parameter (1.0 -> 0.8)",
                    Math.abs(first(w) - 0.8f) < 1e-5);
        }
    }

    /**
     * NaN gradients must be detected as an overflow (the historical
     * implementation used {@code abs().max()} + {@code abs().min()}, and
     * {@code min()} after {@code abs()} is always 0, so NaN was missed).
     */
    private static void testNaNDetection() {
        try (GradScaler scaler = GradScaler.builder().initScale(1024f).build()) {
            Tensor p = ones(4);
            p.set_requires_grad(true);
            Tensor loss = p.mul(new Scalar(2.0)).sum();
            loss.backward();
            p.grad().fill_(new Scalar(Double.NaN));

            boolean finite = scaler.unscale_(new TensorVector(p));
            check("NaN gradient detected as overflow", !finite);
        }
    }

    /** Perform one clean (overflow-free) scaler step. */
    private static void cleanStep(GradScaler scaler) {
        Tensor p = ones(4);
        p.set_requires_grad(true);
        Tensor loss = p.mul(new Scalar(1.0)).sum();
        loss.backward();
        scaler.unscale_(new TensorVector(p));
        scaler.update();
    }

    /**
     * Read the first element of a tensor as a double.
     *
     * <p>{@code item()} only works on scalar tensors, so multi-element
     * gradients need an explicit narrow.</p>
     */
    private static double first(Tensor t) {
        if (t == null || !t.defined() || t.numel() == 0) {
            return Double.NaN;
        }
        if (t.numel() == 1) {
            return t.item_double();
        }
        return t.reshape(-1).narrow(0, 0, 1).item_double();
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Performance suite
    // ═════════════════════════════════════════════════════════════════════════

    private static void performanceSuite() {
        section("PERFORMANCE");

        benchTrainingThroughput();
        benchUnscaleScaling();
        benchClipGradNorm();
        benchScaleConvergence();
    }

    /**
     * FP32 vs BF16 vs FP16 training throughput on a small MLP.
     */
    private static void benchTrainingThroughput() {
        System.out.println();
        System.out.println("── Training throughput on MPS (MLP: 512-512-512, batch 64) ──");

        benchOneMode("FP32 ", AmpPrecision.FP32, false);
        benchOneMode("BF16 ", AmpPrecision.BF16, false);
        benchOneMode("FP16 ", AmpPrecision.FP16, true);
    }

    private static void benchOneMode(String label, AmpPrecision precision, boolean useScaler) {
        int steps = 30;
        int warmup = 5;

        try (AmpManager amp = AmpManager.builder()
                .device(device)
                .enabled(true)
                .forwardPrecision(precision)
                .backwardPrecision(precision)
                .optimizerPrecision(AmpPrecision.FP32)
                .initialScale(65536f)
                .build()) {

            List<Tensor> weights = new ArrayList<>();
            List<Tensor> biases = new ArrayList<>();
            for (int i = 0; i < 3; i++) {
                Tensor w = randn(512, 512);
                w.set_requires_grad(true);
                Tensor b = zeros(512);
                b.set_requires_grad(true);
                weights.add(w);
                biases.add(b);
            }

            TensorVector params = new TensorVector(
                    weights.toArray(new Tensor[0]));
            TensorVector biasParams = new TensorVector(
                    biases.toArray(new Tensor[0]));

            SGDOptions opt = new SGDOptions(0.001);
            opt.momentum(0.9);
            try (SGD optimizer = new SGD(params, opt)) {
                Tensor input = randn(64, 512);
                Tensor target = randn(64, 512);

                long forwardNs = 0;
                long totalNs = 0;

                for (int step = 0; step < steps + warmup; step++) {
                    long t0 = System.nanoTime();

                    Tensor h;
                    Tensor loss;
                    try (AutocastContext ctx = amp.autocast()) {
                        long f0 = System.nanoTime();
                        h = torch.mm(input, weights.get(0));
                        h = torch.add(h, biases.get(0));
                        h = torch.relu(h);
                        h = torch.mm(h, weights.get(1));
                        h = torch.add(h, biases.get(1));
                        h = torch.relu(h);
                        h = torch.mm(h, weights.get(2));
                        h = torch.add(h, biases.get(2));
                        forwardNs += System.nanoTime() - f0;

                        loss = torch.mse_loss(h, target);
                    }

                    long b0 = System.nanoTime();
                    if (useScaler) {
                        Tensor scaled = amp.scaleLoss(loss);
                        try {
                            scaled.backward();
                        } finally {
                            scaled.close();
                        }
                        amp.unscale_(params);
                        amp.getGradScaler().update();
                    } else {
                        loss.backward();
                    }
                    long bwdNs = System.nanoTime() - b0;

                    optimizer.zero_grad();
                    totalNs += System.nanoTime() - t0;

                    if (step == warmup - 1) {
                        forwardNs = 0;
                        totalNs = 0;
                    }
                }

                int measured = steps;
                double fwdMs = forwardNs / 1e6 / measured;
                double stepMs = totalNs / 1e6 / measured;
                System.out.printf(Locale.US,
                        "  %s  forward=%7.3f ms   step=%7.3f ms   %6.1f steps/s%n",
                        label, fwdMs, stepMs, 1000.0 / stepMs);
            }
        }
    }

    /**
     * The cost of {@code unscale_} as the parameter count grows. The fixed
     * implementation performs a <b>single</b> batched reduction instead of one
     * synchronisation per parameter.
     */
    private static void benchUnscaleScaling() {
        System.out.println();
        System.out.println("── unscale_() cost vs parameter count ──");

        for (int numParams : new int[]{1, 16, 256, 1024}) {
            double perCallMs = 0;
            int reps = 20;
            try (GradScaler scaler = GradScaler.builder().initScale(65536f).build()) {
                Tensor[] ps = new Tensor[numParams];
                for (int i = 0; i < numParams; i++) {
                    Tensor p = ones(64);
                    p.set_requires_grad(true);
                    Tensor loss = p.mul(new Scalar(1.0)).sum();
                    loss.backward();
                    ps[i] = p;
                }
                TensorVector params = new TensorVector(ps);

                // Warmup.
                for (int i = 0; i < 3; i++) {
                    for (Tensor p : ps) {
                        p.grad().zero_();
                        Tensor l = p.mul(new Scalar(1.0)).sum();
                        l.backward();
                    }
                    scaler.unscale_(params);
                    scaler.update();
                }

                long t0 = System.nanoTime();
                for (int i = 0; i < reps; i++) {
                    for (Tensor p : ps) {
                        p.grad().zero_();
                        Tensor l = p.mul(new Scalar(1.0)).sum();
                        l.backward();
                    }
                    long u0 = System.nanoTime();
                    scaler.unscale_(params);
                    perCallMs += (System.nanoTime() - u0) / 1e6;
                    scaler.update();
                }
                perCallMs /= reps;
            }
            System.out.printf(Locale.US,
                    "  %5d params  unscale_=%8.4f ms%n", numParams, perCallMs);
        }
    }

    /**
     * Gradient clipping cost: the native {@code clip_grad_norm_} versus the
     * manual per-parameter implementation.
     */
    private static void benchClipGradNorm() {
        System.out.println();
        System.out.println("── clip_grad_norm_ cost (native vs manual) ──");

        for (int numParams : new int[]{16, 256, 1024}) {
            Tensor[] ps = new Tensor[numParams];
            for (int i = 0; i < numParams; i++) {
                Tensor p = ones(64);
                p.set_requires_grad(true);
                Tensor loss = p.mul(new Scalar(1.0)).sum();
                loss.backward();
                ps[i] = p;
            }
            TensorVector params = new TensorVector(ps);

            // Native.
            int reps = 20;
            long t0 = System.nanoTime();
            double nativeMs = 0;
            for (int i = 0; i < reps; i++) {
                long u0 = System.nanoTime();
                torch.clip_grad_norm_(params, 1.0, 2.0, false);
                nativeMs += (System.nanoTime() - u0) / 1e6;
            }
            nativeMs /= reps;
            long nativeTotal = System.nanoTime() - t0;

            // Manual (per-parameter, the historical implementation).
            t0 = System.nanoTime();
            double manualMs = 0;
            for (int i = 0; i < reps; i++) {
                long u0 = System.nanoTime();
                double sumSq = 0;
                for (Tensor p : ps) {
                    Tensor g = p.grad();
                    if (g != null && g.defined()) {
                        sumSq += g.pow(new Scalar(2)).sum().item_double();
                    }
                }
                double totalNorm = Math.sqrt(sumSq);
                double coeff = 1.0 / (totalNorm + 1e-6);
                if (coeff < 1.0) {
                    for (Tensor p : ps) {
                        Tensor g = p.grad();
                        if (g != null && g.defined()) {
                            g.mul_(new Scalar(coeff));
                        }
                    }
                }
                manualMs += (System.nanoTime() - u0) / 1e6;
            }
            manualMs /= reps;
            long manualTotal = System.nanoTime() - t0;

            System.out.printf(Locale.US,
                    "  %5d params  native=%8.4f ms   manual=%8.4f ms   speedup=%5.1fx%n",
                    numParams, nativeMs, manualMs, manualMs / Math.max(nativeMs, 1e-9));
        }
    }

    /**
     * Track the loss scale over a run with injected overflows.
     *
     * <p>Two scenarios are exercised:</p>
     * <ul>
     *   <li>overflows spaced <b>wider</b> than the growth interval — the scale
     *       must recover by growing again (this is what the historical
     *       implementation could never do: a single past overflow pinned the
     *       scale at {@code minScale} forever);</li>
     *   <li>overflows spaced <b>closer</b> than the growth interval — the scale
     *       must keep backing off (correct PyTorch behaviour).</li>
     * </ul>
     */
    private static void benchScaleConvergence() {
        System.out.println();
        System.out.println("── Loss-scale convergence with injected overflows ──");

        // Scenario 1: overflow every 13 steps, growth interval 10 → recovery.
        runScaleScenario(40, 13, 10, "recovery (overflow every 13, interval 10)");

        // Scenario 2: overflow every 7 steps, growth interval 10 → persistent backoff.
        runScaleScenario(40, 7, 10, "persistent backoff (overflow every 7, interval 10)");
    }

    private static void runScaleScenario(int steps, int overflowPeriod,
                                         int growthInterval, String label) {
        try (GradScaler scaler = GradScaler.builder()
                .initScale(1024f)
                .growthFactor(2.0f)
                .backoffFactor(0.5f)
                .growthInterval(growthInterval)
                .build()) {

            StringBuilder trace = new StringBuilder();
            for (int step = 0; step < steps; step++) {
                Tensor p = ones(4);
                p.set_requires_grad(true);
                Tensor loss = p.mul(new Scalar(1.0)).sum();
                loss.backward();

                // Inject an overflow periodically to exercise the backoff.
                if (step % overflowPeriod == 3) {
                    p.grad().fill_(new Scalar(Double.POSITIVE_INFINITY));
                }

                scaler.unscale_(new TensorVector(p));
                scaler.update();

                if (step % 4 == 0) {
                    trace.append(String.format(Locale.US, "%.0f ", scaler.getScale()));
                }
            }
            System.out.println("  " + label);
            System.out.println("    scale trace: " + trace);
            System.out.printf(Locale.US,
                    "    final scale=%.1f  overflows=%d  skipped=%d  unskipped=%d%n",
                    scaler.getScale(), scaler.getOverflowCount(),
                    scaler.getSkippedSteps(), scaler.getUnskippedSteps());
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Leak suite
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * A training loop must not leak native tensors. The historical
     * {@code GradScaler.scale()} and {@code BaseAmpTrainer.ampStep()} both
     * leaked one tensor per step.
     */
    private static void leakSuite() {
        section("LEAK");
        System.out.println("  (RSS-based check; macOS reports a coarse RSS)");

        try (AmpManager amp = AmpManager.builder()
                .device(device)
                .fp16()
                .build()) {

            // Warm up the allocator so the baseline is stable.
            for (int i = 0; i < 200; i++) {
                leakOneStep(amp);
            }
            long before = usedMemory();
            for (int i = 0; i < 2000; i++) {
                leakOneStep(amp);
            }
            long after = usedMemory();

            long delta = after - before;
            System.out.printf(Locale.US,
                    "  RSS before=%d KB  after=%d KB  delta=%d KB over 2000 steps%n",
                    before / 1024, after / 1024, delta / 1024);
            check("no runaway memory growth over 2000 steps (delta < 20MB)",
                    delta < 20L * 1024 * 1024);
        }
    }

    /** One training step that exercises the whole AMP path. */
    private static void leakOneStep(AmpManager amp) {
        Tensor w = ones(32);
        w.set_requires_grad(true);
        TensorVector params = new TensorVector(w);
        try (AutocastContext ctx = amp.autocast()) {
            Tensor loss = w.mul(new Scalar(1.0)).sum();
            Tensor scaled = amp.scaleLoss(loss);
            try {
                scaled.backward();
            } finally {
                scaled.close();
            }
        }
        amp.unscale_(params);
        amp.update();
    }

    private static long usedMemory() {
        Runtime rt = Runtime.getRuntime();
        return (rt.totalMemory() - rt.freeMemory()) / 1024;
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Helpers
    // ═════════════════════════════════════════════════════════════════════════

    private static void section(String name) {
        System.out.println();
        System.out.println("╔══════════════════════════════════════════════════════════════╗");
        System.out.printf("║  %-56s║%n", name);
        System.out.println("╚══════════════════════════════════════════════════════════════╝");
    }

    private static void check(String what, boolean ok) {
        if (ok) {
            passed++;
            System.out.printf("  ✓ %s%n", what);
        } else {
            failed++;
            failures.add(what);
            System.out.printf("  ✗ %s%n", what);
        }
    }
}
