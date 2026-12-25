/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.factory;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.peft.IA3Config;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.LoHaConfig;
import org.bytedeco.pytorch.llm.peft.LoKrConfig;
import org.bytedeco.pytorch.llm.peft.OFTConfig;
import org.bytedeco.pytorch.llm.peft.PeftConfig;
import org.bytedeco.pytorch.llm.peft.PeftType;
import org.bytedeco.pytorch.llm.peft.PeftWarning;
import org.bytedeco.pytorch.llm.peft.VeraConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The <b>M8 stress test</b>: the acceptance matrix of the plan document
 * (§14.2), executed end to end.
 *
 * <h2>What it covers</h2>
 * <ol>
 *   <li><b>AC-2</b> — every implemented family injects a non-empty set of
 *       tuner layers and a non-zero number of trainable parameters, for
 *       <b>every</b> batch size in the sweep.</li>
 *   <li><b>AC-8</b> — the batch sweep {1, 2, 4, 8, 16, 32, 64} completes
 *       without an out-of-memory error, without a device mismatch, and the
 *       trainable-parameter count is <b>independent of the batch size</b>
 *       (a count that grows with the batch would mean the adapter is
 *       accidentally batch-dependent).</li>
 *   <li><b>Alias families</b> — the 27 LoRA-family aliases must now inject
 *       real parameters. Before the factory was wired into the production
 *       path, they produced a model with zero adapter parameters.</li>
 *   <li><b>AC-3</b> — a merge followed by an unmerge restores the base
 *       weight, for every family.</li>
 * </ol>
 */
public final class PeftStressTest {

    private static int failures = 0;
    private static int checks = 0;

    /** The batch sizes of the sweep (CONSTRAINTS.md P6 requires a batch sweep). */
    private static final int[] BATCHES = {1, 2, 4, 8, 16, 32, 64};

    public static void main(String[] args) {
        PeftWarning.clear();
        sweepTheDistinctFamilies();
        sweepTheAliasFamilies();
        mergeRoundTrip();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("PEFT STRESS = FAILED");
            System.exit(1);
        }
        System.out.println("PEFT STRESS = OK");
    }

    // =====================================================================
    // the batch sweep over the distinct families
    // =====================================================================

    /**
     * Every distinct family, at every batch size.
     *
     * <p>The trainable-parameter count must be the same at every batch size —
     * that is the property that proves the adapter is a genuine weight
     * adapter and not something whose size depends on the input.</p>
     */
    private static void sweepTheDistinctFamilies() {
        System.out.println("=== the batch sweep over the distinct families ===");
        for (Family f : distinctFamilies()) {
            System.out.println("--- " + f.name + " ---");
            long referenceTrainable = -1;
            for (int batch : BATCHES) {
                Sweep s = sweepOne(f, batch);
                if (s.failed) {
                    failures++;
                    System.out.println("  FAIL: " + f.name + " @ batch=" + batch
                            + " — " + s.message);
                    continue;
                }
                checks++;
                if (referenceTrainable < 0) {
                    referenceTrainable = s.trainable;
                } else if (s.trainable != referenceTrainable) {
                    failures++;
                    checks++;
                    System.out.println("  FAIL: " + f.name + " @ batch=" + batch
                            + " — the trainable count changed with the batch size ("
                            + referenceTrainable + " → " + s.trainable + ")");
                }
                System.out.printf("  %-6s batch=%-3d layers=%-2d trainable=%-6d out=%.4f%n",
                        f.name, batch, s.layers, s.trainable, s.outNorm);
            }
        }
    }

    /**
     * Every alias family must inject real parameters.
     *
     * <p>This is the regression test for the bug the factory fixed: the
     * aliases used to fall through the production dispatch and produce a
     * model with <b>zero</b> adapter parameters.</p>
     */
    private static void sweepTheAliasFamilies() {
        System.out.println("=== the alias families inject real parameters ===");
        List<PeftType> aliases = AdapterRegistry.aliasFamilies();
        int broken = 0;
        for (PeftType t : aliases) {
            // ★ The alias's OWN type must be passed to the factory — that is
            //   the whole point of the check. Passing the effective family
            //   would exercise the LoRA path and prove nothing about the
            //   alias dispatch.
            PeftType effective = AdapterRegistry.effectiveFamily(t);
            PeftConfig cfg = configFor(effective);
            Sweep s = sweepOne(new Family(t.name(), t, cfg), 4);
            if (s.failed || s.trainable <= 0) {
                broken++;
                failures++;
                checks++;
                System.out.println("  FAIL: the alias " + t + " produced "
                        + (s.failed ? s.message : ("zero trainable parameters")));
            } else {
                checks++;
            }
            // The alias must also have recorded a warning naming the real
            // family — that is what makes the degradation visible.
            boolean warned = false;
            for (PeftWarning w : PeftWarning.recorded()) {
                if (w.getMessage() != null && w.getMessage().contains(t.name())) {
                    warned = true;
                    break;
                }
            }
            if (!warned) {
                failures++;
                checks++;
                System.out.println("  FAIL: the alias " + t + " did not record a warning");
            }
        }
        System.out.printf("    (%d alias families exercised)%n", aliases.size());
        check("every alias family injects parameters and warns", 0, broken);
        PeftWarning.clear();
    }

    /**
     * AC-3: a merge followed by an unmerge restores the base weight, for
     * every family.
     *
     * <p><b>The check must be element-wise, not norm-based.</b> The additive
     * families (LoRA, LoHa, …) merge by {@code W ← W + ΔW}, so the norm
     * changes. OFT and BOFT merge by a <b>rotation</b>, {@code W ← W·Rᵀ},
     * and a rotation preserves the Frobenius norm exactly — a norm-based
     * "the merge changed something" assertion would therefore report a
     * false failure for OFT while the merge was perfectly correct.</p>
     */
    private static void mergeRoundTrip() {
        System.out.println("=== the merge / unmerge round trip ===");
        for (Family f : distinctFamilies()) {
            LinearImpl q = new LinearImpl(new LinearOptions(8, 8).bias(false));
            ToyModel model = new ToyModel(q, new LinearImpl(new LinearOptions(8, 8).bias(false)));
            AdapterFactory.Result r;
            try {
                r = AdapterFactory.create(model, f.type, f.config, "default");
            } catch (RuntimeException e) {
                failures++;
                checks++;
                System.out.println("  FAIL: " + f.name + " could not be created: " + e);
                continue;
            }
            // Perturb so the merge is not a no-op.
            perturbAll(r.tuner.tunerLayers());

            Tensor before = q.weight().clone();
            for (org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer l
                    : r.tuner.tunerLayers().values()) {
                l.merge("default", true);
            }
            Tensor merged = q.weight().clone();
            for (org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer l
                    : r.tuner.tunerLayers().values()) {
                l.unmerge("default");
            }
            Tensor after = q.weight().clone();

            // The merge must have changed the weight element-wise.
            double mergeDelta = maxAbsDiff(merged, before);
            checks++;
            if (!(mergeDelta > 1e-8)) {
                failures++;
                System.out.println("  FAIL: " + f.name
                        + " — the merge did not change the weight (maxDiff="
                        + mergeDelta + ")");
            }
            // The unmerge must have restored it.
            double rel = maxAbsDiff(after, before) / Math.max(1e-9, norm(before));
            check(f.name + ": the unmerge restores the weight", 0.0, rel, 1e-4);
        }
    }

    // =====================================================================
    // the sweep machinery
    // =====================================================================

    /** The outcome of one sweep point. */
    private static final class Sweep {
        int layers;
        long trainable;
        double outNorm;
        boolean failed;
        String message;
    }

    /** One adapter family under test. */
    private static final class Family {
        final String name;
        final PeftType type;
        final PeftConfig config;
        Family(String name, PeftType type, PeftConfig config) {
            this.name = name;
            this.type = type;
            this.config = config;
        }
    }

    private static List<Family> distinctFamilies() {
        java.util.List<Family> out = new java.util.ArrayList<>();
        out.add(new Family("LoRA", PeftType.LORA, LoraConfig.builder()
                .r(4).alpha(8.0).targetModules(new String[]{"q_proj"}).build()));
        out.add(new Family("QLoRA", PeftType.QLORA, LoraConfig.builder()
                .r(4).alpha(8.0).targetModules(new String[]{"q_proj"}).build()));
        out.add(new Family("AdaLoRA", PeftType.ADALORA, LoraConfig.builder()
                .r(4).alpha(8.0).targetModules(new String[]{"q_proj"}).build()));
        out.add(new Family("IA3", PeftType.IA3, IA3Config.builder()
                .targetModules(new String[]{"q_proj"})
                .feedforwardModules(new String[]{"down_proj"}).build()));
        out.add(new Family("LoHa", PeftType.LOHA, LoHaConfig.builder()
                .r(4).alpha(8.0).targetModules(new String[]{"q_proj"}).build()));
        out.add(new Family("LoKr", PeftType.LOKR, LoKrConfig.builder()
                .r(4).alpha(8.0).targetModules(new String[]{"q_proj"}).build()));
        out.add(new Family("OFT", PeftType.OFT, OFTConfig.builder()
                .rank(2).blockSize(4).targetModules(new String[]{"q_proj"}).build()));
        out.add(new Family("BOFT", PeftType.BOFT, OFTConfig.builder()
                .rank(2).blockSize(4).targetModules(new String[]{"q_proj"}).build()));
        out.add(new Family("VeRA", PeftType.VERA, VeraConfig.builder()
                .r(8).alpha(8.0).targetModules(new String[]{"q_proj"}).build()));
        return out;
    }

    /** The config for a family, by its effective type. */
    private static Family familyFor(PeftType effective) {
        for (Family f : distinctFamilies()) {
            if (f.type == effective) return f;
        }
        return new Family(effective.name(), effective, LoraConfig.builder()
                .r(4).alpha(8.0).targetModules(new String[]{"q_proj"}).build());
    }

    /** The config class matching a family's effective type. */
    private static PeftConfig configFor(PeftType effective) {
        switch (effective) {
            case IA3:
                return IA3Config.builder()
                        .targetModules(new String[]{"q_proj"})
                        .feedforwardModules(new String[]{"down_proj"}).build();
            case LOHA:
                return LoHaConfig.builder()
                        .r(4).alpha(8.0).targetModules(new String[]{"q_proj"}).build();
            case LOKR:
                return LoKrConfig.builder()
                        .r(4).alpha(8.0).targetModules(new String[]{"q_proj"}).build();
            case OFT:
            case BOFT:
                return OFTConfig.builder()
                        .rank(2).blockSize(4).targetModules(new String[]{"q_proj"}).build();
            case VERA:
                return VeraConfig.builder()
                        .r(8).alpha(8.0).targetModules(new String[]{"q_proj"}).build();
            default:
                return LoraConfig.builder()
                        .r(4).alpha(8.0).targetModules(new String[]{"q_proj"}).build();
        }
    }

    /**
     * Runs one family at one batch size.
     *
     * <p>The failure is captured rather than thrown, so that one bad family
     * does not abort the whole sweep — the report must show <i>every</i>
     * failure, not just the first.</p>
     */
    private static Sweep sweepOne(Family f, int batch) {
        Sweep s = new Sweep();
        try {
            LinearImpl q = new LinearImpl(new LinearOptions(8, 8).bias(false));
            LinearImpl k = new LinearImpl(new LinearOptions(8, 8).bias(false));
            ToyModel model = new ToyModel(q, k);

            AdapterFactory.Result r = AdapterFactory.create(model, f.type, f.config, "default");

            s.layers = r.tuner.tunerLayers().size();
            if (s.layers == 0) {
                s.failed = true;
                s.message = "no target layer was replaced";
                return s;
            }
            long[] counts = r.tuner.getNbTrainableParameters();
            s.trainable = counts[0];
            if (s.trainable <= 0) {
                s.failed = true;
                s.message = "the adapter contributed zero trainable parameters";
                return s;
            }
            // The forward must work at this batch size.
            Tensor x = randn(batch, 8);
            Tensor out = model.forward(x);
            s.outNorm = norm(out);
            if (!Double.isFinite(s.outNorm)) {
                s.failed = true;
                s.message = "the forward produced a non-finite output";
            }
            return s;
        } catch (Throwable t) {
            s.failed = true;
            s.message = t.getClass().getSimpleName() + ": " + t.getMessage();
            return s;
        }
    }

    // =====================================================================
    // helpers
    // =====================================================================

    private static void perturbAll(Map<String, org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer> layers) {
        for (org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer l : layers.values()) {
            for (Module m : l.adapterModules()) {
                try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                    org.bytedeco.pytorch.TensorVector ps = m.parameters();
                    for (long i = 0; i < ps.size(); i++) {
                        Tensor p = ps.get(i);
                        if (p != null && p.defined() && p.numel() > 0) {
                            p.add_(org.bytedeco.pytorch.global.torch.randn_like(p)
                                    .mul(new org.bytedeco.pytorch.Scalar(0.05)));
                        }
                    }
                } catch (Exception ignored) {}
            }
        }
    }

    private static Tensor randn(int a, int b) {
        return org.bytedeco.pytorch.global.torch.randn(
                new long[]{a, b},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kFloat())));
    }

    private static double norm(Tensor t) {
        float[] f = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(t);
        double s = 0;
        for (float v : f) s += (double) v * v;
        return Math.sqrt(s);
    }

    private static double maxAbsDiff(Tensor a, Tensor b) {
        float[] fa = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(a);
        float[] fb = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(b);
        double m = 0;
        for (int i = 0; i < Math.min(fa.length, fb.length); i++) {
            m = Math.max(m, Math.abs(fa[i] - fb[i]));
        }
        return m;
    }

    private static void check(String name, double expected, double actual, double tol) {
        checks++;
        double diff = Math.abs(expected - actual);
        boolean ok = diff < tol;
        if (!ok) failures++;
        System.out.printf("  %-52s expected=%12.6f actual=%12.6f diff=%.3e %s%n",
                name, expected, actual, diff, ok ? "OK" : "*** FAIL ***");
    }

    private static void check(String name, double expected, double actual) {
        check(name, expected, actual, 1e-9);
    }

    /** A two-layer toy model with a {@code q_proj} and a {@code down_proj}. */
    static final class ToyModel extends Module {
        final LinearImpl q;
        final LinearImpl down;
        ToyModel(LinearImpl q, LinearImpl down) {
            super();
            this.q = q;
            this.down = down;
            register_module("q_proj", q);
            register_module("down_proj", down);
        }
        @Override public Tensor forward(Tensor x) {
            return down.forward(q.forward(x));
        }
    }
}
