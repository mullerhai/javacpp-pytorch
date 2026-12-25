/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * End-to-end verification that every adapter family actually <b>injects</b>
 * into a model and contributes <b>trainable parameters</b>.
 *
 * <p>This is the test that would have caught the registry bug: before the
 * bootstrap fix, {@code _createNewLayer} was never reached for most families,
 * so the "adapter" trained with <b>zero</b> trainable parameters and the
 * reported numbers were plain fine-tunes. Every family here must satisfy:</p>
 *
 * <ol>
 *   <li>at least one target layer was replaced,</li>
 *   <li>the adapter contributes a <b>non-zero</b> number of trainable
 *       parameters,</li>
 *   <li>the base model's parameters are frozen,</li>
 *   <li>the forward output differs from the un-adapted model's output once
 *       the adapter has been perturbed away from its initialisation.</li>
 * </ol>
 */
public final class PeftInjectionTest {

    private static int failures = 0;
    private static int checks = 0;

    public static void main(String[] args) {
        injectLoRA();
        injectQLoRA();
        injectAdaLoRA();
        injectIA3();
        injectLoHa();
        injectLoKr();
        injectOFT();
        injectVeRA();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("PEFT INJECTION = FAILED");
            System.exit(1);
        }
        System.out.println("PEFT INJECTION = OK");
    }

    // =====================================================================
    // per-family injection
    // =====================================================================

    private static void injectLoRA() {
        System.out.println("=== LoRA ===");
        LoraConfig cfg = LoraConfig.builder()
                .r(4).alpha(8.0)
                .targetModules(new String[]{"q_proj"})
                .build();
        checkFamily("LoRA", cfg, PeftType.LORA);
    }

    private static void injectQLoRA() {
        System.out.println("=== QLoRA ===");
        LoraConfig cfg = LoraConfig.builder()
                .r(4).alpha(8.0)
                .targetModules(new String[]{"q_proj"})
                .build();
        checkFamily("QLoRA", cfg, PeftType.QLORA);
    }

    private static void injectAdaLoRA() {
        System.out.println("=== AdaLoRA ===");
        LoraConfig cfg = LoraConfig.builder()
                .r(4).alpha(8.0)
                .targetModules(new String[]{"q_proj"})
                .build();
        checkFamily("AdaLoRA", cfg, PeftType.ADALORA);
    }

    private static void injectIA3() {
        System.out.println("=== IA3 ===");
        IA3Config cfg = IA3Config.builder()
                .targetModules(new String[]{"q_proj"})
                .feedforwardModules(new String[]{"down_proj"})
                .build();
        checkFamily("IA3", cfg, PeftType.IA3);
    }

    private static void injectLoHa() {
        System.out.println("=== LoHa ===");
        LoHaConfig cfg = LoHaConfig.builder()
                .r(4).alpha(8.0)
                .targetModules(new String[]{"q_proj"})
                .build();
        checkFamily("LoHa", cfg, PeftType.LOHA);
    }

    private static void injectLoKr() {
        System.out.println("=== LoKr ===");
        LoKrConfig cfg = LoKrConfig.builder()
                .r(4).alpha(8.0)
                .targetModules(new String[]{"q_proj"})
                .build();
        checkFamily("LoKr", cfg, PeftType.LOKR);
    }

    private static void injectOFT() {
        System.out.println("=== OFT ===");
        OFTConfig cfg = OFTConfig.builder()
                .rank(2).blockSize(4)
                .targetModules(new String[]{"q_proj"})
                .build();
        checkFamily("OFT", cfg, PeftType.OFT);
    }

    private static void injectVeRA() {
        System.out.println("=== VeRA ===");
        VeraConfig cfg = VeraConfig.builder()
                .r(8).alpha(8.0)
                .targetModules(new String[]{"q_proj"})
                .build();
        checkFamily("VeRA", cfg, PeftType.VERA);
    }

    // =====================================================================
    // the shared check
    // =====================================================================

    /**
     * Builds a two-layer toy model, injects the adapter, and verifies that
     * the adapter really took hold.
     */
    private static void checkFamily(String name, PeftConfig cfg, PeftType expectedType) {
        // ---- the base model ----
        LinearImpl q = new LinearImpl(new LinearOptions(8, 8).bias(false));
        LinearImpl k = new LinearImpl(new LinearOptions(8, 8).bias(false));
        ToyModel model = new ToyModel(q, k);

        // The un-adapted output, for the "the adapter changes the output" check.
        Tensor x = randn(4, 8);
        Tensor before = model.forward(x);

        // ---- inject ----
        org.bytedeco.pytorch.llm.peft.tuners.BaseTuner tuner = createTuner(model, cfg);
        tuner.injectAdapter();

        // (1) at least one layer must have been replaced.
        int replaced = tuner.tunerLayers().size();
        check(name + ": target layers replaced", 1.0, (double) Math.max(1, replaced), 0.0);
        if (replaced == 0) {
            failures++;
            System.out.println("  FAIL: no target layer was replaced — the adapter is a no-op");
            return;
        }

        // (2) the adapter must contribute trainable parameters.
        long[] counts = tuner.getNbTrainableParameters();
        System.out.printf("    (trainable=%d, adapter-total=%d)%n", counts[0], counts[1]);
        checks++;
        if (counts[0] <= 0) {
            failures++;
            System.out.println("  FAIL: the adapter contributed ZERO trainable parameters — "
                    + "this is a plain fine-tune, not an adapter fine-tune");
            return;
        }

        // (3) the base model's parameters must be frozen.
        //     ★ Only the BASE layers are checked here. The adapter's own
        //       parameters live inside the model too (they are registered as
        //       sub-modules), so a sweep over model.parameters() would count
        //       the adapter's trainable weights and report a false failure.
        long baseTrainable = 0;
        for (org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer l : tuner.tunerLayers().values()) {
            org.bytedeco.pytorch.nn.Module base = l.baseLayer();
            if (base == null || base.parameters() == null) continue;
            org.bytedeco.pytorch.TensorVector ps = base.parameters();
            for (long i = 0; i < ps.size(); i++) {
                Tensor p = ps.get(i);
                if (p != null && p.requires_grad()) baseTrainable += p.numel();
            }
        }
        check(name + ": base weights frozen", 0.0, (double) baseTrainable, 0.0);

        // (4) after perturbing the adapter away from its init, the output
        //     must differ from the un-adapted output.
        perturb(tuner);
        Tensor after = model.forward(x);
        double diff = maxAbsDiff(before, after);
        System.out.printf("    (output change after perturbation = %.6f)%n", diff);
        checks++;
        if (!(diff > 1e-6)) {
            failures++;
            System.out.println("  FAIL: the adapter does not affect the output — "
                    + "the forward pass ignores it");
        }
    }

    /** Creates the tuner matching the config's peft type. */
    private static org.bytedeco.pytorch.llm.peft.tuners.BaseTuner createTuner(
            Module model, PeftConfig cfg) {
        Map<String, PeftConfig> m = new LinkedHashMap<>();
        m.put("default", cfg);
        switch (cfg.peftType()) {
            case LORA: case QLORA:
                return new org.bytedeco.pytorch.llm.peft.tuners.lora.LoraModel(
                        model, (LoraConfig) cfg, "default");
            case ADALORA:
                return new org.bytedeco.pytorch.llm.peft.tuners.adalora.AdaLoraModel(
                        model, (LoraConfig) cfg, "default");
            case IA3:
                return new org.bytedeco.pytorch.llm.peft.tuners.ia3.IA3Model(
                        model, (IA3Config) cfg, "default");
            case LOHA:
                return new org.bytedeco.pytorch.llm.peft.tuners.lycoris.LoHaModel(
                        model, (LoHaConfig) cfg, "default");
            case LOKR:
                return new org.bytedeco.pytorch.llm.peft.tuners.lycoris.LoKrModel(
                        model, (LoKrConfig) cfg, "default");
            case OFT:
                return new org.bytedeco.pytorch.llm.peft.tuners.oft.OftModel(
                        model, (OFTConfig) cfg, "default");
            case BOFT:
                return new org.bytedeco.pytorch.llm.peft.tuners.oft.OftModel(
                        model, m, "default", true);
            case VERA:
                return new org.bytedeco.pytorch.llm.peft.tuners.vera.VeraModel(
                        model, (VeraConfig) cfg, "default");
            default:
                throw new IllegalArgumentException("Unhandled peft type " + cfg.peftType());
        }
    }

    /**
     * Adds a random perturbation to every trainable adapter parameter, so the
     * adapter is no longer at its (no-op) initialisation.
     */
    private static void perturb(org.bytedeco.pytorch.llm.peft.tuners.BaseTuner tuner) {
        for (Tensor p : tuner.trainableParameters()) {
            if (p == null || !p.defined()) continue;
            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                Tensor noise = randn((int) p.size(0), (int) (p.numel() / Math.max(1, p.size(0))));
                if (noise.numel() != p.numel()) noise = randn(1, (int) p.numel());
                p.add_(noise.reshape(p.shape()));
            }
        }
    }

    // =====================================================================
    // helpers
    // =====================================================================

    /** A two-linear toy model with the target modules the configs name. */
    public static final class ToyModel extends Module {
        public final LinearImpl q_proj;
        public final LinearImpl k_proj;

        public ToyModel(LinearImpl q, LinearImpl k) {
            super("toy");
            this.q_proj = q;
            this.k_proj = k;
            register_module("q_proj", q);
            register_module("k_proj", k);
        }

        @Override public Tensor forward(Tensor x) {
            // ★ The forward pass must go through the *module registry*, not
            //   through the direct Java field. The adapter injection REPLACES
            //   the entry in the registry; the Java field still points at the
            //   original LinearImpl, so using the field would silently run the
            //   base model and make every adapter look like a no-op.
            return child("q_proj").forward(x).add(child("k_proj").forward(x));
        }

        private org.bytedeco.pytorch.nn.Module child(String name) {
            org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict nm = named_modules();
            org.bytedeco.pytorch.nn.Module m = nm.get(name);
            if (m == null) throw new IllegalStateException("no child " + name);
            return org.bytedeco.pytorch.nn.ModuleAsHelper.recover(m);
        }
    }

    private static void check(String name, double expected, double actual, double tol) {
        checks++;
        double diff = Math.abs(expected - actual);
        // ★ "<=" and not "<": with tol == 0 an exact match must count as a
        //   PASS. The old "<" made every zero-tolerance check report FAIL.
        boolean ok = diff <= tol;
        if (!ok) failures++;
        System.out.printf("  %-46s expected=%14.8f actual=%14.8f diff=%.3e %s%n",
                name, expected, actual, diff, ok ? "OK" : "*** FAIL ***");
    }

    private static Tensor randn(int a, int b) {
        return org.bytedeco.pytorch.global.torch.randn(
                new long[]{a, b},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kFloat())));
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
}
