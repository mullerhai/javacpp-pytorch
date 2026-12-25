/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.peft.tuners.lora;

import org.bytedeco.pytorch.llm.peft.tuners.AdapterModuleNaming;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.tuners.lora.LoraLayer.LoraConfigBackref;

import java.util.ArrayList;
import java.util.List;

import static org.bytedeco.pytorch.global.torch.dropout;
import static org.bytedeco.pytorch.global.torch.mm;
import static org.bytedeco.pytorch.global.torch.randn;
import static org.bytedeco.pytorch.global.torch.zeros;

/**
 * Java analog of HuggingFace {@code peft.tuners.lora.Linear}.
 *
 * <p>Multi-adapter LoRA-augmented linear layer. Stores per-adapter A / B / dropout /
 * scaling / r / alpha / useRslora / useDora / loraBias. Forward computes
 * {@code base(x) + scaling * (dropout(x) @ A^T @ B^T)} for each active adapter, in the
 * order tracked by {@link #activeAdapters}.
 */
public class LoraLinear extends LoraLayer {

    private final LinearImpl baseLayer;

    public LoraLinear(LinearImpl baseLayer, String name) {
        super();
        this.baseLayer = baseLayer;
        this.fullModuleName = name;
    }

    @Override
    public Module baseLayer() { return baseLayer; }

    public LinearImpl base() { return baseLayer; }

    @Override
    public void updateLayer(String adapterName, int r, double alpha, boolean useRslora,
                             double loraDropoutP, boolean initLoraWeights, LoraConfigBackref config) {
        int effR = r;
        double effAlpha = alpha;
        if (config != null) {
            effR = config.effectiveRank(fullModuleName);
            effAlpha = config.effectiveAlpha(fullModuleName);
        }
        this.r.put(adapterName, effR);
        this.loraAlpha.put(adapterName, effAlpha);
        this.useRslora.put(adapterName, useRslora);
        this.scaling.put(adapterName, useRslora ? effAlpha / Math.sqrt(effR) : effAlpha / effR);
        this.hasScaling.put(adapterName, true);
        boolean useDora = config != null && config.useDora();
        this.useDora.put(adapterName, useDora);

        // Dropout module
        if (loraDropoutP > 0.0) {
            this.loraDropout.put(adapterName, new org.bytedeco.pytorch.nn.modules.DropoutImpl(loraDropoutP));
        } else {
            this.loraDropout.put(adapterName, identityModule());
        }

        long inFeatures = baseLayer.weight().size(1);
        long outFeatures = baseLayer.weight().size(0);
        boolean bias = config != null && config.loraBias();

        // Per-adapter A and B — registered as sub-modules so optim discovery picks them up.
        //
        // ★ The dimensions matter ★
        //   LinearOptions(in_features, out_features) produces a weight of shape
        //   [out_features, in_features]. We need:
        //
        //       A ∈ R^{r×in}    → LinearOptions(in, r)  → weight [r, in]
        //       B ∈ R^{out×r}   → LinearOptions(r, out) → weight [out, r]
        //
        //   so that ΔW = B · A ∈ R^{out×in} matches the base weight's layout.
        //   Passing the arguments the other way round produces a transposed
        //   adapter, and every downstream mm() then fails with a shape error.
        LinearImpl a = new LinearImpl(new org.bytedeco.pytorch.nn.options.LinearOptions(inFeatures, effR).bias(false));
        LinearImpl b = new LinearImpl(new org.bytedeco.pytorch.nn.options.LinearOptions(effR, outFeatures).bias(bias));
        this.loraA.put(adapterName, a);
        this.loraB.put(adapterName, b);
        this.loraBias.put(adapterName, bias);

        // Register as sub-modules for named_modules() / parameters() discovery.
        AdapterModuleNaming.register(this, "lora_A", adapterName, a);
        AdapterModuleNaming.register(this, "lora_B", adapterName, b);

        // Initialise weight via Init utility
        Init.resetLoraParameters(this, adapterName, initLoraWeights);

        // DoRA magnitude vector
        if (useDora) {
            Tensor w = baseLayer.weight();
            Tensor norms = w.norm(
                    new org.bytedeco.pytorch.ScalarOptional(new org.bytedeco.pytorch.Scalar(2)),
                    new long[]{1}, true,
                    org.bytedeco.pytorch.global.torch.kFloat())
                    .reshape(new long[]{outFeatures}).clone().detach();
            register_parameter(AdapterModuleNaming.submoduleName("lora_magnitude_vector", adapterName), norms, true);
            this.loraMagnitudeVector.put(adapterName, norms);
        }

        // Move adapter to base device
        moveAdapterToDevice(adapterName);

        // Pass through to config for any runtime bookkeeping (variant init etc.)
        this.activeAdapters = new ArrayList<>(java.util.Arrays.asList(adapterName));
        this.merged.put(adapterName, false);
    }

    @Override
    public Tensor forward(Tensor input) {
        if (this.disableAdapters) return baseLayer.forward(input);

        // ★ DoRA takes a completely different path ★
        //
        // DoRA decomposes the effective weight into a magnitude and a
        // direction:
        //
        //     W' = m · (W + s·B·A) / ||W + s·B·A||_c
        //
        // where ||·||_c is the column-wise (per-output-channel) L2 norm and
        // m is a trainable per-output-channel magnitude vector initialised to
        // ||W||_c.
        //
        // The previous implementation stored the magnitude vector but then
        // ran the PLAIN LoRA path — so `use_dora=True` silently trained a
        // standard LoRA. That is exactly the kind of silent degradation the
        // AACL 2026 audit warns about: the user believes they trained DoRA
        // (and reports DoRA's numbers) while actually training LoRA.
        for (String a : activeAdapters) {
            if (merged.getOrDefault(a, false)) continue;
            if (Boolean.TRUE.equals(useDora.get(a))) {
                return forwardDora(input, a);
            }
        }

        Tensor result = baseLayer.forward(input);
        for (String a : activeAdapters) {
            if (merged.getOrDefault(a, false)) continue;
            Tensor x = input;
            double p = dropoutP(a);
            if (p > 0 && is_training()) {
                x = dropout(x, p, true);
            }
            // A: [r, in]   B: [out, r]
            //
            //   ΔW = s · B · A          ∈ R^{out×in}
            //   y  = base(x) + x · ΔWᵀ
            //
            // With A being [r, in] and B being [out, r], the three-step
            // form is:
            //   mid  = x · Aᵀ            ∈ R^{...×r}
            //   out  = mid · Bᵀ          ∈ R^{...×out}
            Tensor aWeight = ((LinearImpl) loraA.get(a)).weight();
            Tensor bWeight = ((LinearImpl) loraB.get(a)).weight();
            Tensor mid = matmulLast(x, aWeight.t());          // [..., r]
            Tensor delta = matmulLast(mid, bWeight.t())        // [..., out]
                    .mul(new Scalar(scaling.get(a)));
            result = result.add(delta);
        }
        return result;
    }

    /**
     * The DoRA forward pass.
     *
     * <pre>
     *   W_eff   = W + s·B·A                  ∈ R^{out×in}
     *   norm    = ||W_eff||_c                ∈ R^{out}   (column-wise L2)
     *   W_dora  = m ⊙ (W_eff / norm)         ∈ R^{out×in}
     *   y       = x · W_doraᵀ + bias
     * </pre>
     *
     * <p>The magnitude vector {@code m} is initialised to {@code ||W||_c} so
     * that the layer starts out exactly equivalent to the base model — the
     * adapter contributes nothing at step 0, and the direction/magnitude
     * decomposition is what the training then optimises.</p>
     */
    private Tensor forwardDora(Tensor input, String adapterName) {
        Tensor w = baseLayer.weight();                       // [out, in]
        Tensor aWeight = ((LinearImpl) loraA.get(adapterName)).weight();   // [r, in]
        Tensor bWeight = ((LinearImpl) loraB.get(adapterName)).weight();   // [out, r]
        Tensor magnitude = loraMagnitudeVector.get(adapterName);          // [out]

        // W_eff = W + s·B·A
        Tensor delta = mm(bWeight, aWeight);
        double scale = scaling.get(adapterName);
        if (scale != 1.0) delta = delta.mul(new Scalar(scale));
        Tensor wEff = w.add(delta);                          // [out, in]

        // Column-wise (per output channel) L2 norm.
        // ★ The norm must stay a COLUMN [out, 1] here: dividing W_eff [out, in]
        //   by a [out] vector would broadcast along the WRONG axis and fail
        //   with "size of tensor a (out) must match the size of tensor b (in)".
        Tensor norm = wEff.norm(
                new org.bytedeco.pytorch.ScalarOptional(new org.bytedeco.pytorch.Scalar(2)),
                new long[]{1}, true,
                org.bytedeco.pytorch.global.torch.kFloat());  // [out, 1]
        // Guard against a zero norm (a fully-zero row would give NaN).
        norm = norm.clamp(new org.bytedeco.pytorch.ScalarOptional(
                        new org.bytedeco.pytorch.Scalar(1e-6)),
                new org.bytedeco.pytorch.ScalarOptional(
                        new org.bytedeco.pytorch.Scalar(1e12)));

        // W_dora = m ⊙ (W_eff / norm)
        Tensor wDora = wEff.div(norm).mul(magnitude.reshape(new long[]{w.size(0), 1}));

        // y = x · W_doraᵀ (+ bias)
        Tensor y = matmulLast(input, wDora.t());
        Tensor bias = baseLayer.bias();
        if (bias != null && bias.defined()) {
            y = y.add(bias);
        }
        return y;
    }

    @Override
    public Tensor getDeltaWeight(String adapterName) {
        // For DoRA the "delta" is not additive: the merged weight is
        //     W_merged = m ⊙ (W + s·B·A) / ||W + s·B·A||_c
        // so the delta relative to W is
        //     m ⊙ (W + s·B·A)/||·||_c − W
        if (Boolean.TRUE.equals(useDora.get(adapterName))) {
            return getDoraDeltaWeight(adapterName);
        }
        Tensor aWeight = ((LinearImpl) loraA.get(adapterName)).weight();
        Tensor bWeight = ((LinearImpl) loraB.get(adapterName)).weight();
        Tensor delta = mm(bWeight, aWeight);
        double scale = scaling.get(adapterName);
        if (scale != 1.0) delta = delta.mul(new Scalar(scale));
        return delta;
    }

    /** The additive difference between the DoRA weight and the base weight. */
    private Tensor getDoraDeltaWeight(String adapterName) {
        Tensor w = baseLayer.weight();
        Tensor aWeight = ((LinearImpl) loraA.get(adapterName)).weight();
        Tensor bWeight = ((LinearImpl) loraB.get(adapterName)).weight();
        Tensor magnitude = loraMagnitudeVector.get(adapterName);

        Tensor delta = mm(bWeight, aWeight);
        double scale = scaling.get(adapterName);
        if (scale != 1.0) delta = delta.mul(new Scalar(scale));
        Tensor wEff = w.add(delta);

        Tensor norm = wEff.norm(
                new org.bytedeco.pytorch.ScalarOptional(new org.bytedeco.pytorch.Scalar(2)),
                new long[]{1}, true,
                org.bytedeco.pytorch.global.torch.kFloat())      // [out, 1]
                .clamp(new org.bytedeco.pytorch.ScalarOptional(
                                new org.bytedeco.pytorch.Scalar(1e-6)),
                        new org.bytedeco.pytorch.ScalarOptional(
                                new org.bytedeco.pytorch.Scalar(1e12)));
        Tensor wDora = wEff.div(norm).mul(magnitude.reshape(new long[]{w.size(0), 1}));
        return wDora.sub(w);
    }

    @Override
    public void merge(String adapterName, boolean safeMerge) {
        if (merged.getOrDefault(adapterName, false)) return;
        Tensor delta = getDeltaWeight(adapterName);
        try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
            Tensor w = baseLayer.weight();
            boolean rg = false;
            try { rg = w.requires_grad(); } catch (Exception ignored) {}
            if (rg) w.requires_grad_(false);
            if (safeMerge) {
                Tensor cloned = w.clone();
                cloned.add_(delta);
                if (cloned.isfinite().all().item_bool()) w.copy_(cloned);
            } else {
                w.add_(delta);
            }
            if (rg) w.requires_grad_(true);
            if (loraBias.getOrDefault(adapterName, false)) {
                Tensor bBias = ((LinearImpl) loraB.get(adapterName)).bias();
                baseLayer.bias().add_(bBias.mul(new Scalar(scaling.get(adapterName))));
            }
        }
        merged.put(adapterName, true);
    }

    @Override
    public void unmerge(String adapterName) {
        if (!merged.getOrDefault(adapterName, false)) return;
        Tensor delta = getDeltaWeight(adapterName);
        try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
            Tensor w = baseLayer.weight();
            boolean rg = false;
            try { rg = w.requires_grad(); } catch (Exception ignored) {}
            if (rg) w.requires_grad_(false);
            w.sub_(delta);
            if (rg) w.requires_grad_(true);
            if (loraBias.getOrDefault(adapterName, false)) {
                Tensor bBias = ((LinearImpl) loraB.get(adapterName)).bias();
                baseLayer.bias().sub_(bBias.mul(new Scalar(scaling.get(adapterName))));
            }
        }
        merged.put(adapterName, false);
    }

    @Override
    public List<Module> adapterModules() {
        List<Module> out = new ArrayList<>();
        for (String a : activeAdapters) {
            if (loraA.containsKey(a)) out.add(loraA.get(a));
            if (loraB.containsKey(a)) out.add(loraB.get(a));
        }
        return out;
    }

    /**
     * The names of the adapters registered on this layer.
     *
     * <p>Exposed so that a host can inspect or perturb a specific adapter
     * (for example to verify that the reference policy differs from the
     * policy once the adapter has moved away from its zero-init).</p>
     */
    public List<String> adapterNames() {
        return new ArrayList<>(activeAdapters);
    }

    /**
     * The B matrix of a named adapter, or {@code null}.
     *
     * <p>B is the {@code [out_features, r]} factor of the low-rank
     * delta. It is zero-initialised, which is what makes the adapter a
     * no-op at the start of training.</p>
     */
    public LinearImpl loraBFor(String adapterName) {
        Module m = loraB.get(adapterName);
        return m instanceof LinearImpl lin ? lin : null;
    }

    private double dropoutP(String adapterName) {
        // DropoutImpl stores probability – we read via .options.p()
        Module d = loraDropout.get(adapterName);
        if (d instanceof org.bytedeco.pytorch.nn.modules.DropoutImpl) {
            return ((org.bytedeco.pytorch.nn.modules.DropoutImpl) d).options().p().get(0);
        }
        return 0.0;
    }

    private Module identityModule() {
        return new Module("identity") {
            @Override public Tensor forward(Tensor x) { return x; }
        };
    }

    private void moveAdapterToDevice(String adapterName) {
        // Best-effort: in JavaCPP we have a single device; nothing to move.
    }

    private static Tensor matmulLast(Tensor a, Tensor b) {
        if (a.dim() == 2 && b.dim() == 2) return mm(a, b);
        long[] aSizes = a.shape();
        long in = aSizes[aSizes.length - 1];
        long rest = 1;
        for (int i = 0; i < aSizes.length - 1; i++) rest *= aSizes[i];
        Tensor flat = a.reshape(rest, in);
        Tensor out2d = mm(flat, b);
        long out = b.size(1);
        long[] outShape = new long[aSizes.length];
        System.arraycopy(aSizes, 0, outShape, 0, aSizes.length - 1);
        outShape[outShape.length - 1] = out;
        return out2d.reshape(outShape);
    }
}