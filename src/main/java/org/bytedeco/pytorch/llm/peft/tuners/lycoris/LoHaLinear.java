/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.tuners.lycoris;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.llm.peft.tuners.AdapterModuleNaming;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Java analog of the Lycoris {@code LohaModule}.
 *
 * <p><b>LoHa — Hadamard-product adaptation.</b> The delta weight is the
 * <i>element-wise</i> (Hadamard) product of <b>two</b> low-rank factorisations,
 * each of rank {@code r}:</p>
 *
 * <pre>
 *   ΔW = (W1a · W1b) ⊙ (W2a · W2b)
 *
 *   W1a ∈ R^{out×r}   W1b ∈ R^{r×in}    →  W1 = W1a·W1b ∈ R^{out×in}
 *   W2a ∈ R^{out×r}   W2b ∈ R^{r×in}    →  W2 = W2a·W2b ∈ R^{out×in}
 * </pre>
 *
 * <p>The key point is that each factorisation alone has rank {@code r}, but their
 * <i>Hadamard</i> product is <b>not</b> rank-{@code r} — it is full rank. That
 * is exactly what gives LoHa more expressiveness per parameter than LoRA:
 * two rank-{@code r} matrices carry {@code 2r(out+in)} parameters and can
 * realise a full-rank update.</p>
 *
 * <p><b>Init (Lycoris convention).</b> The four factors are initialised with
 * different scales so the adapter starts as a near-no-op and the gradient
 * flows:</p>
 *
 * <pre>
 *   W1a ~ N(0, 1)      W1b ~ N(0, 0.1)
 *   W2a ~ N(0, 0.1)    W2b ~ N(0, 1e-4)
 * </pre>
 *
 * <p>so {@code ΔW ≈ 0} at step 0 while the gradient w.r.t. every factor is
 * non-zero.</p>
 *
 * <p><b>Scaling.</b> {@code scale = α / r}, matching Lycoris.</p>
 */
public class LoHaLinear extends LycorisLayer {

    /** Per-adapter W1a: {@code [out, r]}. */
    protected final Map<String, Module> hadaW1a = new LinkedHashMap<>();
    /** Per-adapter W1b: {@code [r, in]}. */
    protected final Map<String, Module> hadaW1b = new LinkedHashMap<>();
    /** Per-adapter W2a: {@code [out, r]}. */
    protected final Map<String, Module> hadaW2a = new LinkedHashMap<>();
    /** Per-adapter W2b: {@code [r, in]}. */
    protected final Map<String, Module> hadaW2b = new LinkedHashMap<>();

    private final LinearImpl baseLayer;
    private final long inFeatures;
    private final long outFeatures;

    public LoHaLinear(LinearImpl baseLayer, String name) {
        super();
        this.baseLayer = baseLayer;
        this.fullModuleName = name;
        this.inFeatures = baseLayer.weight().size(1);
        this.outFeatures = baseLayer.weight().size(0);
    }

    @Override public Module baseLayer() { return baseLayer; }
    @Override protected LinearImpl baseLinear() { return baseLayer; }
    public LinearImpl base() { return baseLayer; }

    @Override
    public void updateLayer(String adapterName, int r, double alpha, boolean useRslora,
                             double loraDropoutP, boolean initWeights) {
        this.r.put(adapterName, r);
        this.loraAlpha.put(adapterName, alpha);
        this.scaling.put(adapterName, useRslora ? alpha / Math.sqrt(r) : alpha / (double) r);

        // ★ The dimensions matter ★
        //   LinearOptions(in, r) → weight [r, in]
        //   LinearOptions(r, out) → weight [out, r]
        // so that W1a·W1b is [out, in], matching the base weight layout.
        LinearImpl w1a = new LinearImpl(
                new org.bytedeco.pytorch.nn.options.LinearOptions(r, outFeatures).bias(false));
        LinearImpl w1b = new LinearImpl(
                new org.bytedeco.pytorch.nn.options.LinearOptions(inFeatures, r).bias(false));
        LinearImpl w2a = new LinearImpl(
                new org.bytedeco.pytorch.nn.options.LinearOptions(r, outFeatures).bias(false));
        LinearImpl w2b = new LinearImpl(
                new org.bytedeco.pytorch.nn.options.LinearOptions(inFeatures, r).bias(false));

        AdapterModuleNaming.register(this, "hada_w1_a", adapterName, w1a);
        AdapterModuleNaming.register(this, "hada_w1_b", adapterName, w1b);
        AdapterModuleNaming.register(this, "hada_w2_a", adapterName, w2a);
        AdapterModuleNaming.register(this, "hada_w2_b", adapterName, w2b);
        hadaW1a.put(adapterName, w1a); hadaW1b.put(adapterName, w1b);
        hadaW2a.put(adapterName, w2a); hadaW2b.put(adapterName, w2b);

        if (initWeights) {
            initFactors(w1a, w1b, w2a, w2b);
        }
        this.activeAdapters = new ArrayList<>(java.util.Arrays.asList(adapterName));
        this.merged.put(adapterName, false);
    }

    /** Lycoris' asymmetric init: the two sides have very different scales. */
    private static void initFactors(LinearImpl w1a, LinearImpl w1b,
                                    LinearImpl w2a, LinearImpl w2b) {
        try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
            org.bytedeco.pytorch.global.torch.normal_(w1a.weight(), 0.0, 1.0);
            org.bytedeco.pytorch.global.torch.normal_(w1b.weight(), 0.0, 0.1);
            org.bytedeco.pytorch.global.torch.normal_(w2a.weight(), 0.0, 0.1);
            org.bytedeco.pytorch.global.torch.normal_(w2b.weight(), 0.0, 1e-4);
        }
    }

    /**
     * The LoHa delta:
     *
     * <pre>
     *   ΔW = s · (W1a·W1b) ⊙ (W2a·W2b)
     * </pre>
     *
     * <p>Both products are full {@code [out, in]} matrices; the Hadamard
     * product is taken element-wise, so the result is <b>not</b> restricted to
     * rank {@code r}.</p>
     */
    @Override public Tensor computeDelta(String adapterName) {
        Tensor w1a = ((LinearImpl) hadaW1a.get(adapterName)).weight();   // [out, r]
        Tensor w1b = ((LinearImpl) hadaW1b.get(adapterName)).weight();   // [r, in]
        Tensor w2a = ((LinearImpl) hadaW2a.get(adapterName)).weight();   // [out, r]
        Tensor w2b = ((LinearImpl) hadaW2b.get(adapterName)).weight();   // [r, in]

        Tensor h1 = org.bytedeco.pytorch.global.torch.mm(w1a, w1b);      // [out, in]
        Tensor h2 = org.bytedeco.pytorch.global.torch.mm(w2a, w2b);      // [out, in]
        return h1.mul(h2).mul(new org.bytedeco.pytorch.Scalar(scaling.get(adapterName)));
    }

    @Override public List<Module> adapterModules() {
        List<Module> out = new ArrayList<>();
        for (String a : activeAdapters) {
            if (hadaW1a.containsKey(a)) out.add(hadaW1a.get(a));
            if (hadaW1b.containsKey(a)) out.add(hadaW1b.get(a));
            if (hadaW2a.containsKey(a)) out.add(hadaW2a.get(a));
            if (hadaW2b.containsKey(a)) out.add(hadaW2b.get(a));
        }
        return out;
    }

    @Override public List<String> adapterLayerNames() {
        return new ArrayList<>(java.util.Arrays.asList("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"));
    }

    /** Per-adapter W1a: {@code [out, r]}. */
    public Map<String, Module> hadaW1a() { return hadaW1a; }
    /** Per-adapter W1b: {@code [r, in]}. */
    public Map<String, Module> hadaW1b() { return hadaW1b; }
    /** Per-adapter W2a: {@code [out, r]}. */
    public Map<String, Module> hadaW2a() { return hadaW2a; }
    /** Per-adapter W2b: {@code [r, in]}. */
    public Map<String, Module> hadaW2b() { return hadaW2b; }
}
