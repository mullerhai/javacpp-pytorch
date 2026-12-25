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
 * Java analog of HuggingFace {@code peft.tuners.lokr.layer.Linear}.
 *
 * <p><b>LoKr — Kronecker-product adaptation.</b> The base weight's dimensions
 * are factorised into two parts each, and the delta is the <b>Kronecker
 * product</b> of the resulting blocks:</p>
 *
 * <pre>
 *   out_dim = out_l · out_k          in_dim = in_m · in_n
 *
 *   W1 ∈ R^{out_l × in_m}            (the "small" Kronecker factor)
 *   W2 ∈ R^{out_k × in_n}            (the "large" Kronecker factor)
 *
 *   ΔW = s · (W1 ⊗ W2)              ∈ R^{out_dim × in_dim}
 * </pre>
 *
 * <p>The parameter count is {@code out_l·in_m + out_k·in_n}, minimised when the
 * two factorisations are balanced — that is LoKr's whole point: a full-rank
 * delta with far fewer parameters than a LoRA of the same rank would need.</p>
 *
 * <p><b>Why the previous formula was wrong.</b> The earlier implementation
 * computed {@code ΔW = W2 · W1}, an ordinary matrix product — i.e. a LoRA
 * with a different factorisation. It was <b>not</b> a Kronecker product at
 * all, so "LoKr" silently trained a LoRA.</p>
 *
 * <p><b>Rank decomposition.</b> When the requested rank {@code r} is smaller
 * than half of the larger Kronecker dimension, HF decomposes that block into
 * {@code W = Wa · Wb} (rank-{@code r}) instead of keeping it full. This layer
 * supports that via the {@code decomposeBoth} flag.</p>
 */
public class LoKrLinear extends LycorisLayer {

    /** Per-adapter small Kronecker factor: {@code [out_l, in_m]} (or {@code [out_l, r]}). */
    protected final Map<String, Tensor> lokrW1 = new LinkedHashMap<>();
    /** Per-adapter large Kronecker factor: {@code [out_k, in_n]} (or {@code [out_k, r]}). */
    protected final Map<String, Tensor> lokrW2 = new LinkedHashMap<>();
    /** Per-adapter rank-decomposition tail of W1: {@code [r, in_m]}. */
    protected final Map<String, Tensor> lokrW1b = new LinkedHashMap<>();
    /** Per-adapter rank-decomposition tail of W2: {@code [r, in_n]}. */
    protected final Map<String, Tensor> lokrW2b = new LinkedHashMap<>();
    /** Per-adapter Kronecker factorisation: {@code [out_l, out_k, in_m, in_n]}. */
    protected final Map<String, long[]> lokrShape = new LinkedHashMap<>();
    /** Per-adapter: whether W1 is rank-decomposed. */
    protected final Map<String, Boolean> lokrUseW1b = new LinkedHashMap<>();
    /** Per-adapter: whether W2 is rank-decomposed. */
    protected final Map<String, Boolean> lokrUseW2b = new LinkedHashMap<>();

    private final LinearImpl baseLayer;
    private final long inFeatures;
    private final long outFeatures;

    public LoKrLinear(LinearImpl baseLayer, String name) {
        super();
        this.baseLayer = baseLayer;
        this.fullModuleName = name;
        this.inFeatures = baseLayer.weight().size(1);
        this.outFeatures = baseLayer.weight().size(0);
    }

    @Override public Module baseLayer() { return baseLayer; }
    @Override protected LinearImpl baseLinear() { return baseLayer; }
    public LinearImpl base() { return baseLayer; }

    /**
     * Factorises {@code dimension} into two factors whose product is
     * {@code dimension}, as close to the square root as possible.
     *
     * <p>Mirrors HF PEFT's {@code factorization(dimension, factor=-1)}:
     * {@code 256 → (16,16)}, {@code 128 → (8,16)}, {@code 127 → (1,127)}.</p>
     *
     * @param dimension the dimension to factorise
     * @param factor    a specific divisor to use, or {@code -1} to search near
     *                  the square root
     */
    public static long[] factorization(long dimension, int factor) {
        if (dimension <= 0) return new long[]{1, 1};
        if (factor > 0 && dimension % factor == 0) {
            long m = factor, n = dimension / factor;
            if (m > n) { long t = m; m = n; n = t; }
            return new long[]{m, n};
        }
        long limit = factor > 0 ? factor : dimension;
        long m = 1, n = dimension;
        long length = m + n;
        while (m < n) {
            long newM = m + 1;
            while (dimension % newM != 0) newM++;
            long newN = dimension / newM;
            if (newM + newN > length || newM > limit) break;
            m = newM;
            n = newN;
        }
        if (m > n) { long t = m; m = n; n = t; }
        return new long[]{m, n};
    }

    /**
     * Creates the Kronecker factors with the default factorisation (no rank
     * decomposition of the W1 block).
     */
    @Override
    public void updateLayer(String adapterName, int r, double alpha, boolean useRslora,
                             double loraDropoutP, boolean initWeights) {
        updateLayerWithFactorisation(adapterName, r, alpha, useRslora, initWeights, false, -1);
    }

    /**
     * Creates the Kronecker factors.
     *
     * @param adapterName  the adapter's name
     * @param r            the adapter rank
     * @param alpha        the scaling numerator
     * @param useRslora    whether to use the rsLoRA scaling {@code α/√r}
     * @param initWeights  whether to initialise the factors
     * @param decomposeBoth whether to allow rank-decomposing the W1 block
     * @param decomposeFactor the Kronecker factorisation divisor, or {@code -1}
     */
    public void updateLayerWithFactorisation(String adapterName, int r, double alpha,
                                              boolean useRslora, boolean initWeights,
                                              boolean decomposeBoth, int decomposeFactor) {
        long[] inM = factorization(inFeatures, decomposeFactor);   // [in_m, in_n]
        long[] outL = factorization(outFeatures, decomposeFactor);  // [out_l, out_k]
        long out_l = outL[0], out_k = outL[1];
        long in_m = inM[0], in_n = inM[1];

        this.r.put(adapterName, r);
        this.loraAlpha.put(adapterName, alpha);
        this.scaling.put(adapterName, useRslora ? alpha / Math.sqrt(r) : alpha / (double) r);
        this.lokrShape.put(adapterName, new long[]{out_l, out_k, in_m, in_n});

        // W1 is rank-decomposed only when it is allowed AND the rank is small
        // relative to the block — otherwise the decomposition would be a
        // pessimisation (the rank-{@code r} factorisation is more expensive
        // than the full block it replaces).
        boolean useW1b = decomposeBoth && r < Math.max(out_l, in_m) / 2.0;
        boolean useW2b = r < Math.max(out_k, in_n) / 2.0;
        this.lokrUseW1b.put(adapterName, useW1b);
        this.lokrUseW2b.put(adapterName, useW2b);

        Tensor w1 = newTensor(useW1b ? new long[]{out_l, r} : new long[]{out_l, in_m});
        Tensor w2 = newTensor(useW2b ? new long[]{out_k, r} : new long[]{out_k, in_n});
        w1.set_requires_grad(true);
        w2.set_requires_grad(true);
        lokrW1.put(adapterName, w1);
        lokrW2.put(adapterName, w2);

        if (useW1b) {
            Tensor w1b = newTensor(new long[]{r, in_m});
            w1b.set_requires_grad(true);
            lokrW1b.put(adapterName, w1b);
        }
        if (useW2b) {
            Tensor w2b = newTensor(new long[]{r, in_n});
            w2b.set_requires_grad(true);
            lokrW2b.put(adapterName, w2b);
        }

        registerTensor(adapterName, "lokr_w1", w1);
        registerTensor(adapterName, "lokr_w2", w2);
        if (useW1b) registerTensor(adapterName, "lokr_w1_b", lokrW1b.get(adapterName));
        if (useW2b) registerTensor(adapterName, "lokr_w2_b", lokrW2b.get(adapterName));

        if (initWeights) {
            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                // Lycoris initialises the Kronecker factors with a small
                // gaussian so the adapter starts near a no-op while every
                // factor still receives a gradient.
                org.bytedeco.pytorch.global.torch.normal_(w1, 0.0, 1e-4);
                org.bytedeco.pytorch.global.torch.normal_(w2, 0.0, 1e-4);
                if (useW1b) org.bytedeco.pytorch.global.torch.normal_(lokrW1b.get(adapterName), 0.0, 1e-4);
                if (useW2b) org.bytedeco.pytorch.global.torch.normal_(lokrW2b.get(adapterName), 0.0, 1e-4);
            }
        }
        this.activeAdapters = new ArrayList<>(java.util.Arrays.asList(adapterName));
        this.merged.put(adapterName, false);
    }

    private static Tensor newTensor(long[] shape) {
        return org.bytedeco.pytorch.global.torch.zeros(
                shape,
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kFloat())));
    }

    /** Registers a raw tensor as a named parameter of this layer. */
    private void registerTensor(String adapterName, String prefix, Tensor t) {
        register_parameter(AdapterModuleNaming.submoduleName(prefix, adapterName), t, true);
    }

    /**
     * The LoKr delta:
     *
     * <pre>
     *   W1 = W1a · W1b        (when rank-decomposed)
     *   W2 = W2a · W2b        (when rank-decomposed)
     *   ΔW = s · (W1 ⊗ W2)
     * </pre>
     *
     * <p>{@code torch.kron(W1, W2)} with {@code W1 ∈ R^{p×q}} and
     * {@code W2 ∈ R^{s×t}} yields {@code R^{ps×qt}}, which is exactly the
     {@code [out_dim, in_dim]} layout of the base weight.</p>
     */
    @Override public Tensor computeDelta(String adapterName) {
        Tensor w1 = lokrW1.get(adapterName);
        Tensor w2 = lokrW2.get(adapterName);
        if (w1 == null || w2 == null || !w1.defined() || !w2.defined()) return null;

        if (Boolean.TRUE.equals(lokrUseW1b.get(adapterName))) {
            Tensor w1b = lokrW1b.get(adapterName);
            w1 = org.bytedeco.pytorch.global.torch.mm(w1, w1b);   // [out_l, in_m]
        }
        if (Boolean.TRUE.equals(lokrUseW2b.get(adapterName))) {
            Tensor w2b = lokrW2b.get(adapterName);
            w2 = org.bytedeco.pytorch.global.torch.mm(w2, w2b);   // [out_k, in_n]
        }

        Tensor kron = org.bytedeco.pytorch.global.torch.kron(w1, w2);   // [out_dim, in_dim]
        return kron.mul(new org.bytedeco.pytorch.Scalar(scaling.get(adapterName)));
    }

    /** The Kronecker factorisation {@code [out_l, out_k, in_m, in_n]} of an adapter. */
    public long[] shape(String adapterName) {
        return lokrShape.get(adapterName);
    }

    /** Per-adapter W1 (the small Kronecker factor). */
    public Map<String, Tensor> lokrW1() { return lokrW1; }
    /** Per-adapter W2 (the large Kronecker factor). */
    public Map<String, Tensor> lokrW2() { return lokrW2; }
    /** Per-adapter rank-decomposition tail of W1. */
    public Map<String, Tensor> lokrW1b() { return lokrW1b; }
    /** Per-adapter rank-decomposition tail of W2. */
    public Map<String, Tensor> lokrW2b() { return lokrW2b; }

    @Override public List<Module> adapterModules() {
        List<Module> out = new ArrayList<>();
        for (String a : activeAdapters) {
            if (lokrW1.containsKey(a)) out.add(new TensorWrapper(lokrW1.get(a), "lokr_w1." + a));
            if (lokrW2.containsKey(a)) out.add(new TensorWrapper(lokrW2.get(a), "lokr_w2." + a));
            if (lokrW1b.containsKey(a)) out.add(new TensorWrapper(lokrW1b.get(a), "lokr_w1_b." + a));
            if (lokrW2b.containsKey(a)) out.add(new TensorWrapper(lokrW2b.get(a), "lokr_w2_b." + a));
        }
        return out;
    }

    @Override public List<String> adapterLayerNames() {
        return new ArrayList<>(java.util.Arrays.asList(
                "lokr_w1", "lokr_w2", "lokr_w1_b", "lokr_w2_b"));
    }

    /** Minimal parameter holder so a raw tensor can live in a module tree. */
    public static class TensorWrapper extends Module {
        public final Tensor weight;
        public TensorWrapper(Tensor w, String n) { super(n); this.weight = w; }
        @Override public Tensor forward(Tensor x) { return weight; }
        @Override public org.bytedeco.pytorch.TensorVector parameters() {
            org.bytedeco.pytorch.TensorVector v = new org.bytedeco.pytorch.TensorVector();
            v.push_back(weight); return v;
        }
    }
}
