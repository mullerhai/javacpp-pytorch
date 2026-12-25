/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.tuners.vera;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.llm.peft.tuners.AdapterModuleNaming;
import org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Java analog of HuggingFace {@code peft.tuners.vera.layer.Linear}.
 *
 * <p><b>VeRA — Vector-based Random Matrix Adaptation</b> (Kopiczko et al.,
 * ICLR 2024). Instead of learning a low-rank update per layer, VeRA freezes a
 * single pair of random projections <b>shared across every layer</b> and only
 * learns two small diagonal scalings per layer:</p>
 *
 * <pre>
 *   A ∈ R^{r×in}     B ∈ R^{out×r}        (frozen, random, shared)
 *   λ_d ∈ R^{r}      λ_b ∈ R^{out}        (learned, per layer)
 *
 *   ΔW = (λ_b ⊙ B) · (λ_d ⊙ A)           ∈ R^{out×in}
 * </pre>
 *
 * <p>The trainable parameter count per layer is therefore {@code r + out}
 * instead of {@code r(in + out)} — an order of magnitude fewer for typical
 * projections, at the cost of a much larger rank (the paper uses {@code r=256}
 * where LoRA uses {@code r=8}).</p>
 *
 * <p><b>Init.</b> Following the paper, {@code λ_b} starts at zero so the
 * adapter contributes nothing at step 0, and {@code λ_d} starts at a small
 * constant {@code d_initial} (default 0.1) so the gradient w.r.t. {@code λ_b}
 * is non-zero.</p>
 *
 * <p><b>Why the previous implementation was wrong.</b> It had no
 * {@code forward} at all, so an injected VeRA layer contributed nothing to the
 * computation; and its {@code getDeltaWeight} ignored the {@code λ} scaling
 * orientation (it scaled the wrong axis of {@code A} and {@code B}), so even
 * the merge path was wrong.</p>
 */
public class VeraLinear extends BaseTunerLayer {

    /** Frozen random projection A, shared across all layers: {@code [r, in]}. */
    protected Tensor veraA;
    /** Frozen random projection B, shared across all layers: {@code [out, r]}. */
    protected Tensor veraB;
    /** Per-adapter scaling of the r-dimension: {@code [r]}. */
    protected final Map<String, Tensor> veraLambdaA = new LinkedHashMap<>();
    /** Per-adapter scaling of the output dimension: {@code [out]}. */
    protected final Map<String, Tensor> veraLambdaB = new LinkedHashMap<>();
    /** Per-adapter alpha. */
    protected final Map<String, Double> veraAlpha = new LinkedHashMap<>();

    private final LinearImpl baseLayer;
    private final long inFeatures;
    private final long outFeatures;
    private final int r;
    private final double dInitial;

    public VeraLinear(LinearImpl baseLayer, String name, int r, double dInitial) {
        super();
        this.baseLayer = baseLayer;
        this.fullModuleName = name;
        this.inFeatures = baseLayer.weight().size(1);
        this.outFeatures = baseLayer.weight().size(0);
        this.r = r;
        this.dInitial = dInitial <= 0 ? 0.1 : dInitial;
    }

    @Override public Module baseLayer() { return baseLayer; }
    public LinearImpl base() { return baseLayer; }

    /** The frozen random projections currently in use. */
    public Tensor veraA() { return veraA; }
    public Tensor veraB() { return veraB; }
    /** Per-adapter λ_d (the r-dimension scaling): {@code [r]}. */
    public Map<String, Tensor> veraLambdaA() { return veraLambdaA; }
    /** Per-adapter λ_b (the output-dimension scaling): {@code [out]}. */
    public Map<String, Tensor> veraLambdaB() { return veraLambdaB; }

    /**
     * Initialises the shared frozen random projections.
     *
     * <p>They must be <b>identical</b> for every layer of the model — that is
     * the whole point of VeRA. The caller (the {@code VeraModel}) owns them and
     * passes the same tensors to every layer it creates.</p>
     *
     * @param a the {@code [r, in]} projection
     * @param b the {@code [out, r]} projection
     */
    public void initialiseFrozenVectors(Tensor a, Tensor b) {
        this.veraA = a;
        this.veraB = b;
    }

    /**
     * Creates the per-adapter scaling vectors.
     *
     * @param adapterName the adapter's name
     * @param alpha       the scaling numerator
     */
    public void updateLayer(String adapterName, double alpha) {
        this.veraAlpha.put(adapterName, alpha);

        // λ_d: [r], initialised to the small constant d_initial.
        Tensor la = org.bytedeco.pytorch.global.torch.full(
                new long[]{r}, new Scalar(dInitial),
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kFloat())));
        // λ_b: [out], initialised to zero → the adapter starts as a no-op.
        Tensor lb = org.bytedeco.pytorch.global.torch.zeros(
                new long[]{outFeatures},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kFloat())));
        la.set_requires_grad(true);
        lb.set_requires_grad(true);
        register_parameter(AdapterModuleNaming.submoduleName("vera_lambda_d", adapterName), la, true);
        register_parameter(AdapterModuleNaming.submoduleName("vera_lambda_b", adapterName), lb, true);
        veraLambdaA.put(adapterName, la);
        veraLambdaB.put(adapterName, lb);

        this.activeAdapters = new ArrayList<>(java.util.Arrays.asList(adapterName));
        this.merged.put(adapterName, false);
    }

    @Override public List<Module> adapterModules() {
        List<Module> out = new ArrayList<>();
        for (String a : activeAdapters) {
            if (veraLambdaA.containsKey(a)) out.add(new TensorWrapper(veraLambdaA.get(a), "vera_lambda_d." + a));
            if (veraLambdaB.containsKey(a)) out.add(new TensorWrapper(veraLambdaB.get(a), "vera_lambda_b." + a));
        }
        return out;
    }

    @Override public List<String> adapterLayerNames() {
        return new ArrayList<>(java.util.Arrays.asList("vera_lambda_d", "vera_lambda_b"));
    }

    /**
     * The VeRA delta:
     *
     * <pre>
     *   ΔW = (λ_b ⊙ B) · (λ_d ⊙ A)      ∈ R^{out×in}
     * </pre>
     *
     * <p>{@code λ_d ⊙ A} scales the <b>rows</b> of {@code A} (the r
     * dimension) and {@code λ_b ⊙ B} scales the <b>rows</b> of {@code B} (the
     * output dimension).</p>
     */
    @Override public Tensor getDeltaWeight(String adapterName) {
        if (veraA == null || veraB == null || !veraA.defined() || !veraB.defined()) return null;
        Tensor lambdaD = veraLambdaA.get(adapterName);
        Tensor lambdaB = veraLambdaB.get(adapterName);
        if (lambdaD == null || lambdaB == null) return null;

        // The shared projections are allocated with the LARGEST layer's
        // dimensions, so each layer slices down to its own.
        //   vera_A : [r, max_in]  →  [r, in]
        //   vera_B : [max_out, r]  →  [out, r]
        Tensor a = veraA;
        if (a.size(1) != inFeatures) a = a.narrow(1, 0, inFeatures);
        Tensor b = veraB;
        if (b.size(0) != outFeatures) b = b.narrow(0, 0, outFeatures);

        // λ_d ⊙ A : [r, in] × [r, 1]
        Tensor aScaled = a.mul(lambdaD.reshape(new long[]{r, 1}));
        // λ_b ⊙ B : [out, r] × [out, 1]
        Tensor bScaled = b.mul(lambdaB.reshape(new long[]{outFeatures, 1}));
        return org.bytedeco.pytorch.global.torch.mm(bScaled, aScaled);
    }

    /**
     * The forward pass.
     *
     * <pre>
     *   y = base(x) + x · ΔWᵀ
     * </pre>
     */
    @Override public Tensor forward(Tensor input) {
        if (this.disableAdapters) return baseLayer().forward(input);

        Tensor result = baseLayer().forward(input);
        for (String a : activeAdapters) {
            if (merged.getOrDefault(a, false)) continue;
            Tensor delta = getDeltaWeight(a);
            if (delta == null || !delta.defined()) continue;
            result = result.add(matmulLast(input, delta.t()));
        }
        return result;
    }

    @Override
    public void merge(String adapterName, boolean safeMerge) {
        if (merged.getOrDefault(adapterName, false)) return;
        Tensor delta = getDeltaWeight(adapterName);
        if (delta != null && delta.defined()) {
            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                Tensor w = baseLayer.weight();
                boolean rg = false;
                try { rg = w.requires_grad(); } catch (Exception ignored) {}
                if (rg) { try { w.requires_grad_(false); } catch (Exception ignored) {} }
                if (safeMerge) {
                    Tensor cloned = w.clone();
                    cloned.add_(delta);
                    if (cloned.isfinite().all().item_bool()) w.copy_(cloned);
                } else {
                    w.add_(delta);
                }
                if (rg) { try { w.requires_grad_(true); } catch (Exception ignored) {} }
            }
        }
        merged.put(adapterName, true);
    }

    @Override
    public void unmerge(String adapterName) {
        if (!merged.getOrDefault(adapterName, false)) return;
        Tensor delta = getDeltaWeight(adapterName);
        if (delta != null && delta.defined()) {
            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                Tensor w = baseLayer.weight();
                boolean rg = false;
                try { rg = w.requires_grad(); } catch (Exception ignored) {}
                if (rg) { try { w.requires_grad_(false); } catch (Exception ignored) {} }
                w.sub_(delta);
                if (rg) { try { w.requires_grad_(true); } catch (Exception ignored) {} }
            }
        }
        merged.put(adapterName, false);
    }

    /** A batched matmul over the last dimension. */
    protected static Tensor matmulLast(Tensor a, Tensor b) {
        long[] as = a.shape();
        long in = as[as.length - 1];
        long rest = 1;
        for (int i = 0; i < as.length - 1; i++) rest *= as[i];
        Tensor flat = a.reshape(rest, in);
        Tensor out = org.bytedeco.pytorch.global.torch.mm(flat, b);
        long[] outShape = new long[as.length];
        System.arraycopy(as, 0, outShape, 0, as.length - 1);
        outShape[outShape.length - 1] = b.size(1);
        return out.reshape(outShape);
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
