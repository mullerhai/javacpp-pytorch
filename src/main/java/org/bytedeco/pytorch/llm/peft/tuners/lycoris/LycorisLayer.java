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
import org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Base class for the Lycoris family (LoHa / LoKr) of LoRA-like adapters.
 * Holds the per-adapter scaling factor and rank, and provides the shared
 * forward / merge / unmerge template.
 *
 * <p><b>Why the forward pass lives here.</b> The previous implementation had
 * no {@code forward(Tensor)} at all, so a {@link LycorisLayer} that had been
 * successfully injected fell through to LibTorch's native
 * {@code Module::forward} — which knows nothing about the adapter and either
 * throws an opaque vtable error or returns an undefined tensor. The adapter's
 * contribution was therefore <b>silently absent from the forward pass</b>.</p>
 *
 * <p>This class now provides the shared forward template
 * {@code y = base(x) + x · ΔWᵀ}, where {@code ΔW} is whatever the concrete
 * subclass computes in {@link #computeDelta}.</p>
 */
public abstract class LycorisLayer extends BaseTunerLayer {

    /** Per-adapter learned rank. */
    protected final Map<String, Integer> r = new LinkedHashMap<>();
    /** Per-adapter alpha. */
    protected final Map<String, Double> loraAlpha = new LinkedHashMap<>();
    /** Per-adapter scaling factor. */
    protected final Map<String, Double> scaling = new LinkedHashMap<>();

    public Map<String, Integer> r() { return r; }
    public Map<String, Double> loraAlpha() { return loraAlpha; }
    public Map<String, Double> scaling() { return scaling; }

    /**
     * Creates the adapter's parameters for one adapter.
     *
     * @param adapterName  the adapter's name
     * @param r            the rank
     * @param alpha        the scaling numerator
     * @param useRslora    whether to use the rsLoRA scaling {@code α/√r}
     * @param loraDropoutP the dropout probability (unused by the Lycoris family)
     * @param initWeights  whether to initialise the parameters
     */
    public abstract void updateLayer(String adapterName, int r, double alpha, boolean useRslora,
                                     double loraDropoutP, boolean initWeights);

    @Override public Tensor getDeltaWeight(String adapterName) {
        return computeDelta(adapterName);
    }

    /** Subclasses implement the actual delta formula (Hadamard product for LoHa,
     *  Kronecker product for LoKr, etc.). */
    public abstract Tensor computeDelta(String adapterName);

    /**
     * The forward pass.
     *
     * <pre>
     *   y = base(x) + x · ΔWᵀ
     * </pre>
     *
     * <p>When the adapter has been merged into the base weight the delta is
     * already baked in, so the base forward alone is correct.</p>
     */
    @Override
    public Tensor forward(Tensor input) {
        if (this.disableAdapters) return baseLayer().forward(input);

        Tensor result = baseLayer().forward(input);
        for (String a : activeAdapters) {
            if (merged.getOrDefault(a, false)) continue;
            Tensor delta = computeDelta(a);
            if (delta == null || !delta.defined()) continue;
            result = result.add(matmulLast(input, delta.t()));
        }
        return result;
    }

    /** A batched matmul over the last dimension: {@code [.., m] × [m, n] → [.., n]}. */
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

    /**
     * Merge the adapter's delta into the base weight.
     *
     * <p>The previous implementation was a placeholder no-op, which meant the
     * "merged model" exported by {@code MergedModelExporter} was byte-for-byte
     * the base model — the adapter was <b>silently discarded</b>.</p>
     */
    @Override
    public void merge(String adapterName, boolean safeMerge) {
        if (merged.getOrDefault(adapterName, false)) return;
        Tensor delta = computeDelta(adapterName);
        LinearImpl base = baseLinear();
        if (delta != null && delta.defined() && base != null) {
            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                Tensor w = base.weight();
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
        Tensor delta = computeDelta(adapterName);
        LinearImpl base = baseLinear();
        if (delta != null && delta.defined() && base != null) {
            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                Tensor w = base.weight();
                boolean rg = false;
                try { rg = w.requires_grad(); } catch (Exception ignored) {}
                if (rg) { try { w.requires_grad_(false); } catch (Exception ignored) {} }
                w.sub_(delta);
                if (rg) { try { w.requires_grad_(true); } catch (Exception ignored) {} }
            }
        }
        merged.put(adapterName, false);
    }

    /** The base linear, or {@code null} when the subclass does not wrap one. */
    protected LinearImpl baseLinear() { return null; }
}
