/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.tuners.adalora;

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
 * Java analog of HuggingFace {@code peft.tuners.adalora.layer.AdaLoraLinear}.
 *
 * <p><b>AdaLoRA</b> (Zhang et al., ICLR 2023) parameterises the LoRA delta
 * with a <b>diagonal rank selector</b>:</p>
 *
 * <pre>
 *   ΔW = B · (E ⊙ A)      E ∈ R^{r}  (diagonal, learned)
 * </pre>
 *
 * <p>The rank allocator ({@link RankAllocator}) periodically inspects the
 * importance of each rank dimension and moves budget between layers, so a
 * single global rank budget is shared adaptively instead of being fixed per
 * layer.</p>
 *
 * <p><b>Why the previous implementation was wrong.</b> It had no
 * {@code forward} at all — an injected AdaLoRA layer contributed nothing to
 * the computation — and its {@code merge}/{@code unmerge} were empty
 * placeholders, so a "merged" AdaLoRA model was byte-for-byte the base
 * model.</p>
 */
public class AdaLoraLinear extends BaseTunerLayer {

    /** Per-adapter LoRA A: {@code [r, in]}. */
    protected final Map<String, Module> loraA = new LinkedHashMap<>();
    /** Per-adapter LoRA B: {@code [out, r]}. */
    protected final Map<String, Module> loraB = new LinkedHashMap<>();
    /** Per-adapter diagonal scaling (the rank selector): {@code [r]}. */
    protected final Map<String, Tensor> loraE = new LinkedHashMap<>();
    /** Per-adapter alpha. */
    protected final Map<String, Double> scaling = new LinkedHashMap<>();
    /** Per-adapter dropout probability. */
    protected final Map<String, Double> loraDropout = new LinkedHashMap<>();
    /** Per-adapter rank. */
    protected final Map<String, Integer> loraRank = new LinkedHashMap<>();
    /** Per-adapter rank-pattern override. */
    protected final Map<String, Integer> rankPattern = new LinkedHashMap<>();

    private final LinearImpl baseLayer;

    public AdaLoraLinear(LinearImpl baseLayer, String name) {
        super();
        this.baseLayer = baseLayer;
        this.fullModuleName = name;
    }

    @Override public Module baseLayer() { return baseLayer; }
    public LinearImpl base() { return baseLayer; }

    /**
     * Creates the adapter's parameters.
     *
     * @param adapterName  the adapter's name
     * @param r            the rank
     * @param alpha        the scaling numerator
     * @param loraDropoutP the dropout probability
     */
    public void updateLayer(String adapterName, int r, double alpha, double loraDropoutP) {
        this.loraRank.put(adapterName, r);
        // AdaLoRA uses the rsLoRA scaling α/√r by default, which keeps the
        // effective learning rate stable as the rank changes over training.
        this.scaling.put(adapterName, alpha / Math.sqrt(r));
        this.loraDropout.put(adapterName, loraDropoutP);

        long inFeatures = baseLayer.weight().size(1);
        long outFeatures = baseLayer.weight().size(0);

        org.bytedeco.pytorch.nn.modules.LinearImpl a = new org.bytedeco.pytorch.nn.modules.LinearImpl(
                new org.bytedeco.pytorch.nn.options.LinearOptions(inFeatures, r).bias(false));
        org.bytedeco.pytorch.nn.modules.LinearImpl b = new org.bytedeco.pytorch.nn.modules.LinearImpl(
                new org.bytedeco.pytorch.nn.options.LinearOptions(r, outFeatures).bias(false));
        AdapterModuleNaming.register(this, "lora_A", adapterName, a);
        AdapterModuleNaming.register(this, "lora_B", adapterName, b);
        loraA.put(adapterName, a);
        loraB.put(adapterName, b);

        // E starts at 1 → the adapter is a no-op at step 0.
        Tensor e = org.bytedeco.pytorch.global.torch.ones(
                new long[]{r},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kFloat())));
        e.set_requires_grad(true);
        register_parameter(AdapterModuleNaming.submoduleName("lora_E", adapterName), e, true);
        loraE.put(adapterName, e);

        // A is Kaiming-initialised, B is zero — the standard LoRA init.
        try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
            org.bytedeco.pytorch.global.torch.normal_(a.weight(), 0.0, Math.sqrt(2.0));
            org.bytedeco.pytorch.global.torch.zeros_(b.weight());
        }

        this.activeAdapters = new ArrayList<>(java.util.Arrays.asList(adapterName));
        this.merged.put(adapterName, false);
    }

    /** The delta: {@code ΔW = B·(E ⊙ A)·s}. */
    @Override public Tensor getDeltaWeight(String adapterName) {
        Tensor aWeight = ((org.bytedeco.pytorch.nn.modules.LinearImpl) loraA.get(adapterName)).weight();
        Tensor bWeight = ((org.bytedeco.pytorch.nn.modules.LinearImpl) loraB.get(adapterName)).weight();
        Tensor e = loraE.get(adapterName);
        // E ⊙ A scales the ROWS of A (the rank dimension).
        Tensor ea = aWeight.mul(e.reshape(new long[]{e.size(0), 1}));
        Tensor delta = org.bytedeco.pytorch.global.torch.mm(bWeight, ea);
        return delta.mul(new Scalar(scaling.get(adapterName)));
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

    @Override public List<Module> adapterModules() {
        List<Module> out = new ArrayList<>();
        for (String a : activeAdapters) {
            if (loraA.containsKey(a)) out.add(loraA.get(a));
            if (loraB.containsKey(a)) out.add(loraB.get(a));
        }
        return out;
    }

    @Override public List<String> adapterLayerNames() {
        return new ArrayList<>(java.util.Arrays.asList("lora_A", "lora_B", "lora_E"));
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

    /** The loraE map (the diagonal scaling per adapter). */
    public Map<String, Tensor> loraE() { return loraE; }
    /** The per-adapter rank. */
    public Map<String, Integer> loraRank() { return loraRank; }
    /** The per-adapter scaling factor. */
    public Map<String, Double> scaling() { return scaling; }
    /** Per-adapter LoRA A: {@code [r, in]}. */
    public Map<String, Module> loraA() { return loraA; }
    /** Per-adapter LoRA B: {@code [out, r]}. */
    public Map<String, Module> loraB() { return loraB; }
}
