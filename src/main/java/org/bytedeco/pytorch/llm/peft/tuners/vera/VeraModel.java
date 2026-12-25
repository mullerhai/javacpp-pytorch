/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.tuners.vera;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict;
import org.bytedeco.pytorch.llm.peft.PeftConfig;
import org.bytedeco.pytorch.llm.peft.PeftType;
import org.bytedeco.pytorch.llm.peft.VeraConfig;
import org.bytedeco.pytorch.llm.peft.tuners.BaseTuner;
import org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer;

import java.util.Map;

/**
 * Java analog of HuggingFace {@code peft.tuners.vera.VeraModel}.
 *
 * <p>Wraps Linear targets in {@link VeraLinear}. The frozen random projections
 * ({@code vera_A}, {@code vera_B}) are created <b>once</b> and shared by every
 * adapter on every target layer — that sharing is VeRA's entire premise, so
 * it must not be re-randomised per layer.</p>
 *
 * <p><b>Projection shapes.</b> Because the projections are shared, they must
 * be large enough for the <b>largest</b> layer they will be applied to. The
 * model therefore scans its targets first and allocates:</p>
 *
 * <pre>
 *   vera_A : [r, max_in_features]
 *   vera_B : [max_out_features, r]
 * </pre>
 *
 * <p>Each layer then slices the projection down to its own dimensions — the
 * same trick HF uses.</p>
 *
 * <p><b>Why this used to be broken.</b> The inherited
 * {@code _createNewLayer} returned {@code null}, so <b>no</b> layer was ever
 * replaced: the adapter was registered in the config, the user was told the
 * injection succeeded, and the model trained with <b>zero</b> adapter
 * parameters. Every reported VeRA number was a plain fine-tune.</p>
 */
public class VeraModel extends BaseTuner {

    /** The frozen random projections, shared by every layer. */
    private Tensor veraA;
    private Tensor veraB;

    public VeraModel(Module model, Map<String, PeftConfig> configs, String adapterName) {
        super(model, configs, adapterName, "vera_");
    }

    public VeraModel(Module model, VeraConfig config, String adapterName) {
        super(model, java.util.Collections.singletonMap("default", (PeftConfig) config),
                adapterName, "vera_");
    }

    @Override
    protected BaseTunerLayer _createNewLayer(PeftConfig cfg, String adapterName,
                                              String targetName, Module target) {
        VeraConfig config = (VeraConfig) cfg;
        if (!(target instanceof LinearImpl)) return null;
        VeraLinear layer = new VeraLinear((LinearImpl) target, targetName,
                config.r(), config.dInitial());

        // The shared projections must be identical across every layer, so they
        // are allocated once (on the first layer) with the largest dimensions
        // seen and reused afterwards.
        if (veraA == null || veraB == null) {
            long[] dims = maxLinearDims();
            int r = config.r();
            veraA = org.bytedeco.pytorch.global.torch.randn(
                    new long[]{r, dims[0]},
                    new org.bytedeco.pytorch.TensorOptions()
                            .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.kFloat())));
            veraB = org.bytedeco.pytorch.global.torch.randn(
                    new long[]{dims[1], r},
                    new org.bytedeco.pytorch.TensorOptions()
                            .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.kFloat())));
            veraA.set_requires_grad(false);
            veraB.set_requires_grad(false);
        }
        layer.initialiseFrozenVectors(veraA, veraB);
        layer.updateLayer(adapterName, config.alpha());
        return layer;
    }

    /**
     * The largest {@code [in_features, out_features]} among the model's
     * linear layers.
     */
    private long[] maxLinearDims() {
        long maxIn = 1, maxOut = 1;
        StringSharedModuleDict nm = model.named_modules();
        org.bytedeco.pytorch.StringVector keys = nm.keys();
        long n = keys.size();
        for (long i = 0; i < n; i++) {
            org.bytedeco.javacpp.BytePointer bp = keys.get(i);
            if (bp == null || bp.isNull()) continue;
            String k = bp.getString();
            if (k == null || k.isEmpty()) continue;
            Module m = org.bytedeco.pytorch.nn.ModuleAsHelper.recover(nm.get(k));
            if (m instanceof LinearImpl lin) {
                maxIn = Math.max(maxIn, lin.weight().size(1));
                maxOut = Math.max(maxOut, lin.weight().size(0));
            }
        }
        return new long[]{maxIn, maxOut};
    }

    /** The frozen random projections actually in use. */
    public Tensor sharedA() { return veraA; }
    public Tensor sharedB() { return veraB; }

    @Override public PeftType peftType() { return PeftType.VERA; }
}
