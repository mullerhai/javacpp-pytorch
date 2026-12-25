/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.tuners.lycoris;

import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.llm.peft.LoKrConfig;
import org.bytedeco.pytorch.llm.peft.PeftConfig;
import org.bytedeco.pytorch.llm.peft.PeftType;
import org.bytedeco.pytorch.llm.peft.tuners.BaseTuner;
import org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer;

import java.util.Map;

/**
 * Java analog of HuggingFace {@code peft.tuners.lokr.LokrModel}.
 *
 * <p><b>Why this used to be broken.</b> The inherited
 * {@code _createNewLayer} returned {@code null}, so <b>no</b> layer was ever
 * replaced: the adapter was registered in the config, the user was told the
 * injection succeeded, and the model trained with <b>zero</b> adapter
 * parameters. Every reported LoKr number was a plain fine-tune.</p>
 */
public class LoKrModel extends BaseTuner {

    public LoKrModel(Module model, Map<String, PeftConfig> configs, String adapterName) {
        super(model, configs, adapterName, "lokr_");
    }

    public LoKrModel(Module model, LoKrConfig config, String adapterName) {
        super(model, singleConfigMap(config), adapterName, "lokr_");
    }

    @SuppressWarnings("unchecked")
    private static Map<String, PeftConfig> singleConfigMap(LoKrConfig config) {
        Map<String, PeftConfig> m = new java.util.LinkedHashMap<>();
        m.put("default", config);
        return m;
    }

    @Override
    protected BaseTunerLayer _createNewLayer(PeftConfig cfg, String adapterName,
                                              String targetName, Module target) {
        LoKrConfig config = (LoKrConfig) cfg;
        if (!(target instanceof LinearImpl)) return null;
        LoKrLinear layer = new LoKrLinear((LinearImpl) target, targetName);
        layer.updateLayerWithFactorisation(adapterName, config.r(), config.alpha(), false,
                config.initWeights(), config.decomposeBoth(), config.decomposeFactor());
        return layer;
    }

    @Override public PeftType peftType() { return PeftType.LOKR; }
}
