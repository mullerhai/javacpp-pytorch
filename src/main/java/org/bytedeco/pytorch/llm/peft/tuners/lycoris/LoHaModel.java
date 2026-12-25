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
import org.bytedeco.pytorch.llm.peft.LoHaConfig;
import org.bytedeco.pytorch.llm.peft.PeftConfig;
import org.bytedeco.pytorch.llm.peft.PeftType;
import org.bytedeco.pytorch.llm.peft.tuners.BaseTuner;
import org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer;

import java.util.Map;

/**
 * Java analog of HuggingFace {@code peft.tuners.lycoris.LycorisModel} for LoHa.
 *
 * <p><b>Why this used to be broken.</b> The inherited
 * {@code _createNewLayer} returned {@code null}, so <b>no</b> layer was ever
 * replaced: the adapter was registered in the config, the user was told the
 * injection succeeded, and the model trained with <b>zero</b> adapter
 * parameters. Every reported LoHa number was a plain fine-tune.</p>
 */
public class LoHaModel extends BaseTuner {

    public LoHaModel(Module model, Map<String, PeftConfig> configs, String adapterName) {
        super(model, configs, adapterName, "hada_");
    }

    public LoHaModel(Module model, LoHaConfig config, String adapterName) {
        super(model, singleConfigMap(config), adapterName, "hada_");
    }

    @SuppressWarnings("unchecked")
    private static Map<String, PeftConfig> singleConfigMap(LoHaConfig config) {
        Map<String, PeftConfig> m = new java.util.LinkedHashMap<>();
        m.put("default", config);
        return m;
    }

    @Override
    protected BaseTunerLayer _createNewLayer(PeftConfig cfg, String adapterName,
                                              String targetName, Module target) {
        LoHaConfig config = (LoHaConfig) cfg;
        if (!(target instanceof LinearImpl)) return null;
        LoHaLinear layer = new LoHaLinear((LinearImpl) target, targetName);
        layer.updateLayer(adapterName, config.r(), config.alpha(), false,
                config.dropout(), config.initWeights());
        return layer;
    }

    @Override public PeftType peftType() { return PeftType.LOHA; }
}
