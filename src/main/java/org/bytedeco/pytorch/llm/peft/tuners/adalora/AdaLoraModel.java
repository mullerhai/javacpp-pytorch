/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.tuners.adalora;

import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.PeftConfig;
import org.bytedeco.pytorch.llm.peft.PeftType;
import org.bytedeco.pytorch.llm.peft.tuners.BaseTuner;
import org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer;

import java.util.Map;

/**
 * Java analog of HuggingFace {@code peft.tuners.adalora.AdaLoraModel}.
 *
 * <p>Wraps Linear targets in {@link AdaLoraLinear}, which adds the diagonal
 * rank selector {@code E} on top of the standard LoRA factors. The
 * {@link RankAllocator} then redistributes the rank budget across layers
 * during training.</p>
 *
 * <p><b>Why this used to be broken.</b> The inherited
 * {@code _createNewLayer} returned {@code null}, so <b>no</b> layer was ever
 * replaced: the adapter was registered in the config, the user was told the
 * injection succeeded, and the model trained with <b>zero</b> adapter
 * parameters. Every reported AdaLoRA number was a plain fine-tune.</p>
 */
public class AdaLoraModel extends BaseTuner {

    public AdaLoraModel(Module model, Map<String, PeftConfig> configs, String adapterName) {
        super(model, configs, adapterName, "lora_");
    }

    public AdaLoraModel(Module model, LoraConfig config, String adapterName) {
        super(model, java.util.Collections.singletonMap("default", (PeftConfig) config),
                adapterName, "lora_");
    }

    @Override
    protected BaseTunerLayer _createNewLayer(PeftConfig cfg, String adapterName,
                                              String targetName, Module target) {
        if (!(target instanceof LinearImpl)) return null;
        LoraConfig config = (LoraConfig) cfg;
        AdaLoraLinear layer = new AdaLoraLinear((LinearImpl) target, targetName);
        int rank = config.effectiveRank(targetName);
        double alpha = config.effectiveAlpha(targetName);
        layer.updateLayer(adapterName, rank, alpha, config.dropout());
        return layer;
    }

    @Override public PeftType peftType() { return PeftType.ADALORA; }
}
