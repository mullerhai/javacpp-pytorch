/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.tuners.oft;

import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.llm.peft.OFTConfig;
import org.bytedeco.pytorch.llm.peft.PeftConfig;
import org.bytedeco.pytorch.llm.peft.PeftType;
import org.bytedeco.pytorch.llm.peft.tuners.BaseTuner;
import org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer;

import java.util.Map;

/**
 * Java analog of HuggingFace {@code peft.tuners.oft.OftModel} / {@code BoftModel}.
 *
 * <p><b>Why this used to be broken.</b> The inherited
 * {@code _createNewLayer} returned {@code null}, so <b>no</b> layer was ever
 * replaced: the adapter was registered in the config, the user was told the
 * injection succeeded, and the model trained with <b>zero</b> adapter
 * parameters. Every reported OFT number was a plain fine-tune.</p>
 */
public class OftModel extends BaseTuner {

    /** Whether this model injects block-diagonal OFT (BOFT) instead of plain OFT. */
    private final boolean isBoft;

    public OftModel(Module model, Map<String, PeftConfig> configs, String adapterName) {
        super(model, configs, adapterName, "oft_");
        this.isBoft = false;
    }

    public OftModel(Module model, Map<String, PeftConfig> configs, String adapterName, boolean isBoft) {
        super(model, configs, adapterName, isBoft ? "boft_" : "oft_");
        this.isBoft = isBoft;
    }

    public OftModel(Module model, OFTConfig config, String adapterName) {
        super(model, java.util.Collections.singletonMap("default", (PeftConfig) config),
                adapterName, "oft_");
        this.isBoft = false;
    }

    @Override
    protected BaseTunerLayer _createNewLayer(PeftConfig cfg, String adapterName,
                                              String targetName, Module target) {
        OFTConfig config = (OFTConfig) cfg;
        if (!(target instanceof LinearImpl)) return null;
        OftLinear layer = new OftLinear((LinearImpl) target, targetName,
                config.blockSize(), isBoft);
        // The OFT rank and the block size are mutually exclusive in the
        // upstream API: r × block_size = in_features. The config carries the
        // rank; the block size is derived from it when it is not given.
        int rank = config.rank();
        int blockSize = config.blockSize();
        layer.updateLayer(adapterName, rank, 1.0, blockSize,
                config.useOftConstraint(), config.coftScale(), true);
        return layer;
    }

    @Override public PeftType peftType() { return isBoft ? PeftType.BOFT : PeftType.OFT; }
}
