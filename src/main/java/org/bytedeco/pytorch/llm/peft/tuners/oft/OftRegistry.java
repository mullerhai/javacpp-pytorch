/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.tuners.oft;

import org.bytedeco.pytorch.llm.peft.OFTConfig;
import org.bytedeco.pytorch.llm.peft.PeftMethodRegistry;
import org.bytedeco.pytorch.llm.peft.PeftType;
import org.bytedeco.pytorch.llm.peft.tuners.TunerLayerRegistry;

/**
 * Static initialiser that wires the OFT family (OFT / BOFT) into the global
 * {@link PeftMethodRegistry} and {@link TunerLayerRegistry}.
 */
public final class OftRegistry {
    private OftRegistry() {}

    static {
        PeftMethodRegistry.instance().register(
                PeftType.OFT,
                OFTConfig.class,
                OftModel.class,
                /*prefix=*/"oft_",
                /*mixed=*/true);
        PeftMethodRegistry.instance().register(
                PeftType.BOFT,
                OFTConfig.class,
                OftModel.class,
                /*prefix=*/"boft_",
                /*mixed=*/false);

        TunerLayerRegistry.registerLayer(PeftType.OFT, OftLinear.class);
        TunerLayerRegistry.registerLayer(PeftType.BOFT, BoftLinear.class);
    }
}
