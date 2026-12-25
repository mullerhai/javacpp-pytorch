/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.tuners.vera;

import org.bytedeco.pytorch.llm.peft.PeftMethodRegistry;
import org.bytedeco.pytorch.llm.peft.PeftType;
import org.bytedeco.pytorch.llm.peft.VeraConfig;
import org.bytedeco.pytorch.llm.peft.tuners.TunerLayerRegistry;

/**
 * Static initialiser that wires the VeRA family into the global
 * {@link PeftMethodRegistry} and {@link TunerLayerRegistry}.
 */
public final class VeraRegistry {
    private VeraRegistry() {}

    static {
        PeftMethodRegistry.instance().register(
                PeftType.VERA,
                VeraConfig.class,
                VeraModel.class,
                /*prefix=*/"vera_",
                /*mixed=*/false);

        TunerLayerRegistry.registerLayer(PeftType.VERA, VeraLinear.class);
    }
}
