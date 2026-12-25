/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.tuners.adalora;

import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.PeftMethodRegistry;
import org.bytedeco.pytorch.llm.peft.PeftType;
import org.bytedeco.pytorch.llm.peft.tuners.TunerLayerRegistry;

/**
 * Static initialiser that wires the AdaLoRA family into the global
 * {@link PeftMethodRegistry} and {@link TunerLayerRegistry}.
 */
public final class AdaLoraRegistry {
    private AdaLoraRegistry() {}

    static {
        PeftMethodRegistry.instance().register(
                PeftType.ADALORA,
                LoraConfig.class,
                AdaLoraModel.class,
                /*prefix=*/"lora_",
                /*mixed=*/true);

        TunerLayerRegistry.registerLayer(PeftType.ADALORA, AdaLoraLinear.class);
    }
}
