/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.tuners.lycoris;

import org.bytedeco.pytorch.llm.peft.LoHaConfig;
import org.bytedeco.pytorch.llm.peft.LoKrConfig;
import org.bytedeco.pytorch.llm.peft.PeftMethodRegistry;
import org.bytedeco.pytorch.llm.peft.PeftType;
import org.bytedeco.pytorch.llm.peft.tuners.TunerLayerRegistry;

/**
 * Static initialiser that wires the Lycoris family (LoHa / LoKr) into the
 * global {@link PeftMethodRegistry} and {@link TunerLayerRegistry}.
 *
 * <p><b>Why this matters.</b> Before this existed, {@code PeftType.LOHA} and
 * {@code PeftType.LOKR} had no entry in the registry, so
 * {@code PeftMethodRegistry.fromDict} fell back to a bare {@link
 * org.bytedeco.pytorch.llm.peft.PeftConfig} and
 * {@code PeftTypeMappings.tuner(...)} returned {@code null} — loading a
 * LoHa/LoKr adapter directory produced an <b>empty</b> adapter that silently
 * did nothing.</p>
 */
public final class LycorisRegistry {
    private LycorisRegistry() {}

    static {
        PeftMethodRegistry.instance().register(
                PeftType.LOHA,
                LoHaConfig.class,
                LoHaModel.class,
                /*prefix=*/"hada_",
                /*mixed=*/true);
        PeftMethodRegistry.instance().register(
                PeftType.LOKR,
                LoKrConfig.class,
                LoKrModel.class,
                /*prefix=*/"lokr_",
                /*mixed=*/true);

        TunerLayerRegistry.registerLayer(PeftType.LOHA, LoHaLinear.class);
        TunerLayerRegistry.registerLayer(PeftType.LOKR, LoKrLinear.class);
    }
}
