/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft;

import org.bytedeco.pytorch.llm.peft.tuners.TunerLayerRegistry;

/**
 * A tiny probe that reports what the PEFT registries actually contain.
 *
 * <p>Run it as:
 * {@code java -cp "target/classes:$(cat /tmp/cp_pytorch.txt)" \
 *     org.bytedeco.pytorch.llm.peft.PeftRegistryProbe}</p>
 */
public final class PeftRegistryProbe {

    public static void main(String[] args) {
        System.out.println("=== PEFT registry contents ===");
        PeftMethodRegistry reg = PeftMethodRegistry.instance();

        PeftType[] types = {
                PeftType.LORA, PeftType.QLORA, PeftType.ADALORA, PeftType.IA3,
                PeftType.LOHA, PeftType.LOKR, PeftType.OFT, PeftType.BOFT, PeftType.VERA
        };
        int missing = 0;
        for (PeftType t : types) {
            Class<? extends PeftConfig> cfg = reg.configFor(t);
            Class<? extends org.bytedeco.pytorch.llm.peft.tuners.BaseTuner> tuner = reg.tunerFor(t);
            Class<? extends org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer> layer = TunerLayerRegistry.layerFor(t);
            boolean ok = cfg != null && tuner != null && layer != null;
            if (!ok) missing++;
            System.out.printf("  %-10s config=%-14s tuner=%-16s layer=%-16s %s%n",
                    t,
                    cfg == null ? "<MISSING>" : cfg.getSimpleName(),
                    tuner == null ? "<MISSING>" : tuner.getSimpleName(),
                    layer == null ? "<MISSING>" : layer.getSimpleName(),
                    ok ? "OK" : "*** MISSING ***");
        }
        System.out.println();
        if (missing > 0) {
            System.out.printf("%d type(s) missing from the registry%n", missing);
            System.out.println("PEFT REGISTRY = FAILED");
            System.exit(1);
        }
        System.out.println("PEFT REGISTRY = OK");
    }
}
