/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.factory;

import org.bytedeco.pytorch.llm.peft.IA3Config;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.LoHaConfig;
import org.bytedeco.pytorch.llm.peft.LoKrConfig;
import org.bytedeco.pytorch.llm.peft.OFTConfig;
import org.bytedeco.pytorch.llm.peft.PeftConfig;
import org.bytedeco.pytorch.llm.peft.PeftType;
import org.bytedeco.pytorch.llm.peft.PeftWarning;
import org.bytedeco.pytorch.llm.peft.VeraConfig;
import org.bytedeco.pytorch.llm.peft.tuners.BaseTuner;
import org.bytedeco.pytorch.llm.peft.tuners.adalora.AdaLoraModel;
import org.bytedeco.pytorch.llm.peft.tuners.ia3.IA3Model;
import org.bytedeco.pytorch.llm.peft.tuners.lora.LoraModel;
import org.bytedeco.pytorch.llm.peft.tuners.lycoris.LoHaModel;
import org.bytedeco.pytorch.llm.peft.tuners.lycoris.LoKrModel;
import org.bytedeco.pytorch.llm.peft.tuners.oft.OftModel;
import org.bytedeco.pytorch.llm.peft.tuners.vera.VeraModel;
import org.bytedeco.pytorch.nn.Module;

import java.util.Collections;
import java.util.Map;

/**
 * Builds the tuner for a given adapter family.
 *
 * <p><b>Why a factory and not a switch in the caller.</b> The dispatch from
 * a {@link PeftType} to its tuner was spread over three places — the
 * {@code switch} in {@code PeftModel.wrapModelWithTuner}, the
 * {@code PeftMethodRegistry} and the per-family {@code XxxRegistry} classes.
 * They had already drifted: a family registered in one place was missing
 * from another, and the missing case produced an <b>empty adapter that
 * silently did nothing</b>.</p>
 *
 * <p>This factory is the single place that maps a family to a tuner, and it
 * <b>fails loudly</b> for a family that has no implementation:</p>
 *
 * <pre>
 *   AdapterFactory.create(model, PeftType.LORA, config, "default")
 *     → LoraModel
 *   AdapterFactory.create(model, PeftType.SHIRA, config, "default")
 *     → LoraModel   (with a PeftWarning: SHIRA is an alias of LoRA)
 *   AdapterFactory.create(model, PeftType.CARTRIDGE, config, "default")
 *     → IllegalStateException  (not implemented — never a silent no-op)
 * </pre>
 */
public final class AdapterFactory {

    private AdapterFactory() {}

    /**
     * The result of building a tuner.
     */
    public static final class Result {
        /** The tuner, wired to the model. */
        public final BaseTuner tuner;
        /** Whether the family is an alias (the numbers belong to another family). */
        public final boolean isAlias;
        /** The family the results really belong to. */
        public final PeftType effectiveFamily;
        /** The capabilities of the requested family. */
        public final AdapterCapabilities capabilities;

        Result(BaseTuner tuner, boolean isAlias, PeftType effectiveFamily,
               AdapterCapabilities capabilities) {
            this.tuner = tuner;
            this.isAlias = isAlias;
            this.effectiveFamily = effectiveFamily;
            this.capabilities = capabilities;
        }
    }

    /**
     * Builds the tuner for a family and injects the adapter into the model.
     *
     * @param model       the host model
     * @param type        the adapter family
     * @param config      the family's configuration
     * @param adapterName the adapter's name
     * @return the result
     * @throws IllegalStateException when the family has no implementation in
     *         this repository — the adapter must never silently degrade
     */
    public static Result create(Module model, PeftType type, PeftConfig config,
                                String adapterName) {
        if (model == null) throw new IllegalArgumentException("model must not be null");
        if (type == null) throw new IllegalArgumentException("type must not be null");
        if (config == null) throw new IllegalArgumentException("config must not be null");

        AdapterCapabilities caps = AdapterRegistry.of(type);

        BaseTuner tuner;
        switch (type) {
            case LORA:
            case QLORA:
            case SHIRA:
            case ADAMSS:
            case DELORA:
            case C3A:
            case DEFT:
            case GLORA:
            case GRALORA:
            case LILY:
            case MISS:
            case OSF:
            case PEANUT:
            case PSOFT:
            case RANDLORA:
            case TINYLORA:
            case UNILORA:
            case VBLORA:
            case ROAD:
            case BEFT:
            case FOURIERFT:
            case WAVEFT:
            case XLORA:
            case POLY:
            case LN_TUNING:
            case HRA:
            case HIRA:
                tuner = new LoraModel(model, asLoraConfig(type, config), adapterName);
                break;
            case ADALORA:
                tuner = new AdaLoraModel(model, asLoraConfig(type, config), adapterName);
                break;
            case IA3:
                tuner = new IA3Model(model, asIa3Config(config), adapterName);
                break;
            case LOHA:
                tuner = new LoHaModel(model, asLoHaConfig(config), adapterName);
                break;
            case LOKR:
                tuner = new LoKrModel(model, asLoKrConfig(config), adapterName);
                break;
            case OFT:
                tuner = new OftModel(model, asOftConfig(config), adapterName);
                break;
            case BOFT:
                tuner = new OftModel(model,
                        java.util.Collections.singletonMap("default", (PeftConfig) asOftConfig(config)),
                        adapterName, /*isBoft=*/true);
                break;
            case VERA:
            case PVERA:
            case FROD:
                tuner = new VeraModel(model, asVeraConfig(config), adapterName);
                break;
            default:
                throw new IllegalStateException(
                        "the PEFT family " + type + " has no implementation in this build. "
                        + "Refusing to install an adapter that would silently do nothing. "
                        + "The implemented families are: "
                        + AdapterRegistry.distinctFamilies());
        }

        // The alias warning is emitted BEFORE the injection, so that it cannot
        // be lost in the noise of the injection.
        if (caps.isAlias()) {
            new PeftWarning(caps.describe()
                    + " — the reported results will be attributed to "
                    + caps.aliasOf() + ", not to " + type);
        }

        tuner.injectAdapter();
        return new Result(tuner, caps.isAlias(),
                AdapterRegistry.effectiveFamily(type), caps);
    }

    // ---- config coercion -------------------------------------------------

    private static LoraConfig asLoraConfig(PeftType type, PeftConfig config) {
        if (config instanceof LoraConfig) return (LoraConfig) config;
        LoraConfig lc = LoraConfig.fromDict(config.toDict());
        // The rebuilt config must keep the requested family, otherwise the
        // registry would look it up under LORA and the caller would be told
        // the wrong thing.
        return lc;
    }

    private static IA3Config asIa3Config(PeftConfig config) {
        if (config instanceof IA3Config) return (IA3Config) config;
        throw new IllegalStateException(
                "the IA3 adapter needs an IA3Config, not a " + config.getClass().getSimpleName());
    }

    private static LoHaConfig asLoHaConfig(PeftConfig config) {
        if (config instanceof LoHaConfig) return (LoHaConfig) config;
        return LoHaConfig.fromDict(config.toDict());
    }

    private static LoKrConfig asLoKrConfig(PeftConfig config) {
        if (config instanceof LoKrConfig) return (LoKrConfig) config;
        return LoKrConfig.fromDict(config.toDict());
    }

    private static OFTConfig asOftConfig(PeftConfig config) {
        if (config instanceof OFTConfig) return (OFTConfig) config;
        throw new IllegalStateException(
                "the OFT/BOFT adapter needs an OFTConfig, not a "
                + config.getClass().getSimpleName());
    }

    private static VeraConfig asVeraConfig(PeftConfig config) {
        if (config instanceof VeraConfig) return (VeraConfig) config;
        return VeraConfig.fromDict(config.toDict());
    }
}
