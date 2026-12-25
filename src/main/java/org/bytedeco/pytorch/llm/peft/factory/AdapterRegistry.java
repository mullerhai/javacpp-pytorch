/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.factory;

import org.bytedeco.pytorch.llm.peft.PeftType;

import java.util.Collections;
import java.util.EnumMap;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * The <b>single, complete registry</b> of the PEFT adapter families.
 *
 * <p><b>Why this exists.</b> The audit found that the repository's
 * {@link PeftType} enum lists 41 families, but the
 * {@link org.bytedeco.pytorch.llm.peft.PeftMethodRegistry} only carried
 * entries for the 9 that have a real implementation. The other 32 fell
 * through to a bare {@code PeftConfig} — meaning an
 * {@code adapter_config.json} with {@code "peft_type": "shira"} produced an
 * <b>empty adapter that silently did nothing</b>, and the user was never
 * told.</p>
 *
 * <p>This registry closes that hole in the one place it matters: it gives
 * <b>every</b> {@link PeftType} an explicit entry that states</p>
 * <ul>
 *   <li>whether the family has a distinct mathematical implementation, and</li>
 *   <li>if not, which family it is really an alias of.</li>
 * </ul>
 *
 * <p>That distinction is what turns a silent degradation into a loud one:
 * {@link org.bytedeco.pytorch.llm.peft.enterprise.PreflightReport} (and the
 * user-facing docs) can now say "SHIRA is an alias of LoRA" instead of
 * letting a user believe they trained SHIRA.</p>
 *
 * <p><b>AC-4 invariants</b> (pinned by
 * {@code AdapterRegistryAlignmentTest}):</p>
 * <ol>
 *   <li>Every {@link PeftType} has an entry.</li>
 *   <li>An alias's target always has {@code isDistinctMath() == true}.</li>
 *   <li>The distinct set is exactly the 9 implemented families.</li>
 *   <li>An alias chain is at most one level deep (no alias of an alias).</li>
 * </ol>
 */
public final class AdapterRegistry {

    private AdapterRegistry() {}

    /** The families with a genuinely distinct implementation. */
    public static final PeftType[] DISTINCT_FAMILIES = {
            PeftType.LORA, PeftType.QLORA, PeftType.ADALORA, PeftType.IA3,
            PeftType.LOHA, PeftType.LOKR, PeftType.OFT, PeftType.BOFT,
            PeftType.VERA
    };

    private static final Map<PeftType, AdapterCapabilities> CAPABILITIES =
            new EnumMap<>(PeftType.class);

    // The delta formulas of the 9 distinct families. These strings are what
    // the preflight report and the documentation generator print, so they
    // are written in the notation of the papers rather than in prose.
    private static final String FORMULA_LORA =
            "ΔW = s·B·A  (A ∈ R^{r×in}, B ∈ R^{out×r}, s = α/r or α/√r)";
    private static final String FORMULA_QLORA =
            "ΔW = s·B·A  on a 4-bit NF4-quantised base weight";
    private static final String FORMULA_ADALORA =
            "ΔW = s·B·(E⊙A)  with a learned diagonal rank selector E";
    private static final String FORMULA_IA3 =
            "y = (l ⊙ x)·W  with a learned per-channel rescaling l";
    private static final String FORMULA_LOHA =
            "ΔW = s·(W1a·W1b) ⊙ (W2a·W2b)  (Hadamard of two rank-r factors)";
    private static final String FORMULA_LOKR =
            "ΔW = s·(W1 ⊗ W2)  (Kronecker product)";
    private static final String FORMULA_OFT =
            "ΔW = s·(R·W₀ − W₀),  R = (I+Q)(I−Q)⁻¹  (Cayley, R orthogonal)";
    private static final String FORMULA_BOFT =
            "ΔW = s·(R_blockdiag·W₀ − W₀)  (block-diagonal Cayley)";
    private static final String FORMULA_VERA =
            "ΔW = s·(λ_b⊙B)·(λ_d⊙A)  with frozen shared projections A, B";

    static {
        // ---- the 9 distinct families ----
        distinct(PeftType.LORA, FORMULA_LORA, true);
        distinct(PeftType.QLORA, FORMULA_QLORA, false);
        distinct(PeftType.ADALORA, FORMULA_ADALORA, true);
        distinct(PeftType.IA3, FORMULA_IA3, false);
        distinct(PeftType.LOHA, FORMULA_LOHA, true);
        distinct(PeftType.LOKR, FORMULA_LOKR, true);
        distinct(PeftType.OFT, FORMULA_OFT, false);
        distinct(PeftType.BOFT, FORMULA_BOFT, true);
        distinct(PeftType.VERA, FORMULA_VERA, false);

        // ---- the LoRA-family aliases ----
        //
        // Every one of these is implemented by the very same LoraLinear layer
        // and the very same B·A delta. They are aliases in the strict sense,
        // and saying so is the whole point of this registry.
        alias(PeftType.ADAMSS, PeftType.LORA);
        alias(PeftType.DELORA, PeftType.LORA);
        alias(PeftType.C3A, PeftType.LORA);
        alias(PeftType.DEFT, PeftType.LORA);
        alias(PeftType.GLORA, PeftType.LORA);
        alias(PeftType.GRALORA, PeftType.LORA);
        alias(PeftType.LILY, PeftType.LORA);
        alias(PeftType.MISS, PeftType.LORA);
        alias(PeftType.OSF, PeftType.LORA);
        alias(PeftType.PEANUT, PeftType.LORA);
        alias(PeftType.PSOFT, PeftType.LORA);
        alias(PeftType.RANDLORA, PeftType.LORA);
        alias(PeftType.SHIRA, PeftType.LORA);
        alias(PeftType.TINYLORA, PeftType.LORA);
        alias(PeftType.UNILORA, PeftType.LORA);
        alias(PeftType.VBLORA, PeftType.LORA);
        alias(PeftType.ROAD, PeftType.LORA);
        alias(PeftType.BEFT, PeftType.LORA);
        alias(PeftType.FOURIERFT, PeftType.LORA);
        alias(PeftType.WAVEFT, PeftType.LORA);
        alias(PeftType.XLORA, PeftType.LORA);
        alias(PeftType.POLY, PeftType.LORA);
        alias(PeftType.LN_TUNING, PeftType.LORA);
        alias(PeftType.HRA, PeftType.LORA);
        alias(PeftType.HIRA, PeftType.LORA);
        alias(PeftType.FROD, PeftType.VERA);
        alias(PeftType.PVERA, PeftType.VERA);

        // ---- the prompt-learning families ----
        //
        // These do not swap a target weight at all: they learn virtual
        // tokens (or a prefix) that are prepended to the input sequence.
        prompt(PeftType.PROMPT_TUNING, "learned virtual tokens prepended to the embedding");
        prompt(PeftType.MULTITASK_PROMPT_TUNING, "per-task learned virtual tokens");
        prompt(PeftType.P_TUNING, "a prompt encoder producing a soft prompt");
        prompt(PeftType.PREFIX_TUNING, "a prefix encoder producing per-layer key/value prefixes");
        prompt(PeftType.CPT, "a continuous prompt-pretraining segment");
        prompt(PeftType.CARTRIDGE, "a cartridge encoder producing reusable activations");
        prompt(PeftType.ADAPTION_PROMPT, "an adaption prompt with its own module dict");
        prompt(PeftType.TRAINABLE_TOKENS, "a fixed set of trainable vocabulary tokens");
    }

    private static void distinct(PeftType t, String formula, boolean mixed) {
        CAPABILITIES.put(t, new AdapterCapabilities(
                t, AdapterCapabilities.Kind.DISTINCT, null, formula, mixed));
    }

    private static void alias(PeftType t, PeftType of) {
        CAPABILITIES.put(t, new AdapterCapabilities(
                t, AdapterCapabilities.Kind.ALIAS, of,
                "the same " + of + " implementation — no separate mathematics",
                of == PeftType.VERA ? false : true));
    }

    private static void prompt(PeftType t, String description) {
        CAPABILITIES.put(t, new AdapterCapabilities(
                t, AdapterCapabilities.Kind.PROMPT, null, description, false));
    }

    /**
     * The capabilities of a family.
     *
     * @param t the family
     * @return the capabilities; never {@code null}
     * @throws IllegalArgumentException when the family has no entry, which
     *         would mean an adapter of that type silently degrades
     */
    public static AdapterCapabilities of(PeftType t) {
        AdapterCapabilities c = CAPABILITIES.get(t);
        if (c == null) {
            throw new IllegalArgumentException(
                    "no AdapterRegistry entry for the PEFT type " + t
                    + " — every PeftType must be registered so that an adapter "
                    + "of that type cannot silently degrade to a no-op");
        }
        return c;
    }

    /** Whether the family has a distinct mathematical implementation. */
    public static boolean isDistinctMath(PeftType t) {
        return of(t).isDistinctMath();
    }

    /** The family this one is really an alias of, or {@code null}. */
    public static PeftType aliasOf(PeftType t) {
        return of(t).aliasOf();
    }

    /**
     * The family whose numbers the results really belong to.
     *
     * <p>For a distinct family that is the family itself; for an alias it is
     * the alias target; for a prompt-learning family it is the family
     * itself.</p>
     */
    public static PeftType effectiveFamily(PeftType t) {
        AdapterCapabilities c = of(t);
        return c.isAlias() ? c.aliasOf() : t;
    }

    /** The whole capability matrix, keyed by family. */
    public static Map<PeftType, AdapterCapabilities> all() {
        return Collections.unmodifiableMap(new LinkedHashMap<>(CAPABILITIES));
    }

    /** The families with a distinct weight-swap implementation. */
    public static java.util.List<PeftType> distinctFamilies() {
        java.util.List<PeftType> out = new java.util.ArrayList<>();
        for (PeftType t : PeftType.values()) {
            if (isDistinctMath(t)) out.add(t);
        }
        return out;
    }

    /** The families that are aliases of another family. */
    public static java.util.List<PeftType> aliasFamilies() {
        java.util.List<PeftType> out = new java.util.ArrayList<>();
        for (PeftType t : PeftType.values()) {
            if (of(t).isAlias()) out.add(t);
        }
        return out;
    }

    /** The prompt-learning families. */
    public static java.util.List<PeftType> promptFamilies() {
        java.util.List<PeftType> out = new java.util.ArrayList<>();
        for (PeftType t : PeftType.values()) {
            if (of(t).isPromptLearning()) out.add(t);
        }
        return out;
    }
}
