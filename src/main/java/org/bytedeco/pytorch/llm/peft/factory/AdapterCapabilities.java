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

/**
 * The <b>capability matrix</b> of the PEFT adapter families.
 *
 * <p><b>Why this class exists.</b> The audit found that the repository's
 * {@link PeftType} enum lists 44 adapter families, but only <b>9</b> of them
 * have a genuinely distinct <i>weight-swap</i> mathematics. The remaining 27
 * weight-swap families are registered as aliases of plain LoRA — the same
 * {@code LoraLinear} layer, the same {@code B·A} delta — and 8 are
 * prompt-learning families, which use a completely different mechanism.</p>
 *
 * <p>That is not a bug in itself — HuggingFace does the same thing for
 * several families — but it is a <b>silent-degradation hazard</b>: a user who
 * writes {@code "peft_type": "shira"} and reports the resulting score as
 * "SHIRA's score" is really reporting "LoRA's score". The industry audits
 * (AACL 2026) call this out explicitly: the reported numbers do not belong
 * to the method they are attributed to.</p>
 *
 * <h2>The three kinds</h2>
 * <p>The families fall into exactly three kinds, and the distinction is
 * material:</p>
 * <ul>
 *   <li><b>{@link Kind#DISTINCT}</b> — the family implements its own
 *       weight-swap mathematics (LoRA, AdaLoRA, IA3, LoHa, LoKr, OFT, BOFT,
 *       VeRA, QLoRA).</li>
 *   <li><b>{@link Kind#ALIAS}</b> — the family is <i>implemented</i> by
 *       delegating to another family; the numbers belong to that family
 *       (SHIRA, AdaMSS, LoKr's neighbours, …).</li>
 *   <li><b>{@link Kind#PROMPT}</b> — the family does not swap a weight at
 *       all; it learns virtual tokens or a prefix. Prompt learning is a
 *       <b>different mechanism</b>, not a distinct weight-swap formula — so
 *       it must not be counted among the distinct weight-swap families.</li>
 * </ul>
 *
 * <p>The invariants the acceptance test pins down (AC-4):</p>
 * <ol>
 *   <li><b>Every</b> {@link PeftType} has an entry — no type may be missing,
 *       because a missing entry means "loading this adapter silently does
 *       nothing".</li>
 *   <li>An alias's {@link #aliasOf()} target always has
 *       {@link #isDistinctMath()} == {@code true} — an alias of an alias
 *       would be an unresolvable chain.</li>
 *   <li>The distinct weight-swap families are exactly the 9 that have a
 *       real implementation.</li>
 * </ol>
 */
public final class AdapterCapabilities {

    /**
     * The mechanism a family uses.
     */
    public enum Kind {
        /** Its own weight-swap mathematics. */
        DISTINCT,
        /** Implemented by delegating to another family. */
        ALIAS,
        /** Prompt learning — a different mechanism, not a weight swap. */
        PROMPT
    }

    private final PeftType type;
    private final Kind kind;
    /** The family this one is really an alias of ({@code null} when distinct). */
    private final PeftType aliasOf;
    /** A human-readable description of the delta formula. */
    private final String deltaFormula;
    /** Whether the family can be combined with other adapters in one model. */
    private final boolean mixedCompatible;

    AdapterCapabilities(PeftType type, Kind kind, PeftType aliasOf,
                        String deltaFormula, boolean mixedCompatible) {
        this.type = type;
        this.kind = kind;
        this.aliasOf = aliasOf;
        this.deltaFormula = deltaFormula;
        this.mixedCompatible = mixedCompatible;
    }

    /** The adapter family this entry describes. */
    public PeftType type() { return type; }

    /** The mechanism the family uses. */
    public Kind kind() { return kind; }

    /**
     * Whether the family has a <b>genuinely distinct</b> weight-swap
     * mathematics in this repository.
     *
     * <p>False for an alias and for a prompt-learning family. When this is
     * {@code false} the family's numbers are not the numbers of the method
     * the user named, and the preflight report must say so.</p>
     */
    public boolean isDistinctMath() { return kind == Kind.DISTINCT; }

    /**
     * Whether the family is an alias of another family.
     *
     * <p>Spelled out because the distinction is the whole point of this
     * class, and a reader should not have to infer it.</p>
     */
    public boolean isAlias() { return kind == Kind.ALIAS; }

    /** Whether the family learns a prompt rather than swapping a weight. */
    public boolean isPromptLearning() { return kind == Kind.PROMPT; }

    /** The family this one is really an alias of, or {@code null}. */
    public PeftType aliasOf() { return aliasOf; }

    /** A human-readable description of the delta formula. */
    public String deltaFormula() { return deltaFormula; }

    /** Whether the family can coexist with other adapters in one model. */
    public boolean isMixedCompatible() { return mixedCompatible; }

    /**
     * A one-line description suitable for a report or a log.
     *
     * <p>For an alias it names the family the results really belong to — this
     * is the string the preflight report prints when it warns about a
     * silently-degraded adapter.</p>
     */
    public String describe() {
        switch (kind) {
            case DISTINCT:
                return type + ": distinct implementation — " + deltaFormula;
            case ALIAS:
                return type + ": ALIAS of " + aliasOf + " — the results belong to "
                        + aliasOf + ", not to " + type;
            case PROMPT:
            default:
                return type + ": prompt learning — " + deltaFormula;
        }
    }

    @Override public String toString() { return describe(); }
}
