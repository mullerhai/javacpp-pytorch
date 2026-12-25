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
import org.bytedeco.pytorch.llm.peft.PeftWarning;

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * The alignment test for the {@link AdapterRegistry} / {@link AdapterCapabilities}
 * pair and for the warning-recording mechanism.
 *
 * <p>It pins down the acceptance criteria:</p>
 * <ul>
 *   <li><b>AC-4</b> — every {@link PeftType} has an explicit registry entry,
 *       an alias's target always has a distinct implementation, and the
 *       distinct set is exactly the 9 implemented families.</li>
 *   <li><b>AC-6</b> — a degradation recorded by the adapter layer is
 *       <b>observable</b>: it is not thrown away at the point of creation.</li>
 * </ul>
 */
public final class AdapterRegistryAlignmentTest {

    private static int checks = 0;
    private static int failures = 0;

    public static void main(String[] args) {
        everyPeftTypeHasAnEntry();
        distinctSetIsExactlyTheImplementedFamilies();
        aliasChainsAreOneLevelDeep();
        aliasesResolveToADistinctFamily();
        promptFamiliesAreNotDistinctWeightSwaps();
        descriptionsNameTheRealFamily();
        unknownTypeIsRejected();
        warningsAreRecordedNotDiscarded();
        warningsAreDrained();
        warningsDoNotBreakTheCaller();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("ADAPTER REGISTRY = FAILED");
            System.exit(1);
        }
        System.out.println("ADAPTER REGISTRY = OK");
    }

    // =====================================================================

    /**
     * AC-4: every {@link PeftType} has an entry.
     *
     * <p>A missing entry means an adapter of that type would silently
     * degrade — which is the bug the registry exists to prevent.</p>
     */
    private static void everyPeftTypeHasAnEntry() {
        System.out.println("=== every PeftType has a registry entry ===");
        List<PeftType> missing = new ArrayList<>();
        for (PeftType t : PeftType.values()) {
            try {
                AdapterRegistry.of(t);
            } catch (IllegalArgumentException e) {
                missing.add(t);
            }
        }
        check("no PeftType is missing from the registry", 0, missing.size());
        if (!missing.isEmpty()) {
            System.out.println("    missing: " + missing);
        }
        // The registry must cover every type exactly once — the map is keyed
        // by the type, so the count check catches a type that was registered
        // under the wrong key.
        check("the registry covers every PeftType", PeftType.values().length,
                AdapterRegistry.all().size());
    }

    /**
     * AC-4: the distinct set is exactly the 9 implemented families.
     */
    private static void distinctSetIsExactlyTheImplementedFamilies() {
        System.out.println("=== the distinct set is the implemented set ===");
        Set<PeftType> expected = EnumSet.of(
                PeftType.LORA, PeftType.QLORA, PeftType.ADALORA, PeftType.IA3,
                PeftType.LOHA, PeftType.LOKR, PeftType.OFT, PeftType.BOFT,
                PeftType.VERA);
        Set<PeftType> actual = EnumSet.copyOf(AdapterRegistry.distinctFamilies());
        check("the distinct family count", expected.size(), actual.size());
        check("the distinct family set", 1.0,
                expected.equals(actual) ? 1.0 : 0.0);
        if (!expected.equals(actual)) {
            System.out.println("    expected: " + expected);
            System.out.println("    actual:   " + actual);
        }
        // The constant and the computed set must agree.
        check("DISTINCT_FAMILIES agrees with the computed set",
                AdapterRegistry.distinctFamilies().size(),
                AdapterRegistry.DISTINCT_FAMILIES.length);
    }

    /**
     * An alias's target must itself have a distinct implementation — an
     * alias of an alias would be an unresolvable chain.
     */
    private static void aliasChainsAreOneLevelDeep() {
        System.out.println("=== the alias chains are one level deep ===");
        int broken = 0;
        for (PeftType t : AdapterRegistry.aliasFamilies()) {
            PeftType target = AdapterRegistry.aliasOf(t);
            if (target == null) { broken++; continue; }
            if (!AdapterRegistry.isDistinctMath(target)) broken++;
        }
        check("every alias resolves to a distinct family", 0, broken);
    }

    /** The effective family of an alias is the family that owns the numbers. */
    private static void aliasesResolveToADistinctFamily() {
        System.out.println("=== the effective family resolution ===");
        check("LORA resolves to itself", 1.0,
                AdapterRegistry.effectiveFamily(PeftType.LORA) == PeftType.LORA ? 1.0 : 0.0);
        check("SHIRA resolves to LORA", 1.0,
                AdapterRegistry.effectiveFamily(PeftType.SHIRA) == PeftType.LORA ? 1.0 : 0.0);
        check("FROD resolves to VERA", 1.0,
                AdapterRegistry.effectiveFamily(PeftType.FROD) == PeftType.VERA ? 1.0 : 0.0);
        // The alias count: the total minus the distinct ones minus the
        // prompt-learning ones.
        int promptCount = AdapterRegistry.promptFamilies().size();
        check("the alias count", PeftType.values().length - 9 - promptCount,
                AdapterRegistry.aliasFamilies().size());
        check("the prompt-learning family count", 8, promptCount);
    }

    /**
     * The description of an alias must name the family the results really
     * belong to — otherwise the warning it drives is useless.
     */
    /**
     * A prompt-learning family must <b>not</b> be counted among the distinct
     * weight-swap families.
     *
     * <p>Prompt learning is a different <i>mechanism</i> — it learns virtual
     * tokens instead of swapping a weight. Conflating the two would make the
     * "9 implemented families" claim wrong in a way that matters: a user
     * comparing "prompt tuning vs LoRA" would be told that the two are
     * implemented in the same way, and would attribute a difference in
     * behaviour to the wrong cause.</p>
     */
    private static void promptFamiliesAreNotDistinctWeightSwaps() {
        System.out.println("=== the prompt families are not weight swaps ===");
        int wrong = 0;
        for (PeftType t : AdapterRegistry.promptFamilies()) {
            AdapterCapabilities c = AdapterRegistry.of(t);
            if (c.isDistinctMath()) wrong++;
            if (c.isAlias()) wrong++;
            if (!c.isPromptLearning()) wrong++;
        }
        check("no prompt family is a distinct weight swap", 0, wrong);
        check("PROMPT_TUNING is prompt learning", 1.0,
                AdapterRegistry.of(PeftType.PROMPT_TUNING).isPromptLearning() ? 1.0 : 0.0);
        check("PROMPT_TUNING is not an alias", 1.0,
                AdapterRegistry.of(PeftType.PROMPT_TUNING).isAlias() ? 0.0 : 1.0);
        check("PROMPT_TUNING resolves to itself", 1.0,
                AdapterRegistry.effectiveFamily(PeftType.PROMPT_TUNING)
                        == PeftType.PROMPT_TUNING ? 1.0 : 0.0);
        check("the prompt description names the mechanism", 1.0,
                AdapterRegistry.of(PeftType.PROMPT_TUNING).describe()
                        .contains("prompt learning") ? 1.0 : 0.0);
    }

    private static void descriptionsNameTheRealFamily() {
        System.out.println("=== the descriptions name the real family ===");
        String shira = AdapterRegistry.of(PeftType.SHIRA).describe();
        check("the SHIRA description names LORA", 1.0, shira.contains("LORA") ? 1.0 : 0.0);
        check("the SHIRA description says ALIAS", 1.0, shira.contains("ALIAS") ? 1.0 : 0.0);
        String lora = AdapterRegistry.of(PeftType.LORA).describe();
        check("the LORA description says distinct", 1.0,
                lora.contains("distinct") ? 1.0 : 0.0);
        check("the LORA description carries the formula", 1.0,
                lora.contains("B·A") ? 1.0 : 0.0);
        // Every distinct family must have a formula that is not empty.
        int noFormula = 0;
        for (PeftType t : AdapterRegistry.distinctFamilies()) {
            String f = AdapterRegistry.of(t).deltaFormula();
            if (f == null || f.trim().isEmpty()) noFormula++;
        }
        check("every distinct family carries a formula", 0, noFormula);
    }

    /** An unregistered type must be rejected loudly, never silently. */
    private static void unknownTypeIsRejected() {
        System.out.println("=== an unknown type is rejected ===");
        boolean threw = false;
        try {
            // A type that is deliberately not registered. PeftType is an enum,
            // so the check is done through a null, which is equally invalid.
            AdapterRegistry.of(null);
        } catch (IllegalArgumentException e) {
            threw = true;
        }
        check("a null type is rejected", 1.0, threw ? 1.0 : 0.0);
    }

    // =====================================================================
    // The warning-recording mechanism (AC-6)
    // =====================================================================

    /**
     * <b>The core regression test.</b>
     *
     * <p>Before the fix, {@code new PeftWarning("...")} constructed an
     * exception and threw it away. The warning was therefore invisible: a
     * fallback happened and the user was never told.</p>
     */
    private static void warningsAreRecordedNotDiscarded() {
        System.out.println("=== the warnings are recorded, not discarded ===");
        PeftWarning.clear();
        check("the log starts empty", 0, PeftWarning.count());

        // The exact idiom used throughout the adapter layer.
        new PeftWarning("cordaInit: falling back to default kaiming uniform");

        check("the warning was recorded", 1, PeftWarning.count());
        check("the recorded warning carries its message", 1.0,
                PeftWarning.recorded().get(0).getMessage()
                        .contains("cordaInit") ? 1.0 : 0.0);
        // ★ The construction must NOT have aborted the caller — a fallback
        //   must never kill the training run.
        PeftWarning.clear();
    }

    /** The preflight drains the log; draining twice must not double-count. */
    private static void warningsAreDrained() {
        System.out.println("=== the warnings are drained ===");
        PeftWarning.clear();
        new PeftWarning("first");
        new PeftWarning("second");
        check("two warnings recorded", 2, PeftWarning.count());

        List<PeftWarning> drained = PeftWarning.drain();
        check("the drain returns both", 2, drained.size());
        check("the drain empties the log", 0, PeftWarning.count());
        check("a second drain returns nothing", 0, PeftWarning.drain().size());

        // The summary must name the warnings.
        PeftWarning.clear();
        new PeftWarning("the alpha fell back");
        String summary = PeftWarning.summary();
        check("the summary counts the warnings", 1.0,
                summary.contains("1 warning") ? 1.0 : 0.0);
        check("the summary names the warning", 1.0,
                summary.contains("alpha fell back") ? 1.0 : 0.0);
        PeftWarning.clear();
    }

    /** Recording must never break the caller. */
    private static void warningsDoNotBreakTheCaller() {
        System.out.println("=== the warnings do not break the caller ===");
        PeftWarning.clear();
        boolean ran = true;
        try {
            new PeftWarning("non-fatal");
        } catch (RuntimeException e) {
            ran = false;
        }
        check("the caller continues after a warning", 1.0, ran ? 1.0 : 0.0);
        // A caller that genuinely wants to throw can still do so.
        boolean threw = false;
        try {
            throw new PeftWarning("deliberately thrown");
        } catch (PeftWarning e) {
            threw = true;
        }
        check("an explicit throw still works", 1.0, threw ? 1.0 : 0.0);
        PeftWarning.clear();
    }

    // =====================================================================

    private static void check(String name, double expected, double actual) {
        check(name, expected, actual, 1e-9);
    }

    private static void check(String name, double expected, double actual, double tol) {
        checks++;
        double diff = Math.abs(expected - actual);
        boolean ok = diff < tol;
        if (!ok) failures++;
        System.out.printf("  %-52s expected=%12.6f actual=%12.6f diff=%.3e %s%n",
                name, expected, actual, diff, ok ? "OK" : "*** FAIL ***");
    }
}
