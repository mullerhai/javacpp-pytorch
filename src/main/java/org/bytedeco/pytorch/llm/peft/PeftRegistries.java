/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Bootstrap that forces every tuner's registry class to be <b>loaded and
 * initialised</b>, so that its static initializer actually runs and registers
 * itself.
 *
 * <p><b>Why this class exists.</b> Each tuner family ships a
 * {@code XxxRegistry} class whose {@code static { ... }} block calls
 * {@link PeftMethodRegistry#register}. In Java, a class's static initializer
 * runs on first <i>active use</i> — and merely being on the classpath, or
 * being named in a {@code Class} literal, is <b>not</b> active use. Nothing in
 * the codebase referenced {@code LoraRegistry}, {@code IA3Registry}, … , so
 * their initializers <b>never ran</b>.</p>
 *
 * <p>The consequence was catastrophic and completely silent:</p>
 *
 * <pre>
 *   PeftMethodRegistry.instance().configFor(PeftType.LORA)  →  null
 *   PeftMethodRegistry.instance().fromDict({...})           →  bare PeftConfig
 *   PeftTypeMappings.tuner(type, …)                         →  null
 * </pre>
 *
 * <p>so <b>every</b> adapter family — LoRA, QLoRA, AdaLoRA, IA3, LoHa, LoKr,
 * OFT, BOFT, VeRA — fell through to a no-op. Loading an adapter directory
 * produced a model with <b>zero trainable adapter parameters</b>, and every
 * reported "LoRA fine-tune" number was actually a plain full fine-tune (or, if
 * the base weights were frozen, a no-op).</p>
 *
 * <p>{@link #bootstrap()} calls {@code Class.forName(name, true, loader)},
 * which <b>does</b> run the static initializer, so the registry is populated
 * before any lookup.</p>
 */
public final class PeftRegistries {

    private PeftRegistries() {}

    /** The registry classes that must be initialised, in dependency order. */
    private static final String[] REGISTRY_CLASSES = {
            "org.bytedeco.pytorch.llm.peft.tuners.lora.LoraRegistry",
            "org.bytedeco.pytorch.llm.peft.tuners.ia3.IA3Registry",
            "org.bytedeco.pytorch.llm.peft.tuners.adalora.AdaLoraRegistry",
            "org.bytedeco.pytorch.llm.peft.tuners.lycoris.LycorisRegistry",
            "org.bytedeco.pytorch.llm.peft.tuners.oft.OftRegistry",
            "org.bytedeco.pytorch.llm.peft.tuners.vera.VeraRegistry",
    };

    private static volatile boolean bootstrapped = false;

    /**
     * Loads and initialises every registry class. Safe to call repeatedly and
     * from multiple threads — the JVM runs a class's static initializer
     * exactly once.
     */
    public static synchronized void bootstrap() {
        if (bootstrapped) return;
        bootstrapped = true;
        ClassLoader loader = PeftRegistries.class.getClassLoader();
        Map<String, String> failures = new LinkedHashMap<>();
        for (String name : REGISTRY_CLASSES) {
            try {
                // initialize = true → runs the static initializer.
                Class.forName(name, true, loader);
            } catch (ClassNotFoundException e) {
                failures.put(name, "class not found");
            } catch (Throwable t) {
                // A failing initializer must not take the whole PEFT stack
                // down; report it and let the caller decide.
                failures.put(name, String.valueOf(t.getMessage()));
            }
        }
        if (!failures.isEmpty()) {
            System.err.println("[peft] registry bootstrap problems: " + failures);
        }
    }
}
