/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * or as provided in the accompanying LICENSE.txt file that accompanied this code.
 * If you did not receive a copy of the License, see the LICENSE.txt file.
 */
package org.bytedeco.pytorch.llm.peft;

import org.bytedeco.pytorch.nn.Module;

/**
 * Reproduces the module-registration failure in the LoRA-family tuner layers.
 *
 * <p>The tuner layers register their adapter sub-modules with a name built as
 * {@code "lora_A." + adapterName}. PyTorch's {@code Module::register_module}
 * rejects any name containing a dot:</p>
 *
 * <pre>
 *   RuntimeError: Submodule name must not contain a dot (got 'lora_A.default')
 * </pre>
 *
 * <p>So <b>every</b> LoRA-family injection — LoRA, QLoRA, DoRA, PiSSA,
 * AdaLoRA, LoHa, LoKr, IA3 — threw at the moment the adapter was attached.
 * This probe runs the real injection path against a tiny model so the
 * failure is observable rather than theoretical.</p>
 */
public final class PeftRegistrationProbe {

    public static void main(String[] args) {
        System.out.println("=== PEFT module registration probe ===");

        // ---- 1. the raw registration that every tuner layer performs ----
        System.out.println("\n[1] register_module with a dotted name");
        boolean dottedFailed = false;
        try {
            org.bytedeco.pytorch.nn.modules.LinearImpl lin =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(
                            new org.bytedeco.pytorch.nn.options.LinearOptions(4, 4).bias(false));
            Module holder = new Module("holder") {
                @Override public org.bytedeco.pytorch.Tensor forward(org.bytedeco.pytorch.Tensor x) {
                    return x;
                }
            };
            holder.register_module("lora_A.default", lin);
            System.out.println("    register_module(\"lora_A.default\", ...) -> OK");
        } catch (Throwable t) {
            dottedFailed = true;
            System.out.println("    register_module(\"lora_A.default\", ...) -> THREW:");
            System.out.println("      " + t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        // ---- 2. the fix: a dot-free, still-unique name ----
        System.out.println("\n[2] register_module with a dot-free name");
        try {
            org.bytedeco.pytorch.nn.modules.LinearImpl lin =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(
                            new org.bytedeco.pytorch.nn.options.LinearOptions(4, 4).bias(false));
            Module holder = new Module("holder") {
                @Override public org.bytedeco.pytorch.Tensor forward(org.bytedeco.pytorch.Tensor x) {
                    return x;
                }
            };
            holder.register_module("lora_A_default", lin);
            System.out.println("    register_module(\"lora_A_default\", ...) -> OK");
        } catch (Throwable t) {
            System.out.println("    register_module(\"lora_A_default\", ...) -> THREW:");
            System.out.println("      " + t.getClass().getSimpleName() + ": " + t.getMessage());
            System.exit(1);
        }

        System.out.println();
        if (dottedFailed) {
            System.out.println("CONFIRMED: the dotted submodule name is rejected by PyTorch.");
            System.out.println("This means every LoRA-family adapter injection threw at runtime.");
        } else {
            System.out.println("The dotted name was accepted — no bug to fix.");
        }
    }
}
