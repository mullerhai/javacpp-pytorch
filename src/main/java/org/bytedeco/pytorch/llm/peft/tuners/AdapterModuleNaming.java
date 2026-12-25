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
package org.bytedeco.pytorch.llm.peft.tuners;

import org.bytedeco.pytorch.nn.Module;

/**
 * Helpers for naming the sub-modules that carry an adapter's parameters.
 *
 * <p><b>Why this class exists.</b> PyTorch's {@code Module::register_module}
 * rejects any name containing a dot:</p>
 *
 * <pre>
 *   RuntimeError: Submodule name must not contain a dot (got 'lora_A.default')
 * </pre>
 *
 * <p>Every LoRA-family tuner layer used to register its adapter with a dotted
 * name built as {@code "lora_A." + adapterName}. That made <b>every</b>
 * LoRA-family injection — LoRA, QLoRA, DoRA, PiSSA, AdaLoRA, LoHa, LoKr,
 * IA3 — throw the moment the adapter was attached. The adapter was never
 * actually usable.</p>
 *
 * <p>The naming convention here keeps the information but stays legal:</p>
 * <ul>
 *   <li>the dot becomes an underscore — {@code lora_A.default} →
 *       {@code lora_A_default}</li>
 *   <li>the adapter name is sanitised as well, so an adapter called
 *       {@code "my.adapter"} cannot smuggle a dot back in</li>
 *   <li>the result is guaranteed unique per (prefix, adapter) pair</li>
 * </ul>
 */
public final class AdapterModuleNaming {

    private AdapterModuleNaming() {}

    /**
     * The legal sub-module name for an adapter's parameter group.
     *
     * @param prefix      the group prefix, e.g. {@code "lora_A"}
     * @param adapterName the adapter's name, e.g. {@code "default"}
     * @return a dot-free, unique name
     */
    public static String submoduleName(String prefix, String adapterName) {
        String p = sanitize(prefix);
        String a = sanitize(adapterName == null ? "" : adapterName);
        if (a.isEmpty()) return p;
        return p + "_" + a;
    }

    /**
     * Replaces every character that is illegal in a PyTorch sub-module name.
     *
     * <p>PyTorch only rejects dots, but replacing the whole non-alphanumeric
     * set keeps the names safe to use as attribute names and as file-name
     * components when the adapter is saved.</p>
     */
    public static String sanitize(String name) {
        if (name == null) return "";
        StringBuilder sb = new StringBuilder(name.length());
        for (int i = 0; i < name.length(); i++) {
            char c = name.charAt(i);
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
                    || (c >= '0' && c <= '9') || c == '_') {
                sb.append(c);
            } else {
                sb.append('_');
            }
        }
        return sb.toString();
    }

    /**
     * Registers an adapter's sub-module under a legal name.
     *
     * <p>This is the single entry point every tuner layer must use.</p>
     */
    public static <M extends Module> M register(Module owner, String prefix,
                                                 String adapterName, M module) {
        return owner.register_module(submoduleName(prefix, adapterName), module);
    }
}
