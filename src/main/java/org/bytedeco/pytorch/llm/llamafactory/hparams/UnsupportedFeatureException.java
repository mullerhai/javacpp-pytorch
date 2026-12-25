/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamafactory.hparams;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Raised when the configuration requests a capability the selected trainer,
 * data pipeline or backend cannot provide.
 *
 * <p>This is the mechanism that turns the port's thirty silent no-op
 * configuration fields into loud, actionable failures. The message names
 * <i>three</i> things:</p>
 *
 * <ol>
 *   <li>which capability is missing,</li>
 *   <li>which configuration key asked for it,</li>
 *   <li>what the user can do instead.</li>
 * </ol>
 *
 * <p>A bare "unsupported" would push the diagnosis back onto the user;
 * the whole point is to save them the round-trip.</p>
 */
public final class UnsupportedFeatureException extends IllegalArgumentException {

    private static final long serialVersionUID = 1L;

    private final FactoryCapability capability;
    private final String triggeringConfigKey;
    private final String remediation;

    public UnsupportedFeatureException(FactoryCapability capability,
                                       String triggeringConfigKey,
                                       String remediation) {
        super(buildMessage(capability, triggeringConfigKey, remediation));
        this.capability = capability;
        this.triggeringConfigKey = triggeringConfigKey;
        this.remediation = remediation;
    }

    private static String buildMessage(FactoryCapability capability,
                                       String triggeringConfigKey,
                                       String remediation) {
        StringBuilder sb = new StringBuilder();
        sb.append("Unsupported feature requested by the configuration: ");
        sb.append(capability.name()).append(" (").append(capability.label()).append(')');
        sb.append("\n  triggered by: ").append(triggeringConfigKey);
        if (remediation != null && !remediation.isBlank()) {
            sb.append("\n  remediation: ").append(remediation);
        }
        sb.append("\n\nThe LLaMA-Factory Java port refuses to silently ignore a")
                .append(" configuration key: a run that trains something other")
                .append(" than what was asked for is worse than a run that fails")
                .append(" loudly.");
        return sb.toString();
    }

    public FactoryCapability capability() {
        return capability;
    }

    public String triggeringConfigKey() {
        return triggeringConfigKey;
    }

    public String remediation() {
        return remediation;
    }

    // =====================================================================
    //  Aggregation
    // =====================================================================

    /**
     * Collects the missing capabilities and raises a single, complete error.
     *
     * <p>Reporting one failure at a time would mean the user fixes one
     * field, re-runs, and discovers the next. Listing every mismatch in one
     * message is the difference between one round-trip and ten.</p>
     */
    public static final class Collector {

        private final List<Entry> entries = new ArrayList<>();

        /** Records a missing capability. */
        public Collector require(boolean satisfied,
                                FactoryCapability capability,
                                String triggeringConfigKey,
                                String remediation) {
            return require(satisfied, capability, triggeringConfigKey, remediation, true);
        }

        /** Records a missing capability with an explicit fatality. */
        public Collector require(boolean satisfied,
                                FactoryCapability capability,
                                String triggeringConfigKey,
                                String remediation,
                                boolean fatal) {
            if (!satisfied) {
                entries.add(new Entry(capability, triggeringConfigKey, remediation, fatal));
            }
            return this;
        }

        public boolean isEmpty() {
            return entries.isEmpty();
        }

        public List<Entry> entries() {
            return Collections.unmodifiableList(entries);
        }

        /** The fatal entries — those that change what is actually trained. */
        public List<Entry> fatalEntries() {
            List<Entry> out = new ArrayList<>();
            for (Entry e : entries) {
                if (e.fatal) out.add(e);
            }
            return out;
        }

        /** The advisory entries — dead keys that do not change the training. */
        public List<Entry> advisoryEntries() {
            List<Entry> out = new ArrayList<>();
            for (Entry e : entries) {
                if (!e.fatal) out.add(e);
            }
            return out;
        }

        /** Throws a single aggregated exception if anything fatal is missing. */
        public void throwIfAny(String stageDescription) {
            List<Entry> fatal = fatalEntries();
            if (fatal.isEmpty()) {
                return;
            }
            if (fatal.size() == 1) {
                Entry e = fatal.get(0);
                throw new UnsupportedFeatureException(
                        e.capability, e.configKey, e.remediation);
            }
            StringBuilder sb = new StringBuilder();
            sb.append("The configuration requests ").append(fatal.size())
                    .append(" capabilities that this run cannot provide (")
                    .append(stageDescription).append("):\n");
            for (Entry e : fatal) {
                sb.append("\n  • ").append(e.capability.name())
                        .append(" (").append(e.capability.label()).append(')')
                        .append("\n    triggered by: ").append(e.configKey);
                if (e.remediation != null && !e.remediation.isBlank()) {
                    sb.append("\n    remediation: ").append(e.remediation);
                }
            }
            sb.append("\n\nThe LLaMA-Factory Java port refuses to silently ignore a")
                    .append(" configuration key: a run that trains something other")
                    .append(" than what was asked for is worse than a run that fails")
                    .append(" loudly.");
            throw new IllegalArgumentException(sb.toString());
        }
    }

    /** One missing-capability record. */
    public static final class Entry {
        public final FactoryCapability capability;
        public final String configKey;
        public final String remediation;
        public final boolean fatal;

        Entry(FactoryCapability capability, String configKey,
              String remediation, boolean fatal) {
            this.capability = capability;
            this.configKey = configKey;
            this.remediation = remediation;
            this.fatal = fatal;
        }
    }
}
