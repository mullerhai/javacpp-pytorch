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
package org.bytedeco.pytorch.llm.llamafactory.model;

import org.bytedeco.pytorch.llm.llamafactory.hparams.FinetuningArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FinetuningType;
import org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs;
import org.bytedeco.pytorch.llm.peft.IA3Config;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.OFTConfig;
import org.bytedeco.pytorch.llm.peft.PeftConfig;
import org.bytedeco.pytorch.llm.peft.PrefixTuningConfig;
import org.bytedeco.pytorch.llm.peft.PromptTuningConfig;
import org.bytedeco.pytorch.llm.peft.QLoRAConfig;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Builds PEFT / freeze parameter groups from {@link FinetuningArgs}.
 *
 * <p>Lives in {@code model} (not train) so chat/export can reuse the same
 * adapter construction rules without depending on trainer types.</p>
 *
 * <h2>Why the dispatch matters</h2>
 * <p>The port used to expose exactly one factory method,
 * {@link #buildLoraConfig(FinetuningArgs, ModelArgs)}, and the model loader
 * called it for <i>every</i> PEFT fine-tuning type. The consequence was that
 * {@code finetuning_type: ia3}, {@code prompt}, {@code prefix} and
 * {@code use_oft: true} all silently produced a <b>LoRA</b> adapter — the run
 * completed, the log even printed {@code use_oft=true}, and the model was
 * trained with a completely different method than the configuration asked
 * for.</p>
 *
 * <p>{@link #buildAdapterConfig(FinetuningArgs, ModelArgs)} now dispatches on
 * the requested type and returns the matching configuration, or {@code null}
 * for the types that need no adapter ({@code full}, {@code freeze}).</p>
 */
public final class Tuner {

    private Tuner() {}

    /**
     * The <b>dispatching</b> entry point: builds the PEFT configuration that
     * matches the requested fine-tuning type.
     *
     * @return the adapter configuration, or {@code null} when the type needs
     *         no adapter ({@code full} / {@code freeze})
     * @throws IllegalArgumentException when the requested type has no
     *         implementation in the port — never silently substitutes LoRA
     */
    public static PeftConfig buildAdapterConfig(FinetuningArgs ft, ModelArgs model) {
        FinetuningType type = ft.finetuningType();
        switch (type) {
            case FULL:
            case FREEZE:
                // No adapter: the whole model (or the selected layers) is
                // trained directly. The freeze tuner is applied by the model
                // loader, not through a PEFT config.
                return null;
            case LORA:
                return buildLoraConfig(ft, model);
            case QLORA:
                return buildQLoRAConfig(ft, model);
            case OFT:
                return buildOftConfig(ft, model);
            case IA3:
                return buildIa3Config(ft, model);
            case PROMPT:
                return buildPromptConfig(ft, model);
            case PREFIX:
                return buildPrefixConfig(ft, model);
            default:
                throw new IllegalArgumentException(
                        "no adapter implementation for finetuning_type="
                                + type.wireName());
        }
    }

    /**
     * Construct a {@link LoraConfig} from factory finetuning args.
     *
     * <p>Honours rank/alpha/dropout, rsLoRA, target module list ({@code all}
     * expands to common attention + MLP projections).</p>
     *
     * <p>★ The DoRA, PiSSA and LoftQ flags are wired here. They used to be
     * echoed into the log and then ignored: {@code use_dora: true} produced a
     * plain LoRA adapter, and {@code pissa_init: true} produced a randomly
     * initialised one. The upstream semantics are:</p>
     * <ul>
     *   <li><b>DoRA</b> — weight-decomposed low-rank adaptation: the
     *       magnitude and the direction of the update are learned separately.</li>
     *   <li><b>PiSSA</b> — the adapter is initialised from the principal
     *       singular vectors of the base weight, and the base weight keeps
     *       the residual ({@code init_lora_weights="pissa"}).</li>
     *   <li><b>LoftQ</b> — the base weight is quantised and the adapter
     *       initialised to compensate for the quantisation error.</li>
     * </ul>
     */
    public static LoraConfig buildLoraConfig(FinetuningArgs ft, ModelArgs model) {
        int r = Math.max(1, ft.loraRank());
        double alpha = ft.effectiveLoraAlpha();
        double dropout = Math.max(0.0, ft.loraDropout());
        List<String> targets = parseTargets(ft.loraTarget());

        LoraConfig.Builder b = LoraConfig.builder()
                .r(r)
                .alpha(alpha)
                .dropout(dropout)
                .targetModules(targets)
                .freezeBase(true)
                .useRslora(ft.useRslora());

        // ★ DoRA — the weight-decomposed variant.
        if (ft.useDora()) {
            b.useDora(true);
        }

        // ★ PiSSA — the principal singular vectors initialisation.
        if (ft.pissaInit()) {
            b.initLoraWeights("pissa");
            b.initLoraWeights("pissa_niter_" + Math.max(1, ft.pissaIter()));
        } else if (ft.createNewAdapter()) {
            // create_new_adapter: a fresh random adapter instead of one
            // initialised from the base weights.
            b.initLoraWeights("true");
        }

        // ★ LoftQ — the quantisation-aware initialisation.
        if (ft.loftqEnabled()) {
            b.loftQConfig(new LoraConfig.LoftQConfig(ft.loftqBits(), 1));
        }

        // Additional target modules appended if present
        if (ft.additionalTarget() != null && !ft.additionalTarget().isBlank()) {
            List<String> extra = parseTargets(ft.additionalTarget());
            List<String> merged = new ArrayList<>(targets);
            for (String e : extra) {
                if (!merged.contains(e)) merged.add(e);
            }
            b.targetModules(merged);
        }
        return b.build();
    }

    /**
     * The QLoRA configuration: a 4-bit quantised base with a LoRA adapter.
     *
     * <p>The QLoRA builder mirrors the LoRA knobs one by one, so the LoRA
     * parameters are copied across instead of being re-derived — a second
     * derivation would be a second place for the two to drift apart.</p>
     */
    public static QLoRAConfig buildQLoRAConfig(FinetuningArgs ft, ModelArgs model) {
        LoraConfig lora = buildLoraConfig(ft, model);
        return QLoRAConfig.builder()
                .r(lora.r())
                .alpha(lora.alpha())
                .dropout(lora.dropout())
                .targetModules(lora.targetModules().toArray(new String[0]))
                .freezeBase(lora.freezeBase())
                .loadIn4bit(true)
                .bnb4bitQuantType("nf4")
                .bnb4bitUseDoubleQuant(true)
                .build();
    }

    /**
     * The OFT configuration.
     *
     * <p>The upstream knobs map straight through: {@code oft_rank} → the OFT
     * rank, {@code oft_block_size} → the orthogonality block size,
     * {@code oft_target} → the target modules and {@code module_dropout} →
     * the adapter dropout.</p>
     */
    public static OFTConfig buildOftConfig(FinetuningArgs ft, ModelArgs model) {
        List<String> targets = ft.oftTarget() != null && !ft.oftTarget().isBlank()
                ? parseTargets(ft.oftTarget())
                : parseTargets(ft.loraTarget());
        return OFTConfig.builder()
                .rank(Math.max(1, ft.oftRank()))
                .blockSize(Math.max(0, ft.oftBlockSize()))
                .targetModules(targets)
                .moduleDropout(Math.max(0.0, ft.moduleDropout()))
                .useOftConstraint(true)
                .build();
    }

    /**
     * The IA3 configuration.
     *
     * <p>IA3 learns a single rescaling vector per target projection — a
     * fraction of the parameters of LoRA.</p>
     */
    public static IA3Config buildIa3Config(FinetuningArgs ft, ModelArgs model) {
        return IA3Config.builder()
                .targetModules(parseTargets(ft.loraTarget()).toArray(new String[0]))
                .feedforwardModules("down_proj")
                .initIa3Weights(true)
                .build();
    }

    /**
     * The prompt-tuning configuration.
     */
    public static PromptTuningConfig buildPromptConfig(FinetuningArgs ft, ModelArgs model) {
        return PromptTuningConfig.builder()
                .numVirtualTokens(Math.max(1, ft.loraRank()))
                .tokenDim(-1)
                .promptTuningInit("TEXT")
                .build();
    }

    /**
     * The prefix-tuning configuration.
     */
    public static PrefixTuningConfig buildPrefixConfig(FinetuningArgs ft, ModelArgs model) {
        return PrefixTuningConfig.builder()
                .numVirtualTokens(Math.max(1, ft.loraRank()))
                .build();
    }

    /**
     * Parse comma-separated target module names. {@code all} → common set used
     * by LLaMA-Factory / PEFT for decoder-only transformers.
     */
    public static List<String> parseTargets(String raw) {
        if (raw == null || raw.isBlank() || "all".equalsIgnoreCase(raw.trim())
                || "all-linear".equalsIgnoreCase(raw.trim())) {
            return new ArrayList<>(Arrays.asList(
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj",
                    "c_attn", "c_proj", "c_fc", "linear"));
        }
        String[] parts = raw.split("[,;\\s]+");
        List<String> out = new ArrayList<>();
        for (String p : parts) {
            if (p == null) continue;
            String t = p.trim();
            if (!t.isEmpty()) out.add(t);
        }
        return out.isEmpty()
                ? new ArrayList<>(List.of("q_proj", "v_proj", "linear"))
                : out;
    }

    /** Human-readable summary for logs / board. */
    public static String describe(FinetuningArgs ft) {
        return "finetuning_type=" + ft.finetuningType().wireName()
                + " stage=" + ft.stage().wireName()
                + " lora_rank=" + ft.loraRank()
                + " lora_alpha=" + ft.effectiveLoraAlpha()
                + " use_rslora=" + ft.useRslora()
                + " use_dora=" + ft.useDora()
                + " use_oft=" + ft.useOft()
                + " use_galore=" + ft.useGalore()
                + " use_badam=" + ft.useBadam()
                + " use_muon=" + ft.useMuon();
    }
}
