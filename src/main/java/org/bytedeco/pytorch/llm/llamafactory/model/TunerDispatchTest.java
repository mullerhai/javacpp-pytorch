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

import org.bytedeco.pytorch.llm.llamafactory.hparams.FactoryArgs;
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

import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * LF-3: the PEFT factory dispatch contract.
 *
 * <p>The port's adapter factory used to have a single entry point that
 * always produced a LoRA adapter. The test pins the new behaviour: every
 * fine-tuning type produces <b>its own</b> configuration, and no type
 * silently falls back to LoRA.</p>
 */
public final class TunerDispatchTest {

    private TunerDispatchTest() {}

    public static int checkCount() { return 14; }

    public static int run() {
        int fails = 0;
        ModelArgs model = ModelArgs.builder().modelNameOrPath("dummy").build();

        // --- The dispatch produces the right type per fine-tuning type ---
        fails += expectType("lora", FinetuningType.LORA, LoraConfig.class, model);
        fails += expectType("qlora", FinetuningType.QLORA, QLoRAConfig.class, model);
        fails += expectType("oft", FinetuningType.OFT, OFTConfig.class, model);
        fails += expectType("ia3", FinetuningType.IA3, IA3Config.class, model);
        fails += expectType("prompt", FinetuningType.PROMPT, PromptTuningConfig.class, model);
        fails += expectType("prefix", FinetuningType.PREFIX, PrefixTuningConfig.class, model);

        // --- full / freeze need no adapter ---
        PeftConfig full = Tuner.buildAdapterConfig(
                FinetuningArgs.builder().finetuningType(FinetuningType.FULL).build(), model);
        fails += expect("full produces no adapter", null, full);
        PeftConfig freeze = Tuner.buildAdapterConfig(
                FinetuningArgs.builder().finetuningType(FinetuningType.FREEZE).build(), model);
        fails += expect("freeze produces no adapter", null, freeze);

        // --- the LoRA knobs reach the config ---
        LoraConfig lora = (LoraConfig) Tuner.buildAdapterConfig(
                FinetuningArgs.builder()
                        .finetuningType(FinetuningType.LORA)
                        .loraRank(32)
                        .loraAlpha(64)
                        .loraDropout(0.1)
                        .useRslora(true)
                        .useDora(true)
                        .pissaInit(true)
                        .pissaIter(200)
                        .loftqBits(4)
                        .build(), model);
        fails += expect("lora rank", 32, lora.r());
        fails += expect("lora alpha", 64.0, lora.alpha());
        fails += expect("lora dropout", 0.1, lora.dropout());
        fails += expect("rslora reaches the config", true, lora.useRslora());
        fails += expect("dora reaches the config", true, lora.useDora());
        fails += expect("pissa reaches the config", true,
                lora.initLoraWeights() != null && lora.initLoraWeights().contains("pissa"));
        fails += expect("loftq reaches the config", true,
                lora.loftqConfig() != null && lora.loftqConfig().loftqBits == 4);

        // --- the OFT knobs reach the config ---
        OFTConfig oft = (OFTConfig) Tuner.buildAdapterConfig(
                FinetuningArgs.builder()
                        .finetuningType(FinetuningType.OFT)
                        .oftRank(24)
                        .oftBlockSize(64)
                        .oftTarget("q_proj,v_proj")
                        .build(), model);
        fails += expect("oft rank", 24, oft.rank());
        fails += expect("oft block size", 64, oft.blockSize());
        fails += expect("oft targets", List.of("q_proj", "v_proj"), oft.targetModules());

        // --- "all" expands to the standard module set ---
        List<String> all = Tuner.parseTargets("all");
        fails += expect("all contains q_proj", true, all.contains("q_proj"));
        fails += expect("all contains down_proj", true, all.contains("down_proj"));

        return fails;
    }

    private static int expectType(String label, FinetuningType type,
                                  Class<?> expected, ModelArgs model) {
        PeftConfig c = Tuner.buildAdapterConfig(
                FinetuningArgs.builder().finetuningType(type).build(), model);
        if (c == null) {
            System.out.println("[FAIL] " + label + " produced no adapter");
            return 1;
        }
        if (!expected.isInstance(c)) {
            System.out.println("[FAIL] " + label + " produced " + c.getClass().getSimpleName()
                    + ", expected " + expected.getSimpleName());
            return 1;
        }
        return 0;
    }

    private static int expect(String what, Object expected, Object actual) {
        if (Objects.equals(expected, actual)) return 0;
        System.out.println("[FAIL] " + what + ": expected " + expected + ", got " + actual);
        return 1;
    }

    public static void main(String[] args) {
        int failures = run();
        int checks = checkCount();
        System.out.println("TunerDispatchTest: " + (checks - failures) + "/" + checks
                + " checks passed");
        if (failures > 0) System.exit(1);
    }
}
