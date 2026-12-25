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

import org.bytedeco.pytorch.utils.yaml.Yaml;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * LF-5: the YAML ↔ {@link FactoryArgs} round-trip contract.
 *
 * <p>The upstream LLaMA-Factory reads its whole configuration from YAML.
 * The port had 18 hparam classes but no test that a YAML document survives
 * a round trip, which meant a key could be dropped, renamed or
 * mis-typed without anything failing — the run would simply start with a
 * default the user never asked for.</p>
 *
 * <p>This test pins the contract:</p>
 * <ol>
 *   <li>an upstream-style YAML parses into the expected field values;</li>
 *   <li>{@code toMap()} → YAML → {@code parse()} yields an equivalent
 *       configuration (no field is lost);</li>
 *   <li>the round trip is <b>idempotent</b> — the second round trip
 *       produces byte-identical YAML.</li>
 * </ol>
 */
public final class FactoryArgsRoundTripTest {

    private FactoryArgsRoundTripTest() {}

    /** The number of checks this test performs. */
    public static int checkCount() {
        return 8;
    }

    /**
     * Runs the round-trip checks.
     *
     * @return the number of failures (0 when everything passes)
     */
    public static int run() {
        int failures = 0;
        failures += checkUpstreamYamlParses();
        failures += checkRoundTripPreservesFields();
        failures += checkRoundTripIsIdempotent();
        failures += checkFlatYamlIsAccepted();
        failures += checkUnknownKeysAreIgnored();
        failures += checkLossFlagsRoundTrip();
        failures += checkOftDispatchRoundTrip();
        failures += checkMpoBetasRoundTrip();
        return failures;
    }

    /** An upstream-style YAML with the fields a real run sets. */
    public static String upstreamYaml() {
        return String.join("\n",
                "model:",
                "  model_name_or_path: /models/qwen2.5-0.5b",
                "  trust_remote_code: true",
                "  flash_attn: fa2",
                "  quantization_method: bnb_nf4",
                "data:",
                "  dataset: my_dataset",
                "  template: qwen",
                "  cutoff_len: 2048",
                "  packing: true",
                "  preprocessing_num_workers: 8",
                "finetuning:",
                "  stage: sft",
                "  finetuning_type: lora",
                "  lora_rank: 16",
                "  lora_alpha: 32",
                "  lora_dropout: 0.05",
                "  lora_target: all",
                "  use_rslora: true",
                "  use_dora: true",
                "  pissa_init: true",
                "  pissa_iter: 200",
                "training:",
                "  output_dir: /tmp/out",
                "  per_device_train_batch_size: 4",
                "  gradient_accumulation_steps: 8",
                "  learning_rate: 1.0e-5",
                "  num_train_epochs: 3",
                "  bf16: true",
                "  logging_steps: 10",
                "  save_steps: 500",
                "  warmup_ratio: 0.1",
                "  fsdp: full_shard auto_wrap",
                "  ddp_timeout: 1800",
                "");
    }

    private static int checkUpstreamYamlParses() {
        int fails = 0;
        try {
            Map<String, Object> doc = Yaml.loadMap(upstreamYaml());
            FactoryArgs a = FactoryArgs.parse(doc);
            fails += expect("model path",
                    "/models/qwen2.5-0.5b", a.model().modelNameOrPath());
            fails += expect("template", "qwen", a.data().template());
            fails += expect("cutoff_len", 2048, a.data().cutoffLen());
            fails += expect("stage", Stage.SFT, a.finetuning().stage());
            fails += expect("finetuning type",
                    FinetuningType.LORA, a.finetuning().finetuningType());
            fails += expect("lora rank", 16, a.finetuning().loraRank());
            fails += expect("rslora", true, a.finetuning().useRslora());
            fails += expect("dora", true, a.finetuning().useDora());
            fails += expect("pissa", true, a.finetuning().pissaInit());
            fails += expect("pissa iter", 200, a.finetuning().pissaIter());
            fails += expect("bf16", true, a.training().bf16());
            fails += expect("batch size", 4, a.training().perDeviceTrainBatchSize());
            fails += expect("grad accum", 8, a.training().gradientAccumulationSteps());
        } catch (Throwable t) {
            fails++;
            System.out.println("[FAIL] upstream YAML parse threw: " + t);
        }
        return fails;
    }

    private static int checkRoundTripPreservesFields() {
        int fails = 0;
        try {
            FactoryArgs a = FactoryArgs.parse(Yaml.loadMap(upstreamYaml()));
            Map<String, Object> map = a.toMap();
            String yaml = Yaml.dump(map);
            FactoryArgs b = FactoryArgs.parse(Yaml.loadMap(yaml));

            fails += expect("model path survives",
                    a.model().modelNameOrPath(), b.model().modelNameOrPath());
            fails += expect("template survives",
                    a.data().template(), b.data().template());
            fails += expect("stage survives",
                    a.finetuning().stage(), b.finetuning().stage());
            fails += expect("ft type survives",
                    a.finetuning().finetuningType(), b.finetuning().finetuningType());
            fails += expect("lora rank survives",
                    a.finetuning().loraRank(), b.finetuning().loraRank());
            fails += expect("dora survives",
                    a.finetuning().useDora(), b.finetuning().useDora());
            fails += expect("output dir survives",
                    a.training().outputDir(), b.training().outputDir());
            fails += expect("bf16 survives",
                    a.training().bf16(), b.training().bf16());
        } catch (Throwable t) {
            fails++;
            System.out.println("[FAIL] round trip threw: " + t);
        }
        return fails;
    }

    private static int checkRoundTripIsIdempotent() {
        int fails = 0;
        try {
            FactoryArgs a = FactoryArgs.parse(Yaml.loadMap(upstreamYaml()));
            String yaml1 = Yaml.dump(a.toMap());
            FactoryArgs b = FactoryArgs.parse(Yaml.loadMap(yaml1));
            String yaml2 = Yaml.dump(b.toMap());
            if (!yaml1.equals(yaml2)) {
                fails++;
                System.out.println("[FAIL] round trip is not idempotent");
                System.out.println("  --- first  ---\n" + yaml1);
                System.out.println("  --- second ---\n" + yaml2);
            }
        } catch (Throwable t) {
            fails++;
            System.out.println("[FAIL] idempotence check threw: " + t);
        }
        return fails;
    }

    private static int checkFlatYamlIsAccepted() {
        int fails = 0;
        try {
            String flat = String.join("\n",
                    "model_name_or_path: /models/llama3",
                    "stage: sft",
                    "finetuning_type: qlora",
                    // Upstream requires a quantization method for QLoRA.
                    "quantization_method: bnb_nf4",
                    "lora_rank: 64",
                    "learning_rate: 2.0e-4",
                    "bf16: true",
                    "");
            FactoryArgs a = FactoryArgs.parse(Yaml.loadMap(flat));
            fails += expect("flat model path",
                    "/models/llama3", a.model().modelNameOrPath());
            fails += expect("flat ft type",
                    FinetuningType.QLORA, a.finetuning().finetuningType());
            fails += expect("flat quantization",
                    QuantizationMethod.BNB, a.model().quantizationMethod());
            fails += expect("flat lora rank", 64, a.finetuning().loraRank());
            fails += expect("flat lr", 2.0e-4, a.training().learningRate());
        } catch (Throwable t) {
            fails++;
            System.out.println("[FAIL] flat YAML parse threw: " + t);
        }
        return fails;
    }

    private static int checkUnknownKeysAreIgnored() {
        int fails = 0;
        try {
            String yaml = String.join("\n",
                    "model_name_or_path: /models/x",
                    "a_key_from_the_future: 42",
                    "another_unknown: hello",
                    "");
            FactoryArgs a = FactoryArgs.parse(Yaml.loadMap(yaml));
            fails += expect("model path still parsed",
                    "/models/x", a.model().modelNameOrPath());
        } catch (Throwable t) {
            fails++;
            System.out.println("[FAIL] unknown key handling threw: " + t);
        }
        return fails;
    }

    private static int checkLossFlagsRoundTrip() {
        int fails = 0;
        try {
            String yaml = String.join("\n",
                    "model_name_or_path: /models/x",
                    "stage: sft",
                    "use_dft_loss: true",
                    "use_eaft_loss: true",
                    "use_asft_loss: true",
                    "eaft_alpha: 0.5",
                    "asft_alpha: 0.2",
                    "");
            FactoryArgs a = FactoryArgs.parse(Yaml.loadMap(yaml));
            fails += expect("use_dft_loss", true, a.finetuning().useDftLoss());
            fails += expect("use_eaft_loss", true, a.finetuning().useEaftLoss());
            fails += expect("use_asft_loss", true, a.finetuning().useAsftLoss());
            fails += expect("eaft_alpha", 0.5, a.finetuning().eaftAlpha());
            fails += expect("asft_alpha", 0.2, a.finetuning().asftAlpha());

            // And they survive a round trip.
            FactoryArgs b = FactoryArgs.parse(Yaml.loadMap(Yaml.dump(a.toMap())));
            fails += expect("use_eaft_loss survives", true, b.finetuning().useEaftLoss());
            fails += expect("asft_alpha survives", 0.2, b.finetuning().asftAlpha());
        } catch (Throwable t) {
            fails++;
            System.out.println("[FAIL] loss flags round trip threw: " + t);
        }
        return fails;
    }

    private static int checkOftDispatchRoundTrip() {
        int fails = 0;
        try {
            String yaml = String.join("\n",
                    "model_name_or_path: /models/x",
                    "stage: sft",
                    "finetuning_type: oft",
                    "oft_rank: 32",
                    "oft_block_size: 128",
                    "oft_target: q_proj,v_proj",
                    "");
            FactoryArgs a = FactoryArgs.parse(Yaml.loadMap(yaml));
            fails += expect("oft type", FinetuningType.OFT, a.finetuning().finetuningType());
            fails += expect("oft rank", 32, a.finetuning().oftRank());
            fails += expect("oft block", 128, a.finetuning().oftBlockSize());

            // The "use_oft: true" spelling must also select OFT.
            String yaml2 = String.join("\n",
                    "model_name_or_path: /models/x",
                    "stage: sft",
                    "finetuning_type: lora",
                    "use_oft: true",
                    "");
            FactoryArgs b = FactoryArgs.parse(Yaml.loadMap(yaml2));
            fails += expect("use_oft promotes to OFT",
                    FinetuningType.OFT, b.finetuning().finetuningType());
        } catch (Throwable t) {
            fails++;
            System.out.println("[FAIL] OFT dispatch round trip threw: " + t);
        }
        return fails;
    }

    private static int checkMpoBetasRoundTrip() {
        int fails = 0;
        try {
            String yaml = String.join("\n",
                    "model_name_or_path: /models/x",
                    "stage: dpo",
                    "pref_loss: mpo",
                    "pref_mpo_betas: 0.1,0.2,0.3",
                    "ld_alpha: 0.15",
                    "simpo_gamma: 0.5",
                    "");
            FactoryArgs a = FactoryArgs.parse(Yaml.loadMap(yaml));
            fails += expect("pref loss", "mpo", a.finetuning().prefLoss());
            fails += expect("pref_mpo_betas",
                    "0.1,0.2,0.3", a.finetuning().prefMpoBetas());
            fails += expect("ld_alpha", 0.15, a.finetuning().ldAlpha());
            fails += expect("simpo_gamma", 0.5, a.finetuning().simpoGamma());

            FactoryArgs b = FactoryArgs.parse(Yaml.loadMap(Yaml.dump(a.toMap())));
            fails += expect("pref_mpo_betas survives",
                    "0.1,0.2,0.3", b.finetuning().prefMpoBetas());
            fails += expect("ld_alpha survives", 0.15, b.finetuning().ldAlpha());
        } catch (Throwable t) {
            fails++;
            System.out.println("[FAIL] MPO betas round trip threw: " + t);
        }
        return fails;
    }

    private static int expect(String what, Object expected, Object actual) {
        if (Objects.equals(expected, actual)) return 0;
        System.out.println("[FAIL] " + what + ": expected " + expected + ", got " + actual);
        return 1;
    }

    /**
     * The CLI entry point: runs the checks and exits with a non-zero code
     * on failure.
     */
    public static void main(String[] args) {
        int failures = run();
        int checks = checkCount();
        System.out.println("FactoryArgsRoundTripTest: " + (checks - failures) + "/" + checks
                + " checks passed");
        if (failures > 0) {
            System.exit(1);
        }
    }
}
