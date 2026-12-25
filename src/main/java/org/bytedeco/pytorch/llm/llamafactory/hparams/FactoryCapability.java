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

/**
 * The capability table of the LLaMA-Factory port.
 *
 * <p><b>Why this exists.</b> The Java port had roughly thirty configuration
 * fields that were <i>stored but never read</i> — {@code use_galore},
 * {@code use_muon}, {@code pissa_init}, {@code use_oft}, {@code pref_ftx},
 * {@code group_by_length}, and so on. A user could set any of them in their
 * YAML and the training would proceed <i>as if the flag were off</i>, with no
 * warning. That is the worst possible failure mode for a fine-tuning tool:
 * the run "succeeds" and produces a model that was never trained the way the
 * configuration asked for.</p>
 *
 * <p>The fix is not to chase each field individually — it is to make the
 * mismatch <b>visible</b>. Every configuration field declares which
 * {@code Capability} it needs. At start-up, {@link FactoryArgs#validate()}
 * compares what the user asked for against what the selected trainer, data
 * pipeline and backend actually provide, and raises
 * {@link UnsupportedFeatureException} for the difference.</p>
 *
 * <p>This is the same discipline as the rest of the repository: a feature
 * that has no numerical alignment test is <i>not implemented</i>, and a
 * feature that is not implemented must say so loudly rather than silently
 * do nothing.</p>
 *
 * @see UnsupportedFeatureException
 */
public enum FactoryCapability {

    // ----- Model / training assets -------------------------------------
    /** The KTO trainer (Kahneman-Tversky Optimization on unpaired data). */
    KTO_TRAINER("KTO 训练器"),
    /** The reward-model trainer with a scalar value head. */
    RM_TRAINER("奖励模型训练器"),
    /** The PPO trainer with a value model and a rollout generator. */
    PPO_TRAINER("PPO 训练器"),
    /** The GRPO trainer with a programmatic reward source. */
    GRPO_TRAINER("GRPO 训练器"),
    /** A frozen reference model for KL-anchored losses (DPO, ASFT, IPO…). */
    REFERENCE_MODEL("参考模型"),
    /** A trained reward model producing scalar rewards (RM, PPO, GRPO). */
    REWARD_MODEL("奖励模型"),
    /** A value head or value model estimating the baseline (PPO, GRPO). */
    VALUE_MODEL("价值模型"),
    /** A programmatic reward function (verifiers, rubric judges). */
    REWARD_FUNCTION("奖励函数"),

    // ----- Data pipeline ------------------------------------------------
    /** Best-Fit-Decreasing sequence packing. */
    BFD_PACKING("BFD 装箱"),
    /** Length-grouped batch sampling to cut padding waste. */
    LENGTH_GROUPING("长度分组"),
    /** Loss computed only on the assistant turns (multi-turn aware). */
    ASSISTANT_MASKING("assistant 掩码"),
    /** Cross-document attention isolation inside a packed window. */
    ATTENTION_ISOLATION("跨文档注意力隔离"),
    /** Interleaving several datasets with configurable probabilities. */
    INTERLEAVE_DATASETS("数据集交错"),
    /** Near-duplicate removal over the pretraining/SFT corpus. */
    DEDUPLICATION("语料去重"),
    /** Temperature-weighted source mixing. */
    DATA_MIXING("数据配比混合"),
    /** A real sub-word tokenizer (rather than the byte-level fallback). */
    SUBWORD_TOKENIZER("子词分词器"),
    /** Multi-modal (image / video) pixel budget handling. */
    MULTIMODAL_MEDIA("多模态媒体"),

    // ----- Losses -------------------------------------------------------
    /** DFT — dynamic fine-tuning with the detached probability weight. */
    DFT_LOSS("DFT 损失"),
    /** EAFT — entropy-adaptive token weighting. */
    EAFT_LOSS("EAFT 损失"),
    /** ASFT — DFT anchored to a reference model by a KL term. */
    ASFT_LOSS("ASFT 损失"),
    /** MPO — multi-objective preference optimization. */
    MPO_LOSS("MPO 损失"),
    /** SimPO — reference-free length-normalized preference loss. */
    SIMPO_LOSS("SimPO 损失"),
    /** KTO applied to paired data. */
    KTO_PAIR_LOSS("KTO-pair 损失"),
    /** LD-DPO — down-weighting the shared prompt prefix. */
    LD_DPO("LD-DPO"),
    /** Preference losses that need no reference model (ORPO, SimPO). */
    REFERENCE_FREE_PREF_LOSS("无参考模型偏好损失"),
    /**
     * The MPO loss was requested but the per-objective β values are missing.
     *
     * <p>Distinct from {@link #MPO_LOSS}: the loss itself is implemented,
     * but it cannot run without knowing how many objectives there are.</p>
     */
    MPO_BETAS_REQUIRED("MPO β 缺失"),

    // ----- PEFT --------------------------------------------------------
    /** Orthogonal fine-tuning. */
    OFT_ADAPTER("OFT 适配器"),
    /** IA3 learned rescaling vectors. */
    IA3_ADAPTER("IA3 适配器"),
    /** Prompt / prefix tuning. */
    PROMPT_PREFIX_ADAPTER("提示/前缀微调"),
    /** DoRA weight-decomposed low-rank adaptation. */
    DORA_ADAPTER("DoRA 适配器"),
    /** rsLoRA rank-stabilised scaling. */
    RSLORA_ADAPTER("rsLoRA 适配器"),
    /** Principal singular values and vectors initialisation. */
    PISSA_INIT("PiSSA 初始化"),
    /** LoftQ quantization-aware initialisation. */
    LOFTQ_INIT("LoFTQ 初始化"),
    /** LoRA+ separate learning rates for A and B. */
    LORAPLUS("LoRA+"),

    // ----- Optimizers ---------------------------------------------------
    /** GaLore low-rank gradient projection. */
    GA_LORE("GaLore"),
    /** APOLLO gradient-scaled low-rank projection. */
    APOLLO("APOLLO"),
    /** BAdam blockwise Adam. */
    BADAM("BAdam"),
    /** Muon momentum orthogonalized by Newton-Schulz. */
    MUON("Muon"),
    /** Adam-mini. */
    ADAM_MINI("Adam-mini"),
    /** LLaMA-Pro expanded blocks. */
    LLAMA_PRO("LLaMA-Pro"),
    /** Mixture-of-Depths layer dropping. */
    MIXTURE_OF_DEPTHS("MiD"),

    // ----- Precision / backends ----------------------------------------
    /** Pure bf16 training (no fp32 optimizer state). */
    PURE_BF16("纯 bf16"),
    /** FP8 training with a pluggable backend. */
    FP8_TRAINING("FP8 训练"),
    /** DeepSpeed backend. */
    DEEPSPEED("DeepSpeed"),
    /** FSDP / FSDP2 backend. */
    FSDP("FSDP"),
    /** Ray-based distributed launch. */
    RAY_LAUNCH("Ray 启动"),
    /** Megatron-LM via the MCore adapter. */
    MCORE("Megatron-LM"),
    /** KTransformers expert offload. */
    KTRANSFORMERS("KTransformers"),
    /** Distributed checkpoints with globally consistent RNG state. */
    DISTRIBUTED_CHECKPOINT("分布式检查点"),

    /**
     * A configuration key that is parsed but never consumed.
     *
     * <p>This pseudo-capability exists to make the port's silent no-ops
     * <b>countable</b>. A dead key is not a crash — the run proceeds — but
     * the user asked for something that will not happen, and they deserve
     * to know before the run finishes rather than after.</p>
     */
    DEAD_CONFIG_KEY("无效配置项");

    private final String label;

    FactoryCapability(String label) {
        this.label = label;
    }

    /** The human-readable Chinese label used in error messages. */
    public String label() {
        return label;
    }
}
