/*
 * Copyright (C) 2020-2026 the Java port of LLM-Finetuning project authors.
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.rlhf;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Mirror of TRL 0.11 {@code AutoModelForCausalLMWithValueHead}.
 *
 * <p>Real forward (replacing the previous zero-tensor stub):
 * <pre>
 *   hidden = base.model(input_ids)          # [B, T, H] last hidden states
 *   logits = base.lm_head(hidden)           # [B, T, V]
 *   value  = v_head(hidden).squeeze(-1)     # [B, T] per-token values
 * </pre>
 * The value head is {@code Linear(hidden, 1)} created in fp32 (HF
 * {@code nn.Linear} default init) and then moved to the base model's
 * device/dtype, matching {@code from_pretrained(torch_dtype=bf16)}.
 */
public final class AutoModelForCausalLMWithValueHead {

    private final Module baseModel;
    private final Qwen3ForCausalLM qwen;
    private final LinearImpl valueHead;

    public AutoModelForCausalLMWithValueHead(Module baseModel) {
        this(baseModel, 4096);
    }

    public AutoModelForCausalLMWithValueHead(Module baseModel, int hiddenSize) {
        this.baseModel = baseModel;
        this.qwen = baseModel instanceof Qwen3ForCausalLM q ? q : null;
        this.valueHead = new LinearImpl(hiddenSize, 1);
        if (qwen != null) {
            try {
                Tensor w = qwen.model().embed_tokens.weight();
                if (w != null && w.defined()) {
                    valueHead.to(w.device(), w.scalar_type(), false);
                }
            } catch (Throwable ignored) {
                // keep the fp32 CPU head; forward() will still work via casts
            }
        }
    }

    public AutoModelForCausalLMWithValueHead(Qwen3ForCausalLM baseModel) {
        this(baseModel, baseModel.config().hiddenSize());
    }

    /** Wrap a base model + value head with an explicit hidden size. */
    public AutoModelForCausalLMWithValueHead(Qwen3ForCausalLM baseModel, int hiddenSize) {
        this((Module) baseModel, hiddenSize);
    }

    public Module baseModel() { return baseModel; }
    public Qwen3ForCausalLM qwen() { return qwen; }
    public Module valueHead() { return valueHead; }
    public LinearImpl vHead() { return valueHead; }
    public Tensor vHeadWeight() { return valueHead.weight(); }
    public Tensor vHeadBias() { return valueHead.bias(); }

    /** Number of {@code v_head} parameters (weight + bias); 1025 for Qwen3-0.6B (H=1024). */
    public long vHeadParams() {
        long n = 0;
        Tensor w = valueHead.weight();
        Tensor b = valueHead.bias();
        if (w != null && w.defined()) n += w.numel();
        if (b != null && b.defined()) n += b.numel();
        return n;
    }

    /** All trainable parameters: base model followed by the value head. */
    public TensorVector parameters() {
        TensorVector v = new TensorVector();
        TensorVector base = baseModel.parameters();
        if (base != null) {
            for (long i = 0; i < base.size(); i++) v.push_back(base.get(i));
        }
        TensorVector head = valueHead.parameters();
        if (head != null) {
            for (long i = 0; i < head.size(); i++) v.push_back(head.get(i));
        }
        return v;
    }

    private Tensor hiddenStates(Tensor inputIds) {
        if (qwen != null) {
            // Single shared pass producing the hidden states both heads consume.
            Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
            return qwen.model().forward(ids);
        }
        return baseModel.forward(inputIds);
    }

    /**
     * Real forward pass.
     *
     * @param inputIds {@code [B, T]} token ids (a {@code [T]} tensor is unsqueezed)
     * @return map with {@code logits} {@code [B, T, V]} and {@code value} {@code [B, T]}
     */
    public Map<String, Tensor> forward(Tensor inputIds) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        Tensor hidden = hiddenStates(inputIds);
        Tensor logits;
        if (qwen != null) {
            logits = qwen.lmHead().forward(hidden);
        } else {
            logits = baseModel.forward(inputIds);
        }
        Tensor value = valueHead.forward(hidden).squeeze(-1L);
        out.put("logits", logits);
        out.put("value", value);
        out.put("hidden", hidden);
        return out;
    }

    /** Map-input forward kept for API compatibility: reads {@code input_ids} / {@code inputIds}. */
    public Map<String, Tensor> forward(Map<String, Tensor> inputs) {
        Tensor ids = inputs.get("input_ids");
        if (ids == null) ids = inputs.get("inputIds");
        if (ids == null) throw new IllegalArgumentException("batch must contain input_ids");
        return forward(ids);
    }

    public Map<String, Tensor> forwardWrapped(Map<String, Tensor> inputs) {
        return forward(inputs);
    }

    /** Convenience: per-token values only, {@code [B, T]}. */
    public Tensor values(Tensor inputIds) {
        return forward(inputIds).get("value");
    }

    /** Convenience: policy logits only, {@code [B, T, V]}. */
    public Tensor logits(Tensor inputIds) {
        return forward(inputIds).get("logits");
    }
}
