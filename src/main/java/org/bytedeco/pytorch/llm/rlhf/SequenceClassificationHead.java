/*
 * Copyright (C) 2020-2026 the Java port of LLM-Finetuning project authors.
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.rlhf;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;

import java.util.ArrayList;
import java.util.List;

import static org.bytedeco.pytorch.global.torch.ScalarType;

/**
 * Mirror of Hugging Face {@code AutoModelForSequenceClassification} for
 * reward modeling: base transformer + {@code Linear(hidden, numLabels)}
 * head applied to the <b>last non-pad token</b> hidden state
 * (HF pools via the attention mask / last token for causal LMs).
 */
public final class SequenceClassificationHead {

    public final Module base;
    public final Module head;
    private final int hiddenSize;
    private final int numLabels;

    public SequenceClassificationHead(Module base, int hiddenSize, int numLabels) {
        this.base = base;
        this.hiddenSize = hiddenSize;
        this.numLabels = numLabels;
        LinearImpl h = new LinearImpl(hiddenSize, numLabels);
        if (base instanceof Qwen3ForCausalLM q) {
            try {
                Tensor w = q.model().embed_tokens.weight();
                if (w != null && w.defined()) h.to(w.device(), w.scalar_type(), false);
            } catch (Throwable ignored) {}
        }
        this.head = h;
    }

    public int hiddenSize() { return hiddenSize; }
    public int numLabels() { return numLabels; }
    public LinearImpl scoreHead() { return (LinearImpl) head; }

    /**
     * Pool {@code [B, T, D]} hidden states (or {@code [B, T, V]} logits) to
     * {@code [B, D]} by taking the last token whose id != {@code padTokenId}.
     * When {@code inputIds} is null the final position is used.
     */
    public Tensor pooledLogits(Tensor logits, Tensor inputIds, long padTokenId) {
        if (logits.dim() == 2) return logits;
        long b = logits.size(0);
        long t = logits.size(1);
        List<Tensor> rows = new ArrayList<>((int) b);
        if (inputIds != null && inputIds.dim() == 2 && b > 0) {
            Tensor mask = inputIds.ne(new Scalar(padTokenId)).to(ScalarType.Long);
            Tensor lens = mask.sum(new long[]{1}).sub(new Scalar(1L));
            for (long i = 0; i < b; i++) {
                long idx = lens.select(0, (int) i).item().toLong();
                idx = Math.max(0L, Math.min(idx, t - 1));
                rows.add(logits.select(0, (int) i).select(0, (int) idx).unsqueeze(0));
            }
        } else {
            for (long i = 0; i < b; i++) {
                rows.add(logits.select(0, (int) i).select(0, (int) (t - 1)).unsqueeze(0));
            }
        }
        if (rows.size() == 1) return rows.get(0);
        return torch.cat(new TensorVector(rows.toArray(new Tensor[0])), 0L);
    }

    private Tensor hiddenStates(Tensor inputIds) {
        if (base instanceof Qwen3ForCausalLM q) {
            Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
            return q.model().forward(ids);
        }
        return base.forward(inputIds);
    }

    /**
     * Reward score of each sequence: pooled last-token hidden state through
     * the classification head. Returns {@code [B, numLabels]} ({@code [B]} when numLabels==1
     * is <i>not</i> squeezed here — callers use {@code squeeze(-1)} if needed,
     * matching HF {@code logits} shape {@code [B, 1]}).
     */
    public Tensor forward(Tensor inputIds, long padTokenId) {
        Tensor h = hiddenStates(inputIds);
        Tensor pooled = pooledLogits(h, inputIds, padTokenId);
        return head.forward(pooled);
    }

    /** Forward assuming right-padding with the last position valid (no pad pooling). */
    public Tensor forward(Tensor inputIds) {
        return forward(inputIds, Long.MIN_VALUE);
    }

    /** Scalar reward per sequence, {@code [B]} (squeezes a single label). */
    public Tensor score(Tensor inputIds, long padTokenId) {
        Tensor s = forward(inputIds, padTokenId);
        return numLabels == 1 ? s.squeeze(-1L) : s;
    }

    /** All parameters: base transformer followed by the classification head. */
    public TensorVector parameters() {
        TensorVector v = new TensorVector();
        TensorVector bp = base.parameters();
        if (bp != null) for (long i = 0; i < bp.size(); i++) v.push_back(bp.get(i));
        TensorVector hp = head.parameters();
        if (hp != null) for (long i = 0; i < hp.size(); i++) v.push_back(hp.get(i));
        return v;
    }
}
