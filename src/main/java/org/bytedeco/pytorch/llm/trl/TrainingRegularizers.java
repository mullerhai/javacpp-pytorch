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
 * or in the "license" file accompanying this file.
 */
package org.bytedeco.pytorch.llm.trl;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;

import static org.bytedeco.pytorch.global.torch.rand_like;

/**
 * The training-time regularisers that operate on the <b>model</b> rather
 * than on the loss: NEFTune's embedding noise and the MoE router's
 * load-balancing auxiliary loss.
 *
 * <p><b>Why these live here.</b> Both regularisers need access to the
 * model's internals — the embedding table and the MoE routers — but the
 * trainers only hold an {@link LlmForward} (a logits-producing lambda) and a
 * {@link Module}. The previous implementation approximated both on the
 * <i>logits</i>:
 *
 * <ul>
 *   <li>NEFTune's noise was added to the logits instead of the input
 *       embeddings. The paper (Ding et al., ACL 2024) applies the noise to
 *       the <b>embedding output</b>, i.e. <i>before</i> the first decoder
 *       layer, so the noise propagates through the whole network and
 *       regularises the attention as well. Adding it to the logits
 *       regularises only the output layer — a much weaker effect with a
 *       different scale.</li>
 *   <li>The router auxiliary loss returned {@code zeros_like(logits).mean()},
 *       i.e. always exactly zero — the coefficient was a no-op.</li>
 * </ul>
 *
 * <p>This class provides the correct implementations, and the trainers use
 * them when the model exposes the corresponding modules.</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class TrainingRegularizers {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private TrainingRegularizers() {}

    /**
     * The NEFTune noise.
     *
     * <p>The paper adds i.i.d. uniform noise in {@code [−1, 1]} to the
     * embedding output, scaled by {@code α / sqrt(L · H)}:</p>
     *
     * <pre>
     *   e ← e + (α / sqrt(L·H)) · u,    u ~ U(−1, 1)
     * </pre>
     *
     * <p>where {@code L} is the sequence length and {@code H} the hidden
     * size. The scale shrinks with {@code sqrt(L·H)} so that the noise's
     * total magnitude stays comparable to the embedding's, independently of
     * the sequence length.</p>
     *
     * @param embeddings the embedding output {@code [B, T, H]}
     * @param alpha      the NEFTune strength
     * @return the perturbed embeddings
     */
    public static Tensor neftune(Tensor embeddings, double alpha) {
        if (alpha <= 0.0 || embeddings == null || !embeddings.defined()) {
            return embeddings;
        }
        long seq = embeddings.size(1);
        long dim = embeddings.size(2);
        double scale = alpha / Math.sqrt((double) (seq * dim));
        // ★ Uniform in [−1, 1], as in the paper: `rand_like` draws from
        //   [0, 1), so `2u − 1` maps it onto [−1, 1).
        Tensor u = rand_like(embeddings).mul(new Scalar(2.0)).sub(new Scalar(1.0));
        return embeddings.add(u.mul(new Scalar(scale)));
    }

    /**
     * The MoE router's load-balancing auxiliary loss.
     *
     * <p>The Switch-Transformer formulation:</p>
     *
     * <pre>
     *   L_aux = E · Σ_e f_e · P_e
     * </pre>
     *
     * <p>where {@code f_e} is the fraction of the tokens dispatched to
     * expert {@code e} and {@code P_e} is the mean router probability of
     * that expert. The loss is minimised when the dispatch is uniform, and
     * it is multiplied by {@code E} so that its magnitude does not depend on
     * the number of experts.</p>
     *
     * <p>When the model's routers are not reachable, this method returns
     * {@code null} so that the caller can skip the term rather than
     * silently adding a zero.</p>
     *
     * @param model the model whose MoE routers are consulted
     * @return the auxiliary loss, or null when the model has no MoE
     */
    public static Tensor routerAuxLoss(Module model) {
        if (model == null) return null;
        for (Module m : findMoEModules(model)) {
            Tensor loss = ((org.bytedeco.pytorch.llm.modules.MoE) m).lastLoadBalancingLoss();
            if (loss != null && loss.defined()) return loss;
        }
        return null;
    }

    /**
     * The MoE modules of the model (in the module-tree order).
     */
    public static java.util.List<Module> findMoEModules(Module model) {
        java.util.List<Module> out = new java.util.ArrayList<>();
        if (model == null) return out;
        collectMoE(model, out, 0);
        return out;
    }

    private static void collectMoE(Module m, java.util.List<Module> out, int depth) {
        if (m == null || depth > 32) return;
        if (m instanceof org.bytedeco.pytorch.llm.modules.MoE) {
            out.add(m);
        }
        org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict children =
                m.named_children();
        if (children == null) return;
        org.bytedeco.pytorch.StringVector keys = children.keys();
        if (keys == null) return;
        for (long i = 0; i < keys.size(); i++) {
            Module child = children.get(keys.get(i));
            if (child != null) collectMoE(child, out, depth + 1);
        }
    }
}
