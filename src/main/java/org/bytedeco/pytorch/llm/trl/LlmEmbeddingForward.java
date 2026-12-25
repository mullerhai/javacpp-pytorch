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

import org.bytedeco.pytorch.Tensor;

/**
 * A forward pass that starts from <b>pre-computed</b> embeddings.
 *
 * <p>This is the injection point that NEFTune needs: the trainer perturbs
 * the embedding output and hands it in, so the noise reaches every decoder
 * layer instead of only the output projection.</p>
 *
 * <p>A model that cannot provide this forward simply does not implement the
 * interface — the trainer then falls back to the logits-level
 * approximation.</p>
 */
@FunctionalInterface
public interface LlmEmbeddingForward {
    /**
     * @param inputIds   the token ids {@code [batch, seq]}
     * @param embeddings the perturbed embeddings {@code [batch, seq, hidden]}
     * @return the logits {@code [batch, seq, vocab]}
     */
    Tensor forward(Tensor inputIds, Tensor embeddings);

    /**
     * The embedding output of the given token ids.
     *
     * <p>This is the tensor NEFTune perturbs. It is declared as a default
     * method so that an implementation which already owns the embeddings
     * (e.g. one that receives them from a batch) does not have to recompute
     * them.</p>
     *
     * @param inputIds the token ids {@code [batch, seq]}
     * @return the embeddings {@code [batch, seq, hidden]}
     */
    default Tensor embed(Tensor inputIds) {
        throw new UnsupportedOperationException(
                "this forward does not expose the embedding output");
    }
}
