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
package org.bytedeco.pytorch.llm.trl.spi;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.modules.MiniCausalLM;
import org.bytedeco.pytorch.llm.trl.LlmEmbeddingForward;
import org.bytedeco.pytorch.nn.Module;

import java.util.Objects;

/**
 * Adapts a model that can run from <b>pre-computed embeddings</b> to the
 * {@link LlmEmbeddingForward} SPI.
 *
 * <p>This is what lets NEFTune perturb the embedding output — its real
 * injection point — instead of the logits.</p>
 */
public final class EmbeddingForwardAdapter implements LlmEmbeddingForward {

    private final MiniCausalLM model;

    public EmbeddingForwardAdapter(MiniCausalLM model) {
        this.model = Objects.requireNonNull(model, "model");
    }

    /**
     * Returns an adapter for the model, or null when it does not support an
     * embedding-injection forward.
     */
    public static EmbeddingForwardAdapter of(Module module) {
        if (module instanceof MiniCausalLM m) return new EmbeddingForwardAdapter(m);
        return null;
    }

    /** The embedding output of the given token ids. */
    public Tensor embed(Tensor inputIds) {
        return model.embedForward(inputIds);
    }

    @Override
    public Tensor forward(Tensor inputIds, Tensor embeddings) {
        return model.forwardFromEmbeddings(embeddings);
    }
}
