/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collecting permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.tokenizers.trainers;

import org.bytedeco.pytorch.llm.tokenizers.AddedToken;
import org.bytedeco.pytorch.llm.tokenizers.models.Model;

import java.util.List;
import java.util.function.Function;

/**
 * HuggingFace {@code Trainer} — 1-to-1 port of the {@code tokenizers-rs}
 * {@code Trainer} trait ({@code src/tokenizer/mod.rs}).
 *
 * <p>Rust mutates a model in place; Java models are immutable, so
 * {@link #train(Model)} takes the current pipeline model as a template
 * (preserving options such as {@code unk_token} / {@code byte_fallback})
 * and returns the trained model. Implementations:
 * {@link BpeTrainer}, {@link WordPieceTrainer}, {@link WordLevelTrainer},
 * {@link UnigramTrainer}.
 */
public interface Trainer {

    /** Whether we should show progress during training (no-op without a console bar). */
    boolean shouldShowProgress();

    /**
     * Feed an iterator of sequences, calling {@code process} for each of them
     * to pre-tokenize (normalizer + pre-tokenizer of the owning tokenizer).
     * Counts of the resulting words are accumulated.
     */
    void feed(Iterable<String> sequences, Function<String, List<String>> process);

    /**
     * Train the model from the fed word counts.
     *
     * @param template current model of the tokenizer (may be {@code null});
     *                 its options are preserved where Rust preserves them
     * @return the trained model
     */
    Model train(Model template);

    /** Special tokens to register with the tokenizer after training (ids = model ids). */
    List<AddedToken> specialTokens();
}
