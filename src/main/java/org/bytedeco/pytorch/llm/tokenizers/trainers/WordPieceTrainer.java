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
package org.bytedeco.pytorch.llm.tokenizers.trainers;

import org.bytedeco.pytorch.llm.tokenizers.AddedToken;
import org.bytedeco.pytorch.llm.tokenizers.models.BpeModel;
import org.bytedeco.pytorch.llm.tokenizers.models.Model;
import org.bytedeco.pytorch.llm.tokenizers.models.WordPieceModel;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;

/**
 * 1-to-1 port of tokenizers-rs {@code WordPieceTrainer}
 * ({@code src/models/wordpiece/trainer.rs}).
 *
 * <p>Rust delegates to a {@link BpeTrainer} whose
 * {@code continuing_subword_prefix} defaults to {@code "##"}, then converts
 * the trained BPE via {@code WordPiece::from_bpe}: the vocabulary is taken
 * unchanged, {@code unk_token} is taken from the BPE model when present
 * (otherwise the WordPiece default {@code [UNK]}), and
 * {@code continuing_subword_prefix} is taken from the BPE model.
 * {@code max_input_chars_per_word} is not touched by training.
 */
public final class WordPieceTrainer implements Trainer {

    public final BpeTrainer bpeTrainer;

    public WordPieceTrainer() {
        this.bpeTrainer = BpeTrainer.builder().continuingSubwordPrefix("##").build();
    }

    private WordPieceTrainer(BpeTrainer bpeTrainer) {
        this.bpeTrainer = bpeTrainer;
    }

    public static Builder builder() { return new Builder(); }

    public static final class Builder {
        final BpeTrainer bpe = BpeTrainer.builder().continuingSubwordPrefix("##").build();

        public Builder minFrequency(long v) { bpe.minFrequency = v; return this; }
        public Builder vocabSize(int v) { bpe.vocabSize = v; return this; }
        public Builder showProgress(boolean v) { bpe.showProgress = v; return this; }
        public Builder specialTokens(List<AddedToken> v) { bpe.specialTokens = new ArrayList<>(v); return this; }
        public Builder specialTokens(String... v) {
            bpe.specialTokens = new ArrayList<>();
            for (String s : v) bpe.specialTokens.add(AddedToken.of(0, s, true));
            return this;
        }
        public Builder limitAlphabet(int v) { bpe.limitAlphabet = v; return this; }
        public Builder initialAlphabet(Set<Integer> v) { bpe.initialAlphabet = new LinkedHashSet<>(v); return this; }
        public Builder continuingSubwordPrefix(String v) { bpe.continuingSubwordPrefix = v; return this; }
        public Builder endOfWordSuffix(String v) { bpe.endOfWordSuffix = v; return this; }
        public Builder maxTokenLength(Integer v) { bpe.maxTokenLength = v; return this; }
        public WordPieceTrainer build() { return new WordPieceTrainer(bpe); }
    }

    // Rust accessors
    public long minFrequency() { return bpeTrainer.minFrequency; }
    public void setMinFrequency(long v) { bpeTrainer.minFrequency = v; }
    public int vocabSize() { return bpeTrainer.vocabSize; }
    public void setVocabSize(int v) { bpeTrainer.vocabSize = v; }
    public boolean showProgress() { return bpeTrainer.showProgress; }
    public void setShowProgress(boolean v) { bpeTrainer.showProgress = v; }
    public void setSpecialTokens(List<AddedToken> v) { bpeTrainer.specialTokens = new ArrayList<>(v); }
    public Integer limitAlphabet() { return bpeTrainer.limitAlphabet; }
    public void setLimitAlphabet(Integer v) { bpeTrainer.limitAlphabet = v; }
    public Set<Integer> initialAlphabet() { return bpeTrainer.initialAlphabet; }
    public void setInitialAlphabet(Set<Integer> v) { bpeTrainer.initialAlphabet = new LinkedHashSet<>(v); }
    public String continuingSubwordPrefix() { return bpeTrainer.continuingSubwordPrefix; }
    public void setContinuingSubwordPrefix(String v) { bpeTrainer.continuingSubwordPrefix = v; }
    public String endOfWordSuffix() { return bpeTrainer.endOfWordSuffix; }
    public void setEndOfWordSuffix(String v) { bpeTrainer.endOfWordSuffix = v; }

    @Override public boolean shouldShowProgress() { return bpeTrainer.showProgress; }

    @Override public void feed(Iterable<String> sequences, Function<String, List<String>> process) {
        bpeTrainer.feed(sequences, process);
    }

    public void feedWordCounts(Map<String, Long> wc) { bpeTrainer.feedWordCounts(wc); }

    @Override public List<AddedToken> specialTokens() { return bpeTrainer.specialTokens(); }

    @Override public Model train(Model template) {
        String unk = "[UNK]";
        int maxChars = 100;
        if (template instanceof WordPieceModel wp) {
            unk = wp.unkToken();
            maxChars = wp.maxInputCharsPerWord();
        }
        BpeModel bpe = bpeTrainer.doTrain(bpeTrainer.words,
                template instanceof BpeModel bm ? bm : null);
        if (bpe.unkToken() != null) unk = bpe.unkToken();
        String cont = bpe.continuingSubwordPrefix();
        if (cont == null || cont.isEmpty()) cont = "##";
        return new WordPieceModel(bpe.getVocab(), unk, cont, maxChars);
    }

    public WordPieceModel doTrain(Map<String, Long> wc) {
        feedWordCounts(wc);
        return (WordPieceModel) train(null);
    }
}
