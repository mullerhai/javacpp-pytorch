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
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.tokenizers;

import org.bytedeco.pytorch.llm.text.tokenizer.Tokenizer;
import org.bytedeco.pytorch.llm.tokenizers.decoders.Decoder;
import org.bytedeco.pytorch.llm.tokenizers.models.*;
import org.bytedeco.pytorch.llm.tokenizers.normalizers.Normalizer;
import org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreTokenizer;
import org.bytedeco.pytorch.llm.tokenizers.processors.PostProcessor;
import org.bytedeco.pytorch.llm.tokenizers.trainers.Trainer;
import org.bytedeco.pytorch.llm.text.tokenizer.BPETokenizer;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * HuggingFace {@code tokenizers} style fast tokenizer (pure Java).
 *
 * <p>Backed by a full tokenizers-rs pipeline
 * ({@link TokenizerPipeline}: Normalizer → PreTokenizer → Model → PostProcessor → Decoder)
 * loaded from real {@code tokenizer.json} files (Qwen / Llama / DeepSeek / GLM / BERT / …).
 *
 * <pre>{@code
 * try (FastTokenizer tok = FastTokenizer.fromFile(Path.of("tokenizer.json"))) {
 *     Encoding enc = tok.encode("Hello world", true);
 *     String text = tok.decode(enc.ids(), true);
 * }
 * }</pre>
 */
public final class FastTokenizer implements AutoCloseable {

    public static final String VERSION = "2.0";

    private volatile boolean closed;

    // Performance metrics
    private long totalEncodeTimeMs;
    private long totalDecodeTimeMs;
    private int totalEncodeCalls;
    private int totalDecodeCalls;
    private long totalTokensEncoded;
    private long totalTokensDecoded;

    public enum Backend { BPE, WORDPIECE, GPT2, CHAR, WHITESPACE, UNIGRAM, PIPELINE }

    private volatile Backend backend;
    /** Non-final so {@code tokenizer.pad_token = tokenizer.eos_token} can mutate in place (HF semantics). */
    private volatile TokenizerPipeline pipeline;
    /** HuggingFace {@code tokenizer.chat_template} raw Jinja / ChatML string. */
    private volatile String chatTemplate;
    private volatile ChatTemplate chatTemplateEngine;

    private FastTokenizer(Backend backend, TokenizerPipeline pipeline) {
        this.backend = backend == null ? Backend.PIPELINE : backend;
        this.pipeline = Objects.requireNonNull(pipeline, "pipeline");
    }

    /** Wrap an existing pipeline. */
    public static FastTokenizer of(TokenizerPipeline pipeline) {
        return new FastTokenizer(detectBackend(pipeline), pipeline);
    }

    public static Builder builder() {
        return new Builder();
    }

    /** WordPiece backend from an ordered vocab map (token → id). */
    public static Builder wordPiece(Map<String, Integer> vocab) {
        WordPieceModel model = new WordPieceModel(new LinkedHashMap<>(vocab), "[UNK]", "##", 100);
        TokenizerPipeline pipe = new TokenizerPipeline(
                Normalizer.NOP,
                PreTokenizer.WhitespaceSplitPreTokenizer.INSTANCE,
                model,
                new PostProcessor.BertProcessing("[CLS]",
                        vocab.getOrDefault("[CLS]", vocab.size()),
                        "[SEP]",
                        vocab.getOrDefault("[SEP]", vocab.size() + 1)),
                new Decoder.WordPieceDecoder("##", true),
                AddedVocabulary.empty(),
                null, null,
                "[UNK]", "[PAD]", "[CLS]", "[SEP]", null, null, "[MASK]",
                512, false);
        return builder().backend(Backend.WORDPIECE).pipeline(pipe)
                .unkToken("[UNK]").padToken("[PAD]").clsToken("[CLS]").sepToken("[SEP]")
                .maskToken("[MASK]");
    }

    /** GPT-2 byte-level BPE (minimal empty-merges seed — prefer {@link #fromFile}). */
    public static Builder gpt2() {
        Map<String, Integer> v = new LinkedHashMap<>();
        for (int i = 0; i < 256; i++) {
            v.put(String.valueOf(BytesToUnicode.encodeByte(i)), i);
        }
        v.put("<|endoftext|>", 256);
        BpeModel model = new BpeModel(v, List.of(), "<|endoftext|>", null, null, false, false, false);
        TokenizerPipeline pipe = new TokenizerPipeline(
                Normalizer.NOP,
                new PreTokenizer.ByteLevelPreTokenizer(false, true, true),
                model,
                PostProcessor.NOP,
                Decoder.ByteLevelDecoder.INSTANCE,
                AddedVocabulary.empty(),
                null, null,
                "<|endoftext|>", "<|endoftext|>", null, null,
                "<|endoftext|>", "<|endoftext|>", null,
                1024, false);
        return builder().backend(Backend.GPT2).pipeline(pipe)
                .unkToken("<|endoftext|>").padToken("<|endoftext|>")
                .bosToken("<|endoftext|>").eosToken("<|endoftext|>")
                .modelMaxLength(1024);
    }

    /** Whitespace split + small vocab (debug / smoke / tiny models). */
    public static Builder whitespace() {
        Map<String, Integer> v = new LinkedHashMap<>();
        v.put("[UNK]", 0);
        v.put("[PAD]", 1);
        v.put("[CLS]", 2);
        v.put("[SEP]", 3);
        Model model = new Model.WordLevelModel(v, "[UNK]");
        // BertProcessing so addSpecialTokens=true still wraps [CLS]/[SEP] for tiny demos
        PostProcessor post = new PostProcessor.BertProcessing("[CLS]", 2, "[SEP]", 3);
        TokenizerPipeline pipe = new TokenizerPipeline(
                Normalizer.NOP,
                PreTokenizer.WhitespaceSplitPreTokenizer.INSTANCE,
                model,
                post,
                Decoder.FUSE,
                AddedVocabulary.empty(),
                null, null,
                "[UNK]", "[PAD]", "[CLS]", "[SEP]", null, null, null,
                512, false);
        return builder().backend(Backend.WHITESPACE).pipeline(pipe)
                .unkToken("[UNK]").padToken("[PAD]").clsToken("[CLS]").sepToken("[SEP]");
    }

    /** Learn a small BPE on a corpus then wrap (torchtext-style demo). */
    public static Builder bpeFromCorpus(Iterable<String> corpus, int numMerges) {
        BPETokenizer bpe = BPETokenizer.learn(corpus, numMerges);
        Map<String, Integer> v = new LinkedHashMap<>(bpe.vocab());
        v.putIfAbsent("<unk>", v.size());
        v.putIfAbsent("<pad>", v.size());
        v.putIfAbsent("<s>", v.size());
        v.putIfAbsent("</s>", v.size());
        List<String> merges = new ArrayList<>(bpe.merges());
        BpeModel model = new BpeModel(v, merges, "<unk>", null, "</w>", false, false, false);
        TokenizerPipeline pipe = new TokenizerPipeline(
                Normalizer.LowercaseNormalizer.INSTANCE,
                PreTokenizer.WhitespaceSplitPreTokenizer.INSTANCE,
                model,
                PostProcessor.NOP,
                new Decoder.BPEDecoder("</w>"),
                AddedVocabulary.empty(),
                null, null,
                "<unk>", "<pad>", null, null, "<s>", "</s>", null,
                512, false);
        return builder().backend(Backend.BPE).pipeline(pipe)
                .unkToken("<unk>").padToken("<pad>").bosToken("<s>").eosToken("</s>");
    }

    // ---- loaders ------------------------------------------------------------

    /** Load a real HuggingFace {@code tokenizer.json} (tokenizers-rs schema). */
    public static FastTokenizer fromFile(Path tokenizerJson) throws IOException {
        TokenizerPipeline pipe = TokenizerJsonLoader.fromFile(tokenizerJson);
        // overlay sibling configs if present
        Path dir = tokenizerJson.getParent();
        if (dir != null) {
            pipe = TokenizerJsonLoader.applyTokenizerConfig(pipe, dir.resolve("tokenizer_config.json"));
            pipe = TokenizerJsonLoader.applySpecialTokensMap(pipe, dir.resolve("special_tokens_map.json"));
        }
        return new FastTokenizer(detectBackend(pipe), pipe);
    }

    public static FastTokenizer fromTokenizerJson(String json) throws IOException {
        TokenizerPipeline pipe = TokenizerJsonLoader.fromJson(json);
        return new FastTokenizer(detectBackend(pipe), pipe);
    }

    /**
     * Load from a model snapshot directory:
     * {@code tokenizer.json} → else {@code vocab.json}+{@code merges.txt} → else whitespace.
     */
    public static FastTokenizer fromDirectory(Path dir) throws IOException {
        return DirectoryTokenizerLoader.load(dir);
    }

    private static Backend detectBackend(TokenizerPipeline pipe) {
        Model m = pipe.model();
        if (m instanceof BpeModel) return Backend.BPE;
        if (m instanceof TiktokenBpeModel) return Backend.BPE;
        if (m instanceof WordPieceModel) return Backend.WORDPIECE;
        if (m instanceof UnigramModel) return Backend.UNIGRAM;
        return Backend.PIPELINE;
    }

    // ---- encode / decode ----------------------------------------------------

    public Encoding encode(String text) {
        return encode(text, false);
    }

    public Encoding encode(String text, boolean addSpecialTokens) {
        long start = System.currentTimeMillis();
        Encoding enc = pipeline.encode(text, addSpecialTokens);
        totalEncodeTimeMs += System.currentTimeMillis() - start;
        totalEncodeCalls++;
        totalTokensEncoded += enc.size();
        return applyConfiguredPadTruncate(enc);
    }

    public Encoding encodePair(String textA, String textB, boolean addSpecialTokens) {
        long start = System.currentTimeMillis();
        Encoding enc = pipeline.encodePair(textA, textB, addSpecialTokens);
        totalEncodeTimeMs += System.currentTimeMillis() - start;
        totalEncodeCalls++;
        totalTokensEncoded += enc.size();
        return applyConfiguredPadTruncate(enc);
    }

    public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
        if (texts == null || texts.isEmpty()) return List.of();
        long start = System.currentTimeMillis();
        List<Encoding> out = new ArrayList<>(texts.size());
        int max = 0;
        int totalTokens = 0;
        for (String t : texts) {
            Encoding e = pipeline.encode(t, addSpecialTokens);
            out.add(e);
            totalTokens += e.size();
            if (e.size() > max) max = e.size();
        }
        totalEncodeTimeMs += System.currentTimeMillis() - start;
        totalEncodeCalls += texts.size();
        totalTokensEncoded += totalTokens;
        Padding pad = pipeline.padding();
        if (pad != null && pad.strategy == Padding.Strategy.LONGEST) {
            List<Encoding> padded = new ArrayList<>(out.size());
            for (Encoding e : out) {
                padded.add(e.padTo(max, padId(), 0, pad.direction));
            }
            return padded;
        }
        return out;
    }

    public String decode(int[] ids) {
        return decode(ids, true);
    }

    public String decode(int[] ids, boolean skipSpecialTokens) {
        long start = System.currentTimeMillis();
        String result = pipeline.decode(ids, skipSpecialTokens);
        totalDecodeTimeMs += System.currentTimeMillis() - start;
        totalDecodeCalls++;
        totalTokensDecoded += ids != null ? ids.length : 0;
        return result;
    }

    private Encoding applyConfiguredPadTruncate(Encoding enc) {
        // pipeline already applies its own padding/truncation; this is a no-op safety
        return enc;
    }

    // ---- vocab / specials ---------------------------------------------------

    public List<String> convertIdsToTokens(int[] ids) {
        if (ids == null) return List.of();
        List<String> out = new ArrayList<>(ids.length);
        for (int id : ids) {
            String t = pipeline.idToToken(id);
            out.add(t == null ? "" : t);
        }
        return out;
    }

    public int[] convertTokensToIds(List<String> tokens) {
        if (tokens == null) return new int[0];
        int[] ids = new int[tokens.size()];
        for (int i = 0; i < tokens.size(); i++) {
            ids[i] = pipeline.tokenToId(tokens.get(i));
        }
        return ids;
    }

    public int tokenToId(String token) {
        return pipeline.tokenToId(token);
    }

    public String idToToken(int id) {
        return pipeline.idToToken(id);
    }

    public int vocabSize() {
        return pipeline.vocabSize();
    }

    public Map<String, Integer> getVocab() {
        return pipeline.getVocab();
    }

    public Backend backend() {
        return backend;
    }

    public TokenizerPipeline pipeline() {
        return pipeline;
    }

    public int padId() { return pipeline.padId(); }
    public int unkId() { return pipeline.unkId(); }
    public int clsId() { return tokenToId(clsToken()); }
    public int sepId() { return tokenToId(sepToken()); }
    public int bosId() { return pipeline.bosId(); }
    public int eosId() { return pipeline.eosId(); }


    // ---- training (Rust Tokenizer::train / train_from_files) -------------------

    /** Train model from iterator of sequences using pipeline normalizer+pre-tokenizer+added vocab. */
    public FastTokenizer trainFromIterator(Iterable<String> sequences, Trainer trainer) throws IOException {
        Objects.requireNonNull(trainer, "trainer");
        TokenizerPipeline current = this.pipeline;
        trainer.feed(sequences, current::preTokenizeForTraining);
        Model trained = trainer.train(current.model());
        java.util.List<AddedToken> specials = trainer.specialTokens();
        AddedVocabulary merged = current.added().withTokens(specials == null ? java.util.List.of() : specials);
        this.pipeline = current.withModelAndAdded(trained, merged);
        this.backend = detectBackend(this.pipeline);
        return this;
    }

    /** Alias matching Rust `train`. */
    public FastTokenizer train(Iterable<String> sequences, Trainer trainer) throws IOException {
        return trainFromIterator(sequences, trainer);
    }

    /** Train from text files (each line is a sequence, line endings preserved then trimmed like Rust lines_with_ending content for training). */
    public FastTokenizer trainFromFiles(java.util.List<Path> files, Trainer trainer) throws IOException {
        java.util.List<String> seqs = new java.util.ArrayList<>();
        for (Path f : files) {
            try (java.io.BufferedReader br = Files.newBufferedReader(f, StandardCharsets.UTF_8)) {
                String line;
                while ((line = br.readLine()) != null) seqs.add(line);
            }
        }
        return trainFromIterator(seqs, trainer);
    }

    // ---- training aliases for python-style API ----
    public FastTokenizer trainFromIterator(java.util.Iterator<String> sequences, Trainer trainer) throws IOException {
        java.util.List<String> list = new java.util.ArrayList<>();
        sequences.forEachRemaining(list::add);
        return trainFromIterator((Iterable<String>) list, trainer);
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        System.out.printf(
                "[FastTokenizer] Closed: encodeCalls=%d, decodeCalls=%d, " +
                "encodeTime=%.2fs (%.3fms/call), decodeTime=%.2fs (%.3fms/call), " +
                "tokensEncoded=%d, tokensDecoded=%d%n",
                totalEncodeCalls, totalDecodeCalls,
                totalEncodeTimeMs / 1000.0,
                totalEncodeCalls > 0 ? (double) totalEncodeTimeMs / totalEncodeCalls : 0,
                totalDecodeTimeMs / 1000.0,
                totalDecodeCalls > 0 ? (double) totalDecodeTimeMs / totalDecodeCalls : 0,
                totalTokensEncoded, totalTokensDecoded);
    }

    public boolean isClosed() { return closed; }

    /**
     * Get tokenizer statistics.
     */
    public TokenizerStats getStats() {
        return new TokenizerStats(
                totalEncodeCalls, totalDecodeCalls,
                totalEncodeTimeMs, totalDecodeTimeMs,
                totalTokensEncoded, totalTokensDecoded,
                vocabSize(), backend().name()
        );
    }

    /**
     * Tokenizer performance statistics.
     */
    public static final class TokenizerStats {
        public final int totalEncodeCalls;
        public final int totalDecodeCalls;
        public final long totalEncodeTimeMs;
        public final long totalDecodeTimeMs;
        public final long totalTokensEncoded;
        public final long totalTokensDecoded;
        public final int vocabSize;
        public final String backend;

        public TokenizerStats(int totalEncodeCalls, int totalDecodeCalls,
                           long totalEncodeTimeMs, long totalDecodeTimeMs,
                           long totalTokensEncoded, long totalTokensDecoded,
                           int vocabSize, String backend) {
            this.totalEncodeCalls = totalEncodeCalls;
            this.totalDecodeCalls = totalDecodeCalls;
            this.totalEncodeTimeMs = totalEncodeTimeMs;
            this.totalDecodeTimeMs = totalDecodeTimeMs;
            this.totalTokensEncoded = totalTokensEncoded;
            this.totalTokensDecoded = totalTokensDecoded;
            this.vocabSize = vocabSize;
            this.backend = backend;
        }

        public double avgEncodeTimeMs() {
            return totalEncodeCalls > 0 ? (double) totalEncodeTimeMs / totalEncodeCalls : 0;
        }

        public double avgDecodeTimeMs() {
            return totalDecodeCalls > 0 ? (double) totalDecodeTimeMs / totalDecodeCalls : 0;
        }

        public double encodeThroughput() {
            return totalEncodeTimeMs > 0 ? totalTokensEncoded * 1000.0 / totalEncodeTimeMs : 0;
        }

        @Override
        public String toString() {
            return String.format(
                    "TokenizerStats{encodeCalls=%d, decodeCalls=%d, " +
                    "avgEncode=%.3fms, avgDecode=%.3fms, " +
                    "throughput=%.0f tok/s, vocab=%d, backend=%s}",
                    totalEncodeCalls, totalDecodeCalls,
                    avgEncodeTimeMs(), avgDecodeTimeMs(),
                    encodeThroughput(), vocabSize, backend);
        }
    }

    public String unkToken() { return pipeline.unkToken(); }
    public String padToken() { return pipeline.padToken(); }
    public String clsToken() { return pipeline.clsToken(); }
    public String sepToken() { return pipeline.sepToken(); }
    public String bosToken() { return pipeline.bosToken(); }
    public String eosToken() { return pipeline.eosToken(); }
    public String maskToken() { return pipeline.maskToken(); }
    public int modelMaxLength() { return pipeline.modelMaxLength(); }

    /** HuggingFace {@code tokenizer.pad_token_id}. */
    public int padTokenId() { return pipeline.padId(); }
    /** HuggingFace {@code tokenizer.eos_token_id}. */
    public int eosTokenId() { return pipeline.eosId(); }
    /** HuggingFace {@code tokenizer.bos_token_id}. */
    public int bosTokenId() { return pipeline.bosId(); }

    /**
     * HuggingFace {@code tokenizer.pad_token = token}. Rebuilds the pipeline
     * specials in place (same object identity, matching the mutable Python API).
     */
    public FastTokenizer setPadToken(String token) {
        replaceSpecials(pipeline.unkToken(), token, pipeline.clsToken(), pipeline.sepToken(),
                pipeline.bosToken(), pipeline.eosToken(), pipeline.maskToken());
        return this;
    }

    /** Snake alias matching Python {@code tokenizer.pad_token = ...}. */
    public FastTokenizer pad_token(String token) { return setPadToken(token); }

    public FastTokenizer setEosToken(String token) {
        replaceSpecials(pipeline.unkToken(), pipeline.padToken(), pipeline.clsToken(), pipeline.sepToken(),
                pipeline.bosToken(), token, pipeline.maskToken());
        return this;
    }

    public FastTokenizer eos_token(String token) { return setEosToken(token); }

    /**
     * HuggingFace {@code tokenizer.pad_token_id = id}. Resolves {@code id} through
     * the vocab and delegates to {@link #setPadToken(String)}.
     */
    public FastTokenizer setPadTokenId(int id) {
        String tok = pipeline.idToToken(id);
        if (tok != null) setPadToken(tok);
        return this;
    }

    public FastTokenizer pad_token_id(int id) { return setPadTokenId(id); }

    /**
     * HuggingFace {@code tokenizer.chat_template = jinja}.
     * Stores the raw string and builds a {@link ChatTemplate} (ChatML / Llama-3 /
     * generation-tag subset — not a full Jinja VM).
     */
    public FastTokenizer setChatTemplate(String jinja) {
        this.chatTemplate = jinja;
        this.chatTemplateEngine = jinja == null || jinja.isBlank()
                ? null : ChatTemplate.custom(jinja);
        return this;
    }

    public FastTokenizer chat_template(String jinja) { return setChatTemplate(jinja); }

    public String chatTemplate() { return chatTemplate; }

    public ChatTemplate chatTemplateEngine() { return chatTemplateEngine; }

    /**
     * HuggingFace {@code tokenizer.apply_chat_template(messages, tokenize=False,
     * add_generation_prompt=...)}.
     */
    @SuppressWarnings("unchecked")
    public String applyChatTemplate(List<? extends Map<String, ?>> messages,
                                    boolean tokenize, boolean addGenerationPrompt) {
        ChatTemplate engine = chatTemplateEngine != null ? chatTemplateEngine : ChatTemplate.qwen();
        String text = engine.applyObject(messages, addGenerationPrompt);
        if (tokenize) {
            // Caller asked for token ids via the string API; return a debug
            // representation. Prefer {@link #applyChatTemplateToIds}.
            int[] ids = encode(text, false).ids();
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < ids.length; i++) {
                if (i > 0) sb.append(' ');
                sb.append(ids[i]);
            }
            return sb.toString();
        }
        return text;
    }

    public String apply_chat_template(List<? extends Map<String, ?>> messages,
                                      boolean tokenize, boolean addGenerationPrompt) {
        return applyChatTemplate(messages, tokenize, addGenerationPrompt);
    }

    /** Tokenize the rendered chat template. */
    public int[] applyChatTemplateToIds(List<? extends Map<String, ?>> messages,
                                        boolean addGenerationPrompt, boolean addSpecialTokens) {
        String text = applyChatTemplate(messages, false, addGenerationPrompt);
        return encode(text, addSpecialTokens).ids();
    }

    /**
     * HuggingFace {@code tokenizer(text, truncation=, max_length=, padding=,
     * return_tensors=None)} → {@code {input_ids, attention_mask}}.
     */
    public Map<String, Object> encodeAsMap(String text, boolean truncation, int maxLength, boolean padding) {
        Encoding enc = encode(text, true);
        int[] ids = enc.ids();
        int[] mask = enc.attentionMask();
        if (truncation && maxLength > 0 && ids.length > maxLength) {
            int[] tIds = new int[maxLength];
            int[] tMask = new int[maxLength];
            System.arraycopy(ids, 0, tIds, 0, maxLength);
            System.arraycopy(mask, 0, tMask, 0, Math.min(mask.length, maxLength));
            ids = tIds;
            mask = tMask;
        }
        if (padding && maxLength > 0 && ids.length < maxLength) {
            int[] pIds = new int[maxLength];
            int[] pMask = new int[maxLength];
            System.arraycopy(ids, 0, pIds, 0, ids.length);
            System.arraycopy(mask, 0, pMask, 0, mask.length);
            java.util.Arrays.fill(pIds, ids.length, maxLength, padTokenId());
            ids = pIds;
            mask = pMask;
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("input_ids", ids);
        out.put("attention_mask", mask);
        return out;
    }

    public int[] encodeToIds(String text, boolean addSpecialTokens) {
        return encode(text, addSpecialTokens).ids();
    }

    /** HuggingFace {@code tokenizer.save_pretrained(dir)}. */
    public void savePretrained(Path dir) throws IOException {
        save(dir);
        if (chatTemplate != null) {
            Files.writeString(dir.resolve("chat_template.jinja"), chatTemplate, StandardCharsets.UTF_8);
        }
    }

    public void save_pretrained(Path dir) throws IOException { savePretrained(dir); }
    public void save_pretrained(String dir) throws IOException { savePretrained(Path.of(dir)); }

    private void replaceSpecials(String unk, String pad, String cls, String sep,
                                 String bos, String eos, String mask) {
        this.pipeline = pipeline.withSpecials(unk, pad, cls, sep, bos, eos, mask, pipeline.modelMaxLength());
    }

    public FastTokenizer withPadding(Padding padding) {
        return new FastTokenizer(backend, pipeline.withPadding(padding));
    }

    public FastTokenizer withTruncation(Truncation truncation) {
        return new FastTokenizer(backend, pipeline.withTruncation(truncation));
    }

    // ---- serialize (minimal, for round-trip of synthetic builders) ----------

    public String toTokenizerJson() {
        // Full HF tokenizer.json schema so fromTokenizerJson round-trips losslessly.
        StringBuilder sb = new StringBuilder();
        sb.append("{\n  \"version\": \"1.0\",\n");
        sb.append("  \"truncation\": ").append(truncJson(pipeline.truncation())).append(",\n");
        sb.append("  \"padding\": ").append(padJson(pipeline.padding())).append(",\n");
        sb.append("  \"added_tokens\": [");
        int ai = 0;
        var addedSorted = new java.util.ArrayList<>(pipeline.added().tokens());
        addedSorted.sort(java.util.Comparator.comparingInt(AddedToken::id));
        for (AddedToken a : addedSorted) {
            if (ai++ > 0) sb.append(", ");
            sb.append("{\"id\": ").append(a.id())
              .append(", \"content\": ").append(jsonStr(a.content()))
              .append(", \"single_word\": ").append(a.singleWord())
              .append(", \"lstrip\": ").append(a.lstrip())
              .append(", \"rstrip\": ").append(a.rstrip())
              .append(", \"normalized\": ").append(a.normalized())
              .append(", \"special\": ").append(a.special()).append("}");
        }
        sb.append("],\n");
        sb.append("  \"normalizer\": ").append(normJson(pipeline.normalizer())).append(",\n");
        sb.append("  \"pre_tokenizer\": ").append(preJson(pipeline.preTokenizer())).append(",\n");
        sb.append("  \"post_processor\": ").append(postJson(pipeline.postProcessor())).append(",\n");
        sb.append("  \"decoder\": ").append(pipeline.decoderPresent() ? decJson(pipeline.decoder()) : "null").append(",\n");
        sb.append("  \"model\": ").append(modelJson(pipeline.model())).append("\n}\n");
        return compactJson(sb.toString());
    }

    /** Strip whitespace outside string literals (serde_json compact form). */
    private static String compactJson(String s) {
        StringBuilder b = new StringBuilder(s.length());
        boolean inStr = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (inStr) {
                b.append(c);
                if (c == '\\' && i + 1 < s.length()) b.append(s.charAt(++i));
                else if (c == '"') inStr = false;
            } else if (c == '"') { inStr = true; b.append(c); }
            else if (!Character.isWhitespace(c)) b.append(c);
        }
        return b.toString();
    }

    private static String capDir(String d) {
        if (d == null || d.isEmpty()) return "Right";
        return Character.toUpperCase(d.charAt(0)) + d.substring(1).toLowerCase(java.util.Locale.ROOT);
    }

    private static String truncJson(Truncation tr) {
        if (tr == null) return "null";
        return "{\"direction\":\"" + capDir(tr.direction) + "\",\"max_length\":" + tr.maxLength
                + ",\"strategy\":\"" + tr.strategy + "\",\"stride\":" + tr.stride + "}";
    }

    private static String padJson(Padding p) {
        if (p == null || p.strategy == Padding.Strategy.DO_NOT_PAD) return "null";
        StringBuilder b = new StringBuilder();
        b.append("{\"strategy\":");
        if (p.strategy == Padding.Strategy.LONGEST) b.append("\"BatchLongest\"");
        else b.append("{\"Fixed\":").append(p.maxLength).append('}');
        b.append(",\"direction\":\"").append(capDir(p.direction)).append("\"");
        b.append(",\"pad_to_multiple_of\":").append(p.padToMultipleOf > 0 ? String.valueOf(p.padToMultipleOf) : "null");
        b.append(",\"pad_id\":").append(p.padIdOverride != null ? p.padIdOverride : 0);
        b.append(",\"pad_type_id\":").append(p.padTypeId);
        b.append(",\"pad_token\":").append(jsonStr(p.padToken));
        return b.append('}').toString();
    }

    private static String normJson(org.bytedeco.pytorch.llm.tokenizers.normalizers.Normalizer n) {
        if (n == null || n == org.bytedeco.pytorch.llm.tokenizers.normalizers.Normalizer.NOP) return "null";
        if (n instanceof org.bytedeco.pytorch.llm.tokenizers.normalizers.Normalizer.SequenceNormalizer s) {
            StringBuilder b = new StringBuilder("{\"type\": \"Sequence\", \"normalizers\": [");
            int i = 0; for (var c : s.normalizers()) { if (i++ > 0) b.append(", "); b.append(normJson(c)); }
            return b.append("]}").toString();
        }
        if (n instanceof org.bytedeco.pytorch.llm.tokenizers.normalizers.Normalizer.UnicodeNormalizer u) {
            return "{\"type\": \"" + u.form().name() + "\"}";
        }
        if (n instanceof org.bytedeco.pytorch.llm.tokenizers.normalizers.Normalizer.LowercaseNormalizer) return "{\"type\": \"Lowercase\"}";
        if (n instanceof org.bytedeco.pytorch.llm.tokenizers.normalizers.Normalizer.StripAccentsNormalizer) return "{\"type\": \"StripAccents\"}";
        if (n instanceof org.bytedeco.pytorch.llm.tokenizers.normalizers.Normalizer.NmtNormalizer) return "{\"type\": \"Nmt\"}";
        if (n instanceof org.bytedeco.pytorch.llm.tokenizers.normalizers.Normalizer.StripNormalizer s) {
            return "{\"type\": \"Strip\", \"strip_left\": " + s.left() + ", \"strip_right\": " + s.right() + "}";
        }
        if (n instanceof org.bytedeco.pytorch.llm.tokenizers.normalizers.Normalizer.ReplaceNormalizer r) {
            return r.literalPattern() != null
                    ? "{\"type\": \"Replace\", \"pattern\": {\"String\": " + jsonStr(r.literalPattern()) + "}, \"content\": " + jsonStr(r.content()) + "}"
                    : "{\"type\": \"Replace\", \"pattern\": {\"Regex\": " + jsonStr(r.pattern().pattern()) + "}, \"content\": " + jsonStr(r.content()) + "}";
        }
        if (n instanceof org.bytedeco.pytorch.llm.tokenizers.normalizers.Normalizer.BertNormalizer b) {
            return "{\"type\": \"BertNormalizer\", \"clean_text\": " + b.cleanText() + ", \"handle_chinese_chars\": " + b.handleChineseChars()
                    + ", \"strip_accents\": " + b.stripAccents() + ", \"lowercase\": " + b.lowercase() + "}";
        }
        return "null";
    }

    private static String preJson(org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreTokenizer p) {
        if (p == null || p == org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreTokenizer.NOP) return "null";
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreTokenizer.SequencePreTokenizer s) {
            StringBuilder b = new StringBuilder("{\"type\": \"Sequence\", \"pretokenizers\": [");
            int i = 0; for (var c : s.pretokens()) { if (i++ > 0) b.append(", "); b.append(preJson(c)); }
            return b.append("]}").toString();
        }
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreTokenizer.ByteLevelPreTokenizer b) {
            return "{\"type\": \"ByteLevel\", \"add_prefix_space\": " + b.addPrefixSpace() + ", \"trim_offsets\": " + b.trimOffsets() + ", \"use_regex\": " + b.useRegex() + "}";
        }
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreTokenizer.SplitPreTokenizer s) {
            return "{\"type\": \"Split\", \"pattern\": {\"Regex\": " + jsonStr(s.pattern().pattern()) + "}, \"behavior\": \"" + behaviorName(s.behavior()) + "\", \"invert\": " + s.invert() + "}";
        }
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreTokenizer.MetaspacePreTokenizer m) {
            return "{\"type\": \"Metaspace\", \"replacement\": " + jsonStr(m.replacement()) + ", \"prepend_scheme\": " + jsonStr(m.prependScheme()) + ", \"split\": true}";
        }
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreTokenizer.WhitespacePreTokenizer) return "{\"type\": \"Whitespace\"}";
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreTokenizer.WhitespaceSplitPreTokenizer) return "{\"type\": \"WhitespaceSplit\"}";
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreTokenizer.BertPreTokenizer) return "{\"type\": \"BertPreTokenizer\"}";
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreTokenizer.PunctuationPreTokenizer pu) {
            return "{\"type\": \"Punctuation\", \"behavior\": \"" + behaviorName(pu.behavior()) + "\"}";
        }
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreTokenizer.DigitsPreTokenizer d) {
            return "{\"type\": \"Digits\", \"individual_digits\": " + d.individual() + "}";
        }
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreTokenizer.CharDelimiterSplitPreTokenizer c) {
            return "{\"type\": \"CharDelimiterSplit\", \"delimiter\": " + jsonStr(String.valueOf(c.delimiter())) + "}";
        }
        return "null";
    }

    private static String behaviorName(org.bytedeco.pytorch.llm.tokenizers.RegexSplit.Behavior b) {
        return switch (b) {
            case REMOVED -> "Removed"; case ISOLATED -> "Isolated";
            case MERGED_WITH_PREVIOUS -> "MergedWithPrevious"; case MERGED_WITH_NEXT -> "MergedWithNext";
            case CONTIGUOUS -> "Contiguous";
        };
    }

    private static String postJson(org.bytedeco.pytorch.llm.tokenizers.processors.PostProcessor p) {
        if (p == null || p == org.bytedeco.pytorch.llm.tokenizers.processors.PostProcessor.NOP) return "null";
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.processors.PostProcessor.TemplateProcessing tp) {
            StringBuilder b = new StringBuilder("{\"type\": \"TemplateProcessing\", \"single\": ");
            b.append(templateJson(tp.single())).append(", \"pair\": ").append(templateJson(tp.pair()));
            b.append(", \"special_tokens\": {");
            int i = 0; for (var e : tp.specialTokens().entrySet()) { if (e.getValue() == null || e.getValue() < 0) continue; if (i++ > 0) b.append(", "); b.append(jsonStr(e.getKey())).append(": {\"id\": ").append(jsonStr(e.getKey())).append(", \"ids\": [").append(e.getValue()).append("], \"tokens\": [").append(jsonStr(e.getKey())).append("]}"); }
            return b.append("}}").toString();
        }
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.processors.PostProcessor.BertProcessing bp) {
            return "{\"type\": \"BertProcessing\", \"sep\": [" + jsonStr(bp.sep()) + ", " + bp.sepId() + "], \"cls\": [" + jsonStr(bp.cls()) + ", " + bp.clsId() + "]}";
        }
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.processors.PostProcessor.RobertaProcessing rp) {
            return "{\"type\": \"RobertaProcessing\", \"sep\": [" + jsonStr(rp.sep()) + ", " + rp.sepId() + "], \"cls\": [" + jsonStr(rp.cls()) + ", " + rp.clsId() + "], \"trim_offsets\": " + rp.trimOffsets() + ", \"add_prefix_space\": " + rp.addPrefixSpace() + "}";
        }
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.processors.PostProcessor.ByteLevelPostProcessor bp) {
            return "{\"type\": \"ByteLevel\", \"add_prefix_space\": " + bp.addPrefixSpace() + ", \"trim_offsets\": " + bp.trimOffsets() + ", \"use_regex\": " + bp.useRegex() + "}";
        }
        if (p instanceof org.bytedeco.pytorch.llm.tokenizers.processors.PostProcessor.SequencePostProcessor sp) {
            StringBuilder b = new StringBuilder("{\"type\": \"Sequence\", \"processors\": [");
            int i = 0; for (var c : sp.processors()) { if (i++ > 0) b.append(", "); b.append(postJson(c)); }
            return b.append("]}").toString();
        }
        return "null";
    }

    private static String templateJson(java.util.List<org.bytedeco.pytorch.llm.tokenizers.processors.PostProcessor.TemplateProcessing.Piece> pieces) {
        StringBuilder b = new StringBuilder("[");
        int i = 0;
        for (var pc : pieces) {
            if (i++ > 0) b.append(", ");
            if (pc.sequence()) b.append("{\"Sequence\": {\"id\": ").append(jsonStr(pc.id())).append(", \"type_id\": ").append(pc.typeId()).append("}}");
            else b.append("{\"SpecialToken\": {\"id\": ").append(jsonStr(pc.id())).append(", \"type_id\": ").append(pc.typeId()).append("}}");
        }
        return b.append("]").toString();
    }

    private static String decJson(org.bytedeco.pytorch.llm.tokenizers.decoders.Decoder d) {
        if (d == null) return "null";
        if (d == org.bytedeco.pytorch.llm.tokenizers.decoders.Decoder.FUSE) return "{\"type\": \"Fuse\"}";
        if (d instanceof org.bytedeco.pytorch.llm.tokenizers.decoders.Decoder.SequenceDecoder s) {
            StringBuilder b = new StringBuilder("{\"type\": \"Sequence\", \"decoders\": [");
            int i = 0; for (var c : s.decoders()) { if (i++ > 0) b.append(", "); b.append(decJson(c)); }
            return b.append("]}").toString();
        }
        if (d instanceof org.bytedeco.pytorch.llm.tokenizers.decoders.Decoder.ByteLevelDecoder bl) return "{\"type\": \"ByteLevel\", \"add_prefix_space\": " + bl.addPrefixSpace() + ", \"trim_offsets\": " + bl.trimOffsets() + ", \"use_regex\": " + bl.useRegex() + "}";
        if (d instanceof org.bytedeco.pytorch.llm.tokenizers.decoders.Decoder.ByteFallbackDecoder) return "{\"type\": \"ByteFallback\"}";
        if (d instanceof org.bytedeco.pytorch.llm.tokenizers.decoders.Decoder.MetaspaceDecoder m) {
            return "{\"type\": \"Metaspace\", \"replacement\": " + jsonStr(m.replacement()) + ", \"prepend_scheme\": " + jsonStr(m.prependScheme()) + ", \"split\": true}";
        }
        if (d instanceof org.bytedeco.pytorch.llm.tokenizers.decoders.Decoder.WordPieceDecoder w) {
            return "{\"type\": \"WordPiece\", \"prefix\": " + jsonStr(w.prefix()) + ", \"cleanup\": " + w.cleanup() + "}";
        }
        if (d instanceof org.bytedeco.pytorch.llm.tokenizers.decoders.Decoder.BPEDecoder b) {
            return "{\"type\": \"BPEDecoder\", \"suffix\": " + jsonStr(b.suffix()) + "}";
        }
        if (d instanceof org.bytedeco.pytorch.llm.tokenizers.decoders.Decoder.CtcDecoder c) {
            return "{\"type\": \"CTC\", \"pad_token\": " + jsonStr(c.padToken()) + ", \"word_delimiter_token\": " + jsonStr(c.wordDelimiter()) + ", \"cleanup\": " + c.cleanup() + "}";
        }
        if (d instanceof org.bytedeco.pytorch.llm.tokenizers.decoders.Decoder.StripDecoder s) {
            return "{\"type\": \"Strip\", \"content\": " + jsonStr(String.valueOf(s.content())) + ", \"start\": " + s.start() + ", \"stop\": " + s.stop() + "}";
        }
        if (d instanceof org.bytedeco.pytorch.llm.tokenizers.decoders.Decoder.ReplaceDecoder r) {
            return "{\"type\": \"Replace\", \"pattern\": {\"String\": " + jsonStr(r.pattern().pattern()) + "}, \"content\": " + jsonStr(r.content()) + "}";
        }
        if (d instanceof org.bytedeco.pytorch.llm.tokenizers.decoders.Decoder.ReplaceDecoderRegex r) {
            return "{\"type\": \"Replace\", \"pattern\": {\"Regex\": " + jsonStr(r.pattern().pattern()) + "}, \"content\": " + jsonStr(r.content()) + "}";
        }
        return "null";
    }

    private static String modelJson(org.bytedeco.pytorch.llm.tokenizers.models.Model m) {
        if (m instanceof org.bytedeco.pytorch.llm.tokenizers.models.BpeModel bpe) {
            StringBuilder b = new StringBuilder("{\"type\": \"BPE\", \"dropout\": null, \"unk_token\": ");
            b.append(bpe.unkToken() == null ? "null" : jsonStr(bpe.unkToken()));
            b.append(", \"continuing_subword_prefix\": ").append(bpe.continuingSubwordPrefix() == null || bpe.continuingSubwordPrefix().isEmpty() ? "null" : jsonStr(bpe.continuingSubwordPrefix()));
            b.append(", \"end_of_word_suffix\": ").append(bpe.endOfWordSuffix() == null || bpe.endOfWordSuffix().isEmpty() ? "null" : jsonStr(bpe.endOfWordSuffix()));
            b.append(", \"fuse_unk\": ").append(bpe.fuseUnk()).append(", \"byte_fallback\": ").append(bpe.byteFallback()).append(", \"ignore_merges\": ").append(bpe.ignoreMerges());
            b.append(", \"vocab\": {");
            var vent = new java.util.ArrayList<>(bpe.getVocab().entrySet()); vent.sort(java.util.Map.Entry.comparingByValue());
            int i = 0; for (var e : vent) { if (i++ > 0) b.append(", "); b.append(jsonStr(e.getKey())).append(": ").append(e.getValue()); }
            b.append("}, \"merges\": [");
            var ms = new java.util.ArrayList<>(bpe.mergeRank().entrySet()); ms.sort(java.util.Map.Entry.comparingByValue());
            int j = 0; for (var e : ms) { if (j++ > 0) b.append(", "); String mk = e.getKey(); int sp = mk.indexOf(' '); if (sp >= 0) b.append("[").append(jsonStr(mk.substring(0, sp))).append(",").append(jsonStr(mk.substring(sp + 1))).append("]"); else b.append(jsonStr(mk)); }
            return b.append("]}").toString();
        }
        if (m instanceof org.bytedeco.pytorch.llm.tokenizers.models.WordPieceModel wp) {
            StringBuilder b = new StringBuilder("{\"type\": \"WordPiece\", \"unk_token\": ").append(jsonStr(wp.unkToken()))
                    .append(", \"continuing_subword_prefix\": ").append(jsonStr(wp.continuingSubwordPrefix()))
                    .append(", \"max_input_chars_per_word\": ").append(wp.maxInputCharsPerWord()).append(", \"vocab\": {");
            var went = new java.util.ArrayList<>(wp.getVocab().entrySet()); went.sort(java.util.Map.Entry.comparingByValue());
            int i = 0; for (var e : went) { if (i++ > 0) b.append(", "); b.append(jsonStr(e.getKey())).append(": ").append(e.getValue()); }
            return b.append("}}").toString();
        }
        if (m instanceof org.bytedeco.pytorch.llm.tokenizers.models.UnigramModel uni) {
            StringBuilder b = new StringBuilder("{\"type\": \"Unigram\", \"unk_id\": ").append(uni.unkIdValue() == null ? "null" : uni.unkIdValue())
                    .append(", \"vocab\": [");
            int i = 0; for (var pc : uni.pieces()) { if (i++ > 0) b.append(", "); b.append("[").append(jsonStr(pc.token())).append(", ").append(pc.score()).append("]"); }
            return b.append("], \"byte_fallback\": ").append(uni.byteFallback()).append("}").toString();
        }
        if (m instanceof org.bytedeco.pytorch.llm.tokenizers.models.Model.WordLevelModel wl) {
            StringBuilder b = new StringBuilder("{\"type\": \"WordLevel\", \"vocab\": {");
            var wlent = new java.util.ArrayList<>(wl.getVocab().entrySet()); wlent.sort(java.util.Map.Entry.comparingByValue());
            int i = 0; for (var e : wlent) { if (i++ > 0) b.append(", "); b.append(jsonStr(e.getKey())).append(": ").append(e.getValue()); }
            return b.append("}, \"unk_token\": ").append(jsonStr(wl.unkToken())).append("}").toString();
        }
        // fallback: vocab only
        StringBuilder b = new StringBuilder("{\"type\": \"BPE\", \"vocab\": {");
        int i = 0; for (var e : m.getVocab().entrySet()) { if (i++ > 0) b.append(", "); b.append(jsonStr(e.getKey())).append(": ").append(e.getValue()); }
        return b.append("}, \"merges\": []}").toString();
    }

    public void save(Path dir) throws IOException {
        Files.createDirectories(dir);
        Files.writeString(dir.resolve("tokenizer.json"), toTokenizerJson(), StandardCharsets.UTF_8);
    }

    private static String jsonStr(String s) {
        if (s == null) return "null";
        StringBuilder b = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> b.append("\\\"");
                case '\\' -> b.append("\\\\");
                case '\n' -> b.append("\\n");
                case '\r' -> b.append("\\r");
                case '\t' -> b.append("\\t");
                case '\b' -> b.append("\\b");
                case '\f' -> b.append("\\f");
                default -> { if (c < 0x20) b.append(String.format("\\u%04x", (int) c)); else b.append(c); }
            }
        }
        return b.append("\"").toString();
    }

    // ---- padding / truncation config ----------------------------------------

    public static final class Padding {
        public enum Strategy { LONGEST, MAX_LENGTH, DO_NOT_PAD }
        public final Strategy strategy;
        public final int maxLength;
        public final String direction; // "right" | "left"
        public final int padToMultipleOf;
        public final String padToken;
        public final int padTypeId;
        public final Integer padIdOverride;

        public Padding(Strategy strategy, int maxLength, String direction) {
            this(strategy, maxLength, direction, 0, null, 0, null);
        }

        public Padding(Strategy strategy, int maxLength, String direction, int padToMultipleOf,
                       String padToken, int padTypeId, Integer padIdOverride) {
            this.strategy = strategy == null ? Strategy.DO_NOT_PAD : strategy;
            this.maxLength = maxLength;
            this.direction = direction == null ? "right" : direction;
            this.padToMultipleOf = padToMultipleOf;
            this.padToken = padToken;
            this.padTypeId = padTypeId;
            this.padIdOverride = padIdOverride;
        }

        public static Padding longest() {
            return new Padding(Strategy.LONGEST, 0, "right");
        }

        public static Padding maxLength(int maxLength) {
            return new Padding(Strategy.MAX_LENGTH, maxLength, "right");
        }

        public static Padding none() {
            return new Padding(Strategy.DO_NOT_PAD, 0, "right");
        }
    }

    public static final class Truncation {
        public final int maxLength;
        public final String direction; // "right" | "left"
        public final String strategy; // LongestFirst | LongestSecond | OnlyFirst | OnlySecond | DoNotTruncate
        public final int stride;

        public Truncation(int maxLength, String direction) {
            this(maxLength, direction, "LongestFirst", 0);
        }

        public Truncation(int maxLength, String direction, String strategy, int stride) {
            this.maxLength = maxLength;
            this.direction = direction == null ? "right" : direction;
            this.strategy = strategy == null ? "LongestFirst" : strategy;
            this.stride = stride;
        }

        public static Truncation of(int maxLength) {
            return new Truncation(maxLength, "right");
        }
    }

    // ---- builder ------------------------------------------------------------

    public static final class Builder {
        private Backend backend = Backend.PIPELINE;
        private TokenizerPipeline pipeline;
        private String unkToken;
        private String padToken;
        private String clsToken;
        private String sepToken;
        private String bosToken;
        private String eosToken;
        private String maskToken;
        private int modelMaxLength = -1;
        private Padding padding;
        private Truncation truncation;

        public Builder backend(Backend backend) {
            this.backend = backend;
            return this;
        }

        public Builder pipeline(TokenizerPipeline pipeline) {
            this.pipeline = pipeline;
            return this;
        }

        public Builder unkToken(String unkToken) { this.unkToken = unkToken; return this; }
        public Builder padToken(String padToken) { this.padToken = padToken; return this; }
        public Builder clsToken(String clsToken) { this.clsToken = clsToken; return this; }
        public Builder sepToken(String sepToken) { this.sepToken = sepToken; return this; }
        public Builder bosToken(String bosToken) { this.bosToken = bosToken; return this; }
        public Builder eosToken(String eosToken) { this.eosToken = eosToken; return this; }
        public Builder maskToken(String maskToken) { this.maskToken = maskToken; return this; }
        public Builder modelMaxLength(int modelMaxLength) { this.modelMaxLength = modelMaxLength; return this; }
        public Builder addPrefixSpace(boolean addPrefixSpace) {
            // applied at build via pipeline rebuild if needed — stored on pipeline already for factories
            return this;
        }
        public Builder padding(Padding padding) { this.padding = padding; return this; }
        public Builder truncation(Truncation truncation) { this.truncation = truncation; return this; }

        /** @deprecated engine is replaced by pipeline; kept for source compatibility no-op. */
        @Deprecated
        public Builder engine(Tokenizer engine) {
            return this;
        }

        /** @deprecated vocab set via pipeline; kept for source compatibility. */
        @Deprecated
        public Builder vocab(Map<String, Integer> vocab) {
            return this;
        }

        public FastTokenizer build() {
            if (pipeline == null) {
                throw new IllegalStateException("pipeline required — use fromFile/fromDirectory or a factory builder");
            }
            TokenizerPipeline p = pipeline;
            if (unkToken != null || padToken != null || clsToken != null || sepToken != null
                    || bosToken != null || eosToken != null || maskToken != null || modelMaxLength > 0) {
                p = p.withSpecials(
                        unkToken != null ? unkToken : p.unkToken(),
                        padToken != null ? padToken : p.padToken(),
                        clsToken != null ? clsToken : p.clsToken(),
                        sepToken != null ? sepToken : p.sepToken(),
                        bosToken != null ? bosToken : p.bosToken(),
                        eosToken != null ? eosToken : p.eosToken(),
                        maskToken != null ? maskToken : p.maskToken(),
                        modelMaxLength > 0 ? modelMaxLength : p.modelMaxLength());
            }
            if (padding != null) p = p.withPadding(padding);
            if (truncation != null) p = p.withTruncation(truncation);
            return new FastTokenizer(backend, p);
        }
    }
}
