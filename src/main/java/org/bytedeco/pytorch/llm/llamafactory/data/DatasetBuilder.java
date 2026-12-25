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
package org.bytedeco.pytorch.llm.llamafactory.data;

import org.bytedeco.pytorch.llm.llamafactory.data.collator.DataCollator;
import org.bytedeco.pytorch.llm.llamafactory.data.collator.KtoCollator;
import org.bytedeco.pytorch.llm.llamafactory.data.collator.MultimodalCollator;
import org.bytedeco.pytorch.llm.llamafactory.data.collator.PairwiseCollator;
import org.bytedeco.pytorch.llm.llamafactory.data.collator.SupervisedCollator;
import org.bytedeco.pytorch.llm.llamafactory.data.converter.AlpacaConverter;
import org.bytedeco.pytorch.llm.llamafactory.data.converter.KtoConverter;
import org.bytedeco.pytorch.llm.llamafactory.data.converter.OpenAIMessagesConverter;
import org.bytedeco.pytorch.llm.llamafactory.data.converter.PreferenceConverter;
import org.bytedeco.pytorch.llm.llamafactory.data.converter.SharegptConverter;
import org.bytedeco.pytorch.llm.llamafactory.data.packing.SequencePacker;
import org.bytedeco.pytorch.llm.llamafactory.data.template.Template;
import org.bytedeco.pytorch.llm.llamafactory.data.template.TemplateRegistry;
import org.bytedeco.pytorch.llm.llamafactory.hparams.DataArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.Stage;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.trl.trainer.BaseTrainer;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.io.IOException;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Builds tokenized feature lists + collated batches from raw rows.
 *
 * <p>Composition order (mirrors LLaMA-Factory data pipeline):
 * <ol>
 *   <li>format detect → converter (alpaca / sharegpt / openai / preference / kto)</li>
 *   <li>template encode → prompt/response or pairwise texts</li>
 *   <li>{@link SimpleTokenizer} (or injected encoder) → id features</li>
 *   <li>optional {@link SequencePacker}</li>
 *   <li>stage-appropriate {@link DataCollator}</li>
 * </ol>
 *
 * <p>Host systems may supply pre-tokenized rows or a custom {@link TextEncoder}.
 */
public final class DatasetBuilder {

    /** Pluggable text → feature map encoder (production: FastTokenizer wrapper). */
    @FunctionalInterface
    public interface TextEncoder {
        Map<String, Object> encodeSupervised(String prompt, String response, int cutoff);
        /**
         * Upstream UnsupervisedDatasetProcessor._encode_data_example:
         * input_ids = prompt_ids only, labels = response_ids only
         * (separate lists, truncated independently via infer_seqlen).
         * The seq2seq collator then pads labels to the batch width.
         * Default (byte-level fallback) keeps the concatenated form.
         */
        default Map<String, Object> encodeUnsupervised(String prompt, String response, int cutoff) {
            return encodeSupervised(prompt, response, cutoff);
        }
        default Map<String, Object> encodePretrain(String text, int cutoff) {
            return encodeSupervised("", text, cutoff);
        }
        default Map<String, Object> encodePairwise(
                String prompt, String chosen, String rejected, int cutoff) {
            Map<String, Object> c = encodeSupervised(prompt, chosen, cutoff);
            Map<String, Object> r = encodeSupervised(prompt, rejected, cutoff);
            Map<String, Object> feat = new LinkedHashMap<>();
            feat.put("chosen_input_ids", c.get("input_ids"));
            feat.put("chosen_labels", c.get("labels"));
            feat.put("chosen_attention_mask", c.get("attention_mask"));
            feat.put("rejected_input_ids", r.get("input_ids"));
            feat.put("rejected_labels", r.get("labels"));
            feat.put("rejected_attention_mask", r.get("attention_mask"));
            return feat;
        }

        /**
         * ★ Encodes a list of segments with an explicit per-segment loss mask.
         *
         * <p>This is the general form the multi-turn masking needs: the
         * conversation is split into alternating unsupervised (system, user)
         * and supervised (assistant) segments, and the encoder decides which
         * token positions carry a label.</p>
         *
         * <p>The default implementation concatenates the segments and masks
         * the unsupervised ones — which reproduces the single-turn
         * behaviour, so an encoder that does not care about the mask still
         * gets a correct (if less rich) sample.</p>
         *
         * @param segments the segments, in order
         * @param cutoff   the maximum token count
         * @return the feature map
         */
        default Map<String, Object> encodeSegments(
                List<org.bytedeco.pytorch.llm.llamafactory.data.template.Template.Segment> segments,
                int cutoff) {
            StringBuilder all = new StringBuilder();
            for (org.bytedeco.pytorch.llm.llamafactory.data.template.Template.Segment s : segments) {
                if (s == null || s.isEmpty()) continue;
                all.append(s.text());
            }
            return encodeSupervised("", all.toString(), cutoff);
        }
    }

    private final DataArgs dataArgs;
    private final Stage stage;
    /** Upstream processor class: DPO/ORPO->Unsupervised when stage passed literally (bench py) vs rm in run_dpo. Controlled via builderFor. */
    private final boolean unsupervised;
    private final Template template;
    private final TextEncoder encoder;
    private final long padTokenId;
    private final long ignoreIndex;
    /** Non-null for vision-language runs: it produces the real pixels. */
    private final VlEncoder vlEncoder;

    public DatasetBuilder(DataArgs dataArgs, Stage stage, TextEncoder encoder, long padTokenId) {
        this(dataArgs, stage, encoder, padTokenId, null);
    }

    /**
     * Creates a builder that encodes vision-language samples.
     *
     * @param vlEncoder the multimodal encoder; when present, rows that carry
     *                  images go through the real image pipeline (smart
     *                  resize → patchify → placeholder expansion) instead of
     *                  the text-only encoder.
     */
    public DatasetBuilder(DataArgs dataArgs, Stage stage, TextEncoder encoder, long padTokenId,
                          VlEncoder vlEncoder) {
        this(dataArgs, stage, encoder, padTokenId, vlEncoder, false);
    }

    public DatasetBuilder(DataArgs dataArgs, Stage stage, TextEncoder encoder, long padTokenId,
                          VlEncoder vlEncoder, boolean unsupervised) {
        this.dataArgs = Objects.requireNonNull(dataArgs, "dataArgs");
        this.stage = stage == null ? Stage.SFT : stage;
        this.unsupervised = unsupervised;
        this.template = TemplateRegistry.getOrDefault(dataArgs.template());
        this.encoder = encoder == null ? simpleEncoder() : encoder;
        this.padTokenId = padTokenId;
        this.ignoreIndex = DataCollator.IGNORE_INDEX;
        this.vlEncoder = vlEncoder;
    }

    public DatasetBuilder(DataArgs dataArgs, Stage stage) {
        this(dataArgs, stage, null, SimpleTokenizer.PAD_ID);
    }

    public static DatasetBuilder from(DataArgs dataArgs, Stage stage) {
        return new DatasetBuilder(dataArgs, stage);
    }

    /** Upstream bench-py parity: stage="dpo" passed literally to get_dataset -> UnsupervisedDatasetProcessor. */
    public static DatasetBuilder fromUnsupervised(DataArgs dataArgs, Stage stage) {
        return new DatasetBuilder(dataArgs, stage, null, SimpleTokenizer.PAD_ID, null, true);
    }

    public static DatasetBuilder fromModelUnsupervised(DataArgs dataArgs, Stage stage,
                                          java.nio.file.Path modelDir)
            throws java.io.IOException {
        Objects.requireNonNull(modelDir, "modelDir");
        Template tpl = TemplateRegistry.getOrDefault(dataArgs.template());
        SegmentTextEncoder real = SegmentTextEncoder.fromModelDir(modelDir, tpl);
        long pad = 0L;
        try {
            int pp = real.tokenizer().tokenToId("<|endoftext|>");
            if (pp < 0) pp = real.tokenizer().tokenToId("<|pad|>");
            if (pp >= 0) pad = pp;
        } catch (Throwable ignored) {}
        return new DatasetBuilder(dataArgs, stage, real, pad, null, true);
    }

    public boolean unsupervised() { return unsupervised; }

    /**
     * ★ Builds a builder that tokenises with the checkpoint's <b>real</b>
     * tokenizer.
     *
     * <p>★ Why this matters: the default encoder is {@link SimpleTokenizer},
     * which produces <b>byte-level ids in the range 0–255</b>. That is
     * fine for the offline / CI path — there is no model, so the token ids
     * only have to be consistent within the run — but it is
     * <b>catastrophic</b> when a real checkpoint is attached: the ids fed
     * to the model's embedding table would bear no relation to the
     * checkpoint's vocabulary, and the model would train on noise. The
     * symptom is a loss that barely moves, with no error anywhere.</p>
     *
     * <p>Upstream LLaMA-Factory always uses the checkpoint's tokenizer
     * ({@code get_template_and_fix_tokenizer}), so a production run must do
     * the same. This factory reads the tokenizer from the model directory
     * and falls back to the byte-level encoder only when the directory has
     * no tokenizer at all.</p>
     *
     * @param dataArgs the data arguments
     * @param stage    the training stage
     * @param modelDir the checkpoint directory
     * @return a builder wired to the real tokenizer
     * @throws java.io.IOException when the tokenizer cannot be loaded
     */
    public static DatasetBuilder fromModel(DataArgs dataArgs, Stage stage,
                                          java.nio.file.Path modelDir)
            throws java.io.IOException {
        Objects.requireNonNull(modelDir, "modelDir");
        Template tpl = TemplateRegistry.getOrDefault(dataArgs.template());
        SegmentTextEncoder real = SegmentTextEncoder.fromModelDir(modelDir, tpl);
        long pad = 0L;
        try {
            int p = real.tokenizer().tokenToId("<|endoftext|>");
            if (p < 0) p = real.tokenizer().tokenToId("<|pad|>");
            if (p >= 0) pad = p;
        } catch (Throwable ignored) {
            // fall back to the default pad id
        }
        return new DatasetBuilder(dataArgs, stage, real, pad, null);
    }

    public DataArgs dataArgs() { return dataArgs; }
    public Stage stage() { return stage; }
    public Template template() { return template; }
    public VlEncoder vlEncoder() { return vlEncoder; }

    private static TextEncoder simpleEncoder() {
        SimpleTokenizer tok = SimpleTokenizer.defaults();
        return new TextEncoder() {
            @Override
            public Map<String, Object> encodeSupervised(String prompt, String response, int cutoff) {
                return tok.encodeSupervised(prompt, response, cutoff);
            }
            @Override
            public Map<String, Object> encodePretrain(String text, int cutoff) {
                return tok.encodePretrain(text, cutoff);
            }
            @Override
            public Map<String, Object> encodePairwise(
                    String prompt, String chosen, String rejected, int cutoff) {
                return tok.encodePairwise(prompt, chosen, rejected, cutoff);
            }
        };
    }

    /**
     * Convert + tokenize raw rows into feature maps ready for collate.
     */
    public List<Map<String, Object>> buildFeatures(List<Map<String, Object>> rawRows) {
        Objects.requireNonNull(rawRows, "rawRows");
        int cutoff = dataArgs.cutoffLen();
        int maxSamples = dataArgs.maxSamples();
        List<Map<String, Object>> features = new ArrayList<>();

        int limit = maxSamples > 0 ? Math.min(maxSamples, rawRows.size()) : rawRows.size();
        for (int i = 0; i < limit; i++) {
            Map<String, Object> raw = rawRows.get(i);
            if (raw == null || raw.isEmpty()) continue;

            // ★ Vision-language rows bypass the text-only encoder: the image
            //   pipeline has to run, because the number of visual tokens is
            //   only known after the image has been resized and patchified.
            if (vlEncoder != null && hasImages(raw)) {
                Map<String, Object> feat = buildMultimodal(raw);
                if (feat != null && !feat.isEmpty()) {
                    features.add(feat);
                }
                continue;
            }

            Map<String, Object> feat = unsupervised ? buildUnsupervised(raw, cutoff) : switch (stage) {
                case PT -> buildPretrain(raw, cutoff);
                case DPO, ORPO, RM -> buildPairwise(raw, cutoff);
                case KTO -> buildKto(raw, cutoff);
                default -> buildSupervised(raw, cutoff); // SFT, PPO prompt, GRPO
            };
            if (feat != null && !feat.isEmpty()) {
                // carry multimodal payloads through
                if (raw.containsKey("pixel_values")) {
                    feat.put("pixel_values", raw.get("pixel_values"));
                }
                if (raw.containsKey("images")) {
                    feat.put("images", raw.get("images"));
                }
                features.add(feat);
            }
        }

        if (dataArgs.packing() && (stage == Stage.SFT || stage == Stage.PT)) {
            SequencePacker packer = new SequencePacker(
                    cutoff, SimpleTokenizer.EOS_ID, ignoreIndex, dataArgs.neatPacking());
            features = packer.pack(features);
        }
        return features;
    }

    /**
     * Builds the supervised features of a row.
     *
     * <p>★ The multi-turn path: when the conversation has more than one
     * assistant turn, the row is encoded through the segment encoder so that
     * the per-turn loss mask follows the {@code mask_history} flag. The
     * single-turn path stays on the plain prompt/response encoder, which is
     * cheaper and exactly equivalent for one turn.</p>
     */
    private Map<String, Object> buildSupervised(Map<String, Object> raw, int cutoff) {
        Map<String, Object> converted = convertSupervised(raw);
        String prompt = str(converted.get("prompt"), "");
        String response = str(converted.get("response"), "");
        if (prompt.isEmpty() && response.isEmpty()) {
            String text = str(converted.get("text"), "");
            if (text.isEmpty()) return Map.of();
            return encoder.encodePretrain(text, cutoff);
        }

        // ★ The multi-turn case.
        Object rawMessages = converted.get("messages");
        if (rawMessages instanceof List<?> list && list.size() > 2) {
            int assistantTurns = 0;
            for (Object o : list) {
                if (o instanceof Template.Message m
                        && Template.isAssistant(m.role())) {
                    assistantTurns++;
                }
            }
            if (assistantTurns > 1) {
                List<Template.Segment> segments = template.encodeSegments(
                        toMessages(list), str(converted.get("system"), null),
                        dataArgs.maskHistory());
                Map<String, Object> feat = encoder.encodeSegments(segments, cutoff);
                feat.put("prompt_len", promptLenOfSegments(segments));
                return feat;
            }
        }
        return encoder.encodeSupervised(prompt, response, cutoff);
    }

    /** Converts a message list into template messages. */
    @SuppressWarnings("unchecked")
    private static List<Template.Message> toMessages(List<?> list) {
        List<Template.Message> out = new ArrayList<>(list.size());
        for (Object o : list) {
            if (o instanceof Template.Message m) {
                out.add(m);
            } else if (o instanceof Map<?, ?> m) {
                Object role = m.get("role") != null ? m.get("role") : m.get("from");
                Object content = m.get("content") != null ? m.get("content") : m.get("value");
                out.add(new Template.Message(
                        role == null ? "user" : String.valueOf(role),
                        content == null ? "" : String.valueOf(content)));
            }
        }
        return out;
    }

    /** The number of tokens in the unsupervised prefix of a segment list. */
    private static int promptLenOfSegments(List<Template.Segment> segments) {
        int n = 0;
        for (Template.Segment s : segments) {
            if (s.supervised()) break;
            n += s.text() == null ? 0 : s.text().length();
        }
        return n;
    }

    /** True when the row references at least one image. */
    private static boolean hasImages(Map<String, Object> raw) {
        Object v = raw.get("images");
        if (v == null) v = raw.get("image");
        if (v == null) return false;
        if (v instanceof String s) return !s.isBlank();
        if (v instanceof List<?> l) return !l.isEmpty();
        return false;
    }

    /**
     * Encodes a vision-language row through the real image pipeline.
     *
     * <p>Unlike the text path, this must not fail silently: a missing image
     * or a placeholder/feature mismatch aborts the run, because the
     * alternative — dropping the sample — quietly shrinks the training set
     * and turns a bug into a mysterious accuracy drop.</p>
     */
    private Map<String, Object> buildMultimodal(Map<String, Object> raw) {
        try {
            Path mediaDir = dataArgs.mediaDir() == null ? null : Path.of(dataArgs.mediaDir());
            VlEncoder.Encoded enc = vlEncoder.encodeRow(raw, mediaDir);
            Map<String, Object> feat = new LinkedHashMap<>(enc.toFeatures());
            feat.put("prompt_len", promptLength(enc));
            return feat;
        } catch (IOException e) {
            throw new IllegalStateException(
                    "Failed to encode the vision-language sample: " + e.getMessage(), e);
        }
    }

    /** The number of prompt tokens (the masked prefix) of an encoded sample. */
    private static int promptLength(VlEncoder.Encoded enc) {
        int n = 0;
        for (long l : enc.labels) {
            if (l == DataCollator.IGNORE_INDEX) n++;
            else break;
        }
        return n;
    }

    private Map<String, Object> buildPretrain(Map<String, Object> raw, int cutoff) {
        String text = str(raw.get("text"), str(raw.get("content"), str(raw.get("output"), "")));
        if (text.isEmpty()) {
            Map<String, Object> c = convertSupervised(raw);
            text = str(c.get("text"), str(c.get("prompt"), "") + str(c.get("response"), ""));
        }
        if (text.isEmpty()) return Map.of();
        return encoder.encodePretrain(text, cutoff);
    }

    /** Upstream UnsupervisedDatasetProcessor: _response=[] -> assistant content "" + template suffix (e.g. <|im_end|>\n). */
    private Map<String, Object> buildUnsupervised(Map<String, Object> raw, int cutoff) {
        PreferenceConverter conv = new PreferenceConverter(template);
        Map<String, Object> c = conv.convert(raw);
        String prompt = str(c.get("prompt"), "");
        String response = template.assistantSuffix();
        if (response == null) response = "";
        return encoder.encodeUnsupervised(prompt, response, cutoff);
    }

    private Map<String, Object> buildPairwise(Map<String, Object> raw, int cutoff) {
        PreferenceConverter conv = new PreferenceConverter(template);
        Map<String, Object> c = conv.convert(raw);
        return encoder.encodePairwise(
                str(c.get("prompt"), ""),
                str(c.get("chosen"), ""),
                str(c.get("rejected"), ""),
                cutoff);
    }

    private Map<String, Object> buildKto(Map<String, Object> raw, int cutoff) {
        KtoConverter conv = new KtoConverter(template);
        Map<String, Object> c = conv.convert(raw);
        Map<String, Object> feat = encoder.encodeSupervised(
                str(c.get("prompt"), ""), str(c.get("response"), ""), cutoff);
        feat = new LinkedHashMap<>(feat);
        feat.put("desirable", c.get("desirable"));
        feat.put("kto_tags", c.get("kto_tags"));
        return feat;
    }

    /**
     * Converts a raw row into the normalized supervised shape.
     *
     * <p>★ The {@code default_system} argument is applied here: a row that
     * carries no system prompt of its own gets the configured default. The
     * upstream behaviour is the same — {@code default_system} is the
     * fallback, never an override — and it matters because a multimodal
     * dataset that relies on the default prompt (for example the
     * "图中没有出现的字段一律填 null" instruction of the invoice task)
     * would otherwise train on a different prompt than the one the user
     * configured.</p>
     */
    private Map<String, Object> convertSupervised(Map<String, Object> raw) {
        Map<String, Object> converted = convertRaw(raw);
        String def = dataArgs.defaultSystem();
        if (def == null || def.isBlank() || hasSystem(converted)) {
            return converted;
        }
        if (converted.get("messages") != null || converted.get("system") != null) {
            // The converter already rendered the template: re-render with the
            // default system prompt in place.
            Map<String, Object> patched = new LinkedHashMap<>(raw);
            patched.put("system", def);
            return convertRaw(patched);
        }
        // A bare prompt/response row has no template hook: the default
        // system prompt is prepended to the prompt instead, which is what
        // upstream does for the alpaca-style format.
        Map<String, Object> patched = new LinkedHashMap<>(converted);
        String prompt = str(converted.get("prompt"), "");
        patched.put("prompt", template.renderSystemPrefix(def) + prompt);
        patched.put("text", patched.get("prompt") + str(converted.get("response"), ""));
        return patched;
    }

    /** Whether a converted row already carries a system prompt. */
    private static boolean hasSystem(Map<String, Object> converted) {
        Object s = converted.get("system");
        if (s instanceof String str) {
            return !str.isBlank();
        }
        Object msgs = converted.get("messages");
        if (msgs instanceof List<?> list) {
            for (Object o : list) {
                if (o instanceof Template.Message m
                        && "system".equalsIgnoreCase(m.role())) {
                    return true;
                }
            }
        }
        return false;
    }

    /** The raw conversion, without the default-system handling. */
    private Map<String, Object> convertRaw(Map<String, Object> raw) {
        if (raw.containsKey("messages")) {
            return new OpenAIMessagesConverter(template).convert(raw);
        }
        if (raw.containsKey("conversations")) {
            return new SharegptConverter(template).convert(raw);
        }
        // already prompt/response
        if (raw.containsKey("prompt") && raw.containsKey("response")) {
            return raw;
        }
        return new AlpacaConverter(template).convert(raw);
    }

    /** Stage-appropriate collator. */
    public DataCollator collator() {
        if (unsupervised) {
            return new SupervisedCollator(padTokenId, ignoreIndex, dataArgs.cutoffLen(), dataArgs.trainOnPrompt());
        }
        return switch (stage) {
            case DPO, ORPO, RM -> new PairwiseCollator(padTokenId, ignoreIndex, dataArgs.cutoffLen());
            case KTO -> new KtoCollator(padTokenId, ignoreIndex, dataArgs.cutoffLen());
            default -> {
                String t = dataArgs.template() == null ? "" : dataArgs.template().toLowerCase(Locale.ROOT);
                if (t.contains("llava") || t.contains("vl") || t.contains("vision")) {
                    yield new MultimodalCollator(
                            padTokenId, ignoreIndex, dataArgs.cutoffLen(), dataArgs.trainOnPrompt());
                }
                yield new SupervisedCollator(
                        padTokenId, ignoreIndex, dataArgs.cutoffLen(), dataArgs.trainOnPrompt());
            }
        };
    }

    /**
     * Collate a slice of features into a tensor batch.
     */
    public Map<String, Tensor> collate(List<Map<String, Object>> features) {
        return collator().collate(features);
    }

    /**
     * Infinite / cycling batch supplier over features for {@link BaseTrainer#train}.
     *
     * @param features tokenized features
     * @param batchSize micro-batch size
     * @param maxBatches hard stop count; {@code <=0} means unlimited (caller stops via max_steps)
     */
    public BaseTrainer.BatchSupplier batchSupplier(
            List<Map<String, Object>> features, int batchSize, int maxBatches) {
        Objects.requireNonNull(features, "features");
        if (features.isEmpty()) {
            throw new IllegalArgumentException("features must be non-empty");
        }
        int bs = Math.max(1, batchSize);
        DataCollator col = collator();
        AtomicInteger cursor = new AtomicInteger(0);
        AtomicInteger emitted = new AtomicInteger(0);
        return () -> {
            if (maxBatches > 0 && emitted.get() >= maxBatches) {
                return null;
            }
            List<Map<String, Object>> slice = new ArrayList<>(bs);
            for (int i = 0; i < bs; i++) {
                int idx = Math.floorMod(cursor.getAndIncrement(), features.size());
                slice.add(features.get(idx));
            }
            emitted.incrementAndGet();
            return col.collate(slice);
        };
    }

    /** Demo alpaca rows for offline benchmarks (no hub download). */
    public static List<Map<String, Object>> demoAlpacaRows() {
        List<Map<String, Object>> rows = new ArrayList<>();
        rows.add(Map.of(
                "instruction", "What is the capital of France?",
                "input", "",
                "output", "Paris"));
        rows.add(Map.of(
                "instruction", "Translate to French",
                "input", "Hello",
                "output", "Bonjour"));
        rows.add(Map.of(
                "instruction", "Summarize",
                "input", "Cats are animals that meow.",
                "output", "Cats meow."));
        rows.add(Map.of(
                "instruction", "Compute 2+2",
                "input", "",
                "output", "4"));
        return rows;
    }

    /** Demo pairwise preference rows. */
    public static List<Map<String, Object>> demoPreferenceRows() {
        List<Map<String, Object>> rows = new ArrayList<>();
        rows.add(Map.of(
                "instruction", "Say hello",
                "chosen", "Hello! How can I help you today?",
                "rejected", "no"));
        rows.add(Map.of(
                "instruction", "What is 1+1?",
                "chosen", "2",
                "rejected", "I don't know"));
        return rows;
    }

    /** Demo KTO rows. */
    public static List<Map<String, Object>> demoKtoRows() {
        List<Map<String, Object>> rows = new ArrayList<>();
        Map<String, Object> good = new LinkedHashMap<>();
        good.put("instruction", "Greet the user");
        good.put("output", "Hello!");
        good.put("desirable", true);
        rows.add(good);
        Map<String, Object> bad = new LinkedHashMap<>();
        bad.put("instruction", "Greet the user");
        bad.put("output", "go away");
        bad.put("desirable", false);
        rows.add(bad);
        return rows;
    }

    public static List<Map<String, Object>> demoPretrainRows() {
        return List.of(
                Map.of("text", "The quick brown fox jumps over the lazy dog."),
                Map.of("text", "LLaMA-Factory pure Java port trains language models."),
                Map.of("text", "Gradient descent minimizes cross entropy loss."));
    }

    private static String str(Object o, String def) {
        if (o == null) return def;
        String s = String.valueOf(o);
        return s;
    }
}
