/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * or as provided in the accompanying LICENSE.txt file that accompanied this code.
 * If you did not receive a copy of the License, see the LICENSE.txt file.
 */
package org.bytedeco.pytorch.llm.data.pretrain;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The pretraining data pipeline: source corpora in, packed training
 * sequences out.
 *
 * <p>The pipeline applies, in order:</p>
 *
 * <ol>
 *   <li><b>Quality filtering</b> — drop documents that fail a length or
 *       content predicate. Cheap filters (length, boilerplate ratio,
 *       language, punctuation density) remove a large fraction of the
 *       junk at negligible cost, and they should run before the
 *       expensive ones.</li>
 *   <li><b>Deduplication</b> — exact + near-duplicate removal.</li>
 *   <li><b>Mixture</b> — combine the corpora with temperature-based
 *       sampling.</li>
 *   <li><b>Tokenisation and packing</b> — concatenate into fixed-length
 *       sequences.</li>
 * </ol>
 *
 * <p>The ordering is not arbitrary. Deduplicating <b>before</b> mixing
 * means the mixture proportions are computed over the deduplicated
 * corpus, so a corpus that is 80% duplicates does not silently dominate
 * the effective mixture. Filtering before deduplicating means the
 * deduplicator's index is not polluted with junk.</p>
 */
public final class PretrainDataPipeline {

    /**
     * A quality filter over raw documents.
     */
    public interface QualityFilter {
        /**
         * Whether the document should be kept.
         */
        boolean accept(String document);

        /** A short name for logging. */
        default String name() { return getClass().getSimpleName(); }
    }

    /**
     * The pipeline configuration.
     */
    public static final class Config {
        private int sequenceLength = 2048;
        private long eosTokenId = 2L;
        private boolean packSequences = true;
        private boolean appendEos = true;
        private int minChars = 32;
        private int maxChars = 200_000;
        private double maxJunkRatio = 0.5;
        private double dedupThreshold = DocumentDeduplicator.DEFAULT_THRESHOLD;
        private int minHashes = DocumentDeduplicator.DEFAULT_NUM_HASHES;
        private int shingleSize = DocumentDeduplicator.DEFAULT_SHINGLE_SIZE;
        private double mixTemperature = 1.0;
        private double minQuality = 0.0;

        public Config sequenceLength(int v) { this.sequenceLength = v; return this; }
        public Config eosTokenId(long v) { this.eosTokenId = v; return this; }
        public Config packSequences(boolean v) { this.packSequences = v; return this; }
        public Config appendEos(boolean v) { this.appendEos = v; return this; }
        public Config minChars(int v) { this.minChars = v; return this; }
        public Config maxChars(int v) { this.maxChars = v; return this; }
        public Config maxJunkRatio(double v) { this.maxJunkRatio = v; return this; }

        /** The Jaccard threshold for near-duplicate detection. */
        public Config dedupThreshold(double v) { this.dedupThreshold = v; return this; }

        public Config minHashes(int v) { this.minHashes = v; return this; }
        public Config shingleSize(int v) { this.shingleSize = v; return this; }
        public Config mixTemperature(double v) { this.mixTemperature = v; return this; }
        public Config minQuality(double v) { this.minQuality = v; return this; }

        public int sequenceLength() { return sequenceLength; }
        public long eosTokenId() { return eosTokenId; }
        public boolean packSequences() { return packSequences; }
        public boolean appendEos() { return appendEos; }
        public int minChars() { return minChars; }
        public int maxChars() { return maxChars; }
        public double maxJunkRatio() { return maxJunkRatio; }
        public double dedupThreshold() { return dedupThreshold; }
        public int minHashes() { return minHashes; }
        public int shingleSize() { return shingleSize; }
        public double mixTemperature() { return mixTemperature; }
        public double minQuality() { return minQuality; }
    }

    /**
     * The tokeniser interface. Kept abstract so the pipeline does not
     * depend on a specific tokenizer implementation.
     */
    public interface Tokenizer {
        long[] encode(String text);
    }

    /**
     * The pipeline statistics.
     */
    public static final class Stats {
        private final int rawDocuments;
        private final int filteredDocuments;
        private final int uniqueDocuments;
        private final int exactDuplicates;
        private final int nearDuplicates;
        private final long totalTokens;
        private final int packedSequences;
        private final double realisedMixtureL1;

        Stats(int rawDocuments, int filteredDocuments, int uniqueDocuments,
              int exactDuplicates, int nearDuplicates, long totalTokens,
              int packedSequences, double realisedMixtureL1) {
            this.rawDocuments = rawDocuments;
            this.filteredDocuments = filteredDocuments;
            this.uniqueDocuments = uniqueDocuments;
            this.exactDuplicates = exactDuplicates;
            this.nearDuplicates = nearDuplicates;
            this.totalTokens = totalTokens;
            this.packedSequences = packedSequences;
            this.realisedMixtureL1 = realisedMixtureL1;
        }

        public int rawDocuments() { return rawDocuments; }
        public int filteredDocuments() { return filteredDocuments; }
        public int uniqueDocuments() { return uniqueDocuments; }
        public int exactDuplicates() { return exactDuplicates; }
        public int nearDuplicates() { return nearDuplicates; }
        public long totalTokens() { return totalTokens; }
        public int packedSequences() { return packedSequences; }

        /** The total variation distance between the target and realised mixture. */
        public double realisedMixtureL1() { return realisedMixtureL1; }

        /**
         * The effective token count: the tokens that actually reached the
         * model, excluding the ones lost to filtering and deduplication.
         */
        public double effectiveTokenRatio() {
            return rawDocuments == 0 ? 0.0 : (double) uniqueDocuments / rawDocuments;
        }

        @Override
        public String toString() {
            return String.format(
                "Pipeline{raw=%d, filtered=%d, unique=%d (exact=%d, near=%d), tokens=%d, seqs=%d, mixL1=%.4f}",
                rawDocuments, filteredDocuments, uniqueDocuments, exactDuplicates,
                nearDuplicates, totalTokens, packedSequences, realisedMixtureL1);
        }
    }

    private final Config config;
    private final Tokenizer tokenizer;
    private final List<QualityFilter> filters = new ArrayList<>();
    private final List<DataMixer.Source> sources = new ArrayList<>();

    public PretrainDataPipeline(Config config, Tokenizer tokenizer) {
        this.config = config;
        this.tokenizer = tokenizer;
    }

    public Config config() { return config; }

    public PretrainDataPipeline addFilter(QualityFilter f) { filters.add(f); return this; }

    public PretrainDataPipeline addSource(String name, double quality, List<String> documents) {
        DataMixer.Source s = new DataMixer.Source(name, quality);
        documents.forEach(s::add);
        sources.add(s);
        return this;
    }

    public List<DataMixer.Source> sources() { return sources; }

    /**
     * The default quality filter: length bounds plus a junk-ratio check.
     *
     * <p>The junk ratio is the fraction of characters that are neither
     * letters, digits, whitespace nor common punctuation. Web-scraped
     * boilerplate and markup-inflated pages have a high junk ratio.</p>
     */
    public QualityFilter defaultQualityFilter() {
        return new QualityFilter() {
            @Override
            public boolean accept(String doc) {
                if (doc == null) return false;
                String t = doc.trim();
                int n = t.length();
                if (n < config.minChars() || n > config.maxChars()) return false;
                int junk = 0;
                for (int i = 0; i < n; i++) {
                    char c = t.charAt(i);
                    if (!Character.isLetterOrDigit(c) && !Character.isWhitespace(c)
                            && c != '.' && c != ',' && c != '!' && c != '?' && c != '-'
                            && c != '_' && c != '(' && c != ')' && c != '"' && c != '\''
                            && c != ':' && c != ';' && c != '/' && c != '@' && c != '#'
                            && c != '$' && c != '%' && c != '&' && c != '*' && c != '+'
                            && c != '=' && c != '[' && c != ']' && c != '{' && c != '}'
                            && c != '<' && c != '>' && c != '|') {
                        junk++;
                    }
                }
                return (double) junk / n <= config.maxJunkRatio();
            }

            @Override
            public String name() { return "LengthAndJunk"; }
        };
    }

    /**
     * Runs the pipeline.
     *
     * @param totalDocuments how many documents to draw from the mixture
     * @return the packed sequences
     */
    public Result run(int totalDocuments) {
        // --- 1. Filter ----------------------------------------------------
        int raw = 0;
        List<DataMixer.Source> filteredSources = new ArrayList<>();
        Map<String, List<String>> filteredBySource = new LinkedHashMap<>();
        for (DataMixer.Source s : sources) {
            List<String> kept = new ArrayList<>();
            for (String d : s.documents()) {
                raw++;
                if (accept(d)) kept.add(d);
            }
            filteredBySource.put(s.name(), kept);
        }
        int filtered = 0;
        for (List<String> l : filteredBySource.values()) filtered += l.size();

        // --- 2. Deduplicate ------------------------------------------------
        DocumentDeduplicator dedup = new DocumentDeduplicator(
                config.minHashes(), config.shingleSize(), config.dedupThreshold());
        Map<String, List<String>> uniqueBySource = new LinkedHashMap<>();
        for (Map.Entry<String, List<String>> e : filteredBySource.entrySet()) {
            List<String> kept = new ArrayList<>();
            for (String d : e.getValue()) {
                if (!dedup.isDuplicate(d)) kept.add(d);
            }
            uniqueBySource.put(e.getKey(), kept);
        }

        // --- 3. Mix ---------------------------------------------------------
        DataMixer.Source[] srcs = sources.toArray(new DataMixer.Source[0]);
        DataMixer mixer = new DataMixer(new DataMixer.Config()
                .temperature(config.mixTemperature())
                .minQuality(config.minQuality())
                .seed(1234L));
        for (DataMixer.Source s : srcs) {
            DataMixer.Source ns = new DataMixer.Source(s.name(), s.qualityScore());
            uniqueBySource.getOrDefault(s.name(), List.of()).forEach(ns::add);
            mixer.add(ns);
        }
        List<DataMixer.Mixed> mixed = mixer.mix(totalDocuments);

        // --- 4. Tokenise and pack --------------------------------------------
        List<Map<String, Object>> sequences = new ArrayList<>();
        long totalTokens = 0;

        // Build the full token stream first, with an EOS between
        // documents, then cut it into fixed-length sequences. Doing the
        // separation at the stream level (rather than inside the chunking
        // loop) avoids the boundary bug where an EOS appended after a
        // document that ended exactly on the sequence boundary overflows
        // the next chunk.
        List<Long> stream = new ArrayList<>();
        for (DataMixer.Mixed m : mixed) {
            long[] ids = tokenizer.encode(m.text());
            totalTokens += ids.length;
            for (long id : ids) stream.add(id);
            if (config.appendEos() && !stream.isEmpty()) stream.add(config.eosTokenId());
        }

        if (!config.packSequences()) {
            // One sequence per document.
            int i = 0;
            for (DataMixer.Mixed m : mixed) {
                long[] ids = tokenizer.encode(m.text());
                sequences.add(sequence(ids));
                i++;
            }
        } else {
            int len = config.sequenceLength();
            for (int off = 0; off < stream.size(); off += len) {
                long[] chunk = new long[len];
                int n = Math.min(len, stream.size() - off);
                for (int i = 0; i < n; i++) chunk[i] = stream.get(off + i);
                for (int i = n; i < len; i++) chunk[i] = config.eosTokenId();
                sequences.add(sequence(chunk));
            }
        }

        Stats stats = new Stats(raw, filtered, dedup.uniqueCount(),
                dedup.exactDuplicates(), dedup.nearDuplicates(), totalTokens,
                sequences.size(), mixer.mixWithReport(totalDocuments).totalL1Error());
        return new Result(sequences, stats, dedup.report(), mixer.mixWithReport(totalDocuments));
    }

    private boolean accept(String doc) {
        for (QualityFilter f : filters) {
            if (!f.accept(doc)) return false;
        }
        return true;
    }

    private static Map<String, Object> sequence(long[] ids) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("input_ids", ids);
        long[] mask = new long[ids.length];
        java.util.Arrays.fill(mask, 1L);
        m.put("attention_mask", mask);
        m.put("labels", ids.clone());
        return m;
    }

    private static long[] toArray(List<Long> l) {
        long[] a = new long[l.size()];
        for (int i = 0; i < l.size(); i++) a[i] = l.get(i);
        return a;
    }

    /**
     * The pipeline result.
     */
    public static final class Result {
        private final List<Map<String, Object>> sequences;
        private final Stats stats;
        private final String dedupReport;
        private final DataMixer.Report mixReport;

        Result(List<Map<String, Object>> sequences, Stats stats,
               String dedupReport, DataMixer.Report mixReport) {
            this.sequences = sequences;
            this.stats = stats;
            this.dedupReport = dedupReport;
            this.mixReport = mixReport;
        }

        public List<Map<String, Object>> sequences() { return sequences; }
        public Stats stats() { return stats; }
        public String dedupReport() { return dedupReport; }
        public DataMixer.Report mixReport() { return mixReport; }

        @Override
        public String toString() {
            return stats + " | " + dedupReport + " | " + mixReport;
        }
    }
}
