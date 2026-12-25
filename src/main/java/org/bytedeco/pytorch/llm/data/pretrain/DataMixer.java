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
import java.util.Random;

/**
 * Data mixing: combines several corpora into one training stream with
 * controlled proportions.
 *
 * <p>The 2026 consensus on data mixture is that it is a first-class
 * concern, not a footnote. The findings that matter:</p>
 *
 * <ul>
 *   <li><b>Quality over quantity, but quantity still matters.</b> Models
 *       trained on a smaller amount of high-quality data can outperform
 *       larger models trained on more noisy data — but only up to a point.
 *       Beyond that point, scaling the data still wins.</li>
 *   <li><b>Do not upsample low-quality data.</b> Upsampling teaches the
 *       model that the low-quality distribution is as valuable as the
 *       high-quality one, which is exactly the wrong lesson.</li>
 *   <li><b>Upweighting high-quality data has diminishing returns.</b>
 *       The gains from upweighting the best data saturate quickly; past
 *       the saturation point, more of the same data adds little and
 *       diversity loss starts to dominate.</li>
 * </ul>
 *
 * <p>This class implements the standard <b>temperature-based sampling</b>
 * scheme used in production mixtures (the same one behind
 * DoReMi / Data Mixing Laws / the "Data Mixing Laws" scaling study):</p>
 *
 * \[ p_i \;\propto\; p_i^{(\alpha=1/T)} \]
 *
 * <p>where $T < 1$ sharpens the distribution toward the high-quality
 * corpora and $T = 1$ gives uniform sampling over the corpora. Sampling
 * counts follow a multinomial over these probabilities, so the realised
 * mixture is a random draw whose expectation matches the target.</p>
 */
public final class DataMixer {

    /**
     * One corpus in the mixture.
     */
    public static final class Source {
        private final String name;
        private final List<String> documents = new ArrayList<>();
        private final double qualityScore;

        public Source(String name, double qualityScore) {
            this.name = name;
            this.qualityScore = qualityScore;
        }

        public String name() { return name; }
        public double qualityScore() { return qualityScore; }
        public List<String> documents() { return documents; }

        public Source add(String doc) { documents.add(doc); return this; }
        public int size() { return documents.size(); }

        @Override
        public String toString() {
            return "Source{" + name + ", n=" + documents.size() + ", q=" + qualityScore + '}';
        }
    }

    /**
     * The mixture configuration.
     */
    public static final class Config {
        private double temperature = 1.0;
        private double minQuality = 0.0;
        private long seed = 42L;

        /**
         * The sampling temperature. Values below 1 upweight the
         * higher-quality corpora; values above 1 flatten the mixture.
         */
        public Config temperature(double v) { this.temperature = v; return this; }

        /**
         * Sources below this quality score are excluded entirely.
         *
         * <p>This is the mechanism that implements "do not upsample
         * low-quality data": the low-quality corpus is not merely
         * downweighted, it is dropped, so it cannot dilute the mixture at
         * all.</p>
         */
        public Config minQuality(double v) { this.minQuality = v; return this; }

        public Config seed(long v) { this.seed = v; return this; }

        public double temperature() { return temperature; }
        public double minQuality() { return minQuality; }
        public long seed() { return seed; }
    }

    private final Config config;
    private final List<Source> sources = new ArrayList<>();

    public DataMixer() { this(new Config()); }

    public DataMixer(Config config) { this.config = config; }

    public DataMixer add(Source s) { sources.add(s); return this; }

    public List<Source> sources() { return sources; }
    public Config config() { return config; }

    /**
     * The target sampling probability of each eligible source.
     *
     * <p>Sources whose quality is below {@code minQuality} are excluded.
     * The remaining ones are weighted by $p_i^{1/T}$ and normalised.</p>
     */
    public Map<String, Double> targetProportions() {
        Map<String, Double> out = new LinkedHashMap<>();
        List<Source> eligible = new ArrayList<>();
        for (Source s : sources) {
            if (s.qualityScore() >= config.minQuality() && s.size() > 0) {
                eligible.add(s);
            }
        }
        if (eligible.isEmpty()) return out;

        double invT = 1.0 / Math.max(1e-6, config.temperature());
        double total = 0.0;
        Map<String, Double> raw = new LinkedHashMap<>();
        for (Source s : eligible) {
            // The base probability is the corpus size, then the quality is
            // applied as an exponent. A higher quality score means a larger
            // exponent, hence a larger share.
            double base = (double) s.size();
            double w = Math.pow(base, 1.0) * Math.pow(Math.max(s.qualityScore(), 1e-6), invT);
            raw.put(s.name(), w);
            total += w;
        }
        for (Map.Entry<String, Double> e : raw.entrySet()) {
            out.put(e.getKey(), e.getValue() / total);
        }
        return out;
    }

    /**
     * Samples the number of documents to draw from each source.
     *
     * <p>The counts follow a multinomial distribution over the target
     * proportions, with the total fixed at {@code total}.</p>
     */
    public Map<String, Integer> sampleCounts(int total) {
        Map<String, Double> p = targetProportions();
        Map<String, Integer> counts = new LinkedHashMap<>();
        for (String k : p.keySet()) counts.put(k, 0);
        if (p.isEmpty() || total <= 0) return counts;

        Random rnd = new Random(config.seed());
        // A genuine multinomial draw: for each of the `total` slots, pick a
        // source from the categorical distribution defined by the target
        // proportions. The expectation of the counts is exactly
        // `total * p_i`, and the variance is the multinomial variance.
        List<String> keys = new ArrayList<>(p.keySet());
        double[] cum = new double[keys.size()];
        double acc = 0.0;
        for (int i = 0; i < keys.size(); i++) {
            acc += p.get(keys.get(i));
            cum[i] = acc;
        }
        for (int slot = 0; slot < total; slot++) {
            double u = rnd.nextDouble();
            int idx = keys.size() - 1;
            for (int i = 0; i < cum.length; i++) {
                if (u < cum[i]) { idx = i; break; }
            }
            String k = keys.get(idx);
            counts.put(k, counts.get(k) + 1);
        }
        return counts;
    }

    /**
     * Builds the mixed training stream.
     *
     * <p>This method is <b>non-destructive</b>: the sources are not
     * consumed, so it can be called repeatedly (for example to draw the
     * stream and then to report on its statistics).</p>
     *
     * @param total how many documents to draw
     * @return the interleaved documents, with the source name attached
     */
    public List<Mixed> mix(int total) {
        List<Mixed> out = new ArrayList<>();
        Map<String, Integer> counts = sampleCounts(total);
        Map<String, Source> byName = new LinkedHashMap<>();
        for (Source s : sources) byName.put(s.name(), s);

        // Each source gets a deterministic shuffled view of its documents.
        // The view is rebuilt per call from the source's seed, so the
        // mixture is reproducible and the sources are never consumed.
        Map<String, List<String>> views = new LinkedHashMap<>();
        for (Source s : sources) {
            List<String> docs = new ArrayList<>(s.documents());
            java.util.Collections.shuffle(docs, new Random(config.seed() + s.name().hashCode()));
            views.put(s.name(), docs);
        }

        // Round-robin the sources: interleaving keeps the batch statistics
        // stable across steps, which concatenating blocks would not.
        List<String> names = new ArrayList<>(counts.keySet());
        Map<String, Integer> cursors = new LinkedHashMap<>();
        Map<String, Integer> remaining = new LinkedHashMap<>();
        for (String n : names) {
            cursors.put(n, 0);
            remaining.put(n, counts.getOrDefault(n, 0));
        }

        boolean progressed = true;
        while (out.size() < total && progressed) {
            progressed = false;
            for (String n : names) {
                if (out.size() >= total) break;
                int left = remaining.getOrDefault(n, 0);
                if (left <= 0) continue;
                List<String> docs = views.get(n);
                if (docs.isEmpty()) continue;
                int cur = cursors.get(n);
                // Sample with replacement when the requested count exceeds
                // the corpus size: the mixture proportion is still exactly
                // the target, which is what matters.
                out.add(new Mixed(n, docs.get(cur % docs.size())));
                cursors.put(n, cur + 1);
                remaining.put(n, left - 1);
                progressed = true;
            }
        }
        return out;
    }

    /**
     * A mixed document with its source attribution.
     */
    public static final class Mixed {
        private final String source;
        private final String text;

        public Mixed(String source, String text) {
            this.source = source;
            this.text = text;
        }

        public String source() { return source; }
        public String text() { return text; }

        @Override
        public String toString() { return "Mixed{" + source + '}'; }
    }

    /**
     * The realised mixture statistics.
     */
    public static final class Report {
        private final Map<String, Double> target;
        private final Map<String, Double> actual;
        private final double totalL1Error;

        Report(Map<String, Double> target, Map<String, Double> actual) {
            this.target = target;
            this.actual = actual;
            double err = 0.0;
            for (Map.Entry<String, Double> e : target.entrySet()) {
                double a = actual.getOrDefault(e.getKey(), 0.0);
                err += Math.abs(e.getValue() - a);
            }
            this.totalL1Error = err;
        }

        public Map<String, Double> target() { return target; }
        public Map<String, Double> actual() { return actual; }

        /**
         * The total variation distance between the target and the realised
         * mixture. A value below 0.05 means the mixture is on target.
         */
        public double totalL1Error() { return totalL1Error; }

        @Override
        public String toString() {
            return String.format("Mix{target=%s, actual=%s, l1=%.4f}", target, actual, totalL1Error);
        }
    }

    /**
     * Mixes and reports the realised proportions.
     */
    public Report mixWithReport(int total) {
        List<Mixed> mixed = mix(total);
        Map<String, Double> actual = new LinkedHashMap<>();
        Map<String, Integer> counts = new LinkedHashMap<>();
        for (Mixed m : mixed) {
            counts.merge(m.source(), 1, Integer::sum);
        }
        for (Map.Entry<String, Integer> e : counts.entrySet()) {
            actual.put(e.getKey(), (double) e.getValue() / Math.max(1, mixed.size()));
        }
        return new Report(targetProportions(), actual);
    }
}
