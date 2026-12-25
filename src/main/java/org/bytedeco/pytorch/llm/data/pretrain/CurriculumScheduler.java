/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.data.pretrain;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * <b>CurriculumScheduler</b>: a staged, difficulty-aware training-data
 * schedule.
 *
 * <p>The 2026 consensus on curriculum learning has three parts, and this
 * class implements all three:</p>
 *
 * <ol>
 *   <li><b>Easy → hard is not free.</b> The naive "start with the easy
 *       examples" recipe fails when the easy and hard distributions differ
 *       a lot: the model converges to the easy distribution and the later
 *       hard phase then looks like a distribution shift rather than a
 *       refinement. The fix is to <b>mix</b> the stages, not to replace
 *       one with the next.</li>
 *   <li><b>The difficulty signal should come from the model itself.</b>
 *       An externally-provided difficulty score is often stale or
 *       correlated with surface features (length, source). The model's own
 *       per-example loss (the perplexity) is the standard proxy — and it
 *       gets <i>more</i> informative as training progresses, because the
 *       model itself becomes a better difficulty estimator.</li>
 *   <li><b>Curriculum = a trajectory constraint, not a filter.</b> The
 *       schedule should not permanently remove the hard examples; it
 *       should <b>reweight</b> them so they appear gradually.</li>
 * </ol>
 *
 * <h2>The schedule shape</h2>
 *
 * <p>The scheduler works on <b>difficulty buckets</b> (a quantile
 * partition of the difficulty scores). Each <b>stage</b> declares a target
 * quota over the buckets. The schedule interpolates between the stage
 * quotas linearly, so the difficulty distribution moves smoothly instead of
 * jumping at a stage boundary.</p>
 *
 * <p>The default three-stage schedule is:</p>
 * <table border="1">
 *   <caption>The default schedule</caption>
 *   <tr><th>Stage</th><th>Fraction of the run</th><th>Target difficulty</th></tr>
 *   <tr><td>warmup</td><td>20%</td><td>the easiest 40% of the buckets</td></tr>
 *   <tr><td>main</td><td>60%</td><td>all the buckets</td></tr>
 *   <tr><td>hard</td><td>20%</td><td>biased towards the hardest 40%</td></tr>
 * </table>
 *
 * <h2>The adaptive mode</h2>
 *
 * <p>In the adaptive mode the scheduler does not use a fixed stage
 * boundary: it re-buckets the examples at every epoch from the
 * <i>current</i> difficulty estimates and moves the difficulty frontier
 * forward at a rate proportional to the model's own improvement. The
 * frontier only advances when the model is actually learning: if the loss
 * on the current frontier has stopped decreasing, the frontier is held
 * back — otherwise the curriculum would push the model into material it
 * cannot yet learn from, and the gradient becomes noise.</p>
 */
public final class CurriculumScheduler {

    /** The schedule modes. */
    public enum Mode {
        /** The fixed stage boundaries. */
        STATIC,
        /** The difficulty frontier advances with the model's progress. */
        ADAPTIVE,
        /** The buckets are fixed but the mixing is exponential. */
        EXPONENTIAL
    }

    /**
     * A difficulty bucket.
     */
    public static final class Bucket {
        private final int index;
        private final double lowerBound;
        private final double upperBound;
        private final List<Integer> exampleIndices;

        Bucket(int index, double lowerBound, double upperBound) {
            this.index = index;
            this.lowerBound = lowerBound;
            this.upperBound = upperBound;
            this.exampleIndices = new ArrayList<>();
        }

        public int index() { return index; }
        public double lowerBound() { return lowerBound; }
        public double upperBound() { return upperBound; }
        /** The indices of the examples in this bucket. */
        public List<Integer> exampleIndices() { return exampleIndices; }
        public int size() { return exampleIndices.size(); }

        @Override
        public String toString() {
            return String.format("Bucket{%d, [%.3f, %.3f), n=%d}",
                    index, lowerBound, upperBound, exampleIndices.size());
        }
    }

    /**
     * A stage of the schedule.
     */
    public static final class Stage {
        private final String name;
        private final double fraction;
        private final double[] bucketWeights;

        Stage(String name, double fraction, double[] bucketWeights) {
            this.name = name;
            this.fraction = fraction;
            this.bucketWeights = bucketWeights;
        }

        public String name() { return name; }
        /** The fraction of the total run this stage occupies. */
        public double fraction() { return fraction; }
        /** The target quota over the buckets (normalised internally). */
        public double[] bucketWeights() { return bucketWeights; }

        @Override
        public String toString() {
            return String.format("Stage{%s, %.2f, %d buckets}", name, fraction, bucketWeights.length);
        }
    }

    /**
     * The scheduler configuration.
     */
    public static final class Config {
        private int numBuckets = 4;
        private Mode mode = Mode.STATIC;
        private long seed = 1234L;
        private double temperature = 1.0;
        private double frontierStep = 0.02;
        private double frontierMax = 1.0;
        private double plateauTolerance = 1e-3;
        private int plateauPatience = 2;

        /** The number of difficulty buckets. */
        public Config numBuckets(int v) {
            if (v < 2) throw new IllegalArgumentException("num_buckets must be >= 2");
            this.numBuckets = v; return this;
        }
        /** The schedule mode. */
        public Config mode(Mode v) { this.mode = v; return this; }
        /** The seed of the internal random source. */
        public Config seed(long v) { this.seed = v; return this; }
        /** The temperature of the bucket sampling (lower = more greedy). */
        public Config temperature(double v) {
            if (v <= 0) throw new IllegalArgumentException("temperature must be positive");
            this.temperature = v; return this;
        }
        /**
         * The frontier advance per epoch in the adaptive mode.
         */
        public Config frontierStep(double v) {
            if (v <= 0 || v > 1) throw new IllegalArgumentException("frontier_step must be in (0, 1]");
            this.frontierStep = v; return this;
        }
        /** The maximum frontier value (the hardest difficulty is 1.0). */
        public Config frontierMax(double v) {
            if (v <= 0 || v > 1) throw new IllegalArgumentException("frontier_max must be in (0, 1]");
            this.frontierMax = v; return this;
        }
        /**
         * The relative loss decrease below which the frontier is considered
         * plateaued.
         */
        public Config plateauTolerance(double v) {
            if (v < 0) throw new IllegalArgumentException("plateau_tolerance must be >= 0");
            this.plateauTolerance = v; return this;
        }
        /** The number of consecutive plateaued epochs before the frontier stalls. */
        public Config plateauPatience(int v) {
            if (v < 1) throw new IllegalArgumentException("plateau_patience must be >= 1");
            this.plateauPatience = v; return this;
        }

        public int numBuckets() { return numBuckets; }
        public Mode mode() { return mode; }
        public long seed() { return seed; }
        public double temperature() { return temperature; }
        public double frontierStep() { return frontierStep; }
        public double frontierMax() { return frontierMax; }
        public double plateauTolerance() { return plateauTolerance; }
        public int plateauPatience() { return plateauPatience; }
    }

    private final Config config;
    private final Random random;
    private final List<Stage> stages = new ArrayList<>();
    private final Map<String, Object> state = new LinkedHashMap<>();

    // The adaptive-mode state.
    private double frontier = 0.0;
    private int plateauCount = 0;
    private double lastFrontierLoss = Double.NaN;

    public CurriculumScheduler() { this(new Config()); }

    public CurriculumScheduler(Config config) {
        this.config = config != null ? config : new Config();
        this.random = new Random(this.config.seed());
        buildDefaultStages();
    }

    public Config config() { return config; }
    public List<Stage> stages() { return stages; }

    /**
     * Replaces the stage schedule.
     */
    public CurriculumScheduler setStages(List<Stage> newStages) {
        this.stages.clear();
        this.stages.addAll(newStages);
        return this;
    }

    /**
     * Builds the default three-stage schedule.
     *
     * <p>With {@code B} buckets the weights are:</p>
     * <ul>
     *   <li>warmup — 1 on the easiest {@code ceil(B/2)} buckets;</li>
     *   <li>main — 1 on every bucket;</li>
     *   <li>hard — 1 on the hardest {@code ceil(B/2)} buckets, 0.3 on the
     *       rest.</li>
     * </ul>
     */
    private void buildDefaultStages() {
        int B = config.numBuckets();
        int half = (B + 1) / 2;

        double[] warm = new double[B];
        for (int i = 0; i < half; i++) warm[i] = 1.0;

        double[] main = new double[B];
        Arrays.fill(main, 1.0);

        double[] hard = new double[B];
        Arrays.fill(hard, 0.3);
        for (int i = B - half; i < B; i++) hard[i] = 1.0;

        stages.clear();
        stages.add(new Stage("warmup", 0.2, warm));
        stages.add(new Stage("main", 0.6, main));
        stages.add(new Stage("hard", 0.2, hard));
    }

    /**
     * Buckets the examples by difficulty.
     *
     * @param difficulties the difficulty score of each example (higher =
     *                    harder)
     */
    public List<Bucket> bucketize(double[] difficulties) {
        if (difficulties == null || difficulties.length == 0) return List.of();
        int n = difficulties.length;
        int B = Math.min(config.numBuckets(), n);

        // The quantile boundaries.
        double[] sorted = difficulties.clone();
        Arrays.sort(sorted);
        double[] bounds = new double[B + 1];
        bounds[0] = sorted[0] - 1e-9;
        bounds[B] = sorted[n - 1] + 1e-9;
        for (int b = 1; b < B; b++) {
            int idx = (int) Math.round(b * (n - 1.0) / B);
            bounds[b] = sorted[Math.min(n - 1, Math.max(0, idx))];
        }
        // The boundaries must be non-decreasing even when many examples
        // share the same difficulty.
        for (int b = 1; b <= B; b++) {
            if (bounds[b] <= bounds[b - 1]) bounds[b] = bounds[b - 1] + 1e-9;
        }

        List<Bucket> buckets = new ArrayList<>();
        for (int b = 0; b < B; b++) {
            buckets.add(new Bucket(b, bounds[b], bounds[b + 1]));
        }
        for (int i = 0; i < n; i++) {
            int b = bucketOf(buckets, difficulties[i]);
            buckets.get(b).exampleIndices().add(i);
        }
        return buckets;
    }

    private static int bucketOf(List<Bucket> buckets, double d) {
        for (int b = 0; b < buckets.size(); b++) {
            Bucket bk = buckets.get(b);
            if (d < bk.upperBound() || b == buckets.size() - 1) return b;
        }
        return buckets.size() - 1;
    }

    /**
     * The bucket weights at a given progress fraction of the run.
     *
     * @param progress the training progress, in [0, 1]
     */
    public double[] weightsAt(double progress) {
        double p = Math.max(0.0, Math.min(1.0, progress));

        // Locate the stage and the local progress within it.
        double acc = 0.0;
        int si = stages.size() - 1;
        double local = 1.0;
        for (int i = 0; i < stages.size(); i++) {
            Stage s = stages.get(i);
            if (p < acc + s.fraction() || i == stages.size() - 1) {
                si = i;
                local = s.fraction() <= 0 ? 0 : (p - acc) / s.fraction();
                break;
            }
            acc += s.fraction();
        }

        Stage cur = stages.get(si);
        Stage nxt = stages.get(Math.min(si + 1, stages.size() - 1));
        double[] out = new double[cur.bucketWeights().length];
        // ★ The stages are MIXED, not replaced: the previous stage's
        //   distribution keeps a weight of (1 - local) and the next stage's
        //   enters with a weight of `local`. This is what makes the
        //   transition smooth and keeps the hard examples in the mix.
        double t = config.mode() == Mode.EXPONENTIAL
                ? (local <= 0 ? 0 : Math.pow(local, 1.0 / config.temperature()))
                : local;
        for (int i = 0; i < out.length; i++) {
            double a = i < cur.bucketWeights().length ? cur.bucketWeights()[i] : 0.0;
            double b = i < nxt.bucketWeights().length ? nxt.bucketWeights()[i] : 0.0;
            out[i] = (1.0 - t) * a + t * b;
        }
        return out;
    }

    /**
     * Selects the examples for one epoch.
     *
     * @param buckets the buckets produced by {@link #bucketize}
     * @param progress the training progress, in [0, 1]
     * @param size how many examples to select
     * @return the selected example indices
     */
    public int[] select(List<Bucket> buckets, double progress, int size) {
        if (buckets == null || buckets.isEmpty()) return new int[0];
        double[] w = weightsAt(progress);
        if (config.mode() == Mode.ADAPTIVE) {
            w = applyFrontier(w);
        }

        // Normalise the weights.
        double sum = 0;
        for (double x : w) sum += x;
        if (sum <= 0) {
            // Every bucket has zero weight: fall back to a uniform draw so
            // the epoch is not empty.
            w = new double[buckets.size()];
            Arrays.fill(w, 1.0);
            sum = w.length;
        }
        double[] p = new double[w.length];
        for (int i = 0; i < w.length; i++) p[i] = w[i] / sum;

        // The cumulative distribution, for the alias-free inversion.
        double[] cum = new double[p.length];
        double acc = 0;
        for (int i = 0; i < p.length; i++) {
            acc += p[i];
            cum[i] = acc;
        }
        cum[cum.length - 1] = 1.0;

        int[] out = new int[size];
        int written = 0;
        int guard = 0;
        while (written < size && guard < size * 64 + 1024) {
            guard++;
            double u = random.nextDouble();
            int b = 0;
            while (b < cum.length - 1 && u > cum[b]) b++;
            List<Integer> idx = buckets.get(Math.min(b, buckets.size() - 1)).exampleIndices();
            if (idx.isEmpty()) continue;
            out[written++] = idx.get(random.nextInt(idx.size()));
        }
        // If the buckets ran dry (fewer examples than requested), pad with
        // a repeat of the first selections rather than returning a short
        // array — the caller expects exactly `size` rows.
        for (int i = written; i < size && written > 0; i++) {
            out[i] = out[i % written];
        }
        return out;
    }

    /**
     * The adaptive frontier weighting.
     *
     * <p>The frontier is the difficulty level the model is currently being
     * pushed to. The buckets below it are sampled uniformly; the buckets
     * above it are progressively down-weighted.</p>
     */
    private double[] applyFrontier(double[] w) {
        double[] out = new double[w.length];
        double f = frontier;
        for (int i = 0; i < w.length; i++) {
            double bucketCentre = (i + 0.5) / w.length;
            if (bucketCentre <= f) {
                out[i] = w[i];
            } else {
                // Exponential decay beyond the frontier.
                double excess = bucketCentre - f;
                out[i] = w[i] * Math.exp(-excess / Math.max(1e-6, config.frontierStep()));
            }
        }
        return out;
    }

    /**
     * Updates the adaptive frontier from the observed loss on the current
     * frontier.
     *
     * <p>The frontier advances only when the model is actually learning.
     * A plateau stalls the frontier for {@code plateauPatience} epochs,
     * and then the frontier retreats slightly — because the model cannot
     * yet use the harder material, and pushing it there would only inject
     * noise into the gradient.</p>
     *
     * @param frontierLoss the mean loss on the examples at the frontier
     * @return the new frontier
     */
    public double updateFrontier(double frontierLoss) {
        if (config.mode() != Mode.ADAPTIVE) return frontier;

        if (!Double.isNaN(lastFrontierLoss)) {
            double rel = (lastFrontierLoss - frontierLoss) / Math.max(1e-12, lastFrontierLoss);
            if (rel > config.plateauTolerance()) {
                plateauCount = 0;
                frontier = Math.min(config.frontierMax(),
                        frontier + config.frontierStep());
            } else {
                plateauCount++;
                if (plateauCount >= config.plateauPatience()) {
                    // ★ The model has stopped learning at this level:
                    //   retreat rather than push.
                    frontier = Math.max(0.0, frontier - config.frontierStep());
                    plateauCount = 0;
                    lastFrontierLoss = frontierLoss;
                    state.put("frontier_stalled", true);
                    return frontier;
                }
            }
        }
        lastFrontierLoss = frontierLoss;
        state.put("frontier_stalled", false);
        return frontier;
    }

    /** The current difficulty frontier (the adaptive mode). */
    public double frontier() { return frontier; }

    /** The scheduler's observable state, for logging. */
    public Map<String, Object> state() {
        Map<String, Object> out = new LinkedHashMap<>(state);
        out.put("frontier", frontier);
        out.put("plateau_count", plateauCount);
        return out;
    }

    /**
     * A report of the realised difficulty distribution of one epoch.
     */
    public static final class EpochReport {
        private final int selected;
        private final double meanDifficulty;
        private final double frontier;
        private final double[] bucketFractions;

        EpochReport(int selected, double meanDifficulty, double frontier, double[] bucketFractions) {
            this.selected = selected;
            this.meanDifficulty = meanDifficulty;
            this.frontier = frontier;
            this.bucketFractions = bucketFractions;
        }

        public int selected() { return selected; }
        /** The mean difficulty of the selected examples. */
        public double meanDifficulty() { return meanDifficulty; }
        public double frontier() { return frontier; }
        /** The fraction of the selection that came from each bucket. */
        public double[] bucketFractions() { return bucketFractions; }

        @Override
        public String toString() {
            return String.format("EpochReport{n=%d, meanDiff=%.4f, frontier=%.3f}",
                    selected, meanDifficulty, frontier);
        }
    }

    /**
     * Runs one epoch: selects the examples and reports the realised
     * difficulty distribution.
     *
     * @param buckets the buckets
     * @param difficulties the difficulty of each example
     * @param progress the training progress, in [0, 1]
     * @param size how many examples to select
     */
    public EpochReport epoch(List<Bucket> buckets, double[] difficulties,
                             double progress, int size) {
        int[] idx = select(buckets, progress, size);
        double sum = 0;
        int[] counts = new int[buckets.isEmpty() ? 0 : buckets.size()];
        for (int i : idx) {
            if (i >= 0 && i < difficulties.length) sum += difficulties[i];
        }
        for (int i : idx) {
            if (i < 0 || i >= difficulties.length) continue;
            int b = bucketOf(buckets, difficulties[i]);
            if (b < counts.length) counts[b]++;
        }
        double[] frac = new double[counts.length];
        for (int i = 0; i < counts.length; i++) {
            frac[i] = idx.length == 0 ? 0.0 : (double) counts[i] / idx.length;
        }
        double mean = idx.length == 0 ? 0.0 : sum / idx.length;
        return new EpochReport(idx.length, mean, frontier, frac);
    }

    /** The indices selected by the last {@link #select} call, for testing. */
    public Random random() { return random; }
}
