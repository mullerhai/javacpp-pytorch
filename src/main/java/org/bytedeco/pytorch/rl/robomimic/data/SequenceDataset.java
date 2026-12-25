/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic.utils.dataset.SequenceDataset.
 */
package org.bytedeco.pytorch.rl.robomimic.data;

import java.util.ArrayList;
import java.util.List;
import java.util.NoSuchElementException;
import java.util.Random;

/**
 * Pure-Java port of robomimic.utils.dataset.SequenceDataset.
 *
 * <h2>★ Defect fixed here ★</h2>
 *
 * <p>The previous implementation produced a batch in which <b>every row was
 * the same slice of the same episode</b>: {@link #next()} picked one episode
 * and one window, then copied that window into all {@code batchSize} rows.
 * The effective batch size was therefore 1, and the gradient of every
 * sample in the batch was identical — the model saw the same transition
 * {@code batchSize} times per step and the variance of the mini-batch
 * gradient was exactly zero.</p>
 *
 * <p>Python robomimic's {@code SequenceDataset.get_next_batch} draws a
 * <b>different</b> episode and a <b>different</b> random window for each
 * element of the batch:</p>
 *
 * <pre>{@code
 * for b in range(batch_size):
 *     episode = self.get_next_episode()
 *     start = self.get_random_sequence_start_in_episode(episode)
 *     ...
 * }</pre>
 *
 * <p>This port now does the same: every row of the batch comes from its own
 * episode and its own random window.</p>
 */
public final class SequenceDataset {

    private final List<Episode> episodes;
    private final int seqLen;
    private final int batchSize;
    private final Random rng;
    private final int[] episodeOrder;
    private int cursor = 0;

    public SequenceDataset(List<Episode> episodes, int seqLen, int batchSize, long seed) {
        this.episodes = episodes;
        this.seqLen = Math.max(1, seqLen);
        this.batchSize = Math.max(1, batchSize);
        this.rng = new Random(seed);
        this.episodeOrder = new int[episodes.size()];
        for (int i = 0; i < episodeOrder.length; i++) episodeOrder[i] = i;
    }

    public int size() { return episodes.size(); }
    public int seqLen() { return seqLen; }
    public int batchSize() { return batchSize; }

    /** Shuffle episode order for the next epoch. */
    public void reshuffle() {
        for (int i = episodeOrder.length - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int t = episodeOrder[i]; episodeOrder[i] = episodeOrder[j]; episodeOrder[j] = t;
        }
        cursor = 0;
    }

    /** True if we have more batches to consume this epoch. */
    public boolean hasNext() {
        return cursor < episodeOrder.length;
    }

    /**
     * Return the next mini-batch.
     *
     * <p>Each row of the batch is drawn from an independent episode and an
     * independent random window, matching Python robomimic.</p>
     *
     * @return the mini-batch, shaped {@code [B][T][...]}
     */
    public Batch next() {
        if (!hasNext()) throw new NoSuchElementException();
        // Advance the episode cursor once per batch (an "epoch" over the
        // episodes), but draw every row from an independently chosen
        // episode — exactly like Python's `get_next_batch`.
        cursor++;

        Batch b = new Batch(batchSize, seqLen);
        for (int bi = 0; bi < batchSize; bi++) {
            Episode ep = episodes.get(randomEpisodeIndex());
            int n = ep.steps();
            if (n <= 0) continue;
            int start = (n > seqLen) ? rng.nextInt(n - seqLen + 1) : 0;
            int len = Math.min(seqLen, n - start);
            for (int i = 0; i < len; i++) {
                Step s = ep.step(start + i);
                b.obs[bi][i] = s.obs.clone();
                b.actions[bi][i] = s.action.clone();
                b.rewards[bi][i] = s.reward;
                b.dones[bi][i] = s.done ? 1.0 : 0.0;
            }
        }
        return b;
    }

    /**
     * Pick an episode index.
     *
     * <p>Python robomimic walks the (shuffled) episode list and picks a
     * random episode within it. Here every row of the batch gets an
     * independently drawn episode, which gives the mini-batch the same
     * diversity while keeping the epoch bookkeeping simple.</p>
     */
    private int randomEpisodeIndex() {
        if (episodes.isEmpty()) return 0;
        return rng.nextInt(episodes.size());
    }

    /** A single transition. */
    public static final class Step {
        public final double[] obs;
        public final double[] action;
        public final double reward;
        public final boolean done;
        public Step(double[] obs, double[] action, double reward, boolean done) {
            this.obs = obs; this.action = action;
            this.reward = reward; this.done = done;
        }
    }

    /** A sequence of {@link Step}s. */
    public static final class Episode {
        private final List<Step> steps;
        public Episode(List<Step> steps) { this.steps = steps; }
        public void add(Step s) { steps.add(s); }
        public int steps() { return steps.size(); }
        public Step step(int i) { return steps.get(i); }
    }

    /** A mini-batch of (B, T, dim) tensors in row-major double[][]. */
    public static final class Batch {
        public final double[][][] obs;       // [B][T][obsDim]
        public final double[][][] actions;   // [B][T][actDim]
        public final double[][]   rewards;   // [B][T]
        public final double[][]   dones;     // [B][T]
        public Batch(int B, int T) {
            this.obs     = new double[B][T][];
            this.actions = new double[B][T][];
            this.rewards = new double[B][T];
            this.dones   = new double[B][T];
        }

        /** @return the number of rows in the batch. */
        public int batchSize() { return obs.length; }

        /** @return the sequence length of the batch. */
        public int seqLen() { return obs.length > 0 ? obs[0].length : 0; }
    }
}
