/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.robomimic.data;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.BufferSamples;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.SlotView;

import java.util.List;

/**
 * Adapts a robomimic {@link SequenceDataset} to the SB3 slot semantics.
 *
 * <h2>Why this exists</h2>
 *
 * <p>The robomimic subtree stores demonstrations as
 * {@code [B][T][dim]} sequences of plain Java arrays, while the SB3 subtree
 * stores transitions in pre-allocated tensors addressed by the
 * {@code (row, env)} slot rule. Without a bridge, an off-policy SB3
 * algorithm could not learn from a robomimic dataset at all — the two
 * subtrees shared no data format.</p>
 *
 * <p>This adapter converts a robomimic batch into the eight canonical
 * slots ({@link SlotView.Slot}) so that any SB3 algorithm can consume it.
 * The conversion is one-to-one: row {@code b} of the robomimic batch
 * becomes the {@code env = b} column of the SB3 buffer, and time step
 * {@code t} becomes row {@code t}.</p>
 */
public final class SequenceDatasetAdapter {

    private SequenceDatasetAdapter() {
    }

    /**
     * Convert a robomimic mini-batch into an SB3-compatible sample container.
     *
     * @param batch the robomimic batch
     * @return the samples, with the tensors shaped {@code [T, B, dim]}
     */
    public static BufferSamples toBufferSamples(SequenceDataset.Batch batch) {
        if (batch == null) return null;

        int B = batch.batchSize();
        int T = batch.seqLen();
        if (B == 0 || T == 0) return null;

        int obsDim = 0;
        int actDim = 0;
        for (int b = 0; b < B; b++) {
            for (int t = 0; t < T; t++) {
                if (batch.obs[b][t] != null) obsDim = Math.max(obsDim, batch.obs[b][t].length);
                if (batch.actions[b][t] != null) actDim = Math.max(actDim, batch.actions[b][t].length);
            }
        }
        obsDim = Math.max(1, obsDim);
        actDim = Math.max(1, actDim);

        // The SB3 storage layout is [T, B, dim]: time is the outer axis and
        // the batch index plays the role of the environment index.
        float[] obsFlat = new float[T * B * obsDim];
        float[] actFlat = new float[T * B * actDim];
        float[] rewFlat = new float[T * B];
        float[] doneFlat = new float[T * B];

        for (int b = 0; b < B; b++) {
            for (int t = 0; t < T; t++) {
                int slot = t * B + b;
                double[] o = batch.obs[b][t];
                if (o != null) {
                    for (int i = 0; i < obsDim; i++) {
                        obsFlat[slot * obsDim + i] = (float) (i < o.length ? o[i] : 0.0);
                    }
                }
                double[] a = batch.actions[b][t];
                if (a != null) {
                    for (int i = 0; i < actDim; i++) {
                        actFlat[slot * actDim + i] = (float) (i < a.length ? a[i] : 0.0);
                    }
                }
                rewFlat[slot] = (float) batch.rewards[b][t];
                doneFlat[slot] = (float) batch.dones[b][t];
            }
        }

        Tensor obs = torch.tensor(obsFlat).reshape(new long[]{T, B, obsDim});
        Tensor act = torch.tensor(actFlat).reshape(new long[]{T, B, actDim});
        Tensor rew = torch.tensor(rewFlat).reshape(new long[]{T, B});
        Tensor done = torch.tensor(doneFlat).reshape(new long[]{T, B});

        // The "next observation" of time step t is time step t+1 within the
        // same demonstration; the last step of each demonstration points at
        // itself (a terminal state has no successor).
        float[] nextObsFlat = new float[T * B * obsDim];
        for (int b = 0; b < B; b++) {
            for (int t = 0; t < T; t++) {
                int src = (t + 1 < T) ? (t + 1) * B + b : t * B + b;
                int dst = t * B + b;
                System.arraycopy(obsFlat, src * obsDim, nextObsFlat, dst * obsDim, obsDim);
            }
        }
        Tensor nextObs = torch.tensor(nextObsFlat).reshape(new long[]{T, B, obsDim});

        return new SequenceBufferSamples(obs, act, nextObs, rew, done);
    }

    /**
     * The sample container produced by {@link #toBufferSamples(SequenceDataset.Batch)}.
     */
    public static final class SequenceBufferSamples implements BufferSamples {
        private final Tensor observations;
        private final Tensor actions;
        private final Tensor nextObservations;
        private final Tensor rewards;
        private final Tensor dones;

        SequenceBufferSamples(Tensor observations, Tensor actions, Tensor nextObservations,
                              Tensor rewards, Tensor dones) {
            this.observations = observations;
            this.actions = actions;
            this.nextObservations = nextObservations;
            this.rewards = rewards;
            this.dones = dones;
        }

        @Override public Tensor observations() { return observations; }
        @Override public Tensor actions() { return actions; }
        @Override public Tensor nextObservations() { return nextObservations; }
        @Override public Tensor rewards() { return rewards; }
        @Override public Tensor dones() { return dones; }
    }
}
