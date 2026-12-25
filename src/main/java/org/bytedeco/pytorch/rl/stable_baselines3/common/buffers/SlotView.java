/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.buffers;

import org.bytedeco.pytorch.NoGradGuard;
import org.bytedeco.pytorch.Tensor;

/**
 * A typed view over one semantic slot of an experience buffer.
 *
 * <h2>Why this exists</h2>
 *
 * <p>Historically the SB3 and robomimic subtrees used <b>different</b>
 * conventions for what a "slot" in a replay buffer means:</p>
 *
 * <ul>
 *   <li>The SB3 {@link ReplayBuffer} stored tensors in <b>pre-allocated</b>
 *       storage of shape {@code [bufferSize, nEnvs, dim]} and addressed them
 *       by a flat {@code (row, env)} pair. A discrete action occupied
 *       {@code actionDim = 1} slot, a box action {@code actionDim = dim}
 *       slots.</li>
 *   <li>The robomimic {@code SequenceDataset} stored a <b>batched
 *       sequence</b> of shape {@code [B][T][dim]} in plain Java arrays, with
 *       the "slot" being the {@code (batch, time)} pair.</li>
 *   <li>The {@code rl.ReplayBuffer} (the torchrl-style one) used
 *       {@link org.bytedeco.pytorch.rl.ReplayBuffer.Slot} — a list based
 *       store with one list per semantic concept.</li>
 * </ul>
 *
 * <p>Three incompatible conventions mean an off-policy algorithm could not
 * consume a robomimic dataset, and a slot written by one subtree could not
 * be read by another. {@code SlotView} gives all three subtrees a single
 * vocabulary:</p>
 *
 * <pre>
 *   slot = (row, env)      → flat index = row * nEnvs + env
 * </pre>
 *
 * <p>and a single accessor API for reading / writing the eight canonical
 * slots: {@code OBSERVATION}, {@code NEXT_OBSERVATION}, {@code ACTION},
 * {@code REWARD}, {@code DONE}, {@code ADVANTAGE}, {@code RETURN},
 * {@code LOG_PROB}.</p>
 *
 * @see Slot
 */
public final class SlotView {

    private SlotView() {
    }

    /**
     * The canonical semantic slots of an off-policy replay buffer.
     *
     * <p>These names match the ones used by Python SB3's
     * {@code ReplayBufferSamples} namedtuple, so the mapping is 1:1.</p>
     */
    public enum Slot {
        /** The observation {@code s_t}. */
        OBSERVATION,
        /** The next observation {@code s_{t+1}}. */
        NEXT_OBSERVATION,
        /** The action {@code a_t}. */
        ACTION,
        /** The reward {@code r_t}. */
        REWARD,
        /** The termination flag {@code d_t}. */
        DONE,
        /** The advantage {@code A_t} (on-policy algorithms). */
        ADVANTAGE,
        /** The return {@code R_t} (on-policy algorithms). */
        RETURN,
        /** The log-probability of the action under the behaviour policy. */
        LOG_PROB
    }

    /**
     * The flat index of a {@code (row, env)} slot.
     *
     * <p>This is the addressing rule used by the SB3 {@code ReplayBuffer}:
     * the storage is {@code [bufferSize, nEnvs, ...]} and the flat index is
     * {@code row * nEnvs + env}.</p>
     *
     * @param row   the time step
     * @param env   the environment index
     * @param nEnvs the number of environments
     * @return the flat index
     */
    public static int flatIndex(int row, int env, int nEnvs) {
        int n = Math.max(1, nEnvs);
        int e = Math.max(0, Math.min(n - 1, env));
        return Math.max(0, row) * n + e;
    }

    /**
     * The inverse of {@link #flatIndex(int, int, int)}.
     *
     * @param flat  the flat index
     * @param nEnvs the number of environments
     * @return {@code [row, env]}
     */
    public static int[] unravelIndex(int flat, int nEnvs) {
        int n = Math.max(1, nEnvs);
        return new int[]{flat / n, flat % n};
    }

    /**
     * The number of scalars occupied by one slot of the given action space.
     *
     * <p>Mirrors Python SB3's {@code get_action_dim}:</p>
     * <pre>{@code
     * if isinstance(action_space, spaces.Box):
     *     return int(np.prod(action_space.shape))
     * elif isinstance(action_space, spaces.Discrete):
     *     return 1
     * return 1
     * }</pre>
     *
     * @param actionSpace the action space
     * @return the number of scalars per slot
     */
    public static int actionDim(org.bytedeco.pytorch.rl.gymnasium.spaces.Space<?> actionSpace) {
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(actionSpace)) {
            return org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxDim(actionSpace);
        }
        // A discrete action occupies a single slot (the category index).
        return 1;
    }

    /**
     * The number of scalars occupied by one slot of the given observation space.
     *
     * @param observationSpace the observation space
     * @return the number of scalars per slot
     */
    public static int observationDim(org.bytedeco.pytorch.rl.gymnasium.spaces.Space<?> observationSpace) {
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(observationSpace)) {
            long[] shape = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.shape(observationSpace);
            int dim = 1;
            for (long s : shape) dim *= (int) s;
            return dim;
        }
        return 1;
    }

    /**
     * Write one scalar into a {@code [bufferSize, nEnvs]} tensor at the given slot.
     *
     * @param series the tensor to write into
     * @param row    the time step
     * @param env    the environment index
     * @param value  the value
     */
    public static void writeScalar(Tensor series, int row, int env, double value) {
        if (series == null || series.isNull()) return;
        try {
            series.select(0, row).select(0, env)
                    .fill_(new org.bytedeco.pytorch.Scalar(value));
        } catch (Throwable ignored) {
        }
    }

    /**
     * Read one scalar from a {@code [bufferSize, nEnvs]} tensor at the given slot.
     *
     * @param series the tensor to read from
     * @param row    the time step
     * @param env    the environment index
     * @return the value, or 0 when it cannot be read
     */
    public static double readScalar(Tensor series, int row, int env) {
        if (series == null || series.isNull()) return 0.0;
        try {
            return series.select(0, row).select(0, env).item().toDouble();
        } catch (Throwable ignored) {
            return 0.0;
        }
    }

    /**
     * Copy a vector into a {@code [bufferSize, nEnvs, dim]} tensor at the given slot.
     *
     * <p>★ V2 (Python parity / P0 correctness) ★</p>
     *
     * <p>The source tensor is <b>detached</b> before it is copied and the copy
     * itself runs under {@code torch.no_grad()}.  Both are essential:</p>
     *
     * <ol>
     *   <li>The action produced by the policy still carries the actor's
     *       autograd graph.  Copying it into the buffer with
     *       {@code slot.copy_(action)} — where {@code slot} is a <em>view</em>
     *       of the buffer — makes the buffer's {@code actions} tensor
     *       require grad and installs a {@code CopySlices} node.  Every
     *       subsequent {@code loss.backward()} then walks into the stale
     *       actor graph and dies with
     *       {@code "Trying to backward through the graph a second time"}.</li>
     *   <li>Python SB3 stores plain numpy arrays in the replay buffer, so
     *       there is no autograd history at all.  Detaching reproduces
     *       exactly that semantics.</li>
     * </ol>
     *
     * @param series the tensor to write into
     * @param row    the time step
     * @param env    the environment index
     * @param src    the source vector
     */
    public static void writeVector(Tensor series, int row, int env, Tensor src) {
        if (series == null || series.isNull() || src == null || src.isNull()) return;
        try (NoGradGuard noGrad = new NoGradGuard()) {
            Tensor slot = series.select(0, row).select(0, env);
            Tensor flat = src.detach().reshape(new long[]{slot.numel()});
            slot.reshape(new long[]{slot.numel()}).copy_(flat);
        } catch (Throwable t) {
            try (NoGradGuard noGrad = new NoGradGuard()) {
                series.select(0, row).select(0, env).copy_(src.detach());
            } catch (Throwable ignored) {
            }
        }
    }
}
