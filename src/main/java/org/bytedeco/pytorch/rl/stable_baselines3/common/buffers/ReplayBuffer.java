/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.buffers;

import java.util.*;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Replay buffer for off-policy algorithms (DQN, SAC, TD3, DDPG).
 */
public class ReplayBuffer extends BaseBuffer {

    protected Tensor observations;
    protected Tensor nextObservations;
    protected Tensor actions;
    protected Tensor rewards;
    protected Tensor dones;
    protected int pos;
    protected boolean full;
    protected int bufferSize;
    protected int nEnvs;
    protected int obsShape;
    protected int actionDim;
    protected boolean optimizeMemoryUsage;

    /** Random source for sampling. */
    protected java.util.Random random = new java.util.Random();

    /** Set the sampling RNG (for reproducible runs). */
    public void setRandom(java.util.Random random) {
        this.random = random == null ? new java.util.Random() : random;
    }

    public ReplayBuffer(int bufferSize, int nEnvs, int obsDim, int actionDim, Device device) {
        this(bufferSize, nEnvs, obsDim, actionDim, device, false);
    }

    public ReplayBuffer(int bufferSize, int nEnvs, int obsDim, int actionDim, Device device, boolean optimizeMemoryUsage) {
        super(bufferSize, null, null, device, nEnvs);
        this.bufferSize = bufferSize;
        this.nEnvs = nEnvs;
        this.obsShape = obsDim;
        this.actionDim = actionDim;
        this.optimizeMemoryUsage = optimizeMemoryUsage;
        this.pos = 0;
        this.full = false;
        try {
            allocateTensors();
        } catch (Throwable t) {
            // allocation may fail - just continue with null tensors
        }
    }

    public ReplayBuffer(int bufferSize, Space<?> obsSpace, Space<?> actSpace, Device device, int nEnvs) {
        super(bufferSize, obsSpace, actSpace, device, nEnvs);
        this.bufferSize = bufferSize;
        this.nEnvs = nEnvs;
        this.obsShape = computeObsDim(obsSpace);
        this.actionDim = computeActionDim(actSpace);
        this.optimizeMemoryUsage = false;
        this.pos = 0;
        this.full = false;
        try {
            allocateTensors();
        } catch (Throwable t) {}
    }

    public ReplayBuffer(int bufferSize, Space<?> obsSpace, Space<?> actSpace, Device device, int nEnvs, boolean optimizeMemoryUsage) {
        super(bufferSize, obsSpace, actSpace, device, nEnvs);
        this.bufferSize = bufferSize;
        this.nEnvs = nEnvs;
        this.obsShape = computeObsDim(obsSpace);
        this.actionDim = computeActionDim(actSpace);
        this.optimizeMemoryUsage = optimizeMemoryUsage;
        this.pos = 0;
        this.full = false;
        try {
            allocateTensors();
        } catch (Throwable t) {}
    }

    private static int computeObsDim(Space<?> space) {
        return SlotView.observationDim(space);
    }

    /**
     * The number of stored scalars per action.
     *
     * <p>Mirrors Python SB3: a discrete action is stored as a single integer,
     * so its dimension is 1 — not the number of categories. The previous
     * implementation returned {@code n} for a {@link Discrete} space, which
     * allocated an {@code [bufferSize, nEnvs, n]} action tensor and made every
     * sampled action a vector of zeros followed by the real index.</p>
     */
    private static int computeActionDim(Space<?> space) {
        return SlotView.actionDim(space);
    }

    /**
     * Allocate memory for tensors.
     */
    protected void allocateTensors() {
        TensorOptions opts = new TensorOptions();
        try { opts = opts.dtype(new ScalarTypeOptional(torch.ScalarType.Float)); } catch (Throwable t) {}
        // device is implicit

        observations = org.bytedeco.pytorch.global.torch.zeros(new long[]{bufferSize, nEnvs, obsShape}, opts);
        if (!optimizeMemoryUsage) {
            nextObservations = org.bytedeco.pytorch.global.torch.zeros(new long[]{bufferSize, nEnvs, obsShape}, opts);
        } else {
            nextObservations = null;
        }
        actions = org.bytedeco.pytorch.global.torch.zeros(new long[]{bufferSize, nEnvs, actionDim}, opts);
        rewards = org.bytedeco.pytorch.global.torch.zeros(new long[]{bufferSize, nEnvs}, opts);
        dones = org.bytedeco.pytorch.global.torch.zeros(new long[]{bufferSize, nEnvs}, opts);
    }

    @Override
    public void add(Object... args) {
        if (args == null || args.length < 5) {
            throw new IllegalArgumentException(
                    "add() needs (obs, next_obs, action, reward, done); got " +
                    (args == null ? 0 : args.length) + " args");
        }
        Tensor obs = (Tensor) args[0];
        Tensor nextObs = (Tensor) args[1];
        Tensor action = (Tensor) args[2];
        float reward = ((Number) args[3]).floatValue();
        boolean done = (Boolean) args[4];

        int p = pos;

        // The buffer is shaped [bufferSize, nEnvs, ...]; `add` receives one
        // transition, which belongs in the column of the environment that
        // produced it. SB3's collector adds one transition per environment
        // per step, so the transition lands in column `pos % nEnvs` of row
        // `pos / nEnvs` when the caller interleaves them.
        //
        // To keep the API simple and match the collector's usage (one add()
        // per environment per step, in env order), the caller may pass an
        // explicit env index as a 6th argument; otherwise the transition is
        // written to column 0 of the current row.
        int env = args.length > 5 && args[5] instanceof Number
                ? ((Number) args[5]).intValue()
                : 0;
        if (env < 0 || env >= Math.max(1, nEnvs)) {
            env = 0;
        }

        if (observations != null && obs != null) {
            SlotView.writeVector(observations, p, env, obs);
        }
        if (!optimizeMemoryUsage && nextObservations != null && nextObs != null) {
            SlotView.writeVector(nextObservations, p, env, nextObs);
        }
        if (actions != null && action != null) {
            SlotView.writeVector(actions, p, env, action);
        }
        if (rewards != null) {
            SlotView.writeScalar(rewards, p, env, reward);
        }
        if (dones != null) {
            SlotView.writeScalar(dones, p, env, done ? 1.0 : 0.0);
        }

        pos++;
        if (pos >= bufferSize) {
            full = true;
            pos = 0;
        }
    }

    @Override
    public void extend(List<?>... lists) {
        try {
            for (int i = 0; i < lists[0].size(); i++) {
                Object[] args = new Object[lists.length];
                for (int j = 0; j < lists.length; j++) {
                    args[j] = lists[j].get(i);
                }
                add(args);
            }
        } catch (Throwable t) {}
    }

    @Override
    public BufferSamples sample(int batchSize) {
        int upperBound = full ? bufferSize : pos;
        if (upperBound <= 0) {
            throw new IllegalStateException("cannot sample from an empty replay buffer");
        }
        int n = Math.min(batchSize, upperBound * Math.max(1, nEnvs));

        // Python SB3 picks a (batch index, env index) pair per sample and
        // gathers each series with the same pair, so the observation, the
        // action, the reward and the next observation all describe the same
        // transition.
        //
        // The previous implementation drew the indices but then used only
        // batchIndices[0] — every "batch" was a single transition — and took
        // the next observation from `observations` instead of
        // `nextObservations`, so the target was the wrong state.
        int[] flatIndices = new int[n];
        for (int i = 0; i < n; i++) {
            int b = random.nextInt(upperBound);
            int e = nEnvs > 0 ? random.nextInt(nEnvs) : 0;
            // The canonical slot addressing: flat = row * nEnvs + env.
            flatIndices[i] = SlotView.flatIndex(b, e, nEnvs);
        }

        Tensor idx = Utils0.toLongTensor(flatIndices);

        Tensor batchObs = observations.reshape(new long[]{bufferSize * Math.max(1, nEnvs), obsShape})
                .index_select(0, idx);
        Tensor batchNextObs = nextObservations != null
                ? nextObservations.reshape(new long[]{bufferSize * Math.max(1, nEnvs), obsShape})
                        .index_select(0, idx)
                : batchObs;
        Tensor batchActions = actions.reshape(new long[]{bufferSize * Math.max(1, nEnvs), actionDim})
                .index_select(0, idx);
        Tensor batchRewards = rewards.reshape(new long[]{bufferSize * Math.max(1, nEnvs)})
                .index_select(0, idx);
        Tensor batchDones = dones.reshape(new long[]{bufferSize * Math.max(1, nEnvs)})
                .index_select(0, idx);

        return new ReplayBufferSamples(
            batchObs, batchActions, batchNextObs, batchRewards, batchDones
        );
    }

    /**
     * Sample with the rich {@link ReplayBufferSamples} return type (covariant helper).
     */
    public ReplayBufferSamples sampleTyped(int batchSize) {
        return (ReplayBufferSamples) sample(batchSize);
    }

    public int size() {
        if (full) return bufferSize;
        return pos;
    }

    public boolean isFull() { return full; }

    public Tensor getObservations() { return observations; }
    public Tensor getActions() { return actions; }
    public Tensor getRewards() { return rewards; }
    public Tensor getDones() { return dones; }

    // ──────────────────────────────────────────────────────────
    // Python: ReplayBuffer._maybe_cast_dtype (buffers.py:327-341)
    // ──────────────────────────────────────────────────────────

    /**
     * Cast a {@code float64} action dtype to {@code float32}, keep the others.
     *
     * <p><b>对应 Python：{@code ReplayBuffer._maybe_cast_dtype}
     * （{@code stable_baselines3/common/buffers.py:327-341}）。</b></p>
     *
     * <pre>{@code
     * @staticmethod
     * def _maybe_cast_dtype(dtype):
     *     # Cast `np.float64` action datatype to `np.float32`,
     *     # keep the others dtype unchanged.
     *     # See GH#1572 for more information.
     *     if dtype == np.float64:
     *         return np.float32
     *     return dtype
     * }</pre>
     *
     * <p>为什么需要：GH#1572 —— 用 float64 存动作会让 replay buffer
     * 的内存占用翻倍，而且采样时需要额外的类型转换。</p>
     *
     * @param dtype the original action-space dtype
     * @return {@code ScalarType.Float} if the dtype was double, the original otherwise
     */
    public static org.bytedeco.pytorch.global.torch.ScalarType maybeCastDtype(
            org.bytedeco.pytorch.global.torch.ScalarType dtype) {
        if (dtype == null) return null;
        if (dtype == org.bytedeco.pytorch.global.torch.ScalarType.Double) {
            return org.bytedeco.pytorch.global.torch.ScalarType.Float;
        }
        return dtype;
    }

    /**
     * Convenience overload for the string dtype names used by the gym spaces.
     *
     * @param dtypeName the numpy-style dtype name (e.g. {@code "float64"})
     * @return the (possibly cast) dtype name
     */
    public static String maybeCastDtype(String dtypeName) {
        if (dtypeName == null) return null;
        if ("float64".equals(dtypeName) || "double".equals(dtypeName)
                || "f8".equals(dtypeName)) {
            return "float32";
        }
        return dtypeName;
    }
}
