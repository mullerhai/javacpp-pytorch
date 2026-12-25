/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.buffers;

import java.util.Random;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Replay buffer used for computing n-step returns in off-policy algorithms like SAC/DQN.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/buffers.py:847-955}
 * （{@code class NStepReplayBuffer(ReplayBuffer)}）。</b></p>
 *
 * <p>The n-step return combines multiple steps of future rewards, discounted by
 * the discount factor gamma. This can help improve sample efficiency and credit
 * assignment.</p>
 *
 * <p>This implementation uses the same storage space as a normal replay buffer,
 * and vectorized operations at sampling time to efficiently compute the n-step
 * return, without requiring extra memory.</p>
 *
 * <p><b>1:1 约束</b>：</p>
 * <ul>
 *   <li>{@code optimizeMemoryUsage=true} 不被支持（Python 抛
 *       {@code NotImplementedError}）；</li>
 *   <li>采样时把 {@code self.pos - 1} 处的 {@code timeouts} 临时置为
 *       {@code timeouts | ~dones}，避免跨 episode 采样，采样后<b>必须还原</b>；</li>
 *   <li>折扣因子：{@code discounts = gamma ** arange(n_steps)}，
 *       掩码在第一个 done/truncated 处（含）截断；</li>
 *   <li>自举折扣：{@code target_q_discounts = gamma ** mask.sum(axis=1)}。</li>
 * </ul>
 */
public class NStepReplayBuffer extends ReplayBuffer {

    /** Number of steps to accumulate rewards for n-step returns。 */
    protected final int nSteps;

    /** Discount factor for future rewards。 */
    protected final float gamma;

    /** Per-slot timeout flags: shape [bufferSize, nEnvs]。 */
    protected Tensor timeouts;

    public NStepReplayBuffer(int bufferSize, Space<?> obsSpace, Space<?> actSpace,
                             Device device, int nEnvs, int nSteps, float gamma) {
        this(bufferSize, obsSpace, actSpace, device, nEnvs, false, nSteps, gamma);
    }

    /**
     * @param bufferSize           Max number of element in the buffer
     * @param obsSpace             Observation space
     * @param actSpace             Action space
     * @param device               PyTorch device
     * @param nEnvs                Number of parallel environments
     * @param optimizeMemoryUsage  Not supported
     * @param nSteps               Number of steps to accumulate rewards for n-step returns
     * @param gamma                Discount factor for future rewards
     */
    public NStepReplayBuffer(int bufferSize, Space<?> obsSpace, Space<?> actSpace,
                             Device device, int nEnvs, boolean optimizeMemoryUsage,
                             int nSteps, float gamma) {
        super(bufferSize, obsSpace, actSpace, device, nEnvs, optimizeMemoryUsage);
        if (optimizeMemoryUsage) {
            throw new UnsupportedOperationException(
                    "NStepReplayBuffer doesn't support optimizeMemoryUsage=True");
        }
        this.nSteps = nSteps;
        this.gamma = gamma;
        try {
            timeouts = org.bytedeco.pytorch.global.torch.zeros(
                    new long[]{bufferSize, Math.max(1, nEnvs)},
                    new org.bytedeco.pytorch.TensorOptions().dtype(
                            new org.bytedeco.pytorch.ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.ScalarType.Float)));
        } catch (Throwable t) {
            timeouts = org.bytedeco.pytorch.global.torch.zeros(new long[]{bufferSize, Math.max(1, nEnvs)});
        }
    }

    /** @return the number of accumulation steps */
    public int getNSteps() {
        return nSteps;
    }

    /** @return the discount factor */
    public float getGamma() {
        return gamma;
    }

    /** @return the per-slot timeout flags */
    public Tensor getTimeouts() {
        return timeouts;
    }

    /**
     * Set the timeout flag at the given slot.
     *
     * @param row   the time step
     * @param env   the environment index
     * @param value the value
     */
    public void setTimeout(int row, int env, float value) {
        if (timeouts == null) {
            return;
        }
        try {
            timeouts.select(0, row).select(0, env).fill_(new Scalar(value));
        } catch (Throwable ignored) {
        }
    }

    /**
     * Sample a batch of transitions and compute n-step returns.
     *
     * <p>For each sampled transition, the method computes the cumulative
     * discounted reward over the next {@code n_steps}, properly handling
     * episode termination and timeouts. The next observation and done flag
     * correspond to the last transition in the computed n-step trajectory.</p>
     *
     * @param batchSize the batch size
     * @return a batch of samples with n-step returns and corresponding observations/actions
     */
    @Override
    public ReplayBufferSamples sample(int batchSize) {
        int upperBound = full ? bufferSize : pos;
        if (upperBound <= 0) {
            throw new IllegalStateException("cannot sample from an empty replay buffer");
        }
        int n = Math.min(batchSize, upperBound * Math.max(1, nEnvs));

        Random rnd = this.random != null ? this.random : new Random();

        // Randomly choose env indices for each sample
        int[] batchInds = new int[n];
        int[] envIndices = new int[n];
        for (int i = 0; i < n; i++) {
            batchInds[i] = rnd.nextInt(upperBound);
            envIndices[i] = Math.max(1, nEnvs) > 0 ? rnd.nextInt(Math.max(1, nEnvs)) : 0;
        }

        // Note: the self.pos index is dangerous (will overlap two different
        // episodes when the buffer is full) so we set self.pos-1 to
        // truncated=True (temporarily) if done=False and truncated=False
        int lastValidIndex = pos - 1;
        boolean[] originalTimeout = new boolean[Math.max(1, nEnvs)];
        for (int e = 0; e < Math.max(1, nEnvs); e++) {
            originalTimeout[e] = readTimeout(lastValidIndex, e);
            boolean done = readDone(lastValidIndex, e);
            if (!done) {
                writeTimeout(lastValidIndex, e, true);
            }
        }

        try {
            // Compute n-step indices with wrap-around
            int[][] indices = new int[n][nSteps];
            for (int i = 0; i < n; i++) {
                for (int s = 0; s < nSteps; s++) {
                    indices[i][s] = (batchInds[i] + s) % bufferSize;
                }
            }

            // Compute masks: 1 until first done/truncation (inclusive)
            float[][] rewardsSeq = new float[n][nSteps];
            boolean[][] doneOrTruncated = new boolean[n][nSteps];
            for (int i = 0; i < n; i++) {
                for (int s = 0; s < nSteps; s++) {
                    rewardsSeq[i][s] = readReward(indices[i][s], envIndices[i]);
                    doneOrTruncated[i][s] = readDone(indices[i][s], envIndices[i])
                            || readTimeout(indices[i][s], envIndices[i]);
                }
            }

            float[] discounts = new float[nSteps];
            for (int s = 0; s < nSteps; s++) {
                discounts[s] = (float) Math.pow(gamma, s);
            }

            float[] nStepReturns = new float[n];
            float[] targetQDiscounts = new float[n];
            int[] lastIndices = new int[n];

            for (int i = 0; i < n; i++) {
                // done_idx: first done/truncation, or n_steps - 1
                int doneIdx = nSteps - 1;
                boolean any = false;
                for (int s = 0; s < nSteps; s++) {
                    if (doneOrTruncated[i][s]) {
                        doneIdx = s;
                        any = true;
                        break;
                    }
                }
                if (!any) {
                    doneIdx = nSteps - 1;
                }

                // mask = arange(n_steps) <= done_idx
                int maskSum = 0;
                float acc = 0f;
                for (int s = 0; s < nSteps; s++) {
                    if (s <= doneIdx) {
                        acc += rewardsSeq[i][s] * discounts[s];
                        maskSum++;
                    }
                }
                nStepReturns[i] = acc;
                // It is gamma ** n_steps by default but should be adjusted in
                // case of early termination/truncation.
                targetQDiscounts[i] = (float) Math.pow(gamma, maskSum);

                lastIndices[i] = (batchInds[i] + doneIdx) % bufferSize;
            }

            // Gather observations and actions
            Tensor obs = gather(observations, batchInds, envIndices);
            Tensor nextObs = gather(nextObservations, lastIndices, envIndices);
            Tensor act = gather(actions, batchInds, envIndices);

            float[] finalDones = new float[n];
            for (int i = 0; i < n; i++) {
                float nextDone = readDone(lastIndices[i], envIndices[i]) ? 1f : 0f;
                float nextTimeout = readTimeout(lastIndices[i], envIndices[i]) ? 1f : 0f;
                finalDones[i] = nextDone * (1.0f - nextTimeout);
            }

            Tensor rewardT = org.bytedeco.pytorch.global.torch.tensor(nStepReturns);
            Tensor doneT = org.bytedeco.pytorch.global.torch.tensor(finalDones);
            Tensor discountT = org.bytedeco.pytorch.global.torch.tensor(targetQDiscounts);

            return new ReplayBufferSamples(obs, act, nextObs, doneT, rewardT, discountT);
        } finally {
            // Revert back tmp changes to avoid sampling across episodes
            for (int e = 0; e < Math.max(1, nEnvs); e++) {
                writeTimeout(lastValidIndex, e, originalTimeout[e]);
            }
        }
    }

    // ── helpers ──────────────────────────────────────────────

    private float readReward(int row, int env) {
        try {
            return rewards.select(0, row).select(0, env).item().toFloat();
        } catch (Throwable t) {
            return 0f;
        }
    }

    private boolean readDone(int row, int env) {
        try {
            return dones.select(0, row).select(0, env).item().toFloat() != 0f;
        } catch (Throwable t) {
            return false;
        }
    }

    private boolean readTimeout(int row, int env) {
        if (timeouts == null) {
            return false;
        }
        try {
            return timeouts.select(0, row).select(0, env).item().toFloat() != 0f;
        } catch (Throwable t) {
            return false;
        }
    }

    private void writeTimeout(int row, int env, boolean value) {
        if (timeouts == null) {
            return;
        }
        try {
            timeouts.select(0, row).select(0, env).fill_(new Scalar(value ? 1f : 0f));
        } catch (Throwable ignored) {
        }
    }

    /**
     * Gather {@code src[row, env, :]} for every (row, env) pair.
     *
     * @param src        the source tensor
     * @param rows       the row indices
     * @param envs       the env indices
     * @return the gathered tensor, shape {@code [n, dim]}
     */
    protected static Tensor gather(Tensor src, int[] rows, int[] envs) {
        if (src == null) {
            return org.bytedeco.pytorch.global.torch.zeros(new long[]{rows.length});
        }
        int n = rows.length;
        try {
            long[] shape = src.sizes().vec().get();
            int dim = 1;
            for (int i = 2; i < shape.length; i++) {
                dim *= (int) shape[i];
            }
            float[] flat = new float[n * dim];
            for (int i = 0; i < n; i++) {
                Tensor slot = src.select(0, rows[i]).select(0, envs[i]).reshape(new long[]{dim});
                float[] vals = Utils0.toFloatArray(slot);
                System.arraycopy(vals, 0, flat, i * dim, dim);
            }
            return org.bytedeco.pytorch.global.torch.tensor(flat).reshape(new long[]{n, dim});
        } catch (Throwable t) {
            return org.bytedeco.pytorch.global.torch.zeros(new long[]{n});
        }
    }
}
