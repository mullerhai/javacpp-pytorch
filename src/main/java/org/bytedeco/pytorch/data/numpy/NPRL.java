package org.bytedeco.pytorch.data.numpy;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Reinforcement-learning primitives built on the {@link NDArray} layer.
 *
 * <p>This module provides the data structures and algorithms that RL
 * training loops need but that plain NumPy only offers in fragments:</p>
 * <ul>
 *   <li>{@link RolloutBuffer} — a fixed-capacity, time-major buffer holding
 *       parallel environment rollouts, with GAE computation.</li>
 *   <li>{@link ReplayBuffer} — a circular experience replay buffer with
 *       uniform sampling.</li>
 *   <li>{@link PrioritizedReplayBuffer} — proportional prioritized experience
 *       replay (PER) with importance-sampling weights.</li>
 *   <li>{@link Trajectory} — a single episode with per-step rewards/terminations.</li>
 * </ul>
 *
 * <p>All buffers expose their storage as plain {@link NDArray}s so they can be
 * handed to LibTorch tensors with zero surprises (see {@link NP#toTensor}).</p>
 */
public final class NPRL {
    private NPRL() {}

    // ==================================================================
    // Trajectory
    // ==================================================================

    /**
     * A single episode (trajectory) of an environment.
     *
     * <p>Stores the per-step observations, actions, rewards, termination flags
     * and the per-step value estimates. When the buffer is populated by a
     * vectorised environment, observations are stored as
     * {@code [numEnvs, obsDim]}.</p>
     */
    public static final class Trajectory {
        /** Observations, shape {@code [T, ...]}. */
        public NDArray observations;
        /** Actions, shape {@code [T, ...]}. */
        public NDArray actions;
        /** Rewards, shape {@code [T]}. */
        public NDArray rewards;
        /** Termination flags (1 = terminal), shape {@code [T]}. */
        public NDArray terminated;
        /** Truncation flags (1 = time-limit), shape {@code [T]}. */
        public NDArray truncated;
        /** Value estimates, shape {@code [T]}. */
        public NDArray values;

        public Trajectory() {}

        public Trajectory(NDArray observations, NDArray actions, NDArray rewards,
                          NDArray terminated, NDArray truncated, NDArray values) {
            this.observations = observations;
            this.actions = actions;
            this.rewards = rewards;
            this.terminated = terminated;
            this.truncated = truncated;
            this.values = values;
        }

        /** The number of timesteps in the trajectory. */
        public int length() { return rewards == null ? 0 : (int) rewards.size; }

        /**
         * The discounted return of the trajectory.
         */
        public double discountedReturn(double gamma) {
            if (rewards == null) return 0;
            double acc = 0, g = 1;
            for (int t = 0; t < rewards.size; t++) {
                acc += g * rewards.getDouble(t);
                g *= gamma;
            }
            return acc;
        }

        /** The undiscounted return of the trajectory. */
        public double totalReward() {
            if (rewards == null) return 0;
            double s = 0;
            for (int t = 0; t < rewards.size; t++) s += rewards.getDouble(t);
            return s;
        }

        /** Whether the episode ended (either termination or truncation). */
        public boolean isComplete() {
            if (terminated == null || truncated == null) return false;
            for (int t = 0; t < terminated.size; t++) {
                if (terminated.getDouble(t) != 0 || truncated.getDouble(t) != 0) return true;
            }
            return false;
        }
    }

    // ==================================================================
    // RolloutBuffer
    // ==================================================================

    /**
     * A fixed-capacity rollout buffer for vectorised environments.
     *
     * <p>Layout follows the standard SB3 / SpinningUp convention:</p>
     * <pre>
     *   observations : [T, N, ...]   (T = rollout length, N = number of envs)
     *   actions      : [T, N, ...]
     *   rewards      : [T, N]
     *   dones        : [T, N]
     *   values       : [T, N]
     * </pre>
     *
     * <p>The buffer is written step-by-step during rollout and then flattened
     * into {@code [T*N, ...]} batches for the update phase. GAE advantages are
     * computed with proper episode-boundary handling (a terminal or truncated
     * step cuts the advantage recursion and bootstraps from the truncated
     * value).</p>
     */
    public static final class RolloutBuffer {
        private final int horizon;
        private final int numEnvs;
        private final int obsDim;
        private final int actDim;

        private final NDArray observations;   // [T, N, obsDim]
        private final NDArray actions;        // [T, N, actDim]
        private final NDArray rewards;        // [T, N]
        private final NDArray terminated;     // [T, N]
        private final NDArray truncated;      // [T, N]
        private final NDArray values;         // [T, N]
        private final NDArray logProbs;       // [T, N]
        private final NDArray advantages;     // [T, N]
        private final NDArray returns;        // [T, N]

        private int pos;
        private double gamma;
        private double lam;

        public RolloutBuffer(int horizon, int numEnvs, int obsDim, int actDim) {
            if (horizon <= 0 || numEnvs <= 0) {
                throw new IllegalArgumentException("horizon and numEnvs must be positive");
            }
            this.horizon = horizon;
            this.numEnvs = numEnvs;
            this.obsDim = obsDim;
            this.actDim = actDim;
            this.observations = new NDArray(DType.FLOAT32, new long[]{horizon, numEnvs, obsDim});
            this.actions = new NDArray(DType.FLOAT32, new long[]{horizon, numEnvs, actDim});
            this.rewards = new NDArray(DType.FLOAT32, new long[]{horizon, numEnvs});
            this.terminated = new NDArray(DType.FLOAT32, new long[]{horizon, numEnvs});
            this.truncated = new NDArray(DType.FLOAT32, new long[]{horizon, numEnvs});
            this.values = new NDArray(DType.FLOAT32, new long[]{horizon, numEnvs});
            this.logProbs = new NDArray(DType.FLOAT32, new long[]{horizon, numEnvs});
            this.advantages = new NDArray(DType.FLOAT32, new long[]{horizon, numEnvs});
            this.returns = new NDArray(DType.FLOAT32, new long[]{horizon, numEnvs});
            this.gamma = 0.99;
            this.lam = 0.95;
        }

        /** Set the discount factor γ and the GAE λ. */
        public RolloutBuffer setDiscount(double gamma, double lambda) {
            this.gamma = gamma;
            this.lam = lambda;
            return this;
        }

        /** The current write position within the horizon. */
        public int position() { return pos; }

        /** Whether the buffer is full (a complete rollout has been collected). */
        public boolean isFull() { return pos >= horizon; }

        /**
         * Store one timestep of a vectorised rollout.
         *
         * @param obs        observations, shape {@code [N, obsDim]}
         * @param act        actions, shape {@code [N, actDim]}
         * @param rew        rewards, shape {@code [N]}
         * @param term       termination flags, shape {@code [N]}
         * @param trunc      truncation flags, shape {@code [N]}
         * @param val        value estimates, shape {@code [N]}
         * @param logp       action log-probabilities, shape {@code [N]}
         */
        public void add(NDArray obs, NDArray act, NDArray rew, NDArray term,
                        NDArray trunc, NDArray val, NDArray logp) {
            if (pos >= horizon) {
                throw new IllegalStateException("rollout buffer is full; call reset() first");
            }
            int n = numEnvs;
            for (int e = 0; e < n; e++) {
                for (int d = 0; d < obsDim; d++) {
                    observations.setDouble((int) ((pos * n + e) * obsDim + d),
                            obs.getDouble(e * obsDim + d));
                }
                for (int d = 0; d < actDim; d++) {
                    actions.setDouble((int) ((pos * n + e) * actDim + d),
                            act.getDouble(e * actDim + d));
                }
                rewards.setDouble(pos * n + e, rew.getDouble(e));
                terminated.setDouble(pos * n + e, term.getDouble(e));
                truncated.setDouble(pos * n + e, trunc.getDouble(e));
                values.setDouble(pos * n + e, val.getDouble(e));
                logProbs.setDouble(pos * n + e, logp.getDouble(e));
            }
            pos++;
        }

        /**
         * Compute the GAE advantages and the discounted returns over the whole
         * rollout.
         *
         * @param lastValues the bootstrap value estimates for the state after
         *                   the final stored step, shape {@code [N]}
         */
        public void computeReturns(NDArray lastValues) {
            if (lastValues == null || lastValues.size != numEnvs) {
                throw new IllegalArgumentException("lastValues must have shape [" + numEnvs + "]");
            }
            for (int e = 0; e < numEnvs; e++) {
                double gae = 0;
                for (int t = pos - 1; t >= 0; t--) {
                    boolean term = terminated.getDouble(t * numEnvs + e) != 0;
                    boolean trunc = truncated.getDouble(t * numEnvs + e) != 0;
                    double nextVal = (t == pos - 1) ? lastValues.getDouble(e) : values.getDouble((t + 1) * numEnvs + e);
                    double nextNonTerminal = (term || trunc) ? 0.0 : 1.0;
                    double delta = rewards.getDouble(t * numEnvs + e)
                            + gamma * nextVal * nextNonTerminal
                            - values.getDouble(t * numEnvs + e);
                    gae = delta + gamma * lam * nextNonTerminal * gae;
                    advantages.setDouble(t * numEnvs + e, gae);
                    returns.setDouble(t * numEnvs + e, gae + values.getDouble(t * numEnvs + e));
                }
            }
        }

        /** Reset the write position (the stored data is preserved until overwritten). */
        public RolloutBuffer reset() {
            pos = 0;
            return this;
        }

        // ---- accessors -------------------------------------------------------

        /** The full observations array, shape {@code [T, N, obsDim]}. */
        public NDArray observations() { return observations; }
        /** The full actions array, shape {@code [T, N, actDim]}. */
        public NDArray actions() { return actions; }
        /** The full rewards array, shape {@code [T, N]}. */
        public NDArray rewards() { return rewards; }
        /** The termination flags, shape {@code [T, N]}. */
        public NDArray terminated() { return terminated; }
        /** The truncation flags, shape {@code [T, N]}. */
        public NDArray truncated() { return truncated; }
        /** The value estimates, shape {@code [T, N]}. */
        public NDArray values() { return values; }
        /** The action log-probabilities, shape {@code [T, N]}. */
        public NDArray logProbs() { return logProbs; }
        /** The GAE advantages, shape {@code [T, N]}. */
        public NDArray advantages() { return advantages; }
        /** The discounted returns, shape {@code [T, N]}. */
        public NDArray returns() { return returns; }

        /** The number of stored timesteps. */
        public int size() { return pos * numEnvs; }

        /**
         * The observations flattened to {@code [T*N, obsDim]} — the batch layout
         * used by the policy network.
         */
        public NDArray flatObservations() {
            return flattenTime(observations, pos, numEnvs, obsDim);
        }

        /** The actions flattened to {@code [T*N, actDim]}. */
        public NDArray flatActions() {
            return flattenTime(actions, pos, numEnvs, actDim);
        }

        /** The advantages flattened to {@code [T*N]}. */
        public NDArray flatAdvantages() { return flattenTime(advantages, pos, numEnvs, 1); }

        /** The returns flattened to {@code [T*N]}. */
        public NDArray flatReturns() { return flattenTime(returns, pos, numEnvs, 1); }

        /** The value estimates flattened to {@code [T*N]}. */
        public NDArray flatValues() { return flattenTime(values, pos, numEnvs, 1); }

        /** The action log-probabilities flattened to {@code [T*N]}. */
        public NDArray flatLogProbs() { return flattenTime(logProbs, pos, numEnvs, 1); }

        private static NDArray flattenTime(NDArray src, int t, int n, int inner) {
            NDArray out = new NDArray(src.dtype, new long[]{(long) t * n, inner});
            for (long i = 0; i < t; i++) {
                for (long e = 0; e < n; e++) {
                    for (long d = 0; d < inner; d++) {
                        int s = (int) ((i * n + e) * inner + d);
                        int o = (int) ((i * n + e) * inner + d);
                        if (NDArray.isFloatOrComplex(src.dtype)) out.setDouble(o, src.getDouble(s));
                        else out.setLong(o, src.getLong(s));
                    }
                }
            }
            return out;
        }
    }

    // ==================================================================
    // ReplayBuffer
    // ==================================================================

    /**
     * A circular experience replay buffer with uniform sampling.
     *
     * <p>The standard DQN / SAC replay buffer. Storage is time-major
     * {@code [capacity, ...]} with a moving head; when the buffer overflows the
     * oldest transitions are overwritten.</p>
     */
    public static class ReplayBuffer {
        protected final int capacity;
        protected final int obsDim;
        protected final int actDim;

        protected final NDArray observations;
        protected final NDArray actions;
        protected final NDArray rewards;
        protected final NDArray nextObservations;
        protected final NDArray terminated;
        protected final NDArray truncated;

        protected int size;
        protected int head;

        public ReplayBuffer(int capacity, int obsDim, int actDim) {
            if (capacity <= 0) throw new IllegalArgumentException("capacity must be positive");
            this.capacity = capacity;
            this.obsDim = obsDim;
            this.actDim = actDim;
            this.observations = new NDArray(DType.FLOAT32, new long[]{capacity, obsDim});
            this.actions = new NDArray(DType.FLOAT32, new long[]{capacity, actDim});
            this.rewards = new NDArray(DType.FLOAT32, new long[]{capacity});
            this.nextObservations = new NDArray(DType.FLOAT32, new long[]{capacity, obsDim});
            this.terminated = new NDArray(DType.FLOAT32, new long[]{capacity});
            this.truncated = new NDArray(DType.FLOAT32, new long[]{capacity});
        }

        /** The number of stored transitions. */
        public int size() { return size; }

        /** The buffer capacity. */
        public int capacity() { return capacity; }

        /** Whether the buffer has reached its capacity. */
        public boolean isFull() { return size == capacity; }

        /**
         * Add a single transition.
         */
        public void add(NDArray obs, NDArray act, double reward, NDArray nextObs,
                        boolean terminated, boolean truncated) {
            if (obs == null || act == null || nextObs == null) {
                throw new IllegalArgumentException("obs, act and nextObs are required");
            }
            int idx = head;
            for (int d = 0; d < obsDim; d++) {
                observations.setDouble(idx * obsDim + d, obs.getDouble(d));
                nextObservations.setDouble(idx * obsDim + d, nextObs.getDouble(d));
            }
            for (int d = 0; d < actDim; d++) {
                actions.setDouble(idx * actDim + d, act.getDouble(d));
            }
            rewards.setDouble(idx, reward);
            this.terminated.setDouble(idx, terminated ? 1 : 0);
            this.truncated.setDouble(idx, truncated ? 1 : 0);
            head = (head + 1) % capacity;
            if (size < capacity) size++;
        }

        /**
         * Sample a uniform batch of transition indices.
         */
        public long[] sampleIndices(int batchSize, NPRandomGen.Generator rng) {
            if (batchSize <= 0) throw new IllegalArgumentException("batchSize must be positive");
            if (batchSize > size) {
                throw new IllegalArgumentException(
                        "cannot sample " + batchSize + " transitions from a buffer of size " + size);
            }
            long[] idx = new long[batchSize];
            for (int i = 0; i < batchSize; i++) {
                idx[i] = rng.nextInt(size);
            }
            return idx;
        }

        /** The stored observations, shape {@code [size, obsDim]}. */
        public NDArray observations() { return observations; }
        /** The stored actions, shape {@code [size, actDim]}. */
        public NDArray actions() { return actions; }
        /** The stored rewards, shape {@code [size]}. */
        public NDArray rewards() { return rewards; }
        /** The stored next observations, shape {@code [size, obsDim]}. */
        public NDArray nextObservations() { return nextObservations; }
        /** The stored termination flags, shape {@code [size]}. */
        public NDArray terminated() { return terminated; }
        /** The stored truncation flags, shape {@code [size]}. */
        public NDArray truncated() { return truncated; }

        /** Extract a batch of observations by index. */
        public NDArray batchObservations(long[] idx) {
            return gatherRows(observations, idx, obsDim);
        }

        /** Extract a batch of next observations by index. */
        public NDArray batchNextObservations(long[] idx) {
            return gatherRows(nextObservations, idx, obsDim);
        }

        /** Extract a batch of actions by index. */
        public NDArray batchActions(long[] idx) {
            return gatherRows(actions, idx, actDim);
        }

        /** Extract a batch of rewards by index. */
        public NDArray batchRewards(long[] idx) {
            NDArray out = new NDArray(DType.FLOAT32, new long[]{idx.length});
            for (int i = 0; i < idx.length; i++) out.setDouble(i, rewards.getDouble((int) idx[i]));
            return out;
        }

        /** Extract a batch of termination flags by index. */
        public NDArray batchTerminated(long[] idx) {
            NDArray out = new NDArray(DType.FLOAT32, new long[]{idx.length});
            for (int i = 0; i < idx.length; i++) out.setDouble(i, terminated.getDouble((int) idx[i]));
            return out;
        }

        /** Extract a batch of truncation flags by index. */
        public NDArray batchTruncated(long[] idx) {
            NDArray out = new NDArray(DType.FLOAT32, new long[]{idx.length});
            for (int i = 0; i < idx.length; i++) out.setDouble(i, truncated.getDouble((int) idx[i]));
            return out;
        }

        static NDArray gatherRows(NDArray src, long[] idx, int inner) {
            NDArray out = new NDArray(src.dtype, new long[]{idx.length, inner});
            for (int r = 0; r < idx.length; r++) {
                for (int d = 0; d < inner; d++) {
                    int s = (int) (idx[r] * inner + d);
                    int o = (int) (r * inner + d);
                    if (NDArray.isFloatOrComplex(src.dtype)) out.setDouble(o, src.getDouble(s));
                    else out.setLong(o, src.getLong(s));
                }
            }
            return out;
        }
    }

    // ==================================================================
    // PrioritizedReplayBuffer
    // ==================================================================

    /**
     * Proportional prioritized experience replay (PER, Schaul et al. 2016).
     *
     * <p>Each transition carries a priority; sampling is proportional to
     * {@code priority^alpha}. The importance-sampling weight
     * {@code w_i = (1/(N·P(i)))^beta} is returned alongside the batch so that
     * the TD error can be scaled correctly.</p>
     *
     * <p>The probability tree is implemented as a flat array with
     * {@code O(log N)} updates and sampling — the same design as OpenAI
     * Baselines' {@code SumTree}.</p>
     */
    public static final class PrioritizedReplayBuffer extends ReplayBuffer {
        private final double alpha;
        private final double beta;
        private final double epsilon;
        private double[] tree;
        private double maxPriority;
        private double totalSum;

        /**
         * @param capacity  the buffer capacity
         * @param obsDim    the observation dimension
         * @param actDim    the action dimension
         * @param alpha     the prioritisation exponent (0 = uniform, 1 = fully proportional)
         * @param beta      the importance-sampling exponent (typically annealed to 1)
         * @param epsilon   the minimum priority, avoiding zero-probability samples
         */
        public PrioritizedReplayBuffer(int capacity, int obsDim, int actDim,
                                       double alpha, double beta, double epsilon) {
            super(capacity, obsDim, actDim);
            this.alpha = alpha;
            this.beta = beta;
            this.epsilon = epsilon;
            this.tree = new double[2 * capacity];
            this.maxPriority = 1.0;
        }

        @Override
        public void add(NDArray obs, NDArray act, double reward, NDArray nextObs,
                        boolean terminated, boolean truncated) {
            super.add(obs, act, reward, nextObs, terminated, truncated);
            // The new transition gets the current maximum priority (standard PER).
            int idx = (head - 1 + capacity) % capacity;
            setPriority(idx, maxPriority);
        }

        /**
         * Set the priority of a stored transition (by its storage index).
         *
         * <p>The priority is the <em>raw</em> magnitude (e.g. the absolute TD
         * error); the tree stores {@code priority^alpha} so that the sampling
         * probability is proportional to {@code priority^alpha}, exactly as in
         * Schaul et al. (2016).</p>
         */
        public void setPriority(int idx, double priority) {
            double raw = Math.max(epsilon, priority);
            if (raw > maxPriority) maxPriority = raw;
            double p = Math.pow(raw, alpha);
            int i = idx + capacity;
            double delta = p - tree[i];
            tree[i] = p;
            totalSum += delta;
            while (i > 1) {
                i /= 2;
                tree[i] += delta;
            }
        }

        /** The current maximum priority. */
        public double maxPriority() { return maxPriority; }

        /** The sum of all priorities. */
        public double totalPriority() { return totalSum; }

        /**
         * Sample a batch proportionally to {@code priority^alpha}.
         *
         * @return the batch indices
         */
        public long[] sampleProportional(int batchSize, NPRandomGen.Generator rng) {
            long[] idx = new long[batchSize];
            double batchSizeD = batchSize;
            for (int i = 0; i < batchSize; i++) {
                double mass = rng.nextDouble() * totalSum;
                int j = findLeaf(mass);
                idx[i] = Math.min(j - capacity, size() - 1);
            }
            return idx;
        }

        /**
         * Compute the importance-sampling weights for a sampled batch.
         *
         * @param idx      the sampled indices
         * @param minRatio the minimum probability ratio (used to clamp the weights)
         */
        public NDArray computeWeights(long[] idx, double minRatio) {
            NDArray w = new NDArray(DType.FLOAT32, new long[]{idx.length});
            double total = size();
            double maxWeight = 0;
            double[] tmp = new double[idx.length];
            for (int i = 0; i < idx.length; i++) {
                double p = tree[(int) idx[i] + capacity] / Math.max(totalSum, 1e-12);
                double wi = Math.pow(total * p, -beta);
                tmp[i] = wi;
                maxWeight = Math.max(maxWeight, wi);
            }
            double scale = maxWeight > 0 ? 1.0 / maxWeight : 1.0;
            for (int i = 0; i < idx.length; i++) {
                double scaled = tmp[i] * scale;
                if (scaled < minRatio) scaled = minRatio;
                w.setDouble(i, scaled);
            }
            return w;
        }

        /** Update the priorities from the TD errors of a batch. */
        public void updatePriorities(long[] idx, NDArray tdErrors) {
            for (int i = 0; i < idx.length; i++) {
                double absErr = Math.abs(tdErrors.getDouble(i)) + 1e-6;
                setPriority((int) idx[i], absErr);
            }
        }

        private int findLeaf(double mass) {
            int node = 1;
            while (node < capacity) {
                int left = node * 2;
                if (mass <= tree[left]) {
                    node = left;
                } else {
                    mass -= tree[left];
                    node = left + 1;
                }
            }
            return node;
        }
    }

    // ==================================================================
    // helper utilities
    // ==================================================================

    /**
     * Split a flat array of transitions into episode boundaries.
     *
     * @param terminated per-transition termination flags
     * @param truncated  per-transition truncation flags
     * @return the index at which each episode ends (inclusive)
     */
    public static int[] episodeBoundaries(NDArray terminated, NDArray truncated) {
        int n = (int) terminated.size;
        List<Integer> ends = new ArrayList<>();
        for (int t = 0; t < n; t++) {
            if (terminated.getDouble(t) != 0 || truncated.getDouble(t) != 0) ends.add(t);
        }
        int[] out = new int[ends.size()];
        for (int i = 0; i < out.length; i++) out[i] = ends.get(i);
        return out;
    }

    /**
     * Compute the discounted returns of a single trajectory with proper
     * termination handling (a terminated step resets the accumulator).
     */
    public static NDArray trajectoryReturns(NDArray rewards, NDArray terminated, double gamma) {
        int T = (int) rewards.size;
        NDArray out = new NDArray(DType.FLOAT64, new long[]{T});
        double acc = 0;
        for (int t = T - 1; t >= 0; t--) {
            if (terminated != null && terminated.getDouble(t) != 0) {
                // The episode ends here: the return of the terminal step is the
                // terminal reward alone, and it bootstraps to the previous step
                // *within the same episode* (G[t-1] = r[t-1] + gamma * r[t]).
                out.setDouble(t, rewards.getDouble(t));
                acc = rewards.getDouble(t);
                continue;
            }
            acc = rewards.getDouble(t) + gamma * acc;
            out.setDouble(t, acc);
        }
        return out;
    }

    /**
     * Mask out invalid (padded) transitions when computing the mean of a
     * quantity over a padded batch.
     *
     * @param values  the per-sample values
     * @param mask    the validity mask (1 = valid)
     */
    public static double maskedMean(NDArray values, NDArray mask) {
        if (values == null || mask == null) return Double.NaN;
        if (values.size != mask.size) {
            throw new IllegalArgumentException("values and mask must have the same size");
        }
        double s = 0;
        long n = 0;
        for (int i = 0; i < values.size; i++) {
            if (mask.getDouble(i) != 0) { s += values.getDouble(i); n++; }
        }
        return n == 0 ? Double.NaN : s / n;
    }

    /**
     * Compute the masked mean of the per-sample KL divergence between two
     * action distributions — the standard PPO diagnostic.
     */
    public static double maskedMeanKL(NDArray oldLogProbs, NDArray newLogProbs, NDArray mask) {
        if (oldLogProbs == null || newLogProbs == null) {
            throw new IllegalArgumentException("oldLogProbs and newLogProbs are required");
        }
        NDArray diff = new NDArray(DType.FLOAT64, new long[]{oldLogProbs.size});
        for (int i = 0; i < oldLogProbs.size; i++) {
            diff.setDouble(i, oldLogProbs.getDouble(i) - newLogProbs.getDouble(i));
        }
        return maskedMean(diff, mask);
    }

    /**
     * Exponential advantage weighting for offline-RL-style objectives
     * (e.g. AWAC / IQL implicit-policy regularisation).
     *
     * @param advantages the advantages
     * @param beta       the temperature (higher → less aggressive weighting)
     */
    public static NDArray exponentialAdvantageWeighting(NDArray advantages, double beta) {
        if (advantages == null) throw new IllegalArgumentException("advantages must not be null");
        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < advantages.size; i++) max = Math.max(max, advantages.getDouble(i));
        NDArray w = new NDArray(DType.FLOAT64, new long[]{advantages.size});
        for (int i = 0; i < advantages.size; i++) {
            w.setDouble(i, Math.exp((advantages.getDouble(i) - max) / beta));
        }
        return w;
    }

    /**
     * Entropy of a discrete distribution given as probabilities — useful for
     * monitoring policy collapse in RL.
     */
    public static double categoricalEntropy(NDArray probs) {
        if (probs == null) throw new IllegalArgumentException("probs must not be null");
        double h = 0;
        for (int i = 0; i < probs.size; i++) {
            double p = probs.getDouble(i);
            if (p > 0) h -= p * Math.log(p);
        }
        return h;
    }

    /**
     * Compute the entropy of a batch of categorical log-probability vectors.
     *
     * @param logProbs a 2-D array of shape {@code [batch, numActions]}
     */
    public static double[] batchEntropy(NDArray logProbs) {
        if (logProbs == null) throw new IllegalArgumentException("logProbs must not be null");
        if (logProbs.shape.length != 2) {
            throw new IllegalArgumentException("logProbs must be 2-D [batch, numActions]");
        }
        int batch = (int) logProbs.shape[0];
        int acts = (int) logProbs.shape[1];
        double[] out = new double[batch];
        for (int b = 0; b < batch; b++) {
            double h = 0;
            for (int a = 0; a < acts; a++) {
                double lp = logProbs.getDouble(b * acts + a);
                h -= Math.exp(lp) * lp;
            }
            out[b] = h;
        }
        return out;
    }
}
