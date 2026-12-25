package org.bytedeco.pytorch.rl.agent;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;

import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * Welford running mean / variance for observation normalization.
 *
 * <p>Tracks per-feature statistics over a stream of samples shaped
 * {@code [D]} or batches {@code [N, D]}. {@link #normalize} returns
 * {@code (x - mean) / (std + eps)} with optional absolute clip.</p>
 *
 * <h2>Performance (P1-7)</h2>
 *
 * <p>The previous implementation extracted every element with its own
 * {@code select(0, i).item()} call. For a {@code [2048, 4]} observation batch
 * that is 8,192 JNI boundary crossings <em>per rollout</em> — and PPO
 * normalizes observations once per collected rollout.</p>
 *
 * <p>This version reads the whole tensor through a single
 * {@code data_ptr_float()} call and applies the <b>batched</b> Welford update
 * (merging two {@code (count, mean, M2)} statistics), so the cost is
 * {@code O(1)} JNI calls regardless of batch size.</p>
 */
public final class RunningMeanStd {
    private final long dim;
    private final double eps;
    private final float clip;
    private long count;
    private final double[] mean;
    private final double[] m2; // sum of squares of differences from the current mean

    public RunningMeanStd(long dim) {
        this(dim, 1e-8, 10.0f);
    }

    public RunningMeanStd(long dim, double eps, float clip) {
        this.dim = Math.max(1, dim);
        this.eps = eps;
        this.clip = clip;
        this.count = 0;
        this.mean = new double[(int) this.dim];
        this.m2 = new double[(int) this.dim];
    }

    public long dim() { return dim; }
    public long count() { return count; }

    /** Update from one sample {@code [D]}. */
    public synchronized void update(float[] sample) {
        if (sample == null || sample.length == 0) return;
        count += 1;
        long n = count;
        int d = (int) Math.min(dim, sample.length);
        for (int i = 0; i < d; i++) {
            double delta = sample[i] - mean[i];
            mean[i] += delta / n;
            double delta2 = sample[i] - mean[i];
            m2[i] += delta * delta2;
        }
    }

    public synchronized void updateBatch(float[][] samples) {
        if (samples == null) return;
        for (float[] s : samples) update(s);
    }

    /**
     * Update from a tensor shaped {@code [D]}, {@code [1,D]}, or {@code [N,D]}.
     * This is the method {@link PPOAgent} calls.
     *
     * <p><b>Optimised</b>: the buffer is read in one shot and the batch
     * statistics are merged into the running statistics with the standard
     * parallel-Welford formula, so the number of JNI calls is constant.</p>
     */
    public synchronized void update(Tensor x) {
        if (x == null || x.isNull() || !x.defined()) return;
        if (x.dim() == 0) return;

        // Flatten to [N, D] so the merge formula applies uniformly.
        Tensor flat = x.dim() == 1 ? x.reshape(new long[]{1, x.numel()}) : x.reshape(new long[]{-1, x.size(x.dim() - 1)});
        long rows = flat.size(0);
        long cols = flat.size(1);
        if (rows == 0 || cols == 0) {
            return;
        }

        int d = (int) Math.min(dim, cols);
        long n = rows;

        // ── Read the whole buffer in ONE JNI call ──────────────────────
        float[] buf = new float[(int) (n * cols)];
        try {
            FloatPointer p = flat.contiguous().data_ptr_float();
            if (p != null) {
                p.get(buf);
            } else {
                return;
            }
        } catch (Throwable t) {
            // Fall back to the (slow) element-wise path.
            updateElementWise(x);
            return;
        }

        // ── Batched Welford: compute the batch's own (count, mean, M2) ──
        double[] bMean = new double[d];
        double[] bM2 = new double[d];
        for (int i = 0; i < d; i++) {
            double m = 0;
            for (long r = 0; r < n; r++) {
                m += buf[(int) (r * cols + i)];
            }
            m /= n;
            double s = 0;
            for (long r = 0; r < n; r++) {
                double diff = buf[(int) (r * cols + i)] - m;
                s += diff * diff;
            }
            bMean[i] = m;
            bM2[i] = s;
        }

        // ── Merge the batch statistics into the running statistics ─────
        long total = count + n;
        for (int i = 0; i < d; i++) {
            double delta = bMean[i] - mean[i];
            double newMean = mean[i] + delta * n / total;
            double m2Term = bM2[i] + delta * delta * count * n / (double) total;
            mean[i] = newMean;
            m2[i] += m2Term;
        }
        count = total;
    }

    /** Slow element-wise fallback used when the fast path is unavailable. */
    private void updateElementWise(Tensor x) {
        long rows = x.size(0);
        for (long row = 0; row < rows; row++) {
            Tensor r = x.select(0, row).reshape(-1);
            int d = (int) Math.min(dim, r.numel());
            float[] s = new float[d];
            for (int i = 0; i < d; i++) s[i] = r.select(0, i).item().toFloat();
            update(s);
        }
    }

    /** {@code (x - mean) / std}, broadcast over leading dims. Identity if count &lt; 2. */
    public synchronized Tensor normalize(Tensor x) {
        if (x == null || x.isNull()) {
            return null;
        }
        if (count < 2) return x;
        float[] meanF = new float[(int) dim];
        float[] stdF = new float[(int) dim];
        for (int i = 0; i < dim; i++) {
            meanF[i] = (float) mean[i];
            double var = count > 1 ? m2[i] / (count - 1) : 0.0;
            stdF[i] = (float) Math.sqrt(Math.max(var, 0.0) + eps);
        }
        Tensor meanT = tensor(meanF);
        Tensor stdT = tensor(stdF);
        Tensor out = x.sub(meanT).div(stdT);
        if (clip > 0) {
            out = out.clamp(new ScalarOptional(new Scalar(-clip)),
                    new ScalarOptional(new Scalar(clip)));
        }
        return out;
    }

    public synchronized double[] meanCopy() {
        return mean.clone();
    }

    public synchronized double[] stdCopy() {
        double[] s = new double[(int) dim];
        for (int i = 0; i < dim; i++) {
            double var = count > 1 ? m2[i] / (count - 1) : 0.0;
            s[i] = Math.sqrt(Math.max(var, 0.0) + eps);
        }
        return s;
    }

    /** Restore the running statistics from a saved checkpoint. */
    public synchronized void loadState(double[] mean, double[] m2, long count) {
        if (mean != null) {
            System.arraycopy(mean, 0, this.mean, 0, Math.min(mean.length, this.mean.length));
        }
        if (m2 != null) {
            System.arraycopy(m2, 0, this.m2, 0, Math.min(m2.length, this.m2.length));
        }
        this.count = count;
    }

    /** Export the running statistics for a checkpoint. */
    public synchronized double[][] state() {
        return new double[][]{mean.clone(), m2.clone(), new double[]{count}};
    }
}
