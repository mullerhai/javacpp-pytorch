package org.bytedeco.pytorch.rl;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.optim.Optimizer;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Training-quality metrics for reinforcement learning.
 *
 * <h2>Why (P2-4)</h2>
 *
 * <p>The RL trainers only recorded <em>wall-clock</em> timings. Wall-clock
 * tells you nothing about whether the policy is actually improving — a
 * PPO run can be fast and completely broken. The metrics that matter are:</p>
 * <ul>
 *   <li><b>episodic return</b> — is the policy getting better at the task?</li>
 *   <li><b>policy entropy</b> — is the policy still exploring? A policy that
 *       collapses to a deterministic action stops learning permanently.</li>
 *   <li><b>approx KL</b> — how far did the policy move in one update? A
 *       large KL means the learning rate is too high for the trust region;
 *       this is the single most useful PPO health indicator.</li>
 *   <li><b>clip fraction</b> — what fraction of samples were clipped? Values
 *       far above ~0.3 indicate that the update is too aggressive.</li>
 *   <li><b>explained variance</b> — is the critic learning? Between 0 and 1
 *       is healthy; negative means the critic is worse than predicting the
 *       mean.</li>
 * </ul>
 *
 * <p>This class accumulates the metrics of one training run and exposes
 * them as a snapshot map, so a benchmark harness can assert on them.</p>
 */
public final class RLMetrics {

    private final Map<String, Double> values = new LinkedHashMap<>();
    private final Map<String, Long> counters = new LinkedHashMap<>();

    private int episodeCount;
    private double episodicReturnSum;
    private double episodicReturnSumSq;
    private double lastEpisodicReturn = Double.NaN;

    private int updateCount;
    private double lastLoss = Double.NaN;
    private double lastEntropy = Double.NaN;
    private double lastApproxKL = Double.NaN;
    private double lastClipFraction = Double.NaN;
    private double lastExplainedVariance = Double.NaN;

    /** Record the return of a finished episode. */
    public synchronized void recordEpisodeReturn(double episodicReturn) {
        episodeCount++;
        episodicReturnSum += episodicReturn;
        episodicReturnSumSq += episodicReturn * episodicReturn;
        lastEpisodicReturn = episodicReturn;
    }

    /** Record the outcome of one policy update. */
    public synchronized void recordUpdate(OnPolicyUpdate.Result result) {
        if (result == null) {
            return;
        }
        updateCount++;
        if (result.getLoss() != null && !result.getLoss().isNull()) {
            lastLoss = result.getLoss().item().toDouble();
        }
        lastEntropy = result.getEntropy();
        lastApproxKL = result.getApproxKL();
        lastClipFraction = result.getClipFraction();
        lastExplainedVariance = result.getExplainedVariance();
    }

    /** Record a scalar metric under an arbitrary name. */
    public synchronized void put(String name, double value) {
        values.put(name, value);
    }

    /** Increment a counter. */
    public synchronized void incr(String name, long by) {
        counters.merge(name, by, Long::sum);
    }

    /** Mean episodic return (NaN when no episode finished). */
    public synchronized double getMeanEpisodicReturn() {
        return episodeCount == 0 ? Double.NaN : episodicReturnSum / episodeCount;
    }

    /** Standard deviation of the episodic return. */
    public synchronized double getStdEpisodicReturn() {
        if (episodeCount < 2) {
            return Double.NaN;
        }
        double mean = episodicReturnSum / episodeCount;
        double var = (episodicReturnSumSq - episodeCount * mean * mean) / (episodeCount - 1);
        return Math.sqrt(Math.max(var, 0.0));
    }

    public synchronized double getLastEpisodicReturn() { return lastEpisodicReturn; }
    public synchronized int getEpisodeCount() { return episodeCount; }
    public synchronized int getUpdateCount() { return updateCount; }
    public synchronized double getLastLoss() { return lastLoss; }
    public synchronized double getLastEntropy() { return lastEntropy; }
    public synchronized double getLastApproxKL() { return lastApproxKL; }
    public synchronized double getLastClipFraction() { return lastClipFraction; }
    public synchronized double getLastExplainedVariance() { return lastExplainedVariance; }
    public synchronized Map<String, Double> getValues() { return new LinkedHashMap<>(values); }
    public synchronized Map<String, Long> getCounters() { return new LinkedHashMap<>(counters); }

    /**
     * A flat snapshot of every metric — handy for printing and for
     * assertions in a benchmark harness.
     */
    public synchronized Map<String, Double> snapshot() {
        Map<String, Double> snap = new LinkedHashMap<>();
        snap.put("episodes", (double) episodeCount);
        snap.put("updates", (double) updateCount);
        snap.put("mean_episodic_return", getMeanEpisodicReturn());
        snap.put("std_episodic_return", getStdEpisodicReturn());
        snap.put("last_episodic_return", lastEpisodicReturn);
        snap.put("last_loss", lastLoss);
        snap.put("last_entropy", lastEntropy);
        snap.put("last_approx_kl", lastApproxKL);
        snap.put("last_clip_fraction", lastClipFraction);
        snap.put("last_explained_variance", lastExplainedVariance);
        snap.putAll(values);
        return snap;
    }

    /** One-line summary. */
    public synchronized String summary() {
        return String.format(
                "episodes=%d updates=%d return=%.3f±%.3f loss=%s entropy=%s kl=%s clip=%s ev=%s",
                episodeCount, updateCount,
                getMeanEpisodicReturn(), getStdEpisodicReturn(),
                fmt(lastLoss), fmt(lastEntropy), fmt(lastApproxKL),
                fmt(lastClipFraction), fmt(lastExplainedVariance));
    }

    private static String fmt(double v) {
        return Double.isNaN(v) ? "n/a" : String.format("%.4f", v);
    }
}
