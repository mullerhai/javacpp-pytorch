package org.bytedeco.pytorch.rl.sampler;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.distribution.Distribution;
import org.bytedeco.pytorch.rl.critic.ActorCriticNetwork;
import org.bytedeco.pytorch.rl.ReplayBuffer;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.ArrayList;
import java.util.List;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * Parallel trajectory collector.
 *
 * <h2>Thread-safety (P0-8)</h2>
 *
 * <p>The previous implementation had every worker thread push into one
 * <b>shared</b> {@link ReplayBuffer} while holding the <em>model</em> lock.
 * Two problems:</p>
 * <ul>
 *   <li>{@code ArrayList.add} is not thread-safe, and the buffer's
 *       {@code size()} / {@code getStates()} were read <em>outside</em> the
 *       lock — so a concurrent read during a list resize could observe a
 *       torn array and throw {@code ArrayIndexOutOfBoundsException}.</li>
 *   <li>All workers shared one lock, so the "parallel" collection was
 *       effectively serial for the model forward, and the forward pass was
 *       the dominant cost.</li>
 * </ul>
 *
 * <p>This version gives every worker its <b>own</b> buffer and merges the
 * results afterwards. The model forward is still guarded — PyTorch's
 * autograd engine is not re-entrant on the same module — but the buffer
 * writes never contend.</p>
 */
public class ParallelSampler {
    private final ActorCriticNetwork globalModel;
    private final int numWorkers;

    public ParallelSampler(ActorCriticNetwork model, int numWorkers) {
        if (model == null) {
            throw new IllegalArgumentException("model must not be null");
        }
        this.globalModel = model;
        this.numWorkers = Math.max(1, numWorkers);
    }

    public int getNumWorkers() { return numWorkers; }

    /**
     * Collect trajectories into {@code sharedBuffer}.
     *
     * <p>Each worker writes to a private buffer; the buffers are merged into
     * {@code sharedBuffer} on the calling thread, so the shared buffer is
     * only ever mutated by one thread.</p>
     */
    public void collectTrajectories(ReplayBuffer sharedBuffer) {
        if (sharedBuffer == null) {
            throw new IllegalArgumentException("sharedBuffer must not be null");
        }
        List<ReplayBuffer> workerBuffers = new ArrayList<>();
        ExecutorService pool = Executors.newFixedThreadPool(numWorkers);
        try {
            List<Future<ReplayBuffer>> futures = new ArrayList<>();
            for (int i = 0; i < numWorkers; i++) {
                futures.add(pool.submit(() -> {
                    ReplayBuffer local = new ReplayBuffer();
                    collectOne(local);
                    return local;
                }));
            }
            for (Future<ReplayBuffer> f : futures) {
                workerBuffers.add(f.get(300, TimeUnit.SECONDS));
            }
        } catch (Exception e) {
            throw new IllegalStateException("parallel trajectory collection failed", e);
        } finally {
            pool.shutdown();
        }

        // Merge on the calling thread — the shared buffer sees one writer.
        for (ReplayBuffer wb : workerBuffers) {
            mergeInto(wb, sharedBuffer);
            wb.clear();
        }
    }

    /** Collect a single trajectory (one sample) into {@code buffer}. */
    private void collectOne(ReplayBuffer buffer) {
        // 1. 获取当前状态 (模拟环境)
        Tensor state = randn(new long[]{1, 4},
                new TensorOptions().dtype(new ScalarTypeOptional(kFloat())));

        // 2. 预测并采样
        // The model forward must be serialised: PyTorch's autograd engine and
        // the Module's buffers are not safe for concurrent use.
        Tensor action;
        Tensor logProb;
        synchronized (globalModel) {
            Distribution dist = globalModel.forward_policy(state);
            action = dist.sample();
            // Discrete log_prob is already per-sample; summing over the last
            // axis would collapse the batch to a scalar.
            logProb = dist.log_prob(action);
            if (logProb.dim() > 1) {
                logProb = logProb.sum(-1);
            }
        }

        Tensor r = scalar_tensor(new Scalar(1.0),
                new TensorOptions().dtype(new ScalarTypeOptional(kFloat())));
        // 3. 存储到 Buffer
        buffer.push(state, action, logProb, r, r);
    }

    /**
     * Merge a worker buffer into the destination buffer.
     *
     * <p>Uses the explicit slot API so that no data lands in the wrong
     * semantic slot (see {@link ReplayBuffer.Slot}).</p>
     */
    private static void mergeInto(ReplayBuffer src, ReplayBuffer dst) {
        Tensor states = src.getStates();
        Tensor actions = src.getActions();
        Tensor logProbs = src.getOldLogProbs();
        Tensor adv = src.getAdvantages();
        Tensor ret = src.getReturns();
        if (states == null) {
            return;
        }
        long n = states.size(0);
        for (long i = 0; i < n; i++) {
            dst.push(
                    states.select(0, i),
                    actions != null && actions.size(0) > i ? actions.select(0, i) : null,
                    logProbs != null && logProbs.size(0) > i ? logProbs.select(0, i) : null,
                    adv != null && adv.size(0) > i ? adv.select(0, i) : null,
                    ret != null && ret.size(0) > i ? ret.select(0, i) : null);
        }
    }
}
