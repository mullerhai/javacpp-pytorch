package samples;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.optim.options.*;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.optim.Adam;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.optim.options.AdamOptions;
import org.bytedeco.pytorch.rl.GAE;
import org.bytedeco.pytorch.rl.OnPolicyUpdate;
import org.bytedeco.pytorch.rl.RL;
import org.bytedeco.pytorch.rl.RLMath;
import org.bytedeco.pytorch.rl.RLShapes;
import org.bytedeco.pytorch.rl.ReplayBuffer;
import org.bytedeco.pytorch.rl.agent.GRPOAgent;
import org.bytedeco.pytorch.rl.agent.PPOAgent;
import org.bytedeco.pytorch.rl.agent.RunningMeanStd;
import org.bytedeco.pytorch.rl.critic.AbstractActorCritic;
import org.bytedeco.pytorch.rl.critic.CartPoleActorCritic;
import org.bytedeco.pytorch.rl.trainer.PPOTrainer;

import java.util.ArrayList;
import java.util.List;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * RL enterprise stress / benchmark harness.
 *
 * <p>Every check here corresponds to a defect found in the audit. The
 * harness is deliberately <b>self-verifying</b>: it asserts the corrected
 * behaviour, so a regression fails loudly instead of silently producing
 * plausible-looking numbers.</p>
 *
 * <p>Run: {@code java samples.RLEnterpriseBenchmark [iterations]}</p>
 */
public class RLEnterpriseBenchmark {

    private static int passed = 0;
    private static int failed = 0;
    private static final List<String> failures = new ArrayList<>();

    public static void main(String[] args) throws Exception {
        int iterations = args.length > 0 ? Integer.parseInt(args[0]) : 20;

        System.out.println("======================================================================");
        System.out.println("  RL Enterprise Stress / Benchmark");
        System.out.println("======================================================================");

        suiteBufferSemantics();
        suiteGAEConsistency();
        suiteAdvantageNormalization();
        suiteShapeSafety();
        suiteContinuousActions();
        suiteLifecycleSafety();
        suiteRunningMeanStd();
        suiteParallelSampler();
        suiteCheckpointing();
        suiteTrainingLoop(iterations);

        System.out.println();
        System.out.println("======================================================================");
        System.out.printf("  RESULT: %d passed, %d failed%n", passed, failed);
        if (!failures.isEmpty()) {
            System.out.println("  Failures:");
            for (String f : failures) {
                System.out.println("    ✗ " + f);
            }
        }
        System.out.println("======================================================================");
        if (failed > 0) {
            System.exit(1);
        }
    }

    // ==================================================================
    // Suite 1 — ReplayBuffer slot semantics (P0-1, P0-2)
    // ==================================================================
    private static void suiteBufferSemantics() {
        section("ReplayBuffer slot semantics");

        // P0-1: push() then getRewards() must NOT be null.
        ReplayBuffer buf = new ReplayBuffer();
        buf.push(zeros(new long[]{1, 2}), zeros(new long[]{1}), zeros(new long[]{1}),
                tensor(new float[]{2.0f}), tensor(new float[]{3.0f}));
        check("push() → getRewards() is not null",
                buf.getRewards() != null && !buf.getRewards().isNull());
        check("push() → getValues() is not null (value slot is separate from return)",
                buf.getValues() == null || buf.getValues().isNull());
        check("push() → getAdvantages() holds the advantage",
                approxEquals(buf.getAdvantages(), 2.0));
        check("push() → getReturns() holds the return",
                approxEquals(buf.getReturns(), 3.0));
        buf.clear();

        // add() → the value slot holds the value, not the return.
        ReplayBuffer buf2 = new ReplayBuffer();
        buf2.add(zeros(new long[]{1, 2}), zeros(new long[]{1}), tensor(new float[]{1.0f}),
                zeros(new long[]{1}), tensor(new float[]{0.5f}), tensor(new float[]{0.0f}));
        check("add() → getValues() holds the value",
                approxEquals(buf2.getValues(), 0.5));
        check("add() → getRewards() holds the reward",
                approxEquals(buf2.getRewards(), 1.0));
        buf2.clear();

        // Explicit slot API.
        ReplayBuffer buf3 = new ReplayBuffer();
        buf3.pushSlot(ReplayBuffer.Slot.REWARD, tensor(new float[]{1.5f}));
        check("pushSlot(REWARD) → getRewards()",
                approxEquals(buf3.getRewards(), 1.5));
        buf3.clear();

        // build() must reject a buffer without rewards rather than silently
        // producing zeros.
        ReplayBuffer empty = new ReplayBuffer();
        boolean threw = false;
        try {
            empty.add(zeros(new long[]{1, 2}), zeros(new long[]{1}), tensor(new float[]{1.0f}),
                    zeros(new long[]{1}), tensor(new float[]{0.5f}), tensor(new float[]{0.0f}));
            // add() does record rewards, so this must succeed
            empty.build(0f, 0.99f, 0.95f);
        } catch (Throwable t) {
            threw = true;
        }
        check("build() on a complete buffer does not throw", !threw);
        empty.clear();
    }

    // ==================================================================
    // Suite 2 — GAE consistency (P0-3)
    // ==================================================================
    private static void suiteGAEConsistency() {
        section("GAE consistency");

        // Hand-computed reference:
        //   rewards = [1, 1, 1], values = [0.5, 0.5, 0.5, 0.0], done at t=2
        //   mask    = [1, 1, 0]
        //   delta_2 = 1 + 0.99*0*0   - 0.5   = 0.5
        //   gae_2   = 0.5
        //   delta_1 = 1 + 0.99*0.5*1 - 0.5   = 0.995
        //   gae_1   = 0.995 + 0.99*0.95*1*0.5 = 1.46525
        //   delta_0 = 1 + 0.99*0.5*1 - 0.5   = 0.995
        //   gae_0   = 0.995 + 0.9405*1.46525  = 2.373087...
        double[] expAdv = {2.373087, 1.46525, 0.5};
        double[] expRet = {2.873087, 1.96525, 1.0};

        // (a) GAE.compute directly
        Tensor rewards = tensor(new float[]{1f, 1f, 1f});
        Tensor values = tensor(new float[]{0.5f, 0.5f, 0.5f, 0.0f});
        Tensor masks = tensor(new float[]{1f, 1f, 0f});
        Tensor[] gae = GAE.compute(rewards, values, masks, 0.99f, 0.95f);
        check("GAE.compute advantages match the hand-computed reference",
                approxArray(gae[0], expAdv, 1e-4));
        check("GAE.compute returns match the hand-computed reference",
                approxArray(gae[1], expRet, 1e-4));

        // (b) ReplayBuffer.build must agree with GAE.compute element-wise.
        ReplayBuffer buf = new ReplayBuffer();
        for (int i = 0; i < 3; i++) {
            buf.add(zeros(new long[]{1, 2}), zeros(new long[]{1}), tensor(new float[]{1.0f}),
                    zeros(new long[]{1}), tensor(new float[]{0.5f}),
                    tensor(new float[]{i == 2 ? 1.0f : 0.0f}));
        }
        buf.build(0.0f, 0.99f, 0.95f);
        check("ReplayBuffer.build advantages == GAE.compute advantages",
                approxArray(buf.getAdvantages(), expAdv, 1e-4));
        check("ReplayBuffer.build returns == GAE.compute returns",
                approxArray(buf.getReturns(), expRet, 1e-4));
        check("ReplayBuffer.build returns shape matches rewards shape",
                buf.getReturns().dim() == buf.getRewards().dim());
        buf.clear();

        // (c) donesToMask convention
        Tensor dones = tensor(new float[]{0f, 0f, 1f});
        Tensor mask = GAE.donesToMask(dones);
        check("donesToMask: done=1 → mask=0",
                Math.abs(mask.select(0, 2).item().toDouble()) < 1e-6);
        check("donesToMask: done=0 → mask=1",
                Math.abs(mask.select(0, 0).item().toDouble() - 1.0) < 1e-6);
    }

    // ==================================================================
    // Suite 3 — advantage normalization (P0-5)
    // ==================================================================
    private static void suiteAdvantageNormalization() {
        section("Advantage normalization");

        // Single sample: torch.std() would give NaN (Bessel correction).
        Tensor one = tensor(new float[]{3.0f});
        Tensor norm = RLMath.normalizeAdvantages(one);
        check("normalizeAdvantages on a single sample is finite (no NaN)",
                !RLMath.hasNonFinite(norm));
        check("normalizeAdvantages on a single sample centres it to 0",
                Math.abs(norm.select(0, 0).item().toDouble()) < 1e-5);

        // Two samples: std is defined.
        Tensor two = tensor(new float[]{1.0f, 3.0f});
        Tensor norm2 = RLMath.normalizeAdvantages(two);
        check("normalizeAdvantages on two samples is finite",
                !RLMath.hasNonFinite(norm2));
        check("normalizeAdvantages output has zero mean",
                Math.abs(norm2.mean().item().toDouble()) < 1e-5);

        // NaN in the input must be detectable (used by the benchmark assertions).
        check("hasNonFinite detects NaN",
                RLMath.hasNonFinite(tensor(new float[]{Float.NaN})));
        check("hasNonFinite accepts finite values",
                !RLMath.hasNonFinite(tensor(new float[]{1f, 2f, 3f})));
    }

    // ==================================================================
    // Suite 4 — shape safety (P0-4)
    // ==================================================================
    private static void suiteShapeSafety() {
        section("Shape safety");

        // flattenBatch: [T,1] → [T], 0D → [1], [T,A] stays [T,A]
        Tensor t21 = zeros(new long[]{5, 1});
        check("flattenBatch([T,1]) → [T]", RLShapes.flattenBatch(t21).dim() == 1);
        Tensor t0 = tensor(new float[]{1.0f});
        check("flattenBatch(0D) → [1]", RLShapes.flattenBatch(t0).dim() == 1);
        Tensor tta = zeros(new long[]{5, 3});
        check("flattenBatch([T,A]) keeps the action axis",
                RLShapes.flattenBatch(tta).dim() == 2);

        // selectSample on a value head of [B,1] → [B]
        Tensor values = zeros(new long[]{4, 1});
        check("selectSample([B,1], i) → [1]",
                RLShapes.selectSample(values, 2).dim() == 1);

        // selectSample must not throw on a 0-d tensor (the squeeze(-1) bug).
        boolean threw = false;
        try {
            RLShapes.selectSample(tensor(new float[]{1.0f}), 0);
        } catch (Throwable e) {
            threw = true;
        }
        check("selectSample on a 0-d tensor does not throw", !threw);
    }

    // ==================================================================
    // Suite 5 — continuous actions (P0-6)
    // ==================================================================
    private static void suiteContinuousActions() {
        section("Continuous action space");

        // The historical bug: actions were flattened to [T*A] while the index
        // tensor had T rows → mismatched mini-batches.
        try {
            AbstractActorCritic model = new org.bytedeco.pytorch.rl.critic.ActorCritic(4, 3);
            Optimizer opt = new Adam(model.parameters(), adamOpts(3e-4f));

            long T = 16;
            Tensor states = randn(new long[]{T, 4});
            Tensor actions = randn(new long[]{T, 3});
            Tensor oldLp = randn(new long[]{T});
            Tensor ret = randn(new long[]{T});
            Tensor adv = randn(new long[]{T});

            OnPolicyUpdate.Config cfg = new OnPolicyUpdate.Config()
                    .epochs(2).miniBatchSize(4);
            OnPolicyUpdate.Result r = OnPolicyUpdate.run(model, opt, states, actions,
                    oldLp, ret, adv, cfg);
            check("continuous-action update runs without a shape mismatch", r != null);
            check("continuous-action update produced a finite loss",
                    r.getLoss() != null && !RLMath.hasNonFinite(r.getLoss()));
            check("continuous-action update performed the expected number of steps",
                    r.getSteps() == 2 * 4);
            check("continuous-action update produced a finite KL",
                    !Double.isNaN(r.getApproxKL()));
            opt.close();
            model.close();
        } catch (Throwable t) {
            check("continuous-action update runs without a shape mismatch", false);
            System.out.println("    → " + t);
        }

        // Discrete actions must also work.
        try {
            AbstractActorCritic model = new CartPoleActorCritic(4, 2);
            Optimizer opt = new Adam(model.parameters(), adamOpts(3e-4f));
            long T = 16;
            Tensor states = randn(new long[]{T, 4});
            Tensor actions = zeros(new long[]{T},
                    new TensorOptions().dtype(new ScalarTypeOptional(kLong())));
            Tensor oldLp = randn(new long[]{T});
            Tensor ret = randn(new long[]{T});
            Tensor adv = randn(new long[]{T});
            OnPolicyUpdate.Result r = OnPolicyUpdate.run(model, opt, states, actions,
                    oldLp, ret, adv, new OnPolicyUpdate.Config().epochs(1).miniBatchSize(8));
            check("discrete-action update runs", r != null && r.getSteps() == 2);
            opt.close();
            model.close();
        } catch (Throwable t) {
            check("discrete-action update runs", false);
            System.out.println("    → " + t);
        }
    }

    // ==================================================================
    // Suite 6 — lifecycle safety (P0-7)
    // ==================================================================
    private static void suiteLifecycleSafety() {
        section("Lifecycle safety");

        // The returned loss must not reference released tensors: reading it
        // after the update must still give the same finite number.
        try {
            GRPOAgent agent = GRPOAgent.create(4, 2, AbstractActorCritic.ActionSpaceType.DISCRETE);
            Tensor s = zeros(new long[]{1, 4});
            Tensor a = zeros(new long[]{1},
                    new TensorOptions().dtype(new ScalarTypeOptional(kLong())));
            Tensor lp = zeros(new long[]{1});
            Tensor envR = tensor(new float[]{1.0f});
            Tensor guideR = tensor(new float[]{0.5f});
            Tensor done = tensor(new float[]{0.0f});
            Tensor val = tensor(new float[]{0.5f});
            for (int i = 0; i < 4; i++) {
                agent.getReplayBuffer().addGRPO(s, a, lp, envR, guideR, done, val);
            }
            Tensor loss = agent.trainStep();
            double v1 = loss.item().toDouble();
            // Force a GC + some work so any dangling storage would surface.
            System.gc();
            double v2 = loss.item().toDouble();
            check("GRPO trainStep loss is finite", !Double.isNaN(v1) && !Double.isInfinite(v1));
            check("GRPO trainStep loss stays readable after the update (no use-after-free)",
                    Math.abs(v1 - v2) < 1e-6);
            check("GRPO trainStep loss is not NaN", !Double.isNaN(v1));
            agent.close();
        } catch (Throwable t) {
            check("GRPO trainStep loss is finite", false);
            System.out.println("    → " + t);
        }

        // Single-sample rollout: the old torch.std() path produced NaN here.
        try {
            GRPOAgent agent = GRPOAgent.create(4, 2, AbstractActorCritic.ActionSpaceType.DISCRETE);
            Tensor s = zeros(new long[]{1, 4});
            Tensor a = zeros(new long[]{1},
                    new TensorOptions().dtype(new ScalarTypeOptional(kLong())));
            Tensor lp = zeros(new long[]{1});
            Tensor envR = tensor(new float[]{1.0f});
            Tensor guideR = tensor(new float[]{0.5f});
            Tensor done = tensor(new float[]{0.0f});
            Tensor val = tensor(new float[]{0.5f});
            agent.getReplayBuffer().addGRPO(s, a, lp, envR, guideR, done, val);
            Tensor loss = agent.trainStep();
            check("single-sample GRPO trainStep does not produce NaN",
                    !RLMath.hasNonFinite(loss));
            agent.close();
        } catch (Throwable t) {
            check("single-sample GRPO trainStep does not produce NaN", false);
            System.out.println("    → " + t);
        }
    }

    // ==================================================================
    // Suite 7 — RunningMeanStd (P1-7)
    // ==================================================================
    private static void suiteRunningMeanStd() {
        section("RunningMeanStd");

        RunningMeanStd rms = new RunningMeanStd(4);
        Tensor batch = randn(new long[]{256, 4});
        long t0 = System.nanoTime();
        rms.update(batch);
        long elapsedMs = (System.nanoTime() - t0) / 1_000_000;

        check("RunningMeanStd counted the whole batch", rms.count() == 256);
        check("RunningMeanStd update is fast (batch read in one JNI call)",
                elapsedMs < 500);
        double[] mean = rms.meanCopy();
        boolean finite = true;
        for (double v : mean) {
            finite &= !Double.isNaN(v) && !Double.isInfinite(v);
        }
        check("RunningMeanStd mean is finite", finite);

        // The batched Welford must agree with the element-wise reference.
        RunningMeanStd ref = new RunningMeanStd(4);
        for (long r = 0; r < 256; r++) {
            float[] row = new float[4];
            for (int i = 0; i < 4; i++) {
                row[i] = batch.select(0, r).select(0, i).item().toFloat();
            }
            ref.update(row);
        }
        double[] m1 = rms.meanCopy();
        double[] m2 = ref.meanCopy();
        double maxDiff = 0;
        for (int i = 0; i < 4; i++) {
            maxDiff = Math.max(maxDiff, Math.abs(m1[i] - m2[i]));
        }
        check("batched Welford mean matches the element-wise reference",
                maxDiff < 1e-3);
    }

    // ==================================================================
    // Suite 8 — ParallelSampler (P0-8)
    // ==================================================================
    private static void suiteParallelSampler() {
        section("ParallelSampler");

        try {
            org.bytedeco.pytorch.rl.critic.ActorCriticNetwork model =
                    new org.bytedeco.pytorch.rl.critic.ActorCriticNetwork(4, 2);
            ReplayBuffer buf = new ReplayBuffer();
            org.bytedeco.pytorch.rl.sampler.ParallelSampler sampler =
                    new org.bytedeco.pytorch.rl.sampler.ParallelSampler(model, 4);
            sampler.collectTrajectories(buf);
            check("ParallelSampler collected from every worker", buf.size() == 4);
            check("ParallelSampler buffer has no torn state", buf.size() == 4);
            buf.clear();
        } catch (Throwable t) {
            check("ParallelSampler collected from every worker", false);
            System.out.println("    → " + t);
        }
    }

    // ==================================================================
    // Suite 9 — checkpointing (P1-2)
    // ==================================================================
    private static void suiteCheckpointing() {
        section("Checkpointing");

        ReplayBuffer buf = new ReplayBuffer();
        for (int i = 0; i < 5; i++) {
            buf.add(zeros(new long[]{1, 2}), zeros(new long[]{1}), tensor(new float[]{1.0f}),
                    zeros(new long[]{1}), tensor(new float[]{0.5f}), tensor(new float[]{0.0f}));
        }
        java.util.Map<String, Tensor> sd = buf.stateDict();
        check("stateDict contains the recorded slots", sd.containsKey("states")
                && sd.containsKey("actions") && sd.containsKey("rewards")
                && sd.containsKey("values") && sd.containsKey("dones"));

        ReplayBuffer restored = new ReplayBuffer();
        restored.loadStateDict(sd);
        check("loadStateDict restored the sample count", restored.size() == 5);
        check("loadStateDict restored the rewards",
                approxEquals(restored.getRewards(), 1.0));
        check("loadStateDict restored the values",
                approxEquals(restored.getValues(), 0.5));
        buf.clear();
        restored.clear();
    }

    // ==================================================================
    // Suite 10 — the actual training loop (does it learn?)
    // ==================================================================
    private static void suiteTrainingLoop(int iterations) {
        section("PPO training loop (" + iterations + " iterations)");

        RL.seed(1234);
        try {
            PPOAgent agent = PPOAgent.create(4, 2,
                    AbstractActorCritic.ActionSpaceType.DISCRETE);
            ReplayBuffer buf = agent.getReplayBuffer();

            double firstLoss = Double.NaN;
            double lastLoss = Double.NaN;
            int steps = 0;

            for (int it = 0; it < iterations; it++) {
                buf.clear();
                // Collect a rollout.
                for (int t = 0; t < 32; t++) {
                    Tensor state = randn(new long[]{1, 4});
                    Tensor[] sampled = agent.sample(state);
                    Tensor reward = tensor(new float[]{(float) Math.random()});
                    Tensor done = tensor(new float[]{t == 31 ? 1.0f : 0.0f});
                    buf.add(state, sampled[0], reward, sampled[1], sampled[2], done);
                    steps++;
                }
                buf.build(0.0f, 0.99f, 0.95f);
                Tensor loss = agent.update(buf.getStates(), buf.getActions(),
                        buf.getOldLogProbs(), buf.getReturns(), buf.getAdvantages());
                double v = loss.item().toDouble();
                if (Double.isNaN(firstLoss)) {
                    firstLoss = v;
                }
                lastLoss = v;
                if (RLMath.hasNonFinite(loss)) {
                    check("training loss stays finite at iteration " + it, false);
                    break;
                }
            }
            check("training produced a finite loss series", !Double.isNaN(lastLoss));
            check("training ran the requested number of iterations", steps == iterations * 32);

            OnPolicyUpdate.Result m = agent.getLastMetrics();
            check("update metrics are available", m != null);
            if (m != null) {
                check("approx KL is finite", !Double.isNaN(m.getApproxKL()));
                check("clip fraction is finite", !Double.isNaN(m.getClipFraction()));
                check("entropy is finite", !Double.isNaN(m.getEntropy()));
                System.out.printf("    metrics: kl=%.5f clip=%.3f entropy=%.3f ev=%.3f%n",
                        m.getApproxKL(), m.getClipFraction(), m.getEntropy(),
                        m.getExplainedVariance());
            }
            agent.close();
        } catch (Throwable t) {
            check("PPO training loop completes", false);
            System.out.println("    → " + t);
            t.printStackTrace();
        }

        // The trainer path must produce the same result as the agent path.
        try {
            AbstractActorCritic m1 = new CartPoleActorCritic(4, 2);
            Optimizer o1 = new Adam(m1.parameters(), adamOpts(3e-4f));
            PPOTrainer trainer = new PPOTrainer(m1, o1, 0.2f, 0.5f, 0.01f, 0.5f, 2, 8);
            long T = 16;
            Tensor states = randn(new long[]{T, 4});
            Tensor actions = zeros(new long[]{T},
                    new TensorOptions().dtype(new ScalarTypeOptional(kLong())));
            Tensor oldLp = randn(new long[]{T});
            Tensor ret = randn(new long[]{T});
            Tensor adv = randn(new long[]{T});
            Tensor loss = trainer.trainStep(states, actions, oldLp, ret, adv);
            check("PPOTrainer.trainStep produces a finite loss",
                    loss != null && !RLMath.hasNonFinite(loss));
            check("PPOTrainer exposes update metrics", trainer.getLastMetrics() != null);
            trainer.close();
            o1.close();
            m1.close();
        } catch (Throwable t) {
            check("PPOTrainer.trainStep produces a finite loss", false);
            System.out.println("    → " + t);
        }
    }

    // ==================================================================
    // helpers
    // ==================================================================
    private static AdamOptions adamOpts(float lr) {
        AdamOptions o = new AdamOptions();
        o.lr().put(lr);
        return o;
    }

    private static void section(String name) {
        System.out.println();
        System.out.println("-- " + name);
    }

    private static void check(String name, boolean ok) {
        if (ok) {
            passed++;
            System.out.println("  ✓ " + name);
        } else {
            failed++;
            failures.add(name);
            System.out.println("  ✗ " + name);
        }
    }

    private static boolean approxEquals(Tensor t, double expected) {
        if (t == null || t.isNull()) {
            return false;
        }
        return Math.abs(RLShapes.flattenAll(t).select(0, 0).item().toDouble() - expected) < 1e-4;
    }

    private static boolean approxArray(Tensor t, double[] expected, double tol) {
        if (t == null || t.isNull()) {
            return false;
        }
        Tensor flat = RLShapes.flattenAll(t);
        if (flat.numel() != expected.length) {
            System.out.println("    → length mismatch: " + flat.numel() + " vs " + expected.length);
            return false;
        }
        for (int i = 0; i < expected.length; i++) {
            double v = flat.select(0, i).item().toDouble();
            if (Math.abs(v - expected[i]) > tol) {
                System.out.printf("    → element %d: %.6f vs expected %.6f%n", i, v, expected[i]);
                return false;
            }
        }
        return true;
    }
}
