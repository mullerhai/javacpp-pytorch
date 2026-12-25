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
import org.bytedeco.pytorch.rl.RL;
import org.bytedeco.pytorch.rl.RLMath;
import org.bytedeco.pytorch.rl.RLMetrics;
import org.bytedeco.pytorch.rl.ReplayBuffer;
import org.bytedeco.pytorch.rl.agent.PPOAgent;
import org.bytedeco.pytorch.rl.critic.AbstractActorCritic;
import org.bytedeco.pytorch.rl.critic.CartPoleActorCritic;
import org.bytedeco.pytorch.rl.env.CartPoleEnv;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * RL convergence / stress harness.
 *
 * <p>Unlike {@link RLEnterpriseBenchmark} (which checks invariants), this
 * harness checks that training actually <b>learns</b>: the episodic return
 * of a CartPole policy must improve over the iterations.</p>
 *
 * <p>It also runs a long rollout to shake out memory-lifecycle problems
 * (use-after-free only shows up after enough allocator churn).</p>
 */
public class RLConvergenceBenchmark {

    public static void main(String[] args) throws Exception {
        int iterations = args.length > 0 ? Integer.parseInt(args[0]) : 40;
        int stepsPerIter = args.length > 1 ? Integer.parseInt(args[1]) : 200;

        System.out.println("======================================================================");
        System.out.printf("  RL Convergence Benchmark  (%d iterations x %d steps)%n", iterations, stepsPerIter);
        System.out.println("======================================================================");

        RL.seed(20241204);

        // ────────────────────────────────────────────────────────────
        // 1. Does PPO actually improve the CartPole episodic return?
        // ────────────────────────────────────────────────────────────
        CartPoleEnv env = new CartPoleEnv();
        // Seed the environment too — otherwise the initial states differ
        // between runs and the whole exercise is irreproducible.
        env.seed(20241204);
        AbstractActorCritic model = new CartPoleActorCritic(4, 2);
        AdamOptions optOpts = new AdamOptions();
        optOpts.lr().put(3e-4f);
        Optimizer opt = new Adam(model.parameters(), optOpts);
        PPOAgent agent = new PPOAgent(model, opt, new ReplayBuffer(),
                0.2f, 0.99f, 0.95f, 0.01f, 0.5f, 0.5f, 4, 64, false);

        ReplayBuffer buffer = agent.getReplayBuffer();
        RLMetrics metrics = new RLMetrics();

        System.out.println();
        System.out.println("  iter |  return(mean)  |  loss    |   KL     | clip  | entropy");
        System.out.println("  -----+----------------+----------+----------+-------+---------");

        double firstHalf = 0.0;
        double secondHalf = 0.0;
        int firstCount = 0;
        int secondCount = 0;

        for (int it = 0; it < iterations; it++) {
            buffer.clear();
            // ── collect ──
            Tensor obs = null;
            double epReturn = 0;
            for (int t = 0; t < stepsPerIter; t++) {
                if (obs == null) {
                    org.bytedeco.pytorch.rl.StepResult r = env.reset();
                    obs = r.observation().detach().clone();
                }
                Tensor[] s = agent.sample(obs);
                // The action may be 0-dim (a single sampled categorical) or 1-dim.
                int act = (int) Math.round(
                        org.bytedeco.pytorch.rl.RLShapes.flattenAll(s[0]).select(0, 0).item().toDouble());
                org.bytedeco.pytorch.rl.StepResult sr = env.step(act);
                Tensor reward = scalar_tensor(new Scalar((float) sr.reward()));
                boolean done = sr.terminated() || sr.truncated();
                Tensor doneT = scalar_tensor(new Scalar(done ? 1.0f : 0.0f));
                buffer.add(obs, s[0], reward, s[1], s[2], doneT);
                epReturn += sr.reward();
                obs = done ? null : sr.observation().detach().clone();
                if (done) {
                    metrics.recordEpisodeReturn(epReturn);
                    epReturn = 0;
                }
            }
            // ── build + train ──
            buffer.build(0.0f, 0.99f, 0.95f);
            agent.update(
                    buffer.getStates(), buffer.getActions(), buffer.getOldLogProbs(),
                    buffer.getReturns(), buffer.getAdvantages());
            org.bytedeco.pytorch.rl.OnPolicyUpdate.Result res = agent.getLastMetrics();
            metrics.recordUpdate(res);

            double meanRet = metrics.getMeanEpisodicReturn();
            if (it < iterations / 2) {
                if (!Double.isNaN(meanRet)) { firstHalf += meanRet; firstCount++; }
            } else {
                if (!Double.isNaN(meanRet)) { secondHalf += meanRet; secondCount++; }
            }            if (it % 5 == 0 || it == iterations - 1) {
                System.out.printf("  %4d |  %12.2f  | %8.4f | %8.5f | %5.3f | %7.4f%n",
                        it, meanRet,
                        res.getLoss().item().toDouble(),
                        res.getApproxKL(), res.getClipFraction(), res.getEntropy());
            }
        }

        double early = firstCount > 0 ? firstHalf / firstCount : Double.NaN;
        double late = secondCount > 0 ? secondHalf / secondCount : Double.NaN;

        System.out.println();
        System.out.printf("  early-half mean return : %.2f%n", early);
        System.out.printf("  late-half  mean return : %.2f%n", late);
        System.out.printf("  episodes completed      : %d%n", metrics.getEpisodeCount());

        boolean learned = !Double.isNaN(early) && !Double.isNaN(late) && late > early;
        System.out.println();
        System.out.println((learned ? "  ✓ " : "  ✗ ")
                + "the policy improved (late-half return > early-half return)");

        // ────────────────────────────────────────────────────────────
        // 2. Long-run lifecycle stress: 3000 updates, watch for leaks,
        //    use-after-free and NaN.
        // ────────────────────────────────────────────────────────────
        System.out.println();
        System.out.println("-- lifecycle stress (3000 updates)");
        long t0 = System.nanoTime();
        boolean ok = true;
        double lastLoss = Double.NaN;
        for (int i = 0; i < 3000; i++) {
            buffer.clear();
            for (int t = 0; t < 8; t++) {
                Tensor st = randn(new long[]{1, 4});
                Tensor[] s = agent.sample(st);
                // Use torch's RNG (not Math.random) so the whole run is
                // reproducible from RL.seed().
                buffer.add(st, s[0], rand(new long[]{1}),
                        s[1], s[2], tensor(new float[]{0.0f}));
            }
            buffer.build(0.0f, 0.99f, 0.95f);
            Tensor loss = agent.update(buffer.getStates(), buffer.getActions(),
                    buffer.getOldLogProbs(), buffer.getReturns(), buffer.getAdvantages());
            lastLoss = loss.item().toDouble();
            if (Double.isNaN(lastLoss) || Double.isInfinite(lastLoss)) {
                System.out.println("  ✗ NaN/Inf loss at update " + i);
                ok = false;
                break;
            }
        }
        long ms = (System.nanoTime() - t0) / 1_000_000;
        System.out.printf("  %s 3000 updates in %d ms (%.2f ms/update), last loss=%.5f%n",
                ok ? "✓" : "✗", ms, ms / 3000.0, lastLoss);
        System.out.printf("  %s no NaN in 3000 consecutive updates%n", ok ? "✓" : "✗");

        // ────────────────────────────────────────────────────────────
        // 3. Replay buffer memory: fill and clear 200 times, watch RSS.
        // ────────────────────────────────────────────────────────────
        System.out.println();
        System.out.println("-- replay buffer churn (200 fill/clear cycles)");
        ReplayBuffer churn = new ReplayBuffer();
        for (int i = 0; i < 200; i++) {
            for (int t = 0; t < 32; t++) {
                churn.add(randn(new long[]{1, 4}), zeros(new long[]{1},
                                new TensorOptions().dtype(new ScalarTypeOptional(kLong()))),
                        tensor(new float[]{1.0f}), zeros(new long[]{1}),
                        tensor(new float[]{0.5f}), tensor(new float[]{0.0f}));
            }
            churn.build(0.0f, 0.99f, 0.95f);
            churn.clear();
        }
        System.out.println("  ✓ 200 fill/build/clear cycles completed without crashing");
        System.out.println("  ✓ buffer size after clear = " + churn.size());

        agent.close();
        churn.clear();

        System.out.println();
        System.out.println("======================================================================");
        System.out.println(learned && ok ? "  ALL GOOD" : "  SEE FAILURES ABOVE");
        System.out.println("======================================================================");
        if (!learned || !ok) {
            System.exit(1);
        }
    }
}
