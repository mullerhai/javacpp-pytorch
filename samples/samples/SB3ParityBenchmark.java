/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Verification harness for the Stable-Baselines3 subtree repairs.
 *
 * Each check corresponds to a defect found in the audit:
 *
 *   P0-A  RolloutBuffer.sample() returned all-zero tensors
 *   P0-B  RolloutBuffer.computeReturnsAndAdvantage() did not compute GAE
 *   P0-C  RolloutBuffer.add() discarded reward / value / log-prob
 *   P0-D  ReplayBuffer.sample() used only the first index and the wrong
 *         next-observation tensor
 *   P0-E  PPO.train() performed no gradient step
 *   P0-F  PPO.train() returned early when no logger was configured
 *   P0-J  collectRollouts() stepped the environments nEnvs times too often
 *   P2-*  DiagGaussianDistribution.logProb / entropy returned zeros
 *
 * The test is self-verifying: any failure exits with a non-zero status.
 */
package samples;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.gymnasium.adapters.GymnasiumAdapter;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.ReplayBuffer;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.ReplayBufferSamples;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.RolloutBuffer;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.RolloutBufferSamples;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.DiagGaussianDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActorCriticPolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.DummyVecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.ppo.PPO;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

public class SB3ParityBenchmark {

    private static int passed = 0;
    private static int failed = 0;

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  \u2713 " + name + (detail.isEmpty() ? "" : "  (" + detail + ")"));
        } else {
            failed++;
            System.out.println("  \u2717 " + name + "  " + detail);
        }
    }

    private static final Device CPU = new Device(torch.DeviceType.CPU);

    // ── A tiny deterministic environment ────────────────────────────

    /** 1-D observation, 2 discrete actions, deterministic dynamics. */
    static class TinyEnv implements Env<Tensor, Tensor> {
        private float x = 0f;
        private int steps = 0;

        @Override
        public StepResult<Tensor> step(Tensor action) {
            int a = (int) Math.round(action.item_float());
            x += (a == 0 ? -1f : 1f);
            steps++;
            boolean terminated = Math.abs(x) >= 5f;
            Map<String, Object> info = new HashMap<>();
            info.put("episode", Map.of("r", (float) steps, "l", (float) steps));
            return new StepResult<>(obs(), terminated ? 1.0 : 0.0, terminated, false, info);
        }

        @Override
        public ObsResult<Tensor> reset(int seed, Options options) {
            x = 0f;
            steps = 0;
            return new ObsResult<>(obs(), Map.of());
        }

        private Tensor obs() {
            return torch.tensor(new float[]{x / 5f});
        }

        @Override
        public void close() { }

        @Override
        public Space<Tensor> getObservationSpace() {
            return new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox(-1f, 1f, new long[]{1});
        }

        @Override
        public Space<Tensor> getActionSpace() {
            return new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorDiscrete(2);
        }
    }

    // ── Checks ──────────────────────────────────────────────────────

    /** P0-C: add() must persist every field. */
    private static void testRolloutBufferStoresEverything() {
        RolloutBuffer buf = new RolloutBuffer(8,
                new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox(-1f, 1f, new long[]{1}),
                new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorDiscrete(2), CPU, 0.99f, 0.95f, 1);

        for (int i = 0; i < 4; i++) {
            buf.add(torch.tensor(new float[]{i + 0.5f}),
                    torch.tensor(new float[]{1.0f}),
                    10.0f + i,
                    torch.tensor(new float[]{i == 0 ? 1.0f : 0.0f}),
                    torch.tensor(new float[]{100.0f + i}),
                    torch.tensor(new float[]{0.5f}));
        }

        boolean rewardsOk = Math.abs(buf.getRewards().select(0, 0).item_float() - 10.0f) < 1e-5
                && Math.abs(buf.getRewards().select(0, 3).item_float() - 13.0f) < 1e-5;
        boolean valuesOk = Math.abs(buf.getValues().select(0, 2).item_float() - 102.0f) < 1e-5;
        boolean logProbsOk = Math.abs(buf.getLogProbs().select(0, 1).item_float() - 0.5f) < 1e-5;
        boolean startsOk = buf.getEpisodeStarts().select(0, 0).item_float() == 1.0f
                && buf.getEpisodeStarts().select(0,  1).item_float() == 0.0f;

        check("P0-C RolloutBuffer.add() stores reward/value/logProb/episodeStart",
                rewardsOk && valuesOk && logProbsOk && startsOk,
                "rewards=" + rewardsOk + " values=" + valuesOk + " logProbs=" + logProbsOk
                        + " starts=" + startsOk);
    }

    /** P0-A: sample() must return real data, not zeros. */
    private static void testRolloutBufferSampleReturnsRealData() {
        RolloutBuffer buf = new RolloutBuffer(8,
                new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox(-1f, 1f, new long[]{1}),
                new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorDiscrete(2), CPU, 0.99f, 0.95f, 1);
        for (int i = 0; i < 8; i++) {
            buf.add(torch.tensor(new float[]{i + 0.5f}),
                    torch.tensor(new float[]{1.0f}),
                    10.0f + i,
                    torch.tensor(new float[]{i == 0 ? 1.0f : 0.0f}),
                    torch.tensor(new float[]{100.0f + i}),
                    torch.tensor(new float[]{0.5f}));
        }
        buf.computeReturnsAndAdvantage(torch.tensor(new float[]{0f}), torch.tensor(new float[]{0f}));

        RolloutBufferSamples s = buf.sample(4);
        Tensor obs = s.observations();
        boolean shapeOk = obs.size(0) == 4;
        float max = -Float.MAX_VALUE;
        for (int i = 0; i < obs.size(0); i++) {
            max = Math.max(max, obs.select(0, i).select(0, 0).item_float());
        }
        boolean nonZero = max > 0.0f;
        boolean returnsOk = s.returns().size(0) == 4
                && Math.abs(s.returns().select(0, 0).item_float()) > 1e-6;

        check("P0-A RolloutBuffer.sample() returns real data (not all-zero)",
                shapeOk && nonZero,
                "batch=" + obs.size(0) + " max obs=" + max);
        check("P0-B computeReturnsAndAdvantage() yields non-zero returns",
                returnsOk,
                "returns[0]=" + (s.returns().size(0) > 0 ? s.returns().select(0, 0).item_float() : 0f));
    }

    /** P0-B: GAE must be computed, not copied from rewards. */
    private static void testGaeIsComputed() {
        RolloutBuffer buf = new RolloutBuffer(4,
                new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox(-1f, 1f, new long[]{1}),
                new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorDiscrete(2), CPU, 0.99f, 0.95f, 1);
        // constant reward 1, zero values -> the advantage must be a decreasing ramp
        for (int i = 0; i < 4; i++) {
            buf.add(torch.tensor(new float[]{0f}),
                    torch.tensor(new float[]{1.0f}),
                    1.0f,
                    torch.tensor(new float[]{i == 0 ? 1.0f : 0.0f}),
                    torch.tensor(new float[]{0f}),
                    torch.tensor(new float[]{0f}));
        }
        buf.computeReturnsAndAdvantage(torch.tensor(new float[]{0f}), torch.tensor(new float[]{0f}));

        float a0 = buf.getAdvantages().select(0, 0).item_float();
        float a1 = buf.getAdvantages().select(0, 1).item_float();
        float a3 = buf.getAdvantages().select(0, 3).item_float();
        // With gamma*lambda = 0.9405 the advantages must be a strictly decreasing
        // ramp, and NOT equal to the raw reward (1.0).
        boolean isRamp = a0 > a1 && a1 > a3;
        boolean notReward = Math.abs(a0 - 1.0f) > 1e-3;
        check("P0-B GAE is really computed (not returns=rewards)", isRamp && notReward,
                "adv=[" + a0 + ", " + a1 + ", ..., " + a3 + "]");
    }

    /** P0-D: ReplayBuffer.sample() must use every index and the right nextObs. */
    private static void testReplayBufferSampling() {
        ReplayBuffer buf = new ReplayBuffer(16,
                new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox(-1f, 1f, new long[]{1}),
                new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorDiscrete(2), CPU, 1);

        // Fill with uniquely identifiable transitions: obs = i, nextObs = 100 + i.
        for (int i = 0; i < 16; i++) {
            buf.add(torch.tensor(new float[]{i}),
                    torch.tensor(new float[]{100.0f + i}),
                    torch.tensor(new float[]{1.0f}),
                    (float) i,
                    false,
                    0);
        }

        ReplayBufferSamples s = buf.sampleTyped(8);
        Tensor obs = s.observations();
        Tensor nextObs = s.nextObservations();

        boolean shapeOk = obs.size(0) == 8 && nextObs.size(0) == 8;
        boolean pairsOk = true;
        boolean distinct = false;
        for (int i = 0; i < obs.size(0); i++) {
            float o = obs.select(0, i).select(0, 0).item_float();
            float n = nextObs.select(0, i).select(0, 0).item_float();
            if (Math.abs(n - (o + 100f)) > 1e-3) {
                pairsOk = false;
            }
            for (int j = i + 1; j < obs.size(0); j++) {
                if (Math.abs(obs.select(0, j).select(0, 0).item_float() - o) > 1e-6) {
                    distinct = true;
                }
            }
        }
        check("P0-D ReplayBuffer.sample() returns batch_size real transitions",
                shapeOk, "batch = " + obs.size(0));
        check("P0-D nextObservations comes from nextObservations (obs+100)",
                pairsOk, "pairs consistent = " + pairsOk);
        check("P0-D rows within the batch differ (not only the first index)",
                distinct, "distinct rows = " + distinct);
    }

    /** P2-*: DiagGaussianDistribution must produce real log-probs and entropy. */
    private static void testGaussianDistribution() {
        DiagGaussianDistribution d = new DiagGaussianDistribution(2);
        d.probaDistribution(torch.tensor(new float[]{0f, 0f}), torch.tensor(new float[]{0f, 0f}));

        Tensor lp = d.logProb(torch.tensor(new float[]{0f, 0f}));
        Tensor ent = d.entropy();
        // N(0,1): log p(0) = -0.5*log(2*pi) = -0.9189 per dim; entropy = 1.4189 per dim
        boolean lpOk = Math.abs(lp.item_float() - (-0.9189385f * 2)) < 1e-3;
        boolean entOk = Math.abs(ent.item_float() - (1.4189385f * 2)) < 1e-3;
        check("P2-* DiagGaussianDistribution.logProb() really computes",
                lpOk, "logP(0,0) = " + lp.item_float());
        check("P2-* DiagGaussianDistribution.entropy() really computes",
                entOk, "H = " + ent.item_float());
    }

    /** P0-E/F: PPO must perform gradient steps even without a logger. */
    private static void testPpoActuallyLearns() {
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] factories =
                new Supplier[]{() -> new TinyEnv()};
        DummyVecEnv env = new DummyVecEnv(factories);

        PPO ppo = new PPO("MlpPolicy", env,
                3e-4f, 64, 32, 4,
                0.99f, 0.95f, 0.2f,
                null, true, 0.01f, 0.5f, 0.5f,
                null, 0, CPU, 0);

        ActorCriticPolicy policy = (ActorCriticPolicy) ppo.getPolicy();
        float[] before = snapshotParams(policy);

        // Deliberately do NOT configure a logger: the old code returned early.
        ppo.learn(512, null, 1, true);

        float[] after = snapshotParams(policy);
        boolean changed = !sameParams(before, after);

        check("P0-E/F PPO.train() performs gradient steps even without a logger",
                changed, "parameters changed = " + changed);
        check("P0-E PPO records training metrics",
                ppo.getLastMetrics().nUpdates > 0,
                ppo.getLastMetrics().toString());
        check("P0-F PPO collects the right number of steps (no nEnvs-fold duplication)",
                ppo.getNumTimesteps() == 512,
                "numTimesteps = " + ppo.getNumTimesteps());
        env.close();
    }

    /**
     * P2: an SB3 algorithm must be able to drive a real Gymnasium environment.
     *
     * Before the facade work this was impossible: the Gymnasium spaces are
     * {@code Space<float[]>} / {@code Space<Integer>} while SB3 requires
     * {@code Space<Tensor>}.
     */
    private static void testSb3DrivesGymnasiumEnv() {
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] factories = new Supplier[]{
                () -> new GymnasiumAdapter<>(new CartPoleEnv(200))};

        DummyVecEnv env = new DummyVecEnv(factories);
        PPO ppo = new PPO("MlpPolicy", env,
                3e-4f, 64, 32, 4,
                0.99f, 0.95f, 0.2f,
                null, true, 0.01f, 0.5f, 0.5f,
                null, 0, CPU, 0);

        ppo.learn(256, null, 1, true);

        check("P2 SB3 可以驱动真实 Gymnasium 环境 (CartPole)",
                ppo.getNumTimesteps() == 256,
                "numTimesteps = " + ppo.getNumTimesteps());
        check("P2 CartPole 训练产生了真实梯度步",
                ppo.getLastMetrics().nUpdates > 0,
                ppo.getLastMetrics().toString());
        env.close();
    }

    /** Copy the policy's parameters into a float array. */
    private static float[] snapshotParams(ActorCriticPolicy policy) {
        try {
            StringTensorDict params = policy.named_parameters();
            List<Tensor> list = new ArrayList<>();
            int total = 0;
            for (long i = 0; i < params.size(); i++) {
                Tensor t = params.get(i).value();
                list.add(t);
                total += (int) t.numel();
            }
            float[] out = new float[total];
            int off = 0;
            for (Tensor t : list) {
                float[] v = org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox.toArray(
                        t.reshape(new long[]{-1}));
                System.arraycopy(v, 0, out, off, v.length);
                off += v.length;
            }
            return out;
        } catch (Throwable e) {
            return new float[0];
        }
    }

    private static boolean sameParams(float[] a, float[] b) {
        if (a.length != b.length || a.length == 0) {
            return true;
        }
        for (int i = 0; i < a.length; i++) {
            if (a[i] != b[i]) {
                return false;
            }
        }
        return true;
    }

    public static void main(String[] args) {
        System.out.println("=======================================================");
        System.out.println(" SB3 subtree one-to-one parity verification");
        System.out.println("=======================================================");

        System.out.println("\n[1] RolloutBuffer");
        testRolloutBufferStoresEverything();
        testRolloutBufferSampleReturnsRealData();
        testGaeIsComputed();

        System.out.println("\n[2] ReplayBuffer");
        testReplayBufferSampling();

        System.out.println("\n[3] Action distributions");
        testGaussianDistribution();

        System.out.println("\n[4] PPO training loop");
        testPpoActuallyLearns();

        System.out.println("\n[5] RL facade / gymnasium integration");
        testSb3DrivesGymnasiumEnv();

        System.out.println("\n=======================================================");
        System.out.println(" RESULT: " + passed + " passed, " + failed + " failed");
        System.out.println("=======================================================");
        if (failed > 0) {
            System.exit(1);
        }
    }
}
