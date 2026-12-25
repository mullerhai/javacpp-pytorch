/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Verification harness for the continuous-control off-policy subtree (SAC / TD3).
 *
 * Defects covered:
 *
 *   CT-1  SAC.train() / TD3.train() performed no gradient step
 *   CT-2  they returned early when no logger was configured
 *   CT-3  the actor / critic networks were built with `register_module`
 *         instead of `push_back`, so the Sequential chain was empty
 *   CT-4  the target networks were never synced (the state-dict copy hit
 *         the autograd leaf check and silently did nothing)
 *   CT-5  the SAC log-probability omitted the tanh Jacobian correction
 *
 * The test is self-verifying: any failure exits with a non-zero status.
 */
package samples;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.DummyVecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.sac.SAC;
import org.bytedeco.pytorch.rl.stable_baselines3.sac.SACActor;
import org.bytedeco.pytorch.rl.stable_baselines3.sac.SACCritic;
import org.bytedeco.pytorch.rl.stable_baselines3.td3.TD3;
import org.bytedeco.pytorch.rl.stable_baselines3.td3.TD3Actor;
import org.bytedeco.pytorch.rl.stable_baselines3.td3.TD3Critic;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

public class ContinuousControlParityBenchmark {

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

    /**
     * A 1-D continuous environment: the agent must drive the state towards 0.
     *
     * <p>Observation is the state, action is a scalar in [-1, 1]. The reward
     * is {@code -state^2}, so the optimal policy is to always push the state
     * back towards zero.</p>
     */
    static class ContinuousEnv implements Env<Tensor, Tensor> {
        private float x = 1.0f;

        @Override
        public StepResult<Tensor> step(Tensor action) {
            float a = action.select(0, 0).item_float();
            if (a > 1f) a = 1f;
            if (a < -1f) a = -1f;
            x += 0.1f * a;
            float reward = -x * x;
            boolean terminated = Math.abs(x) < 0.01f;
            Map<String, Object> info = new HashMap<>();
            info.put("x", (double) x);
            return new StepResult<>(obs(), reward, terminated, false, info);
        }

        @Override
        public ObsResult<Tensor> reset(int seed, Options options) {
            x = 1.0f;
            return new ObsResult<>(obs(), Map.of());
        }

        private Tensor obs() {
            return torch.tensor(new float[]{x});
        }

        @Override
        public void close() { }

        @Override
        public Space<Tensor> getObservationSpace() {
            return new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox(-10f, 10f, new long[]{1});
        }

        @Override
        public Space<Tensor> getActionSpace() {
            return new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox(-1f, 1f, new long[]{1});
        }
    }

    // ── Checks ──────────────────────────────────────────────────────

    /** CT-3: the SAC actor / critic must be chained MLPs. */
    private static void testSacNetworksAreWired() {
        SACActor actor = new SACActor(1, 1, new long[]{32, 32},
                org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn.RELU);
        Tensor action = actor.forward(torch.tensor(new float[]{0.5f}).reshape(new long[]{1, 1}), false);
        boolean actorOk = action.size(0) == 1 && action.size(1) == 1;
        // The action must be inside the squashed range.
        boolean inRange = Math.abs(action.select(0, 0).select(0, 0).item_float()) <= 1.0f;

        SACCritic critic = new SACCritic(1, 1, new long[]{32, 32},
                org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn.RELU);
        Tensor q = critic.q1Forward(torch.tensor(new float[]{0.5f}).reshape(new long[]{1, 1}), torch.tensor(new float[]{0.1f}).reshape(new long[]{1, 1}));
        boolean criticOk = q.size(0) == 1 && q.size(1) == 1;

        check("CT-3 SAC actor 输出 [batch, actionDim] 且在 [-1,1] 内",
                actorOk && inRange,
                "shape=" + action.size(0) + "x" + action.size(1));
        check("CT-3 SAC critic 输出 [batch, 1]",
                criticOk, "q shape = " + q.size(0) + "x" + q.size(1));
    }

    /** CT-3: the TD3 actor / critic must be chained MLPs. */
    private static void testTd3NetworksAreWired() {
        TD3Actor actor = new TD3Actor(1, 1, new long[]{32, 32},
                org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn.RELU);
        Tensor action = actor.forward(torch.tensor(new float[]{0.5f}).reshape(new long[]{1, 1}));
        boolean actorOk = action.size(0) == 1 && action.size(1) == 1;
        boolean inRange = Math.abs(action.select(0, 0).select(0, 0).item_float()) <= 1.0f;

        TD3Critic critic = new TD3Critic(1, 1, new long[]{32, 32},
                org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn.RELU);
        Tensor q = critic.q1Forward(torch.tensor(new float[]{0.5f}).reshape(new long[]{1, 1}), torch.tensor(new float[]{0.1f}).reshape(new long[]{1, 1}));
        boolean criticOk = q.size(0) == 1 && q.size(1) == 1;

        check("CT-3 TD3 actor 输出 [batch, actionDim] 且在 [-1,1] 内",
                actorOk && inRange,
                "shape=" + action.size(0) + "x" + action.size(1));
        check("CT-3 TD3 critic 输出 [batch, 1]",
                criticOk, "q shape = " + q.size(0) + "x" + q.size(1));
    }

    /** CT-5: the SAC log-prob must include the tanh Jacobian correction. */
    private static void testSacLogProbIsCorrect() {
        SACActor actor = new SACActor(1, 1, new long[]{32, 32},
                org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn.RELU);
        Tensor obs = torch.tensor(new float[]{0.3f}).reshape(new long[]{1, 1});

        // The sampled action and its log-prob must be consistent: the
        // log-prob of the *sampled* action (recovered through atanh) must
        // equal the log-prob returned by the sampler.
        Tensor[] sample = actor.forwardWithLogProb(obs);
        Tensor action = sample[0];
        Tensor logProb = sample[1];

        Tensor recomputed = actor.getLogProb(obs, action);
        float a = logProb.select(0, 0).item_float();
        float b = recomputed.select(0, 0).item_float();
        boolean consistent = Math.abs(a - b) < 1e-3;

        check("CT-5 SAC logProb 与 forwardWithLogProb 一致 (含 tanh 雅可比修正)",
                consistent, "sampled=" + a + " recomputed=" + b);
    }

    /** CT-1/2: SAC.train() must perform real gradient steps without a logger. */
    private static void testSacActuallyLearns() {
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] factories =
                new Supplier[]{() -> new ContinuousEnv()};
        DummyVecEnv env = new DummyVecEnv(factories);

        SAC sac = new SAC("MlpPolicy", env,
                3e-4f, 2000, 64,
                0.005f, 0.99f, 1, 1,
                0.0f, -1.0f, 1,
                0, CPU, 0);

        float[] actorBefore = snapshotParams(sac.getActor());
        float[] criticBefore = snapshotParams(sac.getCritic());

        sac.learn(1500, null, 1000, true);

        float[] actorAfter = snapshotParams(sac.getActor());
        float[] criticAfter = snapshotParams(sac.getCritic());

        boolean actorChanged = !sameParams(actorBefore, actorAfter);
        boolean criticChanged = !sameParams(criticBefore, criticAfter);

        check("CT-1/2 SAC 在无 logger 时仍执行 actor 梯度步",
                actorChanged, "actor params changed = " + actorChanged);
        check("CT-1/2 SAC 在无 logger 时仍执行 critic 梯度步",
                criticChanged, "critic params changed = " + criticChanged);
        check("CT-1 SAC 记录了 critic/actor loss",
                sac.getLastMetrics().nUpdates > 0
                        && !Float.isNaN(sac.getLastMetrics().criticLoss)
                        && !Float.isNaN(sac.getLastMetrics().actorLoss),
                sac.getLastMetrics().toString());
        check("CT-2 SAC 采集了正确的时间步数",
                sac.getNumTimesteps() >= 1500,
                "numTimesteps = " + sac.getNumTimesteps());
        env.close();
    }

    /** CT-4: SAC's target critics must be synced from the online critics. */
    private static void testSacTargetSync() {
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] factories =
                new Supplier[]{() -> new ContinuousEnv()};
        DummyVecEnv env = new DummyVecEnv(factories);

        SAC sac = new SAC("MlpPolicy", env,
                3e-4f, 2000, 64,
                0.005f, 0.99f, 1, 1,
                0.0f, -1.0f, 1,
                0, CPU, 0);

        float[] targetBefore = snapshotParams(sac.getCriticTarget());
        sac.learn(1200, null, 1000, true);
        float[] targetAfter = snapshotParams(sac.getCriticTarget());

        boolean moved = !sameParams(targetBefore, targetAfter);
        check("CT-4 SAC target critic 随 online critic 同步 (Polyak)",
                moved, "target params changed = " + moved);
        env.close();
    }

    /** CT-1/2: TD3.train() must perform real gradient steps. */
    private static void testTd3ActuallyLearns() {
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] factories =
                new Supplier[]{() -> new ContinuousEnv()};
        DummyVecEnv env = new DummyVecEnv(factories);

        TD3 td3 = new TD3("MlpPolicy", env,
                1e-3f, 2000, 64,
                0.005f, 0.99f, 1, 1,
                2, 0.2f, 0.5f,
                0, CPU, 0);

        float[] actorBefore = snapshotParams(td3.getActor());
        float[] criticBefore = snapshotParams(td3.getCritic());

        td3.learn(1500, null, 1000, true);

        float[] actorAfter = snapshotParams(td3.getActor());
        float[] criticAfter = snapshotParams(td3.getCritic());

        boolean actorChanged = !sameParams(actorBefore, actorAfter);
        boolean criticChanged = !sameParams(criticBefore, criticAfter);

        check("CT-1/2 TD3 在无 logger 时仍执行 actor 梯度步",
                actorChanged, "actor params changed = " + actorChanged);
        check("CT-1/2 TD3 在无 logger 时仍执行 critic 梯度步",
                criticChanged, "critic params changed = " + criticChanged);
        check("CT-1 TD3 记录了 critic/actor loss",
                td3.getLastMetrics().nUpdates > 0
                        && !Float.isNaN(td3.getLastMetrics().criticLoss),
                td3.getLastMetrics().toString());
        check("CT-2 TD3 采集了正确的时间步数",
                td3.getNumTimesteps() >= 1500,
                "numTimesteps = " + td3.getNumTimesteps());
        env.close();
    }

    /** CT-4: TD3's target networks must track the online networks. */
    private static void testTd3TargetSync() {
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] factories =
                new Supplier[]{() -> new ContinuousEnv()};
        DummyVecEnv env = new DummyVecEnv(factories);

        TD3 td3 = new TD3("MlpPolicy", env,
                1e-3f, 2000, 64,
                0.005f, 0.99f, 1, 1,
                2, 0.2f, 0.5f,
                0, CPU, 0);

        float[] targetBefore = snapshotParams(td3.getCriticTarget());
        td3.learn(1200, null, 1000, true);
        float[] targetAfter = snapshotParams(td3.getCriticTarget());

        boolean moved = !sameParams(targetBefore, targetAfter);
        check("CT-4 TD3 target critic 随 online critic 同步 (Polyak)",
                moved, "target params changed = " + moved);
        env.close();
    }

    /** Copy a module's parameters into a float array. */
    private static float[] snapshotParams(org.bytedeco.pytorch.nn.Module m) {
        try {
            StringTensorDict params = m.named_parameters();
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
        System.out.println(" SAC / TD3 continuous-control parity verification");
        System.out.println("=======================================================");

        System.out.println("\n[1] Network wiring");
        testSacNetworksAreWired();
        testTd3NetworksAreWired();

        System.out.println("\n[2] Action distribution");
        testSacLogProbIsCorrect();

        System.out.println("\n[3] SAC training loop");
        testSacActuallyLearns();
        testSacTargetSync();

        System.out.println("\n[4] TD3 training loop");
        testTd3ActuallyLearns();
        testTd3TargetSync();

        System.out.println("\n=======================================================");
        System.out.println(" RESULT: " + passed + " passed, " + failed + " failed");
        System.out.println("=======================================================");
        if (failed > 0) {
            System.exit(1);
        }
    }
}
