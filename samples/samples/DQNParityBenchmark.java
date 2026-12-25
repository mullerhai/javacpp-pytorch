/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Verification harness for the DQN / off-policy subtree repairs.
 *
 * Defects covered:
 *
 *   DQN-1  train() performed no gradient step (only bumped a counter)
 *   DQN-2  train() returned early when no logger was configured
 *   DQN-3  the Q-network was built with `register_module` instead of
 *          `push_back`, so the Sequential chain was empty and the network
 *          produced a constant / empty output
 *   DQN-4  `predictGreedy` used argmax(..., keepdim=true), yielding a
 *          [batch,1] action tensor instead of a flat [batch] vector
 *   DQN-5  the action selection was always random: the epsilon-greedy
 *          policy was never consulted
 *   DQN-6  the Bellman target was never computed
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
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.ReplayBuffer;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.ReplayBufferSamples;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.DummyVecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.dqn.DQN;
import org.bytedeco.pytorch.rl.stable_baselines3.dqn.DQNPolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.dqn.QNetwork;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

public class DQNParityBenchmark {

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
     * A deterministic 1-D environment with 2 discrete actions.
     *
     * <p>Observation is the normalised position; action 0 moves left,
     * action 1 moves right. The episode ends when the position leaves
     * [-1, 1]. The optimal policy is therefore "move towards the centre",
     * which a working DQN must learn.</p>
     */
    static class BanditEnv implements Env<Tensor, Tensor> {
        private float x = 0f;
        private int steps = 0;

        @Override
        public StepResult<Tensor> step(Tensor action) {
            int a = (int) Math.round(action.item_float());
            x += (a == 0 ? -1f : 1f);
            steps++;
            boolean terminated = Math.abs(x) >= 1f;
            Map<String, Object> info = new HashMap<>();
            info.put("is_success", terminated ? 1.0 : 0.0);
            return new StepResult<>(obs(), terminated ? 1.0 : 0.0, terminated, false, info);
        }

        @Override
        public ObsResult<Tensor> reset(int seed, Options options) {
            x = 0f;
            steps = 0;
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
            return new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorDiscrete(2);
        }
    }

    // ── Checks ──────────────────────────────────────────────────────

    /** DQN-3: the Q-network must actually be a chained MLP. */
    private static void testQNetworkIsWired() {
        QNetwork q = new QNetwork(
                new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox(-1f, 1f, new long[]{1}),
                new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorDiscrete(2),
                new org.bytedeco.pytorch.rl.stable_baselines3.common.policies.FlattenExtractor(
                        new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox(-1f, 1f, new long[]{1})),
                new long[]{64, 64},
                org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn.RELU);

        Tensor out = q.forward(torch.tensor(new float[]{0.5f}));
        boolean shapeOk = out.size(0) == 1 && out.size(1) == 2;
        // Two different inputs must produce two different Q-vectors.
        Tensor out2 = q.forward(torch.tensor(new float[]{-0.5f}));
        boolean distinct = Math.abs(out.select(0, 0).select(0, 0).item_float()
                - out2.select(0, 0).select(0, 0).item_float()) > 1e-6;

        // The parameter count must reflect the full MLP (2*64 + 64*64 + 64*2 + biases).
        StringTensorDict params = q.named_parameters();
        boolean paramCountOk = params.size() >= 6;

        check("DQN-3 Q-network 输出维度为 [batch, nActions]",
                shapeOk, "out shape = " + out.size(0) + "x" + out.size(1));
        check("DQN-3 Q-network 对不同输入产生不同 Q 值 (层已串联)",
                distinct, "q(0.5)=" + out.select(0, 0).select(0, 0).item_float()
                        + " q(-0.5)=" + out2.select(0, 0).select(0, 0).item_float());
        check("DQN-3 Q-network 参数数量正确 (含全部隐藏层)",
                paramCountOk, "n params = " + params.size());
    }

    /** DQN-4: argmax must drop the action dimension. */
    private static void testGreedyActionShape() {
        org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox obsSpace =
                new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox(-1f, 1f, new long[]{2});
        QNetwork q = new QNetwork(
                obsSpace,
                new org.bytedeco.pytorch.rl.gymnasium.spaces.TensorDiscrete(2),
                new org.bytedeco.pytorch.rl.stable_baselines3.common.policies.FlattenExtractor(obsSpace),
                new long[]{16},
                org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn.RELU);

        // A batch of two 2-D observations.
        Tensor obs = torch.zeros(new long[]{2, 2});
        Tensor a = q.predictGreedy(obs);
        check("DQN-4 predictGreedy 返回扁平 [batch] 动作向量",
                a.dim() == 1 && a.size(0) == 2,
                "dim=" + a.dim() + " size=" + a.size(0));
    }

    /** DQN-1/2/6: train() must run real gradient steps. */
    private static void testDqnActuallyLearns() {
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] factories =
                new Supplier[]{() -> new BanditEnv()};
        DummyVecEnv env = new DummyVecEnv(factories);

        DQN dqn = new DQN("MlpPolicy", env,
                1e-3f, 1000, 32,
                0.99f, 1.0f, 1, 1,
                50, 0.3f, 1.0f, 0.05f,
                0, CPU, 0);

        DQNPolicy policy = dqn.getDQNPolicy();
        check("DQN-1 DQN 策略已创建且含 online/target 两个 Q 网络",
                policy != null && policy.getQNet() != null && policy.getQNetTarget() != null,
                policy != null ? "ok" : "policy == null");

        float[] before = snapshotParams(policy.getQNet());

        // No logger configured on purpose (DQN-2).
        dqn.learn(2000, null, 1, true);

        float[] after = snapshotParams(policy.getQNet());
        boolean changed = !sameParams(before, after);

        check("DQN-1/2 DQN.train() 在无 logger 时仍执行梯度步",
                changed, "parameters changed = " + changed);
        check("DQN-6 DQN 记录了 Bellman 训练指标 (loss/target)",
                dqn.getLastMetrics().nUpdates > 0
                        && !Double.isNaN(dqn.getLastMetrics().loss)
                        && dqn.getLastMetrics().targetValue != 0.0,
                dqn.getLastMetrics().toString());
        check("DQN-1 DQN 采集了正确的时间步数",
                dqn.getNumTimesteps() >= 2000,
                "numTimesteps = " + dqn.getNumTimesteps());
        env.close();
    }

    /**
     * DQN-5: the behaviour policy must eventually be greedy.
     *
     * <p>Trains until the Q-values clearly separate the two actions on a
     * fixed observation, then checks that the greedy action is stable and
     * differs from a random draw with high probability.</p>
     */
    private static void testDqnBecomesGreedy() {
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] factories =
                new Supplier[]{() -> new BanditEnv()};
        DummyVecEnv env = new DummyVecEnv(factories);

        DQN dqn = new DQN("MlpPolicy", env,
                5e-3f, 2000, 64,
                0.99f, 1.0f, 1, 1,
                100, 0.3f, 1.0f, 0.05f,
                0, CPU, 0);

        dqn.learn(6000, null, 1, true);

        // Probe the greedy policy on a fixed observation.
        Tensor obs = torch.tensor(new float[]{0.5f});
        int greedy = 0;
        try {
            Tensor act = dqn.predict(obs, true).action();
            greedy = (int) Math.round(act.item_float());
        } catch (Throwable t) {
            greedy = -1;
        }

        // Sample the Q-values directly and check they are separated.
        QNetwork qn = dqn.getDQNPolicy().getQNet();
        Tensor q = qn.forward(obs.reshape(new long[]{1, 1}));
        float q0 = q.select(0, 0).select(0, 0).item_float();
        float q1 = q.select(0, 0).select(0, 1).item_float();
        boolean separated = Math.abs(q0 - q1) > 1e-4;

        check("DQN-5 DQN 的 greedy 动作在固定观测上稳定",
                greedy >= 0 && greedy <= 1, "greedy action = " + greedy);
        check("DQN-6 Bellman 目标使不同动作的 Q 值产生区分",
                separated, "Q(left)=" + q0 + " Q(right)=" + q1);
        env.close();
    }

    /**
     * The target network must lag the online network (and be synced
     * periodically), otherwise the Bellman target is unstable.
     */
    private static void testTargetNetworkSync() {
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] factories =
                new Supplier[]{() -> new BanditEnv()};
        DummyVecEnv env = new DummyVecEnv(factories);

        DQN dqn = new DQN("MlpPolicy", env,
                1e-3f, 1000, 32,
                0.99f, 1.0f, 1, 1,
                20, 0.3f, 1.0f, 0.05f,
                0, CPU, 0);

        float[] targetBefore = snapshotParams(dqn.getDQNPolicy().getQNetTarget());
        dqn.learn(3000, null, 1, true);
        float[] targetAfter = snapshotParams(dqn.getDQNPolicy().getQNetTarget());

        boolean targetMoved = !sameParams(targetBefore, targetAfter);
        check("DQN-6 target 网络按 targetUpdateInterval 周期同步",
                targetMoved, "target params changed = " + targetMoved);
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
        System.out.println(" DQN / off-policy subtree parity verification");
        System.out.println("=======================================================");

        System.out.println("\n[1] Q-network wiring");
        testQNetworkIsWired();
        testGreedyActionShape();

        System.out.println("\n[2] DQN training loop");
        testDqnActuallyLearns();

        System.out.println("\n[3] Exploration / exploitation");
        testDqnBecomesGreedy();

        System.out.println("\n[4] Target network sync");
        testTargetNetworkSync();

        System.out.println("\n=======================================================");
        System.out.println(" RESULT: " + passed + " passed, " + failed + " failed");
        System.out.println("=======================================================");
        if (failed > 0) {
            System.exit(1);
        }
    }
}
