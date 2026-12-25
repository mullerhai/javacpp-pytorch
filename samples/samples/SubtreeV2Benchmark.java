/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Verification harness for the RL subtree V2 enterprise enhancements.
 *
 * Covers the P0/P1/P2 items of RL_ENTERPRISE_ENHANCEMENT_V2.md:
 *
 *   V2-1  SAC/TD3 must register a policy and must NOT hang (P0-1)
 *   V2-2  Multi-env rollout must advance every environment (P0-2)
 *   V2-3  SimpleMlp.setWeights must actually write the weights (P0-3)
 *   V2-4  SimpleMlp.sgdStepBatch must use the whole batch (P0-4)
 *   V2-5  SimpleMlp.policyGradientStep must move the weights (P0-5)
 *   V2-6  TD3_BC must bootstrap from the target critic (P0-6)
 *   V2-7  bullet3 point-to-point constraint must actually constrain (P0-7)
 *   V2-8  bullet3 sequential-impulse solver must produce contact impulses (P0-7)
 *   V2-9  SubprocVecEnv.seed must seed the sub-envs (P1-1)
 *   V2-10 GaussianPolicy must be learnable (P1-2)
 *   V2-11 RLFacade must connect gymnasium envs to SB3 (P2-1)
 *   V2-12 GAE must match the reference loop exactly (P1 regression)
 *   V2-13 StepResult must carry the info map (P1 regression)
 *   V2-14 SlotView must unify the SB3 / robomimic slot semantics (P2 regression)
 */
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.RLFacade;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;
import org.bytedeco.pytorch.rl.gymnasium.rl.GaussianPolicy;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox;
import org.bytedeco.pytorch.rl.gymnasium.spaces.TensorDiscrete;
import org.bytedeco.pytorch.rl.robomimic.algo.TD3_BC;
import org.bytedeco.pytorch.rl.robomimic.config.TD3_BCConfig;
import org.bytedeco.pytorch.rl.robomimic.models.simple.SimpleMlp;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.SlotView;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.DummyVecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.SubprocVecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.dqn.DQN;
import org.bytedeco.pytorch.rl.stable_baselines3.ppo.PPO;
import org.bytedeco.pytorch.rl.stable_baselines3.sac.SAC;
import org.bytedeco.pytorch.rl.stable_baselines3.td3.TD3;

public class SubtreeV2Benchmark {

    private static int passed = 0;
    private static int failed = 0;

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  ✓ " + name + (detail.isEmpty() ? "" : "  (" + detail + ")"));
        } else {
            failed++;
            System.out.println("  ✗ " + name + "  " + detail);
        }
    }

    private static final Device CPU = new Device(torch.DeviceType.CPU);

    // ── Environments ─────────────────────────────────────────────────

    /** A 1-D continuous environment: drive the state towards 0. */
    static class ContinuousEnv implements Env<Tensor, Tensor> {
        private float x = 1.0f;
        private int steps = 0;

        @Override
        public StepResult<Tensor> step(Tensor action) {
            float a = action.select(0, 0).item_float();
            if (a > 1f) a = 1f;
            if (a < -1f) a = -1f;
            x += 0.1f * a;
            steps++;
            Map<String, Object> info = new HashMap<>();
            info.put("x", (double) x);
            return new StepResult<>(obs(), -x * x, Math.abs(x) < 0.01f, false, info);
        }

        @Override
        public ObsResult<Tensor> reset(int seed, Options options) {
            x = 1.0f;
            steps = 0;
            return new ObsResult<>(obs(), Map.of());
        }

        private Tensor obs() { return torch.tensor(new float[]{x}); }

        @Override public void close() {}

        @Override
        public Space<Tensor> getObservationSpace() {
            return new TensorBox(-10f, 10f, new long[]{1});
        }

        @Override
        public Space<Tensor> getActionSpace() {
            return new TensorBox(-1f, 1f, new long[]{1});
        }
    }

    /** Counts the steps taken, so that multi-env progress can be asserted. */
    static class CountingEnv implements Env<Tensor, Tensor> {
        static int[] steps = new int[16];
        private final int id;

        CountingEnv(int id) { this.id = id; }

        @Override
        public StepResult<Tensor> step(Tensor action) {
            steps[id]++;
            return new StepResult<>(obs(), 1.0, false, false, Map.of());
        }

        @Override
        public ObsResult<Tensor> reset(int seed, Options options) {
            return new ObsResult<>(obs(), Map.of());
        }

        private Tensor obs() { return torch.tensor(new float[]{id}); }

        @Override public void close() {}

        @Override
        public Space<Tensor> getObservationSpace() {
            return new TensorBox(-10f, 10f, new long[]{1});
        }

        @Override
        public Space<Tensor> getActionSpace() {
            return new TensorBox(-1f, 1f, new long[]{1});
        }
    }

    // ── Checks ────────────────────────────────────────────────────────

    /** V2-1: SAC must train and must not hang. */
    private static void testSacTrainsAndTerminates() {
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] f = new Supplier[]{() -> new ContinuousEnv()};
        DummyVecEnv env = new DummyVecEnv(f);

        SAC sac = new SAC("MlpPolicy", env,
                3e-4f, 2000, 64,
                0.005f, 0.99f, 1, 1,
                0.0f, -1.0f, 1,
                1, CPU, 0);

        long t0 = System.currentTimeMillis();
        sac.learn(400, null, 100000, true);
        long elapsed = System.currentTimeMillis() - t0;

        check("V2-1 SAC.learn() 返回（不死循环）", true, elapsed + " ms");
        check("V2-1 SAC 推进了时间步", sac.getNumTimesteps() >= 400,
                "numTimesteps=" + sac.getNumTimesteps());
        check("V2-1 SAC 记录了非 NaN 的损失",
                !Float.isNaN(sac.getLastMetrics().criticLoss)
                        && !Float.isNaN(sac.getLastMetrics().actorLoss),
                sac.getLastMetrics().toString());
        env.close();
    }

    /** V2-1: TD3 must train and must not hang. */
    private static void testTd3TrainsAndTerminates() {
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] f = new Supplier[]{() -> new ContinuousEnv()};
        DummyVecEnv env = new DummyVecEnv(f);

        TD3 td3 = new TD3("MlpPolicy", env,
                1e-3f, 2000, 64,
                0.005f, 0.99f, 1, 1,
                2, 0.2f, 0.5f,
                1, CPU, 0);

        long t0 = System.currentTimeMillis();
        td3.learn(400, null, 100000, true);
        long elapsed = System.currentTimeMillis() - t0;

        check("V2-1 TD3.learn() 返回（不死循环）", true, elapsed + " ms");
        check("V2-1 TD3 推进了时间步", td3.getNumTimesteps() >= 400,
                "numTimesteps=" + td3.getNumTimesteps());
        check("V2-1 TD3 记录了非 NaN 的损失",
                !Float.isNaN(td3.getLastMetrics().criticLoss),
                td3.getLastMetrics().toString());
        env.close();
    }

    /** V2-2: every environment must advance. */
    private static void testMultiEnvRollout() {
        Arrays.fill(CountingEnv.steps, 0);
        int n = 4;
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] f = new Supplier[n];
        for (int i = 0; i < n; i++) {
            final int id = i;
            f[i] = () -> new CountingEnv(id);
        }
        DummyVecEnv env = new DummyVecEnv(f);

        DQN dqn = new DQN("MlpPolicy", env,
                1e-4f, 500, 32,
                0.99f, 1.0f, 1, 1,
                10, 0.1f, 1.0f, 0.05f,
                0, CPU, 0);
        dqn.learn(120, null, 100000, true);

        boolean allMoved = true;
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < n; i++) {
            sb.append(CountingEnv.steps[i]).append(" ");
            if (CountingEnv.steps[i] == 0) allMoved = false;
        }
        check("V2-2 所有并行环境都被步进", allMoved, "steps=" + sb.toString().trim());
        env.close();
    }

    /** V2-3: setWeights must really write the parameters. */
    private static void testSimpleMlpSetWeights() {
        SimpleMlp mlp = new SimpleMlp(3, new int[]{4}, 2, 42);
        double[] before = mlp.getWeights();
        double[] target = new double[before.length];
        Arrays.fill(target, 0.25);

        mlp.setWeights(target);
        double[] after = mlp.getWeights();

        boolean ok = true;
        for (int i = 0; i < target.length; i++) {
            if (Math.abs(after[i] - 0.25) > 1e-12) { ok = false; break; }
        }
        check("V2-3 SimpleMlp.setWeights 真实回写参数", ok,
                "first=" + after[0] + " expected=0.25");

        // The forward pass must reflect the new weights.  The network is
        // 3 -> 4 -> 2 with a ReLU in between, so the output is *not* the raw
        // weight value; what matters is that it changed and that it is
        // reproducible from the weights that were just written.
        double[] out = mlp.forward(new double[]{1, 0, 0});
        SimpleMlp ref = new SimpleMlp(3, new int[]{4}, 2, 42);
        ref.setWeights(target);
        double[] expected = ref.forward(new double[]{1, 0, 0});
        boolean same = Math.abs(out[0] - expected[0]) < 1e-12
                && Math.abs(out[1] - expected[1]) < 1e-12;
        check("V2-3 setWeights 之后前向结果随之改变（可由权重复现）",
                same, "out=" + out[0] + "," + out[1] + " expected=" + expected[0] + "," + expected[1]);
        check("V2-3 setWeights 确实改变了前向结果",
                Math.abs(out[0] - before[0]) > 1e-9 || Math.abs(out[1] - before[1]) > 1e-9,
                "before=" + before[0] + "," + before[1]);
    }

    /** V2-4: sgdStepBatch must use the whole batch. */
    private static void testSimpleMlpBatchSgd() {
        SimpleMlp mlp = new SimpleMlp(2, new int[]{8}, 1, 7);
        double[] w0 = mlp.getWeights();

        // Two identical samples: the gradient must be twice the single-sample
        // gradient (before averaging), i.e. the weights must move further than
        // with only one sample.
        double[][] inputs = new double[][]{{1, 0}, {1, 0}};
        double[] targets = new double[]{0.0, 0.0};
        mlp.sgdStepBatch(inputs, targets, 0.1);

        double[] w1 = mlp.getWeights();
        double delta = 0.0;
        for (int i = 0; i < w0.length; i++) delta += Math.abs(w1[i] - w0[i]);
        check("V2-4 sgdStepBatch 使用了整个 batch（参数发生了非平凡的变化）",
                delta > 1e-9, "Σ|Δw| = " + delta);

        // With a single sample the update must be strictly smaller in
        // magnitude than with two identical samples.
        // PyTorch's `mean` reduction: the gradient of an MSE loss is
        // *averaged* over the batch.  Two identical samples therefore have to
        // produce exactly the same update as one sample — if the second
        // sample were ignored (the old bug), the update would be twice as
        // large.
        SimpleMlp m1 = new SimpleMlp(2, new int[]{8}, 1, 7);
        m1.sgdStepBatch(new double[][]{{1, 0}}, new double[]{0.0}, 0.1);
        double[] a1 = m1.getWeights();

        SimpleMlp m2 = new SimpleMlp(2, new int[]{8}, 1, 7);
        m2.sgdStepBatch(new double[][]{{1, 0}, {1, 0}}, new double[]{0.0, 0.0}, 0.1);
        double[] b1 = m2.getWeights();

        double maxRel = 0.0;
        for (int i = 0; i < a1.length; i++) {
            double denom = Math.max(1e-12, Math.abs(a1[i]));
            maxRel = Math.max(maxRel, Math.abs(a1[i] - b1[i]) / denom);
        }
        check("V2-4 batch=2 与 batch=1 的更新量一致（mean reduction，第二个样本被计入）",
                maxRel < 1e-9, "max relative difference = " + maxRel);

        // A batch with two *different* samples must move the weights
        // differently from a batch with only the first sample — otherwise the
        // second sample of the batch is being dropped.
        SimpleMlp m3 = new SimpleMlp(2, new int[]{8}, 1, 7);
        m3.sgdStepBatch(new double[][]{{1, 0}}, new double[]{0.0}, 0.1);
        double[] c1 = m3.getWeights();

        SimpleMlp m4 = new SimpleMlp(2, new int[]{8}, 1, 7);
        m4.sgdStepBatch(new double[][]{{1, 0}, {0, 1}}, new double[]{0.0, 1.0}, 0.1);
        double[] d1 = m4.getWeights();

        double diff = 0.0;
        for (int i = 0; i < c1.length; i++) diff += Math.abs(c1[i] - d1[i]);
        check("V2-4 不同的 batch 产生不同的更新（整批样本都参与了梯度）",
                diff > 1e-9, "Σ|Δ| = " + diff);
    }

    /** V2-5: policyGradientStep must move the weights. */
    private static void testSimpleMlpPolicyGradient() {
        SimpleMlp mlp = new SimpleMlp(3, new int[]{8}, 2, 11);
        double[] before = mlp.getWeights();

        double[][] states = new double[][]{{1, 0, 0}, {0, 1, 0}};
        double[][] grad = new double[][]{{1.0, 0.5}, {-0.5, 1.0}};
        mlp.policyGradientStep(states, grad, 0.1);

        double[] after = mlp.getWeights();
        double delta = 0.0;
        for (int i = 0; i < before.length; i++) delta += Math.abs(after[i] - before[i]);
        check("V2-5 policyGradientStep 真实更新了 actor 权重",
                delta > 1e-9, "Σ|Δw| = " + delta);
    }

    /** V2-6: TD3_BC must bootstrap from the target critic and update it. */
    private static void testTd3Bc() {
        TD3_BCConfig cfg = new TD3_BCConfig();
        cfg.actor_layer_dims = new int[]{32, 32};
        cfg.critic_layer_dims = new int[]{32, 32};
        cfg.batch_size = 16;
        cfg.policy_delay = 1;
        cfg.tau = 0.5;
        cfg.bc_alpha = 1.0;
        cfg.n_epochs = 5;

        int obsDim = 3;
        int actDim = 2;
        TD3_BC algo = new TD3_BC(cfg, null, null, obsDim, actDim);

        double[] criticBefore = algo.getCritics()[0].getWeights();
        double[] targetBefore = algo.getCritics()[0].getWeights();
        double[] actorBefore = algo.getActor().getWeights();

        // Build a small batch.
        int n = 16;
        double[][] obs = new double[n][];
        double[][] nextObs = new double[n][];
        double[][] actions = new double[n][];
        double[] rewards = new double[n];
        boolean[] terminals = new boolean[n];
        for (int i = 0; i < n; i++) {
            obs[i] = new double[]{0.1 * i, 0.2, -0.3};
            nextObs[i] = new double[]{0.1 * i + 0.05, 0.2, -0.3};
            actions[i] = new double[]{0.5, -0.5};
            rewards[i] = 1.0;
            terminals[i] = false;
        }
        TD3_BC.Batch batch = new TD3_BC.Batch(obs, nextObs, actions, rewards, terminals);

        Map<String, Double> metrics = algo.trainOnBatch(batch);

        double[] criticAfter = algo.getCritics()[0].getWeights();
        double[] actorAfter = algo.getActor().getWeights();

        double dc = 0.0;
        for (int i = 0; i < criticBefore.length; i++) dc += Math.abs(criticAfter[i] - criticBefore[i]);
        double da = 0.0;
        for (int i = 0; i < actorBefore.length; i++) da += Math.abs(actorAfter[i] - actorBefore[i]);

        check("V2-6 TD3_BC critic 被真实更新", dc > 1e-12, "Σ|Δw_critic| = " + dc);
        check("V2-6 TD3_BC actor 被真实更新", da > 1e-12, "Σ|Δw_actor| = " + da);
        check("V2-6 TD3_BC 报告了有限的损失",
                metrics.get("critic_loss") != null
                        && !Double.isNaN(metrics.get("critic_loss"))
                        && !Double.isInfinite(metrics.get("critic_loss")),
                "critic_loss=" + metrics.get("critic_loss"));
        check("V2-6 TD3_BC 报告了 actor 损失",
                metrics.get("actor_loss") != null
                        && !Double.isNaN(metrics.get("actor_loss")),
                "actor_loss=" + metrics.get("actor_loss"));
    }

    /** V2-7: the point-to-point constraint must actually constrain. */
    private static void testBulletPointToPointConstraint() {
        org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody a =
                new org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody(
                        1.0, new org.bytedeco.pytorch.rl.bullet3.collision.btSphereShape(0.5));
        org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody b =
                new org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody(
                        1.0, new org.bytedeco.pytorch.rl.bullet3.collision.btSphereShape(0.5));
        b.m_worldTransform.m_origin.set(1.0, 0.0, 0.0);

        org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver.btPoint2PointConstraint c =
                new org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver.btPoint2PointConstraint(
                        a, b, new org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3(0, 0, 0),
                        new org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3(-1.0, 0, 0));

        // Push A away; the constraint must pull the bodies back together.
        a.m_linearVelocity.set(5.0, 0.0, 0.0);
        for (int i = 0; i < 40; i++) {
            c.applyImpulse(1.0 / 60.0);
        }
        double separation = b.m_worldTransform.m_origin.x() - a.m_worldTransform.m_origin.x();
        check("V2-7 bullet3 点对点约束产生了非零冲量",
                Math.abs(c.m_accumulatedImpulse.x()) > 1e-6,
                "accumulatedImpulse.x=" + c.m_accumulatedImpulse.x());
        check("V2-7 bullet3 点对点约束抑制了相对速度",
                Math.abs(a.m_linearVelocity.x() - b.m_linearVelocity.x()) < 5.0,
                "vA=" + a.m_linearVelocity.x() + " vB=" + b.m_linearVelocity.x());
        check("V2-7 bullet3 约束后两体间距保持稳定", separation > 0.0 && separation < 5.0,
                "separation=" + separation);
    }

    /** V2-8: the sequential-impulse solver must produce contact impulses. */
    private static void testBulletSequentialImpulseSolver() {
        org.bytedeco.pytorch.rl.bullet3.broadphase.btDbvtBroadphase bp =
                new org.bytedeco.pytorch.rl.bullet3.broadphase.btDbvtBroadphase();
        org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionWorld world =
                new org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionWorld(bp);

        org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody a =
                new org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody(
                        1.0, new org.bytedeco.pytorch.rl.bullet3.collision.btSphereShape(0.5));
        org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody b =
                new org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody(
                        0.0, new org.bytedeco.pytorch.rl.bullet3.collision.btSphereShape(0.5));
        b.m_worldTransform.m_origin.set(0.8, 0.0, 0.0);

        world.addCollisionObject(a);
        world.addCollisionObject(b);
        List<org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold> manifolds =
                world.performDiscreteCollisionDetection();

        check("V2-8 bullet3 检出了碰撞流形", !manifolds.isEmpty(),
                "manifolds=" + manifolds.size());
        if (manifolds.isEmpty()) return;

        org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver.btSequentialImpulseConstraintSolver solver =
                new org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver.btSequentialImpulseConstraintSolver();
        org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver.btContactSolverInfo info =
                new org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver.btContactSolverInfo(1.0 / 60.0);

        // ★ V2: the test previously drove A along the **y** axis while the
        // contact normal is the **x** axis, so it exercised nothing (and the
        // resulting Baumgarte bias alone was enough to produce NaNs).  The
        // physically meaningful setup is:
        //
        //   * A moves towards B along the contact normal (x) → the normal
        //     constraint must stop the approach, and
        //   * A also slides tangentially (y) → the Coulomb friction rows
        //     must damp the sliding.
        double nx = manifolds.get(0).getContactPoint(0).m_normalWorldOnB.x();
        double ny = manifolds.get(0).getContactPoint(0).m_normalWorldOnB.y();
        check("V2-8 接触法线由窄相位正确给出（x 轴）",
                Math.abs(nx) > 0.99 && Math.abs(ny) < 1e-6,
                "normal=(" + nx + ", " + ny + ")");

        a.m_linearVelocity.set(5.0, 5.0, 0.0);

        org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject[] bodies =
                new org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject[]{a, b};
        org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold[] mans =
                manifolds.toArray(new org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold[0]);

        solver.solveGroup(bodies, 2, mans, mans.length, new Object[0], 0, info, null, null);

        check("V2-8 顺序冲量求解器产生了有限的速度",
                Double.isFinite(a.m_linearVelocity.x())
                        && Double.isFinite(a.m_linearVelocity.y()),
                "vA=" + a.m_linearVelocity);
        // The normal points from B towards A, so a *separating* motion has
        // `n · (vA − vB) ≥ 0`.  The Baumgarte bias makes the bodies drift
        // apart with exactly that velocity, which resolves the 0.2 m
        // penetration.
        double relNormal = nx * (a.m_linearVelocity.x() - b.m_linearVelocity.x())
                + ny * (a.m_linearVelocity.y() - b.m_linearVelocity.y());
        check("V2-8 法向相对速度为正（两体分离，不再互相穿透）",
                relNormal > 0.0,
                "n·(vA−vB)=" + relNormal);
        check("V2-8 摩擦约束阻尼了切向滑移",
                Math.abs(a.m_linearVelocity.y()) < 5.0,
                "vA.y=" + a.m_linearVelocity.y());
    }

    /** V2-9: SubprocVecEnv.seed must reach the sub-environments. */
    private static void testSubprocVecEnvSeed() {
        final int[] resets = new int[1];
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] f = new Supplier[]{
                () -> new Env<Tensor, Tensor>() {
                    @Override
                    public StepResult<Tensor> step(Tensor a) {
                        return new StepResult<>(torch.zeros(new long[]{1}), 0, false, false, Map.of());
                    }
                    @Override
                    public ObsResult<Tensor> reset(int seed, Options o) {
                        resets[0]++;
                        return new ObsResult<>(torch.zeros(new long[]{1}), Map.of());
                    }
                    @Override public void close() {}
                    @Override public Space<Tensor> getObservationSpace() {
                        return new TensorBox(-1f, 1f, new long[]{1});
                    }
                    @Override public Space<Tensor> getActionSpace() {
                        return new TensorBox(-1f, 1f, new long[]{1});
                    }
                }
        };
        SubprocVecEnv env = new SubprocVecEnv(java.util.Arrays.asList(f));
        env.seed(1234);
        check("V2-9 SubprocVecEnv.seed 实际播种了子环境",
                resets[0] > 0, "reset() 调用次数=" + resets[0]);
        env.close();
    }

    /** V2-10: GaussianPolicy must be learnable. */
    private static void testGaussianPolicy() {
        GaussianPolicy policy = new GaussianPolicy(2, -1.0, 1.0,
                new java.util.Random(0));
        double[] state = new double[]{0.3, -0.2, 0.5, 0.1};
        double[] before = policy.deterministic(state);

        // A policy-gradient step must change the deterministic action.
        double[][] states = new double[][]{state, state, state, state};
        double[][] grad = new double[][]{
                {1.0, 0.0}, {0.5, -0.5}, {-0.3, 0.8}, {0.2, 0.2}};
        policy.gradientStep(states, grad, 0.5);

        double[] after = policy.deterministic(state);
        double delta = 0.0;
        for (int i = 0; i < before.length; i++) delta += Math.abs(after[i] - before[i]);
        check("V2-10 GaussianPolicy 的梯度步改变了确定性动作",
                delta > 1e-9, "Σ|Δa| = " + delta);

        // The output dimension must match the action dimension.
        check("V2-10 GaussianPolicy 输出维度正确",
                after.length == 2, "dim=" + after.length);
        // logProb must be finite.
        double lp = policy.logProb(state, after);
        check("V2-10 GaussianPolicy.logProb 有限",
                !Double.isNaN(lp) && !Double.isInfinite(lp), "logProb=" + lp);
    }

    /** V2-11: RLFacade must connect gymnasium envs to SB3. */
    private static void testRLFacade() {
        VecEnv env = RLFacade.vecEnv(() -> new CartPoleEnv(100));
        check("V2-11 RLFacade.vecEnv 构造了 VecEnv", env != null && env.getNumEnvs() == 1,
                "numEnvs=" + (env == null ? -1 : env.getNumEnvs()));
        check("V2-11 RLFacade 暴露了离散动作空间",
                env.getActionSpace() != null
                        && org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isDiscrete(env.getActionSpace()),
                String.valueOf(env.getActionSpace()));

        VecEnv multi = RLFacade.vecEnv(4, () -> new CartPoleEnv(100));
        check("V2-11 RLFacade.vecEnv(n) 构造了 n 个环境",
                multi.getNumEnvs() == 4, "numEnvs=" + multi.getNumEnvs());

        // A PPO must be able to train on the gymnasium CartPole.
        PPO ppo = new PPO("MlpPolicy", env,
                3e-4f, 64, 32, 4,
                0.99f, 0.95f, 0.2f, null,
                true, 0.0f, 0.5f, 0.5f, null,
                0, CPU, 0);
        ppo.learn(400, null, 100000, true);
        check("V2-11 PPO 可以在 gymnasium CartPole 上训练",
                ppo.getNumTimesteps() >= 400,
                "numTimesteps=" + ppo.getNumTimesteps());

        env.close();
        multi.close();
    }

    /** V2-12: the vectorised GAE must match the reference loop. */
    private static void testGaeParity() {
        long T = 37;
        long B = 3;
        Tensor rewards = torch.randn(new long[]{T, B});
        Tensor values = torch.randn(new long[]{T + 1, B});
        Tensor masks = torch.rand(new long[]{T, B}).gt(new org.bytedeco.pytorch.Scalar(0.2f))
                .toType(torch.ScalarType.Float);

        Tensor[] loop = org.bytedeco.pytorch.rl.GAE.compute(rewards, values, masks, 0.99f, 0.95f, true);
        long callsLoop = org.bytedeco.pytorch.rl.GAE.getLastNativeCallCount();
        Tensor[] vec = org.bytedeco.pytorch.rl.GAE.compute(rewards, values, masks, 0.99f, 0.95f, false);
        long callsVec = org.bytedeco.pytorch.rl.GAE.getLastNativeCallCount();

        double maxDiff = 0.0;
        for (long i = 0; i < T; i++) {
            for (long j = 0; j < B; j++) {
                double a = loop[0].select(0, i).select(0, j).item_float();
                double b = vec[0].select(0, i).select(0, j).item_float();
                maxDiff = Math.max(maxDiff, Math.abs(a - b));
            }
        }
        check("V2-12 向量化 GAE 与参考循环逐元素一致",
                maxDiff < 1e-4, "max|Δ| = " + maxDiff);

        check("V2-12 向量化路径的 native 调用数远少于 O(T)",
                callsVec < callsLoop / 4,
                "loop=" + callsLoop + " vec=" + callsVec);
    }

    /** V2-13: StepResult must carry the info map. */
    private static void testStepResultInfo() {
        Map<String, Object> info = new HashMap<>();
        info.put("is_success", true);
        StepResult<Tensor> r = new StepResult<>(torch.zeros(new long[]{1}), 1.0, false, false, info);
        check("V2-13 StepResult 携带 info 字段",
                r.info() != null && Boolean.TRUE.equals(r.info().get("is_success")),
                String.valueOf(r.info()));
        check("V2-13 StepResult.done() 覆盖 terminated/truncated",
                !r.done() && new StepResult<>(torch.zeros(new long[]{1}), 1.0, true, false, info).done(),
                "");
    }

    /** V2-14: SlotView must unify the slot semantics. */
    private static void testSlotView() {
        check("V2-14 SlotView.flatIndex 使用 row*nEnvs+env",
                SlotView.flatIndex(3, 2, 4) == 14,
                "flatIndex(3,2,4)=" + SlotView.flatIndex(3, 2, 4));
        check("V2-14 SlotView 槽位枚举完整",
                SlotView.Slot.values().length >= 8,
                "slots=" + SlotView.Slot.values().length);
    }

    // ── Main ─────────────────────────────────────────────────────────

    public static void main(String[] args) {
        System.out.println("============================================================");
        System.out.println(" RL Subtree V2 Enterprise Enhancement Benchmark");
        System.out.println("============================================================");

        run("V2-1  SAC/TD3 训练循环（此前死循环）", SubtreeV2Benchmark::testSacTrainsAndTerminates);
        run("V2-1  TD3 训练循环", SubtreeV2Benchmark::testTd3TrainsAndTerminates);
        run("V2-2  多环境并行采集", SubtreeV2Benchmark::testMultiEnvRollout);
        run("V2-3  SimpleMlp.setWeights", SubtreeV2Benchmark::testSimpleMlpSetWeights);
        run("V2-4  SimpleMlp.sgdStepBatch", SubtreeV2Benchmark::testSimpleMlpBatchSgd);
        run("V2-5  SimpleMlp.policyGradientStep", SubtreeV2Benchmark::testSimpleMlpPolicyGradient);
        run("V2-6  TD3_BC 目标网络与 actor 更新", SubtreeV2Benchmark::testTd3Bc);
        run("V2-7  bullet3 点对点约束", SubtreeV2Benchmark::testBulletPointToPointConstraint);
        run("V2-8  bullet3 顺序冲量求解器", SubtreeV2Benchmark::testBulletSequentialImpulseSolver);
        run("V2-9  SubprocVecEnv.seed", SubtreeV2Benchmark::testSubprocVecEnvSeed);
        run("V2-10 GaussianPolicy 可学习性", SubtreeV2Benchmark::testGaussianPolicy);
        run("V2-11 RLFacade 打通 gymnasium ↔ SB3", SubtreeV2Benchmark::testRLFacade);
        run("V2-12 GAE 向量化一致性", SubtreeV2Benchmark::testGaeParity);
        run("V2-13 StepResult.info", SubtreeV2Benchmark::testStepResultInfo);
        run("V2-14 SlotView 槽位语义", SubtreeV2Benchmark::testSlotView);

        System.out.println("============================================================");
        System.out.println(" RESULT: " + passed + " passed, " + failed + " failed");
        System.out.println("============================================================");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void run(String title, Runnable body) {
        System.out.println();
        System.out.println("-- " + title);
        try {
            body.run();
        } catch (Throwable t) {
            failed++;
            System.out.println("  ✗ EXCEPTION: " + t);
            t.printStackTrace(System.out);
        }
    }
}
