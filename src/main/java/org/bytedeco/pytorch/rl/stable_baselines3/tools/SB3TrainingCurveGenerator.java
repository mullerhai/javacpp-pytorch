package org.bytedeco.pytorch.rl.stable_baselines3.tools;

import java.io.IOException;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.RLFacade;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.MountainCarEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.PendulumEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.BlackjackEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.CliffWalkingEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.FrozenLakeEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.TaxiEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.BaseAlgorithm;
import org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks.BaseCallback;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.ppo.PPO;

/**
 * Java 侧的学习曲线生成器 —— 与 {@code tools/gen_gymnasium_training_ref.py}
 * 完全对等。
 *
 * <p><b>对应 Python：{@code tools/gen_gymnasium_training_ref.py}。</b></p>
 *
 * <p>两侧用同一套超参数、同一个 checkpoint 时间点、同一种确定性评估策略，
 * 因此产出的曲线可以直接逐点比对（Master Plan §7.2 的统计判据）。</p>
 *
 * <p>用法：
 * <pre>{@code
 * java ... SB3TrainingCurveGenerator --out-dir build/train_java \
 *        --only CartPole-v1 --seeds 5 --timesteps 50000 --eval-every 10000
 * }</pre></p>
 */
public final class SB3TrainingCurveGenerator {

    /** Python {@code gen_gymnasium_training_ref.py} 里的超参数。 */
    private static final float LEARNING_RATE = 3e-4f;
    private static final int N_STEPS = 2048;
    private static final int BATCH_SIZE = 64;
    private static final int N_EPOCHS = 10;
    private static final float GAMMA = 0.99f;
    private static final float GAE_LAMBDA = 0.95f;
    private static final float CLIP_RANGE = 0.2f;
    private static final float ENT_COEF = 0.0f;
    private static final float VF_COEF = 0.5f;
    private static final float MAX_GRAD_NORM = 0.5f;

    private SB3TrainingCurveGenerator() {}

    // ──────────────────────────────────────────────────────────
    // 环境工厂
    // ──────────────────────────────────────────────────────────

    /**
     * The 30 instances of the master plan, mapped to their environment class.
     *
     * <p>Only the ones that do not need MuJoCo are listed here; the MuJoCo
     * ones are handled by a separate tool because they require the native
     * {@code libmujoco} runtime.</p>
     */
    private static Map<String, EnvFactory> envFactories() {
        Map<String, EnvFactory> m = new LinkedHashMap<>();
        m.put("CartPole-v1", () -> new CartPoleEnv(500));
        m.put("FrozenLake-v1", () -> new FrozenLakeEnv(null, "4x4", true));
        m.put("FrozenLake8x8-v1", () -> new FrozenLakeEnv(null, "8x8", true));
        m.put("CliffWalking-v1", () -> new CliffWalkingEnv(null, false));
        m.put("Taxi-v4", () -> new TaxiEnv(null));
        m.put("Blackjack-v1", () -> new BlackjackEnv(null, false, false));
        m.put("Pendulum-v1", () -> new PendulumEnv(200));
        m.put("MountainCar-v0", () -> new MountainCarEnv(999));
        return m;
    }

    /** Factory for a fresh environment instance. */
    private interface EnvFactory {
        org.bytedeco.pytorch.rl.gymnasium.core.Env<?, ?> create();
    }

    // ──────────────────────────────────────────────────────────
    // 主流程
    // ──────────────────────────────────────────────────────────

    public static void main(String[] args) throws IOException {
        String outDir = "build/train_java";
        int seeds = 5;
        int timesteps = 50_000;
        int evalEvery = 10_000;
        int nEvalEpisodes = 5;
        List<String> only = new ArrayList<>();

        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            switch (a) {
                case "--out-dir": outDir = args[++i]; break;
                case "--seeds": seeds = Integer.parseInt(args[++i]); break;
                case "--timesteps": timesteps = Integer.parseInt(args[++i]); break;
                case "--eval-every": evalEvery = Integer.parseInt(args[++i]); break;
                case "--n-eval-episodes": nEvalEpisodes = Integer.parseInt(args[++i]); break;
                case "--only": {
                    while (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                        only.add(args[++i]);
                    }
                    break;
                }
                default:
                    if (a.startsWith("--")) {
                        System.err.println("unknown option: " + a);
                    }
            }
        }

        Map<String, EnvFactory> factories = envFactories();
        List<String> envIds = new ArrayList<>(factories.keySet());
        if (!only.isEmpty()) {
            envIds.retainAll(only);
        }
        if (envIds.isEmpty()) {
            System.out.println("no environment selected");
            return;
        }

        Path out = Paths.get(outDir);
        Files.createDirectories(out);

        System.out.println("=========================================================");
        System.out.println(" SB3 学习曲线生成器 (Java)");
        System.out.println("=========================================================");
        System.out.println("环境: " + envIds);
        System.out.println("种子: " + seeds + "  总步数: " + timesteps
                + "  评估间隔: " + evalEvery + "  评估回合: " + nEvalEpisodes);

        for (String envId : envIds) {
            EnvFactory factory = factories.get(envId);
            for (int seed = 0; seed < seeds; seed++) {
                long t0 = System.currentTimeMillis();
                Map<String, Object> record = runOne(envId, factory, seed,
                        timesteps, evalEvery, nEvalEpisodes);
                writeJson(out.resolve(envId + "_seed" + seed + ".json"), record);
                System.out.printf("  ✓ %-20s seed=%d  final=%.2f  (%d ms)%n",
                        envId, seed, (Double) record.get("final_return"),
                        System.currentTimeMillis() - t0);
            }
        }

        System.out.println();
        System.out.println("曲线已写入 " + out.toAbsolutePath());
    }

    // ──────────────────────────────────────────────────────────
    // 单次训练
    // ──────────────────────────────────────────────────────────

    /**
     * Train one model and record its learning curve.
     *
     * <p>Mirrors Python's {@code run_one()}: evaluate at step 0, then train in
     * chunks of {@code evalEvery} steps and evaluate between the chunks.</p>
     */
    private static Map<String, Object> runOne(String envId, EnvFactory factory, int seed,
            int totalTimesteps, int evalEvery, int nEvalEpisodes) {
        VecEnv env = RLFacade.vecEnv(factory::create);
        env.seed(seed);

        PPO model = new PPO(
                "MlpPolicy", env,
                LEARNING_RATE, N_STEPS, BATCH_SIZE, N_EPOCHS,
                GAMMA, GAE_LAMBDA, CLIP_RANGE,
                null, true, ENT_COEF, VF_COEF, MAX_GRAD_NORM,
                null, seed, new Device(torch.DeviceType.CPU), 0);

        // A separate evaluation environment, exactly like Python does.
        VecEnv evalEnv = RLFacade.vecEnv(factory::create);
        evalEnv.seed(seed + 10_000);

        List<Double> curve = new ArrayList<>();
        List<Integer> ts = new ArrayList<>();

        curve.add(evaluate(model, evalEnv, nEvalEpisodes));
        ts.add(0);

        long done = 0;
        while (done < totalTimesteps) {
            int chunk = (int) Math.min(evalEvery, totalTimesteps - done);
            model.learn(chunk, new BaseCallback() {}, 1, done == 0);
            done += chunk;
            curve.add(evaluate(model, evalEnv, nEvalEpisodes));
            ts.add((int) done);
        }

        Map<String, Object> record = new LinkedHashMap<>();
        record.put("env_id", envId);
        record.put("algo", "PPO");
        record.put("seed", seed);
        record.put("timesteps", ts);
        record.put("curve", curve);
        record.put("final_return", curve.get(curve.size() - 1));
        return record;
    }

    /**
     * Evaluate the policy deterministically.
     *
     * <p>Mirrors Python's {@code evaluate()}: roll out the deterministic
     * policy for {@code nEpisodes} episodes and average the returns.</p>
     *
     * @param model the trained model
     * @param env the evaluation environment (a single-env {@code DummyVecEnv})
     * @param nEpisodes number of episodes
     * @return the mean return
     */
    private static double evaluate(BaseAlgorithm model, VecEnv env, int nEpisodes) {
        Tensor[] obs = env.reset();
        double total = 0.0;
        int done = 0;
        while (done < nEpisodes) {
            // The evaluation env holds a single environment, so the action
            // tensor has one row.
            Tensor action = model.predict(obs[0], true).action();
            StepResult<Tensor>[] results = env.step(new Tensor[]{action});
            StepResult<Tensor> r = results[0];
            total += r.reward();
            obs = new Tensor[]{r.observation()};
            if (r.terminated() || r.truncated()) {
                done++;
                obs = env.reset();
            }
        }
        return total / nEpisodes;
    }

    // ──────────────────────────────────────────────────────────
    // JSON 输出
    // ──────────────────────────────────────────────────────────

    /**
     * Write one curve record as JSON.
     *
     * @param path the target file
     * @param record the record
     * @throws IOException if the file cannot be written
     */
    private static void writeJson(Path path, Map<String, Object> record) throws IOException {
        try (PrintWriter w = new PrintWriter(
                Files.newBufferedWriter(path, StandardCharsets.UTF_8))) {
            w.println("{");
            w.println("  \"env_id\": \"" + record.get("env_id") + "\",");
            w.println("  \"algo\": \"" + record.get("algo") + "\",");
            w.println("  \"seed\": " + record.get("seed") + ",");
            w.println("  \"timesteps\": " + toJsonArray((List<?>) record.get("timesteps")) + ",");
            w.println("  \"curve\": " + toJsonArray((List<?>) record.get("curve")) + ",");
            w.println("  \"final_return\": " + record.get("final_return"));
            w.println("}");
        }
    }

    /**
     * Render a list as a JSON array.
     *
     * @param list the list
     * @return the JSON text
     */
    private static String toJsonArray(List<?> list) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < list.size(); i++) {
            if (i > 0) sb.append(", ");
            Object v = list.get(i);
            if (v instanceof Double) {
                sb.append(String.format("%.8f", (Double) v));
            } else if (v instanceof Float) {
                sb.append(String.format("%.8f", (Float) v));
            } else {
                sb.append(v);
            }
        }
        return sb.append("]").toString();
    }
}
