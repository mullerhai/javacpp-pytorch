/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.samples;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.AcrobotEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.ContinuousMountainCarEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.MountainCarEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.PendulumEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.AntEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HalfCheetahEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HopperEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.InvertedDoublePendulumEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.InvertedPendulumEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.ReacherEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.SwimmerEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.Walker2dEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.BlackjackEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.CliffWalkingEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.FrozenLakeEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.TaxiEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.BaseAlgorithm;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.ppo.PPO;
import org.bytedeco.pytorch.rl.stable_baselines3.sac.SAC;
import org.bytedeco.pytorch.rl.stable_baselines3.utils.VecEnvFactory;

/**
 * Compares the Java Stable-Baselines3 learning curves against the reference
 * curves produced by Python SB3.
 *
 * <p>★ P4 (training-curve parity) ★ — the reference curves are produced by
 * {@code tools/gen_gymnasium_training_ref.py} and stored as JSON under
 * {@code build/train_ref}.</p>
 *
 * <p>The acceptance criteria are the ones of the master plan (§7.2):</p>
 *
 * <pre>{@code
 * |mean_java - mean_python| <= 0.15 * |mean_python| + 0.05 * std
 * |std_java  - std_python|  <= 0.30 * (std_java + std_python) + 0.05
 * relative AUC deviation       <= 15 %
 * |delta convergence step|     <= 25 %
 * Pearson r of the mean curves  >= 0.95
 * }</pre>
 *
 * <pre>{@code
 *   java -cp ... org.bytedeco.pytorch.samples.GymnasiumTrainingParity \
 *        --ref-dir build/train_ref --only CartPole-v1
 * }</pre>
 */
public final class GymnasiumTrainingParity {

    /** The final-return mean criterion of §7.2. */
    private static final double MEAN_REL_TOL = 0.15;

    /** The final-return mean absolute tolerance of §7.2. */
    private static final double MEAN_ABS_TOL = 0.05;

    /** The final-return standard-deviation criterion of §7.2. */
    private static final double STD_REL_TOL = 0.30;

    /** The final-return standard-deviation absolute tolerance of §7.2. */
    private static final double STD_ABS_TOL = 0.05;

    /** The area-under-the-curve relative tolerance of §7.2. */
    private static final double AUC_REL_TOL = 0.15;

    /** The convergence-step relative tolerance of §7.2. */
    private static final double CONVERGENCE_REL_TOL = 0.25;

    /** The Pearson correlation floor of §7.2. */
    private static final double PEARSON_FLOOR = 0.95;

    /** The evaluation seed — fixed on both sides. */
    private static final int EVAL_SEED = 12345;

    private GymnasiumTrainingParity() {}

    /**
     * Run the comparison.
     *
     * @param args the command-line arguments
     * @throws Exception if the reference data cannot be read
     */
    public static void main(String[] args) throws Exception {
        Path refDir = Paths.get(args.length > 0 ? args[0] : "build/train_ref");
        if (!Files.isDirectory(refDir)) {
            System.out.println("No reference directory at " + refDir
                    + " — run tools/gen_gymnasium_training_ref.py first.");
            return;
        }

        List<String> only = new ArrayList<>();
        int seeds = 5;
        int timesteps = 50_000;
        int evalEvery = 10_000;
        int nEvalEpisodes = 5;
        for (int i = 1; i < args.length; i++) {
            if ("--only".equals(args[i]) && i + 1 < args.length) {
                only.add(args[++i]);
            } else if ("--seeds".equals(args[i]) && i + 1 < args.length) {
                seeds = Integer.parseInt(args[++i]);
            } else if ("--timesteps".equals(args[i]) && i + 1 < args.length) {
                timesteps = Integer.parseInt(args[++i]);
            } else if ("--eval-every".equals(args[i]) && i + 1 < args.length) {
                evalEvery = Integer.parseInt(args[++i]);
            } else if ("--n-eval-episodes".equals(args[i]) && i + 1 < args.length) {
                nEvalEpisodes = Integer.parseInt(args[++i]);
            }
        }

        List<String> failures = new ArrayList<>();
        int passed = 0;
        int total = 0;

        for (Map.Entry<String, EnvSpec> entry : SPECS.entrySet()) {
            String envId = entry.getKey();
            EnvSpec spec = entry.getValue();
            if (!only.isEmpty() && !only.contains(envId)) {
                continue;
            }

            Path json = refDir.resolve(envId.replace("/", "__") + "__" + spec.algo + ".json");
            if (!Files.exists(json)) {
                System.out.printf("  SKIP %-28s (no reference file)%n", envId);
                continue;
            }

            total++;
            double[][] pyCurves = readReference(json);
            if (pyCurves.length == 0) {
                failures.add(envId + ": reference contains no runs");
                continue;
            }

            double[][] javaCurves = new double[seeds][];
            for (int seed = 0; seed < seeds; seed++) {
                javaCurves[seed] = trainOnce(spec, seed, timesteps, evalEvery, nEvalEpisodes);
            }

            Verdict v = compare(pyCurves, javaCurves);
            boolean ok = v.ok;
            System.out.printf("  %-4s %-28s %-4s  mean %.2f/%.2f  std %.2f/%.2f  "
                            + "auc %.2f/%.2f  r=%.3f  conv %d/%d%n",
                    ok ? "OK" : "FAIL", envId, spec.algo,
                    v.pyMean, v.javaMean, v.pyStd, v.javaStd,
                    v.pyAuc, v.javaAuc, v.pearson,
                    v.pyConvergence, v.javaConvergence);
            if (!ok) {
                for (String reason : v.reasons) {
                    failures.add(envId + ": " + reason);
                }
            } else {
                passed++;
            }
        }

        System.out.println();
        System.out.printf("Training-curve parity: %d passed, %d failed%n",
                passed, failures.size());
        for (String f : failures) {
            System.out.println("  - " + f);
        }
        System.exit(failures.isEmpty() ? 0 : 1);
    }

    // ── the training instances ─────────────────────────────────────────────

    /** The description of one training instance. */
    private static final class EnvSpec {
        /** The algorithm to use. */
        final String algo;
        /** The environment factory. */
        final java.util.function.Supplier<Env<?, ?>> factory;
        /** Whether the action space is continuous. */
        final boolean continuous;

        EnvSpec(String algo, java.util.function.Supplier<Env<?, ?>> factory,
                boolean continuous) {
            this.algo = algo;
            this.factory = factory;
            this.continuous = continuous;
        }
    }

    /** The 30 instances of the master plan §7.3. */
    private static final Map<String, EnvSpec> SPECS = new LinkedHashMap<>();

    static {
        // --- discrete action spaces (PPO) ---
        SPECS.put("CartPole-v1",
                new EnvSpec("PPO", () -> new CartPoleEnv(null), false));
        SPECS.put("FrozenLake-v1",
                new EnvSpec("PPO", () -> new FrozenLakeEnv(null, "4x4", true), false));
        SPECS.put("FrozenLake8x8-v1",
                new EnvSpec("PPO", () -> new FrozenLakeEnv(null, "8x8", true), false));
        SPECS.put("CliffWalking-v1",
                new EnvSpec("PPO", () -> new CliffWalkingEnv(null, false), false));
        SPECS.put("Taxi-v4",
                new EnvSpec("PPO", () -> new TaxiEnv(null), false));
        SPECS.put("Blackjack-v1",
                new EnvSpec("PPO", () -> new BlackjackEnv(null, false, false), false));

        // --- continuous action spaces (SAC) ---
        SPECS.put("Pendulum-v1",
                new EnvSpec("SAC", () -> new PendulumEnv(null, 200, null), true));
        SPECS.put("MountainCar-v0",
                new EnvSpec("SAC", () -> new MountainCarEnv(null, 200, null), true));
        SPECS.put("MountainCarContinuous-v0",
                new EnvSpec("SAC", () -> new ContinuousMountainCarEnv(null, 200, null), true));
        SPECS.put("Acrobot-v1",
                new EnvSpec("SAC", () -> new AcrobotEnv(null, 500, null), true));
        SPECS.put("HalfCheetah-v4",
                new EnvSpec("SAC", () -> new HalfCheetahEnv(null, null), true));
        SPECS.put("Hopper-v4",
                new EnvSpec("SAC", () -> new HopperEnv(null, null), true));
        SPECS.put("Walker2d-v4",
                new EnvSpec("SAC", () -> new Walker2dEnv(null, null), true));
        SPECS.put("Ant-v4",
                new EnvSpec("SAC", () -> new AntEnv(null, null), true));
        SPECS.put("Swimmer-v4",
                new EnvSpec("SAC", () -> new SwimmerEnv(null, null), true));
        SPECS.put("Reacher-v4",
                new EnvSpec("SAC", () -> new ReacherEnv(null, null), true));
        SPECS.put("InvertedPendulum-v4",
                new EnvSpec("SAC", () -> new InvertedPendulumEnv(null, null), true));
        SPECS.put("InvertedDoublePendulum-v4",
                new EnvSpec("SAC", () -> new InvertedDoublePendulumEnv(null, null), true));
    }

    // ── the training loop ──────────────────────────────────────────────────

    /**
     * Train one model and return its learning curve.
     *
     * @param spec         the instance description
     * @param seed         the training seed
     * @param timesteps    the total number of training timesteps
     * @param evalEvery    the evaluation interval in timesteps
     * @param nEvalEpisodes the number of evaluation episodes
     * @return the curve, starting at timestep 0
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static double[] trainOnce(EnvSpec spec, int seed, int timesteps,
                                      int evalEvery, int nEvalEpisodes) {
        Env<?, ?> raw = spec.factory.get();
        VecEnv env;
        if (spec.continuous) {
            env = VecEnvFactory.fromContinuousEnv((Env<float[], float[]>) raw);
        } else {
            env = VecEnvFactory.fromDiscreteEnv((Env<float[], Integer>) raw);
        }

        try {
            BaseAlgorithm model;
            if ("PPO".equals(spec.algo)) {
                model = new PPO("MlpPolicy", env,
                        3e-4f, 2048, 64, 10,
                        0.99f, 0.95f, 0.2f,
                        null, true, 0.0f, 0.5f, 0.5f,
                        null, seed,
                        new org.bytedeco.pytorch.Device(
                                org.bytedeco.pytorch.global.torch.DeviceType.CPU), 0);
            } else {
                model = new SAC("MlpPolicy", env,
                        3e-4f, 100_000, 64, 0.005f, 0.99f, 1, 1,
                        0.0f, -1.0f, 1,
                        seed,
                        new org.bytedeco.pytorch.Device(
                                org.bytedeco.pytorch.global.torch.DeviceType.CPU), 0);
            }

            List<Double> curve = new ArrayList<>();
            curve.add(evaluate(model, env, nEvalEpisodes));

            int done = 0;
            while (done < timesteps) {
                int chunk = Math.min(evalEvery, timesteps - done);
                model.learn(chunk, null, 0, done == 0);
                done += chunk;
                curve.add(evaluate(model, env, nEvalEpisodes));
            }

            double[] out = new double[curve.size()];
            for (int i = 0; i < out.length; i++) {
                out[i] = curve.get(i);
            }
            return out;
        } finally {
            env.close();
        }
    }

    /**
     * Evaluate a model deterministically.
     *
     * @param model         the trained model
     * @param env           the vectorized environment
     * @param nEvalEpisodes the number of episodes
     * @return the mean return
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static double evaluate(BaseAlgorithm model, VecEnv env, int nEvalEpisodes) {
        double total = 0.0;
        for (int episode = 0; episode < nEvalEpisodes; episode++) {
            Tensor[] obsArr = env.reset();
            Tensor obs = obsArr[0];
            boolean done = false;
            int steps = 0;
            while (!done && steps < 10_000) {
                Prediction pred = model.predict(obs, true);
                StepResult<Tensor>[] results = env.step(new Tensor[]{pred.action()});
                StepResult<Tensor> r = results[0];
                obs = r.observation();
                total += r.reward();
                done = r.terminated() || r.truncated();
                steps++;
            }
        }
        return total / nEvalEpisodes;
    }

    // ── the statistical comparison ─────────────────────────────────────────

    /** The outcome of one comparison. */
    private static final class Verdict {
        /** The Python final-return mean. */
        double pyMean;
        /** The Java final-return mean. */
        double javaMean;
        /** The Python final-return standard deviation. */
        double pyStd;
        /** The Java final-return standard deviation. */
        double javaStd;
        /** The Python area under the curve. */
        double pyAuc;
        /** The Java area under the curve. */
        double javaAuc;
        /** The Pearson correlation of the mean curves. */
        double pearson;
        /** The Python convergence step. */
        int pyConvergence;
        /** The Java convergence step. */
        int javaConvergence;
        /** Whether every criterion passed. */
        boolean ok = true;
        /** The reasons the comparison failed. */
        final List<String> reasons = new ArrayList<>();
    }

    /**
     * Compare two sets of learning curves against the criteria of §7.2.
     *
     * @param pyCurves  the Python curves
     * @param javaCurves the Java curves
     * @return the verdict
     */
    private static Verdict compare(double[][] pyCurves, double[][] javaCurves) {
        Verdict v = new Verdict();
        v.pyMean = mean(finalReturns(pyCurves));
        v.javaMean = mean(finalReturns(javaCurves));
        v.pyStd = std(finalReturns(pyCurves));
        v.javaStd = std(finalReturns(javaCurves));
        v.pyAuc = auc(meanCurve(pyCurves));
        v.javaAuc = auc(meanCurve(javaCurves));
        v.pearson = pearson(meanCurve(pyCurves), meanCurve(javaCurves));
        v.pyConvergence = convergenceStep(meanCurve(pyCurves));
        v.javaConvergence = convergenceStep(meanCurve(javaCurves));

        double meanTol = MEAN_REL_TOL * Math.abs(v.pyMean) + MEAN_ABS_TOL * v.pyStd;
        if (Math.abs(v.javaMean - v.pyMean) > meanTol) {
            v.ok = false;
            v.reasons.add(String.format("final-return mean %.3f vs %.3f (tol %.3f)",
                    v.javaMean, v.pyMean, meanTol));
        }

        double stdTol = STD_REL_TOL * (v.javaStd + v.pyStd) + STD_ABS_TOL;
        if (Math.abs(v.javaStd - v.pyStd) > stdTol) {
            v.ok = false;
            v.reasons.add(String.format("final-return std %.3f vs %.3f (tol %.3f)",
                    v.javaStd, v.pyStd, stdTol));
        }

        double aucTol = AUC_REL_TOL * Math.max(Math.abs(v.pyAuc), 1e-9);
        if (Math.abs(v.javaAuc - v.pyAuc) > aucTol) {
            v.ok = false;
            v.reasons.add(String.format("AUC %.3f vs %.3f (tol %.3f)",
                    v.javaAuc, v.pyAuc, aucTol));
        }

        double convTol = CONVERGENCE_REL_TOL * Math.max(v.pyConvergence, 1);
        if (Math.abs(v.javaConvergence - v.pyConvergence) > convTol) {
            v.ok = false;
            v.reasons.add(String.format("convergence step %d vs %d (tol %.1f)",
                    v.javaConvergence, v.pyConvergence, convTol));
        }

        if (v.pearson < PEARSON_FLOOR) {
            v.ok = false;
            v.reasons.add(String.format("Pearson r %.3f < %.2f", v.pearson, PEARSON_FLOOR));
        }

        return v;
    }

    /**
     * Read the reference curves from the Python-generated JSON.
     *
     * @param json the reference file
     * @return one curve per seed
     * @throws IOException if the file cannot be read
     */
    private static double[][] readReference(Path json) throws IOException {
        String text = new String(Files.readAllBytes(json), StandardCharsets.UTF_8);
        List<double[]> curves = new ArrayList<>();

        // The generator writes a compact JSON document; a small hand-rolled
        // parser keeps the sample free of extra dependencies.
        int idx = 0;
        while (true) {
            int c = text.indexOf("\"curve\"", idx);
            if (c < 0) {
                break;
            }
            int lb = text.indexOf('[', c);
            int rb = text.indexOf(']', lb);
            String body = text.substring(lb + 1, rb).trim();
            if (!body.isEmpty()) {
                String[] parts = body.split(",");
                double[] curve = new double[parts.length];
                for (int i = 0; i < parts.length; i++) {
                    curve[i] = Double.parseDouble(parts[i].trim());
                }
                curves.add(curve);
            }
            idx = rb + 1;
        }
        return curves.toArray(new double[0][]);
    }

    /**
     * @param curves the curves
     * @return the final return of every curve
     */
    private static double[] finalReturns(double[][] curves) {
        double[] out = new double[curves.length];
        for (int i = 0; i < curves.length; i++) {
            out[i] = curves[i][curves[i].length - 1];
        }
        return out;
    }

    /**
     * @param curves the curves
     * @return the element-wise mean curve
     */
    private static double[] meanCurve(double[][] curves) {
        int n = curves[0].length;
        double[] out = new double[n];
        for (double[] c : curves) {
            for (int i = 0; i < n; i++) {
                out[i] += c[i];
            }
        }
        for (int i = 0; i < n; i++) {
            out[i] /= curves.length;
        }
        return out;
    }

    /**
     * @param values the values
     * @return their mean
     */
    private static double mean(double[] values) {
        double s = 0;
        for (double v : values) {
            s += v;
        }
        return values.length == 0 ? 0 : s / values.length;
    }

    /**
     * @param values the values
     * @return their population standard deviation
     */
    private static double std(double[] values) {
        double m = mean(values);
        double s = 0;
        for (double v : values) {
            s += (v - m) * (v - m);
        }
        return values.length == 0 ? 0 : Math.sqrt(s / values.length);
    }

    /**
     * @param curve the curve
     * @return the area under the curve
     */
    private static double auc(double[] curve) {
        double s = 0;
        for (int i = 1; i < curve.length; i++) {
            s += 0.5 * (curve[i] + curve[i - 1]);
        }
        return s;
    }

    /**
     * The index at which the curve first reaches 90 % of its final value.
     *
     * @param curve the curve
     * @return the convergence step
     */
    private static int convergenceStep(double[] curve) {
        double target = 0.9 * curve[curve.length - 1];
        for (int i = 0; i < curve.length; i++) {
            if (curve[i] >= target) {
                return i;
            }
        }
        return curve.length - 1;
    }

    /**
     * @param a the first series
     * @param b the second series
     * @return the Pearson correlation coefficient
     */
    private static double pearson(double[] a, double[] b) {
        int n = Math.min(a.length, b.length);
        if (n < 2) {
            return 0;
        }
        double ma = 0;
        double mb = 0;
        for (int i = 0; i < n; i++) {
            ma += a[i];
            mb += b[i];
        }
        ma /= n;
        mb /= n;
        double num = 0;
        double da = 0;
        double db = 0;
        for (int i = 0; i < n; i++) {
            double x = a[i] - ma;
            double y = b[i] - mb;
            num += x * y;
            da += x * x;
            db += y * y;
        }
        double den = Math.sqrt(da * db);
        return den == 0 ? 0 : num / den;
    }
}
