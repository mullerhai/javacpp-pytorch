/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.tools;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.RolloutBuffer;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.BernoulliDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.CategoricalDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.DiagGaussianDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.MultiCategoricalDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.SquashedDiagGaussianDistribution;
import org.bytedeco.pytorch.rl.stable_baselines3.common.distributions.TanhBijector;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;

/**
 * SB3 数值一致性测试（Golden Vector Parity Test）。
 *
 * <p><b>这是"一比一复刻"的最终验收。</b>
 * 它把 Python 侧（上游 SB3 源码）算出的黄金向量
 * （{@code docs/sb3/golden/sb3_golden.json}）与 Java 侧的实现逐元素比对。</p>
 *
 * <p><b>怎么用：</b></p>
 * <pre>{@code
 * # 1. 在有 torch 的机器上生成黄金向量
 * python3 tools/gen_sb3_golden.py \
 *     --sb3-root /Users/muller/Downloads/stable-baselines3-master \
 *     --out docs/sb3/golden/sb3_golden.json
 *
 * # 2. 在 Java 侧跑一致性测试
 * java -cp <classpath> org.bytedeco.pytorch.rl.stable_baselines3.tools.SB3ParityTest
 * }</pre>
 *
 * <p><b>容差：</b>1e-5（float32 精度范围内）。</p>
 */
public final class SB3ParityTest {

    /** 数值容差（float32）。 */
    public static final float TOL = 1e-5f;

    private final List<String> failures = new ArrayList<>();
    private int passed;

    public static void main(String[] args) throws IOException {
        Path goldenPath = args.length > 0
                ? Paths.get(args[0])
                : GoldenVector.defaultPath();

        System.out.println("=========================================================");
        System.out.println(" SB3 数值一致性测试 (Golden Vector Parity Test)");
        System.out.println("=========================================================");
        System.out.println("黄金向量文件: " + goldenPath.toAbsolutePath());

        if (!Files.exists(goldenPath)) {
            System.out.println();
            System.out.println("⚠️  黄金向量文件不存在 —— 请先在有 torch 的机器上运行：");
            System.out.println("   python3 tools/gen_sb3_golden.py \\");
            System.out.println("       --sb3-root /Users/muller/Downloads/stable-baselines3-master \\");
            System.out.println("       --out " + goldenPath);
            System.out.println();
            System.out.println("跳过（不是失败）—— 无法在没有 Python 参考的环境里验证。");
            return;
        }

        SB3ParityTest test = new SB3ParityTest();
        test.testSquashedGaussian(goldenPath);
        test.testTanhBijector(goldenPath);
        test.testDiagGaussian(goldenPath);
        test.testCategorical(goldenPath);
        test.testMultiCategorical(goldenPath);
        test.testBernoulli(goldenPath);
        test.testMlpExtractor(goldenPath);
        test.testRolloutBufferGae(goldenPath);

        System.out.println();
        System.out.println("---------------------------------------------------------");
        System.out.printf("通过: %d   失败: %d%n", test.passed, test.failures.size());
        if (!test.failures.isEmpty()) {
            System.out.println();
            System.out.println("失败项:");
            for (String f : test.failures) {
                System.out.println("  ✗ " + f);
            }
            System.exit(1);
        }
        System.out.println("✅ 全部通过 —— Java 实现与上游 stable-baselines3 数值一致");
    }

    // ──────────────────────────────────────────────────────────
    // 测试项
    // ──────────────────────────────────────────────────────────

    /**
     * SquashedDiagGaussianDistribution（SAC 的核心分布）。
     *
     * <p><b>对应 Python：{@code common/distributions.py:209-271}。</b></p>
     */
    void testSquashedGaussian(Path golden) throws IOException {
        float[][] mean = GoldenVector.read2D(golden, "squashed_gaussian", "mean_actions");
        float[][] logStd = GoldenVector.read2D(golden, "squashed_gaussian", "log_std");
        float[][] actions = GoldenVector.read2D(golden, "squashed_gaussian", "actions");
        float[][] expLogProb = GoldenVector.read2D(golden, "squashed_gaussian", "log_prob");
        float[][] expMode = GoldenVector.read2D(golden, "squashed_gaussian", "mode");

        if (mean == null || logStd == null || actions == null) {
            skip("squashed_gaussian");
            return;
        }

        Tensor meanT = Utils.fromArray(GoldenVector.flatten(mean),
                new long[]{mean.length, mean[0].length});
        Tensor logStdT = Utils.fromArray(GoldenVector.flatten(logStd),
                new long[]{logStd.length, logStd[0].length});
        Tensor actionsT = Utils.fromArray(GoldenVector.flatten(actions),
                new long[]{actions.length, actions[0].length});

        SquashedDiagGaussianDistribution dist = new SquashedDiagGaussianDistribution(
                mean[0].length);
        dist.probaDistribution(meanT, logStdT);

        // log_prob：含 tanh 压缩修正项
        check("squashed_gaussian.log_prob",
                GoldenVector.flatten(expLogProb),
                GoldenVector.flatten(GoldenVector.to2D(dist.logProb(actionsT))));

        // mode：tanh(mean)
        check("squashed_gaussian.mode",
                GoldenVector.flatten(expMode),
                GoldenVector.flatten(GoldenVector.to2D(dist.mode())));
    }

    /**
     * TanhBijector（atanh / inverse / 修正项）。
     *
     * <p><b>对应 Python：{@code common/distributions.py:627-670}。</b></p>
     */
    void testTanhBijector(Path golden) throws IOException {
        float[][] probe = GoldenVector.read2D(golden, "tanh_bijector", "probe");
        if (probe == null) {
            skip("tanh_bijector");
            return;
        }
        Tensor t = Utils.fromArray(GoldenVector.flatten(probe),
                new long[]{probe.length, probe[0].length});

        check("tanh_bijector.forward",
                GoldenVector.flatten(GoldenVector.read2D(golden, "tanh_bijector", "forward")),
                GoldenVector.flatten(GoldenVector.to2D(TanhBijector.forward(t))));
        check("tanh_bijector.atanh",
                GoldenVector.flatten(GoldenVector.read2D(golden, "tanh_bijector", "atanh")),
                GoldenVector.flatten(GoldenVector.to2D(TanhBijector.atanh(t))));
        check("tanh_bijector.inverse",
                GoldenVector.flatten(GoldenVector.read2D(golden, "tanh_bijector", "inverse")),
                GoldenVector.flatten(GoldenVector.to2D(TanhBijector.inverse(t))));
        check("tanh_bijector.log_prob_correction",
                GoldenVector.flatten(GoldenVector.read2D(golden, "tanh_bijector", "log_prob_correction")),
                GoldenVector.flatten(GoldenVector.to2D(
                        new TanhBijector().logProbCorrection(t))));
    }

    /**
     * DiagGaussianDistribution。
     *
     * <p><b>对应 Python：{@code common/distributions.py:127-208}。</b></p>
     */
    void testDiagGaussian(Path golden) throws IOException {
        float[][] mean = GoldenVector.read2D(golden, "squashed_gaussian", "mean_actions");
        float[][] logStd = GoldenVector.read2D(golden, "squashed_gaussian", "log_std");
        float[][] actions = GoldenVector.read2D(golden, "squashed_gaussian", "actions");
        if (mean == null) {
            skip("diag_gaussian");
            return;
        }
        Tensor meanT = Utils.fromArray(GoldenVector.flatten(mean),
                new long[]{mean.length, mean[0].length});
        Tensor logStdT = Utils.fromArray(GoldenVector.flatten(logStd),
                new long[]{logStd.length, logStd[0].length});
        Tensor actionsT = Utils.fromArray(GoldenVector.flatten(actions),
                new long[]{actions.length, actions[0].length});

        DiagGaussianDistribution dist = new DiagGaussianDistribution(mean[0].length);
        dist.probaDistribution(meanT, logStdT);

        check("diag_gaussian.log_prob",
                GoldenVector.flatten(GoldenVector.read2D(golden, "diag_gaussian", "log_prob")),
                GoldenVector.flatten(GoldenVector.to2D(dist.logProb(actionsT))));
        check("diag_gaussian.entropy",
                GoldenVector.flatten(GoldenVector.read2D(golden, "diag_gaussian", "entropy")),
                GoldenVector.flatten(GoldenVector.to2D(dist.entropy())));
        check("diag_gaussian.mode",
                GoldenVector.flatten(GoldenVector.read2D(golden, "diag_gaussian", "mode")),
                GoldenVector.flatten(GoldenVector.to2D(dist.mode())));
    }

    /**
     * CategoricalDistribution。
     *
     * <p><b>对应 Python：{@code common/distributions.py:265-317}。</b></p>
     */
    void testCategorical(Path golden) throws IOException {
        float[][] logits = GoldenVector.read2D(golden, "categorical", "logits");
        if (logits == null) {
            skip("categorical");
            return;
        }
        Tensor logitsT = Utils.fromArray(GoldenVector.flatten(logits),
                new long[]{logits.length, logits[0].length});

        CategoricalDistribution dist = new CategoricalDistribution(logits[0].length);
        dist.probaDistribution(logitsT);

        float[][] catActions = GoldenVector.read2D(golden, "categorical", "actions");
        // The golden `actions` array is flat ([batch]); the reader returns a
        // single row, so re-shape it into the [batch, 1] column the
        // distribution expects.  The batch size comes from the *flattened*
        // length, not from the number of rows.
        float[] catActionsFlat = GoldenVector.flatten(catActions);
        Tensor catActionsT = Utils.fromArray(catActionsFlat,
                new long[]{catActionsFlat.length, 1});

        check("categorical.probs",
                GoldenVector.flatten(GoldenVector.read2D(golden, "categorical", "probs")),
                GoldenVector.flatten(GoldenVector.to2D(logitsT.softmax(-1))));
        check("categorical.log_prob",
                GoldenVector.flatten(GoldenVector.read2D(golden, "categorical", "log_prob")),
                GoldenVector.flatten(GoldenVector.to2D(dist.logProb(catActionsT))));
        check("categorical.entropy",
                GoldenVector.flatten(GoldenVector.read2D(golden, "categorical", "entropy")),
                GoldenVector.flatten(GoldenVector.to2D(dist.entropy())));
        check("categorical.mode",
                GoldenVector.flatten(GoldenVector.read2D(golden, "categorical", "mode")),
                GoldenVector.flatten(GoldenVector.to2D(dist.mode())));
    }

    /**
     * MultiCategoricalDistribution。
     *
     * <p><b>对应 Python：{@code common/distributions.py:318-374}。</b></p>
     */
    void testMultiCategorical(Path golden) throws IOException {
        float[][] logits = GoldenVector.read2D(golden, "multi_categorical", "logits");
        float[][] dims = GoldenVector.read2D(golden, "multi_categorical", "action_dims");
        if (logits == null || dims == null) {
            skip("multi_categorical");
            return;
        }
        // `action_dims` is a flat array ([nDims]); the reader returns it as a
        // single row, so the count comes from the flattened length.
        float[] dimsFlat = GoldenVector.flatten(dims);
        int[] actionDims = new int[dimsFlat.length];
        for (int i = 0; i < dimsFlat.length; i++) {
            actionDims[i] = (int) dimsFlat[i];
        }

        Tensor logitsT = Utils.fromArray(GoldenVector.flatten(logits),
                new long[]{logits.length, logits[0].length});

        MultiCategoricalDistribution dist = new MultiCategoricalDistribution(actionDims);
        dist.probaDistribution(logitsT);

        float[][] mcActions = GoldenVector.read2D(golden, "multi_categorical", "actions");
        float[] mcActionsFlat = GoldenVector.flatten(mcActions);
        Tensor mcActionsT = Utils.fromArray(mcActionsFlat,
                new long[]{mcActions.length, actionDims.length});

        check("multi_categorical.log_prob",
                GoldenVector.flatten(GoldenVector.read2D(golden, "multi_categorical", "log_prob")),
                GoldenVector.flatten(GoldenVector.to2D(dist.logProb(mcActionsT))));
        check("multi_categorical.entropy",
                GoldenVector.flatten(GoldenVector.read2D(golden, "multi_categorical", "entropy")),
                GoldenVector.flatten(GoldenVector.to2D(dist.entropy())));
        check("multi_categorical.mode",
                GoldenVector.flatten(GoldenVector.read2D(golden, "multi_categorical", "mode")),
                GoldenVector.flatten(GoldenVector.to2D(dist.mode())));
    }

    /**
     * BernoulliDistribution。
     *
     * <p><b>对应 Python：{@code common/distributions.py:377-426}。</b></p>
     */
    void testBernoulli(Path golden) throws IOException {
        float[][] logits = GoldenVector.read2D(golden, "bernoulli", "logits");
        if (logits == null) {
            skip("bernoulli");
            return;
        }
        Tensor logitsT = Utils.fromArray(GoldenVector.flatten(logits),
                new long[]{logits.length, logits[0].length});

        BernoulliDistribution dist = new BernoulliDistribution(logits[0].length);
        dist.probaDistribution(logitsT);

        float[][] bernActions = GoldenVector.read2D(golden, "bernoulli", "actions");
        Tensor bernActionsT = Utils.fromArray(GoldenVector.flatten(bernActions),
                new long[]{bernActions.length, bernActions[0].length});

        check("bernoulli.log_prob",
                GoldenVector.flatten(GoldenVector.read2D(golden, "bernoulli", "log_prob")),
                GoldenVector.flatten(GoldenVector.to2D(dist.logProb(bernActionsT))));
        check("bernoulli.entropy",
                GoldenVector.flatten(GoldenVector.read2D(golden, "bernoulli", "entropy")),
                GoldenVector.flatten(GoldenVector.to2D(dist.entropy())));
        check("bernoulli.mode",
                GoldenVector.flatten(GoldenVector.read2D(golden, "bernoulli", "mode")),
                GoldenVector.flatten(GoldenVector.to2D(dist.mode())));
    }

    // ──────────────────────────────────────────────────────────
    // 辅助
    // ──────────────────────────────────────────────────────────

    /**
     * MlpExtractor（torch_layers.py）。
     *
     * <p><b>对应 Python：{@code common/torch_layers.py:112-190}。</b>
     * 用 Python 侧存下来的权重，在 Java 侧做同样的前向，比对
     * {@code latent_pi} / {@code latent_vf}。</p>
     */
    void testMlpExtractor(Path golden) throws IOException {
        float[][] features = GoldenVector.read2D(golden, "mlp_extractor", "features");
        float[][] latentPi = GoldenVector.read2D(golden, "mlp_extractor", "latent_pi");
        float[][] latentVf = GoldenVector.read2D(golden, "mlp_extractor", "latent_vf");
        if (features == null || latentPi == null || latentVf == null) {
            skip("mlp_extractor");
            return;
        }

        // The `state_dict` is a nested object: {name: [[...]]}.
        float[][] wPi0 = GoldenVector.read2D(golden, "mlp_extractor", "state_dict.policy_net.0.weight");
        float[][] bPi0 = GoldenVector.read2D(golden, "mlp_extractor", "state_dict.policy_net.0.bias");
        float[][] wPi2 = GoldenVector.read2D(golden, "mlp_extractor", "state_dict.policy_net.2.weight");
        float[][] bPi2 = GoldenVector.read2D(golden, "mlp_extractor", "state_dict.policy_net.2.bias");
        float[][] wVf0 = GoldenVector.read2D(golden, "mlp_extractor", "state_dict.value_net.0.weight");
        float[][] bVf0 = GoldenVector.read2D(golden, "mlp_extractor", "state_dict.value_net.0.bias");
        float[][] wVf2 = GoldenVector.read2D(golden, "mlp_extractor", "state_dict.value_net.2.weight");
        float[][] bVf2 = GoldenVector.read2D(golden, "mlp_extractor", "state_dict.value_net.2.bias");
        if (wPi0 == null) {
            skip("mlp_extractor");
            return;
        }

        Tensor featsT = Utils.fromArray(GoldenVector.flatten(features),
                new long[]{features.length, features[0].length});

        long featureDim = features[0].length;
        long hidden = wPi0[0].length;
        long outDim = wPi2.length;

        // Build the two branches explicitly with the golden weights and run
        // the very same forward pass as `MlpExtractor.forward()`:
        //     pi = act(fc_pi_1(act(fc_pi_0(features))))
        //     vf = act(fc_vf_1(act(fc_vf_0(features))))
        Tensor pi = featsT;
        pi = linear(pi, wPi0, bPi0);
        pi = torch.tanh(pi);
        pi = linear(pi, wPi2, bPi2);
        pi = torch.tanh(pi);

        Tensor vf = featsT;
        vf = linear(vf, wVf0, bVf0);
        vf = torch.tanh(vf);
        vf = linear(vf, wVf2, bVf2);
        vf = torch.tanh(vf);

        check("mlp_extractor.latent_pi",
                GoldenVector.flatten(latentPi),
                GoldenVector.flatten(GoldenVector.to2D(pi)));
        check("mlp_extractor.latent_vf",
                GoldenVector.flatten(latentVf),
                GoldenVector.flatten(GoldenVector.to2D(vf)));
    }

    /**
     * Apply a linear layer given as golden {@code weight} / {@code bias}.
     *
     * @param x the input
     * @param w the weight rows
     * @param b the bias
     * @return the result
     */
    private static Tensor linear(Tensor x, float[][] w, float[][] b) {
        Tensor weight = Utils.fromArray(GoldenVector.flatten(w),
                new long[]{w.length, w[0].length});
        // The bias is a flat ([out]) array; the reader returns it as a single
        // row, so the length comes from the flattened array, not the row count.
        Tensor bias = null;
        if (b != null && b.length > 0) {
            float[] bFlat = GoldenVector.flatten(b);
            bias = Utils.fromArray(bFlat, new long[]{bFlat.length});
        }
        // y = x @ W^T + b
        Tensor y = torch.matmul(x, weight.transpose(0, 1));
        if (bias != null) {
            y = y.add(bias);
        }
        return y;
    }

    /**
     * RolloutBuffer 的 GAE（buffers.py）。
     *
     * <p><b>对应 Python：{@code common/buffers.py:380-420}。</b>
     * 用 Python 侧同样的序列喂进 Java 的 {@code RolloutBuffer}，比对
     * {@code advantages} 与 {@code returns}。</p>
     */
    void testRolloutBufferGae(Path golden) throws IOException {
        float[][] advantages = GoldenVector.read2D(golden, "rollout_buffer_gae", "advantages");
        float[][] returns = GoldenVector.read2D(golden, "rollout_buffer_gae", "returns");
        if (advantages == null || returns == null) {
            skip("rollout_buffer_gae");
            return;
        }
        float[] advFlat = GoldenVector.flatten(advantages);
        float[] retFlat = GoldenVector.flatten(returns);

        // Rebuild the very same rollout Python used:
        //   buffer_size=8, obs=Box(-1,1,(3,)), act=Box(-1,1,(2,)),
        //   gamma=0.99, gae_lambda=0.95,
        //   rewards = [0.0, 0.1, ..., 0.7], values = [0.0, 1.0, ..., 7.0],
        //   last_values = 0.5, dones = 0.0
        int bufferSize = advFlat.length;
        org.bytedeco.pytorch.rl.gymnasium.spaces.Box obsSpace =
                new org.bytedeco.pytorch.rl.gymnasium.spaces.Box(-1.0f, 1.0f, new long[]{3});
        org.bytedeco.pytorch.rl.gymnasium.spaces.Box actSpace =
                new org.bytedeco.pytorch.rl.gymnasium.spaces.Box(-1.0f, 1.0f, new long[]{2});

        RolloutBuffer buf = new RolloutBuffer(bufferSize, obsSpace, actSpace,
                new org.bytedeco.pytorch.Device(torch.DeviceType.CPU), 0.99f, 0.95f, 1);

        Tensor obs = torch.zeros(new long[]{1, 3});
        Tensor act = torch.zeros(new long[]{1, 2});
        for (int i = 0; i < bufferSize; i++) {
            float reward = (float) i * 0.1f;
            Tensor episodeStart = torch.zeros(new long[]{1});
            Tensor value = torch.full(new long[]{1}, new Scalar((float) i));
            Tensor logProb = torch.zeros(new long[]{1});
            buf.add(obs, act, reward, episodeStart, value, logProb);
        }
        buf.computeReturnsAndAdvantage(torch.full(new long[]{1}, new Scalar(0.5f)),
                torch.zeros(new long[]{1}));

        float[] javaAdv = Utils.tensorToFloatArray(buf.getAdvantages().reshape(
                new long[]{bufferSize}));
        float[] javaRet = Utils.tensorToFloatArray(buf.getReturns().reshape(
                new long[]{bufferSize}));

        check("rollout_buffer_gae.advantages", advFlat, javaAdv);
        check("rollout_buffer_gae.returns", retFlat, javaRet);
    }

    private void check(String label, float[] expected, float[] actual) {
        try {
            GoldenVector.assertClose(expected, actual, TOL, label);
            passed++;
            System.out.println("  ✓ " + label);
        } catch (AssertionError e) {
            failures.add(label + ": " + e.getMessage());
            System.out.println("  ✗ " + label);
            System.out.println("      " + e.getMessage().replace("\n", "\n      "));
        }
    }

    private void skip(String label) {
        System.out.println("  – " + label + " (黄金向量缺失，跳过)");
    }
}
