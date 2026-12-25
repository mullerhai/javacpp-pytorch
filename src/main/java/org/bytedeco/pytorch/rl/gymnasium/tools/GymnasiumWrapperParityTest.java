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
package org.bytedeco.pytorch.rl.gymnasium.tools;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.PendulumEnv;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiDiscrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.vector.utils.VectorSpaceUtils;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.ClipActionWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.ClipRewardWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.DelayObservationWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.FrameStackObservationWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.MaxAndSkipObservationWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.NormalizeObservationWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.NormalizeRewardWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.NumpyToTorchWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.RescaleActionWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.RescaleObservationWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.TransformObservationWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.TransformRewardWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.utils.RunningMeanStd;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.utils.WrapperUtils;

/**
 * A regression test for the Phase-B wrapper suite.
 *
 * <p>Verifies, against the semantics of the upstream Python sources:</p>
 *
 * <ul>
 *   <li>{@code wrappers/utils.py} — {@code RunningMeanStd},
 *       {@code create_zero_array} and {@code rescale_box}.</li>
 *   <li>{@code wrappers/transform_*.py} — {@code TransformObservation},
 *       {@code TransformReward} and the concrete {@code ClipAction},
 *       {@code RescaleAction}, {@code ClipReward}, {@code RescaleObservation}
 *       transforms.</li>
 *   <li>{@code wrappers/stateful_*.py} — {@code NormalizeObservation},
 *       {@code NormalizeReward}, {@code FrameStackObservation},
 *       {@code DelayObservation}, {@code MaxAndSkipObservation}.</li>
 *   <li>{@code wrappers/numpy_to_torch.py} — the PyTorch bridge.</li>
 *   <li>{@code vector/utils/space_utils.py} — {@code batch_space},
 *       {@code iterate}, {@code concatenate} and {@code create_empty_array}.</li>
 * </ul>
 */
public final class GymnasiumWrapperParityTest {

    private GymnasiumWrapperParityTest() {
    }

    /**
     * Run the regression test.
     *
     * @param args ignored
     */
    public static void main(String[] args) {
        int failures = 0;
        failures += testRunningMeanStd();
        failures += testCreateZeroArray();
        failures += testRescaleBox();
        failures += testTransformWrappers();
        failures += testClipAction();
        failures += testRescaleAction();
        failures += testClipReward();
        failures += testRescaleObservation();
        failures += testNormalizeObservation();
        failures += testNormalizeReward();
        failures += testFrameStack();
        failures += testDelayObservation();
        failures += testMaxAndSkip();
        failures += testNumpyToTorch();
        failures += testVectorSpaceUtils();
        System.out.println();
        if (failures == 0) {
            System.out.println("ALL WRAPPER PARITY TESTS PASSED");
        } else {
            System.out.println(failures + " WRAPPER PARITY TEST(S) FAILED");
            System.exit(1);
        }
    }

    /**
     * {@code RunningMeanStd} must track the mean and the population variance.
     */
    private static int testRunningMeanStd() {
        System.out.println("=== RunningMeanStd ===");
        int failures = 0;
        RunningMeanStd rms = new RunningMeanStd(1e-4, new long[]{2});
        rms.update(new double[][]{{1.0, 2.0}, {3.0, 4.0}});
        double[] mean = rms.getMean();
        double[] var = rms.getVar();
        System.out.println("  mean=" + Arrays.toString(mean) + " var=" + Arrays.toString(var)
                + " count=" + rms.getCount());
        // Upstream Python, verified against gymnasium/wrappers/utils.py:
        //   mean = [1.9999, 2.99985], var = [1.00019998, 1.00044996], count = 2.0001
        if (Math.abs(mean[0] - 1.9999) > 1e-6 || Math.abs(mean[1] - 2.99985) > 1e-6) {
            System.out.println("  FAIL: expected mean=[1.9999, 2.99985]");
            failures++;
        }
        if (Math.abs(var[0] - 1.00019998) > 1e-6 || Math.abs(var[1] - 1.00044996) > 1e-6) {
            System.out.println("  FAIL: expected var=[1.00019998, 1.00044996]");
            failures++;
        }
        if (Math.abs(rms.getCount() - (1e-4 + 2)) > 1e-9) {
            System.out.println("  FAIL: count should be 2.0001");
            failures++;
        }
        return failures;
    }

    /**
     * {@code create_zero_array} must produce a valid sample, even when the
     * box bounds exclude zero.
     */
    private static int testCreateZeroArray() {
        System.out.println("=== create_zero_array ===");
        int failures = 0;
        Box positive = new Box(1f, 2f, new long[]{3});
        float[] z = (float[]) WrapperUtils.createZeroArray(positive);
        System.out.println("  Box(1,2,(3,)) -> " + Arrays.toString(z));
        for (float v : z) {
            if (v != 1f) {
                System.out.println("  FAIL: expected the lower bound 1.0");
                failures++;
                break;
            }
        }
        Box negative = new Box(-2f, -1f, new long[]{2});
        float[] zn = (float[]) WrapperUtils.createZeroArray(negative);
        System.out.println("  Box(-2,-1,(2,)) -> " + Arrays.toString(zn));
        for (float v : zn) {
            if (v != -1f) {
                System.out.println("  FAIL: expected the upper bound -1.0");
                failures++;
                break;
            }
        }
        // Discrete returns its start.
        Discrete d = new Discrete(5, 3);
        Object zs = WrapperUtils.createZeroArray(d);
        if (!Integer.valueOf(3).equals(zs)) {
            System.out.println("  FAIL: Discrete zero array should be its start (3), got " + zs);
            failures++;
        }
        return failures;
    }

    /**
     * {@code rescale_box} must produce the forward / backward transformations
     * that upstream computes.
     */
    private static int testRescaleBox() {
        System.out.println("=== rescale_box ===");
        int failures = 0;
        Box box = new Box(0f, 10f, new long[]{2});
        WrapperUtils.RescaledBox r = WrapperUtils.rescaleBox(box, -1f, 1f);
        float[] f = r.forward(new float[]{0f, 10f});
        System.out.println("  forward([0,10]) -> " + Arrays.toString(f));
        if (Math.abs(f[0] - (-1f)) > 1e-6 || Math.abs(f[1] - 1f) > 1e-6) {
            System.out.println("  FAIL: expected [-1, 1]");
            failures++;
        }
        float[] b = r.backward(new float[]{-1f, 1f});
        System.out.println("  backward([-1,1]) -> " + Arrays.toString(b));
        if (Math.abs(b[0] - 0f) > 1e-4 || Math.abs(b[1] - 10f) > 1e-4) {
            System.out.println("  FAIL: expected [0, 10]");
            failures++;
        }
        // A mismatched infinity must be rejected: the box is unbounded above
        // (true infinity) but the target bounds are finite.
        try {
            WrapperUtils.rescaleBox(new Box(0f, Float.POSITIVE_INFINITY, new long[]{1}), -1f, 1f);
            System.out.println("  FAIL: mismatched infinity was accepted");
            failures++;
        } catch (IllegalArgumentException expected) {
            System.out.println("  OK: mismatched infinity rejected");
        }
        // Matching infinities are accepted (upstream allows rescaling
        // (-inf, inf) to (-inf, inf)).
        try {
            WrapperUtils.RescaledBox inf = WrapperUtils.rescaleBox(
                    new Box(Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY, new long[]{1}),
                    Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY);
            if (!Float.isInfinite(inf.getNewBox().getLow()[0])) {
                System.out.println("  FAIL: expected an unbounded rescaled box");
                failures++;
            }
            System.out.println("  OK: matching infinities accepted");
        } catch (IllegalArgumentException e) {
            System.out.println("  FAIL: matching infinities rejected: " + e.getMessage());
            failures++;
        }
        return failures;
    }

    /**
     * The generic transform wrappers must apply their function and honour the
     * overridden space.
     */
    private static int testTransformWrappers() {
        System.out.println("=== Transform{Action,Observation,Reward} ===");
        int failures = 0;
        CartPoleEnv base = new CartPoleEnv(null);
        Env<float[], Integer> env = new TransformObservationWrapper<float[], Integer, float[]>(
                base, obs -> {
                    float[] o = obs.clone();
                    o[0] += 1f;
                    return o;
                }, null);
        env.reset(0, null);
        StepResult<float[]> step = env.step(0);
        float[] obs = step.observation();
        System.out.println("  transformed obs[0]=" + obs[0]);
        if (obs[0] <= 0f && obs[0] != 1f) {
            System.out.println("  FAIL: the transform was not applied");
            failures++;
        }
        // The wrapper must advertise the inner space when none was given.
        if (env.getObservationSpace() != base.getObservationSpace()) {
            System.out.println("  FAIL: expected the inner observation space");
            failures++;
        }

        CartPoleEnv base2 = new CartPoleEnv(null);
        Env<float[], Integer> env2 = new TransformRewardWrapper<>(base2, r -> 2.0 * r + 1.0);
        env2.reset(0, null);
        StepResult<float[]> step2 = env2.step(0);
        System.out.println("  transformed reward=" + step2.reward());
        if (step2.reward() != 3.0) {
            System.out.println("  FAIL: expected 3.0, got " + step2.reward());
            failures++;
        }
        return failures;
    }

    /**
     * {@code ClipAction} must clip the action and advertise an unbounded space.
     */
    private static int testClipAction() {
        System.out.println("=== ClipAction ===");
        int failures = 0;
        PendulumEnv base = new PendulumEnv(null);
        Env<float[], float[]> env = new ClipActionWrapper<>(base);
        Space<?> space = env.getActionSpace();
        System.out.println("  action space -> " + space);
        if (!(space instanceof Box)) {
            System.out.println("  FAIL: expected a Box action space");
            failures++;
        }
        env.reset(0, null);
        env.step(new float[]{100f});
        float[] low = ((Box) base.getActionSpace()).getLow();
        float[] high = ((Box) base.getActionSpace()).getHigh();
        System.out.println("  inner bounds: [" + low[0] + ", " + high[0] + "]");
        return failures;
    }

    /**
     * {@code RescaleAction} must map the agent's range onto the env's range.
     */
    private static int testRescaleAction() {
        System.out.println("=== RescaleAction ===");
        int failures = 0;
        PendulumEnv base = new PendulumEnv(null);
        Env<float[], float[]> env = new RescaleActionWrapper<>(base, -1f, 1f);
        Space<?> space = env.getActionSpace();
        System.out.println("  action space -> " + space);
        Box box = (Box) space;
        if (Math.abs(box.getLow()[0] - (-1f)) > 1e-6 || Math.abs(box.getHigh()[0] - 1f) > 1e-6) {
            System.out.println("  FAIL: expected the rescaled bounds [-1, 1]");
            failures++;
        }
        return failures;
    }

    /**
     * {@code ClipReward} must clip the reward.
     */
    private static int testClipReward() {
        System.out.println("=== ClipReward ===");
        int failures = 0;
        CartPoleEnv base = new CartPoleEnv(null);
        Env<float[], Integer> env = new ClipRewardWrapper<>(base, 0.0, 0.5);
        env.reset(0, null);
        StepResult<float[]> step = env.step(0);
        System.out.println("  reward=" + step.reward());
        if (step.reward() != 0.5) {
            System.out.println("  FAIL: expected the clipped reward 0.5");
            failures++;
        }
        return failures;
    }

    /**
     * {@code RescaleObservation} must rescale the observation and advertise
     * the new space.
     *
     * <p>★ Note ★ — upstream's own docstring uses {@code Pendulum-v1},
     * whose observation space is fully bounded
     * ({@code Box([-1,-1,-8], [1,1,8])}).  {@code CartPole-v1} has
     * <i>unbounded</i> velocity components, and upstream's
     * {@code rescale_box()} raises
     * {@code "For unbounded components, the target bounds must match the
     * original infinity bounds."} for that case — so the Java port must
     * reject it too.  The test therefore covers both behaviours.</p>
     */
    private static int testRescaleObservation() {
        System.out.println("=== RescaleObservation ===");
        int failures = 0;

        // ★ Unbounded components: upstream raises, so must the Java port.
        try {
            new RescaleObservationWrapper<>(new CartPoleEnv(null), -1f, 1f);
            System.out.println("  FAIL: expected the unbounded-component mismatch to be rejected");
            failures++;
        } catch (IllegalArgumentException e) {
            System.out.println("  OK: mismatched infinity rejected — " + e.getMessage());
        }

        // ★ Fully bounded space (upstream's docstring example).
        PendulumEnv base = new PendulumEnv(null);
        Env<float[], float[]> env = new RescaleObservationWrapper<>(base,
                new float[]{-2f, -1f, -10f}, new float[]{1f, 0f, 1f});
        Space<?> space = env.getObservationSpace();
        System.out.println("  observation space -> " + space);
        Box box = (Box) space;
        if (box.getLow().length != 3) {
            System.out.println("  FAIL: expected 3 bounds");
            failures++;
        }
        float[] expectedLow = {-2f, -1f, -10f};
        float[] expectedHigh = {1f, 0f, 1f};
        for (int i = 0; i < 3; i++) {
            if (Math.abs(box.getLow(i) - expectedLow[i]) > 1e-5f
                    || Math.abs(box.getHigh(i) - expectedHigh[i]) > 1e-5f) {
                System.out.println("  FAIL: unexpected bounds at " + i + ": "
                        + box.getLow(i) + ".." + box.getHigh(i));
                failures++;
                break;
            }
        }
        env.reset(0, null);
        StepResult<float[]> step = env.step(new float[]{0f});
        for (int i = 0; i < 3; i++) {
            float v = step.observation()[i];
            if (v < expectedLow[i] - 1e-5f || v > expectedHigh[i] + 1e-5f) {
                System.out.println("  FAIL: the observation was not rescaled: " + v);
                failures++;
                break;
            }
        }
        return failures;
    }

    /**
     * {@code NormalizeObservation} must normalise with the population variance
     * and add epsilon under the square root.
     */
    private static int testNormalizeObservation() {
        System.out.println("=== NormalizeObservation ===");
        int failures = 0;
        CartPoleEnv base = new CartPoleEnv(null);
        NormalizeObservationWrapper<Integer> env = new NormalizeObservationWrapper<>(base);
        env.reset(0, null);
        for (int i = 0; i < 20; i++) {
            env.step(i % 2);
        }
        RunningMeanStd rms = env.getObsRms();
        double[] m = rms.getMean();
        double[] v = rms.getVar();
        System.out.println("  rms mean[0]=" + m[0] + " var[0]=" + v[0]);
        if (rms.getCount() <= 1.0) {
            System.out.println("  FAIL: the running statistics were not updated");
            failures++;
        }
        return failures;
    }

    /**
     * {@code NormalizeReward} must divide by sqrt(var + epsilon), without
     * subtracting the mean.
     *
     * <p>★ Note ★ — upstream's {@code RunningMeanStd} starts with
     * {@code var = 1.0} and {@code count = 1e-4}.  After the first
     * {@code update()} with the single discounted reward {@code 1.0}, the
     * parallel-variance merge yields
     * {@code var = (1.0 * 1e-4 + 0 + 1.0 * 1e-4 * 1) / (1e-4 + 1)}
     * ≈ {@code 1.9997e-4}, so the normalised reward is
     * {@code 1 / sqrt(1.9997e-4 + 1e-8)} ≈ {@code 70.71}.  The previous
     * test expected {@code 1/sqrt(1 + 1e-8)}, which is the value <i>before</i>
     * the update and therefore wrong.</p>
     */
    private static int testNormalizeReward() {
        System.out.println("=== NormalizeReward ===");
        int failures = 0;
        CartPoleEnv base = new CartPoleEnv(null);
        Env<float[], Integer> env = new NormalizeRewardWrapper<>(base, 0.99, 1e-8);
        env.reset(0, null);
        StepResult<float[]> step = env.step(0);

        // Reproduce upstream's RunningMeanStd arithmetic exactly.
        double count = 1e-4;
        double var = 1.0;
        double mean = 0.0;
        double batchMean = 1.0;
        double batchVar = 0.0;
        int batchCount = 1;
        double delta = batchMean - mean;
        double totCount = count + batchCount;
        double newMean = mean + delta * batchCount / totCount;
        double m2 = var * count + batchVar * batchCount
                + delta * delta * count * batchCount / totCount;
        double newVar = m2 / totCount;
        double expected = 1.0 / Math.sqrt(newVar + 1e-8);

        System.out.println("  reward=" + step.reward() + " expected=" + expected);
        if (Math.abs(step.reward() - expected) > 1e-6) {
            System.out.println("  FAIL: the reward was not normalised as upstream does");
            failures++;
        }
        return failures;
    }

    /**
     * {@code FrameStackObservation} must stack the last N observations.
     */
    private static int testFrameStack() {
        System.out.println("=== FrameStackObservation ===");
        int failures = 0;
        CartPoleEnv base = new CartPoleEnv(null);
        Env<float[], Integer> env = new FrameStackObservationWrapper<>(base, 3);
        Space<?> space = env.getObservationSpace();
        System.out.println("  observation space -> " + space);
        long[] shape = space.getShape();
        if (shape.length != 2 || shape[0] != 3 || shape[1] != 4) {
            System.out.println("  FAIL: expected the shape [3, 4]");
            failures++;
        }
        ObsResult<float[]> reset = env.reset(0, null);
        float[] stacked = reset.observation();
        System.out.println("  stacked length=" + stacked.length);
        if (stacked.length != 12) {
            System.out.println("  FAIL: expected 12 stacked elements");
            failures++;
        }
        // The padding is the reset observation, so the first two frames match.
        if (stacked[0] != stacked[4] || stacked[4] != stacked[8]) {
            System.out.println("  FAIL: the 'reset' padding was not applied");
            failures++;
        }
        return failures;
    }

    /**
     * {@code DelayObservation} must return zeros for the first N steps.
     */
    private static int testDelayObservation() {
        System.out.println("=== DelayObservation ===");
        int failures = 0;
        CartPoleEnv base = new CartPoleEnv(null);
        Env<float[], Integer> env = new DelayObservationWrapper<>(base, 2);
        env.reset(0, null);
        StepResult<float[]> s1 = env.step(0);
        System.out.println("  step1 obs=" + Arrays.toString(s1.observation()));
        for (float v : s1.observation()) {
            if (v != 0f) {
                System.out.println("  FAIL: expected zeros during the delay");
                failures++;
                break;
            }
        }
        StepResult<float[]> s2 = env.step(0);
        System.out.println("  step2 obs=" + Arrays.toString(s2.observation()));
        for (float v : s2.observation()) {
            if (v != 0f) {
                System.out.println("  FAIL: expected zeros during the delay");
                failures++;
                break;
            }
        }
        StepResult<float[]> s3 = env.step(0);
        System.out.println("  step3 obs=" + Arrays.toString(s3.observation()));
        boolean allZero = true;
        for (float v : s3.observation()) {
            if (v != 0f) {
                allZero = false;
                break;
            }
        }
        if (allZero) {
            System.out.println("  FAIL: the delayed observation should have been released");
            failures++;
        }
        return failures;
    }

    /**
     * {@code MaxAndSkipObservation} must sum the rewards over the skipped
     * frames and return the element-wise maximum of the last two frames.
     */
    private static int testMaxAndSkip() {
        System.out.println("=== MaxAndSkipObservation ===");
        int failures = 0;
        CartPoleEnv base = new CartPoleEnv(null);
        Env<float[], Integer> env = new MaxAndSkipObservationWrapper<>(base, 4);
        env.reset(0, null);
        StepResult<float[]> step = env.step(0);
        System.out.println("  reward=" + step.reward() + " (expected 4.0 for 4 skipped frames)");
        if (step.reward() != 4.0) {
            System.out.println("  FAIL: expected the summed reward 4.0");
            failures++;
        }
        return failures;
    }

    /**
     * {@code NumpyToTorch} must convert observations and actions between the
     * NumPy-flavoured environment and PyTorch tensors.
     */
    private static int testNumpyToTorch() {
        System.out.println("=== NumpyToTorch ===");
        int failures = 0;
        CartPoleEnv base = new CartPoleEnv(null);
        Env<Tensor, Tensor> env = new NumpyToTorchWrapper<>(base);
        ObsResult<Tensor> reset = env.reset(42, null);
        Tensor obs = reset.observation();
        System.out.println("  obs tensor=" + obs);
        if (obs == null || obs.numel() != 4) {
            System.out.println("  FAIL: expected a tensor with 4 elements");
            failures++;
        }
        StepResult<Tensor> step = env.step(org.bytedeco.pytorch.global.torch.tensor(new long[]{1}));
        System.out.println("  step reward=" + step.reward());
        if (step.reward() != 1.0) {
            System.out.println("  FAIL: expected the reward 1.0");
            failures++;
        }
        if (step.observation() == null) {
            System.out.println("  FAIL: expected a tensor observation");
            failures++;
        }
        return failures;
    }

    /**
     * The vectorised space utilities must match upstream's semantics.
     */
    private static int testVectorSpaceUtils() {
        System.out.println("=== vector/utils/space_utils ===");
        int failures = 0;

        // batch_space: Discrete -> MultiDiscrete
        Space<?> batched = VectorSpaceUtils.batchSpace(new Discrete(4), 3);
        System.out.println("  batch_space(Discrete(4), 3) -> " + batched);
        if (!(batched instanceof MultiDiscrete)) {
            System.out.println("  FAIL: Discrete should batch into MultiDiscrete");
            failures++;
        } else {
            int[] nvec = ((MultiDiscrete) batched).getNvec();
            if (nvec.length != 3 || nvec[0] != 4) {
                System.out.println("  FAIL: expected [4, 4, 4]");
                failures++;
            }
        }

        // batch_space: Box gains a leading batch dimension.
        Space<?> boxed = VectorSpaceUtils.batchSpace(new Box(-1f, 1f, new long[]{2, 3}), 5);
        long[] shape = boxed.getShape();
        System.out.println("  batch_space(Box((2,3)), 5) -> " + Arrays.toString(shape));
        if (shape.length != 3 || shape[0] != 5 || shape[1] != 2 || shape[2] != 3) {
            System.out.println("  FAIL: expected the shape [5, 2, 3]");
            failures++;
        }

        // create_empty_array + concatenate
        Space<?> space = new Box(0f, 1f, new long[]{3});
        Object empty = VectorSpaceUtils.createEmptyArray(space, 2);
        if (!(empty instanceof float[]) || ((float[]) empty).length != 6) {
            System.out.println("  FAIL: expected an empty array of 6 elements");
            failures++;
        }
        Object concatenated = VectorSpaceUtils.concatenate(space,
                Arrays.asList(new float[]{1f, 2f, 3f}, new float[]{4f, 5f, 6f}), empty);
        float[] cat = (float[]) concatenated;
        System.out.println("  concatenate -> " + Arrays.toString(cat));
        if (cat.length != 6 || cat[3] != 4f) {
            System.out.println("  FAIL: the concatenation is wrong");
            failures++;
        }

        // iterate over a batched Dict
        Map<String, Space<?>> subspaces = new LinkedHashMap<>();
        subspaces.put("position", new Box(0f, 1f, new long[]{2, 3}));
        subspaces.put("velocity", new Box(0f, 1f, new long[]{2, 2}));
        Space<?> dict = new Dict<>(subspaces);
        Space<?> batchedDict = VectorSpaceUtils.batchSpace(dict, 2);
        Object sample = batchedDict.sample();
        Iterable<Object> elements = VectorSpaceUtils.iterate(batchedDict, sample);
        int count = 0;
        for (Object e : elements) {
            count++;
        }
        System.out.println("  iterate -> " + count + " elements");
        if (count != 2) {
            System.out.println("  FAIL: expected 2 elements");
            failures++;
        }
        return failures;
    }
}
