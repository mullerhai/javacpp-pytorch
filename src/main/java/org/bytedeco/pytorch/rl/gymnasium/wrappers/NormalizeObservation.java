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
package org.bytedeco.pytorch.rl.gymnasium.wrappers;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.error.InvalidBound;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.utils.RunningMeanStd;

/**
 * Normalizes observations to be centered at the mean with unit variance.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/stateful_observation.py}
 * {@code class NormalizeObservation}:</p>
 *
 * <pre>{@code
 * class NormalizeObservation(gym.ObservationWrapper[WrapperObsType, ActType, ObsType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, epsilon=1e-8):
 *         if not np.isfinite(epsilon) or epsilon <= 0:
 *             raise InvalidBound(...)
 *         gym.utils.RecordConstructorArgs.__init__(self, epsilon=epsilon)
 *         gym.ObservationWrapper.__init__(self, env)
 *         if env.observation_space.shape is None:
 *             raise ValueError(...)
 *         self.observation_space = gym.spaces.Box(
 *             low=-np.inf, high=np.inf, shape=env.observation_space.shape, dtype=np.float32)
 *         self.obs_rms = RunningMeanStd(shape=self.observation_space.shape, dtype=self.observation_space.dtype)
 *         self.epsilon = epsilon
 *         self._update_running_mean = True
 *
 *     def observation(self, observation):
 *         if self._update_running_mean:
 *             self.obs_rms.update(np.array([observation]))
 *         return np.float32((observation - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.epsilon))
 * }</pre>
 *
 * <p>★ Important ★ — upstream normalises with the <i>population</i> variance
 * ({@code ddof=0}) and adds {@code epsilon} <i>under</i> the square root.  The
 * previous Java port used a per-element Welford accumulator divided by
 * {@code count} and added {@code epsilon} <i>outside</i>, which produced
 * different numbers from Python for the same trajectory.</p>
 *
 * @param <ActType> the action type
 */
public class NormalizeObservation<ActType>
        extends TransformObservation<float[], ActType, float[]> {

    /** The running observation statistics. */
    private final RunningMeanStd obsRms;

    /** The stability parameter added under the square root. */
    private final double epsilon;

    /** Whether the running statistics keep being updated. */
    private boolean updateRunningMean = true;

    /**
     * Create a normalize observation wrapper.
     *
     * @param env the environment to wrap
     * @param epsilon the stability parameter (must be finite and positive)
     * @throws InvalidBound if {@code epsilon} is not finite and strictly positive
     */
    @SuppressWarnings("unchecked")
    public NormalizeObservation(Env<?, ActType> env, double epsilon) {
        super((Env<float[], ActType>) env, (org.bytedeco.pytorch.rl.gymnasium.spaces.Space<float[]>) null);
        if (!Double.isFinite(epsilon) || epsilon <= 0) {
            throw new InvalidBound("`epsilon` should be strictly positive and finite. Received " + epsilon);
        }
        long[] shape = env.getObservationSpace().getShape();
        if (shape == null || shape.length == 0) {
            throw new IllegalArgumentException(
                    "NormalizeObservation wrapper requires the observation space to have a shape.");
        }
        this.epsilon = epsilon;
        this.obsRms = new RunningMeanStd(1e-4, shape);
        int dim = 1;
        for (long s : shape) {
            dim *= (int) s;
        }
        float[] low = new float[dim];
        float[] high = new float[dim];
        java.util.Arrays.fill(low, Float.NEGATIVE_INFINITY);
        java.util.Arrays.fill(high, Float.POSITIVE_INFINITY);
        setObservationSpace(new Box(low, high, shape, "float32"));
        recordConstructorArgs("epsilon", epsilon);
    }

    /**
     * Create a normalize observation wrapper with the default epsilon.
     *
     * @param env the environment to wrap
     */
    public NormalizeObservation(Env<?, ActType> env) {
        this(env, 1e-8);
    }

    @Override
    public float[] observation(float[] observation) {
        if (observation == null) {
            return null;
        }
        if (updateRunningMean) {
            obsRms.update(new double[][]{toDoubles(observation)});
        }
        double[] mean = obsRms.getMean();
        double[] var = obsRms.getVar();
        float[] out = new float[observation.length];
        for (int i = 0; i < observation.length; i++) {
            double m = i < mean.length ? mean[i] : 0.0;
            double v = i < var.length ? var[i] : 1.0;
            out[i] = (float) ((observation[i] - m) / Math.sqrt(v + epsilon));
        }
        return out;
    }

    /**
     * Whether the running statistics keep being updated.
     *
     * @return {@code true} if the statistics are updated on every observation
     */
    public boolean isUpdateRunningMean() {
        return updateRunningMean;
    }

    /**
     * Freeze or resume the running statistics.
     *
     * @param setting {@code true} to keep updating, {@code false} to freeze
     */
    public void setUpdateRunningMean(boolean setting) {
        this.updateRunningMean = setting;
    }

    /**
     * The running observation statistics.
     *
     * @return the running mean / variance tracker
     */
    public RunningMeanStd getObsRms() {
        return obsRms;
    }

    /**
     * Get the stability parameter.
     *
     * @return the epsilon
     */
    public double getEpsilon() {
        return epsilon;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        if ("update_running_mean".equals(name)) {
            return updateRunningMean;
        }
        if ("obs_rms".equals(name)) {
            return obsRms;
        }
        if ("epsilon".equals(name)) {
            return epsilon;
        }
        return super.localWrapperAttr(name);
    }

    /**
     * Convert a float array into a double array.
     *
     * @param values the values
     * @return the converted values
     */
    private static double[] toDoubles(float[] values) {
        double[] out = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            out[i] = values[i];
        }
        return out;
    }
}
