/*
 * Copyright (C) 2024-2025 torchMuller Project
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
package org.bytedeco.pytorch.rl.gymnasium.envs.mujoco;

import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.DoubleBox;

/**
 * InvertedPendulum-v4 / v5 — a cart-pole that has to be balanced.
 *
 * <p>A 1:1 Java port of
 * {@code gymnasium/envs/mujoco/inverted_pendulum_v4.py} and
 * {@code gymnasium/envs/mujoco/inverted_pendulum_v5.py}
 * (Gymnasium 1.4.0).</p>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (4,), dtype=float64) — {@code [cart_x, pole_angle,
 * cart_v, pole_ang_v]}.
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-1, +1, (1,), dtype=float64) — the force applied to the cart.
 *
 * <h2>v4 vs v5</h2>
 *
 * <table border="1">
 *   <caption>Behavioural differences</caption>
 *   <tr><th></th><th>v4</th><th>v5</th></tr>
 *   <tr><td>Reward</td><td>always {@code 1.0}</td>
 *       <td>{@code int(not terminated)} — {@code 0} on the terminating step</td></tr>
 *   <tr><td>info</td><td>empty</td><td>{@code {"reward_survive": reward}}</td></tr>
 * </table>
 *
 * <h2>Reward &amp; termination</h2>
 *
 * <p>The episode terminates as soon as the observation stops being finite or
 * the pole angle exceeds {@code 0.2} radians.</p>
 *
 * @see <a href="https://gymnasium.farama.org/environments/mujoco/inverted_pendulum/">Gymnasium InvertedPendulum</a>
 */
public class InvertedPendulumEnv extends MujocoEnv {

    private static final int FRAME_SKIP = 2;

    /** Whether the v5 behaviour is used (survival reward only while alive). */
    private final boolean v5;

    /**
     * Create the environment.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public InvertedPendulumEnv(String renderMode, EnvSpec<double[], double[]> spec) {
        this(renderMode, spec, true);
    }

    /**
     * Create the environment.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     * @param v5         {@code true} for the v5 behaviour
     */
    public InvertedPendulumEnv(String renderMode, EnvSpec<double[], double[]> spec, boolean v5) {
        super("inverted_pendulum.xml",
                FRAME_SKIP,
                // Python: observation_space = Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float64)
                new DoubleBox(Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY, new long[]{4}),
                // Python: action_space = Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float64)
                new DoubleBox(-1.0, 1.0, new long[]{1}),
                renderMode,
                spec);
        this.v5 = v5;
    }

    public InvertedPendulumEnv(Options options) {
        this(null, null);
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        doSimulation(action);

        double[] ob = getObs();

        // Python: `terminated = bool(not np.isfinite(ob).all() or (np.abs(ob[1]) > 0.2))`
        boolean terminated = !allFinite(ob) || Math.abs(ob[1]) > 0.2;

        // ★ Python parity ★ — the two versions differ here:
        //   v4: `reward = 1.0`                       (always)
        //   v5: `reward = int(not terminated)`       (0 on the final step)
        // The previous Java port always returned 1.0, which made
        // InvertedPendulum-v5 diverge from Python on the terminating step.
        double reward = v5 ? (terminated ? 0.0 : 1.0) : 1.0;

        // Python v5 returns `info = {"reward_survive": reward}`; v4 returns `{}`.
        Map<String, Object> info = v5
                ? Map.of("reward_survive", reward)
                : new java.util.LinkedHashMap<>();

        // Python returns `truncated=False` — the time limit is handled by the
        // TimeLimit wrapper that `gym.make` adds.
        return new StepResult<>(ob, reward, terminated, false, info);
    }

    @Override
    public ObsResult<double[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }
        ctx.resetSteps();

        // ★ Python parity ★ — `mujoco.mj_resetData(model, data)` clears the
        //   previous episode's derived state (notably `qacc_warmstart`).
        resetSimulationData();

        return ObsResult.of(resetModel(), getResetInfo());
    }

    /**
     * Reset the pendulum's degrees of freedom ({@code qpos} and {@code qvel}).
     *
     * <p>★ Python parity ★ — direct port of
     * {@code InvertedPendulumEnv.reset_model}:</p>
     *
     * <pre>{@code
     * qpos = self.init_qpos + self.np_random.uniform(size=self.model.nq, low=-0.01, high=0.01)
     * qvel = self.init_qvel + self.np_random.uniform(size=self.model.nv, low=-0.01, high=0.01)
     * self.set_state(qpos, qvel)
     * return self._get_obs()
     * }</pre>
     *
     * @return the observation after the reset
     */
    @Override
    public double[] resetModel() {
        // Python: qpos = self.init_qpos + self.np_random.uniform(size=nq, low=-0.01, high=0.01)
        double[] qpos = initQpos.clone();
        double[] dqpos = perturb(model.nq(), -0.01, 0.01);
        for (int i = 0; i < qpos.length; i++) {
            qpos[i] += dqpos[i];
        }

        // Python: qvel = self.init_qvel + self.np_random.uniform(size=nv, low=-0.01, high=0.01)
        double[] qvel = initQvel.clone();
        double[] dqvel = perturb(model.nv(), -0.01, 0.01);
        for (int i = 0; i < qvel.length; i++) {
            qvel[i] += dqvel[i];
        }

        // Python: self.set_state(qpos, qvel)
        setState(qpos, qvel);

        return getObs();
    }

    /**
     * The observation vector.
     *
     * <p>Python: {@code np.concatenate([self.data.qpos, self.data.qvel]).ravel()}.</p>
     *
     * @return the observation
     */
    protected double[] getObs() {
        return stateVector();
    }
}
