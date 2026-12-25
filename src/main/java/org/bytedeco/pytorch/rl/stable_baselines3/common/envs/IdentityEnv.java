/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.envs;

import java.util.HashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Identity environment for testing purposes.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/envs/identity_env.py:11-62}
 * （{@code class IdentityEnv(gym.Env, Generic[T])}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * class IdentityEnv(gym.Env, Generic[T]):
 *     def __init__(self, dim=None, space=None, ep_length=100):
 *         if space is None:
 *             if dim is None: dim = 1
 *             space = spaces.Discrete(dim)
 *         else:
 *             assert dim is None, "arguments for both 'dim' and 'space' provided: at most one allowed"
 *         self.action_space = self.observation_space = space
 *         self.ep_length = ep_length
 *         self.current_step = 0
 *         self.num_resets = -1  # Becomes 0 after __init__ exits.
 *         self.reset()
 *
 *     def reset(self, *, seed=None, options=None):
 *         if seed is not None: super().reset(seed=seed)
 *         self.current_step = 0
 *         self.num_resets += 1
 *         self._choose_next_state()
 *         return self.state, {}
 *
 *     def step(self, action):
 *         reward = self._get_reward(action)
 *         self._choose_next_state()
 *         self.current_step += 1
 *         terminated = False
 *         truncated = self.current_step >= self.ep_length
 *         return self.state, reward, terminated, truncated, {}
 *
 *     def _choose_next_state(self):
 *         self.state = self.action_space.sample()
 *
 *     def _get_reward(self, action):
 *         return 1.0 if np.all(self.state == action) else 0.0
 * }</pre>
 *
 * <p><b>1:1 约束</b>：</p>
 * <ul>
 *   <li>observation space 与 action space <b>是同一个</b> space 对象；</li>
 *   <li>{@code terminated} <b>永远</b> 为 {@code false}，只有 {@code truncated}
 *       在达到 {@code ep_length} 时为 {@code true}；</li>
 *   <li>{@code num_resets} 初始为 {@code -1}，构造函数结束时为 {@code 0}；</li>
 *   <li>奖励：{@code 1.0 if np.all(state == action) else 0.0}。</li>
 * </ul>
 */
public class IdentityEnv implements Env<Object, Object> {

    /** The length of each episode in timesteps。 */
    protected final int epLength;

    /** The (shared) action / observation space。 */
    protected final Space<?> space;

    /** The current state。 */
    protected Object state;

    /** The current step within the episode。 */
    protected int currentStep = 0;

    /** Number of times reset was called（初始 -1，构造结束后为 0）。 */
    protected int numResets = -1;

    public IdentityEnv() {
        this(null, null, 100);
    }

    /**
     * @param epLength the length of each episode in timesteps
     */
    public IdentityEnv(Integer dim, Space<?> space, int epLength) {
        if (space == null) {
            int d = (dim == null) ? 1 : dim;
            this.space = new Discrete(d);
        } else {
            if (dim != null) {
                throw new IllegalArgumentException(
                        "arguments for both 'dim' and 'space' provided: at most one allowed");
            }
            this.space = space;
        }
        this.epLength = epLength;
        this.currentStep = 0;
        this.numResets = -1;
        reset(-1, null);
    }

    /**
     * @param dim      the size of the action and observation dimension
     * @param epLength the length of each episode in timesteps
     */
    public IdentityEnv(int dim, int epLength) {
        this(dim, null, epLength);
    }

    /** @return the shared action/observation space */
    public Space<?> getSpace() {
        return space;
    }

    /** @return the episode length */
    public int getEpLength() {
        return epLength;
    }

    /** @return the number of resets performed */
    public int getNumResets() {
        return numResets;
    }

    /** @return the current step within the episode */
    public int getCurrentStep() {
        return currentStep;
    }

    @Override
    public Space<Object> getObservationSpace() {
        @SuppressWarnings("unchecked")
        Space<Object> s = (Space<Object>) space;
        return s;
    }

    @Override
    public Space<Object> getActionSpace() {
        @SuppressWarnings("unchecked")
        Space<Object> s = (Space<Object>) space;
        return s;
    }

    @Override
    public ObsResult<Object> reset(int seed, Options options) {
        currentStep = 0;
        numResets += 1;
        chooseNextState();
        return new ObsResult<>(state, new HashMap<>());
    }

    @Override
    public StepResult<Object> step(Object action) {
        float reward = getReward(action);
        chooseNextState();
        currentStep += 1;
        boolean terminated = false;
        boolean truncated = currentStep >= epLength;
        return new StepResult<>(state, reward, terminated, truncated, new HashMap<>());
    }

    /**
     * Choose the next state（= {@code action_space.sample()}）。
     * <p><b>对应 Python：{@code _choose_next_state}。</b></p>
     */
    protected void chooseNextState() {
        state = sampleSpace();
    }

    /**
     * Sample from the shared space.
     *
     * @return the sample
     */
    @SuppressWarnings("unchecked")
    protected Object sampleSpace() {
        return ((Space<Object>) space).sample();
    }

    /**
     * Compute the reward for the given action.
     * <p><b>对应 Python：{@code _get_reward} —— {@code 1.0 if np.all(state == action) else 0.0}。</b></p>
     *
     * @param action the action
     * @return the reward
     */
    protected float getReward(Object action) {
        return allEqual(state, action) ? 1.0f : 0.0f;
    }

    /**
     * Element-wise equality of two space samples.
     *
     * @param a the first value
     * @param b the second value
     * @return {@code true} if all elements are equal
     */
    protected static boolean allEqual(Object a, Object b) {
        if (a == null || b == null) {
            return a == b;
        }
        if (a instanceof float[] && b instanceof float[]) {
            float[] x = (float[]) a;
            float[] y = (float[]) b;
            if (x.length != y.length) {
                return false;
            }
            for (int i = 0; i < x.length; i++) {
                if (Float.compare(x[i], y[i]) != 0) {
                    return false;
                }
            }
            return true;
        }
        if (a instanceof int[] && b instanceof int[]) {
            int[] x = (int[]) a;
            int[] y = (int[]) b;
            if (x.length != y.length) {
                return false;
            }
            for (int i = 0; i < x.length; i++) {
                if (x[i] != y[i]) {
                    return false;
                }
            }
            return true;
        }
        return a.equals(b);
    }

    @Override
    public void close() {
    }

    /**
     * Render the environment.
     *
     * <p><b>对应 Python：{@code IdentityEnv.render}
     * （{@code common/envs/identity_env.py:59-60}）。</b></p>
     *
     * <pre>{@code
     * def render(self, mode: str = "human") -> None:
     *     pass
     * }</pre>
     *
     * <p>Python 侧是空实现（测试用的哑环境不渲染）。</p>
     *
     * @param mode the render mode
     * @return always {@code null}
     */
    public Object render(String mode) {
        return null;
    }
}
