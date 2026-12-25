/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.atari_wrappers;

import java.util.Random;

import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;

/**
 * Sticky action.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/atari_wrappers.py:17-40}
 * （{@code class StickyActionEnv(gym.Wrapper)}）。</b></p>
 *
 * <p>Paper: https://arxiv.org/abs/1709.06009</p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * class StickyActionEnv(gym.Wrapper):
 *     def __init__(self, env, action_repeat_probability):
 *         super().__init__(env)
 *         self.action_repeat_probability = action_repeat_probability
 *         assert env.unwrapped.get_action_meanings()[0] == "NOOP"
 *
 *     def reset(self, **kwargs):
 *         self._sticky_action = 0  # NOOP
 *         return self.env.reset(**kwargs)
 *
 *     def step(self, action):
 *         if self.np_random.random() >= self.action_repeat_probability:
 *             self._sticky_action = action
 *         return self.env.step(self._sticky_action)
 * }</pre>
 *
 * <p><b>1:1 约束</b>：只有当随机数 <b>大于等于</b> 重复概率时才更新动作；
 * 否则<b>沿用上一次的</b>动作。reset 时 sticky 动作重置为 0（NOOP）。</p>
 *
 * <p><b>继承链 ★</b>：Java 侧直接继承
 * {@link org.bytedeco.pytorch.rl.gymnasium.core.Wrapper}，与 Python 的
 * {@code gym.Wrapper} 一一对应，而不是自己实现 {@code Env} 接口。</p>
 */
public class StickyActionEnv<Obs, Act> extends Wrapper<Obs, Act> {

    /** Probability of repeating the last action。 */
    protected final float actionRepeatProbability;

    /** 当前生效的（sticky）动作。 */
    protected int stickyAction = 0;

    /** 随机数发生器（对应 Python 的 {@code env.np_random}）。 */
    protected final Random random;

    public StickyActionEnv(org.bytedeco.pytorch.rl.gymnasium.core.Env<Obs, Act> env,
                            float actionRepeatProbability) {
        this(env, actionRepeatProbability, new Random());
    }

    /**
     * @param env                    Environment to wrap
     * @param actionRepeatProbability Probability of repeating the last action
     * @param random                 the random source (for reproducibility)
     */
    public StickyActionEnv(org.bytedeco.pytorch.rl.gymnasium.core.Env<Obs, Act> env,
                            float actionRepeatProbability, Random random) {
        super(env);
        this.actionRepeatProbability = actionRepeatProbability;
        this.random = random == null ? new Random() : random;
        assertFirstActionIsNoop(env);
    }

    /**
     * Assert that the first action meaning is {@code "NOOP"}.
     *
     * @param env the environment to check
     */
    protected static void assertFirstActionIsNoop(org.bytedeco.pytorch.rl.gymnasium.core.Env<?, ?> env) {
        if (env instanceof AtariEnv) {
            String first = ((AtariEnv) env).getActionMeanings().get(0);
            if (!"NOOP".equals(first)) {
                throw new IllegalArgumentException(
                        "Expected the first action meaning to be NOOP, got " + first);
            }
        }
    }

    /** @return the probability of repeating the last action */
    public float getActionRepeatProbability() {
        return actionRepeatProbability;
    }

    /** @return the currently effective (sticky) action */
    public int getStickyAction() {
        return stickyAction;
    }

    @Override
    public ObsResult<Obs> reset(int seed, Options options) {
        stickyAction = 0; // NOOP
        return env.reset(seed, options);
    }

    @Override
    @SuppressWarnings("unchecked")
    public StepResult<Obs> step(Act action) {
        if (random.nextFloat() >= actionRepeatProbability) {
            stickyAction = toInt(action);
        }
        return env.step((Act) Integer.valueOf(stickyAction));
    }

    /**
     * Convert an action to an int.
     *
     * @param action the action
     * @return the int action
     */
    protected static int toInt(Object action) {
        if (action instanceof Number) {
            return ((Number) action).intValue();
        }
        return 0;
    }
}
