/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.atari_wrappers;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;

/**
 * Take action on reset for environments that are fixed until firing.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/atari_wrappers.py:72-95}
 * （{@code class FireResetEnv(gym.Wrapper)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def __init__(self, env):
 *     super().__init__(env)
 *     assert env.unwrapped.get_action_meanings()[1] == "FIRE"
 *     assert len(env.unwrapped.get_action_meanings()) >= 3
 *
 * def reset(self, **kwargs):
 *     self.env.reset(**kwargs)
 *     obs, _, terminated, truncated, _ = self.env.step(1)
 *     if terminated or truncated:
 *         self.env.reset(**kwargs)
 *     obs, _, terminated, truncated, _ = self.env.step(2)
 *     if terminated or truncated:
 *         self.env.reset(**kwargs)
 *     return obs, {}
 * }</pre>
 *
 * <p><b>1:1 约束</b>：reset 时会执行 <b>两步</b>：先 FIRE(1)，再 step(2)。
 * 每步之后如果 episode 结束则重新 reset。</p>
 */
public class FireResetEnv<Obs, Act> extends Wrapper<Obs, Act> {

    public FireResetEnv(Env<Obs, Act> env) {
        super(env);
        assertFireAction(env);
    }

    /**
     * Assert that action 1 is {@code "FIRE"} and that there are at least 3 actions.
     *
     * @param env the environment to check
     */
    protected static void assertFireAction(Env<?, ?> env) {
        if (env instanceof AtariEnv) {
            java.util.List<String> meanings = ((AtariEnv) env).getActionMeanings();
            if (meanings.size() < 2 || !"FIRE".equals(meanings.get(1))) {
                throw new IllegalArgumentException(
                        "Expected action 1 to be FIRE, got "
                                + (meanings.size() < 2 ? "<missing>" : meanings.get(1)));
            }
            if (meanings.size() < 3) {
                throw new IllegalArgumentException(
                        "Expected at least 3 action meanings, got " + meanings.size());
            }
        }
    }

    @Override
    @SuppressWarnings("unchecked")
    public ObsResult<Obs> reset(int seed, Options options) {
        env.reset(seed, options);
        StepResult<Obs> r1 = env.step((Act) Integer.valueOf(1));
        if (r1.terminated() || r1.truncated()) {
            env.reset(seed, options);
        }
        StepResult<Obs> r2 = env.step((Act) Integer.valueOf(2));
        if (r2.terminated() || r2.truncated()) {
            env.reset(seed, options);
        }
        return new ObsResult<>(r2.observation(), new java.util.HashMap<>());
    }

    @Override
    public StepResult<Obs> step(Act action) {
        return env.step(action);
    }
}
