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
 * Make end-of-life == end-of-episode, but only reset on true game over.
 *
 * <p>Done by DeepMind for the DQN and co. since it helps value estimation.</p>
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/atari_wrappers.py:96-152}
 * （{@code class EpisodicLifeEnv(gym.Wrapper)}）。</b></p>
 *
 * <p><b>1:1 约束</b>：</p>
 * <ul>
 *   <li>丢命时（{@code 0 < lives < self.lives}）置 {@code terminated = true}；</li>
 *   <li>{@code reset()} 在 {@code was_real_done} 为 false 时只做<b>一步 no-op</b>
 *       （action 0）而不是真正 reset —— 这样所有状态仍然可达；</li>
 *   <li>no-op 那一步如果导致 game over，需要再次 reset
 *       （否则 monitor.py 会报 "Tried to step environment that needs reset"）。</li>
 * </ul>
 */
public class EpisodicLifeEnv<Obs, Act> extends Wrapper<Obs, Act> {

    /** 当前剩余命数。 */
    protected int lives = 0;

    /** 上一次 step 是否是真正的 game over。 */
    protected boolean wasRealDone = true;

    public EpisodicLifeEnv(Env<Obs, Act> env) {
        super(env);
    }

    /**
     * @return the number of lives remaining
     */
    public int getLives() {
        return lives;
    }

    /**
     * @return whether the last step was a real game over
     */
    public boolean wasRealDone() {
        return wasRealDone;
    }

    /**
     * Read the remaining lives from the innermost environment.
     *
     * @return the number of lives
     */
    protected int readLives() {
        Env<?, ?> inner = env.unwrapped();
        if (inner instanceof AtariEnv) {
            return ((AtariEnv) inner).getLives();
        }
        return lives;
    }

    @Override
    public StepResult<Obs> step(Act action) {
        StepResult<Obs> r = env.step(action);
        wasRealDone = r.terminated() || r.truncated();

        // check current lives, make loss of life terminal,
        // then update lives to handle bonus lives
        int currentLives = readLives();
        boolean terminated = r.terminated();
        if (currentLives > 0 && currentLives < lives) {
            // for Qbert sometimes we stay in lives == 0 condition for a few frames
            // so its important to keep lives > 0, so that we only reset once
            // the environment advertises done.
            terminated = true;
        }
        lives = currentLives;
        return new StepResult<>(r.observation(), r.reward(), terminated, r.truncated(), r.info());
    }

    @Override
    @SuppressWarnings("unchecked")
    public ObsResult<Obs> reset(int seed, Options options) {
        ObsResult<Obs> result;
        if (wasRealDone) {
            result = env.reset(seed, options);
        } else {
            // no-op step to advance from terminal/lost life state
            StepResult<Obs> r = env.step((Act) Integer.valueOf(0));

            // The no-op step can lead to a game over, so we need to check it again
            // to see if we should reset the environment and avoid the
            // monitor.py `RuntimeError: Tried to step environment that needs reset`
            if (r.terminated() || r.truncated()) {
                result = env.reset(seed, options);
            } else {
                result = new ObsResult<>(r.observation(), r.info());
            }
        }
        lives = readLives();
        return result;
    }
}
