/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.atari_wrappers;

import java.util.List;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

/**
 * Atari 2600 preprocessings.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/atari_wrappers.py:258-311}
 * （{@code class AtariWrapper(gym.Wrapper)}）。</b></p>
 *
 * <p>Specifically:</p>
 * <ul>
 *   <li>Noop reset: obtain initial state by taking random number of no-ops on reset.</li>
 *   <li>Frame skipping: 4 by default</li>
 *   <li>Max-pooling: most recent two observations</li>
 *   <li>Termination signal when a life is lost.</li>
 *   <li>Resize to a square image: 84x84 by default</li>
 *   <li>Grayscale observation</li>
 *   <li>Clip reward to {-1, 0, 1}</li>
 *   <li>Sticky actions: disabled by default</li>
 * </ul>
 *
 * <p><b>1:1 约束</b>：包装顺序必须严格一致 ——</p>
 * <pre>
 * StickyAction → NoopReset → MaxAndSkip → EpisodicLife → FireReset → WarpFrame → ClipReward
 * </pre>
 *
 * <p>注意 {@code WarpFrame} 在 {@code EpisodicLife}/{@code FireReset} <b>之后</b>，
 * 因为 life 检测需要原始（未缩放）帧。顺序颠倒会导致丢命判定失效。</p>
 */
public class AtariWrapper<Obs, Act> extends org.bytedeco.pytorch.rl.gymnasium.core.Wrapper<Obs, Act> {

    /** the fully-wrapped environment（Python: {@code super().__init__(env)} 里的那个 env）。 */
    protected final Env<?, ?> wrapped;

    /** Max number of no-ops。 */
    protected final int noopMax;

    /** Frequency at which the agent experiences the game。 */
    protected final int frameSkip;

    /** Resize Atari frame。 */
    protected final int screenSize;

    /** If True, then step() returns terminated=True whenever a life is lost。 */
    protected final boolean terminalOnLifeLoss;

    /** If True (default), the reward is clipped to {-1, 0, 1}。 */
    protected final boolean clipReward;

    /** Probability of repeating the last action。 */
    protected final float actionRepeatProbability;

    /**
     * @param env                     Environment to wrap
     * @param noopMax                 Max number of no-ops
     * @param frameSkip               Frequency at which the agent experiences the game
     * @param screenSize              Resize Atari frame
     * @param terminalOnLifeLoss      If True, then step() returns terminated=True whenever a life is lost
     * @param clipReward              If True (default), the reward is clipped to {-1, 0, 1}
     * @param actionRepeatProbability Probability of repeating the last action
     */
    @SuppressWarnings("unchecked")
    public AtariWrapper(Env<Obs, Act> env,
                        int noopMax,
                        int frameSkip,
                        int screenSize,
                        boolean terminalOnLifeLoss,
                        boolean clipReward,
                        float actionRepeatProbability) {
        super(buildPipeline(env, noopMax, frameSkip, screenSize, terminalOnLifeLoss,
                clipReward, actionRepeatProbability));
        this.noopMax = noopMax;
        this.frameSkip = frameSkip;
        this.screenSize = screenSize;
        this.terminalOnLifeLoss = terminalOnLifeLoss;
        this.clipReward = clipReward;
        this.actionRepeatProbability = actionRepeatProbability;
        this.wrapped = this.env;
    }

    /**
     * Build the Atari preprocessing pipeline.
     *
     * <p><b>对应 Python：{@code stable_baselines3/common/atari_wrappers.py:289-311}
     * （{@code AtariWrapper.__init__}）。</b></p>
     *
     * <pre>{@code
     * if action_repeat_probability > 0.0:
     *     env = StickyActionEnv(env, action_repeat_probability)
     * if noop_max > 0:
     *     env = NoopResetEnv(env, noop_max=noop_max)
     * # frame_skip=1 is the same as no frame-skip (action repeat)
     * if frame_skip > 1:
     *     env = MaxAndSkipEnv(env, skip=frame_skip)
     * if terminal_on_life_loss:
     *     env = EpisodicLifeEnv(env)
     * if "FIRE" in env.unwrapped.get_action_meanings():
     *     env = FireResetEnv(env)
     * env = WarpFrame(env, width=screen_size, height=screen_size)
     * if clip_reward:
     *     env = ClipRewardEnv(env)
     * super().__init__(env)
     * }</pre>
     *
     * <p><b>1:1 约束</b>：包装顺序必须严格一致 ——
     * {@code StickyAction → NoopReset → MaxAndSkip → EpisodicLife → FireReset
     * → WarpFrame → ClipReward}。
     * {@code WarpFrame} 在 {@code EpisodicLife}/{@code FireReset} <b>之后</b>，
     * 因为 life 检测需要原始（未缩放）帧。顺序颠倒会导致丢命判定失效。</p>
     */
    @SuppressWarnings("unchecked")
    private static <O, A> Env<O, A> buildPipeline(Env<O, A> env,
                                                   int noopMax,
                                                   int frameSkip,
                                                   int screenSize,
                                                   boolean terminalOnLifeLoss,
                                                   boolean clipReward,
                                                   float actionRepeatProbability) {
        Env<?, ?> e = env;
        if (actionRepeatProbability > 0.0f) {
            e = new StickyActionEnv<>(e, actionRepeatProbability);
        }
        if (noopMax > 0) {
            e = new AtariWrappers.NoopResetEnv<>(e, noopMax);
        }
        // frame_skip=1 is the same as no frame-skip (action repeat)
        if (frameSkip > 1) {
            e = new MaxAndSkipEnv<>(e, frameSkip);
        }
        if (terminalOnLifeLoss) {
            e = new EpisodicLifeEnv<>(e);
        }
        if (hasFireAction(e)) {
            e = new FireResetEnv<>(e);
        }
        e = new WarpFrame<>(e, screenSize, screenSize);
        if (clipReward) {
            e = new AtariWrappers.ClipRewardEnv<>(e);
        }
        return (Env<O, A>) e;
    }

    /**
     * @param env Environment to wrap
     */
    public AtariWrapper(Env<Obs, Act> env) {
        this(env, 30, 4, 84, true, true, 0.0f);
    }

    /**
     * Check whether the innermost environment advertises a FIRE action.
     *
     * @param env the environment
     * @return {@code true} if the action meanings contain "FIRE"
     */
    protected static boolean hasFireAction(Env<?, ?> env) {
        Env<?, ?> inner = env.unwrapped();
        if (inner instanceof AtariEnv) {
            List<String> meanings = ((AtariEnv) inner).getActionMeanings();
            return meanings.contains("FIRE");
        }
        return false;
    }

    @SuppressWarnings("unchecked")
    @Override
    public StepResult<Obs> step(Act action) {
        return ((Env<Obs, Act>) wrapped).step(action);
    }

    @SuppressWarnings("unchecked")
    @Override
    public ObsResult<Obs> reset(int seed, Options options) {
        return ((Env<Obs, Act>) wrapped).reset(seed, options);
    }

    @Override
    public void close() {
        wrapped.close();
    }

    @Override
    public Env<?, ?> unwrapped() {
        return wrapped.unwrapped();
    }
}
