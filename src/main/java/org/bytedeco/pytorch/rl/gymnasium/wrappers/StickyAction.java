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
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.error.InvalidBound;
import org.bytedeco.pytorch.rl.gymnasium.error.InvalidProbability;

/**
 * Adds a probability that the action is repeated for the same {@code step}
 * function.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/stateful_action.py}
 * {@code class StickyAction}:</p>
 *
 * <pre>{@code
 * class StickyAction(gym.ActionWrapper[ObsType, ActType, ActType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, repeat_action_probability, repeat_action_duration=1):
 *         if not 0 <= repeat_action_probability < 1:
 *             raise InvalidProbability(...)
 *         if isinstance(repeat_action_duration, int):
 *             duration_range = (repeat_action_duration, repeat_action_duration)
 *         else:
 *             duration_range = repeat_action_duration
 *         if duration_range[0] > duration_range[1]:
 *             raise InvalidBound(...)
 *         elif np.any(np.array(duration_range) < 1):
 *             raise ValueError(...)
 *
 *         self.repeat_action_probability = repeat_action_probability
 *         self.repeat_action_duration_range = duration_range
 *         self.last_action = None
 *         self.is_sticky_actions = False
 *         self.num_repeats = 0
 *         self.repeats_taken = 0
 *
 *     def reset(self, *, seed=None, options=None):
 *         self.last_action = None
 *         self.is_sticky_actions = False
 *         self.num_repeats = 0
 *         self.repeats_taken = 0
 *         return super().reset(seed=seed, options=options)
 *
 *     def action(self, action):
 *         if self.is_sticky_actions or (
 *             self.last_action is not None
 *             and self.np_random.uniform() < self.repeat_action_probability
 *         ):
 *             if self.num_repeats == 0:
 *                 self.num_repeats = self.np_random.integers(
 *                     self.repeat_action_duration_range[0],
 *                     self.repeat_action_duration_range[1] + 1)
 *             action = self.last_action
 *             self.is_sticky_actions = True
 *             self.repeats_taken += 1
 *
 *         if self.is_sticky_actions and self.num_repeats == self.repeats_taken:
 *             self.is_sticky_actions = False
 *             self.num_repeats = 0
 *             self.repeats_taken = 0
 *
 *         self.last_action = action
 *         return action
 * }</pre>
 *
 * <p>★ Note ★ — upstream follows the implementation proposed by
 * <a href="https://arxiv.org/pdf/1709.06009.pdf">Machado et al., 2018</a>
 * in Section 5.2 on page 12, and adds the possibility to repeat the action
 * for more than one step.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class StickyAction<ObsType, ActType> extends TransformAction<ObsType, ActType, ActType> {

    /** The probability of repeating the previous action. */
    private final double repeatActionProbability;

    /** The inclusive lower bound of the repeat duration. */
    private final int durationMin;

    /** The inclusive upper bound of the repeat duration. */
    private final int durationMax;

    /** The previous action, or {@code null} before the first step. */
    private ActType lastAction;

    /** Whether sticky actions are currently being taken. */
    private boolean isStickyActions = false;

    /** The number of repeats in the current sticky series. */
    private int numRepeats = 0;

    /** The number of sticky actions already taken. */
    private int repeatsTaken = 0;

    /**
     * Create a sticky action wrapper with a deterministic repeat duration.
     *
     * @param env the environment to wrap
     * @param repeatActionProbability the probability of repeating the previous
     *                                 action, in {@code [0, 1)}
     * @param repeatActionDuration the number of steps the action is repeated
     * @throws InvalidProbability if the probability is out of range
     * @throws InvalidBound if the duration range is invalid
     */
    public StickyAction(Env<ObsType, ActType> env, double repeatActionProbability, int repeatActionDuration) {
        this(env, repeatActionProbability, repeatActionDuration, repeatActionDuration);
    }

    /**
     * Create a sticky action wrapper with a stochastic repeat duration.
     *
     * @param env the environment to wrap
     * @param repeatActionProbability the probability of repeating the previous
     *                                 action, in {@code [0, 1)}
     * @param durationMin the inclusive lower bound of the repeat duration
     * @param durationMax the inclusive upper bound of the repeat duration
     * @throws InvalidProbability if the probability is out of range
     * @throws InvalidBound if the duration range is invalid
     */
    public StickyAction(Env<ObsType, ActType> env, double repeatActionProbability,
                        int durationMin, int durationMax) {
        super(env, (org.bytedeco.pytorch.rl.gymnasium.spaces.Space<ActType>) null);
        if (!(repeatActionProbability >= 0 && repeatActionProbability < 1)) {
            throw new InvalidProbability("`repeat_action_probability` should be in the interval [0,1). Received "
                    + repeatActionProbability);
        }
        if (durationMin > durationMax) {
            throw new InvalidBound("`repeat_action_duration` is not a valid bound. Received ("
                    + durationMin + ", " + durationMax + ")");
        }
        if (durationMin < 1 || durationMax < 1) {
            throw new IllegalArgumentException(
                    "`repeat_action_duration` should be larger or equal than 1. Received ("
                            + durationMin + ", " + durationMax + ")");
        }
        this.repeatActionProbability = repeatActionProbability;
        this.durationMin = durationMin;
        this.durationMax = durationMax;

        recordConstructorArgs("repeat_action_probability", repeatActionProbability,
                "repeat_action_duration", durationMin == durationMax
                        ? (Object) durationMin : new int[]{durationMin, durationMax});
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        lastAction = null;
        isStickyActions = false;
        numRepeats = 0;
        repeatsTaken = 0;
        return env.reset(seed, options);
    }

    @Override
    public ActType action(ActType action) {
        // Either the agent was already "stuck" into repeats, or a new series
        // of repeats is triggered.
        boolean trigger = isStickyActions;
        if (!trigger && lastAction != null) {
            trigger = nextUniform() < repeatActionProbability;
        }
        if (trigger) {
            // If a new series starts, randomly sample its duration.
            if (numRepeats == 0) {
                numRepeats = durationMin + nextInt(durationMax - durationMin + 1);
            }
            action = lastAction;
            isStickyActions = true;
            repeatsTaken += 1;
        }

        // The repeats are done, so the "stuck" status is reset.
        if (isStickyActions && numRepeats == repeatsTaken) {
            isStickyActions = false;
            numRepeats = 0;
            repeatsTaken = 0;
        }

        lastAction = action;
        return action;
    }

    /**
     * The probability of repeating the previous action.
     *
     * @return the repeat probability
     */
    public double getRepeatActionProbability() {
        return repeatActionProbability;
    }

    /**
     * The bounds of the repeat duration.
     *
     * @return a two-element array with the inclusive lower and upper bounds
     */
    public int[] getRepeatActionDurationRange() {
        return new int[]{durationMin, durationMax};
    }

    /**
     * The previous action.
     *
     * @return the last action, or {@code null}
     */
    public ActType getLastAction() {
        return lastAction;
    }

    /**
     * Whether sticky actions are currently being taken.
     *
     * @return {@code true} if the agent is stuck in a repeat series
     */
    public boolean isStickyActions() {
        return isStickyActions;
    }

    /**
     * Draw a uniform random number from the environment's generator.
     *
     * <p>★ Python parity ★ — upstream uses {@code self.np_random.uniform()},
     * i.e. a draw from {@code [0, 1)}.</p>
     *
     * @return the random number
     */
    private double nextUniform() {
        org.bytedeco.pytorch.data.numpy.NPRandomGen.Generator rng = getNpRandom();
        if (rng == null) {
            return 0.0;
        }
        return rng.nextDouble();
    }

    /**
     * Draw an integer from the environment's generator.
     *
     * <p>★ Python parity ★ — upstream uses
     * {@code self.np_random.integers(low, high + 1)}, i.e. an inclusive
     * range.</p>
     *
     * @param bound the exclusive upper bound
     * @return the random integer
     */
    private int nextInt(int bound) {
        if (bound <= 0) {
            return 0;
        }
        org.bytedeco.pytorch.data.numpy.NPRandomGen.Generator rng = getNpRandom();
        if (rng == null) {
            return 0;
        }
        return rng.nextInt(bound);
    }

    @Override
    protected Object localWrapperAttr(String name) {
        switch (name) {
            case "repeat_action_probability":
                return repeatActionProbability;
            case "repeat_action_duration_range":
                return getRepeatActionDurationRange();
            case "last_action":
                return lastAction;
            case "is_sticky_actions":
                return isStickyActions;
            case "num_repeats":
                return numRepeats;
            case "repeats_taken":
                return repeatsTaken;
            default:
                return super.localWrapperAttr(name);
        }
    }
}
