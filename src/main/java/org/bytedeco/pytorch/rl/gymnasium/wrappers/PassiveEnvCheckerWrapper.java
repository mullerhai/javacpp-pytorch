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

import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.gymnasium.logger.Logger;
import org.bytedeco.pytorch.rl.gymnasium.utils.PassiveEnvChecker;

/**
 * A passive wrapper that surrounds the {@code step}, {@code reset} and
 * {@code render} functions to check they follow Gymnasium's API.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium/wrappers/common.py} {@code class PassiveEnvChecker}:</p>
 *
 * <pre>{@code
 * class PassiveEnvChecker(gym.Wrapper[ObsType, ActType, ObsType, ActType]):
 *     def __init__(self, env: gym.Env[ObsType, ActType]):
 *         gym.utils.RecordConstructorArgs.__init__(self)
 *         gym.Wrapper.__init__(self, env)
 *         ...
 *         self.checked_reset: bool = False
 *         self.checked_step: bool = False
 *         self.checked_render: bool = False
 *         self.close_called: bool = False
 *         self.checked_data_reuse: bool = False
 *         self._previous_data: tuple[ObsType, dict[str, Any]] | None = None
 * }</pre>
 *
 * <p>This wrapper is automatically applied during {@code gym.make()} and can
 * be disabled with {@code disable_env_checker = true}.  There is no vector
 * version of this wrapper.</p>
 *
 * <p>★ Example ★</p>
 *
 * <pre>{@code
 * Env<String, Integer> env = new PassiveEnvCheckerWrapper<>(rawEnv);
 * env.reset(42, null);
 * StepResult<String> result = env.step(0);
 * }</pre>
 *
 * @param <ObsType> Observation type
 * @param <ActType> Action type
 */
public class PassiveEnvCheckerWrapper<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** Whether the first {@code reset()} has been checked. */
    private boolean checkedReset = false;

    /** Whether the first {@code step()} has been checked. */
    private boolean checkedStep = false;

    /** Whether the first {@code render()} has been checked. */
    private boolean checkedRender = false;

    /** Whether {@code close()} has been called. */
    private boolean closeCalled = false;

    /** Whether the data-reuse check has been completed. */
    private boolean checkedDataReuse = false;

    /** The previous observation, used for the data-reuse check. */
    private Object previousObs = null;

    /** The previous info, used for the data-reuse check. */
    private Map<String, Object> previousInfo = null;

    /**
     * Create a PassiveEnvChecker wrapper.
     *
     * <p>The observation and action spaces are validated at construction
     * time, exactly like upstream.</p>
     *
     * @param env the environment to wrap
     */
    public PassiveEnvCheckerWrapper(Env<ObsType, ActType> env) {
        super(env);
        if (env.getObservationSpace() == null) {
            throw new IllegalArgumentException("The environment must specify an observation space. "
                    + "https://gymnasium.farama.org/introduction/create_custom_env/");
        }
        if (env.getActionSpace() == null) {
            throw new IllegalArgumentException("The environment must specify an action space. "
                    + "https://gymnasium.farama.org/introduction/create_custom_env/");
        }
        PassiveEnvChecker.checkObservationSpace(env.getObservationSpace());
        PassiveEnvChecker.checkActionSpace(env.getActionSpace());
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        if (!checkedStep) {
            checkedStep = true;
            StepResult<ObsType> result = env.step(action);
            checkStepResult(result, "step");
            PassiveEnvChecker.envDataReusePassiveChecker(
                    previousObs, previousInfo, result.observation(), result.info(), "reset", "step");
            previousObs = result.observation();
            previousInfo = result.info();
            return result;
        }
        StepResult<ObsType> result = env.step(action);
        if (!checkedDataReuse) {
            checkStepResult(result, "step");
            PassiveEnvChecker.envDataReusePassiveChecker(
                    previousObs, previousInfo, result.observation(), result.info(), "step", "step");
            previousObs = null;
            previousInfo = null;
            checkedDataReuse = true;
        }
        return result;
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        if (!checkedReset) {
            checkedReset = true;
            ObsResult<ObsType> result = env.reset(seed, options);
            checkResetResult(result);
            previousObs = result.observation();
            previousInfo = result.info();
            return result;
        }
        return env.reset(seed, options);
    }

    @Override
    public Object render() {
        if (!checkedRender) {
            checkedRender = true;
            Object result = env.render();
            PassiveEnvChecker.checkRenderReturn(env.getRenderMode(), result);
            return result;
        }
        return env.render();
    }

    @Override
    public void close() {
        if (!closeCalled) {
            closeCalled = true;
            env.close();
            return;
        }
        env.close();
    }

    /**
     * Validate the result of a {@code step()} call.
     *
     * @param result the step result
     * @param methodName the name of the method
     */
    private void checkStepResult(StepResult<ObsType> result, String methodName) {
        if (result == null) {
            Logger.warn("The result returned by the `%s()` method was null, expected a "
                    + "tuple of (obs, reward, terminated, truncated, info).", methodName);
            return;
        }
        if (Double.isNaN(result.reward())) {
            Logger.warn("The reward returned by the `%s()` method was not a number.", methodName);
        }
        if (result.info() == null) {
            Logger.warn("The info returned by the `%s()` method was not a dictionary.", methodName);
        }
        PassiveEnvChecker.checkObs(result.observation(), env.getObservationSpace(), methodName);
    }

    /**
     * Validate the result of a {@code reset()} call.
     *
     * @param result the reset result
     */
    private void checkResetResult(ObsResult<ObsType> result) {
        if (result == null) {
            Logger.warn("The result returned by the `reset()` method was null, expected a "
                    + "tuple of (obs, info).");
            return;
        }
        if (result.info() == null) {
            Logger.warn("The info returned by the `reset()` method was not a dictionary.");
        }
        PassiveEnvChecker.checkObs(result.observation(), env.getObservationSpace(), "reset");
    }

    @Override
    protected Object localWrapperAttr(String name) {
        if ("checked_reset".equals(name)) {
            return checkedReset;
        }
        if ("checked_step".equals(name)) {
            return checkedStep;
        }
        if ("checked_render".equals(name)) {
            return checkedRender;
        }
        if ("close_called".equals(name)) {
            return closeCalled;
        }
        if ("checked_data_reuse".equals(name)) {
            return checkedDataReuse;
        }
        return super.localWrapperAttr(name);
    }

    /**
     * The environment specification of the wrapped environment.
     *
     * <p>★ Python parity ★ — direct port of the {@code spec} property of
     * {@code PassiveEnvChecker}:</p>
     *
     * <pre>{@code
     * @property
     * def spec(self) -> EnvSpec | None:
     *     """Returns the :attr:`EnvSpec` of the wrapped environment."""
     *     return self.env.spec
     * }</pre>
     *
     * @return the specification of the wrapped environment
     */
    @Override
    public EnvSpec<?, ?> getSpec() {
        return env.getSpec();
    }
}
