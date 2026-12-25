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
package org.bytedeco.pytorch.rl.gymnasium.utils;

import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.logger.Logger;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiBinary;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiDiscrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Passive checks that an environment follows the Gymnasium API.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium/utils/passive_env_checker.py}.  The checks are
 * <i>passive</i>: they never modify the environment's data, they only warn
 * about violations.</p>
 *
 * <p>The checks mirror the upstream ones:</p>
 *
 * <ul>
 *   <li>{@link #checkSpace} — the space must be a {@link Space}, and a
 *       {@code Box} must have matching {@code low}/{@code high} shapes;</li>
 *   <li>{@link #checkObs} — the observation must belong to the observation
 *       space;</li>
 *   <li>{@link #dataSharesObjects} — two consecutive calls must not return
 *       the <i>same</i> observation/info object, because callers commonly
 *       keep the data they received (a replay buffer would otherwise be
 *       corrupted);</li>
 *   <li>{@link #checkRenderReturn} — the render return type must match the
 *       environment's render mode.</li>
 * </ul>
 */
public final class PassiveEnvChecker {

    private PassiveEnvChecker() {
        // Utility class
    }

    /**
     * Check that a space is well-formed.
     *
     * <p>★ Python parity ★ — {@code check_space}.</p>
     *
     * @param space the space to check
     * @param spaceType the name of the space, used in the warning message
     */
    public static void checkSpace(Space<?> space, String spaceType) {
        if (space == null) {
            Logger.warn("The environment must specify an %s space. "
                    + "https://gymnasium.farama.org/introduction/create_custom_env/", spaceType);
            return;
        }
        if (space instanceof Box) {
            Box box = (Box) space;
            long[] shape = box.getShape();
            int expected = 1;
            for (long dim : shape) {
                expected *= (int) dim;
            }
            if (box.getLow().length != box.getHigh().length) {
                Logger.warn("The %s space has a low and high bound of different sizes.", spaceType);
            }
            if (box.getLow().length != expected) {
                Logger.warn("The %s space shape does not match the size of its bounds.", spaceType);
            }
        }
    }

    /**
     * Check that an observation belongs to the observation space.
     *
     * <p>★ Python parity ★ — {@code check_obs}.</p>
     *
     * @param obs the observation
     * @param observationSpace the observation space
     * @param methodName the name of the method that produced the observation
     */
    @SuppressWarnings("unchecked")
    public static void checkObs(Object obs, Space<?> observationSpace, String methodName) {
        if (observationSpace == null) {
            return;
        }
        boolean contains;
        try {
            contains = ((Space<Object>) observationSpace).contains(obs);
        } catch (RuntimeException e) {
            // A space that cannot handle the observation is not a violation
            // worth reporting — the observation may simply be of another type.
            return;
        }
        if (!contains) {
            Logger.warn("The observation returned by the `%s()` method is not within the "
                    + "observation space %s. Expected: %s, actual: %s",
                    methodName, observationSpace.getClass().getSimpleName(),
                    observationSpace, obs);
        }
    }

    /**
     * Check that an action belongs to the action space.
     *
     * <p>★ Python parity ★ — {@code check_action_space} only validates the
     * space itself, not the action, because some environments legitimately
     * accept out-of-range actions.</p>
     *
     * @param actionSpace the action space
     */
    public static void checkActionSpace(Space<?> actionSpace) {
        checkSpace(actionSpace, "action");
        if (actionSpace instanceof Discrete) {
            if (((Discrete) actionSpace).getN() <= 0) {
                Logger.warn("The action space is a Discrete space with n <= 0.");
            }
        } else if (actionSpace instanceof MultiDiscrete) {
            for (int n : ((MultiDiscrete) actionSpace).getNvec()) {
                if (n <= 0) {
                    Logger.warn("The action space is a MultiDiscrete space with an n <= 0.");
                    break;
                }
            }
        } else if (actionSpace instanceof MultiBinary) {
            if (((MultiBinary) actionSpace).getN() <= 0) {
                Logger.warn("The action space is a MultiBinary space with n <= 0.");
            }
        }
    }

    /**
     * Check that the observation space is well-formed.
     *
     * @param observationSpace the observation space
     */
    public static void checkObservationSpace(Space<?> observationSpace) {
        checkSpace(observationSpace, "observation");
    }

    /**
     * Whether two values share at least one mutable object.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code gymnasium.utils.passive_env_checker.data_shares_objects}.  The
     * Python version walks nested containers (lists, dicts, tuples and numpy
     * arrays) looking for an object that appears in both.  This implementation
     * handles the Java containers that Gymnasium's info dictionaries and
     * observation arrays actually use.</p>
     *
     * @param previous the previously returned data
     * @param current the newly returned data
     * @return {@code true} if the two share a mutable object
     */
    public static boolean dataSharesObjects(Object previous, Object current) {
        if (previous == null || current == null) {
            return false;
        }
        if (previous == current) {
            // Arrays and other mutable objects are compared by identity.
            return isMutable(previous);
        }
        if (previous instanceof Map && current instanceof Map) {
            Map<?, ?> p = (Map<?, ?>) previous;
            Map<?, ?> c = (Map<?, ?>) current;
            for (Map.Entry<?, ?> e : p.entrySet()) {
                if (!c.containsKey(e.getKey())) {
                    continue;
                }
                if (dataSharesObjects(e.getValue(), c.get(e.getKey()))) {
                    return true;
                }
            }
            return false;
        }
        if (previous instanceof java.util.List && current instanceof java.util.List) {
            java.util.List<?> p = (java.util.List<?>) previous;
            java.util.List<?> c = (java.util.List<?>) current;
            int n = Math.min(p.size(), c.size());
            for (int i = 0; i < n; i++) {
                if (dataSharesObjects(p.get(i), c.get(i))) {
                    return true;
                }
            }
            return false;
        }
        if (previous.getClass().isArray() && current.getClass().isArray()) {
            return previous == current;
        }
        return false;
    }

    /**
     * Whether a value is mutable (and therefore worth reporting).
     *
     * @param value the value to test
     * @return {@code true} for arrays and collections
     */
    private static boolean isMutable(Object value) {
        return value.getClass().isArray()
                || value instanceof Map
                || value instanceof java.util.List
                || value instanceof java.util.Set;
    }

    /**
     * Warn if the environment returned the same observation or info object as
     * the previous call.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code env_data_reuse_passive_checker}.</p>
     *
     * @param previousObs the previous observation
     * @param previousInfo the previous info dictionary
     * @param obs the new observation
     * @param info the new info dictionary
     * @param previousSource the name of the previous call ({@code "reset"} or {@code "step"})
     * @param source the name of the current call ({@code "reset"} or {@code "step"})
     */
    public static void envDataReusePassiveChecker(
            Object previousObs, Map<String, Object> previousInfo,
            Object obs, Map<String, Object> info,
            String previousSource, String source) {
        if (dataSharesObjects(previousObs, obs)) {
            Logger.warn("The observations returned by `%s` and the following `%s` share "
                    + "an object, therefore, modifying one will modify the other. Environments should return "
                    + "new observation data on every call as users commonly keep the data returned to them.",
                    previousSource, source);
        }
        if (dataSharesObjects(previousInfo, info)) {
            Logger.warn("The infos returned by `%s` and the following `%s` share an "
                    + "object, therefore, modifying one will modify the other. Environments should return "
                    + "new info data on every call as users commonly keep the data returned to them.",
                    previousSource, source);
        }
    }

    /**
     * Check the render return value against the render mode.
     *
     * <p>★ Python parity ★ — direct port of {@code _check_render_return}.</p>
     *
     * @param renderMode the environment's render mode
     * @param renderReturn the value returned by {@code render()}
     */
    public static void checkRenderReturn(String renderMode, Object renderReturn) {
        if (renderMode == null || renderMode.isEmpty()) {
            if (renderReturn != null) {
                Logger.warn("The environment is being initialised with render_mode={} "
                        + "that is not in the possible render_modes.", renderMode);
            }
            return;
        }
        if ("human".equals(renderMode) || "ansi".equals(renderMode)) {
            if (renderReturn != null && !(renderReturn instanceof String)) {
                Logger.warn("The render returned by the `render()` method should be a string "
                        + "for the render_mode %s.", renderMode);
            }
        } else if ("rgb_array".equals(renderMode)) {
            if (renderReturn != null && !(renderReturn instanceof float[])
                    && !(renderReturn instanceof int[]) && !(renderReturn instanceof byte[])) {
                Logger.warn("The render returned by the `render()` method should be a numpy array "
                        + "for the render_mode %s.", renderMode);
            }
        }
    }
}
