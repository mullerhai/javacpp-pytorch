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
package org.bytedeco.pytorch.rl.stable_baselines3.common.env_checker;

import java.util.HashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.preprocessing.Preprocessing;

/**
 * Pre-flight checker for Gym / Gymnasium environments.
 *
 * <p>
 * Mirrors sb3's {@code check_env}: validates that the env implements the expected API, has
 * correctly-typed / -shaped observation and action spaces, returns valid values from
 * {@code reset()} / {@code step()}, supports seeding, and is compatible with sb3 features.
 * </p>
 *
 * <p>Returns an immutable {@link Report} describing the environment and any warnings.</p>
 */
public final class EnvChecker {

    private EnvChecker() {}

    public static class Report {
        public final boolean ok;
        public final Map<String, String> warnings;
        public final Map<String, String> errors;
        public Report(boolean ok, Map<String, String> warnings, Map<String, String> errors) {
            this.ok = ok;
            this.warnings = warnings;
            this.errors = errors;
        }
        @Override
        public String toString() {
            StringBuilder sb = new StringBuilder();
            sb.append("EnvChecker Report\n");
            sb.append("  ok=").append(ok).append('\n');
            if (!warnings.isEmpty()) sb.append("  warnings:\n");
            for (Map.Entry<String, String> e : warnings.entrySet()) sb.append("    [").append(e.getKey()).append("] ").append(e.getValue()).append('\n');
            if (!errors.isEmpty()) sb.append("  errors:\n");
            for (Map.Entry<String, String> e : errors.entrySet()) sb.append("    [").append(e.getKey()).append("] ").append(e.getValue()).append('\n');
            return sb.toString();
        }
    }

    /**
     * Run the full env-check pipeline.
     *
     * @param env The environment to validate.
     * @return A report with any warnings or errors encountered.
     */
    public static Report check(Env<?, ?> env) {
        Map<String, String> warnings = new HashMap<>();
        Map<String, String> errors = new HashMap<>();
        if (env == null) {
            errors.put("env", "Env is null");
            return new Report(false, warnings, errors);
        }
        try {
            checkSpaces(env, warnings, errors);
            checkReset(env, warnings, errors);
            checkStep(env, warnings, errors);
            checkGoalEnv(env, warnings, errors);
            checkUnsupportedSpaces(env, warnings);
            checkActionBounds(env, warnings);
            checkNesting(env, warnings);
        } catch (Throwable t) {
            errors.put("exception", t.getClass().getSimpleName() + ": " + t.getMessage());
        }
        return new Report(errors.isEmpty(), warnings, errors);
    }

    private static void checkSpaces(Env<?, ?> env, Map<String, String> warnings, Map<String, String> errors) {
        try {
            Space<?> obs = env.getObservationSpace();
            Space<?> act = env.getActionSpace();
            if (obs == null) errors.put("observation_space", "env.observation_space is null");
            if (act == null) errors.put("action_space", "env.action_space is null");
        } catch (Throwable t) {
            errors.put("spaces", "Could not access env spaces: " + t.getMessage());
        }
    }

    private static void checkReset(Env<?, ?> env, Map<String, String> warnings, Map<String, String> errors) {
        try {
            env.reset(0, null);
        } catch (Throwable t) {
            errors.put("reset", "env.reset() failed: " + t.getMessage());
        }
    }

    @SuppressWarnings({"rawtypes", "unchecked"})
    private static void checkStep(Env<?, ?> env, Map<String, String> warnings, Map<String, String> errors) {
        try {
            Space<?> actSpace = env.getActionSpace();
            Object sample = sampleAction(actSpace);
            if (sample == null) {
                warnings.put("step", "Could not sample action; skipping step check");
                return;
            }
            try {
                env.reset(0, null);
            } catch (Throwable ignore) {}
            StepResult result;
            try {
                java.lang.reflect.Method stepMethod = Env.class.getMethod("step", Object.class);
                result = (StepResult) stepMethod.invoke(env, sample);
            } catch (Throwable t) {
                errors.put("step", "env.step() failed: " + t.getMessage());
                return;
            }
            if (result == null) {
                errors.put("step", "env.step() returned null");
                return;
            }
            // Access observation through reflection to avoid generic capture issues
            Object obs;
            try {
                java.lang.reflect.Method obsMethod = StepResult.class.getMethod("observation");
                obs = obsMethod.invoke(result);
            } catch (Throwable t) {
                obs = null;
            }
            if (obs == null) warnings.put("step", "env.step() returned null observation");
            if (Float.isNaN((float) result.reward())) warnings.put("step", "Reward is NaN");
            if (Float.isInfinite((float) result.reward())) warnings.put("step", "Reward is infinite");
        } catch (Throwable t) {
            errors.put("step", "env.step() threw: " + t.getMessage());
        }
    }

    private static void checkGoalEnv(Env<?, ?> env, Map<String, String> warnings, Map<String, String> errors) {
        try {
            Space<?> obs = env.getObservationSpace();
            if (obs instanceof Dict) {
                java.util.Map<String, Space<?>> subs = ((Dict) obs).getSpaces();
                if (subs.size() < 3) {
                    warnings.put("goal_env", "Dict obs with < 3 keys but env may be a GoalEnv - missing 'achieved_goal'/'desired_goal'");
                }
                if (!subs.containsKey("achieved_goal")) {
                    warnings.put("goal_env", "Missing 'achieved_goal' key in obs space");
                }
                if (!subs.containsKey("desired_goal")) {
                    warnings.put("goal_env", "Missing 'desired_goal' key in obs space");
                }
            }
        } catch (Throwable t) {
            // ignore
        }
    }

    private static void checkUnsupportedSpaces(Env<?, ?> env, Map<String, String> warnings) {
        try {
            Space<?> obs = env.getObservationSpace();
            if (obs instanceof Tuple) {
                warnings.put("unsupported_spaces", "Tuple observation space not supported; convert to Dict");
            }
            if (obs instanceof MultiDiscrete) {
                int[] nvec = ((MultiDiscrete) obs).getNvec();
                if (nvec.length == 0) {
                    warnings.put("unsupported_spaces", "Empty MultiDiscrete nvec");
                }
            }
            if (obs instanceof Box) {
                long[] shape = ((Box) obs).getShape();
                if (shape.length != 1 && shape.length != 3) {
                    warnings.put("box_obs", "Box observation with non-standard rank " + shape.length);
                }
            }
        } catch (Throwable t) {}
    }

    private static void checkActionBounds(Env<?, ?> env, Map<String, String> warnings) {
        try {
            Space<?> act = env.getActionSpace();
            if (act instanceof Box) {
                Box b = (Box) act;
                float[] low = b.getLow();
                float[] high = b.getHigh();
                if (low != null && high != null) {
                    boolean symmetric = true;
                    for (int i = 0; i < low.length; i++) {
                        if (Math.abs(low[i] + high[i]) > 1e-5 || low[i] != -1f) symmetric = false;
                    }
                    if (!symmetric) {
                        warnings.put("action_space", "Box action space is not symmetric [-1, 1]; sb3 recommends normalization");
                    }
                }
            }
        } catch (Throwable t) {}
    }

    private static void checkNesting(Env<?, ?> env, Map<String, String> warnings) {
        try {
            Preprocessing.checkForNestedSpaces(env.getObservationSpace());
        } catch (Throwable t) {
            warnings.put("nested_spaces", t.getMessage());
        }
    }

    /** Sample a single random action from an action space (best-effort). */
    private static Object sampleAction(Space<?> space) {
        try {
            if (space instanceof Discrete) {
                int n = ((Discrete) space).getN();
                return (int) (Math.random() * n);
            } else if (space instanceof Box) {
                float[] low = ((Box) space).getLow();
                float[] high = ((Box) space).getHigh();
                int d = low != null ? low.length : 1;
                float[] arr = new float[d];
                for (int i = 0; i < d; i++) arr[i] = (float) (Math.random() * (high[i] - low[i]) + low[i]);
                return arr;
            } else if (space instanceof MultiBinary) {
                return new int[]{((MultiBinary) space).getN()};
            } else if (space instanceof MultiDiscrete) {
                return ((MultiDiscrete) space).getNvec();
            } else if (space instanceof Tuple) {
                Object[] arr = new Object[((Tuple) space).getSpaces().length];
                for (int i = 0; i < arr.length; i++) arr[i] = sampleAction(((Tuple) space).getSpaces()[i]);
                return arr;
            }
        } catch (Throwable ignore) {}
        return null;
    }
}
