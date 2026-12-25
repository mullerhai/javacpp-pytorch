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
package org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env;

import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;

/**
 * NaN / Inf checking wrapper for vectorized environments.
 *
 * <p>
 * Mirrors Python's {@code stable_baselines3.common.vec_env.vec_check_nan.VecCheckNan}.
 * Wraps a {@link VecEnv} and inspects every {@link #step(Tensor[])} /
 * {@link #reset()} call: any NaN or Inf (when {@code checkInf=true}) in the action, observation
 * or reward vector is reported either as an exception (when {@code raiseException=true}) or as
 * a warning.
 * </p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * VecEnv safe = new VecCheckNan(env, true);     // raise ValueError on NaN
 * VecEnv soft = new VecCheckNan(env, false);    // warn instead
 * }</pre>
 *
 * <p>The wrapped env must use a {@link Box} (or Dict of
 * Boxes) observation space; {@code Dict} action spaces are explicitly unsupported, matching
 * the Python implementation.</p>
 */
public class VecCheckNan extends VecEnvWrapper {

    /** Whether to throw an exception when NaN/Inf is detected. */
    private boolean raiseException;

    /** When {@code true}, only emit the first warning. */
    private boolean warnOnce;

    /** When {@code true}, also check for +/-Inf (not just NaN). */
    private boolean checkInf;

    /** Internal: whether the user has already been warned. */
    private boolean userWarned = false;

    /** Cache of last actions (for error message context). */
    private Tensor[] lastActions;

    /** Cache of last observations (for error message context). */
    private Tensor[] lastObservations;

    public VecCheckNan(VecEnv env) {
        this(env, false, true, true);
    }

    public VecCheckNan(VecEnv env, boolean raiseException) {
        this(env, raiseException, true, true);
    }

    /**
     * Full constructor.
     *
     * @param env              underlying VecEnv.
     * @param raiseException   if true, raise a {@link IllegalStateException} instead of
     *                          printing a warning.
     * @param warnOnce         if true and not raising, only print the first one.
     * @param checkInf         if true, also flag +/-Inf in addition to NaN.
     */
    public VecCheckNan(VecEnv env, boolean raiseException, boolean warnOnce, boolean checkInf) {
        super(env);
        this.raiseException = raiseException;
        this.warnOnce = warnOnce;
        this.checkInf = checkInf;

        if (env.getActionSpace() instanceof Dict) {
            throw new UnsupportedOperationException("VecCheckNan doesn't support dict action spaces");
        }
    }

    @Override
    public Tensor[] reset() {
        Tensor[] obs = venv.reset();
        this.lastObservations = obs;
        checkValue("reset", obs);
        return obs;
    }

    @Override
    public StepResult<Tensor>[] step(Tensor[] actions) {
        this.lastActions = actions;
        checkValue("step_async", actions);

        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] results = (StepResult<Tensor>[]) venv.step(actions);
        this.lastObservations = extractObs(results);
        checkStepResult("step_wait", results);
        return results;
    }

    private static Tensor[] extractObs(StepResult<Tensor>[] results) {
        Tensor[] arr = new Tensor[results.length];
        for (int i = 0; i < results.length; i++) {
            arr[i] = results[i].observation();
        }
        return arr;
    }

    /**
     * Validate per-env entries of the {@link StepResult}. Mirrors Python's
     * {@code _check_val(event="step_wait", observations, rewards, dones)}.
     */
    private void checkStepResult(String event, StepResult<Tensor>[] results) {
        for (int i = 0; i < results.length; i++) {
            StepResult<Tensor> r = results[i];
            java.util.List<String> found = new java.util.ArrayList<>();
            checkTensorValue(found, "observations", r.observation());
            Float reward = (float) r.reward();
            if (Float.isNaN(reward)) found.add("rewards:nan");
            else if (checkInf && Float.isInfinite(reward)) found.add("rewards:inf");
            if (!found.isEmpty()) {
                reportIssues(event, found);
            }
        }
    }

    /**
     * Inspect a named value (Tensor array, list, dict or tuple) for NaN/Inf.
     */
    private void checkValue(String event, Object value) {
        checkValue(event, "actions", value);
    }

    /**
     * Check a named value for NaN / Inf and report the issues found.
     *
     * <p><b>对应 Python：{@code VecCheckNan._check_val}
     * （{@code common/vec_env/vec_check_nan.py:67-95}）。</b></p>
     *
     * <p>Python 语义：遍历 {@code kwargs} —— 对 ndarray / list 用
     * {@link #checkArrayValue}，对 dict 递归到 {@code name.key}，
     * 对 tuple 递归到 {@code name.idx}；其它类型直接抛
     * {@code TypeError}。若 {@code warn_once} 且已经警告过，则跳过检查。</p>
     *
     * @param event  the event name ({@code reset} / {@code step_async} / {@code step_wait})
     * @param name   the value name
     * @param value  the value to check
     */
    public void checkVal(String event, String name, Object value) {
        checkValue(event, name, value);
    }

    /**
     * Check a single array-like value for Inf and NaN.
     *
     * <p><b>对应 Python：{@code VecCheckNan.check_array_value}
     * （{@code common/vec_env/vec_check_nan.py:50-65}）。</b></p>
     *
     * <pre>{@code
     * found = []
     * has_nan = np.any(np.isnan(value))
     * has_inf = self.check_inf and np.any(np.isinf(value))
     * if has_inf:
     *     found.append((name, "inf"))
     * if has_nan:
     *     found.append((name, "nan"))
     * return found
     * }</pre>
     *
     * <p>注意 Python 的<b>顺序</b>：先 {@code inf} 后 {@code nan}。</p>
     *
     * @param name  the name of the value being checked
     * @param value the value (Tensor / array) to check
     * @return the list of issues found, each entry {@code "name:inf"} / {@code "name:nan"}
     */
    public java.util.List<String> checkArrayValue(String name, Object value) {
        java.util.List<String> found = new java.util.ArrayList<>();
        if (value == null) return found;
        boolean hasNan = false;
        boolean hasInf = false;
        try {
            if (value instanceof Tensor) {
                Tensor t = (Tensor) value;
                try { hasNan = t.isnan().any().item_bool(); } catch (Throwable ignored) {}
                if (checkInf) {
                    try { hasInf = t.isinf().any().item_bool(); } catch (Throwable ignored) {}
                }
            } else if (value instanceof float[]) {
                for (float v : (float[]) value) {
                    if (Float.isNaN(v)) { hasNan = true; break; }
                    if (checkInf && Float.isInfinite(v)) { hasInf = true; break; }
                }
            } else if (value instanceof Object[]) {
                for (Object inner : (Object[]) value) {
                    java.util.List<String> sub = checkArrayValue(name, inner);
                    if (sub.contains(name + ":nan")) { hasNan = true; }
                    if (sub.contains(name + ":inf")) { hasInf = true; }
                }
            } else if (value instanceof java.util.List) {
                for (Object inner : (java.util.List<?>) value) {
                    java.util.List<String> sub = checkArrayValue(name, inner);
                    if (sub.contains(name + ":nan")) { hasNan = true; }
                    if (sub.contains(name + ":inf")) { hasInf = true; }
                }
            } else if (value instanceof Map) {
                for (Map.Entry<?, ?> e : ((Map<?, ?>) value).entrySet()) {
                    java.util.List<String> sub =
                            checkArrayValue(name + "." + e.getKey(), e.getValue());
                    found.addAll(sub);
                }
            }
        } catch (Throwable t) {
            // fall through: treat unsupported values as clean
        }
        // Python 顺序：先 inf 后 nan
        if (hasInf) found.add(0, name + ":inf");
        if (hasNan) found.add(hasInf ? 1 : 0, name + ":nan");
        return found;
    }

    /**
     * Mirrors Python's {@code _check_val} which iterates {@code kwargs.items()}.
     */
    private void checkValue(String event, String name, Object value) {
        if (!raiseException && warnOnce && userWarned) return;

        java.util.List<String> found = new java.util.ArrayList<>();
        checkScalarLike(found, name, value);
        if (!found.isEmpty()) {
            reportIssues(event, found);
        }
    }

    @SuppressWarnings("unchecked")
    private void checkScalarLike(java.util.List<String> found, String name, Object value) {
        if (value instanceof Tensor) {
            checkTensorValue(found, name, (Tensor) value);
        } else if (value instanceof List) {
            checkList(found, name, (List<Object>) value);
        } else if (value instanceof Map) {
            checkMap(found, name, (Map<String, Object>) value);
        } else if (value instanceof Object[]) {
            checkArray(found, name, (Object[]) value);
        } else if (value != null && value.getClass().isArray() && value.getClass().getComponentType().isPrimitive()) {
            // primitive arrays: already safe by construction (no NaN sentinel unless float)
            checkPrimitiveArray(found, name, value);
        } else {
            throw new IllegalArgumentException("Unsupported observation type " + (value == null ? "null" : value.getClass()));
        }
    }

    private void checkList(java.util.List<String> found, String name, List<Object> list) {
        for (Object inner : list) {
            checkScalarLike(found, name, inner);
        }
    }

    private void checkArray(java.util.List<String> found, String name, Object[] arr) {
        for (Object inner : arr) {
            checkScalarLike(found, name, inner);
        }
    }

    private void checkMap(java.util.List<String> found, String name, Map<String, Object> map) {
        for (Map.Entry<String, Object> e : map.entrySet()) {
            checkScalarLike(found, name + "." + e.getKey(), e.getValue());
        }
    }

    private void checkPrimitiveArray(java.util.List<String> found, String name, Object arr) {
        if (arr instanceof float[]) {
            for (float v : (float[]) arr) {
                if (Float.isNaN(v)) { found.add(name + ":nan"); return; }
                if (checkInf && Float.isInfinite(v)) { found.add(name + ":inf"); return; }
            }
        }
    }

    /**
     * Tensor-aware NaN/Inf scan. Mirrors {@code numpy.isnan} + {@code numpy.isinf}.
     */
    private void checkTensorValue(java.util.List<String> found, String name, Tensor t) {
        if (t == null) return;
        try {
            if (t.isnan().any().item_bool()) {
                found.add(name + ":nan");
                return;
            }
        } catch (Throwable ignore) { /* isnan not available */ }
        if (checkInf) {
            try {
                if (t.isinf().any().item_bool()) {
                    found.add(name + ":inf");
                }
            } catch (Throwable ignore) { /* isinf not available */ }
        }
    }

    private void reportIssues(String event, java.util.List<String> found) {
        userWarned = true;
        StringBuilder msg = new StringBuilder();
        for (int i = 0; i < found.size(); i++) {
            msg.append("found ").append(found.get(i));
            if (i != found.size() - 1) msg.append(", ");
        }
        msg.append(".\nOriginated from the ");
        switch (event) {
            case "reset":
                msg.append("environment observation (at reset)");
                break;
            case "step_wait":
                msg.append("environment, Last given value was: \n\taction=").append(tensorSummary(lastActions));
                break;
            case "step_async":
                msg.append("RL model, Last given value was: \n\tobservations=").append(tensorSummary(lastObservations));
                break;
            default:
                throw new IllegalStateException("Internal error: unknown event " + event);
        }
        if (raiseException) {
            throw new IllegalStateException(msg.toString());
        } else {
            System.err.println("[VecCheckNan] WARNING: " + msg);
        }
    }

    private static String tensorSummary(Object t) {
        if (t == null) return "null";
        if (t instanceof Tensor[]) {
            Tensor[] arr = (Tensor[]) t;
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < arr.length; i++) {
                if (i > 0) sb.append(", ");
                sb.append(arr[i] == null ? "null" : "Tensor(" + arr[i].sizes() + ")");
            }
            return sb.append("]").toString();
        }
        if (t instanceof Tensor) {
            return "Tensor(" + ((Tensor) t).sizes() + ")";
        }
        return String.valueOf(t);
    }

    public boolean isRaiseException() { return raiseException; }
    public void setRaiseException(boolean raiseException) { this.raiseException = raiseException; }
    public boolean isWarnOnce() { return warnOnce; }
    public void setWarnOnce(boolean warnOnce) { this.warnOnce = warnOnce; }
    public boolean isCheckInf() { return checkInf; }
    public void setCheckInf(boolean checkInf) { this.checkInf = checkInf; }
}