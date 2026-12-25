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

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Objects that are pickled and unpickled via their constructor arguments.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/utils/ezpickle.py} {@code class EzPickle}:</p>
 *
 * <pre>{@code
 * class EzPickle:
 *     def __init__(self, *args: object, **kwargs: object) -> None:
 *         self._ezpickle_args = args
 *         self._ezpickle_kwargs = kwargs
 *
 *     def __getstate__(self) -> dict[str, Any]:
 *         return {"_ezpickle_args": self._ezpickle_args,
 *                 "_ezpickle_kwargs": self._ezpickle_kwargs}
 *
 *     def __setstate__(self, d: dict[str, Any]) -> None:
 *         out = type(self)(*d["_ezpickle_args"], **d["_ezpickle_kwargs"])
 *         self.__dict__.update(out.__dict__)
 * }</pre>
 *
 * <p>This is generally needed only for environments which wrap C/C++ code,
 * such as MuJoCo and Atari: those objects cannot be pickled by their native
 * state, so the object is instead <i>reconstructed</i> from the arguments its
 * constructor received.</p>
 *
 * <p>★ Java note ★ — Java has no {@code __getstate__} / {@code __setstate__}
 * protocol, so the same information is exposed through
 * {@link #getEzPickleArgs()} / {@link #getEzPickleKwargs()} and consumed by
 * the project's serialization layer.  {@link #getState()} and
 * {@link #setState(Map)} provide the direct analogue of the Python hooks.</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * public class MyEnv extends Env<float[], Integer> implements EzPickle {
 *     public MyEnv(RenderMode mode) {
 *         super(mode);
 *         ezPickle(mode);
 *     }
 * }
 * }</pre>
 */
public class EzPickle {

    /** The positional constructor arguments. */
    private Object[] ezPickleArgs = new Object[0];

    /** The keyword constructor arguments. */
    private Map<String, Object> ezPickleKwargs = new LinkedHashMap<>();

    /**
     * Create an EzPickle with no recorded arguments.
     */
    public EzPickle() {
    }

    /**
     * Record the constructor arguments.
     *
     * @param args the positional arguments
     * @param kwargs the keyword arguments
     */
    public EzPickle(Object[] args, Map<String, Object> kwargs) {
        ezPickle(args, kwargs);
    }

    /**
     * Record the constructor arguments.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code EzPickle.__init__}.</p>
     *
     * @param args the positional arguments
     * @param kwargs the keyword arguments
     */
    public void ezPickle(Object[] args, Map<String, Object> kwargs) {
        this.ezPickleArgs = args == null ? new Object[0] : args.clone();
        this.ezPickleKwargs = kwargs == null ? new LinkedHashMap<>() : new LinkedHashMap<>(kwargs);
    }

    /**
     * Record the constructor arguments.
     *
     * @param args the positional arguments
     */
    public void ezPickle(Object... args) {
        ezPickle(args, null);
    }

    /**
     * The recorded positional constructor arguments.
     *
     * @return a copy of the positional arguments
     */
    public Object[] getEzPickleArgs() {
        return ezPickleArgs.clone();
    }

    /**
     * The recorded keyword constructor arguments.
     *
     * @return a copy of the keyword arguments
     */
    public Map<String, Object> getEzPickleKwargs() {
        return new LinkedHashMap<>(ezPickleKwargs);
    }

    /**
     * The object state.
     *
     * <p>★ Python parity ★ — direct port of {@code EzPickle.__getstate__}.</p>
     *
     * @return the state map
     */
    public Map<String, Object> getState() {
        Map<String, Object> state = new LinkedHashMap<>();
        state.put("_ezpickle_args", ezPickleArgs.clone());
        state.put("_ezpickle_kwargs", new LinkedHashMap<>(ezPickleKwargs));
        return state;
    }

    /**
     * Restore the object state.
     *
     * <p>★ Python parity ★ — direct port of {@code EzPickle.__setstate__}.
     * Java has no {@code __dict__} to update, so the recorded arguments are
     * restored into this object; a subclass that needs to refresh derived
     * state should override this method.</p>
     *
     * @param state the state map, as produced by {@link #getState()}
     */
    @SuppressWarnings("unchecked")
    public void setState(Map<String, Object> state) {
        if (state == null) {
            return;
        }
        Object args = state.get("_ezpickle_args");
        if (args instanceof Object[]) {
            this.ezPickleArgs = ((Object[]) args).clone();
        }
        Object kwargs = state.get("_ezpickle_kwargs");
        if (kwargs instanceof Map) {
            this.ezPickleKwargs = new LinkedHashMap<>((Map<String, Object>) kwargs);
        }
    }

    @Override
    public String toString() {
        return "EzPickle(args=" + Arrays.toString(ezPickleArgs) + ", kwargs=" + ezPickleKwargs + ")";
    }
}
