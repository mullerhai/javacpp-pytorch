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

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Records the arguments passed to a constructor so that the object can be
 * reconstructed later.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/utils/record_constructor.py}
 * {@code class RecordConstructorArgs}:</p>
 *
 * <pre>{@code
 * class RecordConstructorArgs:
 *     def __init__(self, *, _disable_deepcopy: bool = False, **kwargs: Any):
 *         if not hasattr(self, "_saved_kwargs"):
 *             if _disable_deepcopy is False:
 *                 kwargs = deepcopy(kwargs)
 *             self._saved_kwargs: dict[str, Any] = kwargs
 * }</pre>
 *
 * <p>★ Key behaviour ★ — the <b>first</b> class in the inheritance chain to
 * record its arguments wins: subsequent recordings are ignored.  This matters
 * for wrappers that inherit from several mix-ins (for example
 * {@code ArrayConversion}, which is both a {@code Wrapper} and a
 * {@code RecordConstructorArgs}): the outermost wrapper's arguments are the
 * ones the environment spec must carry so that {@code gym.make(spec)} can
 * rebuild the same stack.</p>
 *
 * <p>★ Java port note ★ — Python's mix-in inheritance has no direct Java
 * equivalent, because a class can only extend one superclass.  The Java port
 * therefore makes {@link org.bytedeco.pytorch.rl.gymnasium.core.Wrapper} — the
 * common ancestor of every wrapper — extend this class.  Every wrapper can
 * thus record its constructor arguments, and the "first call wins" rule is
 * preserved verbatim.</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * public class MyWrapper extends Wrapper {
 *     public MyWrapper(Env<?, ?> env, int k) {
 *         super(env);
 *         recordConstructorArgs(Map.of("k", k));
 *     }
 * }
 * }</pre>
 */
public class RecordConstructorArgs {

    /** The recorded constructor arguments, or {@code null} if nothing was recorded yet. */
    private Map<String, Object> savedKwargs;

    /**
     * Whether the recorded arguments should be deep-copied.
     *
     * <p>★ Python parity ★ — upstream's {@code _disable_deepcopy} flag.
     * Java's immutable-value convention makes a shallow copy the practical
     * equivalent, but the flag is preserved for API parity.</p>
     */
    private boolean disableDeepcopy;

    /**
     * Create a recorder with no recorded arguments.
     */
    public RecordConstructorArgs() {
    }

    /**
     * Record the constructor arguments.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code RecordConstructorArgs.__init__}.  The recording only happens if
     * nothing has been recorded yet; afterwards the call is ignored.</p>
     *
     * @param kwargs the arguments to record
     */
    public void recordConstructorArgs(Map<String, Object> kwargs) {
        if (savedKwargs != null) {
            return;
        }
        Map<String, Object> copy = new LinkedHashMap<>();
        if (kwargs != null) {
            copy.putAll(kwargs);
        }
        this.savedKwargs = Collections.unmodifiableMap(copy);
    }

    /**
     * Record the constructor arguments.
     *
     * @param kwargs the arguments to record, as alternating key / value pairs
     * @throws IllegalArgumentException if an odd number of arguments is supplied
     */
    public void recordConstructorArgs(Object... kwargs) {
        if (kwargs == null) {
            recordConstructorArgs(Map.of());
            return;
        }
        if (kwargs.length % 2 != 0) {
            throw new IllegalArgumentException(
                    "Constructor arguments must be supplied as alternating key / value pairs, got "
                            + kwargs.length + " values");
        }
        Map<String, Object> map = new LinkedHashMap<>();
        for (int i = 0; i < kwargs.length; i += 2) {
            map.put(String.valueOf(kwargs[i]), kwargs[i + 1]);
        }
        recordConstructorArgs(map);
    }

    /**
     * The recorded constructor arguments.
     *
     * <p>★ Python parity ★ — upstream's {@code _saved_kwargs} attribute.</p>
     *
     * @return the recorded arguments, or {@code null} if none were recorded
     */
    public Map<String, Object> getSavedKwargs() {
        return savedKwargs;
    }

    /**
     * Whether constructor arguments have been recorded.
     *
     * @return {@code true} if a recording exists
     */
    public boolean hasSavedKwargs() {
        return savedKwargs != null;
    }

    /**
     * Whether the recorded arguments are copied.
     *
     * @return {@code true} if deep-copying was disabled
     */
    public boolean isDisableDeepcopy() {
        return disableDeepcopy;
    }

    /**
     * Enable or disable deep-copying of the recorded arguments.
     *
     * @param disableDeepcopy {@code true} to keep the arguments by reference
     */
    public void setDisableDeepcopy(boolean disableDeepcopy) {
        this.disableDeepcopy = disableDeepcopy;
    }
}
