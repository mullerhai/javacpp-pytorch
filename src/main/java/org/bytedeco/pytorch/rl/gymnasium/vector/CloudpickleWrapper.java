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
package org.bytedeco.pytorch.rl.gymnasium.vector;

import java.util.function.Supplier;

/**
 * Wrapper that uses a serialisation mechanism to pickle and unpickle the
 * result of a factory.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/vector/utils/misc.py}
 * {@code class CloudpickleWrapper}:</p>
 *
 * <pre>{@code
 * class CloudpickleWrapper(Generic[_EnvT_co]):
 *     """Wrapper that uses cloudpickle to pickle and unpickle the result."""
 *
 *     fn: Callable[[], _EnvT_co]
 *
 *     def __init__(self, fn: Callable[[], _EnvT_co]) -> None:
 *         self.fn = fn
 *
 *     def __getstate__(self) -> bytes:
 *         import cloudpickle
 *         return cloudpickle.dumps(self.fn)
 *
 *     def __setstate__(self, ob: bytes) -> None:
 *         import pickle
 *         self.fn = pickle.loads(ob)
 *
 *     def __call__(self) -> _EnvT_co:
 *         return self.fn()
 * }</pre>
 *
 * <p>★ Why it exists ★ — the asynchronous vector environment creates its
 * sub-environments inside worker threads or processes.  A plain Java lambda
 * cannot cross a process boundary, so the factory is wrapped in a
 * serialisable holder that can be shipped to the worker and reconstructed
 * there.</p>
 *
 * @param <T> the type produced by the factory
 */
public class CloudpickleWrapper<T> implements Supplier<T> {

    /** The wrapped factory. */
    private Supplier<T> fn;

    /** The serialised form of the factory, or {@code null}. */
    private byte[] serialized;

    /**
     * Create a wrapper around a factory.
     *
     * @param fn the factory
     */
    public CloudpickleWrapper(Supplier<T> fn) {
        this.fn = fn;
    }

    /**
     * Create a wrapper around a serialised factory.
     *
     * @param serialized the serialised factory
     */
    public CloudpickleWrapper(byte[] serialized) {
        this.serialized = serialized;
    }

    /**
     * Call the wrapped factory.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code CloudpickleWrapper.__call__}.</p>
     *
     * @return the created object
     */
    @Override
    public T get() {
        if (fn == null) {
            throw new IllegalStateException(
                    "The wrapped factory was deserialised without a callable; "
                            + "use a Java-serializable Supplier implementation");
        }
        return fn.get();
    }

    /**
     * Call the wrapped factory.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code CloudpickleWrapper.__call__}.  The Java port exposes the
     * Python-style name in addition to {@link #get()}, so that the
     * wrapper is a drop-in replacement for Python's callable protocol.</p>
     *
     * @return the created object
     */
    public T call() {
        return get();
    }

    /**
     * The wrapped factory.
     *
     * @return the factory
     */
    public Supplier<T> getFn() {
        return fn;
    }

    /**
     * The serialised form of the factory.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code CloudpickleWrapper.__getstate__}.</p>
     *
     * @return the serialised factory, or {@code null} when the factory is not
     *         serialisable
     */
    public byte[] getState() {
        if (serialized != null) {
            return serialized.clone();
        }
        if (fn instanceof java.io.Serializable) {
            try (java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream();
                 java.io.ObjectOutputStream oos = new java.io.ObjectOutputStream(bos)) {
                oos.writeObject(fn);
                oos.flush();
                return bos.toByteArray();
            } catch (java.io.IOException e) {
                return null;
            }
        }
        return null;
    }

    /**
     * Restore the factory from its serialised form.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code CloudpickleWrapper.__setstate__}.</p>
     *
     * @param state the serialised factory
     */
    @SuppressWarnings("unchecked")
    public void setState(byte[] state) {
        this.serialized = state != null ? state.clone() : null;
        if (state == null) {
            this.fn = null;
            return;
        }
        try (java.io.ByteArrayInputStream bis = new java.io.ByteArrayInputStream(state);
             java.io.ObjectInputStream ois = new java.io.ObjectInputStream(bis)) {
            this.fn = (Supplier<T>) ois.readObject();
        } catch (java.io.IOException | ClassNotFoundException e) {
            throw new IllegalStateException("Unable to deserialize the wrapped factory", e);
        }
    }

    @Override
    public String toString() {
        return "<CloudpickleWrapper " + (fn != null ? fn.getClass().getSimpleName() : "deserialized") + ">";
    }
}
