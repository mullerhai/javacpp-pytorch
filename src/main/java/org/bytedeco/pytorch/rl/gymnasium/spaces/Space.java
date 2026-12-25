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
package org.bytedeco.pytorch.rl.gymnasium.spaces;

import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.data.numpy.NPRandomGen;
import org.bytedeco.pytorch.rl.gymnasium.error.Error;

/**
 * The base class for all Gymnasium spaces.
 *
 * <p>
 * A space defines the valid set of values that observations or actions can take.
 * Each space type represents a different type of data:
 *
 * <ul>
 *   <li>{@link Box} - Continuous bounded space</li>
 *   <li>{@link Discrete} - Finite discrete space</li>
 *   <li>{@link MultiDiscrete} - Cartesian product of discrete spaces</li>
 *   <li>{@link MultiBinary} - Binary array space</li>
 *   <li>{@link Dict} - Dictionary of subspaces</li>
 *   <li>{@link Tuple} - Tuple of subspaces</li>
 * </ul>
 *
 * <h2>★ RNG fidelity ★</h2>
 *
 * <p>
 * Python Gymnasium's {@code Space.np_random} is a
 * {@code numpy.random.Generator} backed by <b>PCG64</b>.  A Java port that
 * uses {@link java.util.Random} or {@link java.util.SplittableRandom} produces
 * a <i>completely different</i> stream, so an episode seeded with
 * {@code seed=42} in Python explores a different trajectory than in Java and
 * the two can never be compared numerically.
 *
 * <p>
 * This class therefore uses {@link NPRandomGen} — the project's bit-exact
 * NumPy PCG64 implementation — exclusively.  Every {@code sample()} in every
 * space draws from that stream, which makes
 * {@code space.sample()} reproduce Python's element for element.
 * </p>
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/spaces/space.py}:</p>
 *
 * <pre>{@code
 * class Space(Generic[_T_co]):
 *     dtype: np.dtype[Any] | None
 *     _shape: tuple[int, ...] | None
 *     _np_random: np.random.Generator | None = None
 *
 *     def __init__(self, shape=None, dtype=None, seed=None):
 *         self._shape = None if shape is None else tuple(shape)
 *         self.dtype = None if dtype is None else np.dtype(dtype)
 *         self._np_random = None
 *         if seed is not None:
 *             if isinstance(seed, np.random.Generator):
 *                 self._np_random = seed
 *             else:
 *                 self.seed(seed)
 *
 *     @property
 *     def np_random(self) -> np.random.Generator:
 *         if self._np_random is None:
 *             self.seed()
 *         if self._np_random is None:
 *             self._np_random, _ = seeding.np_random()
 *         return self._np_random
 *
 *     def seed(self, seed=None) -> int | Any:
 *         self._np_random, np_random_seed = seeding.np_random(seed)
 *         return np_random_seed
 * }</pre>
 *
 * @param <T> The type of elements in this space
 */
public abstract class Space<T> {

    /** The shape of the space. */
    protected long[] shape;

    /**
     * The NumPy-compatible PCG64 generator backing {@code np_random}.
     *
     * <p>★ This must never be replaced by a {@code java.util.Random} ★ — the
     * whole point of this class is bit-exact reproducibility with Python.</p>
     */
    protected NPRandomGen.Generator npRandom;

    /** The dtype of the elements of this space (e.g. {@code "float32"}). */
    protected String dtype;

    /**
     * Create a space with the given shape.
     *
     * @param shape The shape of elements in this space
     */
    public Space(long[] shape) {
        this(shape, null);
    }

    /**
     * Create a space with the given shape and dtype.
     *
     * @param shape The shape of elements in this space (may be {@code null})
     * @param dtype The numpy-style dtype string (may be {@code null})
     */
    public Space(long[] shape, String dtype) {
        this.shape = shape != null ? shape.clone() : new long[0];
        this.dtype = dtype;
        this.npRandom = NPRandomGen.defaultRng();
    }

    /**
     * Sample a random element from this space.
     *
     * <p>
     * Uniform sampling; subclasses that support masks or probability
     * distributions override {@link #sample(Object, double[])}.
     * </p>
     *
     * @return A random element from this space
     */
    public abstract T sample();

    /**
     * Sample a random element, optionally constrained by a mask or a
     * probability distribution.
     *
     * <p>★ Python parity ★ — Python's signature is
     * {@code sample(self, mask=None, probability=None)}.  Exactly one of the
     * two may be supplied; supplying both is an error.</p>
     *
     * @param mask an optional binary mask ({@code 1} = allowed) — only
     *             supported by discrete-like spaces
     * @param probability an optional probability distribution over the elements
     * @return A random element from this space
     * @throws Error if both {@code mask} and {@code probability} are supplied,
     *               or if the space does not support the given argument
     */
    public T sample(Object mask, double[] probability) {
        if (mask != null && probability != null) {
            throw new Error("Only one of `mask` or `probability` can be provided, actual values: mask="
                    + mask + ", probability=" + java.util.Arrays.toString(probability));
        }
        if (mask != null) {
            throw new Error(getClass().getSimpleName() + ".sample does not support a mask");
        }
        if (probability != null) {
            throw new Error(getClass().getSimpleName() + ".sample does not support a probability mask");
        }
        return sample();
    }

    /**
     * Check if a value is contained within this space.
     *
     * @param x The value to check
     * @return true if x is a valid element of this space
     */
    public abstract boolean contains(T x);

    /**
     * Seed the random number generator for this space.
     *
     * <p>★ Python parity ★ — Python's {@code Space.seed()} returns the seed
     * that was actually used, which for a plain integer is the integer itself.
     * This method returns the same value so that callers can record it.</p>
     *
     * @param seed The seed value
     * @return the seed that was applied
     */
    public long seed(long seed) {
        if (seed < 0) {
            throw new Error("Seed must be greater or equal to zero, actual value: " + seed);
        }
        npRandom = NPRandomGen.defaultRng(seed);
        return seed;
    }

    /**
     * Get the shape of the space.
     *
     * @return The shape as an array of dimensions
     */
    public long[] getShape() {
        return shape.clone();
    }

    /**
     * Get the dimension of a flattened representation.
     *
     * @return The total number of elements when flattened
     */
    public abstract int getDim();

    /**
     * Get the numpy-style dtype string.
     *
     * @return The dtype string (e.g., "float32", "int64")
     */
    public String getDtype() {
        return dtype;
    }

    /**
     * Set the numpy-style dtype string.
     *
     * @param dtype The dtype string
     */
    public void setDtype(String dtype) {
        this.dtype = dtype;
    }

    /**
     * Whether this space can be flattened to a {@link Box}.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code gymnasium.spaces.Space.is_np_flattenable}.  Container spaces
     * propagate the answer of their subspaces; {@code Graph} and
     * {@code Sequence} return {@code false} because they contain nested
     * structures that cannot be represented as a flat array.</p>
     *
     * @return {@code true} if the space is numpy-flattenable
     */
    public abstract boolean isNpFlattenable();

    /**
     * Convert a batch of samples to a JSON-serialisable form.
     *
     * <p>★ Python parity ★ — direct port of {@code Space.to_jsonable}.  The
     * default implementation assumes the identity is JSON-able, exactly like
     * Python's.</p>
     *
     * @param samples the samples to convert
     * @return a JSON-serialisable representation
     */
    public Object toJsonable(Iterable<T> samples) {
        java.util.List<T> list = new java.util.ArrayList<>();
        for (T s : samples) {
            list.add(s);
        }
        return list;
    }

    /**
     * Convert a JSON-serialisable form back into a batch of samples.
     *
     * <p>★ Python parity ★ — direct port of {@code Space.from_jsonable}.</p>
     *
     * @param samples the JSON-serialisable samples
     * @return the deserialised samples
     */
    public List<T> fromJsonable(List<?> samples) {
        @SuppressWarnings("unchecked")
        List<T> out = new java.util.ArrayList<>((List<T>) samples);
        return out;
    }

    /**
     * Get the seeded random generator.
     *
     * @return The NumPy-compatible PCG64 generator for this space
     */
    public NPRandomGen.Generator getRandomGenerator() {
        return npRandom;
    }

    /**
     * Get the seeded random generator.
     *
     * @return The NumPy-compatible PCG64 generator for this space
     */
    public NPRandomGen.Generator getNpRandom() {
        return npRandom;
    }

    /**
     * Replace the random generator.
     *
     * @param generator the new generator (must not be {@code null})
     */
    public void setNpRandom(NPRandomGen.Generator generator) {
        if (generator == null) {
            throw new IllegalArgumentException("generator cannot be null");
        }
        this.npRandom = generator;
    }

    @Override
    public abstract String toString();

    @Override
    public abstract boolean equals(Object obj);

    @Override
    public abstract int hashCode();

    /**
     * Restore this space from a serialized (pickled) state.
     *
     * <h2>★ Python parity ★</h2>
     *
     * <p>Direct port of {@code gymnasium/spaces/space.py}
     * {@code Space.__setstate__}:</p>
     *
     * <pre>{@code
     * def __setstate__(self, state):
     *     # Don't mutate the original state
     *     state = dict(state)
     *
     *     # Allow for loading of legacy states.
     *     # See:
     *     #   https://github.com/openai/gym/pull/2397 -- shape
     *     #   https://github.com/openai/gym/pull/1913 -- np_random
     *     #
     *     if "shape" in state:
     *         state["_shape"] = state.get("shape")
     *         del state["shape"]
     *     if "np_random" in state:
     *         state["_np_random"] = state["np_random"]
     *         del state["np_random"]
     *
     *     # Update our state
     *     self.__dict__.update(state)
     * }</pre>
     *
     * <p>★ Why this matters ★ — legacy pickles (produced by Gym v0.2x) store
     * the shape under the key {@code "shape"} and the generator under
     * {@code "np_random"}.  Without this translation, loading such a pickle
     * silently produces a space with a {@code null} shape and a
     * {@code null} generator, which then fails on the first
     * {@code sample()}.</p>
     *
     * @param state the serialized state, as a map of attribute name to value
     */
    public void setState(Map<String, Object> state) {
        if (state == null) {
            return;
        }
        // Don't mutate the original state.
        Map<String, Object> updated = new java.util.LinkedHashMap<>(state);

        // Allow for loading of legacy states.
        // See:
        //   https://github.com/openai/gym/pull/2397 -- shape
        //   https://github.com/openai/gym/pull/1913 -- np_random
        if (updated.containsKey("shape")) {
            updated.put("_shape", updated.get("shape"));
            updated.remove("shape");
        }
        if (updated.containsKey("np_random")) {
            updated.put("_np_random", updated.get("np_random"));
            updated.remove("np_random");
        }

        Object newShape = updated.get("_shape");
        if (newShape instanceof long[]) {
            shape = ((long[]) newShape).clone();
        } else if (newShape instanceof int[]) {
            int[] ints = (int[]) newShape;
            shape = new long[ints.length];
            for (int i = 0; i < ints.length; i++) {
                shape[i] = ints[i];
            }
        } else if (newShape instanceof Object[]) {
            Object[] objs = (Object[]) newShape;
            shape = new long[objs.length];
            for (int i = 0; i < objs.length; i++) {
                shape[i] = ((Number) objs[i]).longValue();
            }
        }
        if (updated.containsKey("dtype")) {
            Object d = updated.get("dtype");
            if (d != null) {
                dtype = String.valueOf(d);
            }
        }
        if (updated.containsKey("_np_random") && updated.get("_np_random") instanceof NPRandomGen.Generator) {
            npRandom = (NPRandomGen.Generator) updated.get("_np_random");
        }
    }

    /**
     * Serialize this space into a state map.
     *
     * <p>★ Python parity ★ — the Java counterpart of Python's implicit
     * {@code __getstate__}, returning the attributes that
     * {@link #setState(Map)} understands.</p>
     *
     * @return the serialized state
     */
    public Map<String, Object> getState() {
        Map<String, Object> state = new java.util.LinkedHashMap<>();
        state.put("_shape", shape.clone());
        state.put("dtype", dtype);
        state.put("_np_random", npRandom);
        return state;
    }
}
