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
package org.bytedeco.pytorch.rl.gymnasium.vector.utils;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.error.CustomSpaceError;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Graph;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiBinary;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiDiscrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.OneOf;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Sequence;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Text;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Tuple;

/**
 * Utilities for batching, iterating and concatenating vectorised spaces.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/vector/utils/space_utils.py}.  This
 * module implements the five functions that the vectorised environments
 * rely on:</p>
 *
 * <ul>
 *   <li>{@code batch_space(space, n)} — the space of a batch of {@code n}
 *       environments, optimised for neural networks.</li>
 *   <li>{@code batch_differing_spaces(spaces)} — the batched space of a
 *       sequence of spaces that differ only in minor parameters.</li>
 *   <li>{@code iterate(space, items)} — an iterator over the elements of a
 *       batched sample.</li>
 *   <li>{@code concatenate(space, items, out)} — stack a list of samples into
 *       a single batched object.</li>
 *   <li>{@code create_empty_array(space, n)} — allocate the output buffer
 *       used by {@code concatenate}.</li>
 * </ul>
 *
 * <p>★ Why it matters ★ — a vectorised environment must advertise exactly
 * the space that its batched observations inhabit.  If the advertised space
 * does not match the produced array, every downstream consumer (a policy
 * network, a replay buffer) silently mis-reads the data.</p>
 */
public final class VectorSpaceUtils {

    private VectorSpaceUtils() {
    }

    /**
     * Batch a space of size {@code n}, optimised for neural networks.
     *
     * <p>★ Python parity ★ — direct port of {@code batch_space}:</p>
     *
     * <pre>{@code
     * @batch_space.register(Box)
     * def _batch_space_box(space, n=1):
     *     repeats = tuple([n] + [1] * space.low.ndim)
     *     low, high = np.tile(space.low, repeats), np.tile(space.high, repeats)
     *     return Box(low=low, high=high, dtype=space.dtype)
     *
     * @batch_space.register(Discrete)
     * def _batch_space_discrete(space, n=1):
     *     return MultiDiscrete(np.full((n,), space.n), start=np.full((n,), space.start))
     *
     * @batch_space.register(MultiDiscrete)
     * def _batch_space_multidiscrete(space, n=1):
     *     repeats = tuple([n] + [1] * space.nvec.ndim)
     *     low = np.tile(space.start, repeats)
     *     high = low + np.tile(space.nvec, repeats) - 1
     *     return Box(low=low, high=high, dtype=space.dtype)
     *
     * @batch_space.register(MultiBinary)
     * def _batch_space_multibinary(space, n=1):
     *     return Box(low=0, high=1, shape=(n,) + space.shape, dtype=space.dtype)
     * }</pre>
     *
     * @param space the single-environment space
     * @param n the number of environments to batch by
     * @return the batched space
     * @throws IllegalArgumentException if the space cannot be batched
     */
    @SuppressWarnings("unchecked")
    public static Space<?> batchSpace(Space<?> space, int n) {
        if (space == null) {
            throw new IllegalArgumentException("space cannot be null");
        }
        if (space instanceof Box) {
            Box box = (Box) space;
            long[] shape = box.getShape();
            long[] batched = new long[shape.length + 1];
            batched[0] = n;
            System.arraycopy(shape, 0, batched, 1, shape.length);
            int dim = box.getLow().length;
            float[] low = new float[n * dim];
            float[] high = new float[n * dim];
            for (int i = 0; i < n; i++) {
                System.arraycopy(box.getLow(), 0, low, i * dim, dim);
                System.arraycopy(box.getHigh(), 0, high, i * dim, dim);
            }
            return new Box(low, high, batched, box.getDtype());
        }
        if (space instanceof Discrete) {
            Discrete d = (Discrete) space;
            int[] nvec = new int[n];
            int[] startvec = new int[n];
            Arrays.fill(nvec, d.getN());
            Arrays.fill(startvec, d.getStart());
            return new MultiDiscrete(nvec, startvec);
        }
        if (space instanceof MultiDiscrete) {
            MultiDiscrete md = (MultiDiscrete) space;
            int[] nvec = md.getNvec();
            int[] startvec = md.getStartvec();
            int total = n * nvec.length;
            float[] low = new float[total];
            float[] high = new float[total];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < nvec.length; j++) {
                    int k = i * nvec.length + j;
                    low[k] = startvec[j];
                    high[k] = startvec[j] + nvec[j] - 1;
                }
            }
            return new Box(low, high, new long[]{total}, md.getDtype());
        }
        if (space instanceof MultiBinary) {
            MultiBinary mb = (MultiBinary) space;
            long[] shape = mb.getShape();
            long[] batched = new long[shape.length + 1];
            batched[0] = n;
            System.arraycopy(shape, 0, batched, 1, shape.length);
            int dim = mb.getDim();
            float[] low = new float[n * dim];
            float[] high = new float[n * dim];
            Arrays.fill(low, 0f);
            Arrays.fill(high, 1f);
            return new Box(low, high, batched, mb.getDtype());
        }
        if (space instanceof Tuple) {
            Tuple<?> t = (Tuple<?>) space;
            Space<?>[] batched = new Space<?>[t.getSpaces().length];
            for (int i = 0; i < batched.length; i++) {
                batched[i] = batchSpace(t.getSpaces()[i], n);
            }
            return new Tuple(batched);
        }
        if (space instanceof Dict) {
            Dict<?> d = (Dict<?>) space;
            Map<String, Space<?>> batched = new LinkedHashMap<>();
            for (Map.Entry<String, Space<?>> e : d.getSpaces().entrySet()) {
                batched.put(e.getKey(), batchSpace(e.getValue(), n));
            }
            return new Dict(batched);
        }
        if (space instanceof Graph || space instanceof Text || space instanceof Sequence || space instanceof OneOf) {
            // Custom spaces are batched into a Tuple of independent copies.
            Space<?>[] batched = new Space<?>[n];
            for (int i = 0; i < n; i++) {
                batched[i] = space;
            }
            return new Tuple(batched);
        }
        throw new IllegalArgumentException(
                "The space provided to `batch_space` is not a gymnasium Space instance, type: "
                        + space.getClass().getSimpleName());
    }

    /**
     * Batch a sequence of spaces that differ only in minor parameters.
     *
     * <p>★ Python parity ★ — direct port of {@code batch_differing_spaces}.</p>
     *
     * @param spaces the spaces to batch
     * @return the batched space
     */
    @SuppressWarnings("unchecked")
    public static Space<?> batchDifferingSpaces(List<Space<?>> spaces) {
        if (spaces == null || spaces.isEmpty()) {
            throw new IllegalArgumentException("spaces cannot be null or empty");
        }
        Space<?> first = spaces.get(0);
        if (first instanceof Box) {
            int n = spaces.size();
            int dim = ((Box) first).getLow().length;
            float[] low = new float[n * dim];
            float[] high = new float[n * dim];
            for (int i = 0; i < n; i++) {
                Box b = (Box) spaces.get(i);
                System.arraycopy(b.getLow(), 0, low, i * dim, dim);
                System.arraycopy(b.getHigh(), 0, high, i * dim, dim);
            }
            return new Box(low, high, new long[]{n * dim}, first.getDtype());
        }
        if (first instanceof Discrete) {
            int n = spaces.size();
            int[] nvec = new int[n];
            int[] startvec = new int[n];
            for (int i = 0; i < n; i++) {
                Discrete d = (Discrete) spaces.get(i);
                nvec[i] = d.getN();
                startvec[i] = d.getStart();
            }
            return new MultiDiscrete(nvec, startvec);
        }
        if (first instanceof Tuple) {
            Space<?>[] batched = new Space<?>[spaces.size()];
            for (int i = 0; i < batched.length; i++) {
                batched[i] = spaces.get(i);
            }
            return new Tuple(batched);
        }
        if (first instanceof Dict) {
            Dict<?> d = (Dict<?>) first;
            Map<String, Space<?>> batched = new LinkedHashMap<>();
            for (Map.Entry<String, Space<?>> e : d.getSpaces().entrySet()) {
                List<Space<?>> subs = new ArrayList<>();
                for (Space<?> s : spaces) {
                    subs.add(((Dict<?>) s).getSpace(e.getKey()));
                }
                batched.put(e.getKey(), batchDifferingSpaces(subs));
            }
            return new Dict(batched);
        }
        return batchSpace(first, spaces.size());
    }

    /**
     * The shape of a space, or an empty array when the space has none.
     *
     * @param space the space
     * @return the shape
     */
    private static long[] leadingShape(Space<?> space) {
        if (space instanceof Box) {
            return ((Box) space).getShape();
        }
        if (space instanceof MultiDiscrete) {
            return new long[]{((MultiDiscrete) space).getNvec().length};
        }
        if (space instanceof MultiBinary) {
            return new long[]{((MultiBinary) space).getN()};
        }
        return new long[0];
    }

    /**
     * The length of one leading-axis slice.
     *
     * <p>★ Python parity ★ — iterating a NumPy array of shape
     * {@code (n, d1, d2, ...)} yields {@code n} elements of shape
     * {@code (d1, d2, ...)}.  In the flat Java representation the slice
     * length is {@code prod(shape[1:])}.</p>
     *
     * @param shape the shape of the space
     * @param total the total number of elements in the sample
     * @return the slice length, or {@code 0} when it cannot be determined
     */
    private static int strideOf(long[] shape, int total) {
        if (shape.length <= 1) {
            return 1;
        }
        int stride = 1;
        for (int i = 1; i < shape.length; i++) {
            stride *= (int) shape[i];
        }
        if (stride <= 0 || total % stride != 0) {
            return 1;
        }
        return stride;
    }

    /**
     * Iterate over the elements of a batched sample.
     *
     * <p>★ Python parity ★ — direct port of {@code iterate}.</p>
     *
     * @param space the batched space
     * @param items the batched sample
     * @return the iterator over the per-environment elements
     * @throws IllegalArgumentException if the space cannot be iterated
     */
    @SuppressWarnings("unchecked")
    public static Iterable<Object> iterate(Space<?> space, Object items) {
        if (space == null) {
            throw new IllegalArgumentException("space cannot be null");
        }
        if (space instanceof Discrete) {
            throw new IllegalArgumentException("Unable to iterate over a space of type `Discrete`.");
        }
        if (space instanceof Box || space instanceof MultiDiscrete || space instanceof MultiBinary) {
            // ★ Python parity ★ — upstream's `_iterate_base` returns
            // `iter(items)`, i.e. it iterates the **leading axis** of the
            // batched sample.  For a 1-D array that yields the scalars,
            // but for a multi-dimensional array (e.g. a batched
            // `Box` of shape `(n, d)`) it yields one *row* per element.
            // The previous Java port always flattened to scalars, which
            // made `iterate()` yield `n * d` elements instead of `n`.
            if (items instanceof float[]) {
                float[] f = (float[]) items;
                long[] shape = leadingShape(space);
                int stride = strideOf(shape, f.length);
                List<Object> out = new ArrayList<>(stride == 0 ? f.length : f.length / stride);
                for (int i = 0; i < f.length; i += stride) {
                    if (stride == 1) {
                        out.add(f[i]);
                    } else {
                        float[] row = new float[stride];
                        System.arraycopy(f, i, row, 0, stride);
                        out.add(row);
                    }
                }
                return out;
            }
            if (items instanceof int[]) {
                int[] f = (int[]) items;
                long[] shape = leadingShape(space);
                int stride = strideOf(shape, f.length);
                List<Object> out = new ArrayList<>(stride == 0 ? f.length : f.length / stride);
                for (int i = 0; i < f.length; i += stride) {
                    if (stride == 1) {
                        out.add(f[i]);
                    } else {
                        int[] row = new int[stride];
                        System.arraycopy(f, i, row, 0, stride);
                        out.add(row);
                    }
                }
                return out;
            }
            if (items instanceof Object[]) {
                return Arrays.asList((Object[]) items);
            }
            throw new IllegalArgumentException("Unable to iterate over the following elements: " + items);
        }
        if (space instanceof Tuple) {
            Tuple<?> t = (Tuple<?>) space;
            Object[] arr = toObjectArray(items);
            List<Object> out = new ArrayList<>();
            for (int i = 0; i < arr.length; i++) {
                Object element = arr[i];
                if (element instanceof Object[]) {
                    for (Object o : (Object[]) element) {
                        out.add(o);
                    }
                } else {
                    out.add(element);
                }
            }
            return out;
        }
        if (space instanceof Dict) {
            Dict<?> d = (Dict<?>) space;
            Map<String, Object> map = (Map<String, Object>) items;
            List<Object> out = new ArrayList<>();
            List<String> keys = new ArrayList<>(d.getSpaces().keySet());
            int count = -1;
            List<List<Object>> perKey = new ArrayList<>();
            for (String key : keys) {
                Iterable<Object> sub = iterate(d.getSpace(key), map.get(key));
                List<Object> subList = new ArrayList<>();
                for (Object o : sub) {
                    subList.add(o);
                }
                perKey.add(subList);
                count = Math.max(count, subList.size());
            }
            for (int i = 0; i < count; i++) {
                Map<String, Object> element = new LinkedHashMap<>();
                for (int k = 0; k < keys.size(); k++) {
                    List<Object> subList = perKey.get(k);
                    if (i < subList.size()) {
                        element.put(keys.get(k), subList.get(i));
                    }
                }
                out.add(element);
            }
            return out;
        }
        throw new CustomSpaceError("Space of type `" + space.getClass().getSimpleName()
                + "` doesn't have an registered `iterate` function.");
    }

    /**
     * Concatenate multiple samples from a space into a single object.
     *
     * <p>★ Python parity ★ — direct port of {@code concatenate}.  For array
     * based spaces the samples are stacked along a new leading axis; for
     * container spaces the operation is applied recursively.</p>
     *
     * @param space the space of each item
     * @param items the samples to concatenate
     * @param out the output object (may be {@code null})
     * @return the concatenated object
     */
    @SuppressWarnings("unchecked")
    public static Object concatenate(Space<?> space, List<?> items, Object out) {
        if (space == null) {
            throw new IllegalArgumentException("space cannot be null");
        }
        if (space instanceof Box) {
            Box box = (Box) space;
            int dim = box.getLow().length;
            float[] result = new float[items.size() * dim];
            for (int i = 0; i < items.size(); i++) {
                float[] item = (float[]) items.get(i);
                System.arraycopy(item, 0, result, i * dim, Math.min(item.length, dim));
            }
            return result;
        }
        if (space instanceof Discrete || space instanceof MultiDiscrete || space instanceof MultiBinary) {
            int dim = space.getDim();
            float[] result = new float[items.size() * dim];
            for (int i = 0; i < items.size(); i++) {
                Object item = items.get(i);
                if (item instanceof float[]) {
                    float[] f = (float[]) item;
                    System.arraycopy(f, 0, result, i * dim, Math.min(f.length, dim));
                } else if (item instanceof int[]) {
                    int[] f = (int[]) item;
                    for (int j = 0; j < Math.min(f.length, dim); j++) {
                        result[i * dim + j] = f[j];
                    }
                } else if (item instanceof Number) {
                    result[i * dim] = ((Number) item).floatValue();
                }
            }
            return result;
        }
        if (space instanceof Tuple) {
            Tuple<?> t = (Tuple<?>) space;
            Space<?>[] subspaces = t.getSpaces();
            Object[] result = new Object[subspaces.length];
            for (int i = 0; i < subspaces.length; i++) {
                List<Object> subItems = new ArrayList<>(items.size());
                for (Object item : items) {
                    subItems.add(toObjectArray(item)[i]);
                }
                Object subOut = out instanceof Object[] ? ((Object[]) out)[i] : null;
                result[i] = concatenate(subspaces[i], subItems, subOut);
            }
            return result;
        }
        if (space instanceof Dict) {
            Dict<?> d = (Dict<?>) space;
            Map<String, Object> result = new LinkedHashMap<>();
            for (Map.Entry<String, Space<?>> e : d.getSpaces().entrySet()) {
                List<Object> subItems = new ArrayList<>(items.size());
                for (Object item : items) {
                    @SuppressWarnings("unchecked")
                    Map<String, Object> m = (Map<String, Object>) item;
                    subItems.add(m.get(e.getKey()));
                }
                Object subOut = out instanceof Map ? ((Map<?, ?>) out).get(e.getKey()) : null;
                result.put(e.getKey(), concatenate(e.getValue(), subItems, subOut));
            }
            return result;
        }
        // Custom spaces: upstream returns the tuple of items unchanged.
        return items.toArray();
    }

    /**
     * Create an empty (possibly nested) array for a batch of {@code n}
     * environments.
     *
     * <p>★ Python parity ★ — direct port of {@code create_empty_array}.</p>
     *
     * @param space the single-environment space
     * @param n the number of environments
     * @return the empty batched object
     */
    @SuppressWarnings("unchecked")
    public static Object createEmptyArray(Space<?> space, int n) {
        if (space == null) {
            throw new IllegalArgumentException("space cannot be null");
        }
        if (space instanceof Box) {
            Box box = (Box) space;
            int dim = box.getLow().length;
            return new float[n * dim];
        }
        if (space instanceof Discrete || space instanceof MultiDiscrete || space instanceof MultiBinary) {
            return new float[n * space.getDim()];
        }
        if (space instanceof Tuple) {
            Tuple<?> t = (Tuple<?>) space;
            Object[] out = new Object[t.getSpaces().length];
            for (int i = 0; i < out.length; i++) {
                out[i] = createEmptyArray(t.getSpaces()[i], n);
            }
            return out;
        }
        if (space instanceof Dict) {
            Dict<?> d = (Dict<?>) space;
            Map<String, Object> out = new LinkedHashMap<>();
            for (Map.Entry<String, Space<?>> e : d.getSpaces().entrySet()) {
                out.put(e.getKey(), createEmptyArray(e.getValue(), n));
            }
            return out;
        }
        if (space instanceof Text) {
            Text text = (Text) space;
            char[] chars = text.getCharacterList();
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < text.getMinLength(); i++) {
                sb.append(chars.length > 0 ? chars[0] : ' ');
            }
            String[] out = new String[n];
            Arrays.fill(out, sb.toString());
            return out;
        }
        return null;
    }

    /**
     * Coerce a value into an {@code Object[]}.
     *
     * @param value the value
     * @return the array
     */
    private static Object[] toObjectArray(Object value) {
        if (value instanceof Object[]) {
            return (Object[]) value;
        }
        if (value instanceof List) {
            return ((List<?>) value).toArray(new Object[0]);
        }
        throw new IllegalArgumentException("Cannot interpret "
                + (value == null ? "null" : value.getClass().getName()) + " as an object array");
    }
}
