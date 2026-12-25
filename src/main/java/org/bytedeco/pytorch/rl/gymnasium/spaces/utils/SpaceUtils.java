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
package org.bytedeco.pytorch.rl.gymnasium.spaces.utils;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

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
 * Utilities for flattening and unflattening spaces.
 *
 * <p>★ Python parity ★ — direct port of {@code gymnasium/spaces/utils.py}.
 * This class implements the {@code flatdim}, {@code flatten}, {@code unflatten}
 * and {@code flatten_space} functions, plus the
 * {@code is_space_dtype_shape_equiv} predicate.</p>
 *
 * <p>★ Why it matters ★ — Stable-Baselines3's replay buffers and the
 * {@code MultiInputPolicy} head flatten observations into a single vector.
 * Implementing the flattening contract exactly as Python does is what makes a
 * Java-trained model numerically interchangeable with a Python-trained one.</p>
 *
 * <p>★ Example ★</p>
 *
 * <pre>{@code
 * Space<?> space = new Dict<>(Map.of(
 *         "position", new Discrete(2),
 *         "velocity", new Box(0f, 1f, new long[]{2, 2})));
 *
 * SpaceUtils.flatdim(space);              // 6
 * Object flat = SpaceUtils.flatten(space, space.sample());
 * SpaceUtils.unflatten(space, flat);       // back to the original structure
 * }</pre>
 */
public final class SpaceUtils {

    private SpaceUtils() {
        // Utility class
    }

    /**
     * Return the number of dimensions a flattened equivalent of this space
     * would have.
     *
     * <p>★ Python parity ★ — direct port of {@code flatdim}.</p>
     *
     * <pre>{@code
     * def flatdim(space: Space[Any]) -> int:
     *     if space.is_np_flattenable is False:
     *         raise ValueError(...)
     *     raise NotImplementedError(f"Unknown space: `{space}`")
     * }</pre>
     *
     * @param space the space to measure
     * @return the number of dimensions of the flattened space
     * @throws IllegalArgumentException if the space cannot be flattened into a
     *                                  {@link Box}
     * @throws UnsupportedOperationException if the space type is unknown
     */
    public static int flatdim(Space<?> space) {
        if (space == null) {
            throw new IllegalArgumentException("space cannot be null");
        }
        if (!space.isNpFlattenable()) {
            throw new IllegalArgumentException(
                    space + " cannot be flattened to a numpy array, probably because it contains a "
                    + "`Graph` or `Sequence` subspace");
        }
        if (space instanceof Box) {
            return flatdimBox((Box) space);
        }
        if (space instanceof MultiBinary) {
            return flatdimBoxMultibinary((MultiBinary) space);
        }
        if (space instanceof Discrete) {
            return ((Discrete) space).getN();
        }
        if (space instanceof MultiDiscrete) {
            int sum = 0;
            for (int n : ((MultiDiscrete) space).getNvec()) {
                sum += n;
            }
            return sum;
        }
        if (space instanceof Tuple) {
            int sum = 0;
            for (Space<?> s : ((Tuple<?>) space).getSpaces()) {
                sum += flatdim(s);
            }
            return sum;
        }
        if (space instanceof Dict) {
            int sum = 0;
            for (Space<?> s : ((Dict<?>) space).getSpaces().values()) {
                sum += flatdim(s);
            }
            return sum;
        }
        if (space instanceof Graph) {
            throw new IllegalArgumentException(
                    "Cannot get flattened size as the Graph Space has a dynamic size.");
        }
        if (space instanceof Text) {
            return ((Text) space).getMaxLength();
        }
        if (space instanceof OneOf) {
            int max = 0;
            for (Space<?> s : ((OneOf) space).getSpaces()) {
                max = Math.max(max, flatdim(s));
            }
            return 1 + max;
        }
        throw new UnsupportedOperationException("Unknown space: `" + space + "`");
    }

    /**
     * Flatten a data point from a space.
     *
     * <p>★ Python parity ★ — direct port of {@code flatten}.  For a
     * numpy-flattenable space the result is a {@code float[]}; for a
     * {@link Dict} it is a {@link Map} of flattened subspaces; for a
     * {@link Tuple} it is an {@code Object[]} of flattened subspaces.</p>
     *
     * @param space the space the sample belongs to
     * @param x the sample to flatten
     * @return the flattened sample
     * @throws UnsupportedOperationException if the space type is unknown
     */
    public static Object flatten(Space<?> space, Object x) {
        if (space == null) {
            throw new IllegalArgumentException("space cannot be null");
        }
        if (space instanceof Box) {
            Box box = (Box) space;
            float[] sample = asFloatArray(x);
            float[] out = new float[flatdimBox(box)];
            System.arraycopy(sample, 0, out, 0, Math.min(sample.length, out.length));
            return out;
        }
        if (space instanceof MultiBinary) {
            MultiBinary mb = (MultiBinary) space;
            int[] sample = asIntArray(x);
            float[] out = new float[flatdimBoxMultibinary(mb)];
            for (int i = 0; i < Math.min(sample.length, out.length); i++) {
                out[i] = sample[i];
            }
            return out;
        }
        if (space instanceof Discrete) {
            Discrete d = (Discrete) space;
            Integer sample = (Integer) x;
            float[] out = new float[d.getN()];
            out[d.toIndex(sample)] = 1.0f;
            return out;
        }
        if (space instanceof MultiDiscrete) {
            MultiDiscrete md = (MultiDiscrete) space;
            int[] sample = asIntArray(x);
            int[] nvec = md.getNvec();
            int[] startvec = md.getStartvec();
            int total = 0;
            for (int n : nvec) {
                total += n;
            }
            float[] out = new float[total];
            int offset = 0;
            for (int i = 0; i < nvec.length; i++) {
                int index = sample[i] - startvec[i];
                out[offset + index] = 1.0f;
                offset += nvec[i];
            }
            return out;
        }
        if (space instanceof Tuple) {
            Tuple tuple = (Tuple) space;
            Object[] sample = asObjectArray(x);
            Space<?>[] spaces = tuple.getSpaces();
            if (tuple.isNpFlattenable()) {
                float[] out = new float[flatdim(space)];
                int offset = 0;
                for (int i = 0; i < spaces.length; i++) {
                    float[] part = (float[]) flatten(spaces[i], sample[i]);
                    System.arraycopy(part, 0, out, offset, part.length);
                    offset += part.length;
                }
                return out;
            }
            Object[] out = new Object[spaces.length];
            for (int i = 0; i < spaces.length; i++) {
                out[i] = flatten(spaces[i], sample[i]);
            }
            return out;
        }
        if (space instanceof Dict) {
            Dict dict = (Dict) space;
            @SuppressWarnings("unchecked")
            Map<String, Object> sample = (Map<String, Object>) x;
            Map<String, Space<?>> spaces = dict.getSpaces();
            if (dict.isNpFlattenable()) {
                float[] out = new float[flatdim(space)];
                int offset = 0;
                for (Map.Entry<String, Space<?>> e : spaces.entrySet()) {
                    float[] part = (float[]) flatten(e.getValue(), sample.get(e.getKey()));
                    System.arraycopy(part, 0, out, offset, part.length);
                    offset += part.length;
                }
                return out;
            }
            Map<String, Object> out = new LinkedHashMap<>();
            for (Map.Entry<String, Space<?>> e : spaces.entrySet()) {
                out.put(e.getKey(), flatten(e.getValue(), sample.get(e.getKey())));
            }
            return out;
        }
        if (space instanceof Graph) {
            // A Graph has a dynamic size and therefore cannot be flattened
            // into a fixed-size vector; upstream returns the instance itself.
            return x;
        }
        if (space instanceof Text) {
            Text text = (Text) space;
            String sample = (String) x;
            int[] indices = new int[text.getMaxLength()];
            for (int i = 0; i < Math.min(indices.length, sample.length()); i++) {
                indices[i] = text.getCharacterIndex(sample.charAt(i));
            }
            float[] out = new float[indices.length];
            for (int i = 0; i < indices.length; i++) {
                out[i] = indices[i];
            }
            return out;
        }
        if (space instanceof OneOf) {
            OneOf oneOf = (OneOf) space;
            OneOf.OneOfSample sample = (OneOf.OneOfSample) x;
            int mode = sample.getMode();
            Space<?> modeSpace = oneOf.getSpace(mode);
            float[] part = (float[]) flatten(modeSpace, sample.getValue());
            float[] out = new float[1 + part.length];
            out[0] = mode;
            System.arraycopy(part, 0, out, 1, part.length);
            return out;
        }
        throw new UnsupportedOperationException("Unknown space: `" + space + "`");
    }

    /**
     * Unflatten a data point from a space.
     *
     * <p>★ Python parity ★ — direct port of {@code unflatten}.  This reverses
     * the transformation applied by {@link #flatten(Space, Object)}; the
     * {@code space} argument must be the same as for the {@code flatten}
     * call.</p>
     *
     * @param space the space used to unflatten {@code x}
     * @param x the flattened sample
     * @return a sample with a structure matching the space
     * @throws UnsupportedOperationException if the space type is unknown
     */
    public static Object unflatten(Space<?> space, Object x) {
        if (space == null) {
            throw new IllegalArgumentException("space cannot be null");
        }
        if (space instanceof Box) {
            Box box = (Box) space;
            float[] sample = asFloatArray(x);
            return sample;
        }
        if (space instanceof MultiBinary) {
            float[] sample = asFloatArray(x);
            int[] out = new int[sample.length];
            for (int i = 0; i < sample.length; i++) {
                out[i] = (int) sample[i];
            }
            return out;
        }
        if (space instanceof Discrete) {
            Discrete d = (Discrete) space;
            float[] sample = asFloatArray(x);
            int index = -1;
            for (int i = 0; i < sample.length; i++) {
                if (sample[i] != 0.0f) {
                    index = i;
                    break;
                }
            }
            if (index < 0) {
                throw new IllegalArgumentException(
                        x + " is not a valid one-hot encoded vector and can not be unflattened to space " + d
                        + ". Not all valid samples in a flattened space can be unflattened.");
            }
            return d.fromIndex(index);
        }
        if (space instanceof MultiDiscrete) {
            MultiDiscrete md = (MultiDiscrete) space;
            float[] sample = asFloatArray(x);
            int[] nvec = md.getNvec();
            int[] startvec = md.getStartvec();
            int[] offsets = new int[nvec.length + 1];
            for (int i = 0; i < nvec.length; i++) {
                offsets[i + 1] = offsets[i] + nvec[i];
            }
            int[] out = new int[nvec.length];
            boolean[] assigned = new boolean[nvec.length];
            for (int i = 0; i < sample.length; i++) {
                if (sample[i] == 0.0f) {
                    continue;
                }
                for (int k = 0; k < nvec.length; k++) {
                    if (i >= offsets[k] && i < offsets[k + 1]) {
                        out[k] = (i - offsets[k]) + startvec[k];
                        assigned[k] = true;
                        break;
                    }
                }
            }
            for (boolean a : assigned) {
                if (!a) {
                    throw new IllegalArgumentException(
                            x + " is not a concatenation of one-hot encoded vectors and can not be unflattened "
                            + "to space " + md + ". Not all valid samples in a flattened space can be unflattened.");
                }
            }
            return out;
        }
        if (space instanceof Tuple) {
            Tuple tuple = (Tuple) space;
            Space<?>[] spaces = tuple.getSpaces();
            if (tuple.isNpFlattenable()) {
                float[] flat = asFloatArray(x);
                int[] dims = new int[spaces.length];
                for (int i = 0; i < spaces.length; i++) {
                    dims[i] = flatdim(spaces[i]);
                }
                Object[] out = new Object[spaces.length];
                int offset = 0;
                for (int i = 0; i < spaces.length; i++) {
                    float[] part = new float[dims[i]];
                    System.arraycopy(flat, offset, part, 0, dims[i]);
                    offset += dims[i];
                    out[i] = unflatten(spaces[i], part);
                }
                return out;
            }
            Object[] flat = asObjectArray(x);
            Object[] out = new Object[spaces.length];
            for (int i = 0; i < spaces.length; i++) {
                out[i] = unflatten(spaces[i], flat[i]);
            }
            return out;
        }
        if (space instanceof Dict) {
            Dict dict = (Dict) space;
            Map<String, Space<?>> spaces = dict.getSpaces();
            if (dict.isNpFlattenable()) {
                float[] flat = asFloatArray(x);
                Map<String, Object> out = new LinkedHashMap<>();
                int offset = 0;
                for (Map.Entry<String, Space<?>> e : spaces.entrySet()) {
                    int dim = flatdim(e.getValue());
                    float[] part = new float[dim];
                    System.arraycopy(flat, offset, part, 0, dim);
                    offset += dim;
                    out.put(e.getKey(), unflatten(e.getValue(), part));
                }
                return out;
            }
            @SuppressWarnings("unchecked")
            Map<String, Object> flat = (Map<String, Object>) x;
            Map<String, Object> out = new LinkedHashMap<>();
            for (Map.Entry<String, Space<?>> e : spaces.entrySet()) {
                out.put(e.getKey(), unflatten(e.getValue(), flat.get(e.getKey())));
            }
            return out;
        }
        if (space instanceof Graph) {
            return x;
        }
        if (space instanceof Text) {
            Text text = (Text) space;
            float[] flat = asFloatArray(x);
            char[] chars = text.getCharacterList();
            StringBuilder sb = new StringBuilder();
            for (float f : flat) {
                int idx = (int) f;
                if (idx >= 0 && idx < chars.length) {
                    sb.append(chars[idx]);
                }
            }
            return sb.toString();
        }
        if (space instanceof OneOf) {
            OneOf oneOf = (OneOf) space;
            float[] flat = asFloatArray(x);
            int mode = (int) flat[0];
            float[] part = new float[flat.length - 1];
            System.arraycopy(flat, 1, part, 0, part.length);
            Object value = unflatten(oneOf.getSpace(mode), part);
            return new OneOf.OneOfSample(mode, value);
        }
        throw new UnsupportedOperationException("Unknown space: `" + space + "`");
    }

    /**
     * Flatten a space into a space that is as flat as possible.
     *
     * <p>★ Python parity ★ — direct port of {@code flatten_space}.  The result
     * for non-graph spaces is always a {@link Box} with flat boundaries.  The
     * box has exactly {@link #flatdim(Space)} dimensions.</p>
     *
     * <p>★ Example ★</p>
     *
     * <pre>{@code
     * SpaceUtils.flattenSpace(new Box(0f, 1f, new long[]{3, 4, 5}));
     * // Box(0.0, 1.0, (60,), float32)
     *
     * SpaceUtils.flattenSpace(new Discrete(5));
     * // Box(0, 1, (5,), int64)
     * }</pre>
     *
     * @param space the space to flatten
     * @return the flattened space
     * @throws UnsupportedOperationException if the space type is unknown
     */
    public static Space<?> flattenSpace(Space<?> space) {
        if (space == null) {
            throw new IllegalArgumentException("space cannot be null");
        }
        if (space instanceof Box) {
            Box box = (Box) space;
            return new Box(box.getLow().clone(), box.getHigh().clone(),
                    new long[]{flatdimBox(box)}, box.getDtype());
        }
        if (space instanceof Discrete || space instanceof MultiBinary || space instanceof MultiDiscrete) {
            return new Box(0f, 1f, new long[]{flatdim(space)}, space.getDtype());
        }
        if (space instanceof Tuple) {
            Tuple tuple = (Tuple) space;
            Space<?>[] spaces = tuple.getSpaces();
            if (tuple.isNpFlattenable()) {
                Space<?>[] flat = new Space<?>[spaces.length];
                for (int i = 0; i < spaces.length; i++) {
                    flat[i] = flattenSpace(spaces[i]);
                }
                return concatBox(flat);
            }
            Space<?>[] flat = new Space<?>[spaces.length];
            for (int i = 0; i < spaces.length; i++) {
                flat[i] = flattenSpace(spaces[i]);
            }
            return new Tuple(flat);
        }
        if (space instanceof Dict) {
            Dict dict = (Dict) space;
            Map<String, Space<?>> spaces = dict.getSpaces();
            if (dict.isNpFlattenable()) {
                Space<?>[] flat = new Space<?>[spaces.size()];
                int i = 0;
                for (Space<?> s : spaces.values()) {
                    flat[i++] = flattenSpace(s);
                }
                return concatBox(flat);
            }
            Map<String, Space<?>> flat = new LinkedHashMap<>();
            for (Map.Entry<String, Space<?>> e : spaces.entrySet()) {
                flat.put(e.getKey(), flattenSpace(e.getValue()));
            }
            return new Dict(flat);
        }
        if (space instanceof Graph) {
            Graph graph = (Graph) space;
            Space<?> edgeSpace = graph.getEdgeSpace();
            return new Graph(flattenSpace(graph.getNodeSpace()),
                    edgeSpace == null ? null : flattenSpace(edgeSpace));
        }
        if (space instanceof Text) {
            Text text = (Text) space;
            return new Box(0f, text.getCharacterSet().size(), new long[]{text.getMaxLength()}, "int32");
        }
        if (space instanceof Sequence) {
            Sequence seq = (Sequence) space;
            return new Sequence(flattenSpace(seq.getChildSpace()), seq.getMaxLength(),
                    seq.getMinLength(), seq.isStack());
        }
        if (space instanceof OneOf) {
            OneOf oneOf = (OneOf) space;
            List<Space<?>> spaces = oneOf.getSpaces();
            int maxFlatDim = 1;
            for (Space<?> s : spaces) {
                maxFlatDim = Math.max(maxFlatDim, flatdim(s) + 1);
            }
            float overallLow = Float.MAX_VALUE;
            float overallHigh = -Float.MAX_VALUE;
            for (Space<?> s : spaces) {
                Space<?> flat = flattenSpace(s);
                float[] low = ((Box) flat).getLow();
                float[] high = ((Box) flat).getHigh();
                for (float l : low) {
                    overallLow = Math.min(overallLow, l);
                }
                for (float h : high) {
                    overallHigh = Math.max(overallHigh, h);
                }
            }
            float[] low = new float[maxFlatDim];
            float[] high = new float[maxFlatDim];
            low[0] = 0f;
            high[0] = spaces.size() - 1;
            for (int i = 1; i < maxFlatDim; i++) {
                low[i] = overallLow;
                high[i] = overallHigh;
            }
            return new Box(low, high, new long[]{maxFlatDim}, flatDtype(oneOf));
        }
        throw new UnsupportedOperationException("Unknown space: `" + space + "`");
    }

    /**
     * Whether two spaces share a common dtype and shape.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code is_space_dtype_shape_equiv}.</p>
     *
     * @param space1 the first space
     * @param space2 the second space
     * @return {@code true} if the two spaces are equivalent
     */
    public static boolean isSpaceDtypeShapeEquiv(Space<?> space1, Space<?> space2) {
        if (space1 == null || space2 == null) {
            return false;
        }
        if (space1 instanceof Box && space2 instanceof Box) {
            Box b1 = (Box) space1;
            Box b2 = (Box) space2;
            return java.util.Arrays.equals(b1.getShape(), b2.getShape())
                    && b1.getDtype().equals(b2.getDtype());
        }
        if (space1 instanceof Discrete && space2 instanceof Discrete) {
            Discrete d1 = (Discrete) space1;
            Discrete d2 = (Discrete) space2;
            return d1.getN() == d2.getN() && d1.getStart() == d2.getStart()
                    && d1.getDtype().equals(d2.getDtype());
        }
        if (space1 instanceof MultiBinary && space2 instanceof MultiBinary) {
            MultiBinary m1 = (MultiBinary) space1;
            MultiBinary m2 = (MultiBinary) space2;
            return m1.getN() == m2.getN() && m1.getDtype().equals(m2.getDtype());
        }
        if (space1 instanceof MultiDiscrete && space2 instanceof MultiDiscrete) {
            MultiDiscrete m1 = (MultiDiscrete) space1;
            MultiDiscrete m2 = (MultiDiscrete) space2;
            return java.util.Arrays.equals(m1.getNvec(), m2.getNvec())
                    && java.util.Arrays.equals(m1.getStartvec(), m2.getStartvec());
        }
        if (space1 instanceof Dict && space2 instanceof Dict) {
            Dict d1 = (Dict) space1;
            Dict d2 = (Dict) space2;
            Map<String, Space<?>> s1 = d1.getSpaces();
            Map<String, Space<?>> s2 = d2.getSpaces();
            if (!s1.keySet().equals(s2.keySet())) {
                return false;
            }
            for (Map.Entry<String, Space<?>> e : s1.entrySet()) {
                if (!isSpaceDtypeShapeEquiv(e.getValue(), s2.get(e.getKey()))) {
                    return false;
                }
            }
            return true;
        }
        if (space1 instanceof Tuple && space2 instanceof Tuple) {
            Space<?>[] s1 = ((Tuple<?>) space1).getSpaces();
            Space<?>[] s2 = ((Tuple<?>) space2).getSpaces();
            if (s1.length != s2.length) {
                return false;
            }
            for (int i = 0; i < s1.length; i++) {
                if (!isSpaceDtypeShapeEquiv(s1[i], s2[i])) {
                    return false;
                }
            }
            return true;
        }
        if (space1 instanceof Text && space2 instanceof Text) {
            Text t1 = (Text) space1;
            Text t2 = (Text) space2;
            return t1.getMaxLength() == t2.getMaxLength()
                    && t1.getMinLength() == t2.getMinLength()
                    && t1.getCharacterSet().equals(t2.getCharacterSet());
        }
        if (space1 instanceof Sequence && space2 instanceof Sequence) {
            Sequence q1 = (Sequence) space1;
            Sequence q2 = (Sequence) space2;
            return q1.getMaxLength() == q2.getMaxLength()
                    && q1.getMinLength() == q2.getMinLength()
                    && q1.isStack() == q2.isStack()
                    && isSpaceDtypeShapeEquiv(q1.getChildSpace(), q2.getChildSpace());
        }
        if (space1 instanceof Graph && space2 instanceof Graph) {
            Graph g1 = (Graph) space1;
            Graph g2 = (Graph) space2;
            if (!isSpaceDtypeShapeEquiv(g1.getNodeSpace(), g2.getNodeSpace())) {
                return false;
            }
            Space<?> e1 = g1.getEdgeSpace();
            Space<?> e2 = g2.getEdgeSpace();
            if (e1 == null || e2 == null) {
                return e1 == e2;
            }
            return isSpaceDtypeShapeEquiv(e1, e2);
        }
        if (space1 instanceof OneOf && space2 instanceof OneOf) {
            List<Space<?>> s1 = ((OneOf) space1).getSpaces();
            List<Space<?>> s2 = ((OneOf) space2).getSpaces();
            if (s1.size() != s2.size()) {
                return false;
            }
            for (int i = 0; i < s1.size(); i++) {
                if (!isSpaceDtypeShapeEquiv(s1.get(i), s2.get(i))) {
                    return false;
                }
            }
            return true;
        }
        return space1.getClass() == space2.getClass();
    }

    /**
     * The flattened dimension of a {@link Box}.
     *
     * @param space the box
     * @return the number of elements
     */
    private static int flatdimBox(Box space) {
        int size = 1;
        for (long dim : space.getShape()) {
            size *= (int) dim;
        }
        return size;
    }

    /**
     * The flattened dimension of a {@link MultiBinary}.
     *
     * @param space the space
     * @return the number of elements
     */
    private static int flatdimBoxMultibinary(MultiBinary space) {
        return space.isFixed() ? space.getN() : 1;
    }

    /**
     * Concatenate several flattened boxes into a single box.
     *
     * @param spaces the flattened spaces
     * @return the concatenated box
     */
    private static Space<?> concatBox(Space<?>[] spaces) {
        int total = 0;
        for (Space<?> s : spaces) {
            total += ((Box) s).getLow().length;
        }
        float[] low = new float[total];
        float[] high = new float[total];
        int offset = 0;
        for (Space<?> s : spaces) {
            Box b = (Box) s;
            System.arraycopy(b.getLow(), 0, low, offset, b.getLow().length);
            System.arraycopy(b.getHigh(), 0, high, offset, b.getHigh().length);
            offset += b.getLow().length;
        }
        String dtype = "float32";
        for (Space<?> s : spaces) {
            dtype = resultType(dtype, ((Box) s).getDtype());
        }
        return new Box(low, high, new long[]{total}, dtype);
    }

    /**
     * The NumPy-style result type of two dtypes.
     *
     * @param a the first dtype
     * @param b the second dtype
     * @return the promoted dtype
     */
    private static String resultType(String a, String b) {
        if (a.equals(b)) {
            return a;
        }
        if ("float64".equals(a) || "float64".equals(b)) {
            return "float64";
        }
        if ("float32".equals(a) || "float32".equals(b)) {
            return "float32";
        }
        if ("int64".equals(a) || "int64".equals(b)) {
            return "int64";
        }
        if ("int32".equals(a) || "int32".equals(b)) {
            return "int32";
        }
        return a;
    }

    /**
     * The flattened dtype of a space.
     *
     * @param space the space
     * @return the dtype of the flattened representation
     */
    private static String flatDtype(Space<?> space) {
        if (space instanceof OneOf) {
            String dtype = "float32";
            for (Space<?> s : ((OneOf) space).getSpaces()) {
                dtype = resultType(dtype, s.getDtype());
            }
            return dtype;
        }
        return space.getDtype();
    }

    /**
     * Coerce a sample into a {@code float[]}.
     *
     * @param x the sample
     * @return the sample as floats
     */
    private static float[] asFloatArray(Object x) {
        if (x instanceof float[]) {
            return (float[]) x;
        }
        if (x instanceof double[]) {
            double[] d = (double[]) x;
            float[] out = new float[d.length];
            for (int i = 0; i < d.length; i++) {
                out[i] = (float) d[i];
            }
            return out;
        }
        if (x instanceof int[]) {
            int[] d = (int[]) x;
            float[] out = new float[d.length];
            for (int i = 0; i < d.length; i++) {
                out[i] = d[i];
            }
            return out;
        }
        if (x instanceof Object[]) {
            Object[] d = (Object[]) x;
            float[] out = new float[d.length];
            for (int i = 0; i < d.length; i++) {
                out[i] = ((Number) d[i]).floatValue();
            }
            return out;
        }
        if (x instanceof Number) {
            return new float[]{((Number) x).floatValue()};
        }
        throw new IllegalArgumentException("Cannot interpret " + (x == null ? "null" : x.getClass().getName())
                + " as a numeric array");
    }

    /**
     * Coerce a sample into an {@code int[]}.
     *
     * @param x the sample
     * @return the sample as ints
     */
    private static int[] asIntArray(Object x) {
        if (x instanceof int[]) {
            return (int[]) x;
        }
        if (x instanceof byte[]) {
            byte[] d = (byte[]) x;
            int[] out = new int[d.length];
            for (int i = 0; i < d.length; i++) {
                out[i] = d[i];
            }
            return out;
        }
        if (x instanceof float[]) {
            float[] d = (float[]) x;
            int[] out = new int[d.length];
            for (int i = 0; i < d.length; i++) {
                out[i] = (int) d[i];
            }
            return out;
        }
        if (x instanceof Object[]) {
            Object[] d = (Object[]) x;
            int[] out = new int[d.length];
            for (int i = 0; i < d.length; i++) {
                out[i] = ((Number) d[i]).intValue();
            }
            return out;
        }
        if (x instanceof Number) {
            return new int[]{((Number) x).intValue()};
        }
        throw new IllegalArgumentException("Cannot interpret " + (x == null ? "null" : x.getClass().getName())
                + " as an integer array");
    }

    /**
     * Coerce a sample into an {@code Object[]}.
     *
     * @param x the sample
     * @return the sample as an object array
     */
    private static Object[] asObjectArray(Object x) {
        if (x instanceof Object[]) {
            return (Object[]) x;
        }
        if (x instanceof List) {
            List<?> l = (List<?>) x;
            return l.toArray(new Object[0]);
        }
        throw new IllegalArgumentException("Cannot interpret " + (x == null ? "null" : x.getClass().getName())
                + " as an object array");
    }
}
