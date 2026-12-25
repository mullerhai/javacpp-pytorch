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
package org.bytedeco.pytorch.rl.gymnasium.wrappers.utils;

import java.util.ArrayList;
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
 * Utility functions for the wrappers.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/utils.py}:</p>
 *
 * <ul>
 *   <li>{@code create_zero_array(space)} — a valid sample of the space that is
 *       as close to zero as possible.  Unlike {@code create_empty_array}, a
 *       zero array is guaranteed to lie <i>inside</i> the space, which matters
 *       for {@code Box} spaces whose bounds exclude zero.</li>
 *   <li>{@code rescale_box(box, new_min, new_max)} — rescale and shift a
 *       {@code Box} space together with the forward / backward transformation
 *       functions, so that a wrapper can advertise a new space while keeping
 *       the underlying environment's semantics intact.</li>
 * </ul>
 */
public final class WrapperUtils {

    private WrapperUtils() {
    }

    /**
     * Creates a zero-based array of a space.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code gymnasium.wrappers.utils.create_zero_array}.  Every returned value
     * is a <i>valid</i> sample of the space: for a {@code Box} whose bounds
     * exclude zero the nearest bound is used instead.</p>
     *
     * @param space the space to create a zero array for
     * @return a valid sample from the space, as close to zero as possible
     * @throws CustomSpaceError if the space type has no registered zero-array
     *                          function
     */
    public static Object createZeroArray(Space<?> space) {
        if (space == null) {
            throw new IllegalArgumentException(
                    "The space provided to `create_zero_array` is not a gymnasium Space instance, type: null");
        }
        if (space instanceof Box) {
            return createBoxZeroArray((Box) space);
        }
        if (space instanceof Discrete) {
            return ((Discrete) space).getStart();
        }
        if (space instanceof MultiDiscrete) {
            MultiDiscrete md = (MultiDiscrete) space;
            return md.getStartvec().clone();
        }
        if (space instanceof MultiBinary) {
            return new int[((MultiBinary) space).getN()];
        }
        if (space instanceof Tuple) {
            Tuple tuple = (Tuple) space;
            Object[] out = new Object[tuple.size()];
            for (int i = 0; i < out.length; i++) {
                out[i] = createZeroArray(tuple.getSpace(i));
            }
            return out;
        }
        if (space instanceof Dict) {
            Dict<?> dict = (Dict<?>) space;
            Map<String, Object> out = new LinkedHashMap<>();
            for (Map.Entry<String, Space<?>> e : dict.getSpaces().entrySet()) {
                out.put(e.getKey(), createZeroArray(e.getValue()));
            }
            return out;
        }
        if (space instanceof Sequence) {
            Sequence<?> seq = (Sequence<?>) space;
            if (seq.isStack()) {
                return createZeroArray(seq.getChildSpace());
            }
            return new ArrayList<>();
        }
        if (space instanceof Text) {
            Text text = (Text) space;
            char[] chars = text.getCharacterList();
            if (chars.length == 0) {
                return "";
            }
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < text.getMinLength(); i++) {
                sb.append(chars[0]);
            }
            return sb.toString();
        }
        if (space instanceof Graph) {
            return createGraphZeroArray((Graph) space);
        }
        if (space instanceof OneOf) {
            OneOf oneOf = (OneOf) space;
            return new Object[]{0, createZeroArray(oneOf.getSpace(0))};
        }
        throw new CustomSpaceError("Space of type `" + space.getClass().getSimpleName()
                + "` doesn't have an registered `create_zero_array` function. Register `"
                + space.getClass().getSimpleName() + "` for `create_zero_array` to support it.");
    }

    /**
     * Create a zero array for a {@link Box} space.
     *
     * <p>★ Python parity ★ — {@code _create_box_zero_array}:</p>
     *
     * <pre>{@code
     * zero_array = np.zeros(space.shape, dtype=space.dtype)
     * zero_array = np.where(space.low > 0, space.low, zero_array)
     * zero_array = np.where(space.high < 0, space.high, zero_array)
     * }</pre>
     *
     * @param space the box space
     * @return the zero array
     */
    private static float[] createBoxZeroArray(Box space) {
        int size = space.getDim();
        float[] low = space.getLow();
        float[] high = space.getHigh();
        float[] out = new float[size];
        for (int i = 0; i < size; i++) {
            float v = 0f;
            if (low[i] > 0f) {
                v = low[i];
            }
            if (high[i] < 0f) {
                v = high[i];
            }
            out[i] = v;
        }
        return out;
    }

    /**
     * Create a zero array for a {@link Graph} space.
     *
     * @param space the graph space
     * @return a {@code GraphSample} with zeroed node and edge features
     */
    private static Graph.GraphSample createGraphZeroArray(Graph space) {
        Object nodes = createZeroArray(space.getNodeSpace());
        float[][] nodeFeatures = toFloatMatrix(nodes);
        if (!space.hasEdges()) {
            return new Graph.GraphSample(nodeFeatures, null, null);
        }
        Object edges = createZeroArray(space.getEdgeSpace());
        float[][] edgeFeatures = toFloatMatrix(edges);
        int[][] edgeLinks = new int[][]{{0, 0}};
        return new Graph.GraphSample(nodeFeatures, edgeFeatures, edgeLinks);
    }

    /**
     * Coerce a zero-array payload into a two-dimensional float matrix.
     *
     * @param value the payload
     * @return the matrix
     */
    private static float[][] toFloatMatrix(Object value) {
        if (value instanceof float[][]) {
            return (float[][]) value;
        }
        if (value instanceof float[]) {
            float[] flat = (float[]) value;
            return new float[][]{flat};
        }
        return new float[0][];
    }

    /**
     * The result of {@link #rescaleBox}: the new space plus the two
     * transformation functions.
     */
    public static final class RescaledBox {
        private final Box newBox;
        private final float[] gradient;
        private final float[] intercept;

        RescaledBox(Box newBox, float[] gradient, float[] intercept) {
            this.newBox = newBox;
            this.gradient = gradient;
            this.intercept = intercept;
        }

        /**
         * The rescaled box space.
         *
         * @return the new space
         */
        public Box getNewBox() {
            return newBox;
        }

        /**
         * The forward transformation (original → rescaled).
         *
         * @param obs the original observation
         * @return the rescaled observation
         */
        public float[] forward(float[] obs) {
            float[] out = new float[obs.length];
            for (int i = 0; i < obs.length; i++) {
                out[i] = gradient[i] * obs[i] + intercept[i];
            }
            return out;
        }

        /**
         * The backward transformation (rescaled → original).
         *
         * @param obs the rescaled observation
         * @return the original observation
         */
        public float[] backward(float[] obs) {
            float[] out = new float[obs.length];
            for (int i = 0; i < obs.length; i++) {
                out[i] = (obs[i] - intercept[i]) / gradient[i];
            }
            return out;
        }
    }

    /**
     * Rescale and shift the given box space to match the given bounds.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code gymnasium.wrappers.utils.rescale_box}.  For unbounded components
     * in the original space, the corresponding target bounds must also be
     * infinite and vice versa.</p>
     *
     * @param box the box space to rescale
     * @param newMin the new minimum bound (scalar or per-element array)
     * @param newMax the new maximum bound (scalar or per-element array)
     * @return the rescaled box together with the forward / backward functions
     * @throws IllegalArgumentException if the bounds are inconsistent
     */
    public static RescaledBox rescaleBox(Box box, float[] newMin, float[] newMax) {
        if (box == null) {
            throw new IllegalArgumentException("Expected box to be a Box space, got null");
        }
        int size = box.getDim();
        float[] low = box.getLow();
        float[] high = box.getHigh();

        float[] min = expand(newMin, size, "new_min");
        float[] max = expand(newMax, size, "new_max");

        for (int i = 0; i < size; i++) {
            boolean minInf = Float.isInfinite(min[i]);
            boolean lowInf = Float.isInfinite(low[i]);
            if (minInf || lowInf) {
                if (minInf != lowInf) {
                    throw new IllegalArgumentException(
                            "For unbounded components, the target bounds must match the original infinity bounds.");
                }
            }
            boolean maxInf = Float.isInfinite(max[i]);
            boolean highInf = Float.isInfinite(high[i]);
            if (maxInf || highInf) {
                if (maxInf != highInf) {
                    throw new IllegalArgumentException(
                            "For unbounded components, the target bounds must match the original infinity bounds.");
                }
            }
            if (min[i] > max[i]) {
                throw new IllegalArgumentException("Expected new_min to be less than or equal to new_max, got "
                        + min[i] + " and " + max[i]);
            }
            if (low[i] > high[i]) {
                throw new IllegalArgumentException("Expected box.low to be less than or equal to box.high, got "
                        + low[i] + " and " + high[i]);
            }
        }

        float[] gradient = new float[size];
        float[] intercept = new float[size];
        for (int i = 0; i < size; i++) {
            boolean minFinite = Float.isFinite(min[i]);
            boolean maxFinite = Float.isFinite(max[i]);
            boolean bothFinite = minFinite && maxFinite;

            if (bothFinite) {
                gradient[i] = (max[i] - min[i]) / (high[i] - low[i]);
            } else {
                gradient[i] = 1f;
            }
            intercept[i] = 0f;
            if (maxFinite) {
                intercept[i] = max[i] - high[i];
            }
            if (minFinite) {
                intercept[i] = gradient[i] * -low[i] + min[i];
            }
        }

        Box newBox = new Box(min, max, box.getShape(), box.getDtype());
        return new RescaledBox(newBox, gradient, intercept);
    }

    /**
     * Rescale and shift the given box space to a scalar range.
     *
     * @param box the box space to rescale
     * @param newMin the new minimum bound
     * @param newMax the new maximum bound
     * @return the rescaled box together with the forward / backward functions
     */
    public static RescaledBox rescaleBox(Box box, float newMin, float newMax) {
        return rescaleBox(box, new float[]{newMin}, new float[]{newMax});
    }

    /**
     * Expand a scalar-or-array bound to a per-element array.
     *
     * @param value the bound
     * @param size the expected number of elements
     * @param name the parameter name, for error messages
     * @return the expanded bound
     */
    private static float[] expand(float[] value, int size, String name) {
        if (value == null) {
            throw new IllegalArgumentException("Expected " + name + " to be an integer, float, or numpy array, got null");
        }
        if (value.length == 1 && size > 1) {
            float[] out = new float[size];
            java.util.Arrays.fill(out, value[0]);
            return out;
        }
        if (value.length != size) {
            throw new IllegalArgumentException("Expected " + name + ".shape to be " + size
                    + ", got " + value.length);
        }
        return value.clone();
    }

    /**
     * Flatten a list of samples into a list of float arrays.
     *
     * @param samples the samples
     * @return the flattened samples
     */
    public static List<float[]> toFloatArrayList(List<?> samples) {
        List<float[]> out = new ArrayList<>();
        for (Object s : samples) {
            if (s instanceof float[]) {
                out.add((float[]) s);
            }
        }
        return out;
    }
}
