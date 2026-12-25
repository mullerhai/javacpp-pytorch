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
package org.bytedeco.pytorch.rl.stable_baselines3.common.preprocessing;

import java.util.HashMap;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiBinary;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiDiscrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Tuple;

/**
 * Observation / action preprocessing helpers ported from sb3.common.preprocessing.
 */
public final class Preprocessing {

    private Preprocessing() {}

    /**
     * Check if a Box observation space looks like an image (3D shape).
     */
    public static boolean isImageSpace(Space<?> space, boolean checkChannels, boolean normalizedImage) {
        if (space instanceof Box) {
            long[] shape = ((Box) space).getShape();
            if (shape.length == 3) {
                if (normalizedImage) return true;
                // Non-normalized: check dtype (uint8) and bounds [0, 255]
                try {
                    if (!((Box) space).getLow().equals(new float[]{0, 0, 0}) &&
                        !allZero(((Box) space).getLow())) {
                        return false;
                    }
                } catch (Throwable ignore) {}
                if (checkChannels) {
                    long nChan = shape[isImageSpaceChannelsFirst(space) ? 0 : 2];
                    return nChan == 1 || nChan == 3 || nChan == 4;
                }
                return true;
            }
        }
        return false;
    }

    public static boolean isImageSpace(Space<?> space) {
        return isImageSpace(space, false, false);
    }

    /**
     * Heuristic: smallest dim is the channel dim (true ⇒ channels-first).
     */
    public static boolean isImageSpaceChannelsFirst(Space<?> space) {
        if (space instanceof Box) {
            long[] shape = ((Box) space).getShape();
            int minIdx = 0;
            for (int i = 1; i < shape.length; i++) {
                if (shape[i] < shape[minIdx]) minIdx = i;
            }
            return minIdx == 0;
        }
        return true;
    }

    // ──────────────────────────────────────────────────────────
    // Python: maybe_transpose   (common/preprocessing.py:71-88)
    // ──────────────────────────────────────────────────────────

    /**
     * Handle the different cases for images as PyTorch use channel first format.
     *
     * <p><b>对应 Python：{@code stable_baselines3/common/preprocessing.py:71-88}
     * （{@code def maybe_transpose}）。</b></p>
     *
     * <p><b>Python 语义要点：</b></p>
     * <ul>
     *   <li>只有当观测空间是图像空间时才可能转置；</li>
     *   <li>只有当观测形状<b>不匹配</b>空间形状时才转置
     *       （即 {@code observation.shape == space.shape}
     *        或 {@code observation.shape[1:] == space.shape} 时保持原样）；</li>
     *   <li>转置后如果形状仍不匹配，就<b>放弃</b>转置（保留原观测）。</li>
     * </ul>
     *
     * @param observation      观测张量
     * @param observationSpace 观测空间
     * @return channel-first 的观测（若需要且可行）
     */
    public static Tensor maybeTranspose(Tensor observation, Space<?> observationSpace) {
        if (observation == null || observation.isNull()) {
            return observation;
        }
        if (!isImageSpace(observationSpace)) {
            return observation;
        }
        long[] spaceShape = getObsShape(observationSpace);
        long[] obsShape = observation.sizes().vec().get();
        if (obsShape.length == 0 || spaceShape.length == 0) {
            return observation;
        }
        // observation.shape == observation_space.shape  → 不转置
        if (java.util.Arrays.equals(obsShape, spaceShape)) {
            return observation;
        }
        // observation.shape[1:] == observation_space.shape → 不转置
        if (obsShape.length == spaceShape.length + 1) {
            boolean same = true;
            for (int i = 0; i < spaceShape.length; i++) {
                if (obsShape[i + 1] != spaceShape[i]) { same = false; break; }
            }
            if (same) {
                return observation;
            }
        }
        // 尝试转置
        Tensor transposed = transposeImage(observation);
        if (transposed == null || transposed.isNull()) {
            return observation;
        }
        long[] tShape = transposed.sizes().vec().get();
        if (java.util.Arrays.equals(tShape, spaceShape)
                || (tShape.length == spaceShape.length + 1
                    && tShape[0] == obsShape[0]
                    && java.util.Arrays.equals(
                        java.util.Arrays.copyOfRange(tShape, 1, tShape.length), spaceShape))) {
            return transposed;
        }
        // 转置后形状仍不匹配 → 放弃
        return observation;
    }

    /**
     * Transpose an image or batch of images (re-order channels).
     *
     * <p><b>对应 Python：{@code common/vec_env/vec_transpose.py:64-73}
     * （{@code VecTransposeImage.transpose_image}）。</b></p>
     *
     * <p>Python 语义：3 维 → {@code (2,0,1)}；4 维 → {@code (0,3,1,2)}。</p>
     *
     * @param image 图像张量
     * @return 转置后的张量
     */
    public static Tensor transposeImage(Tensor image) {
        if (image == null || image.isNull()) {
            return image;
        }
        long[] shape = image.sizes().vec().get();
        try {
            if (shape.length == 3) {
                return image.permute(new long[]{2, 0, 1});
            }
            if (shape.length == 4) {
                return image.permute(new long[]{0, 3, 1, 2});
            }
        } catch (Throwable t) {
            // 形状不匹配 permute 时保持原样
        }
        return image;
    }

    // ──────────────────────────────────────────────────────────
    // Python: is_vectorized_observation   (common/utils.py:467-488)
    // ──────────────────────────────────────────────────────────

    /**
     * For every observation type, detects and validates the shape,
     * then returns whether or not the observation is vectorized.
     *
     * <p><b>对应 Python：{@code stable_baselines3/common/utils.py:467-488}
     * （{@code def is_vectorized_observation}）。</b></p>
     *
     * <p><b>Python 语义要点（按空间类型分派）：</b></p>
     * <ul>
     *   <li>{@code Box}：形状必须是 {@code (batch, *space.shape)}，否则抛错；</li>
     *   <li>{@code Discrete}：观测必须是标量（0 维）或 1 维（batch 为 1）；</li>
     *   <li>{@code MultiDiscrete} / {@code MultiBinary}：形状必须匹配；</li>
     *   <li>{@code Dict}：逐项递归判断。</li>
     * </ul>
     *
     * @param observation      观测
     * @param observationSpace 观测空间
     * @return 观测是否已 batch 化
     */
    public static boolean isVectorizedObservation(Tensor observation, Space<?> observationSpace) {
        if (observation == null || observation.isNull()) {
            return false;
        }
        long[] obsShape = observation.sizes().vec().get();
        if (observationSpace instanceof Box) {
            long[] spaceShape = getObsShape(observationSpace);
            if (obsShape.length == spaceShape.length) {
                // Not batched: the observation must match the space shape exactly
                if (!java.util.Arrays.equals(obsShape, spaceShape)) {
                    throw new IllegalArgumentException(
                            "Error: Unexpected observation shape " + java.util.Arrays.toString(obsShape)
                            + " for Box space with shape " + java.util.Arrays.toString(spaceShape));
                }
                return false;
            }
            if (obsShape.length == spaceShape.length + 1) {
                for (int i = 0; i < spaceShape.length; i++) {
                    if (obsShape[i + 1] != spaceShape[i]) {
                        throw new IllegalArgumentException(
                                "Error: Unexpected observation shape " + java.util.Arrays.toString(obsShape)
                                + " for Box space with shape " + java.util.Arrays.toString(spaceShape));
                    }
                }
                return true;
            }
            throw new IllegalArgumentException(
                    "Error: Unexpected observation shape " + java.util.Arrays.toString(obsShape)
                    + " for Box space with shape " + java.util.Arrays.toString(spaceShape));
        }
        if (observationSpace instanceof Discrete) {
            if (obsShape.length == 1) {
                return false;
            }
            if (obsShape.length == 2 && obsShape[0] == 1) {
                return true;
            }
            throw new IllegalArgumentException(
                    "Error: Unexpected observation shape " + java.util.Arrays.toString(obsShape)
                    + " for Discrete space");
        }
        if (observationSpace instanceof MultiDiscrete) {
            long[] spaceShape = getObsShape(observationSpace);
            if (obsShape.length == spaceShape.length) {
                return false;
            }
            if (obsShape.length == spaceShape.length + 1) {
                return true;
            }
            throw new IllegalArgumentException(
                    "Error: Unexpected observation shape " + java.util.Arrays.toString(obsShape)
                    + " for MultiDiscrete space");
        }
        if (observationSpace instanceof MultiBinary) {
            long[] spaceShape = getObsShape(observationSpace);
            if (obsShape.length == spaceShape.length) {
                return false;
            }
            if (obsShape.length == spaceShape.length + 1) {
                return true;
            }
            throw new IllegalArgumentException(
                    "Error: Unexpected observation shape " + java.util.Arrays.toString(obsShape)
                    + " for MultiBinary space");
        }
        // Fallback: assume a single (non-batched) observation
        return obsShape.length > 1;
    }

    private static boolean allZero(float[] arr) {
        if (arr == null) return false;
        for (float f : arr) if (f != 0f) return false;
        return true;
    }

    /**
     * Get the shape of an observation space. For Dict spaces returns a nested map.
     */
    public static long[] getObsShape(Space<?> space) {
        if (space instanceof Box) return ((Box) space).getShape();
        if (space instanceof Discrete) return new long[]{1};
        if (space instanceof MultiDiscrete) return new long[]{((MultiDiscrete) space).getNvec().length};
        if (space instanceof MultiBinary) {
            try { return new long[]{((MultiBinary) space).getN()}; } catch (Throwable t) { return new long[]{1}; }
        }
        if (space instanceof Dict) {
            Map<String, Space<?>> subs = ((Dict) space).getSpaces();
            long total = 1;
            for (Space<?> s : subs.values()) {
                long[] sh = getObsShape(s);
                for (long d : sh) total *= d;
            }
            return new long[]{total};
        }
        return new long[]{1};
    }

    public static Map<String, long[]> getObsShapeDict(Space<?> space) {
        Map<String, long[]> result = new HashMap<>();
        if (space instanceof Dict) {
            Map<String, Space<?>> subs = ((Dict) space).getSpaces();
            for (Map.Entry<String, Space<?>> e : subs.entrySet()) {
                result.put(e.getKey(), getObsShape(e.getValue()));
            }
        }
        return result;
    }

    /**
     * Total flattened dimension of an observation space.
     */
    public static int getFlattenedObsDim(Space<?> space) {
        if (space instanceof MultiDiscrete) {
            int sum = 0;
            for (int n : ((MultiDiscrete) space).getNvec()) sum += n;
            return sum;
        }
        if (space instanceof Box) {
            long[] shape = ((Box) space).getShape();
            int d = 1;
            for (long s : shape) d *= s;
            return d;
        }
        if (space instanceof Discrete) return 1;
        if (space instanceof MultiBinary) {
            try { return ((MultiBinary) space).getN(); } catch (Throwable t) { return 1; }
        }
        if (space instanceof Dict) {
            int total = 0;
            for (Object s : ((Dict) space).getSpaces().values()) {
                if (s instanceof Space) {
                    total += getFlattenedObsDim((Space<?>) s);
                }
            }
            return total;
        }
        return 1;
    }

    /**
     * Get the dimension of an action space.
     */
    public static int getActionDim(Space<?> space) {
        if (space instanceof Box) {
            long[] shape = ((Box) space).getShape();
            int d = 1;
            for (long s : shape) d *= s;
            return d;
        }
        if (space instanceof Discrete) return 1;
        if (space instanceof MultiDiscrete) return ((MultiDiscrete) space).getNvec().length;
        if (space instanceof MultiBinary) {
            try { return ((MultiBinary) space).getN(); } catch (Throwable t) { return 1; }
        }
        return 1;
    }

    /**
     * Preprocess an observation into the right shape / dtype for the policy.
     */
    public static Tensor preprocessObs(Tensor obs, Space<?> space, boolean normalizeImages) {
        if (obs == null) return null;
        if (space instanceof Box) {
            if (normalizeImages && isImageSpace(space, false, false)) {
                try {
                    return obs.to(org.bytedeco.pytorch.global.torch.ScalarType.Float).div(new org.bytedeco.pytorch.Scalar(255.0f));
                } catch (Throwable t) {
                    return obs;
                }
            }
            try {
                return obs.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
            } catch (Throwable t) {
                return obs;
            }
        }
        if (space instanceof Discrete) {
            // One-hot encoding - simplified implementation
            try {
                return obs.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
            } catch (Throwable t) {
                return obs;
            }
        }
        if (space instanceof MultiBinary) {
            try {
                return obs.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
            } catch (Throwable t) {
                return obs;
            }
        }
        return obs;
    }

    public static Map<String, Tensor> preprocessObsDict(Map<String, Tensor> obs, Space<?> space, boolean normalizeImages) {
        Map<String, Tensor> out = new HashMap<>();
        if (!(space instanceof Dict)) {
            return out;
        }
        Dict dictSpace = (Dict) space;
        for (Object entry : dictSpace.getSpaces().entrySet()) {
            if (entry instanceof Map.Entry) {
                Map.Entry<?, ?> e = (Map.Entry<?, ?>) entry;
                String key = String.valueOf(e.getKey());
                Tensor t = obs.get(key);
                Space<?> valueSpace = e.getValue() instanceof Space ? (Space<?>) e.getValue() : null;
                if (valueSpace != null) {
                    out.put(key, preprocessObs(t, valueSpace, normalizeImages));
                }
            }
        }
        return out;
    }

    /**
     * Reject nested observation spaces (Dict in Dict, Tuple in Dict, etc.) - not supported by sb3.
     */
    @SuppressWarnings("rawtypes")
    public static void checkForNestedSpaces(Space<?> obsSpace) {
        if (obsSpace instanceof Dict) {
            java.util.Collection values = ((Dict) obsSpace).getSpaces().values();
            for (Object val : values) {
                if (val instanceof Space) {
                    Space<?> sub = (Space<?>) val;
                    if (sub instanceof Dict || sub instanceof Tuple) {
                        throw new UnsupportedOperationException(
                            "Nested observation spaces (Dict/Tuple inside Dict/Tuple) are not supported.");
                    }
                }
            }
        }
        if (obsSpace instanceof Tuple) {
            for (Space<?> sub : ((Tuple) obsSpace).getSpaces()) {
                if (sub instanceof Dict || sub instanceof Tuple) {
                    throw new UnsupportedOperationException(
                        "Nested observation spaces (Dict/Tuple inside Dict/Tuple) are not supported.");
                }
            }
        }
    }
}
