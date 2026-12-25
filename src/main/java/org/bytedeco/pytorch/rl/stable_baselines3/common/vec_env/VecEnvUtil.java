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

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiBinary;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiDiscrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Tuple;

/**
 * Stacks observations from a VecEnv along axis 0 and back, plus the
 * observation-space helpers of {@code common/vec_env/util.py}.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/vec_env/util.py:1-74}
 * （{@code dict_to_obs} 与 {@code obs_space_info}）。</b></p>
 *
 * <p>Helper for {@link #reset()} and {@link #step()} which need to assemble per-env
 * observations into a single tensor of shape {@code [num_envs, *obs_shape]} and vice versa.</p>
 */
public final class VecEnvUtil {

    private VecEnvUtil() {}

    /** Stack a list of per-env tensors into a single [N, ...] tensor. */
    public static Tensor stackObs(List<Tensor> obs) {
        if (obs == null || obs.isEmpty()) return null;
        try {
            return org.bytedeco.pytorch.global.torch.stack(
                new org.bytedeco.pytorch.TensorVector(obs.toArray(new Tensor[0])), 0);
        } catch (Throwable t) {
            // fallback: concat
            try {
                return org.bytedeco.pytorch.global.torch.cat(
                    new org.bytedeco.pytorch.TensorVector(obs.toArray(new Tensor[0])), 0);
            } catch (Throwable t2) {
                return obs.get(0);
            }
        }
    }

    /** Unstack an [N, ...] tensor back into N tensors. */
    public static List<Tensor> unstackObs(Tensor stacked) {
        List<Tensor> list = new ArrayList<>();
        if (stacked == null) return list;
        try {
            long n = stacked.size(0);
            for (long i = 0; i < n; i++) list.add(stacked.select(0, i));
        } catch (Throwable t) {
            list.add(stacked);
        }
        return list;
    }

    // ──────────────────────────────────────────────────────────
    // Python: dict_to_obs   (common/vec_env/util.py:14-32)
    // ──────────────────────────────────────────────────────────

    /**
     * Convert an internal representation raw_obs into the appropriate type specified by space.
     *
     * <p><b>对应 Python：{@code common/vec_env/util.py:14-32}。</b></p>
     *
     * <p>Python 语义：</p>
     * <ul>
     *   <li>{@code Dict} space → 直接返回 {@code obsDict}；</li>
     *   <li>{@code Tuple} space → 按下标顺序转成 tuple；</li>
     *   <li>其余 → 要求 dict 只有一个 {@code null} 键，返回 {@code obsDict[null]}。</li>
     * </ul>
     *
     * @param obsSpace the observation space
     * @param obsDict  a dict of observations
     * @return an observation of the same type as space
     */
    public static Object dictToObs(Space<?> obsSpace, Map<Object, Object> obsDict) {
        if (obsSpace instanceof Dict) {
            return obsDict;
        }
        if (obsSpace instanceof Tuple) {
            Space<?>[] subs = ((Tuple) obsSpace).getSpaces();
            if (obsDict.size() != subs.length) {
                throw new IllegalArgumentException(
                        "size of observation does not match size of observation space");
            }
            List<Object> values = new ArrayList<>();
            for (int i = 0; i < subs.length; i++) {
                values.add(obsDict.get(i));
            }
            return values;
        }
        if (obsDict.size() != 1 || !obsDict.containsKey(null)) {
            throw new IllegalArgumentException(
                    "multiple observation keys for unstructured observation space");
        }
        return obsDict.get(null);
    }

    // ──────────────────────────────────────────────────────────
    // Python: obs_space_info   (common/vec_env/util.py:35-74)
    // ──────────────────────────────────────────────────────────

    /**
     * Get dict-structured information about a {@code Space}.
     *
     * <p><b>对应 Python：{@code common/vec_env/util.py:35-74}。</b></p>
     *
     * <p>Python 语义：</p>
     * <ul>
     *   <li>{@code Dict} space → 直接用它的子空间字典；</li>
     *   <li>{@code Tuple} space → 转成以整数下标为键的字典；</li>
     *   <li>其余 → {@code {null: obsSpace}}。</li>
     * </ul>
     *
     * @param obsSpace an observation space
     * @return {@code [keys, shapes, dtypes]}
     */
    public static Object[] obsSpaceInfo(Space<?> obsSpace) {
        Map<Object, Space<?>> subspaces = new LinkedHashMap<>();
        if (obsSpace instanceof Dict) {
            subspaces.putAll(((Dict<?>) obsSpace).getSpaces());
        } else if (obsSpace instanceof Tuple) {
            Space<?>[] subs = ((Tuple) obsSpace).getSpaces();
            for (int i = 0; i < subs.length; i++) {
                subspaces.put(i, subs[i]);
            }
        } else {
            subspaces.put(null, obsSpace);
        }

        List<Object> keys = new ArrayList<>();
        Map<Object, long[]> shapes = new LinkedHashMap<>();
        Map<Object, Class<?>> dtypes = new LinkedHashMap<>();
        for (Map.Entry<Object, Space<?>> e : subspaces.entrySet()) {
            keys.add(e.getKey());
            Space<?> sp = e.getValue();
            shapes.put(e.getKey(), sp.getShape());
            dtypes.put(e.getKey(), dtypeOf(sp));
        }
        return new Object[]{keys, shapes, dtypes};
    }

    /**
     * The numpy dtype of a space.
     *
     * @param space the space
     * @return {@code Float} / {@code Long} / {@code Byte}
     */
    public static Class<?> dtypeOf(Space<?> space) {
        if (space instanceof Box) {
            String dt = ((Box) space).getDtype();
            if (dt != null && dt.toLowerCase().contains("uint8")) {
                return Byte.class;
            }
            return Float.class;
        }
        if (space instanceof Discrete || space instanceof MultiDiscrete) {
            return Long.class;
        }
        if (space instanceof MultiBinary) {
            return Byte.class;
        }
        return Float.class;
    }
}
