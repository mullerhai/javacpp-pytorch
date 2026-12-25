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
package org.bytedeco.pytorch.rl.gymnasium.wrappers.vector;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorStepResult;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorWrapper;

/**
 * Converts the info format of vectorized environments from {@code Map} to
 * {@code List<Map>}.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/vector/dict_info_to_list.py}
 * {@code class DictInfoToList}:</p>
 *
 * <pre>{@code
 * class DictInfoToList(VectorWrapper[ObsType, ActType, ObsType, ActType, ArrayType]):
 *     def __init__(self, env: VectorEnv[ObsType, ActType, ArrayType]) -> None:
 *         super().__init__(env)
 *
 *     def step(self, actions):
 *         observation, reward, terminated, truncated, infos = self.env.step(actions)
 *         assert isinstance(infos, dict)
 *         list_info = self._convert_info_to_list(infos)
 *         return observation, reward, terminated, truncated, list_info
 *
 *     def reset(self, *, seed=None, options=None):
 *         obs, infos = self.env.reset(seed=seed, options=options)
 *         assert isinstance(infos, dict)
 *         list_info = self._convert_info_to_list(infos)
 *         return obs, list_info
 *
 *     def _convert_info_to_list(self, vector_infos):
 *         list_info = [{} for _ in range(self.num_envs)]
 *
 *         for key, value in vector_infos.items():
 *             # Skip the boolean masks (``_key`` paired with ``key``), but not info keys
 *             #   that start with an underscore themselves, e.g., ``_key`` with mask ``__key``
 *             if key.startswith("_") and key[1:] in vector_infos:
 *                 continue
 *
 *             binary_key = f"_{key}"
 *             if isinstance(value, dict):
 *                 value_list_info = self._convert_info_to_list(value)
 *                 assert len(value_list_info) == self.num_envs
 *
 *                 if binary_key in vector_infos:
 *                     for env_num, (env_info, has_info) in enumerate(
 *                         zip(value_list_info, vector_infos[binary_key], strict=True)
 *                     ):
 *                         if has_info:
 *                             list_info[env_num][key] = env_info
 *                 else:
 *                     for env_num, sub_value in enumerate(value_list_info):
 *                         list_info[env_num][key] = sub_value
 *             else:
 *                 assert isinstance(value, np.ndarray)
 *                 assert len(value) == self.num_envs
 *
 *                 if binary_key in vector_infos:
 *                     for env_num, has_info in enumerate(vector_infos[binary_key]):
 *                         if has_info:
 *                             list_info[env_num][key] = value[env_num]
 *                 else:
 *                     for env_num, sub_value in enumerate(value):
 *                         list_info[env_num][key] = sub_value
 *
 *         return list_info
 * }</pre>
 *
 * <p>★ Key behaviour ★ — the boolean mask convention: an info key
 * {@code "x"} may be accompanied by a mask key {@code "_x"} holding one
 * boolean per sub-environment.  When the mask is present, the value is only
 * copied to the sub-environments whose mask entry is {@code true}.  The mask
 * key itself is <b>not</b> copied.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class DictInfoToList<ObsType, ActType>
        extends VectorWrapper<ObsType, ActType, ObsType, ActType> {

    /**
     * Create a dict-info-to-list wrapper.
     *
     * @param env the vector environment to wrap
     */
    public DictInfoToList(VectorEnv<ObsType, ActType> env) {
        super(env);
    }

    @Override
    public VectorStepResult<ObsType> step(ActType[] actions) {
        VectorStepResult<ObsType> result = env.step(actions);
        return new VectorStepResult<>(result.observations(), result.rewards(),
                result.terminations(), result.truncations(),
                convertInfoToList(asInfoMap(result.infos())));
    }

    /**
     * Narrow the info payload to the aggregated dictionary.
     *
     * @param infos the info payload
     * @return the aggregated dictionary
     */
    @SuppressWarnings("unchecked")
    private static Map<String, Object> asInfoMap(Object infos) {
        if (infos instanceof Map) {
            return (Map<String, Object>) infos;
        }
        return new LinkedHashMap<>();
    }

    @Override
    public ObsType[] reset(int seed, Options options) {
        ObsType[] obs = env.reset(seed, options);
        return obs;
    }

    /**
     * Convert a vectorized info dictionary into a list of per-environment
     * dictionaries.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code DictInfoToList._convert_info_to_list}.</p>
     *
     * @param vectorInfos the aggregated info dictionary
     * @return one dictionary per sub-environment
     */
    @SuppressWarnings("unchecked")
    public Map<String, Object>[] convertInfoToList(Map<String, Object> vectorInfos) {
        int numEnvs = getNumEnvs();
        List<Map<String, Object>> listInfo = new ArrayList<>(numEnvs);
        for (int i = 0; i < numEnvs; i++) {
            listInfo.add(new LinkedHashMap<>());
        }
        if (vectorInfos == null) {
            return listInfo.toArray(new Map[0]);
        }

        for (Map.Entry<String, Object> entry : vectorInfos.entrySet()) {
            String key = entry.getKey();
            Object value = entry.getValue();

            // Skip the boolean masks (``_key`` paired with ``key``), but not
            // info keys that start with an underscore themselves.
            if (key.startsWith("_") && vectorInfos.containsKey(key.substring(1))) {
                continue;
            }

            String binaryKey = "_" + key;

            if (value instanceof Map) {
                Map<String, Object>[] valueListInfo = convertInfoToList((Map<String, Object>) value);
                if (valueListInfo.length != numEnvs) {
                    throw new IllegalStateException(
                            "Expects " + valueListInfo.length + " to have length equal to the num-envs ("
                                    + numEnvs + "), actual length is " + valueListInfo.length);
                }
                if (vectorInfos.containsKey(binaryKey)) {
                    boolean[] mask = toBooleanArray(vectorInfos.get(binaryKey));
                    for (int envNum = 0; envNum < numEnvs; envNum++) {
                        if (mask[envNum]) {
                            listInfo.get(envNum).put(key, valueListInfo[envNum]);
                        }
                    }
                } else {
                    for (int envNum = 0; envNum < numEnvs; envNum++) {
                        listInfo.get(envNum).put(key, valueListInfo[envNum]);
                    }
                }
            } else {
                Object[] values = toObjectArray(value);
                if (values.length != numEnvs) {
                    throw new IllegalStateException(
                            "Expects " + values.length + " to have length equal to the num-envs ("
                                    + numEnvs + "), actual length is " + values.length);
                }
                if (vectorInfos.containsKey(binaryKey)) {
                    boolean[] mask = toBooleanArray(vectorInfos.get(binaryKey));
                    for (int envNum = 0; envNum < numEnvs; envNum++) {
                        if (mask[envNum]) {
                            listInfo.get(envNum).put(key, values[envNum]);
                        }
                    }
                } else {
                    for (int envNum = 0; envNum < numEnvs; envNum++) {
                        listInfo.get(envNum).put(key, values[envNum]);
                    }
                }
            }
        }
        return listInfo.toArray(new Map[0]);
    }

    /**
     * Convert a value into an array of per-environment values.
     *
     * @param value the value
     * @return the per-environment values
     */
    private static Object[] toObjectArray(Object value) {
        if (value instanceof Object[]) {
            return (Object[]) value;
        }
        if (value instanceof double[]) {
            double[] src = (double[]) value;
            Object[] out = new Object[src.length];
            System.arraycopy(src, 0, out, 0, src.length);
            return out;
        }
        if (value instanceof float[]) {
            float[] src = (float[]) value;
            Object[] out = new Object[src.length];
            System.arraycopy(src, 0, out, 0, src.length);
            return out;
        }
        if (value instanceof int[]) {
            int[] src = (int[]) value;
            Object[] out = new Object[src.length];
            System.arraycopy(src, 0, out, 0, src.length);
            return out;
        }
        if (value instanceof long[]) {
            long[] src = (long[]) value;
            Object[] out = new Object[src.length];
            System.arraycopy(src, 0, out, 0, src.length);
            return out;
        }
        if (value instanceof boolean[]) {
            boolean[] src = (boolean[]) value;
            Object[] out = new Object[src.length];
            System.arraycopy(src, 0, out, 0, src.length);
            return out;
        }
        if (value instanceof List) {
            return ((List<?>) value).toArray();
        }
        throw new IllegalArgumentException(
                "Expects the vector info value to be an array, actual type: "
                        + (value == null ? "null" : value.getClass().getSimpleName()));
    }

    /**
     * Convert a value into a boolean mask.
     *
     * @param value the value
     * @return the mask
     */
    private static boolean[] toBooleanArray(Object value) {
        if (value instanceof boolean[]) {
            return (boolean[]) value;
        }
        Object[] values = toObjectArray(value);
        boolean[] out = new boolean[values.length];
        for (int i = 0; i < values.length; i++) {
            Object v = values[i];
            out[i] = v instanceof Boolean ? (Boolean) v : (v != null && Double.parseDouble(v.toString()) != 0.0);
        }
        return out;
    }
}
