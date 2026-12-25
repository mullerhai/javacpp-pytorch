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

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Compatibility shim that converts legacy OpenAI-Gym style environments and
 * spaces into the Gymnasium types used internally by SB3.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/vec_env/patch_gym.py:1-100}
 * （{@code _patch_env} 与 {@code _convert_space}）。</b></p>
 *
 * <p>Python 语义（改自 {@code https://github.com/thu-ml/tianshou}）：</p>
 * <ol>
 *   <li>如果传入的已经是 Gymnasium 的 env / space，<b>原样返回</b>；</li>
 *   <li>否则要求安装 {@code shimmy}，用
 *       {@code shimmy.GymV26CompatibilityV0} / {@code GymV21CompatibilityV0}
 *       做转换；</li>
 *   <li>根据 {@code env.unwrapped.reset} 的签名里是否有 {@code seed} 参数，
 *       区分 Gym 0.26+ 与 Gym 0.21。</li>
 * </ol>
 *
 * <p><b>Java 端口说明。</b>本项目把 Gymnasium 直接实现为 Java 类
 * （{@code org.bytedeco.pytorch.rl.gymnasium}），没有 Python 侧的
 * {@code gym} / {@code shimmy} 依赖，因此：</p>
 * <ul>
 *   <li>已经是 Gymnasium 类型的 env / space → <b>原样返回</b>；</li>
 *   <li>不是 Gymnasium 类型 → 抛出带明确指引的异常
 *       （提示用户改用 Gymnasium 风格的环境）。</li>
 * </ul>
 */
public final class PatchGym {

    private PatchGym() {}

    /**
     * Patch an environment so that it returns a Gymnasium environment.
     *
     * <p><b>对应 Python：{@code common/vec_env/patch_gym.py:19-64}
     * （{@code _patch_env}）。</b></p>
     *
     * @param env the environment to patch
     * @param <Obs> the observation type
     * @param <Act> the action type
     * @return the (possibly) patched environment
     * @throws IllegalArgumentException if the env is not a Gymnasium environment
     */
    @SuppressWarnings("unchecked")
    public static <Obs, Act> Env<Obs, Act> patchEnv(Env<?, ?> env) {
        // Gymnasium env → no patching to be done
        if (env == null) {
            throw new IllegalArgumentException(
                    "The environment is null, not a Gymnasium environment.");
        }
        if (env instanceof Env) {
            return (Env<Obs, Act>) env;
        }
        throw new IllegalArgumentException(
                "The environment is of type " + env.getClass().getName()
                + ", not a Gymnasium environment. Stable-Baselines3 (SB3) has transitioned"
                + " to using Gymnasium internally. Please provide a Gymnasium-compatible"
                + " environment (see org.bytedeco.pytorch.rl.gymnasium.core.Env).");
    }

    /**
     * Patch a space so that it returns a Gymnasium space.
     *
     * <p><b>对应 Python：{@code common/vec_env/patch_gym.py:67-100}
     * （{@code _convert_space}）。</b></p>
     *
     * @param space the space to convert
     * @param <T> the sample type of the space
     * @return the (possibly) converted space
     * @throws IllegalArgumentException if the space is not a Gymnasium space
     */
    @SuppressWarnings("unchecked")
    public static <T> Space<T> convertSpace(Space<?> space) {
        // Gymnasium space → no conversion to be done
        if (space == null) {
            throw new IllegalArgumentException(
                    "The space is null, not a Gymnasium space.");
        }
        if (space instanceof Space) {
            return (Space<T>) space;
        }
        throw new IllegalArgumentException(
                "The space is of type " + space.getClass().getName()
                + ", not a Gymnasium space. Stable-Baselines3 (SB3) has transitioned"
                + " to using Gymnasium internally. Please provide a Gymnasium-compatible"
                + " space (see org.bytedeco.pytorch.rl.gymnasium.spaces.Space).");
    }
}
