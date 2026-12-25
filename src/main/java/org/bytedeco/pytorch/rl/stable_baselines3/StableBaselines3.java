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
package org.bytedeco.pytorch.rl.stable_baselines3;

import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.stable_baselines3.a2c.A2C;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;
import org.bytedeco.pytorch.rl.stable_baselines3.ddpg.DDPG;
import org.bytedeco.pytorch.rl.stable_baselines3.dqn.DQN;
import org.bytedeco.pytorch.rl.stable_baselines3.her.HerReplayBuffer;
import org.bytedeco.pytorch.rl.stable_baselines3.ppo.PPO;
import org.bytedeco.pytorch.rl.stable_baselines3.sac.SAC;
import org.bytedeco.pytorch.rl.stable_baselines3.td3.TD3;

/**
 * Stable Baselines3 Java - Enterprise-grade Reinforcement Learning Library.
 *
 * <p>
 * This package provides a complete port of the Python Stable-Baselines3 library to Java,
 * enabling Java developers to work with state-of-the-art reinforcement learning algorithms
 * using PyTorch tensors and deep learning capabilities through JavaCPP.
 * </p>
 *
 * <p><b>对应 Python：{@code stable_baselines3/__init__.py:1-34}。</b></p>
 *
 * <pre>{@code
 * import os
 *
 * from stable_baselines3.a2c import A2C
 * from stable_baselines3.common.utils import get_system_info
 * from stable_baselines3.ddpg import DDPG
 * from stable_baselines3.dqn import DQN
 * from stable_baselines3.her.her_replay_buffer import HerReplayBuffer
 * from stable_baselines3.ppo import PPO
 * from stable_baselines3.sac import SAC
 * from stable_baselines3.td3 import TD3
 *
 * version_file = os.path.join(os.path.dirname(__file__), "version.txt")
 * with open(version_file) as file_handler:
 *     __version__ = file_handler.read().strip()
 *
 *
 * def HER(*args, **kwargs):
 *     raise ImportError(
 *         "Since Stable Baselines 2.1.0, `HER` is now a replay buffer class `HerReplayBuffer`."
 *     )
 *
 *
 * __all__ = [
 *     "A2C", "DDPG", "DQN", "PPO", "SAC", "TD3",
 *     "HerReplayBuffer", "get_system_info",
 * ]
 * }</pre>
 *
 * <h2>Supported Algorithms</h2>
 *
 * <h3>On-Policy Algorithms</h3>
 * <ul>
 *   <li>{@link PPO} - Proximal Policy Optimization</li>
 *   <li>{@link A2C} - Advantage Actor-Critic</li>
 * </ul>
 *
 * <h3>Off-Policy Algorithms</h3>
 * <ul>
 *   <li>{@link SAC} - Soft Actor-Critic</li>
 *   <li>{@link TD3} - Twin Delayed DDPG</li>
 *   <li>{@link DDPG} - Deep Deterministic Policy Gradient</li>
 *   <li>{@link DQN} - Deep Q-Network</li>
 * </ul>
 *
 * <h2>Quick Start</h2>
 *
 * <pre>{@code
 * // Create environment
 * try (Env<Tensor, Tensor> env = Gymnasium.make("CartPole-v1")) {
 *     // Create PPO agent
 *     PPO agent = PPO.create("MlpPolicy", env);
 *
 *     // Train the agent
 *     agent.learn(100000, null, 10, true);
 *
 *     // Evaluate
 *     Tensor obs = env.reset();
 *     Tensor action = agent.predict(obs, true);
 * }
 * }</pre>
 *
 * <h2>Policy Types</h2>
 *
 * <ul>
 *   <li>MlpPolicy - Multi-layer perceptron for vector observations</li>
 *   <li>CnnPolicy - Convolutional neural network for image observations</li>
 *   <li>MultiInputPolicy - For dictionary observation spaces</li>
 * </ul>
 *
 * @see PPO
 * @see A2C
 * @see SAC
 * @see TD3
 * @see DQN
 * @see DDPG
 */
public final class StableBaselines3 {

    /** Version string — Python: {@code __version__} read from {@code version.txt}. */
    public static final String VERSION = "1.0.0";

    /**
     * The exported names — Python: {@code __all__}.
     *
     * <p>Python 的 {@code __all__} 是一个列表；Java 侧用不可变 Map 表达
     * 同样的"公开导出面"，键是名字，值是对应的类型。</p>
     */
    public static final Map<String, Class<?>> ALL = buildAll();

    private StableBaselines3() {
        // Utility class
    }

    /**
     * Build the {@code __all__} table.
     *
     * @return the exported names
     */
    private static Map<String, Class<?>> buildAll() {
        Map<String, Class<?>> m = new LinkedHashMap<>();
        m.put("A2C", A2C.class);
        m.put("DDPG", DDPG.class);
        m.put("DQN", DQN.class);
        m.put("PPO", PPO.class);
        m.put("SAC", SAC.class);
        m.put("TD3", TD3.class);
        m.put("HerReplayBuffer", HerReplayBuffer.class);
        m.put("get_system_info", Utils.class);
        return java.util.Collections.unmodifiableMap(m);
    }

    /**
     * Get the library version.
     *
     * @return Version string
     */
    public static String getVersion() {
        return VERSION;
    }

    /**
     * The legacy {@code HER} entry point.
     *
     * <p><b>对应 Python：{@code stable_baselines3/__init__.py:20-24}。</b></p>
     *
     * <pre>{@code
     * def HER(*args, **kwargs):
     *     raise ImportError(
     *         "Since Stable Baselines 2.1.0, `HER` is now a replay buffer class `HerReplayBuffer`.\n "
     *         "Please check the documentation for more information: ..."
     *     )
     * }</pre>
     *
     * <p>Python 侧永远抛 {@code ImportError} —— HER 在 2.1.0 之后变成了
     * 一个 replay buffer 类。Java 侧对应抛 {@link UnsupportedOperationException}。</p>
     */
    public static void HER() {
        throw new UnsupportedOperationException(
                "Since Stable Baselines 2.1.0, `HER` is now a replay buffer class `HerReplayBuffer`."
                + "\n Please check the documentation for more information: "
                + "https://stable-baselines3.readthedocs.io/");
    }

    /**
     * Retrieve system and environment info for the current system.
     *
     * <p><b>对应 Python：{@code common/utils.py:600-633}
     * （{@code get_system_info}）。</b></p>
     *
     * @param printInfo whether to print the info
     * @return a pair of (info map, formatted string)
     */
    public static Object[] getSystemInfo(boolean printInfo) {
        return Utils.getSystemInfo(printInfo);
    }

    /**
     * Print system information for debugging.
     */
    public static void getSystemInfo() {
        getSystemInfo(true);
    }
}
