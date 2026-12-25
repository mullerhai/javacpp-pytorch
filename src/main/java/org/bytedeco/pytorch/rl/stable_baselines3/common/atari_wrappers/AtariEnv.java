/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.atari_wrappers;

import java.util.List;

/**
 * The Atari-specific API that the preprocessing wrappers depend on.
 *
 * <p><b>对应 Python：{@code env.unwrapped.get_action_meanings()} 与
 * {@code env.unwrapped.ale.lives()}。</b></p>
 *
 * <p>Python 通过 {@code gym.Wrapper.unwrapped} 拿到最内层的环境，
 * 再调用 Atari 特有的两个方法：</p>
 * <ul>
 *   <li>{@code get_action_meanings()} —— 例如 {@code ["NOOP", "FIRE", "RIGHT", ...]}；</li>
 *   <li>{@code ale.lives()} —— 当前剩余命数。</li>
 * </ul>
 *
 * <p>Java 侧没有 {@code gym.Wrapper.unwrapped} 的通用机制，因此定义本接口，
 * 由具体的环境实现（通常是 ALE 适配器）提供这两个能力。</p>
 */
public interface AtariEnv {

    /**
     * @return the human-readable meaning of each action
     *        （例如 {@code ["NOOP", "FIRE", "RIGHT", "LEFT", "DOWN", "UP"]}）
     */
    List<String> getActionMeanings();

    /**
     * @return the number of lives remaining
     */
    int getLives();
}
