/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.util.List;

/**
 * Sequence writer.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:135-147}
 * （{@code class SeqWriter}）。</b></p>
 *
 * <p>Python 的 {@code write_sequence} 是 {@code raise NotImplementedError}，
 * 即抽象基类。Java 侧用 interface 表达，语义等价。</p>
 */
public interface SeqWriter {

    /**
     * Write a sequence to file.
     *
     * @param sequence the elements to write
     */
    void writeSequence(List<String> sequence);
}
