/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.util.Map;

/**
 * Key Value writer.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:115-133}
 * （{@code class KVWriter}）。</b></p>
 *
 * <p>Python 的 {@code write} / {@code close} 都是 {@code raise NotImplementedError}，
 * 即抽象基类。Java 侧用 interface 表达，语义等价。</p>
 */
public interface KVWriter extends AutoCloseable {

    /**
     * Write a dictionary to file.
     *
     * @param keyValues   the key/value pairs to write
     * @param keyExcluded per-key exclusion tuples
     * @param step        the global step
     */
    void write(Map<String, Object> keyValues, Map<String, String[]> keyExcluded, long step);

    /** Close owned resources. */
    @Override
    void close();
}
