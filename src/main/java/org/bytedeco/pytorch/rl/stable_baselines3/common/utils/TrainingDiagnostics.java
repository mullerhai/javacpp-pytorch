/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.utils;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * 训练期错误统计：把"静默失败"变成<b>可观测指标</b>。
 *
 * <p><b>为什么需要这个类。</b></p>
 * <p>之前的 Java 版 SB3 在训练主循环里有 <b>333 处 {@code catch (Throwable)}</b>，
 * 其中 <b>271 处是空 catch 块</b>。典型例子（{@code dqn/DQN.java}）：</p>
 * <pre>{@code
 * } catch (Throwable t) {
 *     if (verbose >= 1) {
 *         System.err.println("DQN target error: " + t.getMessage());
 *     }
 *     continue;          // ← 训练步直接跳过！梯度状态已污染
 * }
 * }</pre>
 * <p>后果有三条，都很致命：</p>
 * <ol>
 *   <li>训练步被静默跳过 → 梯度可能已污染而 {@code optimizer.step()} 没执行，
 *       训练曲线"看起来在动"其实是坏的；</li>
 *   <li>{@code predict()} 返回 {@code zeros(1)} 而不是抛异常
 *       → 上游 episode 逻辑拿到<b>假动作</b>，reward 曲线失真；</li>
 *   <li>错误<b>完全不可观测</b>：没有计数、没有告警、没有失败率。</li>
 * </ol>
 *
 * <p><b>Python 的对应行为。</b>
 * SB3 让异常直接冒泡（{@code ValueError} / {@code AssertionError}），
 * gymnasium 的 {@code WrapperError} 也是抛出。这样 callback 能捕获它、
 * 日志能记录它、CI 能因它失败。</p>
 *
 * <p><b>本类的用法。</b>
 * 训练路径上的错误<b>仍然抛出</b>（保证语义与上游一致），
 * 但同时记录到 {@link TrainingDiagnostics}，
 * 让 {@code logger.record("train/errors", ...)} 能把失败率暴露出来。</p>
 */
public final class TrainingDiagnostics {

    private static final TrainingDiagnostics GLOBAL = new TrainingDiagnostics();

    /** 总错误数。 */
    private final AtomicLong errors = new AtomicLong();

    /** 被跳过的训练步数。 */
    private final AtomicLong skippedSteps = new AtomicLong();

    /** 按类别分组的错误计数。 */
    private final Map<String, AtomicLong> byKind = new ConcurrentHashMap<>();

    /** 按类别分组的被跳过步数。 */
    private final Map<String, AtomicLong> skippedByKind = new ConcurrentHashMap<>();

    /** 最近一次错误的描述（用于排障）。 */
    private volatile String lastError;

    /** 最近一次错误发生的时刻（毫秒）。 */
    private volatile long lastErrorAtMillis;

    public TrainingDiagnostics() {
    }

    /** @return 全局共享的诊断实例 */
    public static TrainingDiagnostics getGlobal() {
        return GLOBAL;
    }

    /**
     * 记录一个错误。
     *
     * @param t    异常
     * @param kind 类别（如 {@code "target"}、{@code "actor"}、{@code "buffer"}）
     */
    public void record(Throwable t, String kind) {
        errors.incrementAndGet();
        String key = kind == null ? "unknown" : kind;
        byKind.computeIfAbsent(key, k -> new AtomicLong()).incrementAndGet();
        lastError = t == null ? key : (t.getClass().getSimpleName() + ": " + t.getMessage());
        lastErrorAtMillis = System.currentTimeMillis();
    }

    /**
     * 记录一个被跳过的训练步。
     *
     * @param kind 类别
     */
    public void recordSkippedStep(String kind) {
        skippedSteps.incrementAndGet();
        String key = kind == null ? "unknown" : kind;
        skippedByKind.computeIfAbsent(key, k -> new AtomicLong()).incrementAndGet();
    }

    public long getErrorCount() {
        return errors.get();
    }

    public long getSkippedStepCount() {
        return skippedSteps.get();
    }

    /**
     * 最近一次错误的描述。
     *
     * @return 错误描述；没有错误时返回 {@code null}
     */
    public String getLastError() {
        return lastError;
    }

    public long getLastErrorAtMillis() {
        return lastErrorAtMillis;
    }

    /**
     * 某类别的错误计数。
     *
     * @param kind 类别
     * @return 计数
     */
    public long getErrorCount(String kind) {
        AtomicLong c = byKind.get(kind);
        return c == null ? 0 : c.get();
    }

    /**
     * 所有类别的错误计数快照。
     *
     * @return 类别 → 计数
     */
    public Map<String, Long> getErrorCounts() {
        Map<String, Long> out = new java.util.LinkedHashMap<>();
        for (Map.Entry<String, AtomicLong> e : byKind.entrySet()) {
            out.put(e.getKey(), e.getValue().get());
        }
        return out;
    }

    /**
     * 把诊断指标写进 logger。
     *
     * <p>调用方在每次 {@code logger.dump()} 之前调用一次，
     * 这样训练日志里就有 {@code train/errors} 和 {@code train/skipped_steps}，
     * 失败率<b>可视化</b>而不是消失在控制台里。</p>
     *
     * @param logger SB3 的 logger（可为 {@code null}）
     */
    public void reportTo(org.bytedeco.pytorch.rl.stable_baselines3.common.logger.Logger logger) {
        if (logger == null) {
            return;
        }
        try {
            logger.record("train/errors", (float) errors.get());
            logger.record("train/skipped_steps", (float) skippedSteps.get());
            for (Map.Entry<String, Long> e : getErrorCounts().entrySet()) {
                logger.record("train/errors/" + e.getKey(), e.getValue().floatValue());
            }
        } catch (Throwable ignored) {
            // 指标上报失败不应影响训练
        }
    }

    /** 清空所有计数。 */
    public void reset() {
        errors.set(0);
        skippedSteps.set(0);
        byKind.clear();
        skippedByKind.clear();
        lastError = null;
        lastErrorAtMillis = 0;
    }
}
