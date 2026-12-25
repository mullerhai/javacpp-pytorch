/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception), which
 * permits linking to and distributing this code without a copy of the
 * license file (see LICENSE.txt for details).
 */
package org.bytedeco.pytorch.llm.transformers;

import org.bytedeco.pytorch.Tensor;

/**
 * <b>显式张量生命周期管理</b> —— 解决 JavaCPP 延迟释放导致的显存累积 / OOM。
 *
 * <p><b>问题背景</b>：JavaCPP 的 {@code Tensor} 继承自 {@code Pointer}，
 * 其原生内存由 {@code DeallocatorReference}（一个 {@code PhantomReference}）
 * 管理，<b>只有在 Java GC 回收该 Java 对象时才会真正释放</b>。
 * 而 MPS / CUDA 的显存紧张并不会给 Java 堆施加压力，
 * 于是 Java GC 迟迟不触发，原生张量就一直挂着：</p>
 *
 * <pre>{@code
 * MPS backend out of memory (MPS allocated: 20.13 GiB, ...)
 * }</pre>
 *
 * <p>实测（Qwen3-0.6B，MPS，10 轮对话）：每轮 256 token 约产生
 * <b>30 万个</b>未被 GC 回收的原生张量引用；到第 3 轮时
 * MPS 已用显存冲到 20 GiB 上限直接 OOM。</p>
 *
 * <p><b>解决办法</b>：在张量生命周期明确结束的地方显式调用
 * {@link Pointer#close()}（等价于 {@code releaseReference()}），
 * 让 libtorch 立刻归还显存。<b>关键点</b>：{@code close()} 是<b>幂等</b>的
 * —— 引用计数归零后 {@code deallocator} 被置空，重复调用无副作用，
 * 因此可以放心地「用完就关」，即使 Java GC 之后再回收也不会二次释放。</p>
 *
 * <p>本类提供一组安全便捷的释放辅助方法：</p>
 */
public final class Tensors {

    private Tensors() {}

    /**
     * 释放一个张量（幂等，null 安全）。
     *
     * <p>{@code close()} 只会真正释放一次：JavaCPP 的
     * {@code DeallocatorReference.release()} 在计数归零后把
     * {@code deallocator} 置为 {@code null}，后续调用直接返回。</p>
     */
    public static void release(Tensor t) {
        if (t == null) return;
        try {
            t.close();
        } catch (Throwable ignored) {
            // 已释放 / 无效指针：忽略
        }
    }

    /** 释放一组张量（幂等，null 安全）。 */
    public static void release(Tensor... ts) {
        if (ts == null) return;
        for (Tensor t : ts) release(t);
    }

    /** 释放数组中的所有张量。 */
    public static void releaseAll(Tensor[] ts) {
        if (ts == null) return;
        for (Tensor t : ts) release(t);
    }

    /**
     * 释放一个 {@link org.bytedeco.javacpp.Pointer}（如 KV cache 缓冲区）。
     */
    public static void releasePtr(org.bytedeco.javacpp.Pointer p) {
        if (p == null) return;
        try {
            p.close();
        } catch (Throwable ignored) {
        }
    }

    /**
     * 把张量移到 CPU 并读取其内容（用于诊断 / 取值）。
     *
     * <p>注意：返回的 CPU 张量<b>由调用方负责释放</b>。</p>
     */
    public static Tensor toCpu(Tensor t) {
        if (t == null) return null;
        try {
            if (t.device() != null && t.device().type()
                    != org.bytedeco.pytorch.global.torch.kCPU()) {
                return t.cpu();
            }
        } catch (Throwable ignored) {
        }
        return t;
    }
}
