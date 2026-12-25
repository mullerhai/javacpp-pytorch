/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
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
package org.bytedeco.pytorch.llm.omni;

import java.util.Map;

/**
 * 一个流水线 Stage 的抽象。
 *
 * <p>复刻 vLLM-Omni 的 Stage 概念：每个 Stage 是一组同构副本（replica），
 * 承担流水线中的一段计算。Stage 之间通过 {@link OmniStageInput} / 输出传递载荷。
 *
 * <p>上游对应的实现分散在：
 * <ul>
 *   <li>{@code vllm_omni/engine/stage_pool.py} — 副本管理</li>
 *   <li>{@code vllm_omni/core/sched/omni_ar_scheduler.py} — AR Stage</li>
 *   <li>{@code vllm_omni/core/sched/omni_generation_scheduler.py} — 生成 Stage</li>
 * </ul>
 */
public interface OmniStage {

    /** Stage 类型。 */
    enum Kind {
        /** 自回归阶段：文本 / 语义 token 生成。 */
        AUTOREGRESSIVE,
        /** 非自回归阶段：扩散 / DiT 去噪，图像/音频/视频合成。 */
        GENERATION,
        /** 纯前处理阶段：编码器 / 特征提取。 */
        PREPROCESS
    }

    /** Stage 唯一 ID。 */
    String stageId();

    /** Stage 类型。 */
    Kind kind();

    /** 副本数量。 */
    int replicaCount();

    /** 该 Stage 是否为流水线的终点（输出即最终结果）。 */
    default boolean isTerminal() { return false; }

    /**
     * 处理一个载荷并把结果送到下一 Stage。
     *
     * @param requestId 请求 ID
     * @param input     输入载荷
     * @param next      下一 Stage（终点为 {@code null}）
     */
    void process(String requestId, OmniStageInput input, OmniStage next);

    /**
     * 终止一个正在处理的请求。
     *
     * @return 是否确实中止了一个活跃请求
     */
    boolean abort(String requestId);

    /** 该 Stage 当前在途的请求数（用于负载均衡）。 */
    int inFlightCount();

    /** 释放资源。 */
    default void shutdown() {}
}
