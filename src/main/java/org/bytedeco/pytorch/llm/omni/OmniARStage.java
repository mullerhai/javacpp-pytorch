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

import org.bytedeco.pytorch.llm.vllm.LLMEngine;
import org.bytedeco.pytorch.llm.vllm.RequestOutput;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;

import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * 自回归 Stage：把 {@link LLMEngine}（连续批处理引擎）包装成一个 Omni Stage。
 *
 * <p>对应 vLLM-Omni 的 {@code OmniARScheduler}：它本身不调度，而是把调度
 * 委托给引擎内部的连续批处理调度器（{@code llm/vllm/scheduler/Scheduler.java}），
 * 引擎以 step 为单位推进，产出的 token 经编排器路由到下一 Stage。
 *
 * <h2>与上游的差异</h2>
 * <p>上游的 AR scheduler 与 generation scheduler 共处一个进程，通过
 * {@code OmniSchedulingCoordinator} 协调。本实现把「Stage 边界」显式化为
 * Java 对象边界，使 AR 与 DiT 可以独立部署、独立扩缩容。
 *
 * <h2>关键点：Stage 亲和</h2>
 * <p>本 Stage 的 {@link #inFlightCount()} 报告引擎的活跃请求数，
 * {@link OmniStagePool} 用它做最少在途负载均衡；而一旦请求被绑定到某个
 * 副本，就一直在该副本上跑到结束 —— 保证 KV cache 局部性与前缀缓存命中。
 */
public final class OmniARStage implements OmniStage {

    private final String id;
    private final LLMEngine engine;
    private final SamplingParams defaultParams;

    /** 编排器请求 ID → 引擎请求 ID。 */
    private final Map<String, Long> engineIds = new ConcurrentHashMap<>();
    /** 引擎请求 ID → 编排器请求 ID。 */
    private final Map<Long, String> orchestratorIds = new ConcurrentHashMap<>();

    private final AtomicLong totalSubmitted = new AtomicLong(0);
    private final AtomicLong totalCompleted = new AtomicLong(0);

    public OmniARStage(String id, LLMEngine engine, SamplingParams defaultParams) {
        this.id = id;
        this.engine = engine;
        this.defaultParams = defaultParams;
    }

    @Override
    public String stageId() { return id; }

    @Override
    public Kind kind() { return Kind.AUTOREGRESSIVE; }

    @Override
    public int replicaCount() { return 1; }

    @Override
    public void process(String requestId, OmniStageInput input, OmniStage next) {
        int[] tokens = input.tokenIds();
        if (tokens == null || tokens.length == 0) {
            throw new IllegalArgumentException("AR stage requires token ids, got " + input);
        }
        SamplingParams params = defaultParams;
        Object p = input.attributes().get("sampling_params");
        if (p instanceof SamplingParams) params = (SamplingParams) p;

        long engineId = engine.addRequest(tokens, params, null, null);
        engineIds.put(requestId, engineId);
        orchestratorIds.put(engineId, requestId);
        totalSubmitted.incrementAndGet();
    }

    @Override
    public boolean abort(String requestId) {
        Long engineId = engineIds.remove(requestId);
        if (engineId == null) return false;
        orchestratorIds.remove(engineId);
        engine.abortRequest(engineId);
        return true;
    }

    @Override
    public int inFlightCount() { return engine.activeRequestCount(); }

    public LLMEngine engine() { return engine; }
    public long totalSubmitted() { return totalSubmitted.get(); }
    public long totalCompleted() { return totalCompleted.get(); }

    /**
     * 收割本 step 完成的请求，把产出交给回调。
     *
     * <p>由驱动线程周期调用（Stage 内部不自己起线程，避免与引擎的
     * 驱动线程争抢 native 资源）。
     *
     * @param sink 产出接收器
     * @return 本次收割的请求数
     */
    public int drain(List<RequestOutput> sink) {
        List<RequestOutput> outs = engine.finishPendingRequests();
        if (outs == null || outs.isEmpty()) return 0;
        sink.addAll(outs);
        totalCompleted.addAndGet(outs.size());
        return outs.size();
    }

    @Override
    public void shutdown() {
        engine.close();
    }
}
