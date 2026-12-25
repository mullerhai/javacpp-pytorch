/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.vllm.scheduler;

/**
 * <b>调度器过载异常</b> —— 背压信号。
 *
 * <p>当等待队列达到 {@link org.bytedeco.pytorch.llm.vllm.EngineConfig#maxWaitingRequests}
 * 上限时抛出，表示引擎已经「满载」，上层应当：</p>
 * <ul>
 *   <li>HTTP 网关：返回 <b>429 Too Many Requests</b> + {@code Retry-After}；</li>
 *   <li>准入控制器：把请求放进排队队列，等待额度释放；</li>
 *   <li>批处理驱动：暂缓投递，等下一轮调度。</li>
 * </ul>
 *
 * <p>这是<b>有界队列 + 显式背压</b>的标准企业模式：
 * 宁可让上游知道「现在接不下」，也不要让引擎在内部无限堆积直到 OOM。</p>
 *
 * @see org.bytedeco.pytorch.llm.vllm.scheduler.Scheduler#add
 */
public class SchedulerOverloadedException extends RuntimeException {

    private static final long serialVersionUID = 1L;

    /** 触发时的等待队列长度。 */
    private final int waitingCount;
    /** 等待队列上限。 */
    private final int limit;

    public SchedulerOverloadedException(int waitingCount, int limit) {
        super(String.format(
                "调度器过载：等待队列已达上限（当前=%d，上限=%d），请稍后重试或排队",
                waitingCount, limit));
        this.waitingCount = waitingCount;
        this.limit = limit;
    }

    /** 触发时的等待队列长度。 */
    public int waitingCount() { return waitingCount; }

    /** 等待队列上限。 */
    public int limit() { return limit; }
}
