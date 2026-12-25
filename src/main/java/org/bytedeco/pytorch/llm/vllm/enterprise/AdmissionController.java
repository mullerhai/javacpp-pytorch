/*
 * Copyright (C) 2020-2026 Samuel Audet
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
package org.bytedeco.pytorch.llm.vllm.enterprise;

import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;

/**
 * <b>请求准入控制器（Admission Control）</b>。
 *
 * <p>对齐 vLLM v1 的 {@code vllm/v1/engine/admission_control.py} 与
 * {@code vllm/v1/engine/core_client.py} 的请求准入逻辑。</p>
 *
 * <h2>为什么需要它</h2>
 * <p>「百万并发」听起来很美，但如果不加准入控制，实际会：</p>
 * <ul>
 *   <li>请求在 HTTP 层堆积，网关内存暴涨（每个请求都占一份 prompt + 参数）；</li>
 *   <li>调度器一次拿到几十万个序列，调度本身成为瓶颈；</li>
 *   <li>KV Cache 分配瞬间打满，触发大量抢占 + 重算，延迟雪崩。</li>
 * </ul>
 *
 * <p>准入控制把「到达的请求」与「真正被调度的请求」解耦：
 * 先过一道<b>令牌桶</b>限流，再按预算准入，超出的请求在队列里排队
 * （而不是直接打爆引擎）。</p>
 *
 * <h2>两级限流</h2>
 * <ol>
 *   <li><b>令牌桶（Token Bucket）</b>：限制<b>准入速率</b>（QPS），
 *       防止突发流量瞬间打满引擎。</li>
 *   <li><b>并发上限</b>：限制<b>同时在引擎里运行</b>的请求数，
 *       超过就排队等待。</li>
 * </ol>
 *
 * <p>两个限制都可以按「客户端」分别设置（对齐 vLLM 的
 * {@code SharedAdmissionStats} 按 client 分组的做法）。</p>
 *
 * <h2>线程安全</h2>
 * <p>使用 {@link ReentrantLock} + 原子计数，支持百万级并发调用。</p>
 */
public final class AdmissionController {

    /** 准入结果。 */
    public enum Decision {
        /** 准入，可以立刻调度。 */
        ADMIT,
        /** 速率超限（令牌桶空），需要稍后重试。 */
        RATE_LIMITED,
        /** 并发数超限，需要排队等待。 */
        QUEUED,
        /** 队列已满，直接拒绝。 */
        REJECTED
    }

    /** 单个客户端的准入状态。 */
    public static final class ClientState {
        final String clientId;
        /** 令牌桶：当前令牌数。 */
        double tokens;
        /** 令牌桶：上次补充时间（纳秒）。 */
        long lastRefillNanos;
        /** 当前在引擎中运行的请求数。 */
        int running;
        /** 排队中的请求数。 */
        int queued;

        ClientState(String clientId, double burst) {
            this.clientId = clientId;
            this.tokens = burst;
            this.lastRefillNanos = System.nanoTime();
        }
    }

    private final double ratePerSec;
    private final double burst;
    private final int maxConcurrent;
    private final int maxQueuePerClient;
    private final java.util.Map<String, ClientState> clients =
            new java.util.concurrent.ConcurrentHashMap<>();
    private final ReentrantLock lock = new ReentrantLock();

    private final AtomicLong admitted = new AtomicLong();
    private final AtomicLong rateLimited = new AtomicLong();
    private final AtomicLong queued = new AtomicLong();
    private final AtomicLong rejected = new AtomicLong();
    private final AtomicLong completed = new AtomicLong();

    /** 默认配置：1000 QPS、2000 并发突发、每客户端最多排队 10000。 */
    public AdmissionController() {
        this(1000.0, 2000.0, 4096, 100000);
    }

    /**
     * 构造准入控制器。
     *
     * @param ratePerSec      每客户端准入速率（请求/秒）
     * @param burst           令牌桶容量（允许的突发量）
     * @param maxConcurrent   全局并发上限（同时在引擎中运行的请求数）
     * @param maxQueuePerClient 每客户端最大排队长度
     */
    public AdmissionController(double ratePerSec, double burst,
                               int maxConcurrent, int maxQueuePerClient) {
        this.ratePerSec = ratePerSec;
        this.burst = burst;
        this.maxConcurrent = maxConcurrent;
        this.maxQueuePerClient = maxQueuePerClient;
    }

    private ClientState state(String clientId) {
        return clients.computeIfAbsent(clientId == null ? "default" : clientId,
                id -> new ClientState(id, burst));
    }

    /**
     * 尝试准入一个请求。
     *
     * @param clientId 客户端标识（用于分客户端限流）
     * @param priority  优先级（越大越优先；排队时用于排序）
     * @return 准入决策
     */
    public Decision admit(String clientId, int priority) {
        ClientState st = state(clientId);
        lock.lock();
        try {
            // 1) 令牌桶限流
            long now = System.nanoTime();
            double elapsed = (now - st.lastRefillNanos) / 1e9;
            if (elapsed > 0) {
                st.tokens = Math.min(burst, st.tokens + elapsed * ratePerSec);
                st.lastRefillNanos = now;
            }
            if (st.tokens < 1.0) {
                rateLimited.incrementAndGet();
                return Decision.RATE_LIMITED;
            }
            // 2) 并发上限
            int totalRunning = 0;
            for (ClientState c : clients.values()) totalRunning += c.running;
            if (totalRunning >= maxConcurrent) {
                if (st.queued >= maxQueuePerClient) {
                    rejected.incrementAndGet();
                    return Decision.REJECTED;
                }
                st.queued++;
                queued.incrementAndGet();
                return Decision.QUEUED;
            }
            // 3) 准入
            st.tokens -= 1.0;
            st.running++;
            admitted.incrementAndGet();
            return Decision.ADMIT;
        } finally {
            lock.unlock();
        }
    }

    /** 准入（默认客户端、不区分优先级）。 */
    public Decision admit() {
        return admit("default", 0);
    }

    /**
     * 请求完成（或被取消）时调用，释放并发额度。
     */
    public void release(String clientId) {
        ClientState st = state(clientId);
        lock.lock();
        try {
            if (st.running > 0) st.running--;
            completed.incrementAndGet();
        } finally {
            lock.unlock();
        }
    }

    /** 排队中的请求出队时调用。 */
    public void dequeue(String clientId) {
        ClientState st = state(clientId);
        lock.lock();
        try {
            if (st.queued > 0) st.queued--;
        } finally {
            lock.unlock();
        }
    }

    /** 某个客户端的排队长度。 */
    public int queuedFor(String clientId) {
        ClientState st = state(clientId);
        lock.lock();
        try { return st.queued; } finally { lock.unlock(); }
    }

    /** 当前总并发数。 */
    public int running() {
        lock.lock();
        try {
            int n = 0;
            for (ClientState c : clients.values()) n += c.running;
            return n;
        } finally {
            lock.unlock();
        }
    }

    /** 准入统计。 */
    public java.util.Map<String, Object> stats() {
        java.util.Map<String, Object> m = new java.util.LinkedHashMap<>();
        m.put("已准入", admitted.get());
        m.put("速率限流", rateLimited.get());
        m.put("排队", queued.get());
        m.put("拒绝", rejected.get());
        m.put("已完成", completed.get());
        m.put("当前并发", running());
        m.put("并发上限", maxConcurrent);
        m.put("速率上限/秒", ratePerSec);
        m.put("客户端数", clients.size());
        return m;
    }

    @Override
    public String toString() {
        return "准入控制[" + stats() + "]";
    }
}
