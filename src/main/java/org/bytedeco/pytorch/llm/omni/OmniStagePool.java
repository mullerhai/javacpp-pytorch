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

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;

/**
 * Stage 副本池：负载均衡 + 请求亲和绑定。
 *
 * <p>复刻 vLLM-Omni {@code vllm_omni/engine/stage_pool.py} 的核心语义：
 *
 * <h2>选副本（pick）</h2>
 * <p>按「<b>最少在途请求</b>」挑选可用副本，平手时用轮转游标打破僵局，
 * 保证负载均匀分布。不可用副本（被标记 unavailable）直接跳过。</p>
 *
 * <h2>亲和绑定（bind）</h2>
 * <p>请求一旦选中副本，就<b>绑定</b>到该副本直到请求结束。原因是：</p>
 * <ul>
 *   <li>KV cache 局部性 —— 同一会话的多帧 / 多 chunk 落在同一副本，
 *       前缀缓存才能命中；</li>
 *   <li>流式会话的连续性 —— 全双工会话不能中途换副本。</li>
 * </ul>
 *
 * <h2>副本下线</h2>
 * <p>{@link #markUnavailable} 后，该副本上绑定的请求会被返回给编排器，
 * 由编排器决定重试还是失败（fail closed，绝不静默丢弃）。</p>
 */
public final class OmniStagePool {

    /** 单个副本。 */
    public static final class Replica {
        private final int id;
        private final OmniStage stage;
        private final AtomicLong inFlight = new AtomicLong(0);
        private final AtomicBoolean available = new AtomicBoolean(true);
        private final LongAdder processed = new LongAdder();

        Replica(int id, OmniStage stage) {
            this.id = id;
            this.stage = stage;
        }

        public int id() { return id; }
        public OmniStage stage() { return stage; }
        public long inFlight() { return inFlight.get(); }
        public boolean isAvailable() { return available.get(); }
        public long processedCount() { return processed.sum(); }

        void acquire() { inFlight.incrementAndGet(); }
        void release() { inFlight.decrementAndGet(); }
        void markUnavailable() { available.set(false); }
        void markAvailable() { available.set(true); }
    }

    private final String stageId;
    private final List<Replica> replicas;
    private final Map<String, Replica> bindings = new ConcurrentHashMap<>();
    private final AtomicLong pickCursor = new AtomicLong(0);
    private final AtomicLong totalPicks = new AtomicLong(0);
    private final AtomicLong totalAffinityHits = new AtomicLong(0);

    public OmniStagePool(String stageId, List<OmniStage> replicaStages) {
        this.stageId = stageId;
        this.replicas = new ArrayList<>(replicaStages.size());
        for (int i = 0; i < replicaStages.size(); i++) {
            replicas.add(new Replica(i, replicaStages.get(i)));
        }
    }

    public String stageId() { return stageId; }
    public int replicaCount() { return replicas.size(); }
    public long totalPicks() { return totalPicks.get(); }
    public long totalAffinityHits() { return totalAffinityHits.get(); }

    /** 全部副本（含不可用）。 */
    public List<Replica> replicas() { return Collections.unmodifiableList(replicas); }

    /** 按 ID 取副本。 */
    public Replica replica(int id) {
        return (id >= 0 && id < replicas.size()) ? replicas.get(id) : null;
    }

    /** 向该 Stage 池的所有副本传播中止。 */
    public void abortAll(String requestId) {
        for (Replica r : replicas) {
            try {
                r.stage().abort(requestId);
            } catch (RuntimeException ignored) {
                // best effort
            }
        }
    }

    /** 可用副本 ID。 */
    public List<Integer> availableReplicaIds() {
        List<Integer> out = new ArrayList<>();
        for (Replica r : replicas) if (r.isAvailable()) out.add(r.id());
        return out;
    }

    /**
     * 选一个副本：优先复用已有绑定（亲和），否则按最少在途挑选。
     *
     * @return 选中的副本；无可用副本时返回 {@code null}
     */
    public Replica pick(String requestId) {
        if (requestId != null) {
            Replica bound = bindings.get(requestId);
            if (bound != null && bound.isAvailable()) {
                totalAffinityHits.incrementAndGet();
                return bound;
            }
            if (bound != null) {
                // 绑定的副本已下线 —— fail closed，交给编排器处理
                return null;
            }
        }
        Replica best = null;
        long bestLoad = Long.MAX_VALUE;
        int n = replicas.size();
        long cursor = pickCursor.getAndIncrement();
        for (int i = 0; i < n; i++) {
            Replica r = replicas.get((int) Math.floorMod(cursor + i, n));
            if (!r.isAvailable()) continue;
            long load = r.inFlight();
            if (load < bestLoad) {
                bestLoad = load;
                best = r;
                if (bestLoad == 0) break;   // 找到空闲副本，无需继续
            }
        }
        if (best != null) totalPicks.incrementAndGet();
        return best;
    }

    /**
     * 绑定请求到副本（亲和）。若已有绑定且副本可用，则返回既有绑定。
     */
    public Replica bind(String requestId, Replica replica) {
        if (replica == null) return null;
        Replica existing = bindings.putIfAbsent(requestId, replica);
        if (existing != null) {
            return existing.isAvailable() ? existing : null;
        }
        replica.acquire();
        return replica;
    }

    /** 取得请求已绑定的副本（可能为 null）。 */
    public Replica boundReplica(String requestId) {
        return bindings.get(requestId);
    }

    /** 解除绑定并释放在途计数。 */
    public void release(String requestId) {
        Replica r = bindings.remove(requestId);
        if (r != null) r.release();
    }

    /** 批量解除绑定。 */
    public void releaseAll(List<String> requestIds) {
        if (requestIds == null) return;
        for (String id : requestIds) release(id);
    }

    /**
     * 标记副本不可用。
     *
     * @return 该副本上仍绑定着的请求 ID（需由编排器 fail / retry）
     */
    public List<String> markUnavailable(int replicaId) {
        List<String> affected = new ArrayList<>();
        for (Map.Entry<String, Replica> e : bindings.entrySet()) {
            if (e.getValue().id() == replicaId) {
                affected.add(e.getKey());
            }
        }
        for (Replica r : replicas) {
            if (r.id() == replicaId) r.markUnavailable();
        }
        return affected;
    }

    /** 标记副本恢复可用。 */
    public void markAvailable(int replicaId) {
        for (Replica r : replicas) {
            if (r.id() == replicaId) r.markAvailable();
        }
    }

    /** 把请求重新绑定到别的副本（副本下线时的迁移）。 */
    public Replica rebind(String requestId) {
        Replica old = bindings.remove(requestId);
        if (old != null) old.release();
        Replica fresh = pick(requestId);
        if (fresh == null) return null;
        return bind(requestId, fresh);
    }

    /** 负载快照（副本 ID → 在途请求数）。 */
    public Map<Integer, Long> loadSnapshot() {
        Map<Integer, Long> m = new java.util.LinkedHashMap<>();
        for (Replica r : replicas) m.put(r.id(), r.inFlight());
        return Collections.unmodifiableMap(m);
    }

    /** 把载荷投递给选中的副本。 */
    public void submit(String requestId, Replica replica, OmniStageInput input, OmniStage next) {
        replica.stage().process(requestId, input, next);
    }

    public void shutdown() {
        for (Replica r : replicas) r.stage().shutdown();
    }
}
