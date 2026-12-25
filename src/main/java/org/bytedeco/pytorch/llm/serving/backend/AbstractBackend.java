package org.bytedeco.pytorch.llm.serving.backend;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * 后端请求的公共状态管理。
 *
 * <p><b>为什么抽出这个基类</b></p>
 *
 * <p>scalallms 的五个后端在「请求在途表」上踩过同一个坑，而且坑很隐蔽：</p>
 *
 * <p>原来用的是 {@code scala.collection.mutable.LinkedHashMap} ——
 * <b>非线程安全</b>的可变映射。而这张表被<b>两个方向</b>并发访问：</p>
 * <ul>
 *   <li><b>worker 线程</b>：{@code submit()} 里写；</li>
 *   <li><b>driver 线程</b>：{@code poll()} 里查找 + 删除。</li>
 * </ul>
 *
 * <p>{@code LinkedHashMap} 内部是一条<b>链表</b>，并发 {@code put} 会把链表结构<b>写坏</b> ——
 * 表现为：有些 entry <b>凭空消失</b>（结果没人认领，worker 永远等不到），
 * 有些 entry <b>取不到</b>（挂死）。</p>
 *
 * <p><b>实测现象</b>：并发 8、请求 40：{@code ok=37}，剩下 2 个永远不回来，
 * 引擎侧 {@code pending=0 active=0}（请求早就跑完了），
 * 后端侧 {@code pending=2}（结果到了但认不出来）。</p>
 *
 * <p><b>修法</b>：用 {@link ConcurrentHashMap} —— 并发写安全，
 * 且 {@code remove} 返回值是<b>原子地取出并删除</b>，只有一个线程能拿到，
 * 不会出现「两个 driver 都拿到同一个结果」。</p>
 */
public abstract class AbstractBackend implements Backend {

    /** 在途请求表（线程安全）。 */
    protected final ConcurrentHashMap<Long, PendingState> pending = new ConcurrentHashMap<>();

    /** 请求 id 生成器。 */
    private final AtomicLong requestIds = new AtomicLong(0);

    /** 显存回收器。 */
    protected final org.bytedeco.pytorch.llm.serving.MemoryReclaimer reclaimer =
            new org.bytedeco.pytorch.llm.serving.MemoryReclaimer();

    /** 已完成但还没被 {@link #poll()} 取走的结果。 */
    protected final List<BackendResult> resultBuffer = new ArrayList<>();

    /** 调度步数计数器（决定多久调一次 {@code emptyCache()}）。 */
    protected final AtomicLong stepCounter = new AtomicLong(0);

    /**
     * 在途请求状态。
     */
    public static final class PendingState {
        /** 请求 id。 */
        public final long requestId;
        /** prompt 长度。 */
        public final int promptLen;
        /** 提交时刻（epoch 纳秒）。 */
        public final long startNs;
        /** 已生成的 token。 */
        public final List<Integer> tokens = new ArrayList<>();
        /** 首 token 产出时刻。 */
        public volatile long firstTokenNs = -1L;

        public PendingState(long requestId, int promptLen, long startNs) {
            this.requestId = requestId;
            this.promptLen = promptLen;
            this.startNs = startNs;
        }

        /** 总延迟（秒）。 */
        public double latencyS() {
            return (System.nanoTime() - startNs) / 1e9;
        }

        /** 首 token 延迟（秒）。 */
        public double ttftS() {
            if (firstTokenNs < 0) return latencyS();
            return (firstTokenNs - startNs) / 1e9;
        }
    }

    /** 分配一个新的请求 id。 */
    protected long nextRequestId() {
        return requestIds.incrementAndGet();
    }

    /**
     * <b>原子地取走</b>一个在途请求状态。
     *
     * <p>{@code remove(key)} 返回被删掉的值 —— 只有一个线程能拿到，
     * 不会出现「两个 driver 都拿到同一个结果」。</p>
     */
    protected PendingState takePending(long requestId) {
        return pending.remove(requestId);
    }

    /**
     * 记录一步的分配量并按需回收显存。
     *
     * <p>JavaCPP 的 {@code Tensor} 是 Java 侧对象 —— native storage 要等 <b>Java GC</b>
     * 跑过才释放。所以推理热路径必须定期 GC，否则显存单调增长 → OOM。</p>
     */
    protected void accrueAndReclaim() {
        stepCounter.incrementAndGet();
        reclaimer.accrue(org.bytedeco.pytorch.llm.serving.MemoryReclaimer.PER_STEP_ALLOC_BYTES);
        reclaimer.maybeReclaim();
    }

    /**
     * 组装一个结果，并做 EOS 统一截断。
     *
     * @param requestId    请求 id。
     * @param tokenIds     原始 token 序列。
     * @param text         解码文本。
     * @param finishReason 结束原因。
     * @param state        请求状态。
     * @return 结果。
     */
    protected BackendResult buildResult(long requestId, List<Integer> tokenIds, String text,
                                        String finishReason, PendingState state) {
        List<Integer> tokens = (tokenIds != null && !tokenIds.isEmpty()) ? tokenIds : state.tokens;
        Integer eos = eosTokenId();
        List<Integer> truncated = Backend.truncateAtEos(tokens, eos);
        String reason = finishReason;
        if (Backend.endedAtEos(truncated, eos)
                && (reason == null || "stop".equals(reason))) {
            reason = "stop_token";
        }
        return new BackendResult(requestId, truncated, text, reason,
                state.promptLen, state.latencyS(), state.ttftS());
    }

    @Override
    public boolean backendHasPending(long requestId) {
        return pending.containsKey(requestId);
    }

    @Override
    public boolean hasPending() {
        return !pending.isEmpty();
    }

    @Override
    public void close() {
        pending.clear();
        resultBuffer.clear();
    }

    /**
     * 把引擎指标转成统一的 Map 形式。
     */
    protected static Map<String, Object> metricsOf(Object... kv) {
        Map<String, Object> m = new LinkedHashMap<>();
        for (int i = 0; i + 1 < kv.length; i += 2) {
            m.put(String.valueOf(kv[i]), kv[i + 1]);
        }
        return m;
    }
}
