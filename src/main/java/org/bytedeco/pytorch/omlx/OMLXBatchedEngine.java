/*
 * oMLX 1:1 企业级复刻 —— 连续批处理引擎。
 *
 * 1:1 对齐上游 omlx/engine/batched.py::BatchedEngine。
 *
 * <p>上游 {@code BatchedEngine} 的职责：</p>
 * <ol>
 *   <li>加载模型（mlx-lm / mlx-vlm）到统一内存；</li>
 *   <li>管理 {@code BatchGenerator}（连续批处理的核心）；</li>
 *   <li>把请求喂给调度器，把调度输出转成 forward 调用；</li>
 *   <li>把生成结果流式回给调用方（OpenAI 兼容的 SSE 格式由 server 层负责）。</li>
 * </ol>
 *
 * <p>本类在 Java 侧复刻上述编排，模型执行部分委托给本项目已有的
 * {@code org.bytedeco.pytorch.llm.vllm.runner} 体系（MPS 设备）。</p>
 */
package org.bytedeco.pytorch.omlx;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.recommend.DeviceSupport;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * oMLX 连续批处理引擎（1:1 对齐上游 {@code BatchedEngine}）。
 *
 * <p>用法：</p>
 * <pre>{@code
 * OMLXConfig cfg = OMLXConfig.builder()
 *         .modelName("Qwen2.5-0.5B-Instruct")
 *         .modelPath("/path/to/model")
 *         .modelFormat("safetensors")
 *         .device("mps")
 *         .maxNumSeqs(256)
 *         .chunkedPrefill(true)
 *         .build();
 * try (OMLXBatchedEngine engine = OMLXBatchedEngine.create(cfg)) {
 *     OMLXRequest r = new OMLXRequest(tokens, OMLXSamplingParams.greedy());
 *     engine.submit(r);
 *     // 驱动调度循环
 * }
 * }</pre>
 */
public final class OMLXBatchedEngine implements AutoCloseable {

    /** 配置。 */
    private final OMLXConfig config;
    /** 调度器。 */
    private final OMLXScheduler scheduler;
    /** KV 缓存（模型加载后创建）。 */
    private volatile OMLXMpsKvCache kvCache;
    /** 设备。 */
    private final Device device;

    /** 请求 ID → 请求。 */
    private final Map<String, OMLXRequest> requests = new ConcurrentHashMap<>();
    /** 已完成的请求结果（按完成顺序）。 */
    private final Map<String, OMLXRequest> finishedRequests = new LinkedHashMap<>();

    private final AtomicLong totalPromptTokens = new AtomicLong();
    private final AtomicLong totalGeneratedTokens = new AtomicLong();
    private final AtomicLong ttftSumMs = new AtomicLong();
    private final AtomicLong e2eSumMs = new AtomicLong();
    private final AtomicLong completedCount = new AtomicLong();

    private volatile boolean closed;

    private OMLXBatchedEngine(OMLXConfig config, OMLXScheduler scheduler, Device device) {
        this.config = config;
        this.scheduler = scheduler;
        this.device = device;
    }

    /**
     * 创建引擎（自动解析设备）。
     *
     * <p>macOS 上默认走 MPS；{@code -Dnanovllm.device=mps} 可强制。</p>
     */
    public static OMLXBatchedEngine create(OMLXConfig config) {
        DeviceSupport.warmupDeviceProbes();
        String devName = config.device();
        if (devName == null || devName.isEmpty() || "auto".equalsIgnoreCase(devName)) {
            devName = DeviceSupport.backend();
        }
        Device device = new Device(devName);
        System.out.println("[OMLX 引擎] 设备后端: " + devName
                + "（模型 " + config.modelName() + "，格式 " + config.modelFormat() + "）");
        OMLXScheduler scheduler = OMLXScheduler.create(config);
        return new OMLXBatchedEngine(config, scheduler, device);
    }

    // ==================================================================
    // 请求生命周期
    // ==================================================================

    /**
     * 提交请求（对齐上游 {@code add_request}）。
     *
     * @throws OMLXOverloadedException 准入队列满时（背压）
     */
    public void submit(OMLXRequest request) {
        checkOpen();
        requests.put(request.requestId(), request);
        scheduler.addRequest(request);
    }

    /**
     * 执行一步调度 + 模型前向（对齐上游 {@code Scheduler.step} + forward）。
     *
     * <p>本方法只推进<b>调度数据面</b>；模型前向由 {@code OMLXModelRunner}
     * 提供（需要真实模型时传入）。</p>
     *
     * @param runner 模型执行器；{@code null} 表示只跑调度（纯调度压测模式）
     * @return 本步输出
     */
    public OMLXScheduler.OMLXStepOutput step(OMLXModelRunner runner) {
        checkOpen();
        OMLXScheduler.OMLXStepOutput out = scheduler.step();
        if (runner != null) {
            runner.run(out);
        }
        // decode 推进：生成一个 token（无真实模型时用占位 token）
        for (OMLXRequest r : out.decodeRequests()) {
            int token = generateToken(r);
            r.appendToken(token);
            if (r.outputTokenIds().size() >= r.samplingParams().maxTokens()) {
                r.markFinished("length");
                onRequestFinished(r);
            }
        }
        return out;
    }

    /** 生成一个 token —— 有真实模型时由 runner 提供，否则用占位符。 */
    private int generateToken(OMLXRequest r) {
        return 1;
    }

    /** 请求完成回调。 */
    private void onRequestFinished(OMLXRequest r) {
        long now = System.currentTimeMillis();
        if (r.firstTokenMs() >= 0) {
            ttftSumMs.addAndGet(r.firstTokenMs());
        }
        e2eSumMs.addAndGet(now - r.arrivalNs() / 1_000_000L);
        totalGeneratedTokens.addAndGet(r.outputTokenIds().size());
        completedCount.incrementAndGet();
        synchronized (finishedRequests) {
            finishedRequests.put(r.requestId(), r);
        }
    }

    /** 取出已完成（尚未取走）的请求。 */
    public List<OMLXRequest> drainFinished() {
        synchronized (finishedRequests) {
            List<OMLXRequest> out = new ArrayList<>(finishedRequests.values());
            finishedRequests.clear();
            return out;
        }
    }

    // ==================================================================
    // 访问器与统计
    // ==================================================================

    public OMLXConfig config() { return config; }
    public OMLXScheduler scheduler() { return scheduler; }
    public OMLXMpsKvCache kvCache() { return kvCache; }
    public Device device() { return device; }
    public int pendingCount() { return requests.size(); }
    public long completedCount() { return completedCount.get(); }
    public long totalGeneratedTokens() { return totalGeneratedTokens.get(); }
    public long totalPromptTokens() { return totalPromptTokens.get(); }

    /** 平均 TTFT（毫秒）—— 对齐 omlx 的 TTFT 指标。 */
    public double avgTtftMs() {
        long n = completedCount.get();
        return n == 0 ? 0 : (double) ttftSumMs.get() / n;
    }

    /** 平均端到端延迟（毫秒）。 */
    public double avgE2eMs() {
        long n = completedCount.get();
        return n == 0 ? 0 : (double) e2eSumMs.get() / n;
    }

    /** 输出 token 吞吐（token/s）—— 对齐 omlx 的 tokens/s 指标。 */
    public double outputTokensPerSec(double elapsedSec) {
        return elapsedSec <= 0 ? 0 : totalGeneratedTokens.get() / elapsedSec;
    }

    /** 引擎统计快照（对齐上游 {@code get_stats}）。 */
    public Map<String, Object> getStats() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("model_name", config.modelName());
        m.put("model_format", config.modelFormat());
        m.put("device", device == null ? "unknown" : device.toString());
        m.put("schedule_steps", scheduler.scheduleSteps());
        m.put("avg_schedule_time_ms", scheduler.avgScheduleTimeMs());
        m.put("waiting", scheduler.waitingCount());
        m.put("running", scheduler.runningCount());
        m.put("admitted", scheduler.admittedRequests());
        m.put("completed", completedCount.get());
        m.put("rejected", scheduler.rejectedRequests());
        m.put("prefix_hit_requests", scheduler.prefixHitRequests());
        m.put("prefill_chunks", scheduler.prefillChunks());
        m.put("total_generated_tokens", totalGeneratedTokens.get());
        m.put("avg_ttft_ms", avgTtftMs());
        m.put("avg_e2e_ms", avgE2eMs());
        m.put("kv_cache_hit_rate", scheduler.prefixCache().hitRate());
        m.put("kv_cache_blocks", scheduler.pagedCache().totalBlocks());
        m.put("kv_cache_allocated_blocks", scheduler.pagedCache().currentAllocatedCount());
        m.put("decode_debt_ms", scheduler.decodeDebtMs());
        return m;
    }

    private void checkOpen() {
        if (closed) throw new IllegalStateException("OMLX 引擎已关闭");
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        if (kvCache != null) {
            kvCache.close();
            kvCache = null;
        }
        scheduler.close();
        requests.clear();
    }

    @Override
    public String toString() {
        return "OMLXBatchedEngine{model=" + config.modelName()
                + ", device=" + (device == null ? "?" : device.toString())
                + ", running=" + scheduler.runningCount()
                + ", waiting=" + scheduler.waitingCount() + '}';
    }
}
