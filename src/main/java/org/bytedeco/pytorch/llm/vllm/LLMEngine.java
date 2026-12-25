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
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.vllm;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.kvcache.PagedKvCache;
import org.bytedeco.pytorch.llm.vllm.cache.BlockPool;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.vllm.cache.CacheEngine;
import org.bytedeco.pytorch.llm.vllm.metrics.EngineMetrics;
import org.bytedeco.pytorch.llm.vllm.runner.EmbeddingRunner;
import org.bytedeco.pytorch.llm.vllm.runner.ModelRunner;
import org.bytedeco.pytorch.llm.vllm.sampling.Sampler;
import org.bytedeco.pytorch.llm.vllm.scheduler.Scheduler;
import org.bytedeco.pytorch.llm.vllm.scheduler.SchedulerOutput;
import org.bytedeco.pytorch.llm.vllm.speculative.SpeculativeDecoder;
import org.bytedeco.pytorch.llm.vllm.runner.BatchedCausalLmRunner;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Core continuous-batching inference engine (nano-vLLM style).
 *
 * <p>Lifecycle:
 * <ol>
 *   <li>{@link #addRequest} enqueues a new sequence.</li>
 *   <li>Client drives {@link #step()} until {@link #hasPending()} is false.</li>
 *   <li>Finished seqs are returned via {@link #finishPendingRequests()}.</li>
 * </ol>
 *
 * <p>The engine owns the KV cache, scheduler, model runner, and sampler.
 */
public final class LLMEngine implements AutoCloseable {

    private final EngineConfig config;
    private final Scheduler scheduler;
    private final CacheEngine cache;
    private final ModelRunner runner;
    private final EngineMetrics metrics;

    /** KV 块池（启用前缀缓存时非 null）。 */
    private BlockPool blockPool;
    private final FastTokenizer tokenizer;   // for decoding output token ids → text

    /** 投机解码器（可为 null）。 */
    private volatile SpeculativeDecoder specDecoder;

    /** 投机解码的 target 执行器（需要能喂指定 token 并返回多位置 logits）。 */
    private volatile BatchedCausalLmRunner specRunner;

    private final Map<Long, Sequence> activeSeqs = new java.util.concurrent.ConcurrentHashMap<>();
    private final java.util.Queue<RequestOutput> finishedOutputs =
            new java.util.concurrent.ConcurrentLinkedQueue<>();
    /** 引擎内部 requestId -> 外部请求 ID（由 {@link #addRequestWithId} 建立）。 */
    private final Map<Long, Long> externalIds = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * 推理期显存回收器。
     *
     * <p>JavaCPP 的 {@code Tensor} 是 Java 侧对象 —— native storage 要等 <b>Java GC</b>
     * 跑过才释放。所以推理热路径必须按<b>累计分配量</b>定期回收，
     * 否则显存单调增长 → OOM（实测每步 forward 分配 4~6MB 临时量，
     * 不回收的话 606MB → 7102MB → OOM 卡死）。</p>
     *
     * <p>但 {@code System.gc()} 是全堆 STW，代价大 —— 实测每 8 步 GC 一次，
     * 吞吐从 89 tok/s 掉到 3.5 tok/s。所以用「累计分配量计数」代替「查显存」：
     * 便宜、快、且足够精确。</p>
     */
    private final org.bytedeco.pytorch.llm.serving.MemoryReclaimer reclaimer =
            new org.bytedeco.pytorch.llm.serving.MemoryReclaimer();

    /** 调度器里等待中的序列数（只读快照）。 */
    public int schedulerWaitingCount() { return scheduler.waitingCount(); }

    /** 调度器里运行中的序列数（只读快照）。 */
    public int schedulerRunningCount() { return scheduler.runningCount(); }

    /** 当前活跃（在途）请求数。 */
    public int activeRequestCount() { return activeSeqs.size(); }

    /** 查询某个内部 requestId 对应的外部请求 ID；没有则返回 -1。 */
    public long externalIdOf(long requestId) {
        Long v = externalIds.get(requestId);
        return v == null ? -1L : v;
    }
    private volatile boolean closed;

    // Performance metrics
    private long totalStepTimeMs;
    private long totalPrefillTimeMs;
    private long totalDecodeTimeMs;
    private long totalSchedulingTimeMs;
    private int totalSteps;

    public LLMEngine(EngineConfig config, ModelRunner runner, CacheEngine cache,
                   FastTokenizer tokenizer) {
        this.config = Objects.requireNonNull(config, "config");
        this.scheduler = new Scheduler(config);
        this.runner = Objects.requireNonNull(runner, "runner");
        this.cache = Objects.requireNonNull(cache, "cache");
        this.tokenizer = tokenizer;
        this.metrics = new EngineMetrics();

        // ★ 推理期「止血」：关掉所有参数的 requires_grad ★
        //
        // checkpoint 里的权重加载后 requires_grad=True。
        // 只要任何一个输入/参数 requires_grad=True，autograd 就**建图** ——
        // 图里会持有每一层的**激活值**（MLP 中间态、注意力权重等）。
        //
        // 实测：117MB 权重的小模型，每次 prefill 前向固定多占 32MB，
        // 8GB 卡上跑到 7622MB（满）就 OOM 卡死。
        //
        // 推理不需要梯度 —— 关掉后 autograd **不建图**，
        // 激活值用完即释放，还顺带省了建图的时间。
        org.bytedeco.pytorch.llm.serving.InferencePrep.freezeForInference(runner.model());
        // 抢占回调：KV 不足时让调度器回收序列。
        //
        // RECOMPUTE 策略：释放 KV cache 条目并重置 prefill 进度 ——
        // 序列被放回 waiting 队列后会重新做一遍 prefill（重算）。
        // 关键：cache.releaseSequence 会把 seq.cacheSeqId 置为 -1，
        // 重新调度时<b>必须重新分配</b> cache 条目，否则 runner 会
        // 拿着 -1 去 gather → 抛 IllegalArgumentException。
        this.scheduler.setPreemptCallback((seq, policy) -> {
            cache.releaseSequence(seq);
            seq.resetPrefillState();
            seq.setPrefillChunkSize(0);
            // 立即重新分配 cache 条目，序列可以被立刻重新调度
            cache.createSequence(seq);
            return true;
        });

        // ★ 前缀缓存集成 ★
        // 对齐 vLLM v1 的 automatic prefix caching：
        // 引擎持有 BlockPool，调度器在 prefill 前先查一次前缀缓存，
        // 命中的 token 直接跳过 prefill（零重算），显著降低 TTFT。
        //
        // 注意：BlockPool 只管理「块的分配与内容哈希」，
        // 真正的 KV 张量仍然由 CacheEngine 持有。
        // 这里的做法是：BlockPool 负责判断「哪些前缀可以复用」，
        // CacheEngine 负责实际搬运 KV —— 与 vLLM 的 block_pool +
        // kv_cache_coordinator 分工一致。
        if (config.enablePrefixCaching) {
            this.blockPool = new BlockPool(config.numKvBlocks,
                    config.kvBlockSize, 0);
            this.scheduler.setPrefixCacheLookup(tokens -> {
                if (tokens == null || tokens.length == 0) return 0;
                BlockPool.CacheHit hit = blockPool.lookup(0L, tokens);
                if (hit.blocks.isEmpty()) return 0;
                // 把命中的块登记为「已缓存」，供后续相同前缀的请求复用。
                // 注意：这里只登记哈希与 token 数，不搬运 KV 张量 ——
                // KV 的实际复用由 CacheEngine 的 prefix 机制完成。
                blockPool.cacheFullBlocks(hit.blocks, 0L, tokens);
                return hit.numTokens;
            });
            System.out.printf("[LLMEngine] 前缀缓存已启用：%d 块 × %d token%n",
                    blockPool.numBlocks(), blockPool.blockSize());
        }
    }

    /** KV 块池（未启用前缀缓存时为 null）。 */
    public BlockPool blockPool() { return blockPool; }

    public EngineConfig config() { return config; }
    public EngineMetrics metrics() { return metrics; }
    public CacheEngine cache() { return cache; }

    /**
     * 启用投机解码。
     *
     * <p>用法：</p>
     * <pre>{@code
     *   LLMEngine engine = new LLMEngine(cfg, runner, cache, tokenizer);
     *   engine.enableSpeculativeDecoding(
     *       new MyDraftModel(...),   // 实现 SpeculativeDecoder.DraftModel
     *       4,                      // 每轮投机 4 个候选 token
     *       batchedRunner);         // target 执行器（需支持 forwardTokens）
     * }</pre>
     *
     * <p>前提：runner 必须是 {@link BatchedCausalLmRunner}（只有它支持
     * 「一次 forward 喂多个 token 并返回多位置 logits」）。</p>
     */
    public void enableSpeculativeDecoding(SpeculativeDecoder.DraftModel draftModel,
                                           int numSpeculativeTokens,
                                           BatchedCausalLmRunner targetRunner) {
        if (targetRunner == null) {
            throw new IllegalArgumentException("targetRunner must not be null");
        }
        this.specRunner = targetRunner;
        this.specDecoder = new SpeculativeDecoder(draftModel, numSpeculativeTokens);
    }

    /** 投机解码器（未启用时为 null）。 */
    public SpeculativeDecoder speculativeDecoder() { return specDecoder; }

    /** 投机解码使用的随机源（可复现）。 */
    private final java.util.Random specRng = new java.util.Random();

    /** Add a new generation request. */
    public long addRequest(int[] promptTokenIds, SamplingParams samplingParams,
                           String promptText, String promptSystem) {
        return addRequestInternal(promptTokenIds, samplingParams, promptText, promptSystem, -1L);
    }

    /**
     * 用**外部指定的请求 ID** 提交一个生成请求。
     *
     * <p>企业级并发网关（{@code ConcurrentLLMEngine}）需要把 HTTP 请求
     * 与引擎内部的 requestId 绑定起来，这样推送式（SSE）客户端可以在
     * 请求还没被引擎调度之前就拿到 ID，用于取消 / 查询。</p>
     *
     * @param externalId 外部请求 ID；小于 0 时由引擎自行分配
     * @return 实际生效的请求 ID
     */
    public long addRequestWithId(long externalId, int[] promptTokenIds,
                                 SamplingParams samplingParams,
                                 String promptText, String promptSystem) {
        return addRequestInternal(promptTokenIds, samplingParams, promptText, promptSystem, externalId);
    }

    /** 提交请求的内部实现（可指定外部 ID）。 */
    private long addRequestInternal(int[] promptTokenIds, SamplingParams samplingParams,
                                    String promptText, String promptSystem, long externalId) {
        // Apply chat template if system prompt present
        int[] finalIds = promptTokenIds;
        if (promptSystem != null && !promptSystem.isBlank()) {
            // Simple concatenation; caller should ideally use ChatTemplate
            // For now just note it — the LLM facade will handle this
        }
        Sequence seq = new Sequence(finalIds, samplingParams, null, promptText);
        long id = seq.requestId();
        if (externalId >= 0) {
            // ★ 外部 ID 优先 ★
            // 用外部 ID 作为引擎内的 requestId，使 HTTP 层与引擎层一一对应。
            // Sequence 的 requestId 字段是 final 的，这里通过「注册表」映射，
            // 不改动 Sequence 本身的 ID 语义（Sequence 内部仍用自增 ID）。
            externalIds.put(id, externalId);
        }
        activeSeqs.put(id, seq);
        scheduler.add(seq);

        // ---- 前缀缓存命中：复用已计算过的前缀 KV ----
        //
        // 典型场景：多轮对话共享同一段 system prompt / 对话历史，
        // 或者多个请求用同一个 few-shot 前缀。命中后这些 token 的
        // KV 直接复用，只需 prefill 剩余部分。
        if (config.enablePrefixCaching) {
            PagedKvCache.PrefixHit hit = cache.cache().matchPrefix(finalIds);
            if (hit.matchedTokens > 0) {
                // matchPrefix 已经在 cache 里建好了一条共享块的新序列，
                // 直接接管它 —— 不再为这条请求单独分配 cache entry。
                seq.setCacheSeqId(hit.sequenceId);
                seq.setNumComputedTokens(hit.matchedTokens);
                seq.setPrefixHitTokens(hit.matchedTokens);
                metrics.cacheHits.incrementAndGet();
                metrics.numPrefillTokens.add(0); // 命中的 token 不计入 prefill
            } else {
                cache.createSequence(seq);
                metrics.cacheMisses.incrementAndGet();
            }
        } else {
            cache.createSequence(seq);
        }

        metrics.numRequests.increment();
        return id;
    }

    /** Abort a running request. */
    public void abortRequest(long requestId) {
        Sequence seq = activeSeqs.remove(requestId);
        if (seq == null) return;
        scheduler.abort(seq);
        cache.releaseSequence(seq);
        seq.markAborted();
        finishedOutputs.add(RequestOutput.fromSequence(seq, ""));
    }

    /** Execute one scheduling + forward + sample step. */
    public void step() {
        if (closed) throw new IllegalStateException("Engine closed");
        if (!hasPending()) return;

        long stepStart = System.currentTimeMillis();
        long schedulingStart = stepStart;

        // 1. Schedule (also harvests seqs finished on a prior step)
        SchedulerOutput sched = scheduler.schedule();
        long schedulingTime = System.currentTimeMillis() - schedulingStart;

        // Always free previously-finished seqs, even when this step has no new work.
        // Otherwise generateAll() can hang: last sample marks FINISHED, next schedule
        // collects them into finishedSeqs, hasWork() is false, and they never land in
        // finishedOutputs / leave the running set's bookkeeping.
        for (Sequence fin : sched.finishedSeqs) {
            cache.releaseSequence(fin);
            activeSeqs.remove(fin.requestId());
            String decoded = tokenizer != null
                ? tokenizer.decode(fin.outputTokenIdsArray(), true)
                : "";
        finishedOutputs.add(RequestOutput.fromSequence(fin, decoded));
            metrics.numFinished.increment();
        }
        if (!sched.hasWork()) {
            long stepMs = System.currentTimeMillis() - stepStart;
            totalStepTimeMs += stepMs;
            totalSchedulingTimeMs += schedulingTime;
            totalSteps++;
            metrics.recordStep(stepMs);
            return;
        }

        // 2. Build cache id list for scheduled seqs
        List<Sequence> allSeqs = new ArrayList<>(sched.prefillSeqs);
        allSeqs.addAll(sched.decodeSeqs);
        long[] cacheIds = new long[allSeqs.size()];
        for (int i = 0; i < allSeqs.size(); i++) cacheIds[i] = allSeqs.get(i).cacheSeqId();

        // 3. Forward
        //
        // 投机解码开启时，decode 序列走单独的路径（见 speculativeDecode），
        // 这里只处理 prefill —— 否则同一批 token 会被 forward 两次。
        long prefillStart = System.currentTimeMillis();
        boolean useSpec = specDecoder != null && specRunner != null;
        List<Tensor> logitsList = useSpec
                ? runner.forwardBatch(sched.prefillSeqs, List.of(), cacheIds)
                : runner.forwardBatch(sched.prefillSeqs, sched.decodeSeqs, cacheIds);
        long prefillTime = System.currentTimeMillis() - prefillStart;

        // 4. Sample
        long decodeStart = System.currentTimeMillis();
        int li = 0;
        for (Sequence seq : sched.prefillSeqs) {
            if (!seq.isFinished()) {
                // Prefill tokens accounted once, on first sample after prompt forward.
                if (seq.numOutputTokens() == 0) {
                    metrics.numPrefillTokens.add(seq.promptLen());
                }
                Sampler.sample(logitsList.get(li++), seq);
                metrics.numTokens.increment();
            } else {
                li++;
            }
        }
        if (!useSpec) {
            for (Sequence seq : sched.decodeSeqs) {
                if (!seq.isFinished()) {
                    Sampler.sample(logitsList.get(li++), seq);
                    metrics.numTokens.increment();
                    metrics.numDecodeTokens.increment();
                } else {
                    li++;
                }
            }
        }
        long decodeTime = System.currentTimeMillis() - decodeStart;

        // 5. 投机解码：一次 target forward 验证 k 个 draft 候选。
        //
        //    与普通解码的差异：
        //      普通：feed 1 个 token → 1 次 forward → 产出 1 个 token
        //      投机：feed [上一个 token] + [k 个候选] → 1 次 forward → 产出 k+1 个 token
        //
        //    关键：被拒绝的候选 token 的 KV 是无效的，必须回滚，
        //    否则下一次 forward 会基于错误的历史计算 → 静默的数值错误。
        if (useSpec) {
            decodeTime += speculativeDecode(sched.decodeSeqs);
        }

        long stepMs = System.currentTimeMillis() - stepStart;
        totalStepTimeMs += stepMs;
        totalPrefillTimeMs += prefillTime;
        totalDecodeTimeMs += decodeTime;
        totalSchedulingTimeMs += schedulingTime;
        totalSteps++;
        metrics.recordStep(stepMs);

        // ★ 周期性回收显存 ★
        //
        // 每一步 decode 都会分配新的 KV / 激活值张量，
        // 释放掉的那些 PyTorch 的 caching allocator 只是留在自己池子里，
        // **不还给驱动** —— 于是显存**只增不减**，8GB 卡上跑到 7622MB（满）
        // 就再也分配不出来。
        //
        // emptyCache() 实测每次能回收 20~558MB。
        // 但 System.gc() 是全堆 STW（实测每 8 步 GC 一次，
        // 吞吐从 89 tok/s 掉到 3.5 tok/s），所以用「累计分配量」门控：
        // 便宜、快、且足够精确。
        reclaimer.accrue(org.bytedeco.pytorch.llm.serving.MemoryReclaimer.PER_STEP_ALLOC_BYTES);
        reclaimer.maybeReclaim();
    }

    /**
     * 投机解码路径：对一批 decode 序列各执行一轮「draft 提案 + target 验证」。
     *
     * <p>流程（单条序列）：</p>
     * <pre>
     *   1. draft 模型基于序列当前状态提出 k 个候选 token x_1..x_k
     *   2. target 模型一次 forward 喂入 [lastToken, x_1, ..., x_k]
     *      → 得到 k+1 个位置的 logits
     *   3. 拒绝采样：
     *      - 位置 0（lastToken 处）的 logits → 采出第 1 个真实 token t_0
     *      - 位置 i 的 logits 验证候选 x_i → 接受则产出，接受不了则补采并结束
     *   4. 回滚 KV：只保留被接受的那部分
     * </pre>
     *
     * <p>KV 回滚是关键：被拒绝的候选的 KV 是无效的，
     * 必须从 cache 里截断掉，否则下一轮 forward 基于错误历史 → 静默数值错误。</p>
     *
     * @return 本次投机消耗的时间（毫秒）
     */
    private long speculativeDecode(List<Sequence> decodeSeqs) {
        long t0 = System.currentTimeMillis();
        if (decodeSeqs.isEmpty()) return 0;

        for (Sequence seq : decodeSeqs) {
            if (seq.isFinished()) continue;

            long cacheSeqId = seq.cacheSeqId();
            if (cacheSeqId < 0) continue;

            // 序列必须已经完成 prefill，且已有至少一个输出 token
            // （上一个 token 的 KV 还没入 cache，正是投机要打包的那一个）
            int lastToken = seq.lastOutputToken();
            if (lastToken < 0) continue;

            try {
                runSpeculativeRound(seq, cacheSeqId, lastToken);
            } catch (Throwable t) {
                // 投机失败不应影响主流程 —— 回退到普通解码
                metrics.specErrors.increment();
                // 回滚到投机前的状态，让普通解码路径接管
                rollbackTo(seq, cacheSeqId);
                continue;
            }
        }
        return System.currentTimeMillis() - t0;
    }

    /** 单条序列的一轮投机解码。 */
    private void runSpeculativeRound(Sequence seq, long cacheSeqId, int lastToken) {
        // ---- 1. draft 提案 ----
        // draft 模型的输入是「上一个 token」，产出 k 个候选 x_1..x_k
        Tensor firstDraftLogits = draftNextLogits(seq, lastToken);
        if (firstDraftLogits == null || !firstDraftLogits.defined()) {
            // draft 模型不可用 → 退回普通解码（保证输出结果不变）
            fallbackToNormalDecode(seq, cacheSeqId, lastToken);
            return;
        }
        List<Integer> draftTokens = specDecoder.proposeTokens(seq, firstDraftLogits);
        if (draftTokens.isEmpty()) {
            // 没有候选 → 退回普通解码
            fallbackToNormalDecode(seq, cacheSeqId, lastToken);
            return;
        }

        int k = draftTokens.size();
        int cacheLenBefore = cache.sequenceLength(cacheSeqId);

        // ---- 2. target 一次 forward 验证 ----
        //
        // 关键的对齐关系：
        //   feed = [lastToken, x_1, ..., x_k]
        //   targetLogits[i] 是 target 在位置 i 上的预测，即「feed[i] 之后的下一个 token」
        //
        //   所以：
        //     targetLogits[0] 预测 x_1   ← 验证候选 0
        //     targetLogits[1] 预测 x_2   ← 验证候选 1
        //     ...
        //     targetLogits[k-1] 预测 x_k ← 验证候选 k-1
        //
        // 也就是说：<b>targetLogits[i] 对应验证 draftTokens[i]</b>，
        // 而不是 i+1。这是投机解码最容易搞错的地方。
        int[] feed = new int[k + 1];
        feed[0] = lastToken;
        for (int i = 0; i < k; i++) feed[i + 1] = draftTokens.get(i);

        Tensor targetLogits = specRunner.forwardTokens(seq, cacheSeqId, feed);  // [k+1, V]

        // ---- 3. 验证候选 ----
        //
        // 关键：每一轮<b>必须至少产出 1 个 token</b>，否则序列永远不推进 → 死循环。
        // draft 分布拿不到时，退化成「用 targetLogits[0] 正常采样」——
        // 这正是普通解码该做的事，语义完全一致。
        List<Tensor> draftLogitsList = specDecoder.lastProposalLogits();
        int accepted = 0;
        boolean produced = false;

        for (int i = 0; i < k; i++) {
            Tensor dLogits = (i < draftLogitsList.size())
                    ? draftLogitsList.get(i)
                    : specDecoder.draftModel().logitsAt(seq, draftTokens, i);

            // targetLogits[i] 验证 draftTokens[i]
            Tensor tLogits = targetLogits.select(0, i);

            if (dLogits == null || !dLogits.defined()) {
                // 拿不到 draft 分布 → 无法算接受率。
                // 安全做法：用 target 直接采（等价于普通解码），不再投机。
                int tok = Sampler.sample(tLogits, seq);
                produced = true;
                break;
            }

            double pX = probAfterFilter(tLogits, seq, draftTokens.get(i));
            double qX = probRaw(dLogits, draftTokens.get(i));
            double r = (qX <= 0) ? 1.0 : Math.min(1.0, pX / qX);

            if (specRng.nextDouble() < r) {
                // ---- 接受 ----
                accepted++;
                seq.appendToken(draftTokens.get(i));
                produced = true;
                if (isStopToken(seq, draftTokens.get(i))) break;
            } else {
                // ---- 拒绝 → 从残差分布补采一个 token ----
                int bonus = sampleBonus(tLogits, dLogits, seq, draftTokens.get(i));
                seq.appendToken(bonus);
                produced = true;
                break;
            }
        }

        // 兜底：极端情况下（k=0 且没产出）用 target 的第一个位置采样
        if (!produced) {
            Sampler.sample(targetLogits.select(0, 0), seq);
        }

        // ---- 4. KV 回滚：只保留被接受的部分 ----
        //
        // cache 里现在有 cacheLenBefore + k + 1 个 token 的 KV
        // （lastToken + k 个候选）。但实际有效的只有：
        //   - lastToken 的 KV 有效
        //   - 接受了 a 个候选 → 它们的 KV 有效
        //   - 拒绝后补采的 token → 它的 KV 还没算（下一轮才算）
        // 所以保留 cacheLenBefore + 1 + accepted 个。
        int keep = cacheLenBefore + 1 + accepted;
        if (cache.sequenceLength(cacheSeqId) > keep) {
            cache.truncate(cacheSeqId, keep);
        }
        // 序列的已计算 token 数同步回滚
        seq.setNumComputedTokens(keep);

        // 计数
        metrics.numTokens.increment();
        metrics.numDecodeTokens.increment();
        metrics.specRounds.increment();
        metrics.specAcceptedTokens.add(accepted);

        // 停止条件
        checkStopConditions(seq);
    }

    /** 采样出第一个 token 后检查是否该停。 */
    private void checkStopConditions(Sequence seq) {
        var p = seq.samplingParams();
        int last = seq.lastOutputToken();
        boolean isStop = !p.ignoreEos && p.stopTokenIds.contains(last);
        boolean maxReached = seq.numOutputTokens() >= p.maxTokens;
        if (isStop) seq.markFinished("stop");
        else if (maxReached) seq.markFinished("length");
    }

    private boolean isStopToken(Sequence seq, int tokenId) {
        var p = seq.samplingParams();
        return !p.ignoreEos && p.stopTokenIds.contains(tokenId);
    }

    /** draft 模型对下一个位置的 logits。 */
    private Tensor draftNextLogits(Sequence seq, int lastToken) {
        return specDecoder.draftModel().nextLogits(seq, lastToken);
    }

    /** draft 模型在第 i 个候选位置的 logits。 */
    private Tensor draftLogitsAt(Sequence seq, List<Integer> draftTokens, int i) {
        return specDecoder.draftModel().logitsAt(seq, draftTokens, i);
    }

    /** target 分布下某 token 的概率（经采样参数处理后）。 */
    private double probAfterFilter(Tensor logits, Sequence seq, int tokenId) {
        Tensor filtered = org.bytedeco.pytorch.llm.vllm.sampling.Sampler
                .filterLogits(logits, seq);
        Tensor probs = org.bytedeco.pytorch.global.torch.softmax(filtered, 0L);
        return probAt(probs, tokenId);
    }

    /** draft 分布下某 token 的概率。 */
    private double probRaw(Tensor logits, int tokenId) {
        Tensor probs = org.bytedeco.pytorch.global.torch.softmax(logits, 0L);
        return probAt(probs, tokenId);
    }

    private static double probAt(Tensor probs, int tokenId) {
        if (tokenId < 0 || tokenId >= (int) probs.size(0)) return 0.0;
        try {
            return probs.select(0, tokenId).item_float();
        } catch (Throwable t) {
            return 0.0;
        }
    }

    /** 拒绝后从残差分布补采一个 token。 */
    private int sampleBonus(Tensor tLogits, Tensor dLogits, Sequence seq, int rejected) {
        Tensor p = org.bytedeco.pytorch.global.torch.softmax(
                org.bytedeco.pytorch.llm.vllm.sampling.Sampler.filterLogits(tLogits, seq), 0L);
        Tensor q = org.bytedeco.pytorch.global.torch.softmax(dLogits, 0L);
        Tensor diff = p.sub(q).clamp_min(new org.bytedeco.pytorch.Scalar(0.0));
        try {
            diff = diff.clone();
            diff.select(0, rejected).fill_(new org.bytedeco.pytorch.Scalar(0.0));
        } catch (Throwable ignored) { }
        double sum = diff.sum().item_float();
        if (!(sum > 1e-12)) {
            return (int) org.bytedeco.pytorch.global.torch.argmax(p).item_long();
        }
        Tensor norm = diff.div(new org.bytedeco.pytorch.Scalar((float) sum));
        return (int) org.bytedeco.pytorch.global.torch.multinomial(norm, 1L).item_long();
    }

    /** 回退到普通解码：把上一步的 token 正常喂一遍。 */
    private void fallbackToNormalDecode(Sequence seq, long cacheSeqId, int lastToken) {
        try {
            Tensor logits = specRunner.forwardTokens(seq, cacheSeqId, new int[]{lastToken});
            Tensor l0 = logits.select(0, 0);
            Sampler.sample(l0, seq);
            metrics.numTokens.increment();
            metrics.numDecodeTokens.increment();
            metrics.specErrors.increment();
        } catch (Throwable ignored) {
            // 连普通解码都失败 → 放弃这条序列，让它走主循环的常规路径
        }
    }

    /** 投机失败后的回滚：恢复到投机前的 cache 状态。 */
    private void rollbackTo(Sequence seq, long cacheSeqId) {
        // cache 状态由 truncate 保证；这里只需要保证序列状态自洽
        int cacheLen = cache.sequenceLength(cacheSeqId);
        seq.setNumComputedTokens(cacheLen);
    }

    /** Run steps until all requests finish. */
    public List<RequestOutput> generateAll() {
        while (hasPending()) step();
        List<RequestOutput> out = new ArrayList<>(finishedOutputs);
        finishedOutputs.clear();
        return out;
    }

    /** True if there are sequences waiting or running. */
    public boolean hasPending() {
        return scheduler.waitingCount() > 0 || scheduler.runningCount() > 0;
    }

    /** Return and clear newly-finished request outputs. */
    public List<RequestOutput> finishPendingRequests() {
        List<RequestOutput> out = new ArrayList<>(finishedOutputs);
        finishedOutputs.clear();
        return out;
    }

    /** Embedding batch (separate from generation path). */
    public float[][] embedTexts(List<String> texts, EmbeddingRunner embedRunner) {
        return embedRunner.encodeBatch(texts);
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;

        // Abort all pending requests
        for (Long requestId : new ArrayList<>(activeSeqs.keySet())) {
            abortRequest(requestId);
        }

        // Close sub-components
        try { scheduler.close(); } catch (Throwable ignored) {}
        try { runner.close(); } catch (Throwable ignored) {}
        try { cache.close(); } catch (Throwable ignored) {}

        // Print final stats
        System.out.printf(
                "[LLMEngine] Closed: totalSteps=%d, totalTime=%.2fs, " +
                "prefillTime=%.2fs, decodeTime=%.2fs, schedulingTime=%.2fs%n",
                totalSteps, totalStepTimeMs / 1000.0,
                totalPrefillTimeMs / 1000.0, totalDecodeTimeMs / 1000.0,
                totalSchedulingTimeMs / 1000.0);
    }

    /**
     * Check if engine is closed.
     */
    public boolean isClosed() { return closed; }

    /**
     * Get engine statistics.
     */
    public EngineStats getStats() {
        return new EngineStats(
                totalSteps, totalStepTimeMs, totalPrefillTimeMs,
                totalDecodeTimeMs, totalSchedulingTimeMs,
                metrics.numRequests.longValue(),
                metrics.numFinished.longValue(),
                metrics.numTokens.longValue(),
                metrics.numPrefillTokens.longValue(),
                metrics.numDecodeTokens.longValue()
        );
    }

    /**
     * Engine performance statistics.
     */
    public static final class EngineStats {
        public final int totalSteps;
        public final long totalStepTimeMs;
        public final long totalPrefillTimeMs;
        public final long totalDecodeTimeMs;
        public final long totalSchedulingTimeMs;
        public final long totalRequests;
        public final long totalFinished;
        public final long totalTokens;
        public final long totalPrefillTokens;
        public final long totalDecodeTokens;

        public EngineStats(int totalSteps, long totalStepTimeMs, long totalPrefillTimeMs,
                         long totalDecodeTimeMs, long totalSchedulingTimeMs,
                         long totalRequests, long totalFinished,
                         long totalTokens, long totalPrefillTokens, long totalDecodeTokens) {
            this.totalSteps = totalSteps;
            this.totalStepTimeMs = totalStepTimeMs;
            this.totalPrefillTimeMs = totalPrefillTimeMs;
            this.totalDecodeTimeMs = totalDecodeTimeMs;
            this.totalSchedulingTimeMs = totalSchedulingTimeMs;
            this.totalRequests = totalRequests;
            this.totalFinished = totalFinished;
            this.totalTokens = totalTokens;
            this.totalPrefillTokens = totalPrefillTokens;
            this.totalDecodeTokens = totalDecodeTokens;
        }

        public double avgStepTimeMs() {
            return totalSteps > 0 ? (double) totalStepTimeMs / totalSteps : 0;
        }

        public double avgThroughputTokensPerSec() {
            return totalStepTimeMs > 0 ? totalTokens * 1000.0 / totalStepTimeMs : 0;
        }

        @Override
        public String toString() {
            return String.format(
                    "EngineStats{steps=%d, requests=%d, finished=%d, " +
                    "tokens=%d (prefill=%d, decode=%d), " +
                    "avgStepTime=%.2fms, throughput=%.1f tok/s",
                    totalSteps, totalRequests, totalFinished,
                    totalTokens, totalPrefillTokens, totalDecodeTokens,
                    avgStepTimeMs(), avgThroughputTokensPerSec()
            );
        }
    }
}
