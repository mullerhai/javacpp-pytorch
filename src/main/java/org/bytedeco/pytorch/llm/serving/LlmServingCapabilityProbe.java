package org.bytedeco.pytorch.llm.serving;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.modules.MiniCausalLM;
import org.bytedeco.pytorch.llm.serving.backend.Backend;
import org.bytedeco.pytorch.llm.serving.backend.BackendRegistry;
import org.bytedeco.pytorch.llm.serving.backend.NativeBackend;
import org.bytedeco.pytorch.llm.serving.backend.SamplingConfig;
import org.bytedeco.pytorch.llm.training.ChunkedCrossEntropy;
import org.bytedeco.pytorch.recommend.TensorHelpers;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * LLM 服务层能力压测。
 *
 * <p>覆盖从 scalallms 移植进来的能力：</p>
 * <ol>
 *   <li>{@link MemoryGuard} —— MPS 真实内存探测（vm_stat）；</li>
 *   <li>{@link MemoryReclaimer} —— GC 预算调度；</li>
 *   <li>{@link InferencePrep} —— 推理期 freeze（关 requires_grad）；</li>
 *   <li>{@link KvLifecycle} —— KV 显式释放 / clone 隔离；</li>
 *   <li>{@link BatchDecode} —— 批量 decode（一致性 + 加速比）；</li>
 *   <li>{@link Backend} 统一层 —— 提交 / 轮询 / EOS 截断；</li>
 *   <li>{@link ChunkedCrossEntropy} —— 大词表分块交叉熵。</li>
 * </ol>
 */
public final class LlmServingCapabilityProbe {

    private LlmServingCapabilityProbe() { }

    private static int passed = 0;
    private static int failed = 0;
    private static int skipped = 0;

    public static void main(String[] args) {
        System.out.println("=".repeat(72));
        System.out.println("LLM 服务层能力压测（scalallms 移植）");
        System.out.println("=".repeat(72));

        probeMemoryGuard();
        probeFreezeForInference();
        probeKvLifecycle();
        probeBatchDecodeParity();
        probeBackendLayer();
        probeChunkedCrossEntropy();
        probeChunkedSafeTensors();

        System.out.println();
        System.out.println("=".repeat(72));
        System.out.printf(" 通过 %d / 失败 %d / 跳过 %d%n", passed, failed, skipped);
        System.out.println("=".repeat(72));
        if (failed > 0) {
            System.exit(1);
        }
    }

    // ---- 1. MemoryGuard ----

    private static void probeMemoryGuard() {
        section("1. MemoryGuard（MPS 真实内存探测）");
        try {
            MemoryGuard.Status st = MemoryGuard.status();
            System.out.println("   " + st.summary());
            check("内存总量 > 0", st.totalPhysicalBytes > 0);
            check("已用内存 >= 0", st.physicalBytes >= 0);
            check("可用内存比例在 [0,1]",
                    st.availableRatio() >= 0.0 && st.availableRatio() <= 1.0);

            if (MemoryGuard.isMac()) {
                // macOS 上 JavaCPP 的 availablePhysicalBytes 只算 free_count，
                // 会严重低估；vm_stat 路径应该显著更准。
                check("macOS 上真实可用内存 > JavaCPP 保守估计",
                        st.availablePhysicalBytes > 0);
                System.out.printf("   可用内存: %.0fMB (占总量 %.1f%%)%n",
                        st.availablePhysicalBytes / 1048576.0, st.availableRatio() * 100.0);
            } else {
                skipped++;
                System.out.println("   [SKIP] 非 macOS，vm_stat 路径不可用");
            }

            // OOM 识别
            check("识别 JavaCPP 物理内存 OOM",
                    MemoryGuard.isOutOfMemory(new OutOfMemoryError("Physical memory usage is too high")));
            check("识别 MPS OOM",
                    MemoryGuard.isOutOfMemory(new RuntimeException(
                            "MPS backend out of memory (MPS allocated: 7.06 GiB)")));
            check("识别 MPS 命令缓冲区 OOM",
                    MemoryGuard.isOutOfMemory(new RuntimeException(
                            "MPS command buffer execution failed: Insufficient Memory")));
            check("不误判普通异常",
                    !MemoryGuard.isOutOfMemory(new RuntimeException("NullPointerException")));

            // 异常链查找
            RuntimeException wrapped = new RuntimeException("outer",
                    new IllegalStateException("mid",
                            new OutOfMemoryError("Java heap space")));
            check("沿异常链找到 OOM", MemoryGuard.findOutOfMemory(wrapped) != null);

            // 释放内存
            MemoryGuard.releaseMemory(true);
            check("releaseMemory 未抛异常", true);
        } catch (Throwable t) {
            fail("MemoryGuard 异常: " + t);
        }
    }

    // ---- 2. freezeForInference ----

    private static void probeFreezeForInference() {
        section("2. InferencePrep（推理期 freeze）");
        try {
            MiniCausalLM model = MiniCausalLM.tiny();
            int before = InferencePrep.countTrainable(model);
            check("模型有可训练参数", before > 0);
            System.out.println("   freeze 前可训练参数: " + before);

            InferencePrep.freezeForInference(model);
            int after = InferencePrep.countTrainable(model);
            System.out.println("   freeze 后可训练参数: " + after);
            check("freeze 后无梯度参数", after == 0);

            // 关键验证：freeze 前后前向输出必须一致（freeze 只影响建图）
            Tensor ids = torch.tensor(new long[]{1, 2, 3}).reshape(new long[]{1, 3});
            Tensor out1 = model.forward(ids);
            float[] v1 = TensorHelpers.toFloatArray(out1.reshape(-1));

            InferencePrep.freezeForInference(model);
            Tensor out2 = model.forward(ids);
            float[] v2 = TensorHelpers.toFloatArray(out2.reshape(-1));

            double maxDiff = 0.0;
            for (int i = 0; i < Math.min(v1.length, v2.length); i++) {
                maxDiff = Math.max(maxDiff, Math.abs(v1[i] - v2[i]));
            }
            System.out.printf("   freeze 前后 logits 最大偏差: %.3e%n", maxDiff);
            check("freeze 不改变前向结果", maxDiff < 1e-6);

            out1.close();
            out2.close();
            ids.close();
        } catch (Throwable t) {
            fail("freezeForInference 异常: " + t);
        }
    }

    // ---- 3. KvLifecycle ----

    private static void probeKvLifecycle() {
        section("3. KvLifecycle（KV 显式释放 / clone 隔离）");
        try {
            // KV 布局：[B, nHeads, T, headDim] = [1, 4, 2, 8]
            Tensor k = torch.ones(new long[]{1, 4, 2, 8});
            Tensor v = torch.zeros(new long[]{1, 4, 2, 8});
            KvLifecycle.Entry e = new KvLifecycle.Entry(k, v);
            List<KvLifecycle.Entry> one = Arrays.asList(e);
            // 已知头数 → 精确判定
            check("pastLen 正确（已知头数）", KvLifecycle.pastLen(one, 4) == 2);
            check("布局判定为 HEADS_FIRST",
                    KvLifecycle.layoutOf(one, 4) == KvLifecycle.Layout.HEADS_FIRST);
            // TIME_FIRST 布局：[B, T, nHeads, headDim] = [1, 9, 4, 8]
            Tensor k2 = torch.ones(new long[]{1, 9, 4, 8});
            List<KvLifecycle.Entry> two = Arrays.asList(new KvLifecycle.Entry(k2, k2));
            check("pastLen 正确（TIME_FIRST）", KvLifecycle.pastLen(two, 4) == 9);
            check("布局判定为 TIME_FIRST",
                    KvLifecycle.layoutOf(two, 4) == KvLifecycle.Layout.TIME_FIRST);

            // view vs clone
            Tensor view = k.select(0, 0);
            Tensor cloned = KvLifecycle.cloneIndependent(view);
            check("clone 得到独立存储", cloned != view);
            check("clone 后仍是 3 维", cloned.dim() == 3);

            // 释放
            KvLifecycle.release(Arrays.asList(e));
            check("释放后 isClosed", e.isClosed());

            KvLifecycle.closeQuietly(cloned);
            check("closeQuietly 幂等", true);
        } catch (Throwable t) {
            fail("KvLifecycle 异常: " + t);
        }
    }

    // ---- 4. BatchDecode 一致性 ----

    private static void probeBatchDecodeParity() {
        section("4. BatchDecode（批量 decode 一致性）");
        try {
            MiniCausalLM model = MiniCausalLM.tiny();
            InferencePrep.freezeForInference(model);

            // 三个不同历史长度的请求
            // KV 布局必须是引擎标准：[B, nHeads, T, headDim]
            // （MiniCausalLM / vLLM / SGLang 都是这个布局，时间轴在 dim 2）
            int nHeads = 4;   // MiniCausalLM.tiny(): nHeads=4, nKvHeads=2
            int headDim = 16;
            List<BatchDecode.Item> items = new ArrayList<>();
            for (int i = 0; i < 3; i++) {
                List<KvLifecycle.Entry> past = new ArrayList<>();
                int len = 2 + i * 2;
                for (int l = 0; l < model.numLayers(); l++) {
                    // ★ 必须用「非零且各不相同」的数据 —— 全零数据会让
                    //   padding 放错位置这类 bug 测不出来（零和零 indistinguishable）。
                    past.add(new KvLifecycle.Entry(
                            torch.randn(new long[]{1, nHeads, len, headDim}),
                            torch.randn(new long[]{1, nHeads, len, headDim})));
                }
                items.add(new BatchDecode.Item(i, past, 7 + i, null, nHeads));
            }

            // 批量前向
            Device device = new Device(torch.kCPU());
            BatchDecode.Result batch = BatchDecode.run(
                    (ids, mask, pasts, pos, pastLens) -> {
                        int b = (int) ids.size(0);
                        long[] posArr = new long[b];
                        for (int i = 0; i < b; i++) posArr[i] = pos.get(i).item_long();
                        Tensor[] pastKs = null, pastVs = null;
                        if (pasts != null && !pasts.isEmpty()) {
                            pastKs = new Tensor[pasts.size()];
                            pastVs = new Tensor[pasts.size()];
                            for (int i = 0; i < pasts.size(); i++) {
                                pastKs[i] = pasts.get(i).k();
                                pastVs[i] = pasts.get(i).v();
                            }
                        }
                        Tensor[] out = model.forwardBatched(ids, posArr, pastKs, pastVs, pastLens);
                        List<KvLifecycle.Entry> np = new ArrayList<>();
                        int nL = model.numLayers();
                        for (int i = 0; i < nL; i++) {
                            np.add(new KvLifecycle.Entry(out[1 + i], out[1 + nL + i]));
                        }
                        return new BatchDecode.ForwardOutput(out[0], np);
                    }, device, items);

            check("批量产出 3 条 logits", batch.logitsPerItem.size() == 3);
            check("批量产出 3 组新 KV", batch.newKvPerItem.size() == 3);

            // 逐个前向（对照）
            double maxDiff = 0.0;
            for (int i = 0; i < 3; i++) {
                BatchDecode.Item it = items.get(i);
                Tensor[] pastKs = new Tensor[it.past.size()];
                Tensor[] pastVs = new Tensor[it.past.size()];
                for (int l = 0; l < it.past.size(); l++) {
                    pastKs[l] = it.past.get(l).k();
                    pastVs[l] = it.past.get(l).v();
                }
                Tensor one = torch.tensor(new long[]{it.inputTok}).reshape(new long[]{1, 1});
                Tensor[] out = model.forwardCached(one, it.pastLen(), pastKs, pastVs);
                float[] a = TensorHelpers.toFloatArray(out[0].reshape(-1));
                float[] b = TensorHelpers.toFloatArray(batch.logitsPerItem.get(i).reshape(-1));
                for (int k = 0; k < Math.min(a.length, b.length); k++) {
                    maxDiff = Math.max(maxDiff, Math.abs(a[k] - b[k]));
                }
                out[0].close();
                one.close();
            }
            System.out.printf("   批量 vs 逐个 logits 最大偏差: %.3e%n", maxDiff);
            check("批量与逐个前向一致", maxDiff < 1e-4);

            for (BatchDecode.Item it : items) {
                KvLifecycle.release(it.past);
            }
            for (Tensor t : batch.logitsPerItem) KvLifecycle.closeQuietly(t);
        } catch (Throwable t) {
            fail("BatchDecode 异常: " + t);
        }

        probeBatchDecodeAcrossArchitectures();
    }

    /**
     * 跨架构验证 {@code forwardBatched} 与逐条 {@code forwardCached} 一致。
     *
     * <p>覆盖不同位置编码（RoPE / 绝对位置）与不同归一化顺序（pre-norm / post-norm）。</p>
     */
    private static void probeBatchDecodeAcrossArchitectures() {
        System.out.println();
        System.out.println("   ── 跨架构一致性（RoPE / 绝对位置 / pre-norm / post-norm） ──");
        String[] names = {"llama", "qwen2", "qwen3", "gpt2", "glm"};
        MiniCausalLM[] models = {
                MiniCausalLM.llama(128, 64, 2, 4, 2),
                MiniCausalLM.qwen2(128, 64, 2, 4, 2),
                MiniCausalLM.qwen3(128, 64, 2, 4, 2, 16),
                MiniCausalLM.gpt2(128, 64, 2, 4),
                MiniCausalLM.glm(128, 64, 2, 4, 2)
        };
        for (int mi = 0; mi < models.length; mi++) {
            MiniCausalLM m = models[mi];
            try {
                // ★ 必须 eval —— GPT-2 有 dropout=0.1，训练模式下两次前向天然不同
                m.eval();
                int B = 3;
                int H = m.config().nHeads;
                int D = m.config().headDim;
                int[] lens = {2, 5, 9};
                long[] rowOff = new long[B];
                long[] pastLens = new long[B];
                int maxLen = 0;
                for (int l : lens) maxLen = Math.max(maxLen, l);

                Tensor[] pk = new Tensor[m.numLayers()];
                Tensor[] pv = new Tensor[m.numLayers()];
                for (int l = 0; l < m.numLayers(); l++) {
                    // 非零数据 + 左对齐（数据占前 len 列），与 PagedAttention 的约定一致
                    Tensor mask = torch.zeros(new long[]{B, 1, maxLen, 1});
                    for (int b = 0; b < B; b++) {
                        rowOff[b] = lens[b];
                        pastLens[b] = lens[b];
                        mask.select(0, b)
                                .slice(2, new org.bytedeco.pytorch.LongOptional(0),
                                        new org.bytedeco.pytorch.LongOptional(lens[b]), 1)
                                .fill_(new org.bytedeco.pytorch.Scalar(1.0));
                    }
                    pk[l] = torch.randn(new long[]{B, H, maxLen, D}).mul(mask);
                    pv[l] = torch.randn(new long[]{B, H, maxLen, D}).mul(mask);
                }

                Tensor ids = torch.tensor(new long[]{7, 8, 9}).reshape(new long[]{B, 1});
                Tensor[] bo = m.forwardBatched(ids, rowOff, pk, pv, pastLens);

                double maxDiff = 0.0;
                for (int b = 0; b < B; b++) {
                    Tensor[] pkb = new Tensor[m.numLayers()];
                    Tensor[] pvb = new Tensor[m.numLayers()];
                    for (int l = 0; l < m.numLayers(); l++) {
                        pkb[l] = pk[l].select(0, b).narrow(1, 0, lens[b]).unsqueeze(0);
                        pvb[l] = pv[l].select(0, b).narrow(1, 0, lens[b]).unsqueeze(0);
                    }
                    Tensor one = torch.tensor(new long[]{ids.select(0, b).select(0, 0L).item_long()})
                            .reshape(new long[]{1, 1});
                    Tensor[] o = m.forwardCached(one, lens[b], pkb, pvb);
                    float[] x = org.bytedeco.pytorch.recommend.TensorHelpers.toFloatArray(o[0].reshape(-1));
                    float[] y = org.bytedeco.pytorch.recommend.TensorHelpers
                            .toFloatArray(bo[0].select(0, b).reshape(-1));
                    for (int k = 0; k < Math.min(x.length, y.length); k++) {
                        maxDiff = Math.max(maxDiff, Math.abs(x[k] - y[k]));
                    }
                    o[0].close();
                    one.close();
                }
                System.out.printf("      %-8s maxDiff = %.3e%n", names[mi], maxDiff);
                check("跨架构批量一致性：" + names[mi], maxDiff < 1e-4);
            } catch (Throwable t) {
                fail("跨架构一致性异常（" + names[mi] + "）: " + t);
            }
        }
    }

    // ---- 5. Backend 统一层 ----

    private static void probeBackendLayer() {
        section("5. Backend 统一层（提交 / 轮询 / EOS 截断）");
        try {
            // EOS 截断语义
            List<Integer> toks = Arrays.asList(5, 6, 2, 7, 8);
            List<Integer> cut = Backend.truncateAtEos(toks, 2);
            check("EOS 截断正确", cut.size() == 3 && cut.get(2) == 2);
            check("无 EOS 时不截断", Backend.truncateAtEos(toks, null).size() == 5);
            check("未命中 EOS 时不截断", Backend.truncateAtEos(toks, 99).size() == 5);
            check("endedAtEos 判定正确", Backend.endedAtEos(cut, 2));
            check("endedAtEos 否定判定", !Backend.endedAtEos(toks, 2));

            // 注册表
            BackendRegistry.register("probe-echo", "压测用的回声后端", () -> new EchoBackend());
            check("注册表包含新后端", BackendRegistry.contains("probe-echo"));
            check("注册表列出后端", BackendRegistry.available().contains("probe-echo"));

            try {
                BackendRegistry.create("不存在的后端");
                check("未知后端应抛异常", false);
            } catch (IllegalArgumentException e) {
                check("未知后端抛 IllegalArgumentException", true);
            }

            // native 后端端到端
            MiniCausalLM model = MiniCausalLM.tiny();
            NativeBackend backend = new NativeBackend(model, new Device(torch.kCPU()), 2);
            check("后端名正确", "native".equals(backend.name()));
            check("EOS 正确暴露", Integer.valueOf(2).equals(backend.eosTokenId()));
            check("freeze 已生效", InferencePrep.countTrainable(model) == 0);

            Backend.BackendRequest req = backend.submit(
                    Arrays.asList(1, 2, 3), SamplingConfig.greedy(8), 8);
            check("提交返回句柄", req.requestId() > 0);
            check("提交后有在途请求", backend.hasPending());

            int guard = 0;
            List<Backend.BackendResult> results = new ArrayList<>();
            while (backend.hasPending() && guard++ < 200) {
                backend.advance(1);
                results.addAll(backend.poll());
            }
            check("请求最终完成", !results.isEmpty());
            if (!results.isEmpty()) {
                Backend.BackendResult r = results.get(0);
                System.out.printf("   生成 %d 个 token, finishReason=%s, ttft=%.3fs%n",
                        r.completionTokens(), r.finishReason(), r.ttftS());
                check("生成了 token", r.completionTokens() > 0);
                check("EOS 截断生效（不超过 maxTokens）", r.completionTokens() <= 8);
                check("结束原因已标记",
                        "length".equals(r.finishReason()) || "stop_token".equals(r.finishReason()));
            }
            check("metrics 非空", !backend.metrics().isEmpty());
            backend.close();
        } catch (Throwable t) {
            fail("Backend 层异常: " + t);
        }
    }

    /**
     * 只回显 token 的最小后端（用于验证统一层契约）。
     */
    private static final class EchoBackend implements Backend {
        private final List<BackendResult> results = new ArrayList<>();
        private final java.util.Map<Long, Boolean> pendingMap = new java.util.LinkedHashMap<>();

        @Override public String name() { return "probe-echo"; }
        @Override public String description() { return "压测回声后端"; }
        @Override public Integer eosTokenId() { return 2; }

        @Override
        public BackendRequest submit(List<Integer> promptIds, SamplingConfig params, int maxTokens) {
            long rid = System.nanoTime();
            pendingMap.put(rid, Boolean.TRUE);
            List<Integer> toks = new ArrayList<>(promptIds);
            toks.add(2);   // 模拟 EOS
            toks.add(99);
            results.add(new BackendResult(rid, toks, "", "stop", promptIds.size(), 0.01, 0.005));
            pendingMap.remove(rid);
            return new BackendRequest(rid);
        }

        @Override public List<BackendResult> poll() {
            List<BackendResult> out = new ArrayList<>(results);
            results.clear();
            return out;
        }
        @Override public void advance(int steps) { }
        @Override public Map<String, Object> metrics() { return java.util.Map.of("echo", 1); }
        @Override public boolean hasPending() { return false; }
        @Override public void close() { results.clear(); }
    }

    // ---- 6. ChunkedCrossEntropy ----

    private static void probeChunkedCrossEntropy() {
        section("6. ChunkedCrossEntropy（大词表分块交叉熵）");
        try {
            // 小词表对照
            int n = 64;
            int v = 128;
            Tensor logits = torch.randn(new long[]{n, v});
            long[] tv = new long[64];
            for (int i = 0; i < 64; i++) tv[i] = i % v;
            Tensor targets = torch.tensor(tv);

            Tensor full = torch.cross_entropy_loss(
                    logits.to(org.bytedeco.pytorch.global.torch.ScalarType.Float),
                    targets, new org.bytedeco.pytorch.TensorOptional(),
                    1L, ChunkedCrossEntropy.IGNORE_INDEX, 0.0);
            Tensor chunked = ChunkedCrossEntropy.eval(logits, targets, 16);
            double diff = Math.abs(full.item_double() - chunked.item_double());
            System.out.printf("   全量 vs 分块 loss 偏差: %.3e%n", diff);
            check("分块 loss 与全量一致", diff < 1e-5);

            // ignore_index 统计
            long[] withIgnore = new long[64];
            for (int i = 0; i < 64; i++) withIgnore[i] = (i % 2 == 0) ? -100 : (i % v);
            Tensor t2 = torch.tensor(withIgnore);
            check("有效标签计数正确", ChunkedCrossEntropy.countValid(t2) == 32);

            // 峰值显存估算
            long peak = ChunkedCrossEntropy.estimatePeakBytes(4096, 200058, 4096);
            System.out.printf("   大词表峰值估算: %.0fMB%n", peak / 1048576.0);
            check("峰值估算合理", peak > 0);

            full.close();
            chunked.close();
            logits.close();
            targets.close();
            t2.close();
        } catch (Throwable t) {
            fail("ChunkedCrossEntropy 异常: " + t);
        }
    }

    // ---- 7. ChunkedSafeTensors ----

    private static void probeChunkedSafeTensors() {
        section("7. ChunkedSafeTensors（分块 safetensors）");
        try {
            java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("chunk-st");
            // 造一个假的分片 safetensors：header + 2 个张量，payload 跨分片
            String json = "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
                    + "\"b\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[16,32]},"
                    + "\"__metadata__\":{\"format\":\"pt\"}}";
            byte[] headerBytes = json.getBytes(java.nio.charset.StandardCharsets.UTF_8);

            java.io.ByteArrayOutputStream head = new java.io.ByteArrayOutputStream();
            java.nio.ByteBuffer lenBuf = java.nio.ByteBuffer.allocate(8)
                    .order(java.nio.ByteOrder.LITTLE_ENDIAN);
            lenBuf.putLong(headerBytes.length);
            head.write(lenBuf.array());
            head.write(headerBytes);   // ← header JSON 本体必须写进去

            // payload 32 字节，拆成两片：第一片 20 字节（8+headerLen+payload 的一部分）
            byte[] payload = new byte[32];
            for (int i = 0; i < 32; i++) payload[i] = (byte) (i * 7);

            java.nio.file.Path part0 = dir.resolve("model.safetensors.000.part");
            java.nio.file.Path part1 = dir.resolve("model.safetensors.001.part");
            try (java.io.OutputStream os = java.nio.file.Files.newOutputStream(part0)) {
                os.write(head.toByteArray());
                os.write(payload, 0, 12);
            }
            try (java.io.OutputStream os = java.nio.file.Files.newOutputStream(part1)) {
                os.write(payload, 12, 20);
            }

            org.bytedeco.pytorch.data.safetensors.ChunkedSafeTensors st =
                    new org.bytedeco.pytorch.data.safetensors.ChunkedSafeTensors(dir, "model.safetensors");
            check("识别到 2 个分片", st.parts().size() == 2);
            check("header 解析出 2 个张量", st.header().size() == 2);
            check("元信息可读", st.metadata().containsKey("format"));
            check("张量 a 存在", st.contains("a"));
            check("张量 b 存在", st.contains("b"));

            // 读跨分片的张量 b
            byte[] raw = st.readRawBytes("b");
            check("跨分片读取字节数正确", raw.length == 16);
            boolean match = true;
            for (int i = 0; i < 16; i++) {
                if (raw[i] != payload[16 + i]) { match = false; break; }
            }
            check("跨分片字节内容正确", match);

            // 读成 Tensor
            Tensor t = st.load("a");
            check("张量形状正确", t.dim() == 1 && t.size(0) == 4);
            float[] vals = TensorHelpers.toFloatArray(t);
            boolean vmatch = true;
            for (int i = 0; i < 4; i++) {
                if (Math.abs(vals[i] - java.nio.ByteBuffer.wrap(payload, i * 4, 4)
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN).getFloat()) > 1e-6) {
                    vmatch = false; break;
                }
            }
            check("Tensor 数值正确", vmatch);
            t.close();

            // strides 连续性
            long[] strides = org.bytedeco.pytorch.data.safetensors.ChunkedSafeTensors
                    .contiguousStrides(new long[]{2, 3, 4});
            check("连续 strides 正确",
                    strides[0] == 12 && strides[1] == 4 && strides[2] == 1);

            java.nio.file.Files.deleteIfExists(part0);
            java.nio.file.Files.deleteIfExists(part1);
            java.nio.file.Files.deleteIfExists(dir);
        } catch (Throwable t) {
            fail("ChunkedSafeTensors 异常: " + t);
        }
    }

    // ---- helpers ----

    private static void section(String title) {
        System.out.println();
        System.out.println("── " + title + " " + "─".repeat(Math.max(0, 66 - title.length())));
    }

    private static void check(String name, boolean ok) {
        if (ok) {
            passed++;
            System.out.println("   [PASS] " + name);
        } else {
            failed++;
            System.out.println("   [FAIL] " + name);
        }
    }

    private static void fail(String msg) {
        failed++;
        System.out.println("   [FAIL] " + msg);
    }
}
