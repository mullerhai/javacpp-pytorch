/*
 * TensorFold / Strata 共用 —— MPS 原生推理内核。
 *
 * <p>这是<b>真实</b>的 GPU 推理路径，不是纸面调度：
 * 权重全部落在 MPS 上，prefill / decode / 投机验证都是真实的 MPS 前向。</p>
 *
 * <p><b>关键能力</b>：</p>
 * <ol>
 *   <li><b>KV 缓存解码</b> —— 用 {@code forwardCached}，每步只算 1 个 token，
 *       不重算整个上下文（这是本地解码性能的关键）；</li>
 *   <li><b>连续批处理</b> —— 用 {@code forwardBatched}，多条序列共享一次 forward；</li>
 *   <li><b>投机批量验证</b> —— 一次 forward 覆盖 K 个草稿位置，
 *       一次读回 K+1 个 token；</li>
 *   <li><b>零 CPU 回退</b> —— 权重、KV、激活全在 MPS。</li>
 * </ol>
 */
package org.bytedeco.pytorch.tensorfold.engine;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.util.ArrayList;
import java.util.List;

/**
 * MPS 原生推理内核（TensorFold / Strata 共用）。
 */
public final class TensorFoldMpsKernel implements AutoCloseable {

    /** 设备（MPS）。 */
    private final Device device;
    /** 已被移动到 MPS 的模型。 */
    private final Module model;
    /** 输入 ids 的 MPS 张量选项。 */
    private final TensorOptions longOptions;

    private long forwardCount;
    private long forwardTokens;
    private long forwardNs;

    /**
     * 构造 MPS 内核。
     *
     * @param model 已经加载好的模型（会被移动到 MPS）
     */
    public TensorFoldMpsKernel(Module model) {
        this(model, new Device(torch.kMPS()));
    }

    /**
     * 构造 MPS 内核。
     */
    public TensorFoldMpsKernel(Module model, Device device) {
        this.model = model;
        this.device = device;
        this.longOptions = new TensorOptions(ScalarType.Long)
                .device(new DeviceOptional(device));
        // ★ 权重全部搬到 MPS —— 之后所有前向都在 GPU 上
        model.to(device, /*non_blocking=*/false);
    }

    public Device device() { return device; }
    public Module model() { return model; }
    public long forwardCount() { return forwardCount; }
    public long forwardTokens() { return forwardTokens; }
    public double avgForwardMs() {
        return forwardCount == 0 ? 0.0d : (double) forwardNs / forwardCount / 1e6d;
    }

    // ------------------------------------------------------------------
    // 基础工具
    // ------------------------------------------------------------------

    /**
     * 在 MPS 上创建 token 张量（形状 [1, T]）。
     */
    public Tensor tokens(int[] ids) {
        long[] flat = new long[ids.length];
        for (int i = 0; i < ids.length; i++) flat[i] = ids[i];
        return torch.tensor(flat, longOptions).reshape(1, ids.length);
    }

    /**
     * <b>批量解码一步</b> —— 占满 MPS 的关键路径。
     *
     * <p>B 条序列各推进 1 个 token，<b>一次 forward</b> 全部算完。
     * 单序列解码时 GPU 并行度极低（每步只有 1 个 token 的矩阵乘），
     * 批量后 GPU 能被喂饱，吞吐随 B 近似线性增长。</p>
     *
     * @param model  模型
     * @param state  批量 KV 状态
     * @param tokens 每条序列本步的 token（长度 = batch）
     * @return MPS 上的 logits [B, 1, vocab]
     */
    public static Tensor decodeStep(Object model, BatchKvState state, int[] tokens) {
        int b = state.batch();
        long[] flat = new long[b];
        for (int i = 0; i < b; i++) flat[i] = tokens[i];
        org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM m =
                (org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM) model;
        Tensor input = torch.tensor(flat, new TensorOptions(ScalarType.Long)
                .device(new DeviceOptional(new Device(torch.kMPS())))).reshape(b, 1);

        int layers = state.kBufLen();
        Tensor[] pastKs = new Tensor[layers];
        Tensor[] pastVs = new Tensor[layers];
        state.fillPast(pastKs, pastVs);
        long[] rowOffsets = new long[b];
        for (int i = 0; i < b; i++) rowOffsets[i] = state.length(i);

        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                m.forwardBatchedLast(input, rowOffsets, pastKs, pastVs);
        input.close();
        // ★ 释放历史视图（narrow 出来的零拷贝视图），
        //   不显式降引用计数的话底层 storage 不会回收，batch 一大就 OOM。
        for (int i = 0; i < layers; i++) {
            if (pastKs[i] != null) pastKs[i].close();
            if (pastVs[i] != null) pastVs[i].close();
        }
        state.append(r.newKs, r.newVs, 1);
        // ★ 释放本步的临时 K/V（append 已把内容拷进预分配缓冲区）
        for (int i = 0; i < layers; i++) {
            if (r.newKs[i] != null) r.newKs[i].close();
            if (r.newVs[i] != null) r.newVs[i].close();
        }
        return r.logits();
    }

    /**
     * 批量 argmax：一次读回 B 个 pick（一次同步）。
     *
     * @param logits MPS 上的 logits [B, T, vocab]
     * @return 每个 batch 元素在最后一个位置的 argmax
     */
    public int[] argmaxBatchLast(Tensor logits) {
        long[] shape = logits.shape();
        long vocab = shape[shape.length - 1];
        long seq = shape[shape.length - 2];
        long b = shape[shape.length - 3];
        Tensor slice = logits.slice(shape.length - 2,
                new LongOptional(seq - 1), new LongOptional(seq), 1);
        Tensor flat = slice.reshape(new long[]{b, vocab});
        Tensor idx = torch.argmax(flat, new LongOptional(1), false);
        int[] all = readAllInts(idx);
        int[] out = new int[(int) b];
        System.arraycopy(all, 0, out, 0, (int) b);
        idx.close();
        flat.close();
        slice.close();
        return out;
    }

    /**
     * 在 MPS 上取 top-k（用于投机解码的草稿源）。
     *
     * <p>用目标模型自己的分布做草稿（self-drafting），
     * 接受率才是真实的 —— 用随机 token 草稿测出来的
     * 「0% 接受率」没有任何参考价值。</p>
     *
     * @param logits MPS 上的 logits [B, T, vocab]
     * @param k      取前 k 个
     * @return 每个 batch 元素的 top-k token id（长度 = B*k）
     */
    public int[] topKLast(Tensor logits, int k) {
        long[] shape = logits.shape();
        long vocab = shape[shape.length - 1];
        long seq = shape[shape.length - 2];
        long b = shape[shape.length - 3];
        Tensor slice = logits.slice(shape.length - 2,
                new LongOptional(seq - 1), new LongOptional(seq), 1);
        Tensor flat = slice.reshape(new long[]{b, vocab});
        org.bytedeco.pytorch.T_TensorTensor_T vals =
                torch.topk(flat, k, 1L, false, false);
        Tensor indices = vals.get1();
        Tensor all = indices.to(new Device(torch.kCPU()), ScalarType.Long).contiguous();
        org.bytedeco.javacpp.LongPointer p = all.data_ptr_long();
        int n = (int) all.numel();
        int[] out = new int[n];
        for (int i = 0; i < n; i++) out[i] = (int) p.get(i);
        all.close();
        indices.close();
        flat.close();
        slice.close();
        return out;
    }

    /**
     * <b>批量 prefill</b> —— 把 B 条序列的 prompt 一次算完，并把 KV 写进状态。
     *
     * <p>这是连续批处理的<b>入口</b>：prefill 之后，
     * 每步 {@link #decodeStep} 只需要推 1 个 token。</p>
     *
     * @param model   模型
     * @param state   批量 KV 状态
     * @param prompts 每条序列的 prompt（长度可以不同，短的长度的会 pad）
     * @return MPS 上的 logits [B, 1, vocab]（每条序列最后一个位置的）
     */
    public static Tensor prefillBatch(Object model, BatchKvState state, int[][] prompts) {
        int b = state.batch();
        int maxP = 0;
        for (int[] p : prompts) maxP = Math.max(maxP, p.length);
        long[] flat = new long[b * maxP];
        for (int i = 0; i < b; i++) {
            int[] p = prompts[i];
            for (int j = 0; j < p.length; j++) flat[i * maxP + j] = p[j];
        }
        org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM m =
                (org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM) model;
        Tensor input = torch.tensor(flat, new TensorOptions(ScalarType.Long)
                .device(new DeviceOptional(new Device(torch.kMPS()))))
                .reshape(b, maxP);

        // ★ 用 forwardBatchedLast（会算分页注意力并返回每层 newK/newV），
        //   这样 prefill 的 KV 直接进状态，不用再算一遍。
        //   ★ 用 Last 变体是因为普通 forwardBatched 会物化 [B, T, V] 的完整 logits。
        long[] rowOffsets = new long[b];
        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                m.forwardBatchedLast(input, rowOffsets, null, null);
        input.close();
        // 写进状态：每条序列写入它自己的长度
        state.appendPrefill(r.newKs, r.newVs, prompts);
        // forwardBatchedLast 已经只算了最后一个位置的 logits
        return r.logits();
    }

    /**
     * 把一个 MPS 张量的第 index 个元素读回主机（int64）。
     */
    private static int readInt(Tensor t, int index) {
        Tensor cpu = t.to(new Device(torch.kCPU()), ScalarType.Long).contiguous();
        org.bytedeco.javacpp.LongPointer p = cpu.data_ptr_long();
        long v = p.get(index);
        cpu.close();
        return (int) v;
    }

    /**
     * 把一个 MPS 张量的全部元素<b>一次性</b>读回主机（int64）。
     *
     * <p><b>性能关键</b>：{@code .to(kCPU)} 会触发一次 GPU→CPU 同步。
     * 逐元素读回（{@code readInt} 循环）意味着 N 次同步，
     * 在投机解码里（每轮 K+1 个 pick）会把吞吐拖垮。
     * 这里一次搬运、一次同步，然后主机侧直接读指针。</p>
     *
     * @param t MPS 上的整型张量（任意形状，会被 flatten）
     * @return 全部元素的 int 值
     */
    private static int[] readAllInts(Tensor t) {
        Tensor cpu = t.to(new Device(torch.kCPU()), ScalarType.Long).contiguous();
        org.bytedeco.javacpp.LongPointer p = cpu.data_ptr_long();
        int n = (int) cpu.numel();
        int[] out = new int[n];
        for (int i = 0; i < n; i++) out[i] = (int) p.get(i);
        cpu.close();
        return out;
    }

    /**
     * 把一个 MPS 张量的全部元素读回主机（float32）。
     */
    private static float[] readFloats(Tensor t) {
        long n = t.numel();
        Tensor cpu = t.to(new Device(torch.kCPU()), ScalarType.Float).contiguous();
        org.bytedeco.javacpp.FloatPointer p = cpu.data_ptr_float();
        float[] out = new float[(int) n];
        for (int i = 0; i < out.length; i++) out[i] = p.get(i);
        cpu.close();
        return out;
    }

    // ------------------------------------------------------------------
    // 无 KV 缓存的前向（用于 prefill 基线对比）
    // ------------------------------------------------------------------

    /**
     * 一次真实的前向（返回 MPS 上的 logits）。
     *
     * @param ids token id 数组
     * @return 形状 [1, seqLen, vocabSize] 的 logits（仍在 MPS 上）
     */
    public Tensor forward(int[] ids) {
        long t0 = System.nanoTime();
        Tensor input = tokens(ids);
        Tensor out;
        try {
            out = model.forward(input);
        } finally {
            input.close();
        }
        forwardCount++;
        forwardTokens += ids.length;
        forwardNs += (System.nanoTime() - t0);
        return out;
    }

    /**
     * 一次真实的前向，返回最后一个位置的 logits（仍是 MPS 张量）。
     */
    public Tensor forwardLastLogits(int[] ids) {
        Tensor logits = forward(ids);
        long[] shape = logits.shape();
        int dim = shape.length - 2;
        long seq = shape[dim];
        Tensor last = logits.slice(dim,
                new LongOptional(seq - 1), new LongOptional(seq), 1);
        return last;
    }

    // ------------------------------------------------------------------
    // KV 缓存解码（本地解码的主路径）
    // ------------------------------------------------------------------

    /** KV 缓存句柄：每层的 K/V。 */
    public static final class KvCache {
        /** 每层 K。 */
        public final Tensor[] ks;
        /** 每层 V。 */
        public final Tensor[] vs;
        /** 已填充的位置数。 */
        public int length;

        KvCache(Tensor[] ks, Tensor[] vs) {
            this.ks = ks;
            this.vs = vs;
        }

        /** 释放。 */
        public void close() {
            if (ks != null) for (Tensor t : ks) if (t != null) t.close();
            if (vs != null) for (Tensor t : vs) if (t != null) t.close();
        }
    }

    /**
     * <b>预分配的连续 KV 状态</b> —— 本地解码的主路径。
     *
     * <p><b>为什么必须自己管 KV</b>：{@code forwardCached} 返回的
     * {@code newKs/newVs} 只是<b>本步新增</b>的那一小段，
     * 不包含历史。如果直接把 {@code newKs} 当成下一轮的 {@code pastKs}，
     * 历史会被丢掉 —— 模型只能看到最后一个 token，
     * 生成结果完全错误（但不会报错，是最隐蔽的一类 bug）。</p>
     *
     * <p>本类为每层预分配 {@code [1, H, maxLen, D]} 的缓冲区，
     * 追加时只写入新 token 的那一格（O(1)），
     * 读取历史时用 {@code narrow} 拿视图（零拷贝）。</p>
     */
    public static final class KvState implements AutoCloseable {
        /** 每层 K 缓冲区 [1, H, maxLen, D]。 */
        private final Tensor[] kBuf;
        /** 每层 V 缓冲区。 */
        private final Tensor[] vBuf;
        /** 已写入的 token 数。 */
        private int length;
        /** 每层 head 数。 */
        private final int numHeads;
        /** 每层 head 维度。 */
        private final int headDim;
        /** 每层 head 数 × 维度（展开宽度）。 */
        private final int kvWidth;

        /** 层数。 */
        int kBufLen() { return kBuf.length; }

        KvState(int numLayers, int numHeads, int headDim, int maxLen,
                Device device, ScalarType dtype) {
            this.numHeads = numHeads;
            this.headDim = headDim;
            this.kvWidth = numHeads * headDim;
            this.kBuf = new Tensor[numLayers];
            this.vBuf = new Tensor[numLayers];
            TensorOptions opts = new TensorOptions(dtype)
                    .device(new DeviceOptional(device));
            for (int i = 0; i < numLayers; i++) {
                kBuf[i] = torch.zeros(new long[]{1L, numHeads, maxLen, headDim}, opts);
                vBuf[i] = torch.zeros(new long[]{1L, numHeads, maxLen, headDim}, opts);
            }
        }

        /** 已缓存的 token 数。 */
        public int length() { return length; }

        /** 剩余可写容量。 */
        public int remaining(int maxLen) { return maxLen - length; }

        /**
         * 取得历史 K/V 的<b>视图</b>（零拷贝），供 attention 直接使用。
         *
         * @return 每层的 {K, V}，形状 [1, H, length, D]
         */
        public Tensor[][] views() {
            Tensor[][] out = new Tensor[kBuf.length][2];
            for (int i = 0; i < kBuf.length; i++) {
                out[i][0] = kBuf[i].narrow(2, 0, length);
                out[i][1] = vBuf[i].narrow(2, 0, length);
            }
            return out;
        }

        /** 把每层的 pastK/pastV 数组组装好（供 {@code forwardCached} 使用）。 */
        public void fillPast(Tensor[] pastKs, Tensor[] pastVs) {
            Tensor[][] v = views();
            for (int i = 0; i < kBuf.length; i++) {
                pastKs[i] = v[i][0];
                pastVs[i] = v[i][1];
            }
        }

        /**
         * 把本步新增的 K/V（形状 [1, H, T, D]）写入缓冲区。
         *
         * @param newKs 每层新增的 K
         * @param newVs 每层新增的 V
         * @param t     新增的 token 数
         */
        public void append(Tensor[] newKs, Tensor[] newVs, int t) {
            for (int i = 0; i < kBuf.length; i++) {
                Tensor src = newKs[i];
                Tensor dst = kBuf[i].narrow(2, length, t);
                dst.copy_(src);
                Tensor srcV = newVs[i];
                Tensor dstV = vBuf[i].narrow(2, length, t);
                dstV.copy_(srcV);
            }
            length += t;
        }

        /**
         * 回退 KV（投机解码中草稿被拒时用）。
         *
         * @param back 回退的 token 数
         */
        public void rollback(int back) {
            length = Math.max(0, length - back);
        }

        @Override
        public void close() {
            for (Tensor t : kBuf) if (t != null) t.close();
            for (Tensor t : vBuf) if (t != null) t.close();
        }
    }

    /**
     * <b>批量预分配的连续 KV 状态</b> —— 连续批处理的主路径。
     *
     * <p><b>为什么要批量</b>：单序列解码时，GPU 每步只算 1 个 token，
     * 算力利用率极低（实测 MPS 只有 ~20%）。批量解码时，
     * 一次 forward 算 B 条序列各 1 个 token，
     * 把 GPU 的并行度拉满，吞吐随 B 近似线性增长。</p>
     *
     * <p>布局：每层 K/V 是 {@code [B, H, maxLen, D]}，
     * 所有序列共享同一个缓冲区（按行切分），避免 N 次小分配。</p>
     */
    public static final class BatchKvState implements AutoCloseable {
        /** 每层 K 缓冲区 [B, H, maxLen, D]。 */
        private final Tensor[] kBuf;
        /** 每层 V 缓冲区。 */
        private final Tensor[] vBuf;
        /** 批大小。 */
        private final int batch;
        /** 每条序列已写入的 token 数（可能不同 —— 连续批处理的本质）。 */
        private final int[] lengths;
        /** 每层 head 数。 */
        private final int numHeads;
        /** 每层 head 维度。 */
        private final int headDim;
        /** 最大长度。 */
        private final int maxLen;

        /** 层数。 */
        int kBufLen() { return kBuf.length; }

        BatchKvState(int batch, int numLayers, int numHeads, int headDim, int maxLen,
                     Device device, ScalarType dtype) {
            this.batch = batch;
            this.numHeads = numHeads;
            this.headDim = headDim;
            this.maxLen = maxLen;
            this.lengths = new int[batch];
            this.kBuf = new Tensor[numLayers];
            this.vBuf = new Tensor[numLayers];
            TensorOptions opts = new TensorOptions(dtype)
                    .device(new DeviceOptional(device));
            for (int i = 0; i < numLayers; i++) {
                kBuf[i] = torch.zeros(new long[]{batch, numHeads, maxLen, headDim}, opts);
                vBuf[i] = torch.zeros(new long[]{batch, numHeads, maxLen, headDim}, opts);
            }
        }

        /** 批大小。 */
        public int batch() { return batch; }

        /** 序列 b 的当前长度。 */
        public int length(int b) { return lengths[b]; }

        /** 批内最大长度。 */
        public int maxLength() {
            int m = 0;
            for (int l : lengths) m = Math.max(m, l);
            return m;
        }

        /**
         * 取得批内所有序列的历史 K/V（padding 到最大长度）。
         *
         * <p>变长 batch 的处理：短序列的位置被填成 0，
         * 配合分页注意力的 mask 被屏蔽掉，不影响正确性。</p>
         */
        public void fillPast(Tensor[] pastKs, Tensor[] pastVs) {
            int p = maxLength();
            for (int i = 0; i < kBuf.length; i++) {
                pastKs[i] = kBuf[i].narrow(2, 0, p);
                pastVs[i] = vBuf[i].narrow(2, 0, p);
            }
        }

        /**
         * 把本步新增的 K/V 写入每条序列自己的位置。
         *
         * @param newKs 每层新增的 K [B, H, T, D]
         * @param newVs 每层新增的 V
         * @param t     每条序列新增的 token 数
         */
        public void append(Tensor[] newKs, Tensor[] newVs, int t) {
            // ★★ 长度推进必须放在层循环<b>外面</b>！
            //   放在里面的话，24 层每层都 +1，一步就推进 24 个 token，
            //   几步之后 lengths[b] 直接冲破 maxLen，narrow 报
            //   "start (N) + length (1) exceeds dimension size (N)"。
            for (int i = 0; i < kBuf.length; i++) {
                for (int b = 0; b < batch; b++) {
                    int pos = lengths[b];
                    if (pos + t > maxLen) {
                        throw new IllegalStateException("KV 缓冲溢出：pos=" + pos + " t=" + t
                                + " maxLen=" + maxLen + "（请调大 newBatchKvState 的 maxLen）");
                    }
                    // ★ select/narrow 返回的是 @ByVal Tensor —— 引用计数由 GC 释放。
                    //   在热循环里不显式关闭的话，TensorImpl 的引用计数会一路涨，
                    //   底层 storage 永远不回收，MPS 显存直接 OOM。
                    Tensor src = newKs[i].select(0, b);       // [H, T, D]
                    Tensor dst = kBuf[i].select(0, b).narrow(1, pos, t);
                    dst.copy_(src);
                    src.close();
                    dst.close();
                    Tensor srcV = newVs[i].select(0, b);
                    Tensor dstV = vBuf[i].select(0, b).narrow(1, pos, t);
                    dstV.copy_(srcV);
                    srcV.close();
                    dstV.close();
                }
            }
            // 每条序列只推进一次
            for (int b = 0; b < batch; b++) {
                lengths[b] += t;
            }
        }

        /**
         * 把 prefill 产生的 K/V 写入每条序列自己的位置。
         *
         * <p>prefill 时 batch 内各序列长度可能不同，
         * 所以每条序列只写入自己 {@code prompts[b].length} 个 token。</p>
         *
         * @param newKs   每层新增的 K [B, H, maxP, D]
         * @param newVs   每层新增的 V
         * @param prompts 每条序列的 prompt（决定写入多少）
         */
        public void appendPrefill(Tensor[] newKs, Tensor[] newVs, int[][] prompts) {
            for (int b = 0; b < batch; b++) {
                int n = prompts[b].length;
                if (n <= 0) continue;
                if (n > maxLen) {
                    throw new IllegalArgumentException("prompt 长度 " + n
                            + " 超过 KV 缓冲容量 " + maxLen);
                }
                for (int i = 0; i < kBuf.length; i++) {
                    Tensor src = newKs[i].select(0, b).narrow(1, 0, n);
                    Tensor dst = kBuf[i].select(0, b).narrow(1, 0, n);
                    dst.copy_(src);
                    src.close();
                    dst.close();
                    Tensor srcV = newVs[i].select(0, b).narrow(1, 0, n);
                    Tensor dstV = vBuf[i].select(0, b).narrow(1, 0, n);
                    dstV.copy_(srcV);
                    srcV.close();
                    dstV.close();
                }
                lengths[b] = n;
            }
        }

        @Override
        public void close() {
            for (Tensor t : kBuf) if (t != null) t.close();
            for (Tensor t : vBuf) if (t != null) t.close();
        }
    }

    /**
     * 创建批量 KV 状态。
     *
     * @param batch     批大小（并行解码的序列数）
     * @param numLayers 层数
     * @param numHeads  每层 head 数
     * @param headDim   每层 head 维度
     * @param maxLen    每条序列的最大长度
     * @param dtype     dtype（必须与模型权重一致）
     */
    public BatchKvState newBatchKvState(int batch, int numLayers, int numHeads,
                                        int headDim, int maxLen, ScalarType dtype) {
        return new BatchKvState(batch, numLayers, numHeads, headDim, maxLen, device, dtype);
    }

    /**
     * 创建一个预分配 KV 状态。
     *
     * @param numLayers 层数
     * @param numHeads  每层 head 数（GQA 展开后的）
     * @param headDim   每层 head 维度
     * @param maxLen    最大上下文长度
     * @param dtype     KV 的 dtype（必须与模型权重一致，否则 copy_ 会报 dtype 不匹配）
     */
    public KvState newKvState(int numLayers, int numHeads, int headDim, int maxLen) {
        return newKvState(numLayers, numHeads, headDim, maxLen, ScalarType.Float);
    }
    /**
     * 创建一个预分配 KV 状态（指定 dtype）。
     */
    public KvState newKvState(int numLayers, int numHeads, int headDim, int maxLen,
                              ScalarType dtype) {
        return new KvState(numLayers, numHeads, headDim, maxLen, device, dtype);
    }

    /**
     * 探测模型权重实际使用的 dtype（KV 缓存必须与之一致）。
     */
    public static ScalarType probeDtype(Module model) {
        try {
            org.bytedeco.pytorch.StringTensorDict params = model.named_parameters();
            if (params != null && params.size() > 0) {
                Tensor p = params.items().get(0).value();
                if (p != null) return p.scalar_type();
            }
        } catch (Exception e) {
            // 忽略，回落到 float32
        }
        return ScalarType.Float;
    }

    /** 带 KV 缓存的前向结果。 */
    public static final class CachedResult {
        /** logits（MPS）。 */
        public final Tensor logits;
        /** 新的 K 缓存。 */
        public final Tensor[] newKs;
        /** 新的 V 缓存。 */
        public final Tensor[] newVs;

        CachedResult(Tensor logits, Tensor[] newKs, Tensor[] newVs) {
            this.logits = logits;
            this.newKs = newKs;
            this.newVs = newVs;
        }

        /** 释放 logits 与 KV。 */
        public void close() {
            if (logits != null) logits.close();
            if (newKs != null) for (Tensor t : newKs) if (t != null) t.close();
            if (newVs != null) for (Tensor t : newVs) if (t != null) t.close();
        }
    }

    /**
     * 带 KV 缓存的前向 —— <b>本地解码的主路径</b>。
     *
     * <p>每步只把新 token 送进模型，历史 KV 直接复用，
     * 因此每步的计算量是 O(1) 而不是 O(T)。</p>
     *
     * @param model         模型（必须是 {@code Qwen2ForCausalLM} 之类的支持缓存的类型）
     * @param ids           本步要算的 token
     * @param positionOffset RoPE 起始位置
     * @param pastKs        历史 K（可为 null = 首步）
     * @param pastVs        历史 V（可为 null = 首步）
     */
    public static CachedResult forwardCached(Object model, int[] ids, long positionOffset,
                                              Tensor[] pastKs, Tensor[] pastVs) {
        long t0 = System.nanoTime();
        org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM m =
                (org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM) model;
        long[] flat = new long[ids.length];
        for (int i = 0; i < ids.length; i++) flat[i] = ids[i];
        Tensor input = torch.tensor(flat, new TensorOptions(ScalarType.Long)
                .device(new DeviceOptional(new Device(torch.kMPS())))).reshape(1, ids.length);
        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                m.forwardCached(input, positionOffset, pastKs, pastVs);
        input.close();
        return new CachedResult(r.logits(), r.newKs, r.newVs);
    }

    /**
     * 带 KV 状态的前向 —— <b>本地解码真正该用的入口</b>。
     *
     * <p>自动把 {@link KvState} 里的历史视图喂给 attention，
     * 并把本步新增的 K/V 写回状态。这样历史不会丢，
     * 每步追加也是 O(1)。</p>
     *
     * @param model  模型
     * @param state  KV 状态
     * @param ids    本步要算的 token
     */
    public static CachedResult forwardWithState(Object model, KvState state, int[] ids) {
        long t0 = System.nanoTime();
        org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM m =
                (org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM) model;
        long[] flat = new long[ids.length];
        for (int i = 0; i < ids.length; i++) flat[i] = ids[i];
        Tensor input = torch.tensor(flat, new TensorOptions(ScalarType.Long)
                .device(new DeviceOptional(new Device(torch.kMPS())))).reshape(1, ids.length);

        int layers = state.kBufLen();
        Tensor[] pastKs = new Tensor[layers];
        Tensor[] pastVs = new Tensor[layers];
        if (state.length() > 0) {
            state.fillPast(pastKs, pastVs);
        }
        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                m.forwardCached(input, state.length(), pastKs, pastVs);
        input.close();
        // ★ 释放历史视图（它们只是 narrow 出来的零拷贝视图，
        //   但 TensorImpl 引用计数必须显式降下来，否则底层 storage 不回收）
        for (int i = 0; i < layers; i++) {
            if (pastKs[i] != null) pastKs[i].close();
            if (pastVs[i] != null) pastVs[i].close();
        }
        // 把新增的 K/V 写回预分配缓冲区（只写新 token 那一格）
        state.append(r.newKs, r.newVs, ids.length);
        return new CachedResult(r.logits(), r.newKs, r.newVs);
    }

    /** 记录一次前向的耗时统计。 */
    void recordForward(int tokens, long ns) {
        forwardCount++;
        forwardTokens += tokens;
        forwardNs += ns;
    }

    // ------------------------------------------------------------------
    // 采样
    // ------------------------------------------------------------------

    /**
     * 在 MPS 上做 argmax 采样（返回 token id）。
     */
    public int argmax(Tensor logits) {
        long[] shape = logits.shape();
        long vocab = shape[shape.length - 1];
        // ★ 保持最后一维是 vocab，按行取 argmax，避免扁平索引越界
        Tensor flat = logits.reshape(new long[]{-1, vocab});
        Tensor idx = torch.argmax(flat, new LongOptional(1), false);
        int v = readInt(idx, 0);
        idx.close();
        flat.close();
        return v;
    }

    /**
     * 批量 argmax：一次读回多个位置的 argmax。
     *
     * <p>用于投机解码 —— 一次 forward 覆盖 K 个草稿位置，
     * 一次性读回 K+1 个 token，而不是 K+1 次单独的前向。</p>
     *
     * @param logits MPS 上的 logits（形状 [1, seq, vocab]）
     * @param from   起始位置（含）
     * @param count  位置数
     * @return 长度 count 的 argmax 结果
     */
    public int[] argmaxRange(Tensor logits, int from, int count) {
        long[] shape = logits.shape();
        int dim = shape.length - 2;
        long seq = shape[dim];
        long vocab = shape[dim + 1];
        int end = (int) Math.min(seq, from + count);
        int n = end - from;
        if (n <= 0) return new int[0];
        Tensor slice = logits.slice(dim, new LongOptional(from), new LongOptional(end), 1);
        // ★ 必须先 reshape 成 [n, vocab] 再按维 1 取 argmax；
        //   直接 flatten 会得到「跨位置」的扁平索引（最大 n*vocab），导致 token id 越界。
        Tensor flat = slice.reshape(new long[]{n, vocab});
        Tensor idx = torch.argmax(flat, new LongOptional(1), false);
        // ★ 一次读回全部（只触发一次 GPU→CPU 同步），不要逐个 readInt
        int[] all = readAllInts(idx);
        int[] out = new int[n];
        System.arraycopy(all, 0, out, 0, n);
        idx.close();
        flat.close();
        slice.close();
        return out;
    }

    /**
     * 采样（带温度）：MPS 上做 softmax，主机侧做多项式抽样。
     *
     * @param logits      MPS 上的 logits
     * @param temperature 温度（0 = 贪心）
     * @param random      随机数发生器
     * @return 采样出的 token id
     */
    public int sample(Tensor logits, double temperature, java.util.Random random) {
        if (temperature <= 0.0d) return argmax(logits);
        long[] shape = logits.shape();
        long vocab = shape[shape.length - 1];
        Tensor flat = logits.reshape(new long[]{-1, vocab});
        Tensor scaled = flat.div(new org.bytedeco.pytorch.Scalar(temperature));
        Tensor probs = torch.softmax(scaled, -1);
        // 读回概率后在主机侧做多项式采样
        float[] p = readFloats(probs);
        probs.close();
        scaled.close();
        flat.close();
        double sum = 0.0d;
        for (float v : p) sum += v;
        int result = 0;
        if (sum > 0.0d) {
            double r = random.nextDouble() * sum;
            double acc = 0.0d;
            for (int i = 0; i < p.length; i++) {
                acc += p[i];
                if (r <= acc) { result = i; break; }
            }
        }
        return result;
    }

    /**
     * 批量前向（把多条序列拼成一条 batch），<b>只算最后一个位置的 logits</b>。
     *
     * <p>prefill 阶段我们只需要每条序列最后一个位置的 logits。
     * 直接过 {@code lm_head} 会物化 {@code [B, T, V]}（V=151936），
     * batch=32、T=128 时是 1.2 GB —— 这是大 batch OOM 的头号原因。</p>
     *
     * @param batchIds 每条序列的 token
     * @return MPS 上的 logits（形状 [batch, 1, vocab]）
     */
    public Tensor forwardBatchLast(List<int[]> batchIds) {
        int maxLen = 0;
        for (int[] ids : batchIds) maxLen = Math.max(maxLen, ids.length);
        long[] flat = new long[batchIds.size() * maxLen];
        for (int b = 0; b < batchIds.size(); b++) {
            int[] ids = batchIds.get(b);
            for (int i = 0; i < ids.length; i++) {
                flat[b * maxLen + i] = ids[i];
            }
        }
        Tensor input = torch.tensor(flat, longOptions)
                .reshape(new long[]{batchIds.size(), maxLen});
        // ★ 直接调内层 model（只出 hidden，不过 lm_head），
        //   这样就<b>不会</b>物化 [B, T, V] 的完整 logits
        //   （V=151936 时 batch=32/T=128 就是 1.2 GB，是大 batch OOM 的头号原因）
        Tensor hidden = innerModel().forward(input);
        input.close();
        // 只取最后一列再过 lm_head
        Tensor last = hidden.narrow(1, maxLen - 1, 1);
        Tensor logits = lmHeadForward(last);
        hidden.close();
        forwardCount++;
        forwardTokens += (long) maxLen * batchIds.size();
        return logits;
    }

    /** 取得内层 transformer（只输出 hidden，不含 lm_head）。 */
    private Module innerModel() {
        try {
            java.lang.reflect.Method m = model.getClass().getMethod("model");
            Object inner = m.invoke(model);
            if (inner instanceof Module) return (Module) inner;
        } catch (Exception e) {
            // 回落
        }
        return model;
    }

    /** 走 lm_head（模型是 CausalLM 时才可用）。 */
    private Tensor lmHeadForward(Tensor hidden) {
        try {
            java.lang.reflect.Method m = model.getClass().getMethod("lmHead");
            Object lm = m.invoke(model);
            if (lm instanceof org.bytedeco.pytorch.nn.Module) {
                return ((org.bytedeco.pytorch.nn.Module) lm).forward(hidden);
            }
        } catch (Exception e) {
            // 回落到普通 forward
        }
        return model.forward(hidden);
    }

    /**
     * 批量前向（把多条序列拼成一条 batch）。
     *
     * @param batchIds 每条序列的 token
     * @return MPS 上的 logits（形状 [batch, maxLen, vocab]）
     */
    public Tensor forwardBatch(List<int[]> batchIds) {
        int maxLen = 0;
        for (int[] ids : batchIds) maxLen = Math.max(maxLen, ids.length);
        long[] flat = new long[batchIds.size() * maxLen];
        for (int b = 0; b < batchIds.size(); b++) {
            int[] ids = batchIds.get(b);
            for (int i = 0; i < ids.length; i++) {
                flat[b * maxLen + i] = ids[i];
            }
        }
        // ★ 在 MPS 上一次性建张量（一次上传，不要逐行 slice+copy_：
        //   那会产生 N 次 GPU 拷贝，N 大时开销压过计算本身）
        Tensor input = torch.tensor(flat, longOptions)
                .reshape(new long[]{batchIds.size(), maxLen});
        Tensor out = model.forward(input);
        input.close();
        forwardCount++;
        forwardTokens += (long) maxLen * batchIds.size();
        return out;
    }

    /**
     * 批量前向（把多条序列拼成一条 batch），支持逐行不同的历史长度偏移。
     *
     * <p>这是<b>连续批处理</b>的主路径：一次 forward 算完 batch 内所有序列，
     * 而不是每条序列一次 forward。</p>
     *
     * @param batchIds  每条序列本步要算的 token
     * @param rowOffset 每条序列的 RoPE 起始位置（= 已缓存的 token 数）
     * @param pastKs    每条序列的历史 K（长度 B），可为 null
     * @param pastVs    每条序列的历史 V（长度 B），可为 null
     * @return MPS 上的 logits（形状 [batch, maxLen, vocab]）
     */
    public Tensor forwardBatched(List<int[]> batchIds, long[] rowOffset,
                                  Tensor[] pastKs, Tensor[] pastVs) {
        int maxLen = 0;
        for (int[] ids : batchIds) maxLen = Math.max(maxLen, ids.length);
        long[] flat = new long[batchIds.size() * maxLen];
        for (int b = 0; b < batchIds.size(); b++) {
            int[] ids = batchIds.get(b);
            for (int i = 0; i < ids.length; i++) {
                flat[b * maxLen + i] = ids[i];
            }
        }
        Tensor input = torch.tensor(flat, longOptions)
                .reshape(new long[]{batchIds.size(), maxLen});

        org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM m =
                (org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM) model;
        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                m.forwardBatched(input, rowOffset, pastKs, pastVs);
        input.close();
        forwardCount++;
        forwardTokens += (long) maxLen * batchIds.size();
        return r.logits();
    }

    @Override
    public void close() {
        // 模型由调用方持有，这里不释放
    }
}
