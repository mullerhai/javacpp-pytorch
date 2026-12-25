/*
 * ★ 预分配的稠密 KV cache（零拷贝增量解码）★
 *
 * <p><b>要解决的问题</b></p>
 *
 * <p>当前解码路径每生成一个 token 都要做 <b>112 次</b> {@code cat}：</p>
 * <pre>
 *   调用方:  for (l = 0..27) { pastK[l] = cat(pastK[l], newK[l]);  // 56 次
 *                        pastV[l] = cat(pastV[l], newV[l]); }        // 56 次
 *   注意力:  k = cat(pastK, k);  v = cat(pastV, v);                // 56 次
 *   ─────────────────────────────────────────────────────────────
 *   合计:   168 次 cat / token
 * </pre>
 *
 * <p>每次 {@code cat} 都要在 MPS 上<b>分配一个新 buffer</b>并把整个历史拷一遍。
 * 第 n 个 token 时单次要拷 n×16×128×2 字节；56 次叠加 ≈ 数百 MB 的纯拷贝，
 * 而模型权重才 1.2GB —— <b>拷贝量与算量同量级</b>。</p>
 *
 * <p>实测（MpsAllocBench）：单次 cat 0.16~0.83 ms，其中<b>分配开销</b>
 * 占 0.01~0.24 ms。放大到 56 次/token 就是 <b>0.6~14 ms/token</b> 的纯浪费。</p>
 *
 * <p><b>本类的做法</b></p>
 *
 * <p>预先分配 {@code [B, H, maxLen, D]} 的稠密 buffer，每步只做一次
 * {@code narrow(pos,1).copy_(new)}（原地写 1 个 token 的位置），
 * 读历史时用 {@code narrow(0, pos)} 取<b>视图</b>（零拷贝）。</p>
 *
 * <p>于是每 token：</p>
 * <ul>
 *   <li>不再有任何 {@code cat}；</li>
 *   <li>写入量从 O(n) 降到 O(1)（每层每方向只写 1 个 token）；</li>
 *   <li>分配次数从 168 降到 0（buffer 复用）。</li>
 * </ul>
 *
 * <p><b>内存代价</b>：预分配 maxLen 的空间。Qwen3-0.6B（28 层 × 16 头 × 128 维 × 2 B）
 * 在 maxLen=2048 时是 28×16×2048×128×2×2 = <b>470 MB</b>。
 * 这是一次性、可预算的；而 {@code cat} 方案每步都在制造垃圾。</p>
 *
 * <p><b>用法</b>：</p>
 * <pre>{@code
 *   DenseKvCache kv = new DenseKvCache(nLayer, nHeads, headDim, maxLen, device, dtype);
 *   CachedForwardResult r = model.forwardCached(ids, pos, kv.pastKView(pos), kv.pastVView(pos));
 *   kv.commit(r.newKs, r.newVs);   // 原地写进 buffer 并推进游标
 * }</pre>
 */
package org.bytedeco.pytorch.llm.kvcache;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * 预分配的稠密 KV cache —— 面向<b>单序列增量解码</b>的高吞吐路径。
 *
 * <p>与 {@link KvBufferCache} 的区别：</p>
 * <ul>
 *   <li>{@code KvBufferCache} 的布局是 {@code [layers, 2, ctx, width]}，
 *       面向「多 session 池」的场景，且每层每步要单独 select（view 操作多）；</li>
 *   <li>本类布局是 {@code [layers, heads, maxLen, dim]}（每层一个 K、一个 V），
 *       正好是 {@code forwardCached} 期望的 {@code pastK[l]} 形状，
 *       因此<b>零拷贝</b>地把视图交给注意力层。</li>
 * </ul>
 *
 * <p><b>线程安全</b>：单个实例只服务一个序列；跨序列请各建一个实例。</p>
 */
public final class DenseKvCache implements AutoCloseable {

    private final int numLayers;
    private final int numHeads;
    private final int headDim;
    private final TensorOptions options;

    /** K buffer: [numLayers, numHeads, maxLen, headDim]。 */
    private Tensor[] kBuffers;
    /** V buffer: [numLayers, numHeads, maxLen, headDim]。 */
    private Tensor[] vBuffers;

    /** 当前已写入的 token 数（= 有效历史长度）。 */
    private int position = 0;

    /** 当前容量（= buffer 的 maxLen）。 */
    private int maxLen;

    /** 是否允许自动扩容（默认开）。 */
    private boolean autoGrow = true;

    private boolean closed = false;

    /** 单步写入计数（性能遥测）。 */
    public final java.util.concurrent.atomic.LongAdder commitCount =
            new java.util.concurrent.atomic.LongAdder();
    public final java.util.concurrent.atomic.LongAdder tokensCommitted =
            new java.util.concurrent.atomic.LongAdder();

    public DenseKvCache(int numLayers, int numHeads, int headDim, int maxLen,
                        Device device,
                        org.bytedeco.pytorch.global.torch.ScalarType dtype) {
        if (numLayers <= 0 || numHeads <= 0 || headDim <= 0 || maxLen <= 0) {
            throw new IllegalArgumentException("all sizes must be > 0");
        }
        this.numLayers = numLayers;
        this.numHeads = numHeads;
        this.headDim = headDim;
        this.maxLen = maxLen;
        this.options = new TensorOptions(dtype).device(new DeviceOptional(device));

        this.kBuffers = new Tensor[numLayers];
        this.vBuffers = new Tensor[numLayers];
        long[] shape = {numHeads, maxLen, headDim};
        for (int l = 0; l < numLayers; l++) {
            // empty 而非 zeros：未写入槽位永不按历史长度读出（pastKView 只切 [0,position)），
            // 零初始化纯属浪费（SGLang 分页池同理懒清零）。
            kBuffers[l] = torch.empty(shape, options, new org.bytedeco.pytorch.MemoryFormatOptional());
            vBuffers[l] = torch.empty(shape, options, new org.bytedeco.pytorch.MemoryFormatOptional());
        }
    }

    /**
     * 扩容：把 maxLen 翻倍，并把已有历史搬过去。
     *
     * <p><b>为什么需要</b>：prompt 长度事先不可知（不同问题差很多），
     * 固定 maxLen 容易溢出。扩容是 O(n) 的一次性拷贝，但只在
     * 「容量真的不够」时发生（翻倍 ⇒ 每 log₂(n) 次才扩一次）。</p>
     *
     * <p>扩容后 <b>原有历史内容不变</b>，所以不影响正确性。</p>
     */
    private void grow(int needed) {
        int newMax = maxLen;
        while (newMax < needed) newMax *= 2;

        Tensor[] nk = new Tensor[numLayers];
        Tensor[] nv = new Tensor[numLayers];
        long[] shape = {numHeads, newMax, headDim};
        for (int l = 0; l < numLayers; l++) {
            nk[l] = torch.empty(shape, options, new org.bytedeco.pytorch.MemoryFormatOptional());
            nv[l] = torch.empty(shape, options, new org.bytedeco.pytorch.MemoryFormatOptional());
            // 把旧历史搬过去
            if (position > 0) {
                nk[l].narrow(1, 0, position).copy_(kBuffers[l].narrow(1, 0, position));
                nv[l].narrow(1, 0, position).copy_(vBuffers[l].narrow(1, 0, position));
            }
            try { kBuffers[l].close(); } catch (Throwable ignored) {}
            try { vBuffers[l].close(); } catch (Throwable ignored) {}
        }
        kBuffers = nk;
        vBuffers = nv;
        maxLen = newMax;
    }

    /** 关掉自动扩容（超出即抛异常）。 */
    public DenseKvCache withAutoGrow(boolean on) {
        this.autoGrow = on;
        return this;
    }

    /** 确保能再放 {@code n} 个 token。 */
    public void ensureCapacity(int n) {
        ensureOpen();
        if (n < 0) throw new IllegalArgumentException("n must be >= 0");
        if (position + n > maxLen) {
            if (!autoGrow) {
                throw new IllegalStateException("KV cache 溢出: position=" + position
                        + " + " + n + " > maxLen=" + maxLen);
            }
            grow(position + n);
        }
    }

    /** 用默认上下文长度 2048 构造。 */
    public static DenseKvCache create(int numLayers, int numHeads, int headDim,
                                      Device device,
                                      org.bytedeco.pytorch.global.torch.ScalarType dtype) {
        return new DenseKvCache(numLayers, numHeads, headDim, 2048, device, dtype);
    }

    public int position() { return position; }
    public int maxLen() { return maxLen; }
    public int numLayers() { return numLayers; }
    public int numHeads() { return numHeads; }
    public int headDim() { return headDim; }

    /**
     * 有效历史的 K 视图 {@code [numLayers][B=1, heads, position, dim]}。
     *
     * <p><b>是 view 不是拷贝</b> —— 零拷贝。</p>
     */
    public Tensor[] pastKView() {
        ensureOpen();
        Tensor[] out = new Tensor[numLayers];
        for (int l = 0; l < numLayers; l++) out[l] = pastKView(l);
        return out;
    }

    /** 单层有效历史视图 {@code [1, heads, position, dim]}（零拷贝；调用方用完须 close）。 */
    public Tensor pastKView(int layer) {
        ensureOpen();
        checkLayer(layer);
        Tensor narrowed = kBuffers[layer].narrow(1, 0, position);
        try { return narrowed.unsqueeze(0); } finally { narrowed.close(); }
    }

    public Tensor pastVView(int layer) {
        ensureOpen();
        checkLayer(layer);
        Tensor narrowed = vBuffers[layer].narrow(1, 0, position);
        try { return narrowed.unsqueeze(0); } finally { narrowed.close(); }
    }

    /** 单层整块 buffer 视图 {@code [1, heads, maxLen, dim]}（零拷贝；注意力原地写入用）。 */
    public Tensor rawKView(int layer) {
        ensureOpen(); checkLayer(layer);
        return kBuffers[layer].unsqueeze(0);
    }

    public Tensor rawVView(int layer) {
        ensureOpen(); checkLayer(layer);
        return vBuffers[layer].unsqueeze(0);
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("DenseKvCache closed");
    }
    private void checkLayer(int layer) {
        if (layer < 0 || layer >= numLayers) throw new IllegalArgumentException("layer out of range: " + layer);
    }

    /**
     * 整个 K buffer 的视图 {@code [numLayers][1, heads, maxLen, dim]}。
     *
     * <p><b>用途</b>：把这个视图传给 {@code forwardCached}，让注意力层
     * 识别出「预分配 buffer」（{@code size(2) > positionOffset}），
     * 从而走<b>原地写入</b>快路径，而不是 {@code cat}。</p>
     *
     * <p>注意这是 <b>view</b>，注意力层往里写就是写进我们的 buffer。</p>
     */
    public Tensor[] rawKViews() {
        ensureOpen();
        Tensor[] out = new Tensor[numLayers];
        for (int l = 0; l < numLayers; l++) out[l] = rawKView(l);
        return out;
    }

    /** 整个 V buffer 的视图（同 {@link #rawKViews()}）。 */
    public Tensor[] rawVViews() {
        ensureOpen();
        Tensor[] out = new Tensor[numLayers];
        for (int l = 0; l < numLayers; l++) out[l] = rawVView(l);
        return out;
    }

    /**
     * 推进游标（不写数据）。
     *
     * <p>用于「注意力层已经原地写好了新 K/V」的场景 ——
     * 此时只需把游标往前挪 {@code n} 个 token。</p>
     */
    public void advance(int n) {
        ensureOpen();
        if (n < 0) throw new IllegalArgumentException("n must be >= 0");
        ensureCapacity(n);
        position += n;
    }

    /** 回滚到指定长度（投机解码拒绝尾部时用；只移动游标，不清数据）。 */
    public void truncate(int newPosition) {
        ensureOpen();
        if (newPosition < 0 || newPosition > position) {
            throw new IllegalArgumentException("newPosition out of range: " + newPosition + " (position=" + position + ")");
        }
        position = newPosition;
    }

    public boolean isClosed() { return closed; }
    public long remainingCapacity() { return maxLen - position; }

    /** 有效历史的 V 视图（同 {@link #pastKView()}）。 */
    public Tensor[] pastVView() {
        ensureOpen();
        Tensor[] out = new Tensor[numLayers];
        for (int l = 0; l < numLayers; l++) out[l] = pastVView(l);
        return out;
    }

    /**
     * 把本步新产生的 K/V 写进 buffer 并推进游标。
     *
     * <p>写入量 = 每层每方向 1 个 token（O(1)），不是整个历史（O(n)）。</p>
     *
     * @param newKs 每层的新 K，形状 {@code [1, heads, T, dim]}
     * @param newVs 每层的新 V，形状 {@code [1, heads, T, dim]}
     */
    public void commit(Tensor[] newKs, Tensor[] newVs) {
        ensureOpen();
        if (newKs == null || newVs == null) {
            throw new IllegalArgumentException("newKs/newVs must be non-null");
        }
        if (newKs.length != numLayers || newVs.length != numLayers) {
            throw new IllegalArgumentException("layer count mismatch: expected " + numLayers
                    + " got K=" + newKs.length + " V=" + newVs.length);
        }
        long T = -1;
        for (int l = 0; l < numLayers; l++) {
            Tensor nk = newKs[l], nv = newVs[l];
            if (nk == null || !nk.defined() || nv == null || !nv.defined()) {
                throw new IllegalArgumentException("K/V layer " + l + " must be defined");
            }
            long t = tokenCount(nk);
            if (t != tokenCount(nv)) throw new IllegalArgumentException("K/V token count mismatch at layer " + l);
            if (T < 0) T = t;
            else if (t != T) throw new IllegalArgumentException("inconsistent T across layers: " + T + " vs " + t + " at layer " + l);
            checkHeadsDim(nk, l); checkHeadsDim(nv, l);
        }
        if (T <= 0) return;
        if (T > Integer.MAX_VALUE) throw new IllegalArgumentException("T too large: " + T);
        ensureCapacity((int) T);
        for (int l = 0; l < numLayers; l++) {
            Tensor ks = squeezeBatch(newKs[l]);
            Tensor vs = squeezeBatch(newVs[l]);
            Tensor kSlot = kBuffers[l].narrow(1, position, T);
            Tensor vSlot = vBuffers[l].narrow(1, position, T);
            try {
                kSlot.copy_(ks);
                vSlot.copy_(vs);
            } finally {
                kSlot.close(); vSlot.close();
                if (ks != newKs[l]) ks.close();
                if (vs != newVs[l]) vs.close();
            }
        }
        position += (int) T;
        commitCount.increment();
        tokensCommitted.add(T);
    }

    private static long tokenCount(Tensor t) {
        if (t.dim() == 4) return t.size(2);
        if (t.dim() == 3) return t.size(1);
        throw new IllegalArgumentException("K/V must be [1,H,T,D] or [H,T,D], got dim=" + t.dim());
    }
    private void checkHeadsDim(Tensor t, int layer) {
        long h = t.dim() == 4 ? t.size(1) : t.size(0);
        long d = t.dim() == 4 ? t.size(3) : t.size(2);
        if (h != numHeads || d != headDim) {
            throw new IllegalArgumentException("K/V shape mismatch at layer " + layer
                    + ": expected heads=" + numHeads + " dim=" + headDim + " got heads=" + h + " dim=" + d);
        }
        if (t.dim() == 4 && t.size(0) != 1) throw new IllegalArgumentException("batch must be 1, got " + t.size(0));
    }
    private static Tensor squeezeBatch(Tensor t) {
        return t.dim() == 4 ? t.squeeze(0) : t;
    }

    /** 重置游标（复用同一块内存，不重新分配）。 */
    public void rewind() { ensureOpen(); position = 0; }

    /** 清零并重置游标。 */
    public void clear() {
        ensureOpen();
        for (int l = 0; l < numLayers; l++) {
            kBuffers[l].zero_();
            vBuffers[l].zero_();
        }
        position = 0;
    }

    /** 已分配字节数（K + V），按真实元素大小计（bf16=2、fp32=4、fp64=8）。 */
    public long allocatedBytes() {
        long elem = 2L;
        try { if (kBuffers != null && kBuffers.length > 0 && kBuffers[0] != null) elem = kBuffers[0].element_size(); }
        catch (Throwable ignored) {}
        if (elem <= 0) elem = 2L;
        return (long) numLayers * 2L * numHeads * maxLen * headDim * elem;
    }

    /** 已写入字节数（K + V）。 */
    public long usedBytes() {
        long elem = 2L;
        try { if (kBuffers != null && kBuffers.length > 0 && kBuffers[0] != null) elem = kBuffers[0].element_size(); }
        catch (Throwable ignored) {}
        return (long) numLayers * 2L * numHeads * position * headDim * elem;
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        for (int l = 0; l < numLayers; l++) {
            try { if (kBuffers[l] != null) kBuffers[l].close(); } catch (Throwable ignored) {}
            try { if (vBuffers[l] != null) vBuffers[l].close(); } catch (Throwable ignored) {}
            if (kBuffers != null) kBuffers[l] = null;
            if (vBuffers != null) vBuffers[l] = null;
        }
    }

    @Override
    public String toString() {
        return "DenseKvCache{layers=" + numLayers + ", heads=" + numHeads
                + ", dim=" + headDim + ", pos=" + position + "/" + maxLen
                + ", alloc=" + (allocatedBytes() / (1024 * 1024)) + "MB}";
    }
}
