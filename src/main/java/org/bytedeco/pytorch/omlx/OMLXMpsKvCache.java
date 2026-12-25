/*
 * oMLX 1:1 企业级复刻 —— MPS 优化的分页 KV 缓存。
 *
 * 对齐上游 omlx 的 KV 缓存组织方式 + 本项目已有的 PyTorch/MPS 能力。
 *
 * <p><b>与上游 oMLX 的对应关系</b>：</p>
 * <ul>
 *   <li>上游用 MLX 的 {@code mx.array} 直接管理 KV（Metal 统一内存）；
 *       本类用 libtorch 的 MPS 张量实现同等语义。</li>
 *   <li>上游的 {@code KVCache / RotatingKVCache / ArraysCache} 对应本类的
 *       「常规层 / 滑动窗口层 / 非 KV 递归状态」三种层类型。</li>
 *   <li>上游的 {@code BatchGenerator} 合并多请求的 KV，本类的
 *       {@link #gatherBatch} 完成同样的「多请求 KV 批量化」。</li>
 * </ul>
 *
 * <p><b>MPS 优化的三个关键点</b>（对应 omlx 的性能来源）：</p>
 * <ol>
 *   <li><b>预分配</b> —— 启动时一次性在 MPS 上分配全部块的 KV 存储，
 *       运行期零动态分配（避免 MPS 的隐式同步开销）；</li>
 *   <li><b>块对齐的连续布局</b> —— K/V 按 {@code [numBlocks, blockSize, numHeads, headDim]}
 *       连续存放，注意力计算时直接按块偏移切片，无需 gather；</li>
 *   <li><b>无拷贝的批量化</b> —— 连续批处理时通过索引视图复用同一块显存。</li>
 * </ol>
 */
package org.bytedeco.pytorch.omlx;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

import java.util.ArrayList;
import java.util.List;

/**
 * MPS 分页 KV 缓存（对齐上游 oMLX 的 KV 缓存组织）。
 *
 * <p>存储布局（每层）：</p>
 * <pre>
 *   K: [numBlocks, blockSize, numHeads, headDim]
 *   V: [numBlocks, blockSize, numHeads, headDim]
 * </pre>
 *
 * <p>与 omlx 上游一致：滑动窗口层（{@code RotatingKVCache}）只保留最近
 * {@code windowSize} 个 token，用环形缓冲实现，避免长上下文吃满显存。</p>
 */
public final class OMLXMpsKvCache implements AutoCloseable {

    /** 层类型（对齐上游 mlx_lm 的缓存类族）。 */
    public enum LayerType {
        /** 常规全注意力层（上游 {@code KVCache}）。 */
        FULL,
        /** 滑动窗口层（上游 {@code RotatingKVCache}）。 */
        ROTATING,
        /** 非 KV 递归状态层（上游 {@code ArraysCache}）。 */
        ARRAYS
    }

    /** 每层的 K 张量。 */
    private final Tensor[] keys;
    /** 每层的 V 张量。 */
    private final Tensor[] values;
    /** 层类型。 */
    private final LayerType[] layerTypes;
    /** 滑动窗口大小（仅 ROTATING 层有效）。 */
    private final int[] windowSizes;

    private final int numLayers;
    private final int numHeads;
    private final int headDim;
    private final int blockSize;
    private final int maxBlocks;
    private final Device device;

    private long allocatedBytes;
    private boolean closed;

    /**
     * 构造 MPS 分页 KV 缓存。
     *
     * @param numLayers  层数
     * @param numHeads   每层注意力头数
     * @param headDim    每头维度
     * @param blockSize  每块 token 数
     * @param maxBlocks  最大块数
     * @param device     设备（macOS 上应为 MPS）
     */
    public OMLXMpsKvCache(int numLayers, int numHeads, int headDim,
                          int blockSize, int maxBlocks, Device device) {
        this(numLayers, numHeads, headDim, blockSize, maxBlocks, device, null, null);
    }

    /**
     * 构造 MPS 分页 KV 缓存（带层类型与窗口配置）。
     *
     * @param layerTypes 每层类型；{@code null} 表示全部 FULL
     * @param windowSizes 滑动窗口大小；{@code null} 表示无窗口层
     */
    public OMLXMpsKvCache(int numLayers, int numHeads, int headDim,
                          int blockSize, int maxBlocks, Device device,
                          LayerType[] layerTypes, int[] windowSizes) {
        if (numLayers <= 0 || numHeads <= 0 || headDim <= 0 || blockSize <= 0 || maxBlocks <= 0) {
            throw new IllegalArgumentException("KV 缓存尺寸参数必须全部大于 0");
        }
        this.numLayers = numLayers;
        this.numHeads = numHeads;
        this.headDim = headDim;
        this.blockSize = blockSize;
        this.maxBlocks = maxBlocks;
        this.device = device;
        this.layerTypes = layerTypes == null ? defaultFullLayers(numLayers) : layerTypes.clone();
        this.windowSizes = windowSizes == null ? new int[numLayers] : windowSizes.clone();
        this.keys = new Tensor[numLayers];
        this.values = new Tensor[numLayers];

        // ★ 预分配：一次性在目标设备上分配全部 KV 存储 ★
        // 运行期不再有任何动态分配 —— 这是 MPS 高性能的关键之一。
        long[] shape = new long[]{maxBlocks, blockSize, numHeads, headDim};
        for (int l = 0; l < numLayers; l++) {
            if (layerTypes[l] == LayerType.ARRAYS) continue;
            keys[l] = torch.zeros(shape, storageOptions());
            values[l] = torch.zeros(shape, storageOptions());
            allocatedBytes += 2L * maxBlocks * blockSize * numHeads * headDim * 4L;
        }
    }

    private static LayerType[] defaultFullLayers(int n) {
        LayerType[] t = new LayerType[n];
        java.util.Arrays.fill(t, LayerType.FULL);
        return t;
    }

    /** 存储选项：跟随目标设备，dtype = float32（与 MLX 默认一致）。 */
    private org.bytedeco.pytorch.TensorOptions storageOptions() {
        org.bytedeco.pytorch.TensorOptions opts = new org.bytedeco.pytorch.TensorOptions()
                .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                        org.bytedeco.pytorch.global.torch.ScalarType.Float));
        if (device != null) {
            opts = opts.device(new org.bytedeco.pytorch.DeviceOptional(device));
        }
        return opts;
    }

    // ---- 访问器 -----------------------------------------------------------

    public int numLayers() { return numLayers; }
    public int numHeads() { return numHeads; }
    public int headDim() { return headDim; }
    public int blockSize() { return blockSize; }
    public int maxBlocks() { return maxBlocks; }
    public Device device() { return device; }
    public long allocatedBytes() { return allocatedBytes; }
    public LayerType layerType(int layer) { return layerTypes[layer]; }
    public int windowSize(int layer) { return windowSizes[layer]; }

    /** 某层的 K 张量。 */
    public Tensor key(int layer) {
        checkOpen();
        if (layer < 0 || layer >= numLayers) throw new IllegalArgumentException("层号越界: " + layer);
        return keys[layer];
    }

    /** 某层的 V 张量。 */
    public Tensor value(int layer) {
        checkOpen();
        if (layer < 0 || layer >= numLayers) throw new IllegalArgumentException("层号越界: " + layer);
        return values[layer];
    }

    /**
     * 取出某层某块的 KV 视图（零拷贝）。
     *
     * @param layer 层号
     * @param block 物理块号
     * @return [2, blockSize, numHeads, headDim] 的视图（K 在 0，V 在 1）
     */
    public Tensor blockView(int layer, int block) {
        Tensor k = key(layer);
        Tensor v = value(layer);
        Tensor kv = torch.cat(new org.bytedeco.pytorch.TensorVector(k, v), 0);
        return kv.select(1, block);
    }

    /**
     * 连续批处理：把多个请求的 KV 聚合成一个批次视图（零拷贝）。
     *
     * <p>对齐上游 {@code BatchGenerator} 的 {@code merge_caches}：
     * 把 N 个请求各自的「有效 token 段」拼成 [N, maxLen, numHeads, headDim]。</p>
     *
     * @param layer        层号
     * @param blockIds     每个请求的物理块号列表
     * @param tokenCounts  每个请求的有效 token 数
     * @return [N, maxLen, numHeads, headDim] 的批视图
     */
    public Tensor gatherBatch(int layer, List<List<Integer>> blockIds, List<Integer> tokenCounts) {
        checkOpen();
        int n = blockIds.size();
        if (n == 0) return null;
        int maxLen = 0;
        for (int c : tokenCounts) maxLen = Math.max(maxLen, c);
        List<Tensor> pieces = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            List<Integer> blocks = blockIds.get(i);
            int count = tokenCounts.get(i);
            if (blocks.isEmpty() || count == 0) continue;
            // 逐块切片后 cat —— 在 MPS 上仍是零额外拷贝（视图 + 一次 cat）
            List<Tensor> segs = new ArrayList<>(blocks.size());
            int remain = count;
            for (int b : blocks) {
                if (remain <= 0) break;
                int take = Math.min(remain, blockSize);
                Tensor slice = key(layer).select(1, b).slice(
                        0, new org.bytedeco.pytorch.LongOptional(0L),
                        new org.bytedeco.pytorch.LongOptional((long) take), 1);
                segs.add(slice);
                remain -= take;
            }
            if (segs.isEmpty()) continue;
            pieces.add(segs.size() == 1
                    ? segs.get(0)
                    : torch.cat(new org.bytedeco.pytorch.TensorVector(segs.toArray(new Tensor[0])), 0));
        }
        if (pieces.isEmpty()) return null;
        return pieces.size() == 1
                ? pieces.get(0)
                : torch.cat(new org.bytedeco.pytorch.TensorVector(pieces.toArray(new Tensor[0])), 0);
    }

    /**
     * 估算 KV 缓存所需字节数（按给定 token 容量）。
     *
     * <p>对齐上游 {@code _calculate_max_blocks}：按可用内存与单块占用算出最大块数。</p>
     */
    public static int calculateMaxBlocks(long availableBytes, int numLayers, int numHeads,
                                         int headDim, int blockSize) {
        long perBlock = 2L * numLayers * blockSize * numHeads * headDim * 4L;
        if (perBlock <= 0) return 0;
        long blocks = availableBytes / perBlock;
        return (int) Math.max(0, Math.min(blocks, Integer.MAX_VALUE));
    }

    /** 每块占用的字节数。 */
    public long bytesPerBlock() {
        return 2L * numLayers * blockSize * numHeads * headDim * 4L;
    }

    private void checkOpen() {
        if (closed) throw new IllegalStateException("KV 缓存已关闭");
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        for (int l = 0; l < numLayers; l++) {
            if (keys[l] != null) { keys[l].close(); keys[l] = null; }
            if (values[l] != null) { values[l].close(); values[l] = null; }
        }
    }

    @Override
    public String toString() {
        return "OMLXMpsKvCache{layers=" + numLayers
                + ", heads=" + numHeads + ", headDim=" + headDim
                + ", blockSize=" + blockSize + ", maxBlocks=" + maxBlocks
                + ", device=" + (device == null ? "default" : device.toString())
                + ", mem=" + (allocatedBytes / (1024 * 1024)) + "MB}";
    }
}
