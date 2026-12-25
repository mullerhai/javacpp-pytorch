/*
 * Strata 1:1 企业级复刻 —— 分层 KV 存储（内存热层 + SSD 冷层）。
 *
 * 对齐上游 src/core/ 的分层推理设计：SSD 冷层 → GPU 热层。
 *
 * <p><b>上游的分层动机</b>：上游的引擎在 SSD-only 的 paged 模式下，
 * GPU 不存 KV —— 所有 KV 都在分页 SSD 上，GPU 只算「当前窗口」，
 * 冷数据按需读入。这让超大上下文成为可能。</p>
 *
 * <p><b>本实现的适配</b>：</p>
 * <ul>
 *   <li><b>热层</b>：MPS 张量（显存），承载活跃的 KV 块；</li>
 *   <li><b>冷层</b>：本地 SSD 上的 safetensors 文件（按内容哈希命名），
 *       原子落盘（写临时文件 + rename），避免半写文件；</li>
 *   <li><b>写穿透</b>：热层淘汰时立即落盘到冷层；</li>
 *   <li><b>两级 LRU</b>：热层满 → 淘汰到冷层；冷层满 → 删最老的。</li>
 * </ul>
 */
package org.bytedeco.pytorch.strata.cache;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Strata 分层 KV 存储（内存热层 + SSD 冷层）。
 */
public final class StrataTieredKv implements AutoCloseable {

    /** 热层中的一个 KV 块。 */
    public static final class Block {
        /** 内容哈希（文件名）。 */
        public final String hash;
        /** K 张量（热层）。 */
        public Tensor key;
        /** V 张量（热层）。 */
        public Tensor value;
        /** 已占用的 token 数。 */
        public int tokens;
        /** 最后访问时刻。 */
        public long lastAccess;

        Block(String hash) { this.hash = hash; }
    }

    private final Path coldDir;
    private final Device device;
    private final TensorOptions options;
    private final int maxHotBlocks;
    private final long maxColdBytes;

    private final ReentrantLock lock = new ReentrantLock();
    /** 热层：accessOrder 的 LRU。 */
    private final LinkedHashMap<String, Block> hot;
    /** 冷层索引：哈希 → 字节数。 */
    private final LinkedHashMap<String, Long> cold = new LinkedHashMap<>(256, 0.75f, true);

    private long hotBytes;
    private long coldBytes;
    private long hits;
    private long misses;
    private long writes;
    private long reads;

    /**
     * 构造分层 KV 存储。
     *
     * @param coldDir     冷层目录（不存在则创建）
     * @param maxHotBlocks 热层最大块数
     * @param maxColdBytes 冷层最大字节数
     * @param device      设备（MPS）
     */
    public StrataTieredKv(Path coldDir, int maxHotBlocks, long maxColdBytes, Device device)
            throws IOException {
        this.coldDir = coldDir;
        this.maxHotBlocks = Math.max(1, maxHotBlocks);
        this.maxColdBytes = Math.max(0, maxColdBytes);
        this.device = device;
        this.options = new TensorOptions(ScalarType.Float).device(new DeviceOptional(device));
        Files.createDirectories(coldDir);
        this.hot = new LinkedHashMap<>(64, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<String, Block> eldest) {
                return size() > maxHotBlocks;
            }
        };
    }

    /** 静态工厂：MPS 设备。 */
    public static StrataTieredKv onMps(Path coldDir, int maxHotBlocks, long maxColdBytes)
            throws IOException {
        return new StrataTieredKv(coldDir, maxHotBlocks, maxColdBytes, new Device(torch.kMPS()));
    }

    // ------------------------------------------------------------------
    // 存取
    // ------------------------------------------------------------------

    /**
     * 写入一个 KV 块（写穿透到热层）。
     *
     * @param hash 内容哈希
     * @param key  K 张量
     * @param value V 张量
     * @param tokens token 数
     */
    public void put(String hash, Tensor key, Tensor value, int tokens) {
        lock.lock();
        try {
            Block b = hot.get(hash);
            if (b == null) {
                b = new Block(hash);
                hot.put(hash, b);
            } else {
                if (b.key != null) { b.key.close(); b.key = null; }
                if (b.value != null) { b.value.close(); b.value = null; }
            }
            b.key = key;
            b.value = value;
            b.tokens = tokens;
            b.lastAccess = System.nanoTime();
            hotBytes += (long) key.numel() * 4 + (long) value.numel() * 4;
            evictHotIfNeeded();
        } finally {
            lock.unlock();
        }
    }

    /**
     * 读取一个 KV 块（热层命中直接返回；冷层则读回并提升到热层）。
     *
     * @return 命中返回块（块里的张量为热层张量）；未命中返回 null
     */
    public Block get(String hash) {
        lock.lock();
        try {
            Block b = hot.get(hash);
            if (b != null) {
                hits++;
                b.lastAccess = System.nanoTime();
                return b;
            }
            misses++;
            Path f = coldDir.resolve(hash + ".safetensors");
            if (!Files.exists(f)) return null;
            try {
                // 冷层读回（safetensors 格式）
                java.util.Map<String, Tensor> tensors =
                        org.bytedeco.pytorch.data.safetensors.SafeTensors.loadFile(f.toFile());
                Tensor srcKey = tensors.get("key");
                Tensor srcValue = tensors.get("value");
                if (srcKey == null || srcValue == null) return null;
                Tensor key = srcKey.to(device, ScalarType.Float);
                Tensor value = srcValue.to(device, ScalarType.Float);
                reads++;
                Block nb = new Block(hash);
                nb.key = key;
                nb.value = value;
                nb.tokens = (int) (key.size(0) / Math.max(1, key.size(1)));
                nb.lastAccess = System.nanoTime();
                hot.put(hash, nb);
                hotBytes += (long) key.numel() * 4 + (long) value.numel() * 4;
                evictHotIfNeeded();
                return nb;
            } catch (Exception e) {
                return null;
            }
        } finally {
            lock.unlock();
        }
    }

    /** 是否有这个块（热层或冷层）。 */
    public boolean contains(String hash) {
        lock.lock();
        try {
            if (hot.containsKey(hash)) return true;
            return Files.exists(coldDir.resolve(hash + ".safetensors"));
        } finally {
            lock.unlock();
        }
    }

    // ------------------------------------------------------------------
    // 驱逐
    // ------------------------------------------------------------------

    /** 热层满了 → 淘汰到冷层（写穿透）。 */
    private void evictHotIfNeeded() {
        while (hot.size() > maxHotBlocks) {
            String oldest = null;
            for (String k : hot.keySet()) { oldest = k; break; }
            if (oldest == null) break;
            Block b = hot.remove(oldest);
            spillToCold(b);
        }
    }

    /** 把块落盘到冷层。 */
    private void spillToCold(Block b) {
        if (b == null || b.key == null) return;
        hotBytes -= (long) b.key.numel() * 4 + (long) b.value.numel() * 4;
        try {
            Path target = coldDir.resolve(b.hash + ".safetensors");
            Path tmp = coldDir.resolve(b.hash + ".safetensors.tmp");
            java.util.Map<String, Tensor> tensors = new java.util.LinkedHashMap<>();
            tensors.put("key", b.key);
            tensors.put("value", b.value);
            org.bytedeco.pytorch.data.safetensors.SafeTensors.save(tensors, tmp.toFile());
            // 原子替换
            Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING);
            writes++;
            long size = Files.size(target);
            cold.put(b.hash, size);
            coldBytes += size;
            evictColdIfNeeded();
        } catch (Exception e) {
            // 落盘失败 → 丢弃该块（内存里已经没有它了）
        } finally {
            if (b.key != null) b.key.close();
            if (b.value != null) b.value.close();
            b.key = null;
            b.value = null;
        }
    }

    /** 冷层满了 → 删最老的文件。 */
    private void evictColdIfNeeded() {
        while (maxColdBytes > 0 && coldBytes > maxColdBytes && !cold.isEmpty()) {
            String oldest = cold.keySet().iterator().next();
            Long size = cold.remove(oldest);
            if (size != null) coldBytes -= size;
            try {
                Files.deleteIfExists(coldDir.resolve(oldest + ".safetensors"));
            } catch (IOException ignored) {
            }
        }
    }

    /** 把热层的全部块落盘（关停时调用）。 */
    public void flush() {
        lock.lock();
        try {
            List<Block> all = new ArrayList<>(hot.values());
            hot.clear();
            hotBytes = 0;
            for (Block b : all) spillToCold(b);
        } finally {
            lock.unlock();
        }
    }

    // ------------------------------------------------------------------
    // 统计
    // ------------------------------------------------------------------

    public long hits() { return hits; }
    public long misses() { return misses; }
    public double hitRate() {
        long t = hits + misses;
        return t == 0 ? 0.0d : (double) hits / (double) t;
    }
    public long coldWrites() { return writes; }
    public long coldReads() { return reads; }
    public int hotBlocks() { lock.lock(); try { return hot.size(); } finally { lock.unlock(); } }
    public int coldBlocks() { lock.lock(); try { return cold.size(); } finally { lock.unlock(); } }
    public long hotBytes() { lock.lock(); try { return hotBytes; } finally { lock.unlock(); } }
    public long coldBytes() { lock.lock(); try { return coldBytes; } finally { lock.unlock(); } }
    public Path coldDir() { return coldDir; }

    @Override
    public void close() {
        lock.lock();
        try {
            for (Block b : hot.values()) {
                if (b.key != null) b.key.close();
                if (b.value != null) b.value.close();
            }
            hot.clear();
            cold.clear();
        } finally {
            lock.unlock();
        }
    }
}
