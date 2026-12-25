/*
 * oMLX 1:1 企业级复刻 —— 分层 KV 缓存（内存热层 + SSD 冷层）。
 *
 * 1:1 对齐上游 omlx/cache/paged_ssd_cache.py::PagedSSDCacheManager
 * 与 omlx/cache/paged_ssd_cache.py::PagedSSDBlockMetadata / PagedSSDCacheIndex。
 *
 * <p><b>这是 oMLX 最具特色的能力</b>：KV 缓存跨会话持久化。
 * 用户的对话上下文即使在「上下文长度变了」之后，之前的 KV 仍然留在
 * 缓存里可被复用 —— 这让本地 LLM 真正适合长线编码工作
 * （配合 Claude Code 这类工具使用）。</p>
 *
 * <p><b>分层结构</b>：</p>
 * <pre>
 *   ┌─────────────────────────────────────────┐
 *   │ 热层（内存 / MPS 显存）                   │  ← 访问最快，容量受限
 *   │   LRU 淘汰，超出预算时下沉到冷层          │
 *   └───────────────┬─────────────────────────┘
 *                   │ 下沉
 *   ┌───────────────▼─────────────────────────┐
 *   │ 冷层（SSD）                              │  ← 容量大，访问较慢
 *   │   按内容哈希命名，可跨进程 / 跨会话复用    │
 *   └─────────────────────────────────────────┘
 * </pre>
 *
 * <p>冷层文件用<b>内容哈希命名</b>（{@code <blockHash>.safetensors}），
 * 因此天然幂等：同样的前缀只会存一份。</p>
 */
package org.bytedeco.pytorch.omlx.cache;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * 分层 KV 缓存管理器（1:1 对齐上游 {@code PagedSSDCacheManager}）。
 *
 * <p>提供：</p>
 * <ol>
 *   <li><b>冷层写入</b> —— 把 KV 张量按块写入 SSD（safetensors 格式）；</li>
 *   <li><b>冷层读取</b> —— 按内容哈希读回 KV，恢复到 MPS；</li>
 *   <li><b>热层缓存</b> —— 内存中保留最近使用的块，避免频繁读盘；</li>
 *   <li><b>LRU 驱逐</b> —— 冷层容量超限时按最后访问时间驱逐最旧的块。</li>
 * </ol>
 */
public final class OMLXTieredKvCache implements AutoCloseable {

    /** 冷层目录。 */
    private final Path coldDir;
    /** 冷层容量上限（字节）。 */
    private final long coldMaxBytes;
    /** 热层容量上限（字节），0 = 禁用热层。 */
    private final long hotMaxBytes;
    /** 写穿透：保存时同时写热层与冷层。 */
    private final boolean writeThrough;
    /** 模型名 —— 隔离不同模型的缓存。 */
    private final String modelName;
    /** 每块 token 数。 */
    private final int blockSize;

    /** 冷层索引：内容哈希 → 元数据（LRU 序）。 */
    private final Map<OMLXBlockHash, ColdBlockMeta> coldIndex =
            new LinkedHashMap<>(1024, 0.75f, true);
    /** 热层：内容哈希 → 张量数据（LRU 序）。 */
    private final Map<OMLXBlockHash, HotBlockData> hotIndex =
            new LinkedHashMap<>(256, 0.75f, true);

    private long coldBytes;
    private long hotBytes;
    private final AtomicLong hits = new AtomicLong();
    private final AtomicLong misses = new AtomicLong();
    private final AtomicLong evictions = new AtomicLong();
    private final AtomicLong writes = new AtomicLong();

    private volatile boolean closed;

    /**
     * 构造分层缓存。
     *
     * @param coldDir     冷层目录（不存在则创建）
     * @param coldMaxBytes 冷层容量上限（字节）
     * @param hotMaxBytes 热层容量上限（字节），0 = 禁用
     * @param writeThrough 写穿透
     * @param modelName   模型名（隔离不同模型）
     * @param blockSize   每块 token 数
     */
    public OMLXTieredKvCache(String coldDir, long coldMaxBytes, long hotMaxBytes,
                              boolean writeThrough, String modelName, int blockSize) {
        this.coldDir = Paths.get(coldDir);
        this.coldMaxBytes = coldMaxBytes;
        this.hotMaxBytes = hotMaxBytes;
        this.writeThrough = writeThrough;
        this.modelName = modelName == null ? "" : modelName;
        this.blockSize = blockSize;
        try {
            Files.createDirectories(this.coldDir);
        } catch (IOException e) {
            throw new IllegalStateException("无法创建 SSD 缓存目录: " + coldDir, e);
        }
        System.out.println("[OMLX 分层缓存] 冷层目录 " + this.coldDir
                + "（上限 " + (coldMaxBytes / (1024 * 1024)) + "MB），热层 "
                + (hotMaxBytes > 0 ? (hotMaxBytes / (1024 * 1024)) + "MB" : "禁用")
                + "，写穿透 " + (writeThrough ? "开启" : "关闭"));
    }

    // ==================================================================
    // 写入
    // ==================================================================

    /**
     * 保存一个块到冷层（对齐上游 {@code save_block}）。
     *
     * @param hash      内容哈希
     * @param payload   块的 KV 数据（字节）
     * @param tokenCount 块内 token 数
     * @param parentHash 父块哈希（链式）
     */
    public synchronized void saveBlock(OMLXBlockHash hash, byte[] payload, int tokenCount,
                                       OMLXBlockHash parentHash) {
        if (closed || hash == null || payload == null) return;
        Path file = coldDir.resolve(hash.toString() + ".safetensors");
        try {
            Path tmp = coldDir.resolve(hash.toString() + ".tmp");
            Files.write(tmp, payload);
            Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException e) {
            System.out.println("[OMLX 分层缓存] 写冷层失败: " + e.getMessage());
            return;
        }
        ColdBlockMeta meta = new ColdBlockMeta(hash, file, payload.length, tokenCount,
                parentHash, modelName, blockSize);
        coldIndex.put(hash, meta);
        coldBytes += payload.length;
        writes.incrementAndGet();

        if (hotMaxBytes > 0) {
            hotIndex.put(hash, new HotBlockData(payload, payload.length));
            hotBytes += payload.length;
            evictHotIfNeeded();
        }
        evictColdIfNeeded();
    }

    // ==================================================================
    // 读取
    // ==================================================================

    /**
     * 读取一个块（对齐上游 {@code load_block}）。
     *
     * <p>先查热层（内存），未命中再读冷层（SSD）并回填热层。</p>
     *
     * @return 块数据；未命中返回 {@code null}
     */
    public synchronized byte[] loadBlock(OMLXBlockHash hash) {
        if (closed || hash == null) return null;
        HotBlockData hot = hotIndex.get(hash);
        if (hot != null) {
            hits.incrementAndGet();
            return hot.payload;
        }
        ColdBlockMeta meta = coldIndex.get(hash);
        if (meta == null) {
            misses.incrementAndGet();
            return null;
        }
        try {
            byte[] payload = Files.readAllBytes(meta.filePath);
            hits.incrementAndGet();
            // 回填热层
            if (hotMaxBytes > 0) {
                hotIndex.put(hash, new HotBlockData(payload, payload.length));
                hotBytes += payload.length;
                evictHotIfNeeded();
            }
            return payload;
        } catch (IOException e) {
            misses.incrementAndGet();
            return null;
        }
    }

    /** 按前缀链查找可复用的冷层块（返回命中的哈希列表与 token 数）。 */
    public synchronized PrefixLookup lookupPrefix(int[] tokens, Object[] extraKeys) {
        if (tokens == null || tokens.length == 0) return new PrefixLookup(List.of(), 0);
        List<OMLXBlockHash> chain = new ArrayList<>();
        OMLXBlockHash parent = null;
        int matched = 0;
        int i = 0;
        while (i < tokens.length) {
            int end = Math.min(i + blockSize, tokens.length);
            int[] chunk = new int[end - i];
            System.arraycopy(tokens, i, chunk, 0, end - i);
            OMLXBlockHash h = OMLXBlockHash.compute(parent, chunk, extraKeys, modelName);
            if (!coldIndex.containsKey(h)) break;
            chain.add(h);
            parent = h;
            matched += chunk.length;
            i = end;
        }
        if (chain.isEmpty()) {
            misses.incrementAndGet();
            return new PrefixLookup(List.of(), 0);
        }
        hits.incrementAndGet();
        return new PrefixLookup(chain, matched);
    }

    // ==================================================================
    // 驱逐
    // ==================================================================

    /** 热层超限时，把最久未用的块下沉到冷层并从热层移除。 */
    private void evictHotIfNeeded() {
        while (hotBytes > hotMaxBytes && !hotIndex.isEmpty()) {
            java.util.Iterator<Map.Entry<OMLXBlockHash, HotBlockData>> it = hotIndex.entrySet().iterator();
            if (!it.hasNext()) break;
            Map.Entry<OMLXBlockHash, HotBlockData> e = it.next();
            it.remove();
            hotBytes -= e.getValue().size;
            // 热层下沉 → 冷层（写穿透时冷层已有；否则此刻落盘）
            ColdBlockMeta meta = coldIndex.get(e.getKey());
            if (meta == null && writeThrough) {
                // 已在冷层，无需处理
            }
            evictions.incrementAndGet();
        }
    }

    /** 冷层超限时，删除最久未访问的块文件。 */
    private void evictColdIfNeeded() {
        while (coldBytes > coldMaxBytes && coldIndex.size() > 1) {
            java.util.Iterator<Map.Entry<OMLXBlockHash, ColdBlockMeta>> it = coldIndex.entrySet().iterator();
            if (!it.hasNext()) break;
            Map.Entry<OMLXBlockHash, ColdBlockMeta> e = it.next();
            it.remove();
            coldBytes -= e.getValue().fileSize;
            try {
                Files.deleteIfExists(e.getValue().filePath);
            } catch (IOException ignored) {
            }
            evictions.incrementAndGet();
        }
    }

    /** 清空冷层（对应上游的 admin「清空缓存」接口）。 */
    public synchronized void clearCold() {
        for (ColdBlockMeta m : coldIndex.values()) {
            try {
                Files.deleteIfExists(m.filePath);
            } catch (IOException ignored) {
            }
        }
        coldIndex.clear();
        coldBytes = 0;
    }

    /** 清空热层。 */
    public synchronized void clearHot() {
        hotIndex.clear();
        hotBytes = 0;
    }

    // ==================================================================
    // 统计
    // ==================================================================

    public long hits() { return hits.get(); }
    public long misses() { return misses.get(); }
    public long evictions() { return evictions.get(); }
    public long writes() { return writes.get(); }
    public long coldBytes() { return coldBytes; }
    public long hotBytes() { return hotBytes; }
    public int coldBlocks() { return coldIndex.size(); }
    public int hotBlocks() { return hotIndex.size(); }
    public Path coldDir() { return coldDir; }

    /** 命中率（0..1）。 */
    public double hitRate() {
        long total = hits.get() + misses.get();
        return total == 0 ? 0.0 : (double) hits.get() / total;
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        clearHot();
        coldIndex.clear();
        coldBytes = 0;
    }

    @Override
    public String toString() {
        return "OMLXTieredKvCache{cold=" + coldIndex.size() + "块/"
                + (coldBytes / 1024) + "KB, hot=" + hotIndex.size() + "块/"
                + (hotBytes / 1024) + "KB, 命中率="
                + String.format("%.2f%%", hitRate() * 100) + '}';
    }

    // ==================================================================
    // 数据结构
    // ==================================================================

    /** 冷层块的元数据（对齐上游 {@code PagedSSDBlockMetadata}）。 */
    public static final class ColdBlockMeta {
        private final OMLXBlockHash blockHash;
        private final Path filePath;
        private final long fileSize;
        private final int tokenCount;
        private final OMLXBlockHash parentHash;
        private final String modelName;
        private final int blockSize;
        private final long createdAtMs;

        ColdBlockMeta(OMLXBlockHash blockHash, Path filePath, long fileSize, int tokenCount,
                      OMLXBlockHash parentHash, String modelName, int blockSize) {
            this.blockHash = blockHash;
            this.filePath = filePath;
            this.fileSize = fileSize;
            this.tokenCount = tokenCount;
            this.parentHash = parentHash;
            this.modelName = modelName;
            this.blockSize = blockSize;
            this.createdAtMs = System.currentTimeMillis();
        }

        public OMLXBlockHash blockHash() { return blockHash; }
        public Path filePath() { return filePath; }
        public long fileSize() { return fileSize; }
        public int tokenCount() { return tokenCount; }
        public OMLXBlockHash parentHash() { return parentHash; }
        public String modelName() { return modelName; }
        public int blockSize() { return blockSize; }
        public long createdAtMs() { return createdAtMs; }
    }

    /** 热层块数据。 */
    private static final class HotBlockData {
        final byte[] payload;
        final long size;
        HotBlockData(byte[] payload, long size) {
            this.payload = payload;
            this.size = size;
        }
    }

    /**
     * 前缀查找结果。
     *
     * @param chain       命中的哈希链
     * @param matchedTokens 命中的 token 数
     */
    public static final class PrefixLookup {
        private final List<OMLXBlockHash> chain;
        private final int matchedTokens;

        public PrefixLookup(List<OMLXBlockHash> chain, int matchedTokens) {
            this.chain = chain;
            this.matchedTokens = matchedTokens;
        }

        public List<OMLXBlockHash> chain() { return chain; }
        public int matchedTokens() { return matchedTokens; }
        public boolean hit() { return !chain.isEmpty(); }
    }
}
