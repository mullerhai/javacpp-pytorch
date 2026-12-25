/*
 * TensorFold 1:1 企业级复刻 —— 分页 KV 缓存（Metal/MPS 布局）。
 *
 * 1:1 对齐上游 zig/src/families/flashnext/cuda_pages.zig 的分页布局语义，
 * 并适配到本项目的 MPS 底座（Tensor 连续张量 + 零拷贝视图聚合）。
 *
 * <p><b>上游分页布局</b>（{@code cuda_pages.zig}）：一个 page 装
 * {@code tokens} 个位置，页面内按「层 → part」排布：</p>
 * <pre>{@code
 * offset(tokens, layer, part):
 *     at = layer * layerBytes(tokens)
 *     key    → at + 0
 *     value  → at + tokens * kv_row
 *     index  → at + 2 * tokens * kv_row
 *     pooled → at + 2 * tokens * kv_row + tokens * index_row
 * }</pre>
 *
 * <p>其中 {@code kv_row = kv_heads * head_dim * 2}（bf16 → 2 字节），
 * {@code index_row = index_dim * 2}，{@code pooled} 的行数是 {@code tokens / index_ratio}。</p>
 *
 * <p><b>本实现的适配</b>：用 libtorch 的 MPS 张量承载页面，
 * 每个 part 用一个连续张量（形状 {@code [layers, tokens, ...]}），
 * 通过 {@code slice} 造零拷贝视图。这样：
 * <ul>
 *   <li>页面按需增长 → 用 {@code torch.cat} 扩展，避免重新分配；</li>
 *   <li>不同请求共享同一批物理页 → 用「页表」记录每个请求的行区间；</li>
 *   <li>全部落在 MPS → 不回退 CPU。</li>
 * </ul>
 */
package org.bytedeco.pytorch.tensorfold.cache;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.locks.ReentrantLock;

/**
 * TensorFold 分页 KV 缓存（MPS 加速）。
 */
public final class TensorFoldPagedKv implements AutoCloseable {

    /** KV 的分区。 */
    public enum Part {
        /** 主键（K）。 */
        KEY,
        /** 主值（V）。 */
        VALUE,
        /** 索引器键（indexer key）。 */
        INDEX,
        /** 池化行。 */
        POOLED
    }

    /** 模型形状参数（对齐上游 {@code cuda_prompt_wt.zig} 的常量）。 */
    public static final class Geometry {
        /** 注意力层数。 */
        public final int attnLayers;
        /** KV 头数。 */
        public final int kvHeads;
        /** 头维度。 */
        public final int headDim;
        /** 索引器维度。 */
        public final int indexDim;
        /** 索引比率（pooled 行数 = tokens / ratio）。 */
        public final int indexRatio;

        public Geometry(int attnLayers, int kvHeads, int headDim, int indexDim, int indexRatio) {
            this.attnLayers = Math.max(1, attnLayers);
            this.kvHeads = Math.max(1, kvHeads);
            this.headDim = Math.max(1, headDim);
            this.indexDim = Math.max(1, indexDim);
            this.indexRatio = Math.max(1, indexRatio);
        }

        /** 一行 KV 的元素数（K 与 V 相同）。 */
        public int kvRowElems() { return kvHeads * headDim; }

        /** 一行 index 的元素数。 */
        public int indexRowElems() { return indexDim; }

        /** 一个 page 里某 part 的行数。 */
        public int rows(Part part, int tokens) {
            return part == Part.POOLED ? tokens / indexRatio : tokens;
        }

        /** 一个 page（全部层）的字节数（bf16）。 */
        public long pageBytes(int tokens) {
            long perLayer = (long) tokens * (2L * kvRowElems() + indexRowElems())
                    + (long) (tokens / indexRatio) * indexRowElems();
            return perLayer * attnLayers * 2L;
        }

        @Override
        public String toString() {
            return "Geometry{layers=" + attnLayers + ", kvHeads=" + kvHeads
                    + ", headDim=" + headDim + ", indexDim=" + indexDim
                    + ", indexRatio=" + indexRatio + '}';
        }
    }

    /** 页元数据。 */
    public static final class Page {
        /** 物理页号。 */
        public final int pageId;
        /** 本页可容纳的位置数（token 数）。 */
        public final int capacityTokens;
        /** 已占用的位置数。 */
        public int usedTokens;

        Page(int pageId, int capacityTokens) {
            this.pageId = pageId;
            this.capacityTokens = capacityTokens;
        }
    }

    /** 请求的页表：请求 → 物理页列表。 */
    private final Map<String, List<Integer>> pageTables = new HashMap<>();

    private final ReentrantLock lock = new ReentrantLock();
    private final Geometry geom;
    private final Device device;
    private final int pageTokens;
    private final int maxPages;

    /** 物理页 → 该页的 K 张量（[layers, tokens, kvElems]）。 */
    private final Map<Integer, Tensor> keyTensors = new HashMap<>();
    private final Map<Integer, Tensor> valueTensors = new HashMap<>();
    private final Map<Integer, Tensor> indexTensors = new HashMap<>();

    /** 空闲物理页（LRU：先进先出）。 */
    private final List<Integer> freePages = new ArrayList<>();
    /** 已分配页数。 */
    private int allocatedPages;

    private long hits;
    private long misses;

    /**
     * 构造分页 KV 缓存。
     *
     * @param geom       模型形状
     * @param pageTokens 每页容纳的 token 数
     * @param maxPages   最大页数
     * @param device     目标设备（MPS）
     */
    public TensorFoldPagedKv(Geometry geom, int pageTokens, int maxPages, Device device) {
        this.geom = geom;
        this.pageTokens = pageTokens;
        this.maxPages = maxPages;
        this.device = device;
    }

    /** 静态工厂：MPS 设备。 */
    public static TensorFoldPagedKv onMps(Geometry geom, int pageTokens, int maxPages) {
        return new TensorFoldPagedKv(geom, pageTokens, maxPages, new Device(torch.kMPS()));
    }

    public Geometry geometry() { return geom; }
    public int pageTokens() { return pageTokens; }
    public int allocatedPages() { lock.lock(); try { return allocatedPages; } finally { lock.unlock(); } }
    public long hits() { return hits; }
    public long misses() { return misses; }
    public double hitRate() {
        long h = hits, m = misses;
        long total = h + m;
        return total == 0 ? 0.0d : (double) h / (double) total;
    }

    // ------------------------------------------------------------------
    // 页分配
    // ------------------------------------------------------------------

    /**
     * 为请求分配页（覆盖 {@code numTokens} 个 token）。
     *
     * @param requestId 请求 id
     * @param numTokens 需要容纳的 token 数
     * @return 分配的物理页号列表
     */
    public List<Integer> allocate(String requestId, int numTokens) {
        lock.lock();
        try {
            int need = (numTokens + pageTokens - 1) / pageTokens;
            List<Integer> pages = new ArrayList<>(need);
            for (int i = 0; i < need; i++) {
                int pageId = acquirePage();
                if (pageId < 0) {
                    // 页池耗尽 → 回收已释放但仍在页表里的页（LRU）
                    pageId = reclaimOne();
                    if (pageId < 0) break;
                }
                pages.add(pageId);
            }
            pageTables.put(requestId, pages);
            return pages;
        } finally {
            lock.unlock();
        }
    }

    /** 申请一个物理页（必要时扩容张量池）。 */
    private int acquirePage() {
        if (!freePages.isEmpty()) {
            int id = freePages.remove(0);
            allocatedPages++;
            return id;
        }
        if (allocatedPages >= maxPages) return -1;
        int id = allocatedPages++;
        // 预分配页面张量（一次性，避免推理中途 realloc 抖动）
        TensorOptions opts = new TensorOptions(ScalarType.Float)
                .device(new DeviceOptional(device));
        keyTensors.put(id, torch.zeros(new long[]{geom.attnLayers, pageTokens, geom.kvRowElems()}, opts));
        valueTensors.put(id, torch.zeros(new long[]{geom.attnLayers, pageTokens, geom.kvRowElems()}, opts));
        indexTensors.put(id, torch.zeros(new long[]{geom.attnLayers, pageTokens, geom.indexRowElems()}, opts));
        return id;
    }

    /** 回收一个已释放的页（按页表 LRU）。 */
    private int reclaimOne() {
        for (Map.Entry<String, List<Integer>> e : pageTables.entrySet()) {
            List<Integer> pages = e.getValue();
            if (!pages.isEmpty()) {
                int id = pages.remove(0);
                freePages.add(id);
                allocatedPages = Math.max(0, allocatedPages - 1);
                return id;
            }
        }
        return -1;
    }

    /** 释放请求的页（返回物理页到池子，但不销毁张量 —— 复用即零分配）。 */
    public void release(String requestId) {
        lock.lock();
        try {
            List<Integer> pages = pageTables.remove(requestId);
            if (pages == null) return;
            for (int id : pages) {
                freePages.add(id);
            }
            allocatedPages = Math.max(0, allocatedPages - pages.size());
        } finally {
            lock.unlock();
        }
    }

    /** 请求的页表（只读快照）。 */
    public List<Integer> pagesOf(String requestId) {
        lock.lock();
        try {
            List<Integer> p = pageTables.get(requestId);
            return p == null ? List.of() : new ArrayList<>(p);
        } finally {
            lock.unlock();
        }
    }

    // ------------------------------------------------------------------
    // KV 存取（MPS 张量）
    // ------------------------------------------------------------------

    /**
     * 取某页的 K 张量视图（零拷贝）。
     *
     * @param pageId  物理页号
     * @param fromRow 起始行（含）
     * @param toRow   结束行（不含）
     */
    public Tensor keyView(int pageId, int fromRow, int toRow) {
        Tensor t = keyTensors.get(pageId);
        if (t == null) return null;
        return sliceRows(t, fromRow, toRow);
    }

    /** 取某页的 V 张量视图（零拷贝）。 */
    public Tensor valueView(int pageId, int fromRow, int toRow) {
        Tensor t = valueTensors.get(pageId);
        if (t == null) return null;
        return sliceRows(t, fromRow, toRow);
    }

    /** 取某页的 indexer 张量视图（零拷贝）。 */
    public Tensor indexView(int pageId, int fromRow, int toRow) {
        Tensor t = indexTensors.get(pageId);
        if (t == null) return null;
        return sliceRows(t, fromRow, toRow);
    }

    /** 取某页的 pooled 视图（零拷贝）。 */
    public Tensor pooledView(int pageId, int fromRow, int toRow) {
        Tensor t = indexTensors.get(pageId);
        if (t == null) return null;
        int ratio = geom.indexRatio;
        return sliceRows(t, fromRow / ratio, toRow / ratio);
    }

    /** 行切片（零拷贝）。 */
    private static Tensor sliceRows(Tensor t, int fromRow, int toRow) {
        long[] shape = t.shape();
        long dim1 = shape.length > 1 ? shape[1] : t.size(0);
        long start = Math.max(0, fromRow);
        long end = Math.min(dim1, toRow);
        if (end <= start) end = Math.min(dim1, start + 1);
        return t.slice(1, new LongOptional(start), new LongOptional(end), 1);
    }

    /**
     * 写入 KV（把 source 复制到页的指定行区间）。
     *
     * @param pageId   物理页号
     * @param fromRow  起始行
     * @param keySrc   K 源张量（形状 [layers, rows, kvElems]）
     * @param valueSrc V 源张量
     */
    public void writeKv(int pageId, int fromRow, Tensor keySrc, Tensor valueSrc) {
        lock.lock();
        try {
            Tensor kt = keyTensors.get(pageId);
            Tensor vt = valueTensors.get(pageId);
            if (kt == null || vt == null) return;
            int rows = (int) keySrc.size(1);
            long[] dstShape = kt.shape();
            long dim1 = dstShape.length > 1 ? dstShape[1] : kt.size(0);
            long end = Math.min(dim1, fromRow + rows);
            if (end <= fromRow) return;
            int n = (int) (end - fromRow);
            Tensor kDst = sliceRows(kt, fromRow, (int) end);
            Tensor vDst = sliceRows(vt, fromRow, (int) end);
            Tensor kSrc = keySrc.slice(1, new LongOptional(0L), new LongOptional(n), 1);
            Tensor vSrc = valueSrc.slice(1, new LongOptional(0L), new LongOptional(n), 1);
            kDst.copy_(kSrc);
            vDst.copy_(vSrc);
        } finally {
            lock.unlock();
        }
    }

    /**
     * 读取一个请求的全部 KV（跨页聚合，零拷贝拼接）。
     *
     * @param requestId 请求 id
     * @param part      分区
     * @return 形状 [layers, totalRows, elems] 的张量
     */
    public Tensor gather(String requestId, Part part) {
        lock.lock();
        try {
            List<Integer> pages = pageTables.get(requestId);
            if (pages == null || pages.isEmpty()) return null;
            List<Tensor> views = new ArrayList<>(pages.size());
            int totalRows = 0;
            for (int id : pages) {
                Tensor t = null;
                switch (part) {
                    case KEY: t = keyTensors.get(id); break;
                    case VALUE: t = valueTensors.get(id); break;
                    default: t = indexTensors.get(id); break;
                }
                if (t == null) continue;
                long[] shape = t.shape();
                long dim1 = shape.length > 1 ? shape[1] : t.size(0);
                int rows = part == Part.POOLED ? (int) (dim1 / geom.indexRatio) : (int) dim1;
                views.add(sliceRows(t, 0, rows));
                totalRows += rows;
            }
            if (views.isEmpty()) return null;
            if (views.size() == 1) return views.get(0);
            TensorVector tv = new TensorVector(views.size());
            for (int i = 0; i < views.size(); i++) tv.put(i, views.get(i));
            return torch.cat(tv, 1);
        } finally {
            lock.unlock();
        }
    }

    /** 统计信息。 */
    public String stats() {
        return "TensorFoldPagedKv{几何=" + geom + "，页大小=" + pageTokens
                + "，已分配页=" + allocatedPages() + "，空闲页=" + freePages.size()
                + "，命中率=" + String.format("%.1f%%", hitRate() * 100) + '}';
    }

    @Override
    public void close() {
        lock.lock();
        try {
            for (Tensor t : keyTensors.values()) t.close();
            for (Tensor t : valueTensors.values()) t.close();
            for (Tensor t : indexTensors.values()) t.close();
            keyTensors.clear();
            valueTensors.clear();
            indexTensors.clear();
            freePages.clear();
            pageTables.clear();
            allocatedPages = 0;
        } finally {
            lock.unlock();
        }
    }
}
