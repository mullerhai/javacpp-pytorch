/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.vllm.cache;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;

/**
 * <b>KV Cache 分层存储（KV Offload）</b>。
 *
 * <p>对齐 vLLM v1 的 {@code vllm/v1/kv_offload/}（CPU / FS / 分层 tiering）：</p>
 *
 * <p>KV Cache 分三层：</p>
 * <table border="1">
 *   <caption>KV Cache 三层</caption>
 *   <tr><th>层</th><th>介质</th><th>容量</th><th>延迟</th><th>用途</th></tr>
 *   <tr><td>GPU</td><td>显存（MPS/Metal）</td><td>小（受显存限制）</td><td>最低</td><td>活跃请求</td></tr>
 *   <tr><td>CPU</td><td>主内存</td><td>中</td><td>低</td><td>被换出的块</td></tr>
 *   <tr><td>DISK</td><td>SSD 文件</td><td>大</td><td>较高</td><td>冷数据 / 跨会话复用</td></tr>
 * </table>
 *
 * <p>这解决的是「百万并发」的硬约束：<b>显存装不下百万请求的 KV</b>。
 * 把冷块下沉到 CPU/磁盘，显存只保留活跃块，就能支撑远超显存容量的并发。</p>
 *
 * <p><b>块句柄</b>：{@link BlockHandle} 用「层号 + 块号」定位一个块，
 * 并记录它当前在哪一层（GPU/CPU/DISK），从而实现按需上取下沉。</p>
 *
 * <p><b>线程安全</b>：全部方法线程安全。</p>
 */
public final class KVCacheOffloader implements AutoCloseable {

    /** 存储层级。 */
    public enum Tier {
        /** 显存层（最快，容量最小）。 */
        GPU(0),
        /** 主内存层。 */
        CPU(1),
        /** 磁盘层。 */
        DISK(2);

        private final int level;

        Tier(int level) {
            this.level = level;
        }

        public int level() { return level; }
    }

    /** 块句柄：定位一个 KV 块。 */
    public static final class BlockHandle {
        final int layerIdx;
        final int blockIdx;
        final long nbytes;
        Tier tier;

        BlockHandle(int layerIdx, int blockIdx, long nbytes, Tier tier) {
            this.layerIdx = layerIdx;
            this.blockIdx = blockIdx;
            this.nbytes = nbytes;
            this.tier = tier;
        }

        /** 创建块句柄。 */
        public static BlockHandle create(int layerIdx, int blockIdx, long nbytes) {
            return new BlockHandle(layerIdx, blockIdx, nbytes, Tier.GPU);
        }

        /** 创建块句柄（指定初始层级）。 */
        public static BlockHandle create(int layerIdx, int blockIdx, long nbytes, Tier tier) {
            return new BlockHandle(layerIdx, blockIdx, nbytes, tier);
        }

        public int layerIdx() { return layerIdx; }
        public int blockIdx() { return blockIdx; }
        public long nbytes() { return nbytes; }
        public Tier tier() { return tier; }

        @Override
        public String toString() {
            return "Block{层=" + layerIdx + ", 块=" + blockIdx
                    + ", 大小=" + nbytes + "B, 层级=" + tier + "}";
        }
    }

    /** offload 统计。 */
    public static final class OffloadMetrics {
        private final AtomicLong gpuToCpu = new AtomicLong();
        private final AtomicLong cpuToGpu = new AtomicLong();
        private final AtomicLong cpuToDisk = new AtomicLong();
        private final AtomicLong diskToCpu = new AtomicLong();
        private final AtomicLong diskToGpu = new AtomicLong();
        private final AtomicLong bytesWritten = new AtomicLong();
        private final AtomicLong bytesRead = new AtomicLong();

        public long gpuToCpu() { return gpuToCpu.get(); }
        public long cpuToGpu() { return cpuToGpu.get(); }
        public long cpuToDisk() { return cpuToDisk.get(); }
        public long diskToCpu() { return diskToCpu.get(); }
        public long diskToGpu() { return diskToGpu.get(); }
        public long bytesWritten() { return bytesWritten.get(); }
        public long bytesRead() { return bytesRead.get(); }

        @Override
        public String toString() {
            return String.format(
                "GPU→CPU=%d CPU→GPU=%d CPU→DISK=%d DISK→CPU=%d DISK→GPU=%d 写=%dB 读=%dB",
                gpuToCpu.get(), cpuToGpu.get(), cpuToDisk.get(),
                diskToCpu.get(), diskToGpu.get(),
                bytesWritten.get(), bytesRead.get());
        }
    }

    /** CPU 层：主内存里的块存储。 */
    private final Map<String, byte[]> cpuTier = new LinkedHashMap<>();
    /** DISK 层：文件偏移 → 大小。 */
    private final Map<String, Long> diskIndex = new LinkedHashMap<>();
    private Path diskDir;

    private final long cpuCapacityBytes;
    private final long diskCapacityBytes;
    private final ReentrantLock lock = new ReentrantLock();
    private final OffloadMetrics metrics = new OffloadMetrics();
    private long cpuUsedBytes;
    private long diskUsedBytes;
    private boolean closed;

    /** 只用 CPU + 内存（不落盘）。 */
    public KVCacheOffloader(long cpuCapacityBytes) {
        this(cpuCapacityBytes, 0L, null);
    }

    /**
     * 构造三层存储。
     *
     * @param cpuCapacityBytes CPU 层容量上限（字节），&lt;=0 表示不限
     * @param diskCapacityBytes 磁盘层容量上限（字节），&lt;=0 表示不限
     * @param diskDir 磁盘层目录（null 表示不启用磁盘层）
     */
    public KVCacheOffloader(long cpuCapacityBytes, long diskCapacityBytes, Path diskDir) {
        this.cpuCapacityBytes = cpuCapacityBytes;
        this.diskCapacityBytes = diskCapacityBytes;
        this.diskDir = diskDir;
        if (diskDir != null) {
            try {
                Files.createDirectories(diskDir);
            } catch (IOException e) {
                throw new IllegalStateException("无法创建磁盘层目录 " + diskDir, e);
            }
        }
    }

    public OffloadMetrics metrics() { return metrics; }

    public long cpuUsedBytes() { lock.lock(); try { return cpuUsedBytes; } finally { lock.unlock(); } }
    public long diskUsedBytes() { lock.lock(); try { return diskUsedBytes; } finally { lock.unlock(); } }

    private static String key(BlockHandle h) {
        return h.layerIdx + ":" + h.blockIdx;
    }

    /**
     * 把 GPU 上的块下沉到 CPU 层。
     *
     * @return 是否成功（容量不足时返回 false，调用方应改走磁盘层）
     */
    public boolean offloadToCpu(BlockHandle h, byte[] data) {
        if (h == null || data == null) return false;
        lock.lock();
        try {
            if (cpuCapacityBytes > 0 && cpuUsedBytes + data.length > cpuCapacityBytes) {
                evictCpuIfNeeded(data.length);
                if (cpuUsedBytes + data.length > cpuCapacityBytes) return false;
            }
            String k = key(h);
            byte[] old = cpuTier.put(k, data);
            if (old != null) cpuUsedBytes -= old.length;
            cpuUsedBytes += data.length;
            h.tier = Tier.CPU;
            metrics.gpuToCpu.incrementAndGet();
            metrics.bytesWritten.addAndGet(data.length);
            return true;
        } finally {
            lock.unlock();
        }
    }

    /**
     * 把块从 CPU 层下沉到磁盘层。
     *
     * @return 是否成功
     */
    public boolean offloadToDisk(BlockHandle h, byte[] data) {
        if (h == null || data == null || diskDir == null) return false;
        lock.lock();
        try {
            if (diskCapacityBytes > 0 && diskUsedBytes + data.length > diskCapacityBytes) {
                return false;
            }
            String file = diskFileName(h);
            Path p = diskDir.resolve(file);
            try (FileChannel ch = FileChannel.open(p, StandardOpenOption.CREATE,
                    StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING)) {
                ByteBuffer buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
                while (buf.hasRemaining()) ch.write(buf);
            } catch (IOException e) {
                throw new IllegalStateException("写磁盘层失败: " + p, e);
            }
            diskIndex.put(key(h), (long) data.length);
            diskUsedBytes += data.length;
            h.tier = Tier.DISK;
            metrics.cpuToDisk.incrementAndGet();
            metrics.bytesWritten.addAndGet(data.length);
            return true;
        } finally {
            lock.unlock();
        }
    }

    private String diskFileName(BlockHandle h) {
        return "L" + h.layerIdx + "_B" + h.blockIdx + ".kv";
    }

    /**
     * 把块取回 GPU（若在 CPU/磁盘层则先上取）。
     *
     * @return 块数据；不在存储中返回 null
     */
    public byte[] loadToGpu(BlockHandle h) {
        if (h == null) return null;
        lock.lock();
        try {
            String k = key(h);
            byte[] data = cpuTier.get(k);
            if (data != null) {
                h.tier = Tier.GPU;
                metrics.cpuToGpu.incrementAndGet();
                metrics.bytesRead.addAndGet(data.length);
                return data;
            }
            Long len = diskIndex.get(k);
            if (len != null && diskDir != null) {
                Path p = diskDir.resolve(diskFileName(h));
                try (FileChannel ch = FileChannel.open(p, StandardOpenOption.READ)) {
                    ByteBuffer buf = ByteBuffer.allocate(len.intValue()).order(ByteOrder.LITTLE_ENDIAN);
                    while (buf.hasRemaining() && ch.read(buf) > 0) { }
                    data = buf.array();
                    h.tier = Tier.GPU;
                    metrics.diskToGpu.incrementAndGet();
                    metrics.bytesRead.addAndGet(data.length);
                    return data;
                } catch (IOException e) {
                    throw new IllegalStateException("读磁盘层失败: " + p, e);
                }
            }
            return null;
        } finally {
            lock.unlock();
        }
    }

    /** 从磁盘取回 CPU 层（不解压到 GPU）。 */
    public byte[] loadToCpu(BlockHandle h) {
        if (h == null) return null;
        lock.lock();
        try {
            String k = key(h);
            byte[] data = cpuTier.get(k);
            if (data != null) {
                // 已在 CPU 层，但层级标记可能已被上取操作改成 GPU，
                // 这里显式纠正回 CPU 层，保持句柄状态与实际存储位置一致。
                h.tier = Tier.CPU;
                return data;
            }
            Long len = diskIndex.get(k);
            if (len != null && diskDir != null) {
                Path p = diskDir.resolve(diskFileName(h));
                try (FileChannel ch = FileChannel.open(p, StandardOpenOption.READ)) {
                    ByteBuffer buf = ByteBuffer.allocate(len.intValue()).order(ByteOrder.LITTLE_ENDIAN);
                    while (buf.hasRemaining() && ch.read(buf) > 0) { }
                    data = buf.array();
                    cpuTier.put(k, data);
                    cpuUsedBytes += data.length;
                    h.tier = Tier.CPU;
                    metrics.diskToCpu.incrementAndGet();
                    metrics.bytesRead.addAndGet(data.length);
                    return data;
                } catch (IOException e) {
                    throw new IllegalStateException("读磁盘层失败: " + p, e);
                }
            }
            return null;
        } finally {
            lock.unlock();
        }
    }

    /** 删除一个块的所有层级副本。 */
    public void remove(BlockHandle h) {
        if (h == null) return;
        lock.lock();
        try {
            String k = key(h);
            byte[] old = cpuTier.remove(k);
            if (old != null) cpuUsedBytes -= old.length;
            Long len = diskIndex.remove(k);
            if (len != null) {
                diskUsedBytes -= len;
                if (diskDir != null) {
                    try {
                        Files.deleteIfExists(diskDir.resolve(diskFileName(h)));
                    } catch (IOException ignored) { }
                }
            }
            h.tier = Tier.GPU;
        } finally {
            lock.unlock();
        }
    }

    private void evictCpuIfNeeded(long need) {
        // LRU 淘汰：LinkedHashMap 的插入顺序即访问顺序（需 accessOrder=true）
        java.util.Iterator<Map.Entry<String, byte[]>> it = cpuTier.entrySet().iterator();
        while (it.hasNext() && cpuUsedBytes + need > cpuCapacityBytes) {
            Map.Entry<String, byte[]> e = it.next();
            cpuUsedBytes -= e.getValue().length;
            it.remove();
        }
    }

    /** 当前各层块数。 */
    public Map<String, Object> stats() {
        lock.lock();
        try {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("cpuBlocks", cpuTier.size());
            m.put("diskBlocks", diskIndex.size());
            m.put("cpuBytes", cpuUsedBytes);
            m.put("diskBytes", diskUsedBytes);
            m.put("cpuCapacity", cpuCapacityBytes);
            m.put("diskCapacity", diskCapacityBytes);
            m.put("metrics", metrics.toString());
            return m;
        } finally {
            lock.unlock();
        }
    }

    @Override
    public void close() {
        lock.lock();
        try {
            closed = true;
            cpuTier.clear();
            cpuUsedBytes = 0;
            if (diskDir != null) {
                try (java.util.stream.Stream<Path> s = Files.list(diskDir)) {
                    s.forEach(p -> { try { Files.deleteIfExists(p); } catch (IOException ignored) { } });
                } catch (IOException ignored) { }
            }
            diskIndex.clear();
            diskUsedBytes = 0;
        } finally {
            lock.unlock();
        }
    }
}
