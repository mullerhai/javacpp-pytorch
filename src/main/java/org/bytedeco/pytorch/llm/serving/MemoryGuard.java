package org.bytedeco.pytorch.llm.serving;

import org.bytedeco.javacpp.Pointer;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.TimeUnit;

/**
 * 推理 / 训练期的内存护栏。
 *
 * <p><b>为什么需要它</b></p>
 *
 * <p>JavaCPP 自带一个物理内存守卫：每次分配原生内存前检查
 * {@link Pointer#physicalBytes()}，超过 {@link Pointer#maxPhysicalBytes()}
 * 就抛 {@code OutOfMemoryError: Physical memory usage is too high}。
 * 守卫阈值默认是 <b>JVM 最大堆的 4 倍</b>，所以只调小 {@code -Xmx}
 * 并不能避免 OOM —— 堆小了阈值也跟着变小，但真正吃内存的是原生侧
 * （libtorch 张量、MPS 统一内存）。</p>
 *
 * <p><b>守卫看不见 MPS</b></p>
 *
 * <p>在 macOS 上 {@code Pointer.physicalBytes()} 走 {@code task_info → phys_footprint}，
 * <b>只统计进程自身的物理占用</b>。而 MPS / Metal 的分配走 {@code IOAccelerator}
 * 统一内存路径，<b>不计入 phys_footprint</b>。实测（16G Mac，small 模型预训练）：</p>
 *
 * <pre>
 *   JavaCPP physicalBytes  = 349 MB    ← 只看到 Java 堆 + libtorch 张量
 *   系统真正可用            = 809 MB → 82 MB   ← Metal 吃掉 ~700MB，JavaCPP 看不见
 * </pre>
 *
 * <p>结果：守卫<b>永远不会触发</b>，进程被 macOS 的 jetsam 直接 SIGKILL
 * （exit 137），连异常都抛不出来。</p>
 *
 * <p><b>availablePhysicalBytes 又太悲观</b></p>
 *
 * <p>{@code Pointer.availablePhysicalBytes()} 走 {@code host_statistics} 的
 * {@code free_count}，<b>只算真正空闲的页</b>。而 macOS 会把空闲内存全拿去当文件缓存
 * （体现为 {@code Pages inactive}），于是 {@code free_count} 会假性地接近 0 ——
 * 实测系统明明有 10.5G 可用，JavaCPP 却报 110MB。</p>
 *
 * <p><b>结论</b>：判断内存压力必须用
 * {@code free + speculative + inactive + purgeable}（inactive 是可回收的）。</p>
 *
 * <p><b>本类的职责</b></p>
 *
 * <ol>
 *   <li>给出<b>真实的可用内存</b>（macOS 用 {@code vm_stat}，其他平台用 JavaCPP）。</li>
 *   <li>判定「该不该继续」—— 内存吃紧时主动跳过 batch，而不是硬扛到被系统杀掉。</li>
 *   <li>OOM 后恢复 —— 捕获 {@code OutOfMemoryError} 后清梯度 + {@code emptyCache()}，
 *       让训练能跳过坏 batch 继续跑（对应 Python 的 {@code oom_retry_batch}）。</li>
 * </ol>
 */
public final class MemoryGuard {

    private MemoryGuard() { }

    /**
     * 系统真实可用内存的警戒线（占机器总内存的比例）。
     *
     * <p>默认 3%：16G 机器上约 490MB。</p>
     *
     * <p>为什么不是更小：macOS 会把空闲内存当文件缓存，可用量本身就有波动；
     * 阈值太紧会误伤正常训练（表现为大量 batch 被跳过，吞吐暴跌）。
     * 也不是更大：macOS 的 jetsam 会在物理内存耗尽时直接 SIGKILL，
     * 留给进程的反应窗口很窄。</p>
     *
     * <p>可用环境变量 {@code SCALALLM_MEM_AVAILABLE_RATIO} 覆盖。</p>
     */
    public static final double AVAILABLE_RATIO_LIMIT =
            envDouble("SCALALLM_MEM_AVAILABLE_RATIO", 0.03);

    /**
     * JavaCPP 守卫阈值的警戒线（占用比例）。
     *
     * <p>默认 95%：再往上就要触发 {@code Physical memory usage is too high} 了。</p>
     *
     * <p>可用环境变量 {@code SCALALLM_MEM_THRESHOLD_RATIO} 覆盖。</p>
     */
    public static final double THRESHOLD_RATIO_LIMIT =
            envDouble("SCALALLM_MEM_THRESHOLD_RATIO", 0.95);

    /** macOS {@code vm_stat} 的页大小（字节）。首次探测后缓存。 */
    private static volatile long pageSize = 4096L;

    /** 上次读取 {@code vm_stat} 的时间戳（纳秒）。 */
    private static volatile long lastProbeNanos = 0L;

    /** 上次探测到的可用内存（字节）。 */
    private static volatile long lastAvailable = -1L;

    /**
     * {@code vm_stat} 的最小重查间隔（毫秒）。
     *
     * <p>{@code vm_stat} 要 fork 一个进程，开销不小；训练循环每个 batch 都问一次太贵，
     * 所以缓存 2 秒。</p>
     */
    private static final long PROBE_INTERVAL_MILLIS = 2000L;

    /**
     * 内存状况快照。
     */
    public static final class Status {
        /** JavaCPP 视角的「进程已用物理内存」（<b>不含</b> MPS/Metal）。 */
        public final long physicalBytes;
        /** JavaCPP 守卫阈值；0 表示未启用。 */
        public final long maxPhysicalBytes;
        /** 系统<b>真实</b>可用内存（含可回收的文件缓存）。 */
        public final long availablePhysicalBytes;
        /** 机器物理内存总量。 */
        public final long totalPhysicalBytes;

        public Status(long physicalBytes, long maxPhysicalBytes,
                      long availablePhysicalBytes, long totalPhysicalBytes) {
            this.physicalBytes = physicalBytes;
            this.maxPhysicalBytes = maxPhysicalBytes;
            this.availablePhysicalBytes = availablePhysicalBytes;
            this.totalPhysicalBytes = totalPhysicalBytes;
        }

        /**
         * 系统可用内存占机器总量的比例。
         *
         * <p>这是<b>最可靠的压力指标</b> —— 它能看见 MPS/Metal 的分配。</p>
         */
        public double availableRatio() {
            return totalPhysicalBytes <= 0 ? 1.0
                    : (double) availablePhysicalBytes / (double) totalPhysicalBytes;
        }

        /**
         * JavaCPP 守卫阈值的占用比例。
         *
         * <p>&gt; 1.0 说明下一次原生分配就会抛 OOM。</p>
         */
        public double thresholdRatio() {
            return maxPhysicalBytes <= 0 ? 0.0
                    : (double) physicalBytes / (double) maxPhysicalBytes;
        }

        /**
         * 是否已经处于危险区。
         *
         * <p><b>主判据是系统真实可用内存</b>（能看见 MPS/Metal 分配）。
         * JavaCPP 阈值比例作为<b>另一个独立触发条件</b>：当它超过上限时，
         * 说明原生分配本身也快撑爆了。</p>
         *
         * <p>两个条件是<b>或</b>关系而不是「与」，因为它们各自都能独立致命：</p>
         * <ul>
         *   <li>系统可用内存低 → 可能被 jetsam 杀掉（exit 137，连异常都没有）；</li>
         *   <li>JavaCPP 阈值超了 → 下一次原生分配直接抛 OOM。</li>
         * </ul>
         *
         * <p>之所以不能只看 JavaCPP 阈值：在 MPS 上 {@code physicalBytes} 走
         * {@code task_info → phys_footprint}，<b>看不见 Metal 的分配</b>，
         * 所以它永远低于阈值，守卫形同虚设。</p>
         */
        public boolean isDangerous() {
            return isDangerous(AVAILABLE_RATIO_LIMIT, THRESHOLD_RATIO_LIMIT);
        }

        /** 带自定义阈值的是否危险判定。 */
        public boolean isDangerous(double availableRatioLimit, double thresholdRatioLimit) {
            return availableRatio() <= availableRatioLimit || thresholdRatio() >= thresholdRatioLimit;
        }

        /** 一行摘要（用于日志）。 */
        public String summary() {
            double used = physicalBytes / 1048576.0;
            double avail = availablePhysicalBytes / 1048576.0;
            double total = totalPhysicalBytes / 1048576.0;
            String limit = maxPhysicalBytes <= 0 ? "无"
                    : String.format("%.0fMB", maxPhysicalBytes / 1048576.0);
            return String.format(
                    "进程已用 %.0fMB | 真实可用 %.0fMB / %.0fMB | 守卫上限 %s",
                    used, avail, total, limit);
        }
    }

    // ---- macOS 可用内存探测（vm_stat）-------------------------------------

    /**
     * 读取 macOS 的<b>真实</b>可用内存。
     *
     * <p>用 {@code free + speculative + inactive + purgeable} 四个计数之和：</p>
     * <ul>
     *   <li>{@code free} —— 真正空闲的页；</li>
     *   <li>{@code speculative} —— 已预读但未验证的页；</li>
     *   <li>{@code inactive} —— 文件缓存页（<b>可回收</b>，这才是 macOS 上真正的大头）；</li>
     *   <li>{@code purgeable} —— 可清除的页。</li>
     * </ul>
     *
     * <p>只用 {@code free}（JavaCPP 的做法）会严重低估可用内存：
     * macOS 会主动把空闲内存拿去做文件缓存，{@code free} 因此长期接近 0。</p>
     *
     * @return 可用字节数；探测失败返回 -1。
     */
    private static long macAvailableBytes() {
        Process proc = null;
        try {
            proc = new ProcessBuilder("vm_stat").redirectErrorStream(true).start();
            BufferedReader reader = new BufferedReader(
                    new InputStreamReader(proc.getInputStream(), StandardCharsets.UTF_8));
            long free = 0L, spec = 0L, inactive = 0L, purge = 0L;
            long page = 4096L;
            try {
                String line = reader.readLine();
                while (line != null) {
                    if (line.startsWith("Mach Virtual Memory Statistics")) {
                        // 形如 "Mach Virtual Memory Statistics: (page size of 16384 bytes)"
                        int idx = line.indexOf("page size of ");
                        if (idx >= 0) {
                            String rest = line.substring(idx + "page size of ".length());
                            StringBuilder digits = new StringBuilder();
                            for (int i = 0; i < rest.length() && Character.isDigit(rest.charAt(i)); i++) {
                                digits.append(rest.charAt(i));
                            }
                            if (digits.length() > 0) page = Long.parseLong(digits.toString());
                        }
                    } else if (line.startsWith("Pages free")) {
                        free = countOf(line);
                    } else if (line.startsWith("Pages speculative")) {
                        spec = countOf(line);
                    } else if (line.startsWith("Pages inactive")) {
                        inactive = countOf(line);
                    } else if (line.startsWith("Pages purgeable")) {
                        purge = countOf(line);
                    }
                    line = reader.readLine();
                }
            } finally {
                reader.close();
            }
            pageSize = page;
            return (free + spec + inactive + purge) * page;
        } catch (Throwable t) {
            return -1L;
        } finally {
            if (proc != null) proc.destroy();
        }
    }

    /**
     * 从 {@code vm_stat} 的一行里抽出计数值。
     *
     * <p>形如 {@code "Pages free:                                   687270."}</p>
     */
    private static long countOf(String line) {
        int idx = line.indexOf(':');
        if (idx < 0) return 0L;
        String rest = line.substring(idx + 1).trim();
        StringBuilder digits = new StringBuilder();
        for (int i = 0; i < rest.length() && Character.isDigit(rest.charAt(i)); i++) {
            digits.append(rest.charAt(i));
        }
        return digits.length() == 0 ? 0L : Long.parseLong(digits.toString());
    }

    /**
     * 读取当前内存状况。
     */
    public static Status status() {
        try {
            long total = Pointer.totalPhysicalBytes();
            long maxPhys = Pointer.maxPhysicalBytes();
            long used = Pointer.physicalBytes();

            // 真实可用内存：macOS 用 vm_stat（含可回收的文件缓存），
            // 其他平台退回 JavaCPP 的 availablePhysicalBytes。
            long available;
            if (isMac()) {
                long now = System.nanoTime();
                long cached = lastAvailable;
                if (cached < 0 || now - lastProbeNanos >= PROBE_INTERVAL_MILLIS * 1000000L) {
                    long v = macAvailableBytes();
                    if (v >= 0) {
                        cached = v;
                        lastAvailable = v;
                        lastProbeNanos = now;
                    }
                }
                available = cached >= 0 ? cached : Pointer.availablePhysicalBytes();
            } else {
                available = Pointer.availablePhysicalBytes();
            }
            return new Status(used, maxPhys, available, total);
        } catch (Throwable t) {
            return new Status(0L, 0L, 0L, 0L);
        }
    }

    /** 是否是 macOS。{@code vm_stat} 只在 macOS 上存在。 */
    public static boolean isMac() {
        String os = System.getProperty("os.name", "").toLowerCase();
        return os.contains("mac") || os.contains("darwin");
    }

    /** 人类可读的内存摘要。 */
    public static String summary() {
        return status().summary();
    }

    /** 是否处于内存危险区。 */
    public static boolean isDangerous() {
        return status().isDangerous();
    }

    /**
     * 主动回收内存。
     *
     * <p>依次做四件事：</p>
     * <ol>
     *   <li>{@code torch.emptyCache()} —— 释放 MPS / CUDA 的分配器缓存。
     *       <b>这一步是 MPS 上的关键</b>：Metal 的 buffer 只有走分配器缓存的
     *       释放路径才会真正回到系统。</li>
     *   <li>{@code System.gc()} —— 触发 Java 侧回收，让 JavaCPP 的 deallocator 线程
     *       有机会把原生内存还给系统。</li>
     *   <li>{@code Pointer.trimMemory()} —— 让 libtorch 收缩自己的分配器缓存。</li>
     *   <li>短暂 sleep —— 给 deallocator 线程时间完成释放。</li>
     * </ol>
     *
     * @param full 是否做完整回收（含 {@code System.gc()} 和 sleep）。
     *             <b>定期回收时传 false</b> —— 只清空 MPS 分配器缓存就够了，
     *             {@code System.gc()} 是全堆 STW，代价大（实测吞吐从 3000 tok/s
     *             掉到 483 tok/s），而真正需要还给系统的是 Metal buffer，不是 Java 堆。
     */
    public static void releaseMemory(boolean full) {
        try {
            org.bytedeco.pytorch.global.torch.emptyCache();
        } catch (Throwable ignored) { }
        if (full) {
            try { System.gc(); } catch (Throwable ignored) { }
            try { Pointer.trimMemory(); } catch (Throwable ignored) { }
            try { Thread.sleep(100); } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
    }

    /** 完整回收（含 {@code System.gc()}）。 */
    public static void releaseMemory() {
        releaseMemory(true);
    }

    /**
     * 判断一个异常是不是「内存不足」。
     *
     * <p>覆盖四类来源：</p>
     * <ul>
     *   <li>JavaCPP 守卫：{@code OutOfMemoryError: Physical memory usage is too high}；</li>
     *   <li>JVM 堆：{@code OutOfMemoryError: Java heap space}；</li>
     *   <li><b>PyTorch MPS 分配器</b>：
     *       {@code RuntimeException: MPS backend out of memory
     *       (MPS allocated: 7.06 GiB, ... max allowed: 7.10 GiB)}；</li>
     *   <li><b>MPS 命令缓冲区</b>：{@code MPS command buffer execution failed: Insufficient Memory}；</li>
     *   <li>系统层：{@code Cannot allocate memory} / {@code Out of memory}。</li>
     * </ul>
     */
    public static boolean isOutOfMemory(Throwable t) {
        if (t == null) return false;
        if (t instanceof OutOfMemoryError) return true;
        String msg = t.getMessage();
        if (msg == null) return false;
        return msg.contains("Physical memory usage is too high")
                || msg.contains("Java heap space")
                || msg.contains("Cannot allocate memory")
                || msg.contains("Out of memory")
                || msg.contains("MPS backend out of memory")
                || msg.contains("Insufficient Memory")
                || msg.contains("MPS command buffer execution failed");
    }

    /**
     * 把异常链一路翻到底，找 OOM。
     *
     * <p>JavaCPP 抛的 OOM 有时会被包在别的异常里，所以要沿 {@code getCause} 递归查找。</p>
     *
     * @return 找到的 OOM；没有则 {@code null}。
     */
    public static OutOfMemoryError findOutOfMemory(Throwable t) {
        Throwable cur = t;
        int depth = 0;
        while (cur != null && depth < 10) {
            if (cur instanceof OutOfMemoryError) return (OutOfMemoryError) cur;
            cur = cur.getCause();
            depth++;
        }
        return null;
    }

    private static double envDouble(String key, double fallback) {
        try {
            String v = System.getenv(key);
            if (v != null && !v.isEmpty()) return Double.parseDouble(v.trim());
        } catch (Throwable ignored) { }
        return fallback;
    }
}
