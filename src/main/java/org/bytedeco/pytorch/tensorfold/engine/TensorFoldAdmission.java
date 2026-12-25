/*
 * TensorFold 1:1 企业级复刻 —— 请求准入控制器。
 *
 * 1:1 对齐上游 zig/src/server/request_admission.zig。
 *
 * <p>上游提供「可选开启」的准入控制，四种限额：</p>
 * <ol>
 *   <li>{@code max_inflight} —— 全局在途上限；</li>
 *   <li>{@code max_inflight_per_key} —— 单个 API key 的在途上限；</li>
 *   <li>{@code requests_per_second} —— 每秒请求数（令牌桶）；</li>
 *   <li>principal 槽位容量（{@code principal_capacity = 128}）。</li>
 * </ol>
 *
 * <p>令牌桶用「整数纳秒额度」实现（上游 {@code Slot.available/replenish}），
 * 额度按 {@code rate}（个/秒）随时间补充，桶容量 {@code burst * 1e9}。</p>
 */
package org.bytedeco.pytorch.tensorfold.engine;

import java.util.Arrays;
import java.util.concurrent.locks.ReentrantLock;

/**
 * TensorFold 请求准入控制器（1:1 对齐上游 {@code request_admission.Controller}）。
 *
 * <p><b>上游语义要点</b>：</p>
 * <ul>
 *   <li>所有限额全为 0（默认）→ 完全不启用，不计数也不拒绝；</li>
 *   <li>principal 槽位用「常量时间比较」匹配（防时序侧信道）；</li>
 *   <li>令牌桶额度是单调时钟上的整数纳秒额度，补信用「缺失额度 / 速率」向上取整；</li>
 *   <li>拒绝时返回 {@code retry_after_s}（HTTP 429 + Retry-After）。</li>
 * </ul>
 */
public final class TensorFoldAdmission implements AutoCloseable {

    /** 上游 {@code max_limit = 128}。 */
    public static final int MAX_LIMIT = 128;
    /** 上游 {@code principal_capacity = 128}。 */
    public static final int PRINCIPAL_CAPACITY = 128;
    /** 上游 {@code max_rate = 100_000}。 */
    public static final int MAX_RATE = 100_000;
    /** 每秒纳秒数。 */
    private static final long NS_PER_SEC = 1_000_000_000L;

    /** 拒绝原因（对齐上游 {@code Reason}）。 */
    public enum Reason {
        /** 全局在途超限。 */
        GLOBAL_LIMIT,
        /** 单 key 在途超限。 */
        KEY_LIMIT,
        /** principal 槽位耗尽。 */
        PRINCIPAL_CAPACITY,
        /** 速率超限。 */
        RATE_LIMIT
    }

    /** 拒绝结果（对齐上游 {@code Refusal}）。 */
    public static final class Refusal {
        private final Reason reason;
        private final int retryAfterSeconds;

        Refusal(Reason reason, int retryAfterSeconds) {
            this.reason = reason;
            this.retryAfterSeconds = retryAfterSeconds;
        }

        public Reason reason() { return reason; }
        public int retryAfterSeconds() { return retryAfterSeconds; }

        /** 上游 {@code code(reason)}。 */
        public String code() {
            switch (reason) {
                case GLOBAL_LIMIT: return "max_inflight_exceeded";
                case KEY_LIMIT: return "max_inflight_per_key_exceeded";
                case PRINCIPAL_CAPACITY: return "admission_capacity_exceeded";
                default: return "requests_per_second_exceeded";
            }
        }

        /** 上游 {@code message(reason)}。 */
        public String message() {
            switch (reason) {
                case GLOBAL_LIMIT:
                    return "too many model requests in progress; retry after a request finishes";
                case KEY_LIMIT:
                    return "too many model requests in progress for this API key; retry after a request finishes";
                case PRINCIPAL_CAPACITY:
                    return "request admission capacity reached; retry after the indicated interval";
                default:
                    return "model request rate exceeded for this API key; retry after the indicated interval";
            }
        }

        @Override
        public String toString() {
            return "[TF 准入拒绝] " + code() + "（" + reason + "），retry_after=" + retryAfterSeconds + "s";
        }
    }

    /** 准入凭证（对齐上游 {@code Lease}）—— 用完必须 {@link #release()}。 */
    public static final class Lease implements AutoCloseable {
        private final TensorFoldAdmission owner;
        private final int slot;
        private boolean released;

        Lease(TensorFoldAdmission owner, int slot) {
            this.owner = owner;
            this.slot = slot;
        }

        @Override
        public void close() { release(); }

        /** 释放在途名额（幂等）。 */
        public void release() {
            if (released) return;
            released = true;
            owner.releaseSlot(slot);
        }
    }

    /** 准入结果。 */
    public static final class Result {
        private final Lease lease;
        private final Refusal refusal;

        private Result(Lease lease, Refusal refusal) {
            this.lease = lease;
            this.refusal = refusal;
        }

        public boolean accepted() { return lease != null; }
        public Lease lease() { return lease; }
        public Refusal refusal() { return refusal; }
    }

    /** 限额配置（对齐上游 {@code Limits}）。 */
    public static final class Limits {
        private final int maxInflight;
        private final int maxInflightPerKey;
        private final int requestsPerSecond;
        private final int requestBurst;

        public Limits(int maxInflight, int maxInflightPerKey, int requestsPerSecond, int requestBurst) {
            this.maxInflight = clampLimit(maxInflight);
            this.maxInflightPerKey = clampLimit(maxInflightPerKey);
            this.requestsPerSecond = Math.min(Math.max(requestsPerSecond, 0), MAX_RATE);
            this.requestBurst = Math.min(Math.max(requestBurst, 0), MAX_RATE);
        }

        /** 不限额（默认）。 */
        public static Limits unlimited() { return new Limits(0, 0, 0, 0); }

        /** 上游 {@code enabled(l)}：全 0 → 不启用。 */
        public boolean enabled() {
            return maxInflight > 0 || maxInflightPerKey > 0 || requestsPerSecond > 0;
        }

        public int maxInflight() { return maxInflight; }
        public int maxInflightPerKey() { return maxInflightPerKey; }
        public int requestsPerSecond() { return requestsPerSecond; }
        public int requestBurst() { return requestBurst; }
    }

    /** principal 槽位（对齐上游 {@code Slot}）。 */
    private static final class Slot {
        byte[] principal;          // 32 字节摘要，null 表示「无 key 的服务器」
        int count;
        boolean occupied;
        int rate;
        long capacity;             // 令牌桶容量（纳秒额度）
        long credit;               // 当前额度
        long updatedNs;

        /** 上游 {@code available(s, now_ns)}。 */
        long available(long nowNs) {
            if (rate == 0 || nowNs <= updatedNs) return credit;
            long missing = capacity - credit;
            long fillNs = ceilDiv(missing, rate);
            long elapsed = Math.min(Math.max(nowNs - updatedNs, 0L), fillNs);
            return Math.min(capacity, credit + elapsed * rate);
        }

        /** 上游 {@code replenish(s, now_ns)}。 */
        void replenish(long nowNs) {
            credit = available(nowNs);
            updatedNs = Math.max(updatedNs, nowNs);
        }
    }

    private final ReentrantLock lock = new ReentrantLock();
    private final Slot[] slots = new Slot[PRINCIPAL_CAPACITY];
    private final Limits limits;

    private int inflight;
    private int peak;
    private long admitted;
    private long rejectedGlobal;
    private long rejectedKey;
    private long rejectedCapacity;
    private long rejectedRate;

    public TensorFoldAdmission(Limits limits) {
        this.limits = limits == null ? Limits.unlimited() : limits;
        Arrays.fill(slots, new Slot());
    }

    // ------------------------------------------------------------------
    // 准入
    // ------------------------------------------------------------------

    /**
     * 申请准入（对齐上游 {@code acquire}）。
     *
     * @param principal API key 的 32 字节摘要；null 表示「无 key 的服务器」
     */
    public Result acquire(byte[] principal) {
        return acquireAt(principal, System.nanoTime());
    }

    /**
     * 申请准入（显式时间戳，便于精确的边界测试 —— 对齐上游 {@code acquireAt}）。
     */
    public Result acquireAt(byte[] principal, long nowNs) {
        lock.lock();
        try {
            if (!limits.enabled()) {
                // 上游默认：全部为 0 → 不计数、不保留、不拒绝
                return new Result(new Lease(this, -1), null);
            }
            if (limits.maxInflight > 0 && inflight >= limits.maxInflight) {
                rejectedGlobal++;
                return new Result(null, new Refusal(Reason.GLOBAL_LIMIT, 1));
            }
            int index = -1;
            if (limits.maxInflightPerKey > 0 || limits.requestsPerSecond > 0) {
                int empty = -1;
                for (int i = 0; i < slots.length; i++) {
                    Slot s = slots[i];
                    if (!s.occupied) {
                        if (empty < 0) empty = i;
                    } else if (samePrincipal(s.principal, principal)) {
                        index = i;
                        break;
                    } else if (empty < 0 && s.count == 0 && s.available(nowNs) == s.capacity) {
                        // 空闲且额度满 → 复用它不会退还任何东西
                        empty = i;
                    }
                }
                if (index >= 0) {
                    if (limits.maxInflightPerKey > 0 && slots[index].count >= limits.maxInflightPerKey) {
                        rejectedKey++;
                        return new Result(null, new Refusal(Reason.KEY_LIMIT, 1));
                    }
                } else {
                    index = empty;
                    if (index < 0) {
                        rejectedCapacity++;
                        return new Result(null, new Refusal(Reason.PRINCIPAL_CAPACITY, 1));
                    }
                    int burst = limits.requestBurst == 0 ? limits.requestsPerSecond : limits.requestBurst;
                    long capacity = (long) burst * NS_PER_SEC;
                    Slot s = new Slot();
                    s.principal = principal == null ? null : principal.clone();
                    s.occupied = true;
                    s.rate = limits.requestsPerSecond;
                    s.capacity = capacity;
                    s.credit = capacity;
                    s.updatedNs = nowNs;
                    slots[index] = s;
                }
                Slot slot = slots[index];
                if (slot.rate > 0) {
                    slot.replenish(nowNs);
                    if (slot.credit < NS_PER_SEC) {
                        rejectedRate++;
                        long waitNs = ceilDiv(NS_PER_SEC - slot.credit, slot.rate);
                        int waitS = (int) ceilDiv(waitNs, NS_PER_SEC);
                        return new Result(null, new Refusal(Reason.RATE_LIMIT, Math.max(1, waitS)));
                    }
                    slot.credit -= NS_PER_SEC;
                }
                slot.count++;
            }
            inflight++;
            peak = Math.max(peak, inflight);
            admitted++;
            return new Result(new Lease(this, index), null);
        } finally {
            lock.unlock();
        }
    }

    /** 释放槽位（由 {@link Lease#release()} 调用）。 */
    private void releaseSlot(int slot) {
        lock.lock();
        try {
            if (inflight > 0) inflight--;
            if (slot >= 0 && slot < slots.length) {
                Slot s = slots[slot];
                if (s.count > 0) s.count--;
                if (s.count == 0 && s.rate == 0) {
                    // 空槽且不限速 → 整个重置（上游 {@code slot.* = .{} }）
                    slots[slot] = new Slot();
                }
            }
        } finally {
            lock.unlock();
        }
    }

    /** 常量时间比较（对齐上游 {@code same}）。 */
    private static boolean samePrincipal(byte[] a, byte[] b) {
        if (a == null || b == null) return a == null && b == null;
        if (a.length != b.length) return false;
        int diff = 0;
        for (int i = 0; i < a.length; i++) diff |= a[i] ^ b[i];
        return diff == 0;
    }

    private static long ceilDiv(long a, long b) {
        if (b <= 0) return 0;
        return (a + b - 1) / b;
    }

    private static int clampLimit(int v) {
        return Math.min(Math.max(v, 0), MAX_LIMIT);
    }

    // ------------------------------------------------------------------
    // 统计
    // ------------------------------------------------------------------

    /** 准入快照（对齐上游 {@code Snapshot}）。 */
    public static final class Snapshot {
        private final int inflight;
        private final int peak;
        private final int principals;
        private final long admitted;
        private final long rejectedGlobal;
        private final long rejectedKey;
        private final long rejectedCapacity;
        private final long rejectedRate;
        private final int rateBuckets;

        Snapshot(int inflight, int peak, int principals, long admitted, long rejectedGlobal,
                 long rejectedKey, long rejectedCapacity, long rejectedRate, int rateBuckets) {
            this.inflight = inflight;
            this.peak = peak;
            this.principals = principals;
            this.admitted = admitted;
            this.rejectedGlobal = rejectedGlobal;
            this.rejectedKey = rejectedKey;
            this.rejectedCapacity = rejectedCapacity;
            this.rejectedRate = rejectedRate;
            this.rateBuckets = rateBuckets;
        }

        public int inflight() { return inflight; }
        public int peak() { return peak; }
        public int principals() { return principals; }
        public long admitted() { return admitted; }
        public long rejectedGlobal() { return rejectedGlobal; }
        public long rejectedKey() { return rejectedKey; }
        public long rejectedCapacity() { return rejectedCapacity; }
        public long rejectedRate() { return rejectedRate; }
        public int rateBuckets() { return rateBuckets; }

        @Override
        public String toString() {
            return "在途=" + inflight + "，峰值=" + peak + "，principal=" + principals
                    + "，准入=" + admitted + "，拒绝[全局=" + rejectedGlobal
                    + " key=" + rejectedKey + " 容量=" + rejectedCapacity + " 速率=" + rejectedRate + "]";
        }
    }

    /** 准入快照（对齐上游 {@code snapshot}）。 */
    public Snapshot snapshot() {
        lock.lock();
        try {
            int principals = 0;
            int rateBuckets = 0;
            for (Slot s : slots) {
                if (s.count > 0) principals++;
                if (s.occupied && s.rate > 0) rateBuckets++;
            }
            return new Snapshot(inflight, peak, principals, admitted, rejectedGlobal,
                    rejectedKey, rejectedCapacity, rejectedRate, rateBuckets);
        } finally {
            lock.unlock();
        }
    }

    public int inflight() { lock.lock(); try { return inflight; } finally { lock.unlock(); } }
    public int peakInflight() { lock.lock(); try { return peak; } finally { lock.unlock(); } }
    public Limits limits() { return limits; }

    @Override
    public void close() {
        lock.lock();
        try {
            Arrays.fill(slots, new Slot());
            inflight = 0;
        } finally {
            lock.unlock();
        }
    }
}
