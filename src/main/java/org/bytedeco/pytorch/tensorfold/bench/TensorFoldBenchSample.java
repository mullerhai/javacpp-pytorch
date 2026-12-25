/*
 * TensorFold 1:1 企业级复刻 —— 推理基准（对齐官方指标定义）。
 *
 * 对齐上游 zig/src/server/benchmark_check.zig 的 sample 字段：
 * <pre>{@code
 * fixture_id, temperature, repeat, seed, status,
 * prompt_tokens, completion_tokens, cached_tokens,
 * delivery_seconds, delivery_tps, ttft_seconds, end_to_end_seconds,
 * server_decode_tps, server_decode_seconds, prefill_seconds, token_sha, error_code
 * }</pre>
 *
 * <p><b>指标语义（1:1 对齐官方）</b>：</p>
 * <ul>
 *   <li>{@code delivery_seconds} —— 从发出请求到最后一个 token 送达客户端的总时长；</li>
 *   <li>{@code delivery_tps} —— 输出 token 数 ÷ delivery_seconds（端到端吞吐）；</li>
 *   <li>{@code ttft_seconds} —— 从发出请求到<b>第一个</b> token 送达的时间；</li>
 *   <li>{@code end_to_end_seconds} —— 包含流式传输在内的总时长；</li>
 *   <li>{@code server_decode_tps} —— 服务端 decode 阶段的 token/s（不含 prefill）；</li>
 *   <li>{@code prefill_seconds} —— 服务端 prefill 阶段耗时。</li>
 * </ul>
 */
package org.bytedeco.pytorch.tensorfold.bench;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * TensorFold 基准采样（1:1 对齐上游 {@code benchmark_check.zig} 的 sample 字段）。
 */
public final class TensorFoldBenchSample {

    /** 一次采样的全部指标。 */
    public static final class Sample {
        /** fixture id。 */
        public String fixtureId = "";
        /** 采样温度。 */
        public double temperature = 0.0d;
        /** 重复次数。 */
        public int repeat = 0;
        /** 随机种子。 */
        public long seed = 0L;
        /** 状态（"ok" / "error"）。 */
        public String status = "ok";
        /** prompt token 数。 */
        public int promptTokens = 0;
        /** 输出 token 数。 */
        public int completionTokens = 0;
        /** 前缀缓存命中的 token 数。 */
        public int cachedTokens = 0;
        /** 送达总时长（秒）。 */
        public double deliverySeconds = 0.0d;
        /** 端到端吞吐（token/s）。 */
        public double deliveryTps = 0.0d;
        /** 首 token 延迟（秒）。 */
        public double ttftSeconds = 0.0d;
        /** 端到端总时长（秒）。 */
        public double endToEndSeconds = 0.0d;
        /** 服务端 decode 吞吐（token/s）。 */
        public double serverDecodeTps = 0.0d;
        /** 服务端 decode 阶段耗时（秒）。 */
        public double serverDecodeSeconds = 0.0d;
        /** 服务端 prefill 阶段耗时（秒）。 */
        public double prefillSeconds = 0.0d;
        /** 输出 token 的哈希（用于交叉校验）。 */
        public String tokenSha = "";
        /** 错误码。 */
        public String errorCode = null;

        /** 计算派生指标。 */
        public Sample derive() {
            if (deliverySeconds > 0.0d && completionTokens > 0) {
                deliveryTps = completionTokens / deliverySeconds;
            }
            if (serverDecodeSeconds > 0.0d && completionTokens > 0) {
                serverDecodeTps = completionTokens / serverDecodeSeconds;
            }
            return this;
        }

        /** 转成有序映射（便于写 JSON / 对齐官方字段顺序）。 */
        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("fixture_id", fixtureId);
            m.put("temperature", temperature);
            m.put("repeat", repeat);
            m.put("seed", seed);
            m.put("status", status);
            m.put("prompt_tokens", promptTokens);
            m.put("completion_tokens", completionTokens);
            m.put("cached_tokens", cachedTokens);
            m.put("delivery_seconds", deliverySeconds);
            m.put("delivery_tps", deliveryTps);
            m.put("ttft_seconds", ttftSeconds);
            m.put("end_to_end_seconds", endToEndSeconds);
            m.put("server_decode_tps", serverDecodeTps);
            m.put("server_decode_seconds", serverDecodeSeconds);
            m.put("prefill_seconds", prefillSeconds);
            m.put("token_sha", tokenSha);
            m.put("error_code", errorCode);
            return m;
        }

        @Override
        public String toString() {
            return String.format(
                    "采样{fixture=%s, prompt=%d, 输出=%d, 缓存=%d, 送达=%.3fs, 吞吐=%.1f t/s, "
                            + "TTFT=%.3fs, decode=%.1f t/s, prefill=%.3fs}",
                    fixtureId, promptTokens, completionTokens, cachedTokens,
                    deliverySeconds, deliveryTps, ttftSeconds, serverDecodeTps, prefillSeconds);
        }
    }

    private final List<Sample> samples = new ArrayList<>();

    /** 记录一次采样。 */
    public void add(Sample s) { samples.add(s.derive()); }

    /** 全部采样。 */
    public List<Sample> samples() { return samples; }

    /**
     * 聚合统计（对齐官方 {@code benchmark_check} 的校验维度）。
     */
    public static final class Summary {
        /** 采样数。 */
        public int count;
        /** 平均 TTFT（毫秒）。 */
        public double avgTtftMs;
        /** P50 TTFT（毫秒）。 */
        public double p50TtftMs;
        /** P95 TTFT（毫秒）。 */
        public double p95TtftMs;
        /** P99 TTFT（毫秒）。 */
        public double p99TtftMs;
        /** 平均送达吞吐（token/s）。 */
        public double avgDeliveryTps;
        /** 平均服务端 decode 吞吐（token/s）。 */
        public double avgServerDecodeTps;
        /** 平均 prefill 耗时（毫秒）。 */
        public double avgPrefillMs;
        /** 平均前缀缓存命中率。 */
        public double avgCacheHitRate;
        /** 失败采样数。 */
        public int failures;

        @Override
        public String toString() {
            return String.format(
                    "汇总{采样=%d, 失败=%d, TTFT 均值=%.2fms P50=%.2fms P95=%.2fms P99=%.2fms, "
                            + "送达吞吐=%.1f t/s, decode=%.1f t/s, prefill=%.2fms, 缓存命中=%.1f%%}",
                    count, failures, avgTtftMs, p50TtftMs, p95TtftMs, p99TtftMs,
                    avgDeliveryTps, avgServerDecodeTps, avgPrefillMs, avgCacheHitRate * 100);
        }
    }

    /** 聚合统计。 */
    public Summary summarize() {
        Summary s = new Summary();
        s.count = samples.size();
        if (samples.isEmpty()) return s;
        double[] ttfts = new double[samples.size()];
        double sumTtft = 0, sumTps = 0, sumDecode = 0, sumPrefill = 0, sumCache = 0;
        int n = 0;
        for (Sample x : samples) {
            if (!"ok".equals(x.status)) { s.failures++; continue; }
            ttfts[n++] = x.ttftSeconds * 1000.0d;
            sumTtft += x.ttftSeconds * 1000.0d;
            sumTps += x.deliveryTps;
            sumDecode += x.serverDecodeTps;
            sumPrefill += x.prefillSeconds * 1000.0d;
            sumCache += x.promptTokens > 0 ? (double) x.cachedTokens / x.promptTokens : 0.0d;
        }
        if (n == 0) return s;
        double[] sorted = java.util.Arrays.copyOf(ttfts, n);
        java.util.Arrays.sort(sorted);
        s.avgTtftMs = sumTtft / n;
        s.p50TtftMs = percentile(sorted, 0.50d);
        s.p95TtftMs = percentile(sorted, 0.95d);
        s.p99TtftMs = percentile(sorted, 0.99d);
        s.avgDeliveryTps = sumTps / n;
        s.avgServerDecodeTps = sumDecode / n;
        s.avgPrefillMs = sumPrefill / n;
        s.avgCacheHitRate = sumCache / n;
        return s;
    }

    private static double percentile(double[] sorted, double q) {
        if (sorted.length == 0) return 0.0d;
        int idx = (int) Math.ceil(q * sorted.length) - 1;
        idx = Math.min(Math.max(idx, 0), sorted.length - 1);
        return sorted[idx];
    }

    /**
     * 输出 token 的 SHA-256 哈希（对齐官方 {@code token_sha} 字段）。
     */
    public static String tokenSha(int[] tokens) {
        try {
            java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
            byte[] buf = new byte[tokens.length * 4];
            java.nio.ByteBuffer bb = java.nio.ByteBuffer.wrap(buf).order(java.nio.ByteOrder.LITTLE_ENDIAN);
            for (int t : tokens) bb.putInt(t);
            byte[] h = md.digest(buf);
            StringBuilder sb = new StringBuilder(h.length * 2);
            for (byte b : h) sb.append(String.format("%02x", b));
            return sb.toString();
        } catch (java.security.NoSuchAlgorithmException e) {
            return "";
        }
    }
}
