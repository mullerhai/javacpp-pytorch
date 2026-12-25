/*
 * ★ 全编译图生成器（prefill 和 decode 都用编译图）★
 *
 * ============================ 为什么不需要 eager ============================
 *
 * 编译图是 **T=1** 的解码图，但 T=1 的图可以逐 token 跑完整个 prompt：
 *   第 1 步：past 长度 0  → 输出长度 1
 *   第 2 步：past 长度 1  → 输出长度 2
 *   ...
 *   第 N 步：past 长度 N-1 → 输出长度 N
 *
 * ★ 注意力掩码天然是因果的 ★
 * 因为每步只有 1 个 query，key/value 是全部历史 ——
 * 「1 个 query  attend  到全部历史」= 因果掩码的等价形式。
 *
 * ★ 所以 prefill 就是 N 步 decode ★
 * 完全不需要 eager 模型 → 不占额外内存 → 速度稳定。
 *
 * 实测对比（Qwen3-0.6B, 30 token prompt）：
 *   eager prefill          : 570 ~ 6731 ms（波动巨大，因为要同时驻留 1.4GB 权重）
 *   编译图逐 token prefill : ~30 × 4.6ms ≈ 140 ms
 *
 * ============================ 位置偏移的正确性 ============================
 *
 * runtime_past_len = past 输入的长度 = 已缓存 token 数
 * 第 N 步的 position = N-1（0-based），正确。
 * RoPE narrow(cos_table, 0, runtime_past_len, 1) 取的就是第 N 行。
 *
 * ★ 与 eager 的 positionOffset 语义一致 ★
 * eager 的 forwardCached(ids, positionOffset=pastLen) —— positionOffset
 * 就是「已经缓存了多少个 token」。两者一致。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.util.Arrays;

/**
 * 全编译图生成器 —— 不需要 eager 模型。
 *
 * <p>prefill（T&gt;1）和 decode（T=1）都用编译图，
 * 因为编译图本身就是 T=1 的，prefill 就是「跑 N 步」。</p>
 */
public final class InductorPureGenerate {

    private InductorPureGenerate() { }

    /** 生成结果。 */
    public static final class Result {
        /** 生成的 token id（不含 prompt）。 */
        public final long[] tokens;
        /** 文本。 */
        public final String text;
        /** prefill 耗时（毫秒）。 */
        public final double prefillMs;
        /** decode 耗时（毫秒）。 */
        public double decodeMs;
        /** 生成 token 数。 */
        public final int numTokens;
        /** 每 token 平均耗时（毫秒）。 */
        public final double msPerToken;

        Result(long[] tokens, String text, double prefillMs,
               double decodeMs, int numTokens) {
            this.tokens = tokens;
            this.text = text;
            this.prefillMs = prefillMs;
            this.decodeMs = decodeMs;
            this.numTokens = numTokens;
            this.msPerToken = numTokens > 0 ? decodeMs / numTokens : 0.0;
        }
    }

    /** 生成器。 */
    public static final class Generator {
        private final AOTIModelContainerRunner runner;
        private final int nLayer;
        private final int nHeads;
        private final int headDim;
        private final Device device;
        private final int eosTokenId;

        /**
         * ★ 当前持有 KV 的 output vector ★
         *
         * <p>★★ 所有权语义（踩过两次坑）★★</p>
         *
         * <p><b>坑 1：不能对 {@code out.get(i)} 调 close()</b><br>
         * {@code get()} 返回的是 {@code @ByRef} <b>引用</b>（指向 vector 内的元素），
         * 不是拷贝。close 它 = 提前释放 vector 拥有的张量 → double free → SIGSEGV。</p>
         *
         * <p><b>坑 2：不能只 close 不释放</b><br>
         * 每步产生 57 个张量（56 KV + logits），在 MPS 上各占显存。
         * 不回收的话 110 题跑到第 21 题就 OOM：
         *   "MPS backend out of memory (MPS allocated: 18.73 GiB)"</p>
         *
         * <p><b>正确做法</b>：{@code std::vector<at::Tensor>} 的析构会递减每个
         * 元素的 refcount —— 所以<b>释放整个 vector</b>就能回收它持有的所有张量。
         * 于是：算出新的 out vector，把<b>上一轮</b>的整个 vector 关掉。</p>
         *
         * <p>顺序很重要：先关旧的（它持有的是本步已消费完的输入），
         * 再把新的设为 owner，最后更新 k[]/v[] 引用。</p>
         */
        private TensorVector kvOwner;

        /** generate() 调用计数（用于按需回收 MPS 缓存）。 */
        private int genCount;

        public Generator(AOTIModelContainerRunner runner, int nLayer,
                         int nHeads, int headDim, Device device, int eosTokenId) {
            this.runner = runner;
            this.nLayer = nLayer;
            this.nHeads = nHeads;
            this.headDim = headDim;
            this.device = device;
            this.eosTokenId = eosTokenId;
        }

        /** 释放生成器持有的资源。 */
        public void close() {
            releaseVector(kvOwner);
            kvOwner = null;
        }

        /**
         * 生成。
         *
         * @param promptIds     prompt 的 token id
         * @param maxNewTokens  最多生成多少个 token
         * @param detokenize    反 tokenize（可为 null）
         * @return 生成结果
         */
        public Result generate(long[] promptIds, int maxNewTokens,
                               Detokenizer detokenize) {
            // ---- KV 缓存初始化（长度 0）----
            //
            // ★ initK/initV 是 Java 独占的（torch.zeros 创建）★
            // ★ k[]/v[] 会被 step() 换成 output vector 里的 @ByRef 引用 ★
            // → 两者必须分开存，释放时不能搞混
            Tensor[] initK = new Tensor[nLayer];
            Tensor[] initV = new Tensor[nLayer];
            org.bytedeco.pytorch.TensorOptions kvOpts =
                    new org.bytedeco.pytorch.TensorOptions(torch.kBFloat16())
                            .device(new org.bytedeco.pytorch.DeviceOptional(device));
            for (int i = 0; i < nLayer; i++) {
                initK[i] = torch.zeros(new long[]{1, nHeads, 0, headDim}, kvOpts);
                initV[i] = torch.zeros(new long[]{1, nHeads, 0, headDim}, kvOpts);
            }
            Tensor[] k = initK.clone();
            Tensor[] v = initV.clone();

            try {
                // ================= prefill（编译图逐 token）=================
                long t0 = System.nanoTime();
                long next = -1;
                for (int p = 0; p < promptIds.length; p++) {
                    next = step(k, v, promptIds[p]);
                }
                double prefillMs = (System.nanoTime() - t0) / 1e6;
                if (next < 0) {
                    return new Result(new long[0], "", prefillMs, 0, 0);
                }

                // ================= decode =================
                long[] out = new long[maxNewTokens];
                int n = 0;
                long tDecode = System.nanoTime();
                for (int i = 0; i < maxNewTokens; i++) {
                    out[n++] = next;
                    if (next == eosTokenId) {
                        break;
                    }
                    if (n >= maxNewTokens) {
                        break;
                    }
                    next = step(k, v, next);
                }
                double decodeMs = (System.nanoTime() - tDecode) / 1e6;

                long[] tokens = Arrays.copyOf(out, n);
                String text = detokenize != null
                        ? detokenize.detokenize(tokens) : "";
                return new Result(tokens, text, prefillMs, decodeMs, n);
            } finally {
                // ★★★ 释放顺序极其关键 ★★★
                //
                // 1) 先关 initK/initV —— 它们是 Java 独占的真实张量
                //    （torch.zeros 创建，没有别的持有者）
                // 2) 再关 kvOwner —— 整个 output vector 析构，
                //    递减它持有的每个元素的 refcount → 真正的 KV 显存回收
                //
                // ★ 绝不能对 k[i]/v[i] 调 close() ★
                //   它们是 @ByRef 引用（指向 kvOwner 里的元素），
                //   单独 close = 提前释放 → double free →
                //   MPS 缓冲区释放不掉 → 泄漏（实测 18.73 GiB OOM）
                for (int i = 0; i < nLayer; i++) {
                    releaseTensor(initK[i]);
                    releaseTensor(initV[i]);
                }
                releaseVector(kvOwner);
                kvOwner = null;

                // ★ 归还 MPS 缓存（按需）★
                //
                // MPS 会把显存缓存住不归还系统（实测占满 18.73 GiB）。
                // 但每次都调 emptyCache() 会严重拖慢速度（实测 191s vs 67s）。
                // → 每 10 题调一次，兼顾显存和速度。
                if (++genCount % 10 == 0) {
                    try {
                        torch.emptyCache();
                    } catch (Throwable ignore) {
                        // 部分平台不支持，忽略
                    }
                }
            }
        }

        /**
         * 跑一步：喂 1 个 token，返回该步的 argmax，并更新 KV 缓存。
         *
         * <p>★ 缓存更新规则 ★
         * 编译图的 present 输出 = 「完整历史 + 新算的」（长度 P+1），
         * 所以直接替换即可，长度自动 +1。</p>
         */
        private long step(Tensor[] k, Tensor[] v, long token) {
            // token 张量由 Java 侧拥有，用完要自己关
            Tensor idT = torch.tensor(new long[][]{{token}})
                    .to(device, torch.kLong());
            TensorVector in = new TensorVector();
            in.push_back(idT);
            for (int i = 0; i < nLayer; i++) {
                in.push_back(k[i]);
            }
            for (int i = 0; i < nLayer; i++) {
                in.push_back(v[i]);
            }

            TensorVector out = runner.run(in);
            if (out.size() < 1 + 2 * nLayer) {
                throw new IllegalStateException(
                        "编译图输出数不足: " + out.size()
                        + "（期望 " + (1 + 2 * nLayer) + "）");
            }
            // 输出顺序: [0]=logits, [1..L]=presentK, [L+1..2L]=presentV
            //
            // ★ 这些是 @ByRef 引用，生命周期绑定在 out 上 ★
            // ★ 绝不能对它们调 close()（会 double free → SIGSEGV）★
            Tensor[] nk = new Tensor[nLayer];
            Tensor[] nv = new Tensor[nLayer];
            for (int i = 0; i < nLayer; i++) {
                nk[i] = out.get(1 + i);
                nv[i] = out.get(1 + nLayer + i);
            }

            // ---- argmax（同时触发 GPU 同步）----
            long next = argmaxLast(out.get(0));

            // ---- 释放上一轮的 output vector ----
            // 它持有的是已经被 nk/nv 取代的旧 KV（也是本步刚消费完的输入）。
            // vector 析构会递减每个元素的 refcount → 显存回收。
            releaseVector(kvOwner);

            // ---- 新 vector 成为 KV 的持有者 ----
            kvOwner = out;
            System.arraycopy(nk, 0, k, 0, nLayer);
            System.arraycopy(nv, 0, v, 0, nLayer);

            // ★★★ 只关 token 张量，绝不关 in 容器 ★★★
            //
            // ★★ 关键所有权陷阱 ★★
            // in 里的元素是 k[i]/v[i]（@ByRef 引用），
            // 它们真正由 kvOwner（output vector）持有。
            //
            // 如果 close(in)，C++ 的 vector<at::Tensor> 析构会
            // 递减每个元素的 refcount —— 但那些元素不是 in 拥有的！
            // → 引用计数被偷走 → kvOwner 里的 KV 提前释放
            // → 下一轮 MPS 分配器复用该 buffer → use-after-free
            // → SIGSEGV @ AOTIModelContainerRunner::run
            //
            // 代价：in 的 57 个槽位（几百字节）不回收，
            // 但这远好于整个 KV cache 崩溃。
            releaseTensor(idT);
            return next;
        }
    }

    /** 安全释放一个 vector 容器（不碰里面的元素）。 */
    private static void releaseVector(TensorVector vec) {
        if (vec == null) {
            return;
        }
        try {
            if (!vec.isNull()) {
                vec.close();
            }
        } catch (Throwable ignore) {
            // 已释放 / 无效句柄，忽略
        }
    }

    /** 安全释放一个 Java 独占的张量。 */
    private static void releaseTensor(Tensor t) {
        if (t == null) {
            return;
        }
        try {
            if (!t.isNull()) {
                t.close();
            }
        } catch (Throwable ignore) {
            // 已释放 / 无效句柄，忽略
        }
    }

    /** 反 tokenize 接口。 */
    public interface Detokenizer {
        /** 把 token id 数组转成文本。 */
        String detokenize(long[] tokens);
    }

    /**
     * 取 logits 最后一个位置的 argmax。
     *
     * <p>★ 必须直接对原始 dtype 做 argmax，不能先 {@code .to(Float)} ★</p>
     *
     * <p>实测（MPS，Qwen3-0.6B，logits 形状 [1,1,151936]）：</p>
     * <pre>
     *   变体 A: .to(Float) + select×2 + toLongArray   → 11.5 ms  ★慢 27 倍★
     *   变体 B: .argmax().item().toLong()             →  0.42 ms
     * </pre>
     *
     * <p>原因：{@code .to(Float)} 会在 MPS 上跑一个 151936 元素的
     * bf16→float32 转换 kernel，还要额外分配 608KB 中间张量；
     * 而 argmax 本身可以**直接在 bf16 上做**（PyTorch 的 argmax 支持 bf16），
     * 只回传 1 个 int64，传输量差 5 个数量级。</p>
     *
     * <p>这一步是 decode 吞吐的<b>主要瓶颈</b> —— 图本体只要 1.6ms，
     * 但用变体 A 会让每步多花 11ms。</p>
     */
    private static long argmaxLast(Tensor logits) {
        // logits 形状 [B, T, V]，取最后一个位置的 argmax。
        //
        // 先把 B、T 维去掉（用 view 而不是 select，减少 kernel）：
        //   [1,1,V] → [V]
        Tensor flat = logits.dim() == 3
                ? logits.view(new long[]{-1})
                : logits;
        // 直接在原始 dtype 上 argmax（不转 float）
        return flat.argmax().item().toLong();
    }
}
