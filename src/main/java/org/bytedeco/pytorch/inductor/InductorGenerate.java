/*
 * ★ 纯 Java Inductor AOTI 的**真实对话生成**流水线 ★
 *
 * ============================ 覆盖的 4 个缺口 ============================
 *
 *   缺口 #1 图输出 = logits + 56 个 present K/V
 *          → InductorKvOutputs（提升 cat 的输出）
 *
 *   缺口 #2 past 长度 / 位置偏移动态化
 *          → InductorDynamicRewrite（RoPE narrow 起点改成运行期值）
 *
 *   缺口 #3 prefill（T>1）与 decode（T=1）分离
 *          → prefill 走 eager（forwardCached 一次算完整 prompt），
 *            decode 走编译出来的 .pt2（每步 1 个 token）
 *
 *   缺口 #4 生成循环（argmax → 喂回）
 *          → 本文件的 decode 循环
 *
 * ============================ KV cache 的形状流转 ============================
 *
 * 编译图内部：k = cat(pastK, newK, dim=2) → 长度 = P + 1
 * 编译图的 present 输出 = 这个 cat 的结果 = 完整历史 + 新
 *
 * 所以：
 *   第 1 步：past 输入长度 = P     → present 输出长度 = P + 1
 *   第 2 步：past 输入长度 = P + 1 → present 输出长度 = P + 2
 *   ...
 * → 长度自动增长，**不需要任何额外的 cat**
 * → 且 runtime_past_len = past 输入长度 = 已缓存 token 数
 *   = RoPE 位置偏移 ✓ 天然正确
 *
 * ============================ 为什么 prefill 用 eager ============================
 *
 * 编译出来的是 **T=1** 的解码图（trace 时 input_ids 是 [1,1]）。
 * prefill 要一次处理 N 个 token，形状不匹配。
 *
 * 而且 prefill 只做一次（N 个 token 一次性算完），
 * 真正要快的是后面 N 步 decode。所以 prefill 用 eager 是最划算的分工。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.nn.Module;

import java.util.Arrays;

/**
 * 纯 Java Inductor AOTI 的真实对话生成器。
 *
 * <p>prefill 用 eager，decode 用编译出来的 .pt2（57 输入 / 57 输出）。</p>
 */
public final class InductorGenerate {

    private InductorGenerate() { }

    /** 反 tokenize 接口。 */
    public interface Detokenizer {
        /** 把 token id 数组转成文本。 */
        String detokenize(long[] tokens);
    }

    /** 生成结果。 */
    public static final class Result {
        /** 生成的 token id。 */
        public final long[] tokens;
        /** 解码后的文本。 */
        public final String text;
        /** prefill 耗时（毫秒）。 */
        public final double prefillMs;
        /** decode 耗时（毫秒）。 */
        public final double decodeMs;
        /** 生成的 token 数。 */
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

    /**
     * 生成器：持有 eager 模型（prefill）+ 编译图（decode）。
     */
    public static final class Generator {
        private final Module eagerModel;
        private final AOTIModelContainerRunner runner;
        private final int nLayer;
        private final int nHeads;
        private final int headDim;
        private final Device device;
        private final int eosTokenId;

        public Generator(Module eagerModel, AOTIModelContainerRunner runner,
                         int nLayer, int nHeads, int headDim, Device device,
                         int eosTokenId) {
            this.eagerModel = eagerModel;
            this.runner = runner;
            this.nLayer = nLayer;
            this.nHeads = nHeads;
            this.headDim = headDim;
            this.device = device;
            this.eosTokenId = eosTokenId;
        }

        /**
         * 生成。
         *
         * @param promptIds     prompt 的 token id
         * @param maxNewTokens  最多生成多少个 token
         * @param detokenize    反 tokenize 的回调（可为 null）
         * @return 生成结果
         */
        public Result generate(long[] promptIds, int maxNewTokens,
                               Detokenizer detokenize) {
            TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                    .device(new DeviceOptional(device));

            // ================= prefill（eager，一次算完）=================
            long t0 = System.nanoTime();
            long[] ids1d = Arrays.copyOf(promptIds, promptIds.length);
            // 长型张量 [1, N]
            Tensor ids = torch.zeros(new long[]{1, ids1d.length});
            ids = ids.to(torch.kLong());
            for (int i = 0; i < ids1d.length; i++) {
                ids.select(1, i).fill_(
                        new org.bytedeco.pytorch.Scalar(ids1d[i]));
            }
            ids = ids.to(device, torch.kLong());

            // 空的 past（长度 0）
            Tensor[] pastK = new Tensor[nLayer];
            Tensor[] pastV = new Tensor[nLayer];
            for (int i = 0; i < nLayer; i++) {
                pastK[i] = torch.zeros(new long[]{1, nHeads, 0, headDim}, kvOpts);
                pastV[i] = torch.zeros(new long[]{1, nHeads, 0, headDim}, kvOpts);
            }

            CachedForwardResult pre = callCached(eagerModel, ids, 0L, pastK, pastV);
            double prefillMs = (System.nanoTime() - t0) / 1e6;

            Tensor logits = pre.logits();
            long next = argmaxLast(logits);

            // ★ prefill 的 present K/V = 只有新算的那 N 个 token ★
            // （eager 语义：newK 是 cat 之前的那份）
            Tensor[] curK = pre.newKs;
            Tensor[] curV = pre.newVs;

            long[] out = new long[maxNewTokens];
            int n = 0;
            long tDecode = System.nanoTime();

            // ================= decode（编译图，每步 1 token）=================
            for (int step = 0; step < maxNewTokens; step++) {
                out[n++] = next;
                if (next == eosTokenId) {
                    break;
                }
                if (n >= maxNewTokens) {
                    break;
                }

                // 构造输入：ids[1] + pastK[L] + pastV[L]
                TensorVector in = new TensorVector();
                in.push_back(torch.tensor(new long[][]{{next}})
                        .to(device, torch.kLong()));
                for (int i = 0; i < nLayer; i++) {
                    in.push_back(curK[i]);
                }
                for (int i = 0; i < nLayer; i++) {
                    in.push_back(curV[i]);
                }

                TensorVector outs = runner.run(in);
                if (outs.size() < 1 + 2 * nLayer) {
                    throw new IllegalStateException(
                            "编译图输出数不足: " + outs.size()
                            + "（期望 " + (1 + 2 * nLayer) + "）");
                }

                // output[0] = logits
                // output[1+i]       = presentK[i]  = 「完整历史 + 新」
                // output[1+L+i]     = presentV[i]
                Tensor logitsT = outs.get(0);
                Tensor[] newK = new Tensor[nLayer];
                Tensor[] newV = new Tensor[nLayer];
                for (int i = 0; i < nLayer; i++) {
                    newK[i] = outs.get(1 + i);
                    newV[i] = outs.get(1 + nLayer + i);
                }
                logits = logitsT;
                // ★ 释放上一轮的 K/V（已被本轮 present 取代）★
                // 不释放的话 110 题会 OOM：
                //   "MPS backend out of memory (18.73 GiB)"
                for (int i = 0; i < nLayer; i++) {
                    release(curK[i]);
                    release(curV[i]);
                }
                // ★ present 输出就是「完整历史 + 新」★
                // → 直接作为下一步的 past，长度自动 +1
                curK = newK;
                curV = newV;

                next = argmaxLast(logits);
                release(logitsT);
                outs.close();
                in.close();
            }
            double decodeMs = (System.nanoTime() - tDecode) / 1e6;

            long[] tokens = Arrays.copyOf(out, n);
            String text = detokenize != null
                    ? detokenize.detokenize(tokens) : "";
            return new Result(tokens, text, prefillMs, decodeMs, n);
        }
    }

    /** 安全释放一个张量（忽略已释放的情况）。 */
    private static void release(Tensor t) {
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

    /** 取 logits 最后一个位置的 argmax。 */
    private static long argmaxLast(Tensor logits) {
        Tensor f = logits.to(torch.ScalarType.Float);
        long T = f.size(1);
        Tensor last = f.select(1, T - 1).select(0, 0);
        long[] a = org.bytedeco.pytorch.llm.transformers.utils.T.toLongArray(
                last.argmax());
        return a[0];
    }

    /** 调用 eager 的 forwardCached（按架构分派）。 */
    private static CachedForwardResult callCached(Module m, Tensor ids,
                                                  long posOffset,
                                                  Tensor[] pk, Tensor[] pv) {
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) {
            return ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) m)
                    .forwardCached(ids, posOffset, pk, pv);
        }
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM) {
            return ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM) m)
                    .forwardCached(ids, posOffset, pk, pv);
        }
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM) {
            return ((org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM) m)
                    .forwardCached(ids, posOffset, pk, pv);
        }
        throw new IllegalArgumentException(
                "不支持的架构: " + m.getClass().getName());
    }
}
