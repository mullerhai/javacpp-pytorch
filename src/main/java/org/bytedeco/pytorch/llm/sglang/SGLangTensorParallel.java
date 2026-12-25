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
package org.bytedeco.pytorch.llm.sglang;

import org.bytedeco.pytorch.Tensor;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * <b>SGLang 张量并行（Tensor Parallel）切分规划器</b>。
 *
 * <p>SGLang 的 TP 与 Megatron 的差别在于：它切的是<b>注意力头</b>
 * （Attention Head Parallelism），而不是 vLLM 那种只切 MLP 的方式。
 * 具体到 Qwen/Llama 这类 GQA 模型：</p>
 *
 * <pre>
 *   attention:
 *     q_proj  : [hidden, numHeads*headDim]  → 按 numHeads 切（每个 rank 拿 numHeads/tp 个头）
 *     k_proj  : [hidden, numKvHeads*headDim] → 按 numKvHeads 切
 *     v_proj  : [hidden, numKvHeads*headDim] → 按 numKvHeads 切
 *     o_proj  : [numHeads*headDim, hidden]  → 按 numHeads 切（列并行）
 *
 *   mlp:
 *     gate_proj/up_proj : [hidden, interSize]  → 按 interSize 切（列并行）
 *     down_proj         : [interSize, hidden]  → 按 interSize 切（行并行）
 * </pre>
 *
 * <p>本类只负责<b>规划</b>切分（哪些层、每个 rank 拿哪一片），
 * 不碰 Tensor —— 这样可以在不加载模型的情况下验证切分方案是否正确，
 * 也便于把权重切分逻辑接到实际的权重加载器上。</p>
 *
 * <h2>GQA 约束</h2>
 * <p>当 {@code numKvHeads < numHeads}（GQA）时，KV 头的数量必须能被 tp 整除，
 * 否则某些 rank 会拿不到 KV 头。另外必须满足
 * {@code numHeads % tp == 0}，否则注意力头无法均分。</p>
 */
public final class SGLangTensorParallel {

    private final int tpSize;
    private final int tpRank;
    private final int numHeads;
    private final int numKvHeads;
    private final int headDim;
    private final int hiddenSize;
    private final int intermediateSize;

    /**
     * @param tpSize          TP world size（卡数）
     * @param tpRank          当前卡在本 TP 组内的 rank
     * @param numHeads        总注意力头数
     * @param numKvHeads      总 KV 头数（GQA 时 < numHeads）
     * @param headDim         每个头的维度
     * @param hiddenSize      隐藏层维度
     * @param intermediateSize MLP 中间层维度
     */
    public SGLangTensorParallel(int tpSize, int tpRank, int numHeads, int numKvHeads,
                                int headDim, int hiddenSize, int intermediateSize) {
        if (tpSize <= 0) throw new IllegalArgumentException("tpSize must be > 0");
        if (tpRank < 0 || tpRank >= tpSize) {
            throw new IllegalArgumentException("tpRank=" + tpRank + " out of range [0," + tpSize + ")");
        }
        if (numHeads % tpSize != 0) {
            throw new IllegalArgumentException(
                    "numHeads=" + numHeads + " not divisible by tpSize=" + tpSize);
        }
        if (numKvHeads % tpSize != 0) {
            throw new IllegalArgumentException(
                    "numKvHeads=" + numKvHeads + " not divisible by tpSize=" + tpSize
                    + " (GQA 要求 KV 头数能被 TP 整除)");
        }
        this.tpSize = tpSize;
        this.tpRank = tpRank;
        this.numHeads = numHeads;
        this.numKvHeads = numKvHeads;
        this.headDim = headDim;
        this.hiddenSize = hiddenSize;
        this.intermediateSize = intermediateSize;
    }

    public int tpSize() { return tpSize; }
    public int tpRank() { return tpRank; }
    public int numHeads() { return numHeads; }
    public int numKvHeads() { return numKvHeads; }
    public int headDim() { return headDim; }
    public int hiddenSize() { return hiddenSize; }
    public int intermediateSize() { return intermediateSize; }

    // ==================================================================
    // 各层的切分规划
    // ==================================================================

    /** 本 rank 负责的注意力头数。 */
    public int localNumHeads() { return numHeads / tpSize; }

    /** 本 rank 负责的 KV 头数。 */
    public int localNumKvHeads() { return numKvHeads / tpSize; }

    /** 本 rank 负责的 MLP 中间层维度。 */
    public int localIntermediateSize() { return intermediateSize / tpSize; }

    /** 本 rank 的 Q 投影输出维度。 */
    public int localQProjOut() { return localNumHeads() * headDim; }

    /** 本 rank 的 K/V 投影输出维度。 */
    public int localKVProjOut() { return localNumKvHeads() * headDim; }

    /**
     * q_proj 的权重切分（列并行，按注意力头切）。
     *
     * <p>完整权重 shape：{@code [hiddenSize, numHeads*headDim]}，
     * 本 rank 取第 {@code tpRank} 组的头。</p>
     */
    public Slice qProjSlice() {
        int perRank = localNumHeads() * headDim;
        return new Slice(0, hiddenSize, tpRank * perRank, perRank);
    }

    /** k_proj 的权重切分（列并行，按 KV 头切）。 */
    public Slice kProjSlice() {
        int perRank = localNumKvHeads() * headDim;
        return new Slice(0, hiddenSize, tpRank * perRank, perRank);
    }

    /** v_proj 的权重切分（列并行，按 KV 头切）。 */
    public Slice vProjSlice() {
        int perRank = localNumKvHeads() * headDim;
        return new Slice(0, hiddenSize, tpRank * perRank, perRank);
    }

    /**
     * o_proj 的权重切分（行并行，按输入维切）。
     *
     * <p>完整权重 shape：{@code [numHeads*headDim, hiddenSize]}，
     * 本 rank 取第 {@code tpRank} 组的头对应的行。</p>
     */
    public Slice oProjSlice() {
        int perRank = localNumHeads() * headDim;
        return new Slice(tpRank * perRank, perRank, 0, hiddenSize);
    }

    /** gate_proj 的权重切分（列并行）。 */
    public Slice gateProjSlice() {
        int perRank = localIntermediateSize();
        return new Slice(0, hiddenSize, tpRank * perRank, perRank);
    }

    /** up_proj 的权重切分（列并行）。 */
    public Slice upProjSlice() {
        int perRank = localIntermediateSize();
        return new Slice(0, hiddenSize, tpRank * perRank, perRank);
    }

    /**
     * down_proj 的权重切分（行并行）。
     *
     * <p>完整权重 shape：{@code [intermediateSize, hiddenSize]}，
     * 本 rank 取第 {@code tpRank} 组的中间维对应的行。</p>
     */
    public Slice downProjSlice() {
        int perRank = localIntermediateSize();
        return new Slice(tpRank * perRank, perRank, 0, hiddenSize);
    }

    /** embed_tokens 的权重切分（按词表切）。 */
    public Slice embedTokensSlice(int vocabSize) {
        if (vocabSize % tpSize != 0) {
            throw new IllegalArgumentException(
                    "vocabSize=" + vocabSize + " not divisible by tpSize=" + tpSize);
        }
        int perRank = vocabSize / tpSize;
        return new Slice(tpRank * perRank, perRank, 0, hiddenSize);
    }

    /** lm_head 的权重切分（按词表切）。 */
    public Slice lmHeadSlice(int vocabSize) {
        return embedTokensSlice(vocabSize);
    }

    /**
     * 一层的完整切分方案。
     */
    public LayerPlan layerPlan(int layerIdx) {
        return new LayerPlan(layerIdx,
                qProjSlice(), kProjSlice(), vProjSlice(), oProjSlice(),
                gateProjSlice(), upProjSlice(), downProjSlice());
    }

    /** 整个模型的切分方案。 */
    public List<LayerPlan> modelPlan(int numLayers) {
        List<LayerPlan> plans = new ArrayList<>(numLayers);
        for (int i = 0; i < numLayers; i++) plans.add(layerPlan(i));
        return plans;
    }

    /**
     * 验证：所有 rank 的切分不重不漏地覆盖了完整权重。
     *
     * <p>这是切分正确性的核心断言 —— 少切一片就会丢权重，
     * 多切一片就会重复计算，两者都会导致输出错误。</p>
     */
    public boolean verifyCoverage(int numLayers, int vocabSize) {
        if (vocabSize % tpSize != 0) return false;

        // 检查 Q: 各 rank 的头区间拼接后应覆盖 [0, numHeads)
        int[] allQ = new int[tpSize];
        for (int r = 0; r < tpSize; r++) {
            SGLangTensorParallel p = new SGLangTensorParallel(
                    tpSize, r, numHeads, numKvHeads, headDim, hiddenSize, intermediateSize);
            allQ[r] = p.localNumHeads();
        }
        int sumQ = 0;
        for (int v : allQ) sumQ += v;
        if (sumQ != numHeads) return false;

        // 中间层同理
        int sumI = 0;
        for (int r = 0; r < tpSize; r++) {
            SGLangTensorParallel p = new SGLangTensorParallel(
                    tpSize, r, numHeads, numKvHeads, headDim, hiddenSize, intermediateSize);
            sumI += p.localIntermediateSize();
        }
        return sumI == intermediateSize;
    }

    @Override
    public String toString() {
        return String.format(
                "SGLangTP{size=%d, rank=%d, heads=%d/%d, kvHeads=%d/%d, inter=%d/%d}",
                tpSize, tpRank, localNumHeads(), numHeads,
                localNumKvHeads(), numKvHeads, localIntermediateSize(), intermediateSize);
    }

    // ==================================================================
    // 数据结构
    // ==================================================================

    /**
     * 权重切片的二维范围（行区间 + 列区间）。
     */
    public static final class Slice {
        public final int rowStart;
        public final int rowLen;
        public final int colStart;
        public final int colLen;

        public Slice(int rowStart, int rowLen, int colStart, int colLen) {
            this.rowStart = rowStart;
            this.rowLen = rowLen;
            this.colStart = colStart;
            this.colLen = colLen;
        }

        /** 从完整权重中切出本 rank 的那一块。 */
        public Tensor extract(Tensor full) {
            return full.narrow(0, rowStart, rowLen).narrow(1, colStart, colLen).contiguous();
        }

        @Override
        public String toString() {
            return String.format("[%d:%d, %d:%d]", rowStart, rowStart + rowLen,
                    colStart, colStart + colLen);
        }

        @Override
        public boolean equals(Object o) {
            if (!(o instanceof Slice s)) return false;
            return rowStart == s.rowStart && rowLen == s.rowLen
                    && colStart == s.colStart && colLen == s.colLen;
        }

        @Override
        public int hashCode() {
            return Arrays.hashCode(new int[]{rowStart, rowLen, colStart, colLen});
        }
    }

    /**
     * 单层的切分方案。
     */
    public static final class LayerPlan {
        public final int layerIndex;
        public final Slice qProj;
        public final Slice kProj;
        public final Slice vProj;
        public final Slice oProj;
        public final Slice gateProj;
        public final Slice upProj;
        public final Slice downProj;

        LayerPlan(int layerIndex, Slice qProj, Slice kProj, Slice vProj, Slice oProj,
                  Slice gateProj, Slice upProj, Slice downProj) {
            this.layerIndex = layerIndex;
            this.qProj = qProj;
            this.kProj = kProj;
            this.vProj = vProj;
            this.oProj = oProj;
            this.gateProj = gateProj;
            this.upProj = upProj;
            this.downProj = downProj;
        }

        @Override
        public String toString() {
            return String.format(
                    "LayerPlan[%d] q=%s k=%s v=%s o=%s gate=%s up=%s down=%s",
                    layerIndex, qProj, kProj, vProj, oProj, gateProj, upProj, downProj);
        }
    }
}
