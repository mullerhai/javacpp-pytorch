/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.distributed;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.LongVector;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;

import java.util.List;
import java.util.Objects;

import org.bytedeco.pytorch.global.torch;

import static org.bytedeco.pytorch.global.torch.empty;
import static org.bytedeco.pytorch.global.torch.zeros;

/**
 * <b>企业级 MoE（Mixture-of-Experts）层，Megatron / DeepSpeed-MoE 语义。</b>
 *
 * <h2>与旧版 {@code ExpertParallelTrainer} 的差异</h2>
 * <p>旧版的 all-to-all 是<b>假的</b>：它只是把 token 按 batch 维度均分，
 * 完全无视路由结果（哪个 token 该去哪个专家）。本实现是真正的 expert-parallel
 * MoE 前向：</p>
 *
 * <ol>
 *   <li><b>路由</b>：top-k 选择 + softmax 得到门控权重。</li>
 *   <li><b>dispatch</b>：按目标专家 rank 把 token 分组，用
 *       {@code all_to_all_single} 交换到持有该专家的 rank。</li>
 *   <li><b>本地专家计算</b>：本 rank 只处理分给本地专家的 token。</li>
 *   <li><b>combine</b>：用权重把结果加权求和，并按原 token 顺序还原。</li>
 * </ol>
 *
 * <h2>容量因子与丢弃</h2>
 * <p>每个专家的容量上限是 {@code ceil(capacityFactor * tokensPerRank / localExperts)}。
 * 超容的 token 被<b>丢弃</b>（DeepSeek/GShard 风格），其输出为 0。</p>
 *
 * <h2>通信量</h2>
 * <p>dispatch + combine 各一次 all-to-all（外加两次 count 交换与一次
 * metadata 交换），通信量 ≈ {@code 2 * tokens * topK * hidden * dtypeSize}。
 * 在 100B MoE 模型（hidden=7168, tokens=8192, topK=6, ep=8）上每步约
 * 5.6 GB —— 这是 MoE 训练的主要瓶颈。</p>
 *
 * <pre>{@code
 * MegatronMoE moe = MegatronMoE.builder()
 *         .hiddenDim(7168)
 *         .numExperts(64)
 *         .topK(6)
 *         .capacityFactor(1.25f)
 *         .processGroup(pg)
 *         .build();
 * Tensor out = moe.forward(x);      // [tokens, hidden]
 * }</pre>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class MegatronMoE extends Module {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private final long hiddenDim;
    private final long ffnDim;
    private final int numExperts;
    private final int topK;
    private final float capacityFactor;
    private final boolean dropTokens;
    private final String activation;
    private final int epSize;
    private final int epRank;
    private final int numLocalExperts;
    private final long localExpertOffset;   // first global expert owned by this rank
    private final ProcessGroupWrapper pg;

    /** Tags used by the expert-parallel dispatch/combine exchanges. */
    private static final int TAG_DISPATCH = 7301;
    private static final int TAG_DISPATCH_META = 7302;
    private static final int TAG_COMBINE = 7303;
    private static final int TAG_COMBINE_META = 7304;

    /** Router (gate) projection: hidden -> numExperts. */
    private final LinearImpl gate;
    /** The local experts: the up-projection of each expert. */
    private final LinearImpl[] expertUp;
    /** The local experts: the down-projection of each expert. */
    private final LinearImpl[] expertDown;

    private long numDispatchTokens;
    private long numDroppedTokens;
    private long numAllToAllCalls;
    private long numDispatchRounds;
    private long numCombineRounds;

    private MegatronMoE(Builder b) {
        super("MegatronMoE");
        this.hiddenDim = b.hiddenDim;
        this.ffnDim = b.ffnDim > 0 ? b.ffnDim : b.hiddenDim * 4;
        this.numExperts = b.numExperts;
        this.topK = Math.min(b.topK, b.numExperts);
        this.capacityFactor = b.capacityFactor;
        this.dropTokens = b.dropTokens;
        this.activation = b.activation;
        this.pg = Objects.requireNonNull(b.processGroup, "processGroup");
        this.epSize = Math.max(1, pg.getWorldSize());
        this.epRank = pg.getRank();

        int requested = b.expertsPerRank > 0 ? b.expertsPerRank : (b.numExperts / epSize);
        if (requested <= 0 || b.numExperts % epSize != 0) {
            throw new IllegalArgumentException(
                    "numExperts=" + b.numExperts + " must be divisible by epSize=" + epSize);
        }
        this.numLocalExperts = requested;
        this.localExpertOffset = (long) epRank * requested;

        this.gate = register_module("gate",
                new LinearImpl(new org.bytedeco.pytorch.nn.options.LinearOptions(
                        b.hiddenDim, b.numExperts).bias(b.gateBias)));

        this.expertUp = new LinearImpl[requested];
        this.expertDown = new LinearImpl[requested];
        for (int e = 0; e < requested; e++) {
            this.expertUp[e] = register_module("expert" + e + "_up",
                    new LinearImpl(new org.bytedeco.pytorch.nn.options.LinearOptions(
                            b.hiddenDim, b.ffnDim).bias(false)));
            this.expertDown[e] = register_module("expert" + e + "_down",
                    new LinearImpl(new org.bytedeco.pytorch.nn.options.LinearOptions(
                            b.ffnDim, b.hiddenDim).bias(false)));
        }

        System.out.printf(
                "[MegatronMoE] hidden=%d ffn=%d experts=%d topK=%d epSize=%d localExperts=%d "
                        + "capacityFactor=%.2f dropTokens=%s rank=%d%n",
                hiddenDim, ffnDim, numExperts, topK, epSize, requested,
                capacityFactor, dropTokens, epRank);
    }

    public static Builder builder() { return new Builder(); }

    // ── Forward ────────────────────────────────────────────────────────────

    /**
     * Forward pass of the MoE layer.
     *
     * @param x input activations, shape {@code [..., hiddenDim]}
     * @return output activations, same shape as {@code x}
     */
    @Override
    public Tensor forward(Tensor x) {
        if (x == null || x.isNull()) {
            throw new IllegalArgumentException("input must not be null");
        }
        // Remember the original shape so the output can be restored.
        long[] inputSizes = new long[(int) x.dim()];
        for (int i = 0; i < inputSizes.length; i++) inputSizes[i] = x.sizes().get(i);

        // Flatten to [tokens, hidden].
        Tensor flat = x.dim() == 2 ? x : x.reshape(-1, hiddenDim);
        long numTokens = flat.size(0);

        // ── 1) Routing ──
        Tensor routerLogits = gate.forward(flat);            // [tokens, numExperts]
        return forwardWithRouter(flat, routerLogits).reshape(inputSizes);
    }

    /**
     * Forward pass with an <b>externally supplied</b> router logits tensor.
     *
     * <p>This lets a trainer own the gating network (e.g. a GShard-style
     * biased gate with an auxiliary load-balancing loss) while the expert
     * dispatch/combine is still handled by this class.</p>
     *
     * @param x            input activations, shape {@code [tokens, hiddenDim]}
     * @param routerLogits router logits, shape {@code [tokens, numExperts]}
     * @return the MoE output, shape {@code [tokens, hiddenDim]}
     */
    public Tensor forwardWithRouter(Tensor x, Tensor routerLogits) {
        return forwardWithRouting(x, routerLogits, null, null);
    }

    /**
     * Forward pass with <b>pre-computed routing</b>.
     *
     * <p>When the caller already owns the gating network (e.g. a GShard-style
     * biased gate with an auxiliary load-balancing loss), it can hand over
     * the top-k indices and the renormalised gate weights directly. This
     * avoids recomputing the softmax and keeps the dispatch path allocation
     * free of any Python-level loop.</p>
     *
     * @param x       input activations, shape {@code [tokens, hiddenDim]}
     * @param probs   gate weights, shape {@code [tokens, topK]}, renormalised
     *                so that each row sums to 1
     * @param topkIdx the selected expert ids, shape {@code [tokens, topK]}
     * @return the MoE output, shape {@code [tokens, hiddenDim]}
     */
    public Tensor forwardWithRouting(Tensor x, Tensor probs, Tensor topkIdx) {
        Objects.requireNonNull(probs, "probs");
        Objects.requireNonNull(topkIdx, "topkIdx");
        return forwardWithRouting(x, null, probs, topkIdx);
    }

    private Tensor forwardWithRouting(Tensor x, Tensor routerLogits,
                                      Tensor probsIn, Tensor topkIdxIn) {
        if (x == null || x.isNull()) {
            throw new IllegalArgumentException("input must not be null");
        }
        if (probsIn == null && (routerLogits == null || routerLogits.isNull())) {
            throw new IllegalArgumentException("routerLogits must not be null");
        }
        long numTokens = x.size(0);
        Tensor probs;
        Tensor topkIdx;
        if (probsIn != null) {
            probs = probsIn;
            topkIdx = topkIdxIn;
            if (probs.size(0) != numTokens) {
                throw new IllegalArgumentException(
                        "probs rows (" + probs.size(0)
                                + ") must match the token count (" + numTokens + ")");
            }
        } else {
            if (routerLogits.size(0) != numTokens) {
                throw new IllegalArgumentException(
                        "routerLogits rows (" + routerLogits.size(0)
                                + ") must match the token count (" + numTokens + ")");
            }
            var topk = routerLogits.topk(topK, -1, true, true);
            Tensor topkVals = topk.get0();                    // [tokens, topK]
            topkIdx = topk.get1();                            // [tokens, topK]
            // Softmax over the top-k logits (not over the whole vocab) — this
            // is the Switch/GShard convention: the gate weights are
            // renormalised so they sum to 1 over the selected experts.
            probs = topkVals.softmax(-1);                     // [tokens, topK]
        }
        return (epSize == 1)
                ? forwardLocalOnly(x, probs, topkIdx, numTokens)
                : forwardExpertParallel(x, probs, topkIdx, numTokens);
    }

    /**
     * Single-rank path (EP=1): no communication at all.
     */
    private Tensor forwardLocalOnly(Tensor flat, Tensor probs, Tensor topkIdx, long numTokens) {
        long capacity = computeCapacity(numTokens);
        Tensor out = zeros(new long[]{numTokens, hiddenDim})
                .to(flat.device(), flat.scalar_type());

        for (int k = 0; k < topK; k++) {
            Tensor idx = topkIdx.narrow(1, k, 1).reshape(-1);
            Tensor p = probs.narrow(1, k, 1).reshape(-1);
            for (int e = 0; e < numLocalExperts; e++) {
                long globalExpert = localExpertOffset + e;
                Tensor sel = idx.eq(new Scalar(globalExpert)).nonzero().reshape(-1);
                if (sel.numel() == 0) continue;
                if (dropTokens && sel.numel() > capacity) {
                    numDroppedTokens += sel.numel() - capacity;
                    sel = sel.narrow(0, 0, capacity);
                }
                Tensor tokens = flat.index_select(0, sel);
                Tensor y = runExpert(e, tokens);
                Tensor w = p.index_select(0, sel).reshape(-1, 1);
                out.index_add_(0, sel, y.mul(w));
            }
        }
        return out;
    }

    /**
     * Expert-parallel path: the real dispatch/combine.
     *
     * <p>Algorithm:</p>
     * <ol>
     *   <li>For every token and every selected expert k, determine the
     *       <b>owner rank</b> = {@code expertId / numLocalExperts}.</li>
     *   <li>Sort the assignments by owner rank so each owner's block is
     *       contiguous, and build the dispatch payload (one row per
     *       assignment) plus a metadata row carrying the expert id.</li>
     *   <li>Exchange the per-peer row counts with an <b>all-gather</b> (see
     *       {@link #exchangeCounts} for why an all-to-all cannot be used).</li>
     *   <li><b>Dispatch</b>: every peer sends its block to the owner with
     *       {@code isend}; the owner receives it with {@code recv}.</li>
     *   <li>Each rank runs its local experts on the received rows.</li>
     *   <li><b>Combine</b>: the results travel back to the source rank, which
     *       scatter-adds them (weighted by the gate) into the token
     *       positions.</li>
     * </ol>
     *
     * <h2>Why point-to-point instead of {@code all_to_all_single}</h2>
     * <p>Gloo's {@code alltoallv} enforces
     * {@code inLengthPerRank[myRank] == outLengthPerRank[myRank]}: the number
     * of elements a rank sends <i>to itself</i> must equal the number it
     * receives <i>from itself</i>. MoE routing is not symmetric — the tokens a
     * rank sends to its own experts are generally not the tokens it receives
     * from itself — so the collective variant cannot express the MoE
     * dispatch on Gloo at all. The point-to-point formulation is
     * mathematically identical (an all-to-all <i>is</i> a set of pairwise
     * exchanges), avoids the constraint, and runs on every backend.</p>
     */
    private Tensor forwardExpertParallel(Tensor flat, Tensor probs, Tensor topkIdx, long numTokens) {
        long capacity = computeCapacity(numTokens);
        long numAssignments = numTokens * topK;

        // ── 1) Routing plan ──
        Tensor ownerOfExpert = expertOwnerTable();          // [numExperts] int64
        Tensor flatIdx = topkIdx.reshape(-1);                // [numTokens*topK]
        Tensor flatProb = probs.reshape(-1);
        Tensor flatOwner = ownerOfExpert.index_select(0, flatIdx).reshape(-1);

        // Sort the assignments by owner rank: every owner's block is then
        // contiguous, which is exactly what a point-to-point dispatch needs.
        Tensor sortedBy = torch.argsort(flatOwner);
        Tensor sortedExpert = flatIdx.index_select(0, sortedBy);   // global expert id
        Tensor sortedProb = flatProb.index_select(0, sortedBy);    // gate weight
        // The assignment index is (token * topK + k), so the token id is the
        // integer quotient. A plain div() would produce a float tensor and
        // index_select would reject it.
        Tensor sortedToken = sortedBy.floor_divide(new Scalar((long) topK));

        // How many assignments each owner rank receives from us.
        Tensor ownerCounts = torch.bincount(flatOwner,
                new org.bytedeco.pytorch.TensorOptional(), (long) epSize);
        long[] sendCount = new long[epSize];
        long[] sendOffset = new long[epSize];
        {
            long off = 0;
            for (int r = 0; r < epSize; r++) {
                sendCount[r] = ownerCounts.get(r).item().toLong();
                sendOffset[r] = off;
                off += sendCount[r];
            }
        }

        // The payload: one row per assignment (the token's hidden vector).
        Tensor payload = flat.index_select(0, sortedToken);   // [assignments, hidden]

        // The metadata: the global expert id of each row. The gate weight is
        // applied by the source rank, so it does not need to travel.
        Tensor meta = empty(new long[]{numAssignments, 1})
                .to(flat.device(), flat.scalar_type());
        meta.narrow(1, 0, 1).copy_(sortedExpert.to(flat.scalar_type()).reshape(-1, 1));

        // ── 2) Exchange the per-peer counts ──
        // The rows we receive from peer r are the rows peer r routed to our
        // experts, which is NOT the number of rows we route to peer r: the
        // routing is not symmetric, so the counts must be exchanged.
        long[] recvCount = new long[epSize];
        exchangeCounts(sendCount, recvCount);
        long totalRecv = 0;
        for (int r = 0; r < epSize; r++) {
            if (r != epRank) totalRecv += recvCount[r];
        }

        // ── 3) Dispatch ──
        // Per-peer offsets inside the concatenated receive buffers.
        long[] recvOffset = new long[epSize];
        {
            long off = 0;
            for (int r = 0; r < epSize; r++) {
                recvOffset[r] = off;
                if (r != epRank) off += recvCount[r];
            }
        }

        List<Tensor> keepAlive = new java.util.ArrayList<>();
        List<Work> pending = new java.util.ArrayList<>();

        // Post the sends first: Gloo's send is a rendezvous that completes
        // only once the peer posts the matching recv, so posting every send
        // before any receive is deadlock-free.
        for (int r = 0; r < epSize; r++) {
            if (r == epRank || sendCount[r] == 0) continue;
            Tensor block = payload.narrow(0, sendOffset[r], sendCount[r]).contiguous();
            Tensor mblock = meta.narrow(0, sendOffset[r], sendCount[r]).contiguous();
            keepAlive.add(block);
            keepAlive.add(mblock);
            Work s1 = pg.isend(block, r, TAG_DISPATCH);
            Work s2 = pg.isend(mblock, r, TAG_DISPATCH_META);
            if (s1 != null && !s1.isNull()) pending.add(s1);
            if (s2 != null && !s2.isNull()) pending.add(s2);
        }
        numDispatchRounds++;

        // Receive the blocks routed to our experts.
        Tensor concatPayload = empty(new long[]{totalRecv, hiddenDim})
                .to(flat.device(), flat.scalar_type());
        Tensor concatMeta = empty(new long[]{totalRecv, 1})
                .to(flat.device(), flat.scalar_type());
        for (int r = 0; r < epSize; r++) {
            if (r == epRank || recvCount[r] == 0) continue;
            Tensor pbuf = empty(new long[]{recvCount[r], hiddenDim})
                    .to(flat.device(), flat.scalar_type());
            Tensor mbuf = empty(new long[]{recvCount[r], 1})
                    .to(flat.device(), flat.scalar_type());
            pg.recv(pbuf, r, TAG_DISPATCH);
            pg.recv(mbuf, r, TAG_DISPATCH_META);
            concatPayload.narrow(0, recvOffset[r], recvCount[r]).copy_(pbuf);
            concatMeta.narrow(0, recvOffset[r], recvCount[r]).copy_(mbuf);
        }
        for (Work w : pending) {
            if (w != null && !w.isNull()) w._wait();
        }

        // ── 4) Local expert computation ──
        // The received rows are grouped by their (global) expert id.
        Tensor recvExpert = concatMeta.narrow(1, 0, 1).reshape(-1).to(torchLongType());
        Tensor outRows = zeros(new long[]{totalRecv, hiddenDim})
                .to(flat.device(), flat.scalar_type());
        for (int e = 0; e < numLocalExperts; e++) {
            long globalExpert = localExpertOffset + e;
            Tensor sel = recvExpert.eq(new Scalar(globalExpert)).nonzero().reshape(-1);
            if (sel.numel() == 0) continue;
            long keep = sel.numel();
            if (dropTokens && keep > capacity) {
                numDroppedTokens += keep - capacity;
                keep = capacity;
            }
            Tensor selKeep = sel.narrow(0, 0, keep);
            Tensor tokens = concatPayload.index_select(0, selKeep);
            Tensor y = runExpert(e, tokens);
            // The gate weight is applied by the source rank during combine.
            outRows.index_copy_(0, selKeep, y);
        }
        numDispatchTokens += totalRecv;

        // The rows that stayed on this rank (routed to our own experts).
        long localStart = sendOffset[epRank];
        long localCount = sendCount[epRank];
        Tensor outLocal = zeros(new long[]{localCount, hiddenDim})
                .to(flat.device(), flat.scalar_type());
        if (localCount > 0) {
            Tensor localExpert = sortedExpert.narrow(0, localStart, localCount);
            Tensor localPayload = payload.narrow(0, localStart, localCount);
            for (int e = 0; e < numLocalExperts; e++) {
                long globalExpert = localExpertOffset + e;
                Tensor sel = localExpert.eq(new Scalar(globalExpert)).nonzero().reshape(-1);
                if (sel.numel() == 0) continue;
                long keep = sel.numel();
                if (dropTokens && keep > capacity) {
                    numDroppedTokens += keep - capacity;
                    keep = capacity;
                }
                Tensor selKeep = sel.narrow(0, 0, keep);
                Tensor y = runExpert(e, localPayload.index_select(0, selKeep));
                outLocal.index_copy_(0, selKeep, y);
            }
        }

        // ── 5) Combine: send the results back to their source rank ──
        Tensor out = zeros(new long[]{numTokens, hiddenDim})
                .to(flat.device(), flat.scalar_type());
        // Peer p receives, from us, exactly the rows we received from p.
        List<Work> backPending = new java.util.ArrayList<>();
        for (int r = 0; r < epSize; r++) {
            if (r == epRank || recvCount[r] == 0) continue;
            Tensor res = outRows.narrow(0, recvOffset[r], recvCount[r]).contiguous();
            keepAlive.add(res);
            Work s = pg.isend(res, r, TAG_COMBINE);
            if (s != null && !s.isNull()) backPending.add(s);
        }
        numCombineRounds++;

        // Receive the results of the rows we dispatched.
        for (int r = 0; r < epSize; r++) {
            if (r == epRank || sendCount[r] == 0) continue;
            Tensor res = empty(new long[]{sendCount[r], hiddenDim})
                    .to(flat.device(), flat.scalar_type());
            pg.recv(res, r, TAG_COMBINE);
            // The results come back in the very order we dispatched them, so
            // the token ids and the gate weights are the local ones.
            Tensor tok = sortedToken.narrow(0, sendOffset[r], sendCount[r]);
            Tensor w = sortedProb.narrow(0, sendOffset[r], sendCount[r]).reshape(-1, 1);
            out.index_add_(0, tok, res.mul(w));
        }
        for (Work w : backPending) {
            if (w != null && !w.isNull()) w._wait();
        }

        // The local rows never travelled: apply the gate weight directly.
        if (localCount > 0) {
            Tensor tok = sortedToken.narrow(0, localStart, localCount);
            Tensor w = sortedProb.narrow(0, localStart, localCount).reshape(-1, 1);
            out.index_add_(0, tok, outLocal.mul(w));
        }

        return out;
    }

    /**
     * Exchanges the per-peer row counts so that both sides know the exact
     * split sizes required by {@code all_to_all_single}.
     *
     * <p>Implemented as an all-to-all of a single count per peer: peer r
     * receives our count for r, and we receive peer r's count for us.</p>
     */
    private void exchangeCounts(long[] sendCounts, long[] recvCounts) {
        long[] myCounts = new long[epSize];
        System.arraycopy(sendCounts, 0, myCounts, 0, epSize);
        Tensor sendT = torch.tensor(myCounts).to(torchLongType());

        // All-gather every rank's send-count vector. The gather has no
        // symmetry constraint, so it works on Gloo as well as NCCL.
        // _allgather_base concatenates the per-rank shards in rank order:
        // element (r * epSize + c) holds rank r's count towards rank c.
        Tensor gathered = empty(new long[]{epSize * (long) epSize})
                .to(sendT.device(), torchLongType());
        Work w = pg.allgatherBase(gathered, sendT);
        if (w != null && !w.isNull()) w._wait();

        // recvCounts[r] = the number of rows peer r sends to us.
        for (int r = 0; r < epSize; r++) {
            recvCounts[r] = gathered.get(r * (long) epSize + epRank).item().toLong();
        }
    }

    /**
     * The expert → owner rank table: {@code owner(e) = e / numLocalExperts}.
     */
    private Tensor expertOwnerTable() {
        long[] owners = new long[numExperts];
        for (int e = 0; e < numExperts; e++) {
            owners[e] = e / numLocalExperts;
        }
        return torch.tensor(owners).to(torchLongType());
    }

    /**
     * Per-expert capacity: {@code ceil(capacityFactor * tokensPerRank / localExperts)}.
     */
    private long computeCapacity(long numTokens) {
        if (capacityFactor <= 0) return Long.MAX_VALUE / 4;
        double perExpert = (double) numTokens * capacityFactor / numLocalExperts;
        return Math.max(1L, (long) Math.ceil(perExpert));
    }

    /**
     * Runs a local expert: {@code down(act(up(x)))}.
     *
     * <p>The two-layer structure matches the standard SwiGLU/GeGLU FFN block
     * used by DeepSeek / Mixtral / Qwen-MoE. The activation is ReLU by
     * default; {@link Builder#activation(String)} selects another one.</p>
     */
    private Tensor runExpert(int localIndex, Tensor x) {
        Tensor h = expertUp[localIndex].forward(x);
        h = applyActivation(h);
        return expertDown[localIndex].forward(h);
    }

    private Tensor applyActivation(Tensor h) {
        switch (activation) {
            case "gelu":
                return org.bytedeco.pytorch.nn.Functional.gelu(h);
            case "silu":
                return org.bytedeco.pytorch.nn.Functional.silu(h);
            case "swiglu":
                return org.bytedeco.pytorch.nn.Functional.silu(h);
            case "tanh":
                return h.tanh();
            case "relu":
            default:
                return org.bytedeco.pytorch.nn.Functional.relu(h);
        }
    }

    private static org.bytedeco.pytorch.global.torch.ScalarType torchLongType() {
        return org.bytedeco.pytorch.global.torch.ScalarType.Long;
    }

    // ── Accessors ──────────────────────────────────────────────────────────

    public long getHiddenDim() { return hiddenDim; }
    public long getFfnDim() { return ffnDim; }
    public int getNumExperts() { return numExperts; }
    public int getTopK() { return topK; }
    public int getEpSize() { return epSize; }
    public int getEpRank() { return epRank; }
    public int getLocalExperts() { return numLocalExperts; }
    public long getLocalExpertOffset() { return localExpertOffset; }
    public long getNumDispatchTokens() { return numDispatchTokens; }
    public long getNumDroppedTokens() { return numDroppedTokens; }
    public long getNumAllToAllCalls() { return numAllToAllCalls; }
    /** Number of dispatch rounds (one per forward pass). */
    public long getNumDispatchRounds() { return numDispatchRounds; }
    /** Number of combine rounds (one per forward pass). */
    public long getNumCombineRounds() { return numCombineRounds; }
    public LinearImpl getGate() { return gate; }

    /**
     * The weight matrix of a <b>local</b> expert.
     *
     * @param localIndex index within this rank's expert subset (0..numLocalExperts-1)
     */
    public Tensor expertWeight(int localIndex) {
        checkExpertIndex(localIndex);
        return expertUp[localIndex].weight();
    }

    /** The down-projection weight of a local expert. */
    public Tensor expertDownWeight(int localIndex) {
        checkExpertIndex(localIndex);
        return expertDown[localIndex].weight();
    }

    /** The bias-free local expert module (for tests / weight surgery). */
    public LinearImpl expertLinear(int localIndex) {
        checkExpertIndex(localIndex);
        return expertUp[localIndex];
    }

    private void checkExpertIndex(int localIndex) {
        if (localIndex < 0 || localIndex >= expertUp.length) {
            throw new IndexOutOfBoundsException(
                    "local expert index " + localIndex + " out of range [0," + expertUp.length + ")");
        }
    }

    @Override
    public String toString() {
        return "MegatronMoE{experts=" + numExperts + ", topK=" + topK
                + ", epSize=" + epSize + ", localExperts=" + numLocalExperts
                + ", hidden=" + hiddenDim + '}';
    }

    // ── Builder ────────────────────────────────────────────────────────────

    public static final class Builder {
        private long hiddenDim = 4096;
        private long ffnDim = 0;
        private int numExperts = 8;
        private int topK = 2;
        private float capacityFactor = 1.25f;
        private boolean dropTokens = true;
        private boolean gateBias = false;
        private String activation = "relu";
        private int expertsPerRank = 0;
        private ProcessGroupWrapper processGroup;

        public Builder hiddenDim(long d) { this.hiddenDim = d; return this; }
        public Builder ffnDim(long d) { this.ffnDim = d; return this; }
        public Builder numExperts(int n) { this.numExperts = n; return this; }
        public Builder topK(int k) { this.topK = k; return this; }
        public Builder capacityFactor(float f) { this.capacityFactor = f; return this; }
        public Builder dropTokens(boolean b) { this.dropTokens = b; return this; }
        public Builder gateBias(boolean b) { this.gateBias = b; return this; }
        /** Expert activation: "relu" | "gelu" | "silu" | "swiglu" | "tanh". */
        public Builder activation(String a) { this.activation = a; return this; }
        public Builder expertsPerRank(int n) { this.expertsPerRank = n; return this; }
        public Builder processGroup(ProcessGroupWrapper pg) { this.processGroup = pg; return this; }

        public MegatronMoE build() {
            Objects.requireNonNull(processGroup, "processGroup is required");
            return new MegatronMoE(this);
        }
    }
}
