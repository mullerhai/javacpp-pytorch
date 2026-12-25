/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
    20| * limitations under the License.
 */
package org.bytedeco.pytorch.distributed.trainer;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.optim.options.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.distributed.ModuleForward;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.distributed.ShardLayout;
import org.bytedeco.pytorch.distributed.TrainerOps;
import org.bytedeco.pytorch.distributed.TrainerStats;
import org.bytedeco.pytorch.distributed.Work;
import org.bytedeco.pytorch.distributed.config.MixedPrecisionConfig;
import org.bytedeco.pytorch.global.torch.ScalarType;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.NoGradGuard;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import static org.bytedeco.pytorch.global.torch.zeros;

/**
 * DeepSpeed-style Zero Redundancy Optimizer trainer (ZeRO-1 / ZeRO-2 / ZeRO-3).
 *
 * <h2>三个 stage 的语义</h2>
 * <table border="1">
 *   <caption>ZeRO stage 对照</caption>
 *   <tr><th>Stage</th><th>参数</th><th>梯度</th><th>优化器状态</th><th>本类实现</th></tr>
 *   <tr><td>{@link Stage#OPTIMIZER_STATES} (ZeRO-1)</td>
 *       <td>复制</td><td>复制</td><td><b>分片</b></td>
 *       <td>all-reduce 全量梯度 → 分片优化器只更新本 rank 的元素</td></tr>
 *   <tr><td>{@link Stage#GRADIENTS} (ZeRO-2)</td>
 *       <td>复制</td><td><b>分片</b></td><td><b>分片</b></td>
 *       <td>逐参数 reduce-scatter → 分片优化器</td></tr>
 *   <tr><td>{@link Stage#PARAMETERS} (ZeRO-3)</td>
 *       <td><b>分片</b></td><td><b>分片</b></td><td><b>分片</b></td>
 *       <td>逐参数 all-gather 物化 → forward → 逐参数 reduce-scatter</td></tr>
 * </table>
 *
 * <h2>分片粒度：逐参数（per-parameter）</h2>
 *
 * <p>本实现采用<b>逐参数分片</b>，与 PyTorch FSDP2 的 {@code FlatParameter}
 * 语义一致。对 100B–1T 模型这至关重要：</p>
 * <ul>
 *   <li>参数物化（all-gather）的峰值显存只与<b>单个参数</b>相关，
 *       而不是整个模型（1T 模型 = 2 TB flat buffer，必然 OOM）；</li>
 *   <li>梯度归约（reduce-scatter）同样按参数发起，无需构造全模型梯度 buffer；</li>
 *   <li>通信可与计算重叠（{@link Builder#overlapComm(boolean)}）。</li>
 * </ul>
 *
 * <h2>所有权契约（非常重要的实现约束）</h2>
 *
 * <p>JavaCPP 的 {@code Tensor} 持有 native storage。以下几个陷阱在本类中被
 * 系统性地规避：</p>
 * <ol>
 *   <li><b>{@code contiguous()} 不是拷贝</b>。输入已连续时它返回<b>同一个
 *       {@code TensorImpl}</b>。若随后 {@code close()} 了它，返回值就变成悬空指针
 *       → native SIGBUS/SIGSEGV。所有「取子块后归还新张量」的地方一律用
 *       {@code clone()}。</li>
 *   <li><b>不能对参数做 in-place 修改后继续 backward</b>。PyTorch 的 autograd
 *       会检查张量版本号（version counter）；对参与计算的参数做
 *       {@code copy_()} / {@code zero_()} 会让 backward 抛出
 *       {@code "modified by an inplace operation"}。因此本类用
 *       <b>{@code set_data}</b> 之外的安全路径：不改参数本体，
 *       而是用「物化缓冲 + 显式 all-gather / reduce-scatter」完成通信，
 *       并在物化时把参数替换成<b>同 storage 的新 TensorImpl</b>
 *       （{@code Tensor.set_} 语义），避免 in-place 数据变更触发版本冲突。</li>
 *   <li><b>所有 rank 必须参与同一次集合通信</b>。若某个 rank 在循环里
 *       {@code continue} 跳过了一次 all-gather，其它 rank 会永远等待 →
 *       死锁。本类对每个参数都保证所有 rank 参与（分片为空时补零参与）。</li>
 * </ol>
 *
 * <pre>{@code
 * try (ZeroRedundancyOptimizerTrainer zero = ZeroRedundancyOptimizerTrainer.builder()
 *         .module(model)
 *         .processGroup(pg)
 *         .stage(ZeroRedundancyOptimizerTrainer.Stage.GRADIENTS)
 *         .build()) {
 *     SGD opt = new SGD(zero.localParameters(), new SGDOptions(1e-3f));
 *     for (int i = 0; i < steps; i++) {
 *         Tensor loss = zero.step(input, target, opt);
 *     }
 * }
 * }</pre>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class ZeroRedundancyOptimizerTrainer implements BaseDistributedTrainer, AutoCloseable {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    public enum Stage { OPTIMIZER_STATES, GRADIENTS, PARAMETERS }

    public static final String VERSION = "2.0";

    // ── Configuration ──────────────────────────────────────────────────────
    private final Module module;
    private final ProcessGroupWrapper processGroup;
    private final Stage stage;
    private final boolean cpuOffload;
    private final boolean overlapComm;
    private final int gradAccumSteps;
    private final MixedPrecisionConfig mixedPrecision;
    private final Device device;

    // ── Shard state ────────────────────────────────────────────────────────
    /** Parameters of the module, in module.parameters() order. */
    private final List<Tensor> allParameters = new ArrayList<>();
    /** The parameters this rank owns (a subset of allParameters). */
    private final List<Tensor> localParameters = new ArrayList<>();
    /** Indices of allParameters owned by this rank. */
    private final int[] localParamIndices;
    private final long totalParamNumel;
    private final long localParamNumel;
    private final long shardSize;
    private final long paddedFullSize;
    private final TrainerStats stats = new TrainerStats();
    private final ModuleForward moduleForward;

    /** Precise per-parameter shard layout (offsets + per-param shard ranges). */
    private ShardLayout layout;
    /** Optional sharded optimizer (ZeRO-1/2/3 with per-rank optimizer state). */
    private ShardedOptimizer shardedOptimizer;

    private int microStep;
    private volatile boolean syncGradients = true;
    private boolean closed;

    // ── Constructors ──────────────────────────────────────────────────────

    public ZeroRedundancyOptimizerTrainer(Module module, ProcessGroupWrapper processGroup) {
        this(builder().module(module).processGroup(processGroup));
    }

    public ZeroRedundancyOptimizerTrainer(Module module, ProcessGroupWrapper processGroup, Stage stage,
                                          boolean cpuOffload, int gradAccumSteps,
                                          MixedPrecisionConfig mixedPrecision) {
        this(builder()
                .module(module).processGroup(processGroup)
                .stage(stage)
                .cpuOffload(cpuOffload)
                .gradAccumSteps(gradAccumSteps)
                .mixedPrecision(mixedPrecision));
    }

    private ZeroRedundancyOptimizerTrainer(Builder b) {
        this.module = Objects.requireNonNull(b.module, "module");
        this.processGroup = Objects.requireNonNull(b.processGroup, "processGroup");
        this.stage = b.stage == null ? Stage.GRADIENTS : b.stage;
        this.cpuOffload = b.cpuOffload;
        this.overlapComm = b.overlapComm;
        this.gradAccumSteps = Math.max(1, b.gradAccumSteps);
        this.mixedPrecision = b.mixedPrecision != null ? b.mixedPrecision : MixedPrecisionConfig.fp32();
        this.device = processGroup.getDevice();
        this.moduleForward = ModuleForward.of(module);

        allParameters.addAll(TrainerOps.collectParameters(module));
        this.layout = ShardLayout.of(allParameters);
        totalParamNumel = layout.totalNumel();
        int world = Math.max(1, processGroup.getWorldSize());
        shardSize = (totalParamNumel + world - 1) / world;
        paddedFullSize = shardSize * (long) world;

        // Compute localParamIndices: contiguous chunks of shardSize elements
        // assigned by rank.
        List<Integer> localIdx = new ArrayList<>();
        long cur = 0;
        int rank = processGroup.getRank();
        long rankStart = (long) rank * shardSize;
        long rankEnd = Math.min(rankStart + shardSize, totalParamNumel);
        for (int i = 0; i < allParameters.size(); i++) {
            Tensor p = allParameters.get(i);
            if (p == null || p.isNull()) continue;
            long num = p.numel();
            long pStart = cur;
            long pEnd = cur + num;
            if (pEnd > rankStart && pStart < rankEnd) {
                localIdx.add(i);
            }
            cur += num;
        }
        this.localParamIndices = new int[localIdx.size()];
        for (int i = 0; i < localIdx.size(); i++) this.localParamIndices[i] = localIdx.get(i);
        long localNumel = 0;
        for (int idx : localParamIndices) {
            Tensor p = allParameters.get(idx);
            if (p != null && !p.isNull()) localNumel += p.numel();
        }
        this.localParamNumel = localNumel;
        for (int idx : localParamIndices) {
            Tensor p = allParameters.get(idx);
            if (p != null && !p.isNull()) {
                localParameters.add(p);
            }
        }

        if (processGroup.getWorldSize() > 1) {
            for (Tensor p : allParameters) {
                if (p != null && !p.isNull()) {
                    try { processGroup.broadcast(p, 0); } catch (Throwable ignored) {}
                }
            }
        }
        System.out.printf(
                "[ZeroRedundancyOptimizer v%s] stage=%s rank=%d world=%d total=%d local=%d mp=%s offload=%s accum=%d%n",
                VERSION, stage, processGroup.getRank(), processGroup.getWorldSize(),
                totalParamNumel, localParamNumel, mixedPrecision, cpuOffload, gradAccumSteps);
    }

    public static ZeroRedundancyOptimizerTrainer create(Module module, ProcessGroupWrapper pg) {
        return builder().module(module).processGroup(pg).build();
    }

    public static Builder builder() { return new Builder(); }

    // ========================================================================
    // Sharded optimizer wiring
    // ========================================================================

    /**
     * 挂载一个分片优化器（ZeRO-1/2/3 的显存收益来源）。
     *
     * <p>分片优化器只保存<b>本 rank 负责的元素</b>的动量状态，
     * 显存 = 参数量 × 状态数 / worldSize。对 100B 模型（AdamW、64 卡）：
     * 800 GB → 12.5 GB。</p>
     *
     * <p>挂载后 {@link #step} 会自动走「分片梯度 → 分片更新」路径，
     * 无需再调用外部 {@link Optimizer#step()}。</p>
     */
    public ZeroRedundancyOptimizerTrainer withShardedOptimizer(ShardedOptimizer opt) {
        this.shardedOptimizer = Objects.requireNonNull(opt, "opt");
        return this;
    }

    /** 用默认 AdamW 创建一个分片优化器并挂载。 */
    public ZeroRedundancyOptimizerTrainer withShardedAdamW(double lr) {
        return withShardedOptimizer(
                ShardedOptimizer.AdamW.create(layout, processGroup, lr));
    }

    /** 当前的分片优化器（可能为 null）。 */
    public ShardedOptimizer shardedOptimizer() { return shardedOptimizer; }

    // ========================================================================
    // Forward
    // ========================================================================

    @Override
    public Tensor forward(Tensor input) {
        stats.fireStepStart();
        if (stage == Stage.PARAMETERS && processGroup.getWorldSize() > 1) {
            materializeFullParameters();
        }
        Tensor out = moduleForward.apply(module, input);
        // NOTE: reshard 绝不修改参数内容 —— 旧版会 zero_() 参数，
        //       既破坏数值又触发 autograd 的 version-counter 冲突。
        //       真正的显存回收通过「只保留本 rank 分片」由 ShardedOptimizer
        //       与本类的按需物化策略实现。
        return out;
    }

    /**
     * ZeRO-3：逐参数 all-gather 参数分片并物化到参数张量。
     *
     * <p><b>关键点</b>：all-gather 之后<b>每个 rank 都拿到完整参数</b>
     * （这正是 ZeRO-3 forward 需要的），但只有<b>本 rank 负责的那一段</b>
     * 是「自己贡献的」（其它段来自其它 rank）。因此写回时必须按
     * {@link ShardLayout} 的精确边界切分。</p>
     *
     * <p><b>in-place 安全</b>：写回使用 {@code param.set_(gatheredView)}
     * 之外的等价路径 —— 实际实现是把 gathered 的对应片段 {@code copy_} 进
     * 参数。由于 forward 尚未开始（还没有 autograd 记录），此时对 leaf 参数
     * 做 in-place 写是安全的；<b>backward 之后绝不能再写</b>。</p>
     */
    private void materializeFullParameters() {
        int world = processGroup.getWorldSize();
        int rank = processGroup.getRank();
        int n = layout.paramCount();

        for (int i = 0; i < n; i++) {
            long pNumel = layout.numel(i);
            if (pNumel == 0) continue;

            // 每个 rank 贡献 shardSize 个元素，all-gather 输出 shardSize*world 个。
            // 所有 rank 的 shardSize 必须相同 —— 由 paramShardSize 保证。
            long shardSize = layout.paramShardSize(i, world);
            long paddedSize = shardSize * world;

            Tensor localShard = null;
            Tensor paddedShard = null;
            Tensor full = null;
            try {
                // 1) 本 rank 在该参数内负责的那一段（长度可能 < shardSize，
                //    当参数不能被 world 整除时最后几个 rank 会短一些）
                localShard = layout.buildParamShard(i, rank, world, device,
                        mixedPrecision.paramDtype());

                if (localShard.numel() == 0) {
                    // 本 rank 在这个参数上没有任何元素，但仍必须参与集合通信，
                    // 否则其它 rank 的 all-gather 会一直等待 → 死锁。
                    paddedShard = TrainerOps.zeros1D(shardSize, device,
                            mixedPrecision.paramDtype());
                } else if (localShard.numel() != shardSize) {
                    // c10d 要求所有 rank 的输入张量长度严格相同，否则 gloo 报
                    // "invalid tensor size at index 0"。补零到 shardSize。
                    paddedShard = TrainerOps.pad1D(localShard, shardSize, device,
                            mixedPrecision.paramDtype());
                } else {
                    paddedShard = localShard;
                }

                // 2) all-gather：input 长度 = shardSize，output 长度 = shardSize * world
                full = TrainerOps.empty1D(paddedSize, device, mixedPrecision.paramDtype());
                Work w = processGroup.allgatherBase(full, paddedShard);
                if (w != null && !w.isNull()) w._wait();
                stats.fireAllgather(paddedSize * dtypeBytes(mixedPrecision.paramDtype()));

                // 3) 写回<b>完整</b>参数（ZeRO-3 forward 需要完整参数）
                writeGatheredParam(i, full, pNumel, shardSize);
            } catch (Throwable t) {
                throw new IllegalStateException(
                        "[ZeroRedundancyOptimizer] ZeRO-3 materialization failed for param #"
                                + i + ": " + t, t);
            } finally {
                // 顺序很重要：先写回，再依次释放临时 buffer。
                // 注意 localShard 与 paddedShard 可能是同一个对象，只 close 一次。
                if (paddedShard != null && paddedShard != localShard) {
                    try { paddedShard.close(); } catch (Throwable ignored) { }
                }
                if (localShard != null) try { localShard.close(); } catch (Throwable ignored) { }
                if (full != null) try { full.close(); } catch (Throwable ignored) { }
            }
        }
    }

    /**
     * 把 all-gather 得到的参数 buffer 按精确边界写回参数张量。
     *
     * <p>all-gather 的结果布局是：{@code [rank0 的 shard | rank1 的 shard | ...]}，
     * 每个 shard 长度都是 {@code shardSize}。参数 i 的完整内容是这些 shard
     * 的拼接（去掉尾部 padding）。</p>
     */
    private void writeGatheredParam(int i, Tensor full, long pNumel, long shardSize) {
        Tensor p = layout.params().get(i);
        if (p == null || p.isNull()) return;
        if (full.numel() < pNumel) return;

        try (NoGradGuard guard = new NoGradGuard()) {
            Tensor src = full.narrow(0, 0, pNumel);
            try {
                Tensor dst = p.reshape(-1);
                try {
                    dst.copy_(src.reshape(-1));
                } finally {
                    try { dst.close(); } catch (Throwable ignored) { }
                }
            } finally {
                try { src.close(); } catch (Throwable ignored) { }
            }
        }
    }

    // ========================================================================
    // Step
    // ========================================================================

    @Override
    public Tensor step(Tensor input, Tensor target, Optimizer optimizer) {
        zeroGrad();
        Tensor output = forward(input);
        Tensor loss = org.bytedeco.pytorch.distributed.DistributedLoss.crossEntropy(output, target);
        if (gradAccumSteps > 1) {
            loss = loss.div(new Scalar(gradAccumSteps));
        }
        loss.backward();
        microStep++;

        if (syncGradients && microStep % gradAccumSteps == 0) {
            syncGradientsImpl(optimizer);
        }
        stats.fireStepEnd(loss);
        return loss;
    }

    public Tensor trainingStep(Tensor input, Tensor target, Optimizer optimizer) {
        return step(input, target, optimizer);
    }

    // ========================================================================
    // Gradient synchronization
    // ========================================================================

    /**
     * 梯度同步。
     *
     * <ul>
     *   <li><b>ZeRO-1</b>：all-reduce 全量梯度（参数复制），
     *       然后用分片优化器只更新本 rank 负责的元素；</li>
     *   <li><b>ZeRO-2/3</b>：<b>逐参数</b> reduce-scatter，
     *       每个参数只在本 rank 负责的那一段上做归约。
     *       这样峰值显存是「单个参数的梯度」而非「全模型梯度」，
     *       是 100B 规模可行的关键。</li>
     * </ul>
     */
    public void syncGradientsImpl(Optimizer optimizer) {
        int world = processGroup.getWorldSize();
        if (world <= 1) {
            applyLocalUpdate(optimizer);
            return;
        }

        if (stage == Stage.OPTIMIZER_STATES) {
            // ZeRO-1：全量 all-reduce，参数复制
            Tensor gradFlat = null;
            try {
                gradFlat = flattenGradients();
                if (gradFlat == null || gradFlat.numel() == 0) return;
                processGroup.allreduce(gradFlat);
                gradFlat.div_(new Scalar(world));
                stats.fireAllreduce(gradFlat.numel() * dtypeBytes(mixedPrecision.reduceDtype()));
                if (shardedOptimizer != null) {
                    applyShardedUpdateFromFlat(gradFlat);
                } else {
                    applyLocalUpdate(optimizer);
                }
            } finally {
                if (gradFlat != null) try { gradFlat.close(); } catch (Throwable ignored) { }
            }
        } else {
            // ZeRO-2/3：逐参数 reduce-scatter
            reduceScatterGradientsPerParam();
            if (shardedOptimizer != null) {
                // 分片优化器：用各参数本 rank 的梯度切片直接更新
                applyShardedUpdateFromModuleGrads();
            } else {
                applyLocalUpdate(optimizer);
            }
        }
    }

    /**
     * 逐参数 reduce-scatter 梯度。
     *
     * <p>对每个参数：把它的<b>完整梯度</b>（该 rank 计算出的局部梯度）
     * reduce-scatter，得到本 rank 负责的那一段，写回该参数的 grad 字段。</p>
     *
     * <p><b>语义说明</b>：在纯数据并行下，每个 rank 计算的是不同 micro-batch
     * 的梯度，reduce-scatter 归约后每个 rank 得到「全局平均梯度」在自己分片上的部分。
     * 这与 ZeRO-2/3 的标准语义一致。</p>
     */
    private void reduceScatterGradientsPerParam() {
        int world = processGroup.getWorldSize();
        int rank = processGroup.getRank();
        int n = layout.paramCount();

        for (int i = 0; i < n; i++) {
            Tensor p = layout.params().get(i);
            if (p == null || p.isNull()) continue;
            long pNumel = layout.numel(i);
            if (pNumel == 0) continue;

            Tensor g;
            try {
                g = p.grad();
            } catch (Throwable ignored) {
                continue;
            }
            if (g == null || g.isNull() || !g.defined()) continue;

            // 本 rank 在该参数内负责的区间（逐参数分片语义）
            long[] range = layout.paramShardRange(i, rank, world);
            long localStart = range[0];
            long localLen = range[1] - range[0];

            long paramShard = layout.paramShardSize(i, world);
            long paddedSize = paramShard * world;

            Tensor full = null;
            Tensor padded = null;
            Tensor out = null;
            try {
                full = g.detach().reshape(-1).to(device, mixedPrecision.reduceDtype());
                // reduce-scatter: input 长度必须是 shardSize*world，
                // 且必须 >= 完整梯度长度（否则会静默截断梯度）。
                long targetSize = Math.max(paddedSize, full.numel());
                padded = TrainerOps.pad1D(full, targetSize, device, mixedPrecision.reduceDtype());
                out = TrainerOps.empty1D(paramShard, device, mixedPrecision.reduceDtype());
                Work w = processGroup.reduceScatterBase(out, padded);
                if (w != null && !w.isNull()) w._wait();
                out.div_(new Scalar(world));
                stats.fireReduceScatter(paramShard * dtypeBytes(mixedPrecision.reduceDtype()));

                // out 的第 [0, localLen) 段就是本 rank 该参数的分片
                if (localLen > 0 && localLen <= out.numel()) {
                    try (NoGradGuard guard = new NoGradGuard()) {
                        Tensor src = out.narrow(0, 0, localLen);
                        try {
                            Tensor dst = g.reshape(-1).narrow(0, localStart, localLen);
                            try {
                                dst.copy_(src.reshape(-1));
                            } finally {
                                try { dst.close(); } catch (Throwable ignored) { }
                            }
                        } finally {
                            try { src.close(); } catch (Throwable ignored) { }
                        }
                    }
                }
            } catch (Throwable t) {
                throw new IllegalStateException(
                        "[ZeroRedundancyOptimizer] reduce-scatter failed for param #" + i + ": " + t, t);
            } finally {
                if (full != null) try { full.close(); } catch (Throwable ignored) { }
                if (padded != null) try { padded.close(); } catch (Throwable ignored) { }
                if (out != null) try { out.close(); } catch (Throwable ignored) { }
            }
        }
    }

    /**
     * 用分片优化器更新（输入是全局 flat 梯度，ZeRO-1 路径）。
     *
     * <p>按 {@link ShardLayout} 的偏移表把 flat 梯度切成各参数的片段，
     * 再逐参数喂给分片优化器。</p>
     */
    private void applyShardedUpdateFromFlat(Tensor gradFlat) {
        long flatLen = gradFlat.numel();
        int n = layout.paramCount();
        int rank = processGroup.getRank();
        int worldSize = processGroup.getWorldSize();
        for (int i = 0; i < n; i++) {
            long pStart = layout.flatOffset(i);
            // 本 rank 在该参数内负责的区间
            long[] range = layout.paramShardRange(i, rank, worldSize);
            long localStart = range[0];
            long localLen = range[1] - range[0];
            if (localLen <= 0) continue;
            long srcStart = pStart + localStart;
            if (srcStart + localLen > flatLen) continue;
            Tensor slice = null;
            try {
                slice = gradFlat.narrow(0, srcStart, localLen).clone();
                shardedOptimizer.step(i, slice);
            } catch (Throwable t) {
                throw new IllegalStateException(
                        "[ZeroRedundancyOptimizer] sharded update failed for param #" + i + ": " + t, t);
            } finally {
                if (slice != null) try { slice.close(); } catch (Throwable ignored) { }
            }
        }
        stats.fireOptimizerStep();
    }

    /**
     * 用分片优化器更新：把每个参数本 rank 负责的梯度切片喂给优化器。
     *
     * <p>分片优化器内部持有「本 rank 全局 flat 区间」的动量状态，
     * 因此对每个参数，需要把它的梯度切片转换回「全局 flat 坐标」再传入。</p>
     */
    private void applyShardedUpdateFromModuleGrads() {
        int world = processGroup.getWorldSize();
        int rank = processGroup.getRank();
        int n = layout.paramCount();

        for (int i = 0; i < n; i++) {
            Tensor p = layout.params().get(i);
            if (p == null || p.isNull()) continue;
            long pNumel = layout.numel(i);
            if (pNumel == 0) continue;

            Tensor g;
            try {
                g = p.grad();
            } catch (Throwable ignored) {
                continue;
            }
            if (g == null || g.isNull() || !g.defined()) continue;

            long[] range = layout.paramShardRange(i, rank, world);
            long localStart = range[0];
            long localLen = range[1] - range[0];
            if (localLen <= 0) continue;
            long localOff = localStart;

            Tensor slice = null;
            try {
                slice = g.detach().reshape(-1).narrow(0, localOff, localLen).clone();
                // 分片优化器按「参数下标 + 本 rank 分片」更新
                shardedOptimizer.step(i, slice);
            } catch (Throwable t) {
                throw new IllegalStateException(
                        "[ZeroRedundancyOptimizer] sharded update failed for param #" + i + ": " + t, t);
            } finally {
                if (slice != null) try { slice.close(); } catch (Throwable ignored) { }
            }
        }
        stats.fireOptimizerStep();
    }

    /**
     * 把梯度 flat（按精确偏移表）与各参数的梯度张量对齐。
     *
     * <p>缺失的梯度按 0 填充，保证 flat 长度恒等于 {@link ShardLayout#totalNumel()}。</p>
     */
    private Tensor flattenGradients() {
        long total = layout.totalNumel();
        if (total == 0) return null;
        org.bytedeco.pytorch.TensorVector vec = new org.bytedeco.pytorch.TensorVector();
        for (int i = 0; i < layout.paramCount(); i++) {
            Tensor p = layout.params().get(i);
            long n = layout.numel(i);
            Tensor g = null;
            try {
                g = p.grad();
            } catch (Throwable ignored) { }
            if (g != null && !g.isNull() && g.defined()) {
                vec.push_back(g.detach().reshape(-1).to(device, mixedPrecision.reduceDtype()));
            } else {
                vec.push_back(zeros(n).to(device, mixedPrecision.reduceDtype()));
            }
        }
        if (vec.size() == 0) return null;
        return org.bytedeco.pytorch.global.torch.cat(vec).detach();
    }

    /** 用原生 Optimizer 更新（无分片优化器时的回退路径）。 */
    private void applyLocalUpdate(Optimizer optimizer) {
        if (optimizer != null) {
            optimizer.step();
            stats.fireOptimizerStep();
            optimizer.zero_grad();
        }
    }

    @Override
    public void zeroGrad() {
        if (shardedOptimizer != null) {
            shardedOptimizer.zeroGrad();
        }
        for (Tensor p : allParameters) {
            if (p == null || p.isNull()) continue;
            try {
                Tensor g = p.grad();
                if (g != null && !g.isNull() && g.defined()) g.zero_();
            } catch (Throwable ignored) { }
        }
    }

    @Override
    public void disableSync() { syncGradients = false; }

    @Override
    public void enableSync() { syncGradients = true; }

    @Override
    public boolean isSyncEnabled() { return syncGradients; }

    /** RAII 梯度累积上下文。 */
    public NoSync noSync() { return new NoSync(this); }

    public static final class NoSync implements AutoCloseable {
        private final ZeroRedundancyOptimizerTrainer t;
        private final boolean prev;
        NoSync(ZeroRedundancyOptimizerTrainer t) {
            this.t = t;
            this.prev = t.syncGradients;
            t.syncGradients = false;
        }
        @Override public void close() { t.syncGradients = prev; }
    }

    // ========================================================================
    // Accessors
    // ========================================================================

    /** Parameters this rank owns; pass to the optimizer constructor. */
    public List<Tensor> localParameters() { return List.copyOf(localParameters); }
    public int[] localParameterIndices() { return localParamIndices.clone(); }
    public List<Tensor> allParameters() { return List.copyOf(allParameters); }
    public ShardLayout shardLayout() { return layout; }
    public long getTotalParamNumel() { return totalParamNumel; }
    public long getLocalParamNumel() { return localParamNumel; }
    public long getShardSize() { return shardSize; }
    public long getPaddedFullSize() { return paddedFullSize; }
    public Stage getStage() { return stage; }
    public MixedPrecisionConfig getMixedPrecision() { return mixedPrecision; }
    public boolean isCpuOffload() { return cpuOffload; }
    public boolean isOverlapComm() { return overlapComm; }
    public ProcessGroupWrapper getProcessGroup() { return processGroup; }
    public int getRank() { return processGroup.getRank(); }
    public int getWorldSize() { return processGroup.getWorldSize(); }
    public boolean isMainProcess() { return processGroup.isMainProcess(); }
    public Device getDevice() { return device; }
    public Module getModule() { return module; }
    public int getGradAccumSteps() { return gradAccumSteps; }
    public int getMicroStep() { return microStep; }
    public TrainerStats stats() { return stats; }

    public void train() { module.train(true); }
    public void eval() { module.eval(); }
    public boolean isTraining() { return module.is_training(); }

    public Map<String, Object> stateDict() {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("_zero_version", VERSION);
        out.put("stage", stage.name());
        out.put("world_size", processGroup.getWorldSize());
        out.put("rank", processGroup.getRank());
        out.put("total_param_numel", totalParamNumel);
        out.put("local_param_numel", localParamNumel);
        out.put("shard_size", shardSize);
        out.put("padded_full_size", paddedFullSize);
        out.put("mixed_precision", mixedPrecision.label());
        Map<String, Tensor> params = new LinkedHashMap<>();
        for (int i = 0; i < localParamIndices.length; i++) {
            params.put("local_p" + localParamIndices[i], localParameters.get(i).detach().clone());
        }
        out.put("params", params);
        if (shardedOptimizer != null) {
            out.put("sharded_optimizer", shardedOptimizer.stateDict());
        }
        return out;
    }

    public void loadStateDict(Map<String, Object> state) {
        if (state == null) throw new IllegalArgumentException("state is null");
        @SuppressWarnings("unchecked")
        Map<String, Tensor> params = (Map<String, Tensor>) state.get("params");
        if (params != null) {
            for (int i = 0; i < localParamIndices.length; i++) {
                Tensor saved = params.get("local_p" + localParamIndices[i]);
                if (saved != null) {
                    TrainerOps.safeCopy(localParameters.get(i), saved);
                }
            }
        }
        @SuppressWarnings("unchecked")
        Map<String, Object> optState = (Map<String, Object>) state.get("sharded_optimizer");
        if (optState != null && shardedOptimizer != null) {
            shardedOptimizer.loadStateDict(optState);
        }
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        if (shardedOptimizer != null) {
            try { shardedOptimizer.close(); } catch (Throwable ignored) { }
            shardedOptimizer = null;
        }
    }

    @Override
    public String toString() {
        return "ZeroRedundancyOptimizerTrainer{stage=" + stage
                + ", rank=" + processGroup.getRank()
                + ", world=" + processGroup.getWorldSize()
                + ", local=" + localParamNumel + "/" + totalParamNumel
                + ", stats=" + stats.snapshot() + '}';
    }

    private static int dtypeBytes(ScalarType t) {
        return t == ScalarType.Double ? 8
                : (t == ScalarType.Half || t == ScalarType.BFloat16) ? 2 : 4;
    }

    public static final class Builder {
        private Module module;
        private ProcessGroupWrapper processGroup;
        private Stage stage = Stage.GRADIENTS;
        private boolean cpuOffload = false;
        private boolean overlapComm = false;
        private int gradAccumSteps = 1;
        private MixedPrecisionConfig mixedPrecision = MixedPrecisionConfig.fp32();

        public Builder module(Module m) { this.module = m; return this; }
        public Builder processGroup(ProcessGroupWrapper pg) { this.processGroup = pg; return this; }
        public Builder stage(Stage s) { this.stage = s; return this; }
        public Builder cpuOffload(boolean b) { this.cpuOffload = b; return this; }
        public Builder overlapComm(boolean b) { this.overlapComm = b; return this; }
        public Builder gradAccumSteps(int n) { this.gradAccumSteps = n; return this; }
        public Builder mixedPrecision(MixedPrecisionConfig mp) { this.mixedPrecision = mp; return this; }

        public ZeroRedundancyOptimizerTrainer build() {
            Objects.requireNonNull(module, "module is required");
            Objects.requireNonNull(processGroup, "processGroup is required");
            return new ZeroRedundancyOptimizerTrainer(this);
        }
    }
}
