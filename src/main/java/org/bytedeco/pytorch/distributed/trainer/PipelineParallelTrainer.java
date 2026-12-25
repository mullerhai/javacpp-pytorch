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
package org.bytedeco.pytorch.distributed.trainer;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.distributed.DistributedLoss;
import org.bytedeco.pytorch.distributed.ModuleForward;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.distributed.Work;
import org.bytedeco.pytorch.global.torch;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

import static org.bytedeco.pytorch.global.torch.empty;
import static org.bytedeco.pytorch.global.torch.zeros;

/**
 * <b>企业级流水线并行训练器（Megatron-LM PP 语义）</b>。
 *
 * <h2>与旧版的根本差异</h2>
 * <p>旧版 {@code PipelineParallelTrainer} 只实现了 GPipe 的“形状假设 + 零梯度”近似：
 * 上游梯度用零张量占位，因此<b>根本无法训练</b>。本版是完整可训练的 PP：</p>
 *
 * <ul>
 *   <li><b>真实 autograd 边界切分</b>：阶段边界把计算图切断。上游把激活发下去，
 *       下游把 {@code dL/d(激活)} 传回来；上游对接收到的激活调用
 *       {@code torch.autograd.backward}，梯度累积到该张量的 {@code .grad}，
 *       再把 {@code .grad} 发给更上游。</li>
 *   <li><b>形状握手</b>：激活张量的形状通过一个定长 header 张量交换，
 *       因此阶段之间允许改变 batch/seq/hidden 维度（旧版要求形状一致）。</li>
 *   <li><b>1F1B 调度</b>：warmup → steady(1F1B) → cooldown，把气泡从
 *       {@code (P-1)/M} 降到 {@code (P-1)/(P+M-1)}（P=阶段数，M=微批数）。</li>
 *   <li><b>激活内存预算</b>：显式统计驻留激活字节数，超过预算时抛出可读异常，
 *       而不是 OOM 之后毫无线索。</li>
 * </ul>
 *
 * <h2>通信模式</h2>
 * <pre>
 *   stage i ──(activation, tag=ACT_BASE+4*mb)──▶ stage i+1
 *   stage i ◀──(grad,        tag=GRD_BASE+4*mb)── stage i+1
 * </pre>
 *
 * <h2>用法</h2>
 * <pre>{@code
 * try (PipelineParallelTrainer pp = PipelineParallelTrainer.builder()
 *         .stages(List.of(stage0, stage1, stage2))
 *         .processGroup(pg)
 *         .numMicroBatches(8)
 *         .schedule(PipelineParallelTrainer.Schedule.ONE_F_ONE_B)
 *         .build()) {
 *     Tensor loss = pp.step(input, target, optimizer);
 * }
 * }</pre>
 *
 * <p>多进程模式下要求 {@code stages.size() == worldSize}：每个 rank 恰好持有
 * 一个阶段，阶段之间通过 P2P 通信。</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class PipelineParallelTrainer implements BaseDistributedTrainer, AutoCloseable {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    /** Tag base for the activation payload of micro-batch {@code mb}. */
    public static final int TAG_ACT_BASE = 7000;
    /** Tag base for the activation shape header of micro-batch {@code mb}. */
    public static final int TAG_SHAPE_BASE = 7100;
    /** Tag base for the gradient payload of micro-batch {@code mb}. */
    public static final int TAG_GRAD_BASE = 7200;
    /** Tag for the loss broadcast from the last stage. */
    public static final int TAG_LOSS = 7300;
    /** Tag for the "stage ready" barrier message. */
    public static final int TAG_READY = 7400;

    /** Maximum number of dimensions supported by the shape handshake. */
    private static final int MAX_DIMS = 8;

    /** Pipeline schedule. */
    public enum Schedule {
        /** All forwards, then all backwards (GPipe). Highest memory, biggest bubble. */
        GPIPE,
        /** One forward, one backward (Megatron default). */
        ONE_F_ONE_B
    }

    // ── State ───────────────────────────────────────────────────────────────

    private final List<Module> stages;
    private final ProcessGroupWrapper processGroup;
    private final Schedule schedule;
    private final int numMicroBatches;
    private final int numStages;
    private final int stageId;
    private final boolean isFirst;
    private final boolean isLast;
    private final ModuleForward[] forwards;
    private final Device device;

    /** Per-microbatch saved activation (input to the local stage). */
    private final List<Tensor> stageInputs = new ArrayList<>();
    /** Per-microbatch local stage output (kept alive for backward). */
    private final List<Tensor> stageOutputs = new ArrayList<>();

    private final long activationBudgetBytes;
    private long residentActivationBytes;
    private long numSteps;
    private long numForwardCalls;
    private long numBackwardCalls;
    private long numSentBytes;
    private long numRecvBytes;
    private boolean closed;

    // ── Construction ────────────────────────────────────────────────────────

    private PipelineParallelTrainer(Builder b) {
        this.stages = List.copyOf(Objects.requireNonNull(b.stages, "stages"));
        this.processGroup = Objects.requireNonNull(b.processGroup, "processGroup");
        this.schedule = b.schedule == null ? Schedule.ONE_F_ONE_B : b.schedule;
        this.activationBudgetBytes = b.activationBudgetBytes;
        this.device = processGroup.getDevice();

        if (stages.isEmpty()) {
            throw new IllegalArgumentException("stages must not be empty");
        }
        this.numStages = stages.size();
        int world = Math.max(1, processGroup.getWorldSize());
        if (world > 1 && numStages != world) {
            throw new IllegalArgumentException(
                    "multi-process pipeline parallelism requires stages.size() == worldSize; got "
                            + numStages + " stages and worldSize=" + world);
        }
        this.stageId = processGroup.getRank();
        this.isFirst = stageId == 0;
        this.isLast = stageId == numStages - 1;

        this.forwards = new ModuleForward[numStages];
        for (int i = 0; i < numStages; i++) {
            Module m = stages.get(i);
            m.to(device, true);
            forwards[i] = ModuleForward.of(m);
        }

        if (world > 1) {
            this.numMicroBatches = Math.max(1, b.numMicroBatches);
        } else {
            // Single process owns every stage: the "micro-batch" split is still
            // useful for memory accounting but the schedule is a plain sequence.
            this.numMicroBatches = Math.max(1, b.numMicroBatches);
        }

        System.out.printf(
                "[PipelineParallelTrainer] rank=%d stage=%d/%d world=%d schedule=%s microBatches=%d%n",
                processGroup.getRank(), stageId, numStages, world, schedule, numMicroBatches);
    }

    public static PipelineParallelTrainer create(List<Module> stages, ProcessGroupWrapper pg) {
        return builder().stages(stages).processGroup(pg).build();
    }

    public static PipelineParallelTrainer create(List<Module> stages, ProcessGroupWrapper pg,
                                                int numMicroBatches) {
        return builder().stages(stages).processGroup(pg).numMicroBatches(numMicroBatches).build();
    }

    public static Builder builder() { return new Builder(); }

    // ── BaseDistributedTrainer ──────────────────────────────────────────────

    @Override
    public Module getModule() {
        return stages.get(stageId);
    }

    @Override
    public Module getLocalModule() {
        return stages.get(stageId);
    }

    @Override
    public ProcessGroupWrapper getProcessGroup() {
        return processGroup;
    }

    /**
     * Forward pass through the <b>local</b> stage only.
     *
     * <p>在多进程模式下这不会跨阶段通信 —— 它只计算本 rank 的阶段，
     * 用于调试 / 逐阶段检查。</p>
     */
    @Override
    public Tensor forward(Tensor input) {
        return forwards[stageId].apply(stages.get(stageId), input);
    }

    // ── Training step ──────────────────────────────────────────────────────

    @Override
    public Tensor step(Tensor input, Tensor target, Optimizer optimizer) {
        if (processGroup.getWorldSize() <= 1) {
            return stepSingleProcess(input, target, optimizer);
        }
        return switch (schedule) {
            case GPIPE -> stepGpipe(input, target, optimizer);
            case ONE_F_ONE_B -> step1F1B(input, target, optimizer);
        };
    }

    /**
     * Single-process path: run every stage sequentially on the full batch.
     *
     * <p>Used for unit tests and for single-GPU debugging of a PP model.</p>
     */
    private Tensor stepSingleProcess(Tensor input, Tensor target, Optimizer optimizer) {
        if (optimizer != null) optimizer.zero_grad();
        Tensor x = input;
        for (int s = 0; s < numStages; s++) {
            x = forwards[s].apply(stages.get(s), x);
        }
        Tensor loss = DistributedLoss.crossEntropy(x, target);
        loss.backward();
        numForwardCalls += numStages;
        numBackwardCalls++;
        if (optimizer != null) optimizer.step();
        numSteps++;
        return loss;
    }

    // ── GPipe schedule ─────────────────────────────────────────────────────

    /**
     * GPipe: 所有微批前向完成后，再逆序反向后向。
     *
     * <p>优点：实现简单、通信量与 1F1B 相同。
     * 缺点：需要同时持有所有微批的激活（显存 = M × 单微批激活），
     * 气泡比例 = {@code (P-1)/M}。</p>
     */
    private Tensor stepGpipe(Tensor input, Tensor target, Optimizer optimizer) {
        if (optimizer != null) optimizer.zero_grad();
        List<Tensor> microInputs = splitMicrobatches(input, numMicroBatches);
        List<Tensor> microTargets = target == null ? null : splitMicrobatches(target, numMicroBatches);

        Tensor lossSum = null;
        // Forward all micro-batches.
        for (int c = 0; c < numMicroBatches; c++) {
            Tensor x;
            if (isFirst) {
                x = microInputs.get(c);
            } else {
                x = recvActivation(c);
            }
            Tensor y = forwards[stageId].apply(stages.get(stageId), x);
            storeActivation(c, x, y);
            numForwardCalls++;
            if (!isLast) {
                sendActivation(c, y);
            }
        }
        // Backward in reverse order.
        for (int c = numMicroBatches - 1; c >= 0; c--) {
            if (isLast) {
                Tensor logits = stageOutputs.get(c);
                Tensor tgt = microTargets != null ? microTargets.get(c) : target;
                Tensor loss = DistributedLoss.crossEntropy(logits, tgt)
                        .div(new Scalar(numMicroBatches));
                // The loss is the root of the local graph: backward() propagates
                // dL/d(logits) into the stage's parameters AND into the stage
                // input's .grad.
                loss.backward();
                numBackwardCalls++;
                // Ship dL/d(stage_input) to the previous stage. Without this the
                // upstream stage blocks forever waiting for a gradient that
                // never arrives — the classic "half-dead pipeline" bug.
                if (!isFirst) {
                    Tensor x = stageInputs.get(c);
                    Tensor xGrad = x.grad();
                    if (xGrad == null || xGrad.isNull() || !xGrad.defined()) {
                        xGrad = torch.zeros(x.sizes()).to(x.device(), x.scalar_type());
                    }
                    sendGradient(c, xGrad);
                }
                lossSum = (lossSum == null) ? loss : lossSum.add(loss);
                releaseSlot(c);
            } else {
                Tensor g = recvGradient(c, stageOutputs.get(c));
                backwardThroughStage(c, g);
            }
        }
        finishStep(optimizer, lossSum);
        return broadcastLoss(lossSum);
    }

    // ── 1F1B schedule ──────────────────────────────────────────────────────

    /**
     * 1F1B（Megatron 默认）调度。
     *
     * <p>阶段 <i>p</i> 的执行序列：</p>
     * <pre>
     *   warmup  : numWarmup 次前向（numWarmup = min(P-1-p, M)）
     *   steady  : 交替 前向 / 后向
     *   cooldown: 剩余的后向
     * </pre>
     *
     * <p>气泡比例从 GPipe 的 {@code (P-1)/M} 降到 {@code (P-1)/(P+M-1)}。
     * 100B 模型 P=64、M=32 时，气泡从 196% 降到 63%。</p>
     */
    private Tensor step1F1B(Tensor input, Tensor target, Optimizer optimizer) {
        if (optimizer != null) optimizer.zero_grad();
        List<Tensor> microInputs = splitMicrobatches(input, numMicroBatches);
        List<Tensor> microTargets = target == null ? null : splitMicrobatches(target, numMicroBatches);

        // Megatron's warmup count for stage p: the number of forward passes the
        // stage must issue before its first backward can possibly be matched.
        //
        //   p == P-1 (last stage)  : 0  — it has nothing to wait for upstream
        //   p <  P-1                : P-1-p — it must fill the pipeline up to
        //                               the last stage before any gradient
        //                               can come back.
        //
        // The schedule is strictly ordered on every stage:
        //     forward(0), forward(1), ..., forward(warmup-1)
        //     [ forward(warmup) ; backward(0) ] * remaining
        //     backward(remaining), ..., backward(M-1)
        //
        // Crucially the *first* steady iteration performs a FORWARD before the
        // backward: every rank must have consumed its inbound activation
        // before it can produce the matching outbound gradient, otherwise the
        // pipeline dead-locks (rank p waits for grad(p-1) while rank p-1
        // waits for rank p to drain its activation queue).
        int numWarmup = isLast ? 0 : Math.min(numStages - 1 - stageId, numMicroBatches);
        int numRemaining = numMicroBatches - numWarmup;
        Tensor lastLoss = null;

        // ── Warmup: forward only ──
        for (int c = 0; c < numWarmup; c++) {
            lastLoss = maybeForward(c, microInputs, lastLoss);
        }

        // ── Steady state: 1 forward + 1 backward ──
        for (int i = 0; i < numRemaining; i++) {
            int fwdIdx = numWarmup + i;
            int bwdIdx = i;
            // Forward first: this rank must publish the activation whose
            // gradient the next stage will send back.
            if (fwdIdx < numMicroBatches) {
                lastLoss = maybeForward(fwdIdx, microInputs, lastLoss);
            }
            if (bwdIdx < numMicroBatches) {
                lastLoss = doBackward(bwdIdx, microTargets, target, lastLoss);
            }
        }

        // ── Cooldown: remaining backwards ──
        for (int c = numRemaining; c < numMicroBatches; c++) {
            lastLoss = doBackward(c, microTargets, target, lastLoss);
        }

        finishStep(optimizer, lastLoss);
        return broadcastLoss(lastLoss);
    }

    /** Forward of micro-batch {@code c}; on the last stage also computes the loss. */
    private Tensor maybeForward(int c, List<Tensor> microInputs, Tensor lastLoss) {
        Tensor x;
        if (isFirst) {
            x = microInputs.get(c);
        } else {
            x = recvActivation(c);
        }
        Tensor y = forwards[stageId].apply(stages.get(stageId), x);
        storeActivation(c, x, y);
        numForwardCalls++;
        if (!isLast) {
            sendActivation(c, y);
        }
        // NOTE: the last stage does NOT report a loss here — the loss is only
        // known after the backward pass, in doBackward().
        return lastLoss;
    }

    /**
     * Backward of micro-batch {@code c}.
     *
     * @return the running loss (updated on the last stage)
     */
    private Tensor doBackward(int c, List<Tensor> microTargets, Tensor target, Tensor lastLoss) {
        if (isLast) {
            Tensor logits = stageOutputs.get(c);
            Tensor tgt = microTargets != null ? microTargets.get(c) : target;
            Tensor loss = DistributedLoss.crossEntropy(logits, tgt)
                    .div(new Scalar(numMicroBatches));
            // The loss is the root of the local graph: backward() propagates
            // dL/d(logits) into the stage's parameters AND into the stage
            // input's .grad.
            loss.backward();
            numBackwardCalls++;
            // Ship dL/d(stage_input) to the previous stage. Without this the
            // upstream stage would block forever waiting for a gradient that
            // never arrives — the classic "half-dead pipeline" bug.
            if (!isFirst) {
                Tensor x = stageInputs.get(c);
                Tensor xGrad = x.grad();
                if (xGrad == null || xGrad.isNull() || !xGrad.defined()) {
                    xGrad = torch.zeros(x.sizes()).to(x.device(), x.scalar_type());
                }
                sendGradient(c, xGrad);
            }
            releaseSlot(c);
            // Accumulate: the reported loss is the mean over ALL micro-batches,
            // matching the single-process reference (which sees the whole batch).
            return (lastLoss == null) ? loss : lastLoss.add(loss);
        }
        Tensor g = recvGradient(c, stageOutputs.get(c));
        backwardThroughStage(c, g);
        return lastLoss;
    }

    /**
     * Stores the activation pair of micro-batch {@code c}.
     *
     * <p>The lists are indexed <b>by micro-batch id</b> (not append order), so
     * a release can happen out of order — which is exactly what the 1F1B
     * schedule does.</p>
     *
     * <p>When an activation budget is configured, exceeding it raises a
     * descriptive exception instead of letting the allocator die with an
     * opaque OOM.</p>
     */
    private void storeActivation(int c, Tensor x, Tensor y) {
        while (stageInputs.size() <= c) stageInputs.add(null);
        while (stageOutputs.size() <= c) stageOutputs.add(null);
        long bytes = x.numel() * elementSize(x) + y.numel() * elementSize(y);
        if (activationBudgetBytes > 0 && residentActivationBytes + bytes > activationBudgetBytes) {
            throw new IllegalStateException(String.format(
                    "pipeline activation budget exceeded: %.1f MiB required, %.1f MiB budget "
                            + "(stage=%d, microBatch=%d, budgetBytes=%d). "
                            + "Reduce numMicroBatches, enable activation checkpointing, "
                            + "or increase the budget.",
                    (residentActivationBytes + bytes) / 1048576.0,
                    activationBudgetBytes / 1048576.0,
                    stageId, c, activationBudgetBytes));
        }
        stageInputs.set(c, x);
        stageOutputs.set(c, y);
        residentActivationBytes += bytes;
    }

    /**
     * Runs the local stage's backward with the incoming gradient and forwards
     * the resulting input-gradient upstream.
     *
     * <p>The stage input {@code x} was made a leaf requiring grad at receive
     * time, so after {@code torch.autograd.backward} its {@code .grad} holds
     * {@code dL/dx} — exactly what the previous stage needs.</p>
     */
    private void backwardThroughStage(int c, Tensor grad) {
        Tensor x = stageInputs.get(c);
        Tensor y = stageOutputs.get(c);
        try {
            // Propagate dL/dy into the local stage and into x.grad.
            torch.backward(new TensorVector(y), new TensorVector(grad),
                    new org.bytedeco.pytorch.BoolOptional(), false, new TensorVector());
            numBackwardCalls++;

            // Send dL/dx upstream (the previous stage's input gradient).
            if (!isFirst) {
                Tensor xGrad = x.grad();
                if (xGrad == null || xGrad.isNull() || !xGrad.defined()) {
                    xGrad = zeros(x.sizes()).to(x.device(), x.scalar_type());
                }
                sendGradient(c, xGrad);
            }
        } finally {
            // Release the activation of this micro-batch (1F1B frees eagerly).
            releaseSlot(c);
        }
    }

    /** Frees the stored activation/output of micro-batch {@code c}. */
    private void releaseSlot(int c) {
        // The lists grow monotonically during the step; entries are cleared in
        // place so the indices stay valid.
        if (c < stageInputs.size()) {
            Tensor x = stageInputs.get(c);
            if (x != null && !x.isNull()) {
                residentActivationBytes -= x.numel() * elementSize(x);
                try { x.close(); } catch (Throwable ignored) { }
                stageInputs.set(c, null);
            }
        }
        if (c < stageOutputs.size()) {
            Tensor y = stageOutputs.get(c);
            if (y != null && !y.isNull()) {
                residentActivationBytes -= y.numel() * elementSize(y);
                try { y.close(); } catch (Throwable ignored) { }
                stageOutputs.set(c, null);
            }
        }
    }

    private void finishStep(Optimizer optimizer, Tensor loss) {
        // Drain the posted sends before releasing anything: the payload of a
        // pending send is still referenced by the transport.
        flushPendingSends();
        stageInputs.clear();
        stageOutputs.clear();
        residentActivationBytes = 0;
        if (optimizer != null) {
            optimizer.step();
            optimizer.zero_grad();
        }
        numSteps++;
        processGroup.barrierWait();
    }

    // ── Communication helpers ──────────────────────────────────────────────

    /**
     * A posted-but-not-yet-completed point-to-point transfer.
     *
     * <p>The payload tensor must stay alive until the work completes, so the
     * pair is kept together and released together.</p>
     */
    private static final class PendingSend {
        final Tensor payload;
        final Work work;

        PendingSend(Tensor payload, Work work) {
            this.payload = payload;
            this.work = work;
        }

        void complete() {
            try {
                if (work != null && !work.isNull()) work._wait();
            } finally {
                if (payload != null && !payload.isNull()) {
                    try { payload.close(); } catch (Throwable ignored) { }
                }
            }
        }
    }

    /** Posted (non-blocking) sends awaiting completion. */
    private final List<PendingSend> pendingSends = new ArrayList<>();

    /**
     * Sends the activation of micro-batch {@code c} to the next stage.
     *
     * <p>Both the shape header and the payload are posted <b>without
     * blocking</b>. Gloo's blocking {@code send} only completes once the peer
     * posts the matching {@code recv}; a blocking send would therefore
     * deadlock any schedule where both ends send before either receives
     * (stage p posting activation(p→p+1) while stage p+1 posts
     * gradient(p+1→p)) — which is exactly what the 1F1B steady state does.</p>
     */
    private void sendActivation(int c, Tensor y) {
        Tensor contig = y.detach().contiguous().clone();
        try {
            postShape(c, contig, TAG_SHAPE_BASE);
            Work w = processGroup.isend(contig, stageId + 1, TAG_ACT_BASE + c);
            pendingSends.add(new PendingSend(contig, w));
            numSentBytes += contig.numel() * elementSize(contig);
        } catch (Throwable t) {
            try { contig.close(); } catch (Throwable ignored) { }
            throw t;
        }
    }

    /**
     * Receives the activation of micro-batch {@code c} from the previous stage.
     *
     * <p>The received tensor is turned into a <b>leaf that requires grad</b>
     * so that the local backward accumulates {@code dL/dx} into its
     * {@code .grad}, which is then shipped upstream.</p>
     */
    private Tensor recvActivation(int c) {
        long[] shape = recvShape(c, TAG_SHAPE_BASE, stageId - 1);
        Tensor buf = empty(shape).to(device, torch.ScalarType.Float);
        processGroup.recv(buf, stageId - 1, TAG_ACT_BASE + c);
        numRecvBytes += buf.numel() * elementSize(buf);
        buf.requires_grad_(true);
        return buf;
    }

    /** Receives the upstream gradient of micro-batch {@code c}. */
    private Tensor recvGradient(int c, Tensor template) {
        Tensor buf = empty(template.sizes()).to(device, template.scalar_type());
        processGroup.recv(buf, stageId + 1, TAG_GRAD_BASE + c);
        numRecvBytes += buf.numel() * elementSize(buf);
        return buf;
    }

    /**
     * Sends the upstream gradient of micro-batch {@code c} (non-blocking).
     */
    private void sendGradient(int c, Tensor g) {
        Tensor contig = g.detach().contiguous().clone();
        try {
            Work w = processGroup.isend(contig, stageId - 1, TAG_GRAD_BASE + c);
            pendingSends.add(new PendingSend(contig, w));
            numSentBytes += contig.numel() * elementSize(contig);
        } catch (Throwable t) {
            try { contig.close(); } catch (Throwable ignored) { }
            throw t;
        }
    }

    /**
     * Waits for every posted send to complete and releases its payload.
     */
    private void flushPendingSends() {
        for (PendingSend ps : pendingSends) {
            ps.complete();
        }
        pendingSends.clear();
    }

    /**
     * Shape handshake.
     *
     * <p>Header layout (int64): {@code [magic, ndim, d0, d1, ..., d7]}.</p>
     */
    private void postShape(int c, Tensor tensor, int tagBase) {
        long[] dims = new long[MAX_DIMS];
        long ndim = Math.min(MAX_DIMS, tensor.dim());
        for (int i = 0; i < ndim; i++) dims[i] = tensor.sizes().get(i);
        long[] header = new long[MAX_DIMS + 2];
        header[0] = 0x50_50_46_4DL; // "PPFL"
        header[1] = ndim;
        System.arraycopy(dims, 0, header, 2, MAX_DIMS);
        Tensor h = torch.tensor(header);
        try {
            Work w = processGroup.isend(h, stageId + 1, tagBase + c);
            pendingSends.add(new PendingSend(h, w));
        } catch (Throwable err) {
            try { h.close(); } catch (Throwable ignored) { }
            throw err;
        }
    }

    private long[] recvShape(int c, int tagBase, int src) {
        Tensor h = torch.zeros(new long[]{MAX_DIMS + 2},
                new org.bytedeco.pytorch.TensorOptions(torch.ScalarType.Long));
        long[] shape;
        try {
            processGroup.recv(h, src, tagBase + c);
            long[] header = new long[MAX_DIMS + 2];
            for (int i = 0; i < MAX_DIMS + 2; i++) {
                header[i] = h.get(i).item().toLong();
            }
            if (header[0] != 0x50_50_46_4DL) {
                throw new IllegalStateException(
                        "shape handshake corrupted for micro-batch " + c + ": magic=" + header[0]);
            }
            int ndim = (int) header[1];
            shape = new long[ndim];
            System.arraycopy(header, 2, shape, 0, ndim);
        } finally {
            try { h.close(); } catch (Throwable ignored) { }
        }
        return shape;
    }

    /**
     * Broadcasts the loss from the last stage to every rank so that all ranks
     * report the same value (PyTorch's PP does the same via
     * {@code pipeline_parallel_output_layer}).
     */
    private Tensor broadcastLoss(Tensor loss) {
        if (processGroup.getWorldSize() <= 1) return loss;
        Tensor buf = torch.zeros(new long[]{1},
                new org.bytedeco.pytorch.TensorOptions(torch.ScalarType.Float))
                .to(device, torch.ScalarType.Float);
        try {
            if (isLast && loss != null && !loss.isNull() && loss.defined()) {
                // copy_ (not fill_): the value comes from a tensor, and fill_
                // only accepts a Scalar.
                buf.copy_(loss.detach().reshape(-1).narrow(0, 0, 1).to(buf.scalar_type()));
            }
            processGroup.broadcast(buf, numStages - 1);
            // Detach from the local buffer so the caller can own the result:
            // the buffer itself is released by the finally block.
            return buf.clone();
        } finally {
            try { buf.close(); } catch (Throwable ignored) { }
        }
    }

    // ── Micro-batch splitting ──────────────────────────────────────────────

    /**
     * Splits a batch into {@code chunks} micro-batches along dim 0.
     *
     * <p>Uneven splits are handled: the last micro-batch absorbs the remainder.
     * When the batch is smaller than the number of chunks, extra chunks reuse
     * the last row (never an empty tensor — PyTorch's PP also never issues an
     * empty micro-batch).</p>
     */
    static List<Tensor> splitMicrobatches(Tensor batch, int chunks) {
        List<Tensor> out = new ArrayList<>(chunks);
        if (batch == null || batch.isNull() || batch.dim() == 0) {
            for (int i = 0; i < chunks; i++) out.add(batch);
            return out;
        }
        long n = batch.sizes().get(0);
        long base = Math.max(1, n / chunks);
        long offset = 0;
        for (int i = 0; i < chunks; i++) {
            if (offset >= n) {
                out.add(batch.narrow(0, n - 1, 1));
            } else {
                long len = (i == chunks - 1) ? (n - offset) : Math.min(base, n - offset);
                len = Math.max(1, len);
                out.add(batch.narrow(0, offset, len));
                offset += len;
            }
        }
        return out;
    }

    private static long elementSize(Tensor t) {
        switch (t.scalar_type().intern()) {
            case Double: case ComplexDouble: return 8;
            case Float: case Int: case ComplexFloat: return 4;
            case Half: case BFloat16: case Short: return 2;
            default: return 4;
        }
    }

    // ── Accessors ──────────────────────────────────────────────────────────

    public int getStageId() { return stageId; }
    public int getNumStages() { return numStages; }
    public int getNumMicroBatches() { return numMicroBatches; }
    public Schedule getSchedule() { return schedule; }
    public long getNumSteps() { return numSteps; }
    public long getNumForwardCalls() { return numForwardCalls; }
    public long getNumBackwardCalls() { return numBackwardCalls; }
    public long getNumSentBytes() { return numSentBytes; }
    public long getNumRecvBytes() { return numRecvBytes; }
    public boolean isFirstStage() { return isFirst; }
    public boolean isLastStage() { return isLast; }
    public long getResidentActivationBytes() { return residentActivationBytes; }

    /**
     * Analytic bubble ratio of the current schedule.
     *
     * @return fraction of the ideal time lost to pipeline bubbles
     */
    public double bubbleRatio() {
        if (schedule == Schedule.GPIPE) {
            return numMicroBatches == 0 ? 0 : (double) (numStages - 1) / numMicroBatches;
        }
        double denom = numStages + numMicroBatches - 1.0;
        return denom <= 0 ? 0 : (numStages - 1) / denom;
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        for (Module m : stages) {
            try { m.close(); } catch (Throwable ignored) { }
        }
        System.out.printf(
                "[PipelineParallelTrainer] Closed: stage=%d/%d steps=%d fwd=%d bwd=%d sent=%.1fMB recv=%.1fMB%n",
                stageId, numStages, numSteps, numForwardCalls, numBackwardCalls,
                numSentBytes / 1048576.0, numRecvBytes / 1048576.0);
    }

    @Override
    public String toString() {
        return "PipelineParallelTrainer{stage=" + stageId + "/" + numStages
                + ", schedule=" + schedule
                + ", microBatches=" + numMicroBatches
                + ", bubble=" + String.format("%.1f%%", bubbleRatio() * 100)
                + ", rank=" + processGroup.getRank() + '}';
    }

    // ── Builder ────────────────────────────────────────────────────────────

    public static final class Builder {
        private List<Module> stages;
        private ProcessGroupWrapper processGroup;
        private Schedule schedule = Schedule.ONE_F_ONE_B;
        private int numMicroBatches = 4;
        /** Hard cap on resident activation bytes (0 = unlimited). */
        private long activationBudgetBytes = 0L;

        public Builder stages(List<Module> s) { this.stages = s; return this; }
        public Builder processGroup(ProcessGroupWrapper pg) { this.processGroup = pg; return this; }
        public Builder schedule(Schedule s) { this.schedule = s; return this; }
        public Builder numMicroBatches(int n) { this.numMicroBatches = n; return this; }
        public Builder activationBudgetBytes(long b) { this.activationBudgetBytes = b; return this; }

        public PipelineParallelTrainer build() {
            Objects.requireNonNull(stages, "stages is required");
            Objects.requireNonNull(processGroup, "processGroup is required");
            return new PipelineParallelTrainer(this);
        }
    }
}
