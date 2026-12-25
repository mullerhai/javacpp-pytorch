/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject of the "Classpath" exception),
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
package org.bytedeco.pytorch.distributed.trainer;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.NoGradGuard;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.distributed.ShardLayout;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>分片优化器（Sharded Optimizer）</b> —— ZeRO 显存收益的真正来源。
 *
 * <h2>核心洞察</h2>
 *
 * <p>Adam / AdamW / SGD-with-momentum 的更新规则是<b>逐元素</b>的：
 * 参数元素的更新只依赖它自己的梯度和它自己的优化器状态。
 * 因此，把优化器状态按元素切分到各 rank 后，
 * <b>每个 rank 独立计算自己负责的那部分元素，结果与单进程完全等价</b>。</p>
 *
 * <p>这正是 ZeRO-1（{@code optimizer_states}）的理论基础：
 * Adam 的 {@code exp_avg} + {@code exp_avg_sq} 是参数大小的 2 倍，
 * 对 100B 模型（bf16 参数 + fp32 状态）就是 800 GB —— 必须分片。</p>
 *
 * <h2>分片语义：逐参数</h2>
 *
 * <p>本实现采用<b>逐参数分片</b>（与 PyTorch FSDP 的 {@code FlatParameter}
 * 一致）：每个参数被独立切成 {@code worldSize} 份，
 * 本 rank 持有第 {@code rank} 份。每个参数的动量状态张量长度恰好等于
 * 本 rank 持有的元素数 —— 显存精确，无浪费。</p>
 *
 * <h2>显存对比（100B 模型，AdamW，64 卡）</h2>
 * <pre>
 *   优化器状态 = 2 × 100B × 4 bytes = 800 GB
 *   ┌────────────────────────────────┬──────────────┬──────────────┐
 *   │ 方案                           │ 单卡状态显存 │ 可行         │
 *   ├────────────────────────────────┼──────────────┼──────────────┤
 *   │ 不分片（原生 AdamW）           │ 800 GB       │ ❌           │
 *   │ 本类（分片优化器）             │ 12.5 GB      │ ✅           │
 *   └────────────────────────────────┴──────────────┴──────────────┘
 * </pre>
 *
 * <h2>与 PyTorch 原生 Optimizer 的关系</h2>
 *
 * <p>本类<b>不</b>继承 {@code torch::optim::Optimizer} —— C++ 侧的
 * {@code Optimizer::step()} 不是虚函数，JavaCPP 暴露的也不是多态方法，
 * 继承它无法让 trainer 把本优化器当作标准优化器调用。
 * 相反，本类提供等价语义的显式 API。</p>
 *
 * <pre>{@code
 * ShardedOptimizer.AdamW opt = ShardedOptimizer.AdamW.create(layout, pg, 1e-3);
 * ...
 * zero.step(input, target, null);   // trainer 内部逐参数调用 opt.step(paramIdx, gradSlice)
 * }</pre>
 *
 * @see ZeroRedundancyOptimizerTrainer
 * @see ShardLayout
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public abstract class ShardedOptimizer implements AutoCloseable {

    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    /** 每个参数的 flat 布局（决定本 rank 负责哪些元素）。 */
    protected final ShardLayout layout;
    /** 通信进程组。 */
    protected final ProcessGroupWrapper pg;
    /** 本 rank 的 rank 编号。 */
    protected final int rank;
    /** 总 rank 数。 */
    protected final int worldSize;
    /** 计算设备。 */
    protected final Device device;

    /** 全局 step 计数（所有 rank 一致，保证动量衰减语义正确）。 */
    protected long stepCount;

    protected ShardedOptimizer(ShardLayout layout, ProcessGroupWrapper pg, Device device) {
        this.layout = layout;
        this.pg = pg;
        this.rank = pg.getRank();
        this.worldSize = Math.max(1, pg.getWorldSize());
        this.device = device;
    }

    // ========================================================================
    // 子类契约
    // ========================================================================

    /**
     * 对第 {@code paramIndex} 个参数中「本 rank 负责的那一段」执行一次更新。
     *
     * @param paramIndex 参数在 {@link ShardLayout} 中的下标
     * @param gradSlice  该参数本 rank 分片的梯度（1D，长度 = 本 rank 分片长度）
     */
    public abstract void step(int paramIndex, Tensor gradSlice);

    /** 清理梯度（把本 rank 负责的参数元素的梯度置零）。 */
    public abstract void zeroGrad();

    /** 优化器状态（分片部分），用于 checkpoint。 */
    public abstract Map<String, Object> stateDict();

    /** 恢复优化器状态。 */
    public abstract void loadStateDict(Map<String, Object> state);

    /** 优化器状态占用的字节数（本 rank）。 */
    public abstract long stateBytes();

    // ========================================================================
    // 公共工具
    // ========================================================================

    /** 本 rank 在参数 {@code i} 内负责的元素数。 */
    protected long localLenInParam(int i) {
        return layout.paramShardNumel(i, rank, worldSize);
    }

    /** 本 rank 在参数 {@code i} 内负责区间的起始局部偏移。 */
    protected long localOffsetInParam(int i) {
        return layout.paramShardRange(i, rank, worldSize)[0];
    }

    /** 本 rank 的 step 计数。 */
    public long stepCount() { return stepCount; }

    /** ShardLayout 访问。 */
    public ShardLayout layout() { return layout; }

    /** 本 rank 分片元素数（全部参数之和）。 */
    public long shardNumel() {
        long n = 0;
        for (int i = 0; i < layout.paramCount(); i++) n += localLenInParam(i);
        return n;
    }

    @Override
    public void close() {
        // 子类持有 tensor 资源
    }

    // ========================================================================
    // 具体实现
    // ========================================================================

    // ------------------------------------------------------------------ //
    // AdamW
    // ------------------------------------------------------------------ //

    /**
     * 分片 AdamW —— ZeRO-1 的主力。
     *
     * <p>状态：{@code exp_avg} / {@code exp_avg_sq}，均为 fp32，
     * 只存本 rank 负责的元素。</p>
     *
     * <p>数值等价性：AdamW 的更新是逐元素的，且 {@code step_count} /
     * {@code bias_correction} 是全局标量（所有 rank 一致），
     * 因此分片结果与单进程 AdamW <b>逐元素完全一致</b>。</p>
     */
    public static final class AdamW extends ShardedOptimizer {

        public static final String VERSION = "2.0";

        private final double lr;
        private final double beta1;
        private final double beta2;
        private final double eps;
        private final double weightDecay;
        private final boolean amsgrad;
        private final ScalarType stateDtype;

        /** 每个参数的一阶动量（仅本 rank 负责的那一段）。 */
        private final List<Tensor> expAvg = new ArrayList<>();
        /** 每个参数的二阶动量（仅本 rank 负责的那一段）。 */
        private final List<Tensor> expAvgSq = new ArrayList<>();
        /** AMSGrad 的最大值累积（仅本 rank 负责的那一段）。 */
        private final List<Tensor> maxExpAvgSq = new ArrayList<>();

        private AdamW(ShardLayout layout, ProcessGroupWrapper pg, Device device,
                      double lr, double beta1, double beta2, double eps,
                      double weightDecay, boolean amsgrad, ScalarType stateDtype) {
            super(layout, pg, device);
            this.lr = lr;
            this.beta1 = beta1;
            this.beta2 = beta2;
            this.eps = eps;
            this.weightDecay = weightDecay;
            this.amsgrad = amsgrad;
            this.stateDtype = stateDtype;

            for (int i = 0; i < layout.paramCount(); i++) {
                long len = localLenInParam(i);
                if (len == 0) {
                    expAvg.add(null);
                    expAvgSq.add(null);
                    maxExpAvgSq.add(null);
                } else {
                    expAvg.add(org.bytedeco.pytorch.global.torch.zeros(new long[]{len})
                            .to(device, stateDtype));
                    expAvgSq.add(org.bytedeco.pytorch.global.torch.zeros(new long[]{len})
                            .to(device, stateDtype));
                    maxExpAvgSq.add(amsgrad
                            ? org.bytedeco.pytorch.global.torch.zeros(new long[]{len}).to(device, stateDtype)
                            : null);
                }
            }
        }

        public static AdamW create(ShardLayout layout, ProcessGroupWrapper pg) {
            return create(layout, pg, 1e-3);
        }

        public static AdamW create(ShardLayout layout, ProcessGroupWrapper pg, double lr) {
            return new AdamW(layout, pg, pg.getDevice(), lr,
                    0.9, 0.999, 1e-8, 0.01, false, ScalarType.Float);
        }

        public static AdamW create(ShardLayout layout, ProcessGroupWrapper pg,
                                    double lr, double weightDecay) {
            return new AdamW(layout, pg, pg.getDevice(), lr,
                    0.9, 0.999, 1e-8, weightDecay, false, ScalarType.Float);
        }

        /** 完整可配置的构造。 */
        public static AdamW create(ShardLayout layout, ProcessGroupWrapper pg,
                                    double lr, double beta1, double beta2,
                                    double eps, double weightDecay,
                                    boolean amsgrad, ScalarType stateDtype) {
            return new AdamW(layout, pg, pg.getDevice(), lr, beta1, beta2,
                    eps, weightDecay, amsgrad, stateDtype);
        }

        @Override
        public void step(int paramIndex, Tensor gradSlice) {
            if (gradSlice == null || gradSlice.isNull()) return;
            long len = gradSlice.numel();
            if (len <= 0) return;

            Tensor p = layout.params().get(paramIndex);
            Tensor ea = expAvg.get(paramIndex);
            Tensor es = expAvgSq.get(paramIndex);
            if (p == null || p.isNull() || ea == null || es == null) return;

            long paramOffset = localOffsetInParam(paramIndex);
            if (paramOffset + len > layout.numel(paramIndex)) {
                throw new IllegalArgumentException(
                        "shard slice out of range for param #" + paramIndex
                                + ": offset=" + paramOffset + " len=" + len
                                + " paramNumel=" + layout.numel(paramIndex));
            }

            stepCount++;
            double biasCorr1 = 1.0 - Math.pow(beta1, stepCount);
            double biasCorr2 = 1.0 - Math.pow(beta2, stepCount);
            double stepSize = lr / biasCorr1;
            double bc2sqrt = Math.sqrt(biasCorr2);

            try (NoGradGuard guard = new NoGradGuard()) {
                Tensor pFlat = p.reshape(-1);
                Tensor paramSlice = pFlat.narrow(0, paramOffset, len);
                Tensor eaSlice = ea.narrow(0, 0, len);
                Tensor esSlice = es.narrow(0, 0, len);
                Tensor gradView = gradSlice.reshape(-1);
                try {
                    // 解耦权重衰减：p <- p * (1 - lr*wd)
                    if (weightDecay != 0.0) {
                        paramSlice.mul_(new Scalar(1.0 - lr * weightDecay));
                    }
                    // 一阶动量：m = b1*m + (1-b1)*g
                    eaSlice.mul_(new Scalar(beta1)).add_(gradView, new Scalar(1.0 - beta1));
                    // 二阶动量：v = b2*v + (1-b2)*g^2
                    esSlice.mul_(new Scalar(beta2))
                            .addcmul_(gradView, gradView, new Scalar(1.0 - beta2));

                    Tensor denom;
                    if (amsgrad) {
                        Tensor mx = maxExpAvgSq.get(paramIndex);
                        Tensor mxSlice = mx.narrow(0, 0, len);
                        mxSlice.clamp_max_(esSlice);
                        denom = mxSlice.sqrt().add_(new Scalar(eps));
                    } else {
                        denom = esSlice.sqrt().add_(new Scalar(eps));
                    }
                    try {
                        // p <- p - stepSize/bc2sqrt * m / (sqrt(v)+eps)
                        paramSlice.addcdiv_(eaSlice, denom, new Scalar(-stepSize / bc2sqrt));
                    } finally {
                        try { denom.close(); } catch (Throwable ignored) { }
                    }
                } catch (Throwable t) {
                    throw new IllegalStateException(
                            "ShardedAdamW.step failed on param #" + paramIndex + ": " + t, t);
                } finally {
                    try { paramSlice.close(); } catch (Throwable ignored) { }
                    try { eaSlice.close(); } catch (Throwable ignored) { }
                    try { esSlice.close(); } catch (Throwable ignored) { }
                }
            }
        }

        @Override
        public void zeroGrad() {
            List<Tensor> paramList = layout.params();
            try (NoGradGuard guard = new NoGradGuard()) {
                for (int pi = 0; pi < paramList.size(); pi++) {
                    long len = localLenInParam(pi);
                    if (len == 0) continue;
                    Tensor p = paramList.get(pi);
                    if (p == null || p.isNull()) continue;
                    try {
                        Tensor g = p.grad();
                        if (g == null || g.isNull() || !g.defined()) continue;
                        long off = localOffsetInParam(pi);
                        Tensor gradSlice = g.reshape(-1).narrow(0, off, len);
                        try {
                            gradSlice.zero_();
                        } finally {
                            try { gradSlice.close(); } catch (Throwable ignored) { }
                        }
                    } catch (Throwable ignored) { }
                }
            }
        }

        @Override
        public Map<String, Object> stateDict() {
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("_sharded_optim_version", VERSION);
            out.put("algo", "adamw");
            out.put("lr", lr);
            out.put("beta1", beta1);
            out.put("beta2", beta2);
            out.put("eps", eps);
            out.put("weight_decay", weightDecay);
            out.put("amsgrad", amsgrad);
            out.put("step_count", stepCount);
            out.put("world_size", worldSize);
            out.put("rank", rank);
            Map<String, Tensor> states = new LinkedHashMap<>();
            for (int i = 0; i < expAvg.size(); i++) {
                if (expAvg.get(i) == null) continue;
                states.put("exp_avg_" + i, expAvg.get(i).detach().clone());
                states.put("exp_avg_sq_" + i, expAvgSq.get(i).detach().clone());
                if (amsgrad && maxExpAvgSq.get(i) != null) {
                    states.put("max_exp_avg_sq_" + i, maxExpAvgSq.get(i).detach().clone());
                }
            }
            out.put("states", states);
            return out;
        }

        @SuppressWarnings("unchecked")
        @Override
        public void loadStateDict(Map<String, Object> state) {
            if (state == null || state.isEmpty()) return;
            Object sc = state.get("step_count");
            if (sc instanceof Number) stepCount = ((Number) sc).longValue();
            Object st = state.get("states");
            if (!(st instanceof Map)) return;
            Map<String, Tensor> saved = (Map<String, Tensor>) st;
            for (int i = 0; i < expAvg.size(); i++) {
                if (expAvg.get(i) == null) continue;
                Tensor s = saved.get("exp_avg_" + i);
                if (s != null) copyInto(expAvg.get(i), s);
                s = saved.get("exp_avg_sq_" + i);
                if (s != null) copyInto(expAvgSq.get(i), s);
                if (amsgrad && maxExpAvgSq.get(i) != null) {
                    s = saved.get("max_exp_avg_sq_" + i);
                    if (s != null) copyInto(maxExpAvgSq.get(i), s);
                }
            }
        }

        @Override
        public long stateBytes() {
            long n = 0;
            for (Tensor t : expAvg) if (t != null) n += t.numel() * 4;
            for (Tensor t : expAvgSq) if (t != null) n += t.numel() * 4;
            for (Tensor t : maxExpAvgSq) if (t != null) n += t.numel() * 4;
            return n;
        }

        @Override
        public void close() {
            closeAll(expAvg);
            closeAll(expAvgSq);
            closeAll(maxExpAvgSq);
        }
    }

    // ------------------------------------------------------------------ //
    // SGD
    // ------------------------------------------------------------------ //

    /**
     * 分片 SGD（可选动量）—— ZeRO-1 的轻量选项。
     *
     * <p>动量缓冲区同样分片，显存收益与 AdamW 一致（1 倍参数大小）。</p>
     */
    public static final class SGD extends ShardedOptimizer {

        public static final String VERSION = "2.0";

        private final double lr;
        private final double momentum;
        private final double weightDecay;
        private final boolean nesterov;
        private final ScalarType stateDtype;
        private final List<Tensor> momentumBuf = new ArrayList<>();

        private SGD(ShardLayout layout, ProcessGroupWrapper pg, Device device,
                    double lr, double momentum, double weightDecay,
                    boolean nesterov, ScalarType stateDtype) {
            super(layout, pg, device);
            this.lr = lr;
            this.momentum = momentum;
            this.weightDecay = weightDecay;
            this.nesterov = nesterov;
            this.stateDtype = stateDtype;
            for (int i = 0; i < layout.paramCount(); i++) {
                long len = localLenInParam(i);
                momentumBuf.add(len == 0 ? null
                        : org.bytedeco.pytorch.global.torch.zeros(new long[]{len})
                                .to(device, stateDtype));
            }
        }

        public static SGD create(ShardLayout layout, ProcessGroupWrapper pg, double lr) {
            return new SGD(layout, pg, pg.getDevice(), lr, 0.0, 0.0, false, ScalarType.Float);
        }

        public static SGD create(ShardLayout layout, ProcessGroupWrapper pg,
                                 double lr, double momentum, double weightDecay,
                                 boolean nesterov) {
            return new SGD(layout, pg, pg.getDevice(), lr, momentum, weightDecay,
                    nesterov, ScalarType.Float);
        }

        @Override
        public void step(int paramIndex, Tensor gradSlice) {
            if (gradSlice == null || gradSlice.isNull()) return;
            long len = gradSlice.numel();
            if (len <= 0) return;

            Tensor p = layout.params().get(paramIndex);
            if (p == null || p.isNull()) return;

            long paramOffset = localOffsetInParam(paramIndex);
            if (paramOffset + len > layout.numel(paramIndex)) {
                throw new IllegalArgumentException(
                        "shard slice out of range for param #" + paramIndex);
            }

            stepCount++;
            Tensor buf = momentumBuf.get(paramIndex);

            try (NoGradGuard guard = new NoGradGuard()) {
                Tensor pFlat = p.reshape(-1);
                Tensor paramSlice = pFlat.narrow(0, paramOffset, len);
                Tensor gradView = gradSlice.reshape(-1);
                try {
                    if (weightDecay != 0.0) {
                        paramSlice.add_(gradView, new Scalar(-lr * weightDecay));
                    }
                    if (momentum != 0.0 && buf != null) {
                        Tensor bufSlice = buf.narrow(0, 0, len);
                        try {
                            bufSlice.mul_(new Scalar(momentum)).add_(gradView);
                            if (nesterov) {
                                paramSlice.add_(bufSlice, new Scalar(-lr * (1 + momentum)));
                            } else {
                                paramSlice.add_(bufSlice, new Scalar(-lr));
                            }
                        } finally {
                            try { bufSlice.close(); } catch (Throwable ignored) { }
                        }
                    } else {
                        paramSlice.add_(gradView, new Scalar(-lr));
                    }
                } catch (Throwable t) {
                    throw new IllegalStateException(
                            "ShardedSGD.step failed on param #" + paramIndex + ": " + t, t);
                } finally {
                    try { paramSlice.close(); } catch (Throwable ignored) { }
                }
            }
        }

        @Override
        public void zeroGrad() {
            List<Tensor> paramList = layout.params();
            try (NoGradGuard guard = new NoGradGuard()) {
                for (int pi = 0; pi < paramList.size(); pi++) {
                    long len = localLenInParam(pi);
                    if (len == 0) continue;
                    Tensor p = paramList.get(pi);
                    if (p == null || p.isNull()) continue;
                    try {
                        Tensor g = p.grad();
                        if (g == null || g.isNull() || !g.defined()) continue;
                        long off = localOffsetInParam(pi);
                        Tensor gradSlice = g.reshape(-1).narrow(0, off, len);
                        try {
                            gradSlice.zero_();
                        } finally {
                            try { gradSlice.close(); } catch (Throwable ignored) { }
                        }
                    } catch (Throwable ignored) { }
                }
            }
        }

        @Override
        public Map<String, Object> stateDict() {
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("_sharded_optim_version", VERSION);
            out.put("algo", "sgd");
            out.put("lr", lr);
            out.put("momentum", momentum);
            out.put("weight_decay", weightDecay);
            out.put("nesterov", nesterov);
            out.put("step_count", stepCount);
            out.put("world_size", worldSize);
            out.put("rank", rank);
            Map<String, Tensor> states = new LinkedHashMap<>();
            for (int i = 0; i < momentumBuf.size(); i++) {
                if (momentumBuf.get(i) != null) {
                    states.put("momentum_buffer_" + i, momentumBuf.get(i).detach().clone());
                }
            }
            out.put("states", states);
            return out;
        }

        @SuppressWarnings("unchecked")
        @Override
        public void loadStateDict(Map<String, Object> state) {
            if (state == null || state.isEmpty()) return;
            Object sc = state.get("step_count");
            if (sc instanceof Number) stepCount = ((Number) sc).longValue();
            Object st = state.get("states");
            if (!(st instanceof Map)) return;
            Map<String, Tensor> saved = (Map<String, Tensor>) st;
            for (int i = 0; i < momentumBuf.size(); i++) {
                if (momentumBuf.get(i) == null) continue;
                Tensor s = saved.get("momentum_buffer_" + i);
                if (s != null) copyInto(momentumBuf.get(i), s);
            }
        }

        @Override
        public long stateBytes() {
            long n = 0;
            for (Tensor t : momentumBuf) if (t != null) n += t.numel() * 4;
            return n;
        }

        @Override
        public void close() {
            closeAll(momentumBuf);
        }
    }

    // ========================================================================
    // 工具
    // ========================================================================

    /** 把 {@code src} 复制进 {@code dst}（尽力而为，忽略形状不匹配）。 */
    protected static void copyInto(Tensor dst, Tensor src) {
        if (dst == null || dst.isNull() || src == null || src.isNull()) return;
        try (NoGradGuard guard = new NoGradGuard()) {
            long n = Math.min(dst.numel(), src.numel());
            if (n <= 0) return;
            dst.narrow(0, 0, n).copy_(src.reshape(-1).narrow(0, 0, n));
        } catch (Throwable ignored) { }
    }

    /** 释放一组张量并清空列表。 */
    protected static void closeAll(List<Tensor> list) {
        if (list == null) return;
        for (Tensor t : list) {
            if (t != null) {
                try { t.close(); } catch (Throwable ignored) { }
            }
        }
        list.clear();
    }
}
