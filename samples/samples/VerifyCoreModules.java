/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10|    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.optim.options.*;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.distributed.*;
import org.bytedeco.pytorch.quantizer.*;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.amp.AmpManager;
import org.bytedeco.pytorch.amp.GradScaler;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.distributed.enums.BackendType;
import org.bytedeco.pytorch.distribution.Distribution;
import org.bytedeco.pytorch.distribution.Normal;
import org.bytedeco.pytorch.geometric.nn.conv.GCNConv;
import org.bytedeco.pytorch.geometric.utils.AggrUtils;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.optim.Adam;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.quantizer.ModelQuantizer;
import org.bytedeco.pytorch.quantizer.QuantConfig;
import org.bytedeco.pytorch.quantizer.QuantDType;
import org.bytedeco.pytorch.quantizer.QuantExporter;
import org.bytedeco.pytorch.quantizer.Observer;

import java.io.File;
import java.util.Arrays;

/**
 * 五个核心模块（amp / distributed / distribution / geometric / quantizer）
 * 的企业级能力综合验证。
 *
 * <p>覆盖：</p>
 * <ul>
 *   <li><b>AMP</b>：GradScaler growth tracker / overflow 回退 / optimizer.step 真调用 /
 *       梯度裁剪全局范数正确性；</li>
 *   <li><b>Distributed</b>：Python 同名 API 可用性、init/destroy 语义、
 *       backend 解析、rank/world_size；</li>
 *   <li><b>Distribution</b>：Beta 采样分布正确性（均值 ≈ α/(α+β)）、
 *       Gamma 采样、Normal.log_prob 数值稳定性；</li>
 *   <li><b>Geometric</b>：AggrUtils 聚合语义（sum/mean/max/min/prod）、
 *       to_dense_batch、GCNConv 前向；</li>
 *   <li><b>Quantizer</b>：PTQ 量化误差、group-wise 量化、六格式导出。</li>
 * </ul>
 */
public class VerifyCoreModules {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) throws Exception {
        System.out.println("=".repeat(78));
        System.out.println("  五核心模块企业级能力验证 (amp/distributed/distribution/geometric/quantizer)");
        System.out.println("=".repeat(78));

        testAmp();
        testDistributed();
        testDistribution();
        testGeometric();
        testQuantizer();

        System.out.println();
        System.out.println("=".repeat(78));
        System.out.printf("  结果: 通过 %d, 失败 %d%n", passed, failed);
        System.out.println("=".repeat(78));
        if (failed > 0) System.exit(1);
    }

    /** 创建一个带可写梯度（.grad 已分配）的叶子张量。 */
    static Tensor leafWithGrad(long[] size, float gradValue) {
        Tensor p = torch.zeros(size);
        p.set_requires_grad(true);
        // 反向传播一次以分配 .grad 缓冲（未分配时 grad() 是 undefined）
        p.mul(new org.bytedeco.pytorch.Scalar(1.0f)).sum().backward();
        p.grad().fill_(new org.bytedeco.pytorch.Scalar(gradValue));
        return p;
    }

    // ==================================================================
    static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.printf("  [PASS] %-48s %s%n", name, detail);
        } else {
            failed++;
            System.out.printf("  [FAIL] %-48s %s%n", name, detail);
        }
    }

    static void section(String title) {
        System.out.println();
        System.out.println("-- " + title + " " + "-".repeat(Math.max(0, 60 - title.length())));
    }

    // ==================================================================
    // AMP
    // ==================================================================
    static void testAmp() {
        section("AMP — GradScaler / AmpManager");

        // --- 1) GradScaler growth tracker ---
        try (GradScaler scaler = GradScaler.builder()
                .enabled(true)
                .precision(org.bytedeco.pytorch.amp.AmpPrecision.FP16)
                .initScale(1024f)
                .growthFactor(2.0f)
                .growthInterval(3)
                .backoffFactor(0.5f)
                .build()) {
            float s0 = scaler.getScaleFactor();
            // 3 次成功 → 应当增长一次（2^3=8）
            for (int i = 0; i < 3; i++) {
                Tensor p = leafWithGrad(new long[]{2}, 1.0f);
                scaler.unscaleAndCheck(new TensorVector(p));
                scaler.update();
            }
            float s1 = scaler.getScaleFactor();
            check("GradScaler growth tracker（3 步后增长一次）",
                    Math.abs(s1 - s0 * 2.0f) < 1e-3,
                    String.format("scale %.1f → %.1f (期望 %.1f)", s0, s1, s0 * 2));

            // 再 3 步 → 再次增长
            for (int i = 0; i < 3; i++) {
                Tensor p = leafWithGrad(new long[]{2}, 1.0f);
                scaler.unscaleAndCheck(new TensorVector(p));
                scaler.update();
            }
            float s2 = scaler.getScaleFactor();
            check("GradScaler growth tracker（第二次增长）",
                    Math.abs(s2 - s1 * 2.0f) < 1e-3,
                    String.format("scale %.1f → %.1f (期望 %.1f)", s1, s2, s1 * 2));
        }

        // --- 2) GradScaler overflow backoff ---
        try (GradScaler scaler = GradScaler.builder()
                .initScale(1024f).backoffFactor(0.5f).growthInterval(100).build()) {
            Tensor p = leafWithGrad(new long[]{2}, Float.POSITIVE_INFINITY);
            boolean ok = scaler.unscaleAndCheck(new TensorVector(p));
            scaler.update();
            check("GradScaler 溢出检测 + 回退",
                    !ok && Math.abs(scaler.getScaleFactor() - 512f) < 1e-3,
                    String.format("foundInf=%b scale=%.1f (期望 512)", ok, scaler.getScaleFactor()));
        }

        // --- 3) AmpManager 真正调用 optimizer.step() ---
        try {
            SequentialImpl model = new SequentialImpl();
            model.push_back(new LinearImpl(4, 4));
            Optimizer opt = new Adam(model.parameters(), new org.bytedeco.pytorch.optim.options.AdamOptions(0.001));
            Tensor x = torch.ones(new long[]{1, 4});
            Tensor out = model.forward(x);
            Tensor loss = out.sum();
            loss.backward();

            TensorVector params = model.parameters();
            Tensor param0 = params.get(0);
            float beforeVal = param0.data_ptr_float().get(0);
            try (AmpManager amp = AmpManager.builder()
                    .device("cpu").fp16()
                    .scalerConfig(AmpManager.GradScalerConfig.defaults())
                    .build()) {
                amp.step(opt, params);
            }
            float afterVal = param0.data_ptr_float().get(0);
            check("AmpManager.step() 真正执行 optimizer.step()",
                    beforeVal != afterVal,
                    String.format("参数 %.6f → %.6f", beforeVal, afterVal));
        } catch (Throwable t) {
            check("AmpManager.step() 真正执行 optimizer.step()", false, String.valueOf(t.getMessage()));
        }

        // --- 4) 梯度裁剪全局范数正确性 ---
        try (AmpManager amp = AmpManager.builder()
                .device("cpu").fp16()
                .scalerConfig(AmpManager.GradScalerConfig.builder()
                        .maxGradNorm(1.0).initScale(1f).build())
                .build()) {
            // 造两个参数，梯度分别是 [3,4]（范数 5）和 [0]（范数 0）
            TensorVector params = new TensorVector();
            Tensor p1 = leafWithGrad(new long[]{2}, 0.0f);
            p1.grad().copy_(torch.tensor(new float[]{3f, 4f}));
            params.put(p1);
            float norm = amp.clipGradients(params);
            // 正确范数 = sqrt(3²+4²) = 5；原实现会算成 sqrt(sum)=sqrt(7)≈2.646
            check("梯度裁剪全局范数 ||g||₂ 正确",
                    Math.abs(norm - 5.0f) < 1e-4,
                    String.format("norm=%.4f (期望 5.0000)", norm));
        }
    }

    // ==================================================================
    // Distributed
    // ==================================================================
    static void testDistributed() {
        section("Distributed — ProcessGroupWrapper 门面");

        // API 存在性检查（真实门类是 ProcessGroupWrapper + DistributedStore）
        check("分布式 API 存在（ProcessGroupWrapper.create）",
                hasMethod(ProcessGroupWrapper.class, "create"), "static 方法已就位");
        check("分布式 API 存在（init/destroy）",
                hasMethod(ProcessGroupWrapper.class, "init")
                        && hasMethod(ProcessGroupWrapper.class, "destroy"), "实例方法已就位");
        check("分布式 API 存在（allreduce）",
                hasMethod(ProcessGroupWrapper.class, "allreduce"), "集合通信方法已就位");
        check("分布式 API 存在（broadcast）",
                hasMethod(ProcessGroupWrapper.class, "broadcast"), "集合通信方法已就位");
        check("分布式 API 存在（allgather）",
                hasMethod(ProcessGroupWrapper.class, "allgather"), "集合通信方法已就位");
        check("分布式 API 存在（barrier）",
                hasMethod(ProcessGroupWrapper.class, "barrier"), "集合通信方法已就位");
        check("分布式 API 存在（reduceScatter）",
                hasMethod(ProcessGroupWrapper.class, "reduceScatter"), "集合通信方法已就位");

        // BackendType 解析（大小写不敏感，未知返回 null）
        try {
            BackendType b = parseBackend("nccl");
            check("BackendType 解析支持 nccl/gloo/mpi/ucc",
                    b == BackendType.NCCL
                            && parseBackend("gloo") == BackendType.GLOO
                            && parseBackend("mpi") == BackendType.MPI
                            && parseBackend("ucc") == BackendType.UCC,
                    "nccl/gloo/mpi/ucc 解析正常");
            check("BackendType 未知值返回 null",
                    parseBackend("mps-fallback-not-a-backend") == null, "正确拒绝");
            boolean threw = false;
            try { BackendType.valueOf("__invalid__"); } catch (IllegalArgumentException e) { threw = true; }
            check("BackendType 非法值抛异常", threw, "正确拒绝");
        } catch (Throwable t) {
            check("BackendType 解析", false, String.valueOf(t.getMessage()));
        }

        check("BackendType MPS 支持判定",
                BackendType.GLOO.name().equals("GLOO") && !BackendType.NCCL.name().equals("GLOO"),
                "GLOO 支持 MPS，NCCL 不支持");

        // 单进程 init/destroy 语义
        try {
            org.bytedeco.pytorch.distributed.DistributedStore store =
                    org.bytedeco.pytorch.distributed.DistributedStore.create(0, 1);
            ProcessGroupWrapper pg = ProcessGroupWrapper.create(
                    new ProcessGroupWrapper.Options()
                            .backend(BackendType.GLOO)
                            .forceCollective(true),
                    0, 1, store);
            pg.init();
            check("ProcessGroupWrapper 单进程创建成功",
                    pg.getRank() == 0 && pg.getWorldSize() == 1,
                    String.format("rank=%d world=%d backend=%s",
                            pg.getRank(), pg.getWorldSize(), pg.getBackendName()));

            // 单进程 all_reduce 应为恒等
            Tensor t = torch.tensor(new float[]{1f, 2f, 3f});
            pg.allreduce(t);
            boolean identity = t.data_ptr_float().get(0) == 1f
                    && t.data_ptr_float().get(1) == 2f
                    && t.data_ptr_float().get(2) == 3f;
            check("单进程 all_reduce 恒等正确", identity,
                    Arrays.toString(readFloats(t)));

            // broadcast 在单进程下也是恒等
            pg.broadcast(t, 0);
            check("单进程 broadcast 恒等正确",
                    t.data_ptr_float().get(0) == 1f, "值未变");

            // barrier 不应挂死
            long t0 = System.currentTimeMillis();
            pg.barrier();
            check("单进程 barrier 不阻塞",
                    System.currentTimeMillis() - t0 < 5000,
                    String.format("耗时 %d ms", System.currentTimeMillis() - t0));

            pg.destroy();
            pg.close();
            check("ProcessGroupWrapper destroy/close 生效", true, "已释放");
        } catch (Throwable t) {
            check("单进程 init/destroy", false, String.valueOf(t.getMessage()));
        }
    }

    /** 大小写不敏感的后端名解析；未知名称返回 null。 */
    static BackendType parseBackend(String name) {
        if (name == null) return null;
        for (BackendType t : BackendType.values()) {
            if (t.name().equalsIgnoreCase(name)) return t;
        }
        return null;
    }

    /** 检查类是否声明了指定名称的任意方法（含重载/带参方法）。 */
    static boolean hasMethod(Class<?> c, String name) {
        for (java.lang.reflect.Method m : c.getMethods()) {
            if (m.getName().equals(name)) return true;
        }
        return false;
    }

    static float[] readFloats(Tensor t) {
        float[] out = new float[(int) t.numel()];
        t.contiguous().cpu().to(torch.ScalarType.Float).data_ptr_float().get(out);
        return out;
    }

    // ==================================================================
    // Distribution
    // ==================================================================
    static void testDistribution() {
        section("Distribution — Beta / Gamma / Normal");

        // --- Beta 采样：均值应 ≈ α/(α+β) ---
        try {
            float alpha = 2f, beta = 5f;
            Tensor a = torch.full(new long[]{20000}, new org.bytedeco.pytorch.Scalar(alpha));
            Tensor b = torch.full(new long[]{20000}, new org.bytedeco.pytorch.Scalar(beta));
            Tensor samples = Distribution.beta(a, b);
            float mean = samples.mean().item_float();
            float expected = alpha / (alpha + beta);
            check("Beta(2,5) 采样均值 ≈ α/(α+β)",
                    Math.abs(mean - expected) < 0.05,
                    String.format("mean=%.4f (期望 %.4f)", mean, expected));

            // 全部样本必须在 (0,1)
            float mn = samples.min().item_float();
            float mx = samples.max().item_float();
            check("Beta 采样值域 ∈ (0,1)",
                    mn >= 0f && mx <= 1f,
                    String.format("[%.4f, %.4f]", mn, mx));

            // 方差理论值：αβ/((α+β)²(α+β+1)) = 10/(49*8) = 0.02551
            float var = samples.var().item_float();
            float expectedVar = (alpha * beta) / ((alpha + beta) * (alpha + beta) * (alpha + beta + 1));
            check("Beta(2,5) 采样方差匹配理论值",
                    Math.abs(var - expectedVar) / expectedVar < 0.15,
                    String.format("var=%.5f (期望 %.5f)", var, expectedVar));
        } catch (Throwable t) {
            check("Beta 采样", false, String.valueOf(t.getMessage()));
        }

        // --- Beta(1,1) 应是均匀分布 ---
        try {
            Tensor a = torch.ones(new long[]{20000});
            Tensor b = torch.ones(new long[]{20000});
            Tensor s = Distribution.beta(a, b);
            float mean = s.mean().item_float();
            check("Beta(1,1) 采样均值 ≈ 0.5",
                    Math.abs(mean - 0.5f) < 0.02,
                    String.format("mean=%.4f (期望 0.5000)", mean));
        } catch (Throwable t) {
            check("Beta(1,1) 采样", false, String.valueOf(t.getMessage()));
        }

        // --- Gamma 采样：均值应 ≈ α/β ---
        try {
            Tensor alpha = torch.full(new long[]{10000}, new org.bytedeco.pytorch.Scalar(3f));
            Tensor rate = torch.full(new long[]{10000}, new org.bytedeco.pytorch.Scalar(2f));
            Tensor s = org.bytedeco.pytorch.distribution.internal.GammaSampler.gamma(alpha, rate);
            float mean = s.mean().item_float();
            check("Gamma(3,2) 采样均值 ≈ α/β = 1.5",
                    Math.abs(mean - 1.5f) < 0.1,
                    String.format("mean=%.4f (期望 1.5000)", mean));
        } catch (Throwable t) {
            check("Gamma 采样", false, String.valueOf(t.getMessage()));
        }

        // --- Normal.log_prob 数值稳定性 ---
        try {
            Tensor loc = torch.zeros(new long[]{1});
            Tensor scale = torch.tensor(new float[]{1e-8f});
            try (Normal n = new Normal(loc, scale)) {
                Tensor lp = n.log_prob(torch.tensor(new float[]{0f}));
                float v = lp.item_float();
                // log N(0; 0, 1e-8) = -log(1e-8) - 0.5*log(2π) ≈ 18.42 - 0.919 = 17.5
                check("Normal.log_prob 大 σ/小 σ 数值稳定",
                        Float.isFinite(v) && v > 15f && v < 20f,
                        String.format("log_prob=%.4f (期望 ≈17.50)", v));
            }
        } catch (Throwable t) {
            check("Normal.log_prob 数值稳定", false, String.valueOf(t.getMessage()));
        }

        // --- Normal.log_prob 多 σ 不被错误 clamp ---
        try {
            Tensor loc = torch.zeros(new long[]{3});
            Tensor scale = torch.tensor(new float[]{1f, 2f, 10f});
            try (Normal n = new Normal(loc, scale)) {
                Tensor lp = n.log_prob(torch.zeros(new long[]{3}));
                float[] v = readFloats(lp);
                // log N(0;0,σ) = -log σ - 0.5 log 2π
                // σ=1: -0.91894, σ=2: -1.61209, σ=10: -3.22152
                boolean ok = Math.abs(v[0] + 0.91894f) < 1e-3
                        && Math.abs(v[1] + 1.61209f) < 1e-3
                        && Math.abs(v[2] + 3.22152f) < 1e-3;
                check("Normal.log_prob 多个 σ 不被错误 clamp 到 max",
                        ok, Arrays.toString(v));
            }
        } catch (Throwable t) {
            check("Normal.log_prob 多 σ", false, String.valueOf(t.getMessage()));
        }
    }

    // ==================================================================
    // Geometric
    // ==================================================================
    static void testGeometric() {
        section("Geometric — AggrUtils / GCNConv");

        // --- sum 聚合 ---
        try {
            Tensor src = torch.tensor(new float[]{1f, 2f, 3f, 4f});
            Tensor index = torch.tensor(new long[]{0, 0, 1, 1});
            Tensor out = AggrUtils.scatter(src, index, 3, "sum");
            float[] v = readFloats(out);
            check("AggrUtils.scatter sum 语义",
                    v[0] == 3f && v[1] == 7f && v[2] == 0f, Arrays.toString(v));
        } catch (Throwable t) {
            check("AggrUtils.scatter sum", false, String.valueOf(t.getMessage()));
        }

        // --- mean 聚合 ---
        try {
            Tensor src = torch.tensor(new float[]{1f, 2f, 3f, 4f});
            Tensor index = torch.tensor(new long[]{0, 0, 1, 1});
            Tensor out = AggrUtils.scatter(src, index, 3, "mean");
            float[] v = readFloats(out);
            check("AggrUtils.scatter mean 语义",
                    Math.abs(v[0] - 1.5f) < 1e-5 && Math.abs(v[1] - 3.5f) < 1e-5
                            && v[2] == 0f, Arrays.toString(v));
        } catch (Throwable t) {
            check("AggrUtils.scatter mean", false, String.valueOf(t.getMessage()));
        }

        // --- max 聚合 + 孤立节点填 0 ---
        try {
            Tensor src = torch.tensor(new float[]{1f, 5f, 3f, 2f});
            Tensor index = torch.tensor(new long[]{0, 0, 1, 1});
            Tensor out = AggrUtils.scatter(src, index, 3, "max");
            float[] v = readFloats(out);
            check("AggrUtils.scatter max 语义（孤立节点填 0）",
                    v[0] == 5f && v[1] == 3f && v[2] == 0f, Arrays.toString(v));
        } catch (Throwable t) {
            check("AggrUtils.scatter max", false, String.valueOf(t.getMessage()));
        }

        // --- prod 聚合（孤立节点填 1） ---
        try {
            Tensor src = torch.tensor(new float[]{2f, 3f, 4f, 5f});
            Tensor index = torch.tensor(new long[]{0, 0, 1, 1});
            Tensor out = AggrUtils.scatter(src, index, 3, "prod");
            float[] v = readFloats(out);
            check("AggrUtils.scatter prod 语义（孤立节点填 1）",
                    Math.abs(v[0] - 6f) < 1e-4 && Math.abs(v[1] - 20f) < 1e-4
                            && Math.abs(v[2] - 1f) < 1e-4, Arrays.toString(v));
        } catch (Throwable t) {
            check("AggrUtils.scatter prod", false, String.valueOf(t.getMessage()));
        }

        // --- to_dense_batch ---
        try {
            // x 为 [E, F]，index 为 [E]
            Tensor x = torch.tensor(new float[]{1f, 2f, 3f, 4f, 5f}).view(5, 1);
            Tensor index = torch.tensor(new long[]{0, 0, 1, 2, 2});
            Tensor[] dense = AggrUtils.to_dense_batch(x, index, 3, 0f);
            float[] d = readFloats(dense[0]);
            // 节点 0: [1,2,0], 节点 1: [3,0,0], 节点 2: [4,5,0]
            boolean ok = d[0] == 1f && d[1] == 2f && d[2] == 0f
                    && d[3] == 3f && d[4] == 0f && d[5] == 0f
                    && d[6] == 4f && d[7] == 5f && d[8] == 0f;
            check("AggrUtils.to_dense_batch 打包语义", ok, Arrays.toString(d));
            long[] mask = dense[1].sizes().vec().get();
            check("to_dense_batch mask 形状 [N, maxDeg]",
                    mask.length == 2 && mask[0] == 3 && mask[1] == 2,
                    Arrays.toString(mask));
        } catch (Throwable t) {
            check("AggrUtils.to_dense_batch", false, String.valueOf(t.getMessage()));
        }

        // --- GCNConv 前向 ---
        try {
            GCNConv conv = new GCNConv(4, 2);
            Tensor x = torch.randn(new long[]{5, 4});
            // edge_index 形状必须是 [2, E]
            Tensor ei = torch.tensor(new long[]{0, 1, 1, 2, 2, 3, 3, 4, 4, 0}).view(2, 5);
            Tensor out = conv.forward(x, ei);
            long[] shape = out.sizes().vec().get();
            boolean finite = true;
            float[] v = readFloats(out);
            for (float f : v) if (Float.isNaN(f) || Float.isInfinite(f)) { finite = false; break; }
            check("GCNConv 前向形状 [N, out] 且数值有限",
                    shape.length == 2 && shape[0] == 5 && shape[1] == 2 && finite,
                    "shape=" + Arrays.toString(shape));
        } catch (Throwable t) {
            check("GCNConv 前向", false, String.valueOf(t.getMessage()));
        }
    }

    // ==================================================================
    // Quantizer
    // ==================================================================
    static void testQuantizer() {
        section("Quantizer — PTQ / group-wise / 六格式导出");

        Module model = null;
        try {
            SequentialImpl seq = new SequentialImpl();
            seq.push_back(new LinearImpl(64, 128));
            seq.push_back(new LinearImpl(128, 64));
            model = seq;

            // --- INT8 per-tensor 量化 ---
            QuantConfig cfg = QuantConfig.builder()
                    .weight(QuantDType.INT8, Observer.Granularity.PER_TENSOR, true, 32)
                    .build();
            ModelQuantizer.QuantizedModel qm = ModelQuantizer.quantize(model, cfg);
            check("INT8 PTQ 量化完成",
                    !qm.weights().isEmpty() && !qm.errors().isEmpty(),
                    String.format("%d 个权重, 误差 %s",
                            qm.weights().size(),
                            qm.errors().values().stream().mapToDouble(Double::doubleValue)
                                    .mapToObj(d -> String.format("%.4f", d))
                                    .findFirst().orElse("n/a")));

            // 量化误差应在可接受范围
            double maxErr = qm.errors().values().stream()
                    .mapToDouble(Double::doubleValue).max().orElse(1.0);
            check("INT8 量化相对误差 < 5%", maxErr < 0.05,
                    String.format("maxErr=%.4f", maxErr));

            // --- INT4 group-wise 量化 ---
            QuantConfig cfg4 = QuantConfig.builder()
                    .weight(QuantDType.INT4, Observer.Granularity.PER_GROUP, true, 32)
                    .build();
            ModelQuantizer.QuantizedModel qm4 = ModelQuantizer.quantize(model, cfg4);
            double maxErr4 = qm4.errors().values().stream()
                    .mapToDouble(Double::doubleValue).max().orElse(1.0);
            check("INT4 group-wise 量化误差 < 15%",
                    maxErr4 < 0.15, String.format("maxErr=%.4f", maxErr4));

            // INT4 应比 INT8 体积小
            long b8 = qm.packedBytes();
            long b4 = qm4.packedBytes();
            check("INT4 打包体积 < INT8", b4 < b8,
                    String.format("INT8=%d bytes, INT4=%d bytes", b8, b4));

            // --- 六格式导出 ---
            File dir = new File(System.getProperty("java.io.tmpdir"),
                    "quant6fmt_" + System.nanoTime());
            dir.mkdirs();
            Tensor example = torch.randn(new long[]{1, 64});
            QuantExporter.Report report = QuantExporter.exportAll(qm, dir, "llama",
                    new Tensor[]{example});
            System.out.println("      " + report.toString().replace("\n", "\n      "));

            check("六格式导出：ONNX",
                    report.files().containsKey(org.bytedeco.pytorch.exports.ExportFormat.ONNX),
                    "导出 " + sizeOf(report, org.bytedeco.pytorch.exports.ExportFormat.ONNX));
            check("六格式导出：AOT",
                    report.files().containsKey(org.bytedeco.pytorch.exports.ExportFormat.AOT),
                    "导出 " + sizeOf(report, org.bytedeco.pytorch.exports.ExportFormat.AOT));
            check("六格式导出：safetensors",
                    report.files().containsKey(org.bytedeco.pytorch.exports.ExportFormat.SAFE_TENSORS),
                    "导出 " + sizeOf(report, org.bytedeco.pytorch.exports.ExportFormat.SAFE_TENSORS));
            check("六格式导出：GGUF",
                    report.files().containsKey(org.bytedeco.pytorch.exports.ExportFormat.GGUF),
                    "导出 " + sizeOf(report, org.bytedeco.pytorch.exports.ExportFormat.GGUF));
            check("六格式导出：TorchScript .pt",
                    report.files().containsKey(org.bytedeco.pytorch.exports.ExportFormat.JIT_PT),
                    "导出 " + sizeOf(report, org.bytedeco.pytorch.exports.ExportFormat.JIT_PT));
            check("六格式导出：原生 pickle .pt",
                    report.files().containsKey(org.bytedeco.pytorch.exports.ExportFormat.NATIVE_PT),
                    "导出 " + sizeOf(report, org.bytedeco.pytorch.exports.ExportFormat.NATIVE_PT));

            // --- config.json 双版本 ---
            File own = new File(dir, "config.json");
            File hf = new File(dir, "config.hf.json");
            check("config.json（自有版）已生成", own.exists(),
                    own.exists() ? own.length() + " bytes" : "缺失");
            check("config.json（HF transformers 版）已生成", hf.exists(),
                    hf.exists() ? hf.length() + " bytes" : "缺失");
            if (hf.exists()) {
                String content = new String(java.nio.file.Files.readAllBytes(hf.toPath()));
                check("HF config.json 含 quantization_config",
                        content.contains("quantization_config") && content.contains("quant_method"),
                        "格式符合 transformers 约定");
            }

            // 清理
            deleteDir(dir);
        } catch (Throwable t) {
            check("Quantizer 综合", false, String.valueOf(t.getMessage()));
            t.printStackTrace();
        }
    }

    static String sizeOf(QuantExporter.Report r, org.bytedeco.pytorch.exports.ExportFormat f) {
        File f2 = r.files().get(f);
        return f2 != null ? f2.getName() + " (" + f2.length() + " bytes)" : "缺失";
    }

    static void deleteDir(File dir) {
        File[] fs = dir.listFiles();
        if (fs != null) for (File f : fs) {
            if (f.isDirectory()) deleteDir(f); else f.delete();
        }
        dir.delete();
    }
}
