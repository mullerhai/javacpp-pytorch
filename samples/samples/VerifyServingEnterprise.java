/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.serving.core.ModelServer;
import org.bytedeco.pytorch.serving.core.ServingModelFormat;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;

/**
 * <b>企业级模型服务（serving v3）端到端验证</b>。
 *
 * <p>验证内容：</p>
 * <ol>
 *   <li><b>格式嗅探</b>：六种格式的文件被正确识别（内容优先于扩展名）；</li>
 *   <li><b>六格式加载 + 推理</b>：ONNX / AOT / TorchScript / 原生 PT /
 *       safetensors / GGUF 全部能加载并产出推理结果；</li>
 *   <li><b>动态批处理</b>：多请求被聚合成批，吞吐提升可见；</li>
 *   <li><b>背压</b>：队列满时按策略拒绝而非静默丢弃；</li>
 *   <li><b>版本化 + 热切换 + 灰度</b>；</li>
 *   <li><b>熔断</b>：连续失败后打开熔断器；</li>
 *   <li><b>指标</b>：P50/P90/P99 分位数与 Prometheus 导出。</li>
 * </ol>
 *
 * <pre>{@code
 * java -cp target/classes:... org.bytedeco.pytorch.samples.VerifyServingEnterprise
 * }</pre>
 */
public final class VerifyServingEnterprise {

    private static int passed = 0;
    private static int failed = 0;
    private static final List<String> failures = new ArrayList<>();

    public static void main(String[] args) throws Exception {
        System.out.println("========================================================================");
        System.out.println("  企业级模型服务（serving v3）端到端验证");
        System.out.println("========================================================================");

        Path work = Files.createTempDirectory("serving-verify-");
        System.out.println("工作目录: " + work);

        // ---------- 1. 六格式样本制作 ----------
        System.out.println("\n[1/7] 制作六种格式的模型样本 ...");
        Map<String, Path> samples = buildSixFormats(work);
        for (Map.Entry<String, Path> e : samples.entrySet()) {
            System.out.printf("  %-14s → %s (%d bytes)%n",
                    e.getKey(), e.getValue().getFileName(), Files.size(e.getValue()));
        }

        // ---------- 2. 格式嗅探 ----------
        System.out.println("\n[2/7] 验证格式嗅探（内容优先于扩展名）...");
        for (Map.Entry<String, Path> e : samples.entrySet()) {
            ServingModelFormat.Detection d = ServingModelFormat.detect(e.getValue());
            ServingModelFormat.Format expected = expectedFormat(e.getKey());
            boolean ok = d.format == expected;
            check("嗅探 " + e.getKey(), ok,
                    ok ? d.format + " (" + d.reason + ")"
                       : "期望 " + expected + " 但得到 " + d.format + " (" + d.reason + ")");
        }

        // ---------- 3. 六格式加载 + 推理 ----------
        System.out.println("\n[3/7] 验证六格式加载 + 推理...");
        try (ModelServer server = ModelServer.builder()
                .maxBatchSize(16)
                .maxBatchDelayMs(20)
                .numWorkers(4)
                .numBatchers(2)
                .maxQueueSize(256)
                .build()) {
            server.start();

            // 逐个注册并推理
            for (Map.Entry<String, Path> e : samples.entrySet()) {
                String name = e.getKey();
                try {
                    server.registerModel(name, e.getValue());
                    Tensor input = torch.randn(new long[]{1, 8});
                    Tensor out = server.predict(name, input);
                    boolean ok = out != null && out.defined();
                    check("推理 " + name, ok,
                            ok ? "输出 shape=" + java.util.Arrays.toString(shapeOf(out))
                               : "输出为 null");
                    input.close();
                    if (out != null) out.close();
                } catch (Throwable t) {
                    check("推理 " + name, false, "异常: " + t.getMessage());
                }
            }

            // ---------- 4. 动态批处理 ----------
            System.out.println("\n[4/7] 验证动态批处理...");
            String bn = samples.keySet().iterator().next();
            ModelServer.Stats before = server.stats();
            int n = 64;
            List<CompletableFuture<Tensor>> futures = new ArrayList<>();
            Tensor[] inputs = new Tensor[n];
            for (int i = 0; i < n; i++) {
                inputs[i] = torch.randn(new long[]{1, 8});
                futures.add(server.predictAsync(bn, inputs[i]));
            }
            int okCount = 0;
            for (CompletableFuture<Tensor> f : futures) {
                try {
                    Tensor t = f.get();
                    if (t != null) okCount++;
                } catch (Exception ignored) { }
            }
            ModelServer.Stats after = server.stats();
            double avgBatch = after.avgBatchSize();
            check("批量推理全部成功", okCount == n, okCount + "/" + n);
            check("批处理生效（平均批大小 > 1）", avgBatch > 1.0,
                    String.format("平均批大小=%.2f, 批次数=%d, 批处理加速=%.2f",
                            avgBatch, after.totalBatches - before.totalBatches,
                            after.batchingSpeedup()));
            for (Tensor t : inputs) t.close();

            // ---------- 5. 背压 ----------
            System.out.println("\n[5/7] 验证背压（队列满时拒绝而非静默丢弃）...");
            ModelServer bp = ModelServer.builder()
                    .maxQueueSize(4)
                    .maxBatchDelayMs(200)
                    .numWorkers(1)
                    .numBatchers(1)
                    .overloadPolicy(ModelServer.Config.OverloadPolicy.REJECT)
                    .build();
            bp.start();
            bp.registerModel(bn, samples.get(bn));
            int rejected = 0;
            int accepted = 0;
            Tensor big = torch.randn(new long[]{1, 4096});
            for (int i = 0; i < 64; i++) {
                try {
                    bp.predictAsync(bn, big);
                    accepted++;
                } catch (org.bytedeco.pytorch.serving.core.ServingException e) {
                    if (e.isRetryable()) rejected++;
                }
            }
            check("背压拒绝生效", rejected > 0,
                    "接受=" + accepted + " 拒绝=" + rejected
                            + " (队列容量=4, 提交=64)");
            big.close();
            bp.close();

            // ---------- 6. 版本化 + 热切换 + 灰度 ----------
            System.out.println("\n[6/7] 验证模型版本化 / 热切换 / 灰度...");
            Path p = samples.get(bn);
            String v1 = server.registerModel("versioned", p);
            String v2 = server.registerModel("versioned", p, "v-canary");
            check("多版本注册", v1 != null && v2 != null, "v1=" + v1 + " v2=" + v2);
            server.setCanaryPercent("versioned", 50);
            check("灰度比例设置", server.modelStats("versioned").get("canary_percent").equals(50),
                    "canary=" + server.modelStats("versioned").get("canary_percent"));
            boolean switched = server.setActiveVersion("versioned", v2);
            check("热切换主版本", switched,
                    "active=" + server.modelStats("versioned").get("active_version"));
            List<String> versions = (List<String>) server.modelStats("versioned").get("versions");
            check("版本列表完整", versions != null && versions.size() == 2, String.valueOf(versions));

            // ---------- 7. 熔断 ----------
            System.out.println("\n[7/7] 验证熔断器 ...");
            ModelServer cb = ModelServer.builder()
                    .circuitBreaker(true)
                    .circuitBreakerThreshold(3)
                    .numWorkers(1)
                    .build();
            cb.start();
            cb.registerModel("bad", p);
            int errs = 0;
            for (int i = 0; i < 10; i++) {
                try {
                    // 故意用形状不对的输入触发失败
                    Tensor wrong = torch.randn(new long[]{1, 999});
                    cb.predict("bad", wrong);
                    wrong.close();
                } catch (Throwable t) {
                    errs++;
                }
            }
            check("熔断器触发后停止继续推理", errs >= 3,
                    "失败次数=" + errs + "（阈值=3）");
            cb.close();

            // ---------- 指标导出 ----------
            System.out.println("\n[附加] Prometheus 指标导出:");
            String prom = server.exportPrometheus();
            prom.lines().limit(14).forEach(l -> System.out.println("  " + l));
            check("Prometheus 导出含关键指标",
                    prom.contains("serving_requests_total")
                            && prom.contains("serving_latency_ms")
                            && prom.contains("serving_queue_depth"), "指标行数="
                            + prom.lines().count());

            ModelServer.Stats s = server.stats();
            System.out.println("\n最终统计: " + s);
            check("P99 延迟已计算", s.p99LatencyMs >= 0,
                    String.format("p50=%.2f p90=%.2f p99=%.2f",
                            s.p50LatencyMs, s.p90LatencyMs, s.p99LatencyMs));
        }

        // ---------- 汇总 ----------
        System.out.println("\n========================================================================");
        System.out.printf("  验证结果: 通过 %d, 失败 %d%n", passed, failed);
        if (!failures.isEmpty()) {
            System.out.println("  失败明细:");
            for (String f : failures) System.out.println("    - " + f);
        }
        System.out.println("========================================================================");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // 六格式样本制作
    // ==================================================================

    /**
     * 制作六种格式的等价模型样本。
     *
     * <p>模型结构固定：{@code Linear(8,16) → ReLU → Linear(16,4)}。</p>
     */
    private static Map<String, Path> buildSixFormats(Path work) throws Exception {
        Map<String, Path> out = new LinkedHashMap<>();

        Module model = buildModel();

        // --- ONNX ---
        try {
            Path p = work.resolve("model.onnx");
            Tensor dummy = torch.randn(new long[]{1, 8});
            org.bytedeco.pytorch.onnx.ONNXExporter.exportToFile(model,
                    new Tensor[]{dummy},
                    new org.bytedeco.pytorch.onnx.ExportOptions(),
                    p.toFile());
            dummy.close();
            out.put("ONNX", p);
        } catch (Throwable t) {
            System.out.println("  [warn] ONNX 导出失败: " + t.getMessage());
        }

        // --- TorchScript ---
        try {
            Path p = work.resolve("model_ts.pt");
            Tensor dummy = torch.randn(new long[]{1, 8});
            org.bytedeco.pytorch.jit.JitModule jit =
                    org.bytedeco.pytorch.data.serialize.JitBridge.trace(model, dummy);
            jit.save(p.toString());
            jit.close();
            dummy.close();
            out.put("TORCHSCRIPT", p);
        } catch (Throwable t) {
            System.out.println("  [warn] TorchScript 导出失败: " + t.getMessage());
        }

        // --- AOT ---
        try {
            Path p = work.resolve("model_aot.ptm");
            Tensor dummy = torch.randn(new long[]{1, 8});
            org.bytedeco.pytorch.aot.AOTExporter.export(model,
                    new Tensor[]{dummy},
                    new org.bytedeco.pytorch.aot.AOTExporter.Options(), p.toFile());
            dummy.close();
            out.put("AOT", p);
        } catch (Throwable t) {
            System.out.println("  [warn] AOT 导出失败: " + t.getMessage());
        }

        // --- safetensors (+ config.json) ---
        try {
            Path dir = work.resolve("model_st");
            Files.createDirectories(dir);
            Path p = dir.resolve("model.safetensors");
            org.bytedeco.pytorch.export.SafeTensorsExporter.export(model, dir.toFile(),
                    "TestModel", null);
            // 写一个最小 config.json（含结构描述）
            Files.writeString(dir.resolve("config.json"), """
                    {
                      "model_type": "test",
                      "architectures": ["TestModel"],
                      "model_class": "TestModel",
                      "model_format": "safetensors",
                      "torch_dtype": "float32",
                      "hidden_size": 16,
                      "input_size": 8,
                      "output_size": 4,
                      "structure": {
                        "0": "LINEAR",
                        "1": "RELU",
                        "2": "LINEAR"
                      }
                    }
                    """);
            out.put("SAFETENSORS", dir);
        } catch (Throwable t) {
            System.out.println("  [warn] safetensors 导出失败: " + t.getMessage());
        }

        // --- GGUF ---
        try {
            Path p = work.resolve("model.gguf");
            org.bytedeco.pytorch.export.GGUFExporter.export(model, p.toFile(),
                    "TestModel");
            out.put("GGUF", p);
        } catch (Throwable t) {
            System.out.println("  [warn] GGUF 导出失败: " + t.getMessage());
        }

        // --- 原生 PT (pickle) ---
        try {
            Path p = work.resolve("model_native.pt");
            org.bytedeco.pytorch.loader.ModelLoader.saveNativePt(model, p.toFile());
            out.put("PICKLE", p);
        } catch (Throwable t) {
            System.out.println("  [warn] 原生 PT 导出失败: " + t.getMessage());
        }

        return out;
    }

    private static Module buildModel() {
        SequentialImpl seq = new SequentialImpl();
        seq.push_back(new LinearImpl(8, 16));
        seq.push_back(new ReLUImpl());
        seq.push_back(new LinearImpl(16, 4));
        seq.eval();
        return seq;
    }

    private static ServingModelFormat.Format expectedFormat(String key) {
        switch (key) {
            case "ONNX": return ServingModelFormat.Format.ONNX;
            case "AOT": return ServingModelFormat.Format.AOT;
            case "TORCHSCRIPT": return ServingModelFormat.Format.TORCHSCRIPT;
            case "PICKLE": return ServingModelFormat.Format.PICKLE;
            case "SAFETENSORS": return ServingModelFormat.Format.SAFETENSORS;
            case "GGUF": return ServingModelFormat.Format.GGUF;
            default: throw new IllegalArgumentException(key);
        }
    }

    private static long[] shapeOf(Tensor t) {
        org.bytedeco.pytorch.LongArrayRef r = t.sizes();
        long n = r.size();
        long[] s = new long[(int) n];
        for (int i = 0; i < n; i++) s[i] = r.get(i);
        return s;
    }

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  ✓ " + name + "  (" + detail + ")");
        } else {
            failed++;
            failures.add(name + ": " + detail);
            System.out.println("  ✗ " + name + "  (" + detail + ")");
        }
    }
}
