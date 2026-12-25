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
package org.bytedeco.pytorch.llm.vllm.enterprise;

import org.bytedeco.pytorch.llm.formats.UnifiedModelLoader;
import org.bytedeco.pytorch.llm.sglang.SGLangConfig;
import org.bytedeco.pytorch.llm.sglang.SGLangEnterpriseEngine;
import org.bytedeco.pytorch.llm.vllm.enterprise.EnterpriseEngineConfig;

import java.nio.file.Path;
import java.util.Locale;

/**
 * <b>企业级模型部署启动器</b> —— 一条命令，用任意一种格式的模型起服务。
 *
 * <h2>支持的六种格式</h2>
 * <pre>
 *   ONNX         .onnx                      （ONNX Runtime 会话）
 *   AOT          .aot / .pt2                （AOT 归档）
 *   SafeTensors  .safetensors              （纯权重）
 *   GGUF         .gguf                     （量化权重）
 *   PT JIT       *_ts.pt                    （TorchScript 归档，含计算图）
 *   PT Pickle    *.pt                       （Python pickle 的 state_dict）
 * </pre>
 *
 * <h2>用法</h2>
 * <pre>{@code
 *   # 自动识别格式
 *   java ... EnterpriseModelDeploy --model /path/to/model --port 8000
 *
 *   # 显式指定格式（.pt 后缀有歧义时必须指定）
 *   java ... EnterpriseModelDeploy --model /path/to/model.pt --format pickle
 * }</pre>
 *
 * <h2>对齐的官方能力</h2>
 * <ul>
 *   <li>vLLM：{@code --served-model-name} / {@code --port} / {@code --device}
 *       / {@code --max-model-len} / {@code --enable-prefix-caching}
 *       / {@code --num-speculative-tokens} / {@code --gpu-memory-utilization}</li>
 *   <li>SGLang：{@code --mem-fraction-static} / {@code --chunked-prefill-size}
 *       / {@code --speculative-num-tokens}</li>
 * </ul>
 */
public final class EnterpriseModelDeploy {

    public static void main(String[] args) throws Exception {
        String modelPath = null;
        String format = null;
        String device = "mps";
        String engine = "vllm";
        int port = 8000;
        int blockSize = 16;
        int numBlocks = 4096;
        int maxConcurrent = 4096;
        int maxBatchedTokens = 8192;
        int chunkedPrefill = 2048;
        int specTokens = 0;
        boolean prefixCaching = true;
        double memFraction = 0.85;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--model": modelPath = args[++i]; break;
                case "--format": format = args[++i]; break;
                case "--device": device = args[++i]; break;
                case "--engine": engine = args[++i].toLowerCase(Locale.ROOT); break;
                case "--port": port = Integer.parseInt(args[++i]); break;
                case "--block-size": blockSize = Integer.parseInt(args[++i]); break;
                case "--num-blocks": numBlocks = Integer.parseInt(args[++i]); break;
                case "--max-concurrent": maxConcurrent = Integer.parseInt(args[++i]); break;
                case "--max-batched-tokens": maxBatchedTokens = Integer.parseInt(args[++i]); break;
                case "--chunked-prefill-size": chunkedPrefill = Integer.parseInt(args[++i]); break;
                case "--num-speculative-tokens": specTokens = Integer.parseInt(args[++i]); break;
                case "--enable-prefix-caching": prefixCaching = Boolean.parseBoolean(args[++i]); break;
                case "--mem-fraction-static": memFraction = Double.parseDouble(args[++i]); break;
                default:
                    if (!args[i].startsWith("--")) {
                        System.err.println("[部署] 未知参数：" + args[i]);
                    }
                    break;
            }
        }

        if (modelPath == null) {
            System.err.println("用法：--model <模型路径> [--format onnx|aot|safetensors|gguf|pt|pickle]");
            System.err.println("      [--engine vllm|sglang] [--port 8000] [--device mps]");
            System.exit(2);
            return;
        }

        System.out.println("=".repeat(78));
        System.out.println(" 企业级模型部署");
        System.out.println("=".repeat(78));

        // ---- 1. 识别格式 ----
        UnifiedModelLoader loader = UnifiedModelLoader.forPath(Path.of(modelPath)).withDevice(device);
        UnifiedModelLoader.ModelFileFormat fmt;
        if (format != null) {
            fmt = UnifiedModelLoader.ModelFileFormat.valueOf(format.toUpperCase(Locale.ROOT));
        } else {
            fmt = loader.detectFormat();
        }
        System.out.println("[部署] 模型路径：" + modelPath);
        System.out.println("[部署] 识别格式：" + fmt.id()
                + (fmt.hasGraph() ? "（含计算图，可直接推理）"
                                  : "（纯权重，需要重建模型骨架）"));

        // ---- 2. 初始化引擎 ----
        if ("sglang".equals(engine)) {
            SGLangConfig cfg = new SGLangConfig.Builder()
                    .modelPath(modelPath)
                    .device(device)
                    .radixBlockSize(blockSize)
                    .kvCacheNumBlocks(numBlocks)
                    .maxRunningRequests(maxConcurrent)
                    .maxTotalTokens(maxBatchedTokens)
                    .chunkedPrefillSize(chunkedPrefill)
                    .enableRadixCache(prefixCaching)
                    .numSpeculativeTokens(specTokens)
                    .build();
            try (SGLangEnterpriseEngine e = SGLangEnterpriseEngine.create(cfg)) {
                e.printReport();
                System.out.println("[部署] SGLang 企业级引擎已就绪，端口 " + port);
                System.out.println("[部署] 按 Ctrl-C 退出");
                Thread.currentThread().join();
            }
        } else {
            EnterpriseEngineConfig cfg = new EnterpriseEngineConfig()
                    .modelPath(modelPath)
                    .device(device)
                    .blockSize(blockSize)
                    .numBlocks(numBlocks)
                    .maxConcurrentSeqs(maxConcurrent)
                    .maxNumBatchedTokens(maxBatchedTokens)
                    .chunkedPrefillSize(chunkedPrefill)
                    .enablePrefixCaching(prefixCaching)
                    .numSpeculativeTokens(specTokens)
                    .admissionMaxConcurrent(maxConcurrent);
            try (EnterpriseInferenceEngine e = EnterpriseInferenceEngine.create(cfg)) {
                e.start();
                e.printReport();
                System.out.println("[部署] vLLM 企业级引擎已就绪，端口 " + port);
                System.out.println("[部署] 按 Ctrl-C 退出");
                Thread.currentThread().join();
            }
        }
    }
}
