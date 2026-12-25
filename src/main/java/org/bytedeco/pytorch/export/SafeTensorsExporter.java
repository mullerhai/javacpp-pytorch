/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.export;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 把模型导出成 safetensors 权重文件 <b>并同时写出 config.json</b>。
 *
 * <p>和 HuggingFace 的 {@code save_pretrained} 语义一致：目录里放
 * {@code config.json} + {@code model.safetensors}。
 *
 * <p>反过来，本类也提供 {@link #load} 把 {@code config.json} +
 * {@code .safetensors} 读回 {@link Module}（权重注入已有结构的实例）。
 *
 * <pre>
 * SafeTensorsExporter.export(module, new File("out"), "my-model");
 * Module m = SafeTensorsExporter.load(new File("out"), config);
 * </pre>
 */
public final class SafeTensorsExporter {
    private SafeTensorsExporter() { }

    /** 默认权重文件名。 */
    public static final String DEFAULT_WEIGHTS_NAME = "model.safetensors";
    /** 配置文件名。 */
    public static final String CONFIG_NAME = "config.json";

    // ------------------------------------------------------------------
    // 导出
    // ------------------------------------------------------------------

    /**
     * 导出 eager 模块：写出 {@code <dir>/model.safetensors} 与 {@code <dir>/config.json}。
     *
     * @param module       模型
     * @param dir          输出目录
     * @param architecture 架构名，写进 config.json 的 {@code architectures} 字段
     * @param extraConfig  额外的 config.json 字段
     * @return 写出的 safetensors 文件
     */
    public static File export(Module module, File dir, String architecture,
                              Map<String, Object> extraConfig) throws IOException {
        Map<String, Tensor> weights = GGUFExporter.collectNamedParameters(module);
        Map<String, Tensor> buffers = GGUFExporter.collectNamedBuffers(module);
        return write(weights, buffers, dir, architecture, extraConfig);
    }

    /** 导出 eager 模块（默认架构名）。 */
    public static File export(Module module, File dir) throws IOException {
        return export(module, dir, "llama", null);
    }

    /** 导出 TorchScript 模块。 */
    public static File export(JitModule module, File dir, String architecture,
                              Map<String, Object> extraConfig) throws IOException {
        Map<String, Tensor> weights = GGUFExporter.collectNamedParameters(module);
        Map<String, Tensor> buffers = GGUFExporter.collectNamedBuffers(module);
        return write(weights, buffers, dir, architecture, extraConfig);
    }

    /** 导出 TorchScript 模块（默认架构名）。 */
    public static File export(JitModule module, File dir) throws IOException {
        return export(module, dir, "llama", null);
    }

    private static File write(Map<String, Tensor> weights, Map<String, Tensor> buffers,
                              File dir, String architecture,
                              Map<String, Object> extraConfig) throws IOException {
        if (weights.isEmpty() && buffers.isEmpty()) {
            throw new IOException("safetensors 导出：模块没有可导出的参数或 buffer");
        }
        dir.mkdirs();

        Map<String, Tensor> all = new LinkedHashMap<>(weights);
        all.putAll(buffers);

        File stFile = new File(dir, DEFAULT_WEIGHTS_NAME);
        // metadata 里放 format / 架构信息，方便纯 safetensors 读取器识别。
        Map<String, String> metadata = new LinkedHashMap<>();
        metadata.put("format", "pt");
        metadata.put("architecture", architecture);
        SafeTensors.save(all, stFile, metadata);

        // config.json —— 与权重文件配套，必须一起写出。
        Map<String, Object> config = new LinkedHashMap<>();
        if (extraConfig != null) config.putAll(extraConfig);
        config.put("architectures", new String[]{architecture});
        config.put("model_type", architecture);
        config.put("torch_dtype", inferDtype(all));
        config.put("num_parameters", countParameters(all));
        config.put("weight_map", weightMap(all));
        writeConfig(new File(dir, CONFIG_NAME), config);

        return stFile;
    }

    // ------------------------------------------------------------------
    // 加载
    // ------------------------------------------------------------------

    /**
     * 把 {@code config.json} + {@code .safetensors} 读回并注入 {@link Module}。
     *
     * @param module    目标模块（结构已定义好）
     * @param dir       包含 config.json 与 model.safetensors 的目录
     * @param strict    true 时参数名/形状不匹配会抛异常
     * @return 实际写入的参数个数
     */
    public static int load(Module module, File dir, boolean strict) throws IOException {
        File stFile = new File(dir, DEFAULT_WEIGHTS_NAME);
        if (!stFile.exists()) {
            throw new IOException("safetensors 加载：找不到 " + stFile);
        }
        Map<String, Tensor> weights = SafeTensors.loadAsTensors(stFile, /*zeroCopy=*/false);
        return SafeTensors.loadIntoModule(module, weights, strict);
    }

    /** 把 {@code config.json} + {@code .safetensors} 读回（宽松模式）。 */
    public static int load(Module module, File dir) throws IOException {
        return load(module, dir, false);
    }

    /**
     * 检查权重文件能否**完整**灌进目标 Module（不抛异常）。
     *
     * <p>★ 为什么必须显式校验 ★</p>
     *
     * <p>{@link #load(Module, File, boolean)} 在 {@code strict=false} 时，
     * 形状不匹配的参数会被<b>静默跳过</b> —— 不抛异常、不打日志。
     * 线上模块于是带着<b>随机初始化</b>的权重继续跑，
     * 召回结果全是噪声，而程序看起来一切正常。</p>
     *
     * <p>典型触发场景：训练用的特征切分与线上的不一致
     * （例如训练时用户塔 13 个字段 → {@code [256, 104]}，
     * 线上改成 12 个 → {@code [256, 96]}）。</p>
     *
     * @param module 目标模块（结构已定义好）
     * @param dir    权重目录
     * @return 校验报告
     */
    public static org.bytedeco.pytorch.data.safetensors.SafeTensors.LoadReport
            verifyLoadable(Module module, File dir) throws IOException {
        File stFile = new File(dir, DEFAULT_WEIGHTS_NAME);
        if (!stFile.exists()) {
            throw new IOException("safetensors 校验：找不到 " + stFile);
        }
        Map<String, Tensor> weights = SafeTensors.loadAsTensors(stFile, /*zeroCopy=*/false);
        return SafeTensors.verifyLoadable(module, weights);
    }

    /** 读取 {@code config.json}，返回键值对（值为 String / Number / Boolean / List）。 */
    public static Map<String, Object> readConfig(File dir) throws IOException {
        Path p = new File(dir, CONFIG_NAME).toPath();
        if (!Files.exists(p)) {
            throw new IOException("config.json 不存在: " + p);
        }
        String json = new String(Files.readAllBytes(p), StandardCharsets.UTF_8);
        return ConfigJson.parse(json);
    }

    // ------------------------------------------------------------------
    // helpers
    // ------------------------------------------------------------------

    private static void writeConfig(File file, Map<String, Object> config)
            throws IOException {
        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        int i = 0;
        for (Map.Entry<String, Object> e : config.entrySet()) {
            sb.append("  \"").append(escape(e.getKey())).append("\": ");
            sb.append(toJson(e.getValue()));
            if (++i < config.size()) sb.append(',');
            sb.append('\n');
        }
        sb.append("}\n");
        Files.write(file.toPath(), sb.toString().getBytes(StandardCharsets.UTF_8));
    }

    private static String toJson(Object v) {
        if (v == null) return "null";
        if (v instanceof String) return "\"" + escape((String) v) + "\"";
        if (v instanceof Boolean || v instanceof Number) return v.toString();
        if (v instanceof Object[]) {
            StringBuilder sb = new StringBuilder("[");
            Object[] arr = (Object[]) v;
            for (int i = 0; i < arr.length; i++) {
                if (i > 0) sb.append(", ");
                sb.append(toJson(arr[i]));
            }
            return sb.append("]").toString();
        }
        if (v instanceof Iterable) {
            StringBuilder sb = new StringBuilder("[");
            boolean first = true;
            for (Object o : (Iterable<?>) v) {
                if (!first) sb.append(", ");
                first = false;
                sb.append(toJson(o));
            }
            return sb.append("]").toString();
        }
        if (v instanceof Map) {
            StringBuilder sb = new StringBuilder("{\n");
            @SuppressWarnings("unchecked")
            Map<String, Object> m = (Map<String, Object>) v;
            int i = 0;
            for (Map.Entry<String, Object> e : m.entrySet()) {
                sb.append("    \"").append(escape(e.getKey())).append("\": ");
                sb.append(toJson(e.getValue()));
                if (++i < m.size()) sb.append(',');
                sb.append('\n');
            }
            return sb.append("  }").toString();
        }
        return "\"" + escape(String.valueOf(v)) + "\"";
    }

    private static String escape(String s) {
        StringBuilder sb = new StringBuilder();
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) sb.append(String.format("\\u%04x", (int) c));
                    else sb.append(c);
            }
        }
        return sb.toString();
    }

    private static String inferDtype(Map<String, Tensor> tensors) {
        for (Tensor t : tensors.values()) {
            if (t == null || t.isNull()) continue;
            return t.scalar_type().toString().replace("ScalarType.", "").toLowerCase();
        }
        return "float32";
    }

    private static long countParameters(Map<String, Tensor> tensors) {
        long n = 0;
        for (Tensor t : tensors.values()) {
            if (t != null && !t.isNull()) n += t.numel();
        }
        return n;
    }

    private static Map<String, String> weightMap(Map<String, Tensor> tensors) {
        Map<String, String> m = new LinkedHashMap<>();
        for (String k : tensors.keySet()) m.put(k, DEFAULT_WEIGHTS_NAME);
        return m;
    }
}
