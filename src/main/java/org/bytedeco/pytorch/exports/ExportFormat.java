/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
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
package org.bytedeco.pytorch.exports;

import org.bytedeco.pytorch.data.pt.PT;

import java.io.File;

/**
 * 模型导出格式枚举。
 *
 * <p>覆盖本项目支持的全部模型文件格式：</p>
 * <ul>
 *   <li>{@link #NATIVE_PT} —— Python 原生 pickle {@code .pt}
 *       （{@code torch.save(state_dict)} / {@code torch.save(model)}，
 *        <b>不是</b> TorchScript 静态格式）</li>
 *   <li>{@link #JIT_PT} —— TorchScript 归档 {@code .pt}
 *       （{@code torch.jit.save}，Python 侧用 {@code torch.jit.load} 读取）</li>
 *   <li>{@link #AOT} —— AOT / Ahead-Of-Time 归档 {@code .ptm} / {@code .pt}</li>
 *   <li>{@link #ONNX} —— ONNX ModelProto {@code .onnx}</li>
 *   <li>{@link #SAFE_TENSORS} —— safetensors 权重文件 + {@code config.json}</li>
 *   <li>{@link #GGUF} —— GGUF {@code .gguf}</li>
 *   <li>{@link #PICKLE} —— 裸 Python pickle（无张量存储）</li>
 * </ul>
 */
public enum ExportFormat {

    /** Python 原生 pickle {@code .pt}（state_dict 或完整 nn.Module 树）。 */
    NATIVE_PT("pt", "native_pt"),

    /** TorchScript 归档 {@code .pt}（{@code torch.jit.save}）。 */
    JIT_PT("pt", "jit_pt"),

    /** AOT 归档 {@code .ptm} / {@code .pt}。 */
    AOT("ptm", "aot"),

    /** ONNX {@code .onnx}。 */
    ONNX("onnx", "onnx"),

    /** safetensors + config.json。 */
    SAFE_TENSORS("safetensors", "safetensors"),

    /** GGUF {@code .gguf}。 */
    GGUF("gguf", "gguf"),

    /** 裸 Python pickle。 */
    PICKLE("pkl", "pickle");

    private final String extension;
    private final String key;

    ExportFormat(String extension, String key) {
        this.extension = extension;
        this.key = key;
    }

    /** 默认文件后缀（不含点）。 */
    public String extension() {
        return extension;
    }

    /** 稳定的字符串标识（用于配置、命令行参数等）。 */
    public String key() {
        return key;
    }

    /**
     * 按名称解析格式，支持 {@code "onnx"} / {@code "native_pt"} / {@code "pt"} 等。
     *
     * @param name 格式名，可为 {@link #key()}、枚举名或常见别名
     * @return 对应格式
     * @throws IllegalArgumentException 名字无法识别
     */
    public static ExportFormat parse(String name) {
        if (name == null) throw new IllegalArgumentException("格式名不能为 null");
        String n = name.trim().toLowerCase().replace('-', '_');
        switch (n) {
            case "onnx":            return ONNX;
            case "aot": case "ptm": return AOT;
            case "native_pt": case "nativept": case "pickle_pt": case "state_dict":
                return NATIVE_PT;
            case "jit_pt": case "jitpt": case "torchscript": case "ts":
                return JIT_PT;
            case "safetensors": case "safe_tensors": case "st":
                return SAFE_TENSORS;
            case "gguf":            return GGUF;
            case "pickle": case "pkl":
                return PICKLE;
            case "pt":
                // ".pt" 有歧义：默认按 Python 原生 pickle 处理
                return NATIVE_PT;
            default:
                throw new IllegalArgumentException("无法识别的导出格式: " + name);
        }
    }

    /** 按文件后缀猜测格式（{@code .pt} 视为 Python 原生 pickle）。 */
    public static ExportFormat fromExtension(File file) {
        String name = file.getName().toLowerCase();
        int i = name.lastIndexOf('.');
        if (i < 0) throw new IllegalArgumentException("无法从文件名判断格式: " + file);
        return parse(name.substring(i + 1));
    }

    /** 该格式对应的 Python 侧加载方式说明。 */
    public String pythonHint() {
        switch (this) {
            case NATIVE_PT:
                return "torch.load(path, weights_only=True)  # state_dict\n"
                     + "torch.load(path, weights_only=False, safe_globals=[...])  # 完整模型";
            case JIT_PT:
                return "torch.jit.load(path)";
            case AOT:
                return "torch.jit.load(path)  # 或 torch._export.aot_load(path)";
            case ONNX:
                return "onnx.load(path) / onnxruntime.InferenceSession(path)";
            case SAFE_TENSORS:
                return "safetensors.torch.load_file(path)  # 需配套 config.json";
            case GGUF:
                return "gguf.GGUFReader(path) / llama.cpp";
            case PICKLE:
                return "pickle.load(open(path, 'rb'))";
            default:
                return "";
        }
    }
}
