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

import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;

import java.io.File;
import java.io.IOException;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 把模型导出成 GGUF 格式（llama.cpp 使用的权重容器）。
 *
 * <p>GGUF 里存的是「权重张量 + 元数据」，因此：
 * <ul>
 *   <li>eager {@link Module} —— 收集 {@code named_parameters(true)} + {@code named_buffers(true)}</li>
 *   <li>{@link JitModule} —— 收集 {@code named_parameters(true)} + {@code named_buffers(true)}</li>
 * </ul>
 *
 * <p>元数据至少包含 {@code general.architecture}，否则 llama.cpp 之类的
 * 读取器无法识别模型类型。
 *
 * <pre>
 * GGUFExporter.export(module, new File("model.gguf"), "llama");
 * </pre>
 */
public final class GGUFExporter {
    private GGUFExporter() { }

    /** 默认的架构名（GGUF 的 {@code general.architecture}）。 */
    public static final String DEFAULT_ARCHITECTURE = "llama";

    // ------------------------------------------------------------------
    // 导出
    // ------------------------------------------------------------------

    /** 导出 eager 模块为 GGUF。 */
    public static File export(Module module, File file, String architecture)
            throws IOException {
        Map<String, Tensor> weights = collectNamedParameters(module);
        Map<String, Tensor> buffers = collectNamedBuffers(module);
        return write(weights, buffers, file, architecture);
    }

    /** 导出 TorchScript 模块为 GGUF。 */
    public static File export(JitModule module, File file, String architecture)
            throws IOException {
        Map<String, Tensor> weights = collectNamedParameters(module);
        Map<String, Tensor> buffers = collectNamedBuffers(module);
        return write(weights, buffers, file, architecture);
    }

    /** 导出 eager 模块为 GGUF（默认架构名）。 */
    public static File export(Module module, File file) throws IOException {
        return export(module, file, DEFAULT_ARCHITECTURE);
    }

    /** 导出 TorchScript 模块为 GGUF（默认架构名）。 */
    public static File export(JitModule module, File file) throws IOException {
        return export(module, file, DEFAULT_ARCHITECTURE);
    }

    private static File write(Map<String, Tensor> weights, Map<String, Tensor> buffers,
                              File file, String architecture) throws IOException {
        // 注意：**不**因为「没有参数」就报错。
        //
        // 有些推荐模型本身是「无参数子模块」：例如 DeepFFM 的 FFM 交互项
        // (DeepFFMFieldFM)，它的全部输入都是上一层给的 embedding，
        // 自己不持有任何 Parameter / Buffer。这种模型同样必须能被导出、
        // 存盘、重新加载并推理 —— 它的「结构」本身就是完整定义。
        // 所以这里允许写出「零张量 + 完整元数据」的合法 GGUF。
        file.getParentFile().mkdirs();

        org.bytedeco.pytorch.data.gguf.GGUFWriter writer =
                new org.bytedeco.pytorch.data.gguf.GGUFWriter(file);
        writer.addMetadata("general.architecture", architecture);
        writer.addMetadata("general.name", file.getName());
        writer.addMetadata("general.type", "model");
        // ★ 文件类型必须是 u32 ★
        // llama.cpp 严格校验：写成 i32 会报
        //   key general.file_type has wrong type i32 but expected type u32
        // 0 = MOSTLY_F32（本导出器写出的是明文浮点权重）
        writer.addU32("general.file_type", 0L);
        // 标记这是零参数模型，方便读取端区分「导出坏了」和「本来就无参数」。
        writer.addU32("general.parameter_count", weights.size() + buffers.size());

        // ★ 长张量名映射 ★
        //
        // GGUF 规范限制张量名 ≤63 字节（ggml 的 GGML_MAX_NAME=64）。
        // 推荐模型的参数名经常超长，例如
        //   inner.seq_transformer.encoder.layers.0.self_attn.out_proj.weight
        // （64 字节），写出去会被 llama.cpp 截断导致加载失败。
        //
        // 这里把「原名 → 缩短名」的映射写进 metadata，
        // 回填时可以完整还原原始参数名，不影响数值一致性。
        Map<String, String> shortToOrig = new LinkedHashMap<>();
        for (String orig : weights.keySet()) {
            String s = org.bytedeco.pytorch.data.gguf.GGUFWriter.shortenTensorName(orig);
            if (!s.equals(orig)) shortToOrig.put(s, orig);
        }
        for (String orig : buffers.keySet()) {
            String s = org.bytedeco.pytorch.data.gguf.GGUFWriter.shortenTensorName(orig);
            if (!s.equals(orig)) shortToOrig.put(s, orig);
        }
        if (!shortToOrig.isEmpty()) {
            String[] map = new String[shortToOrig.size()];
            int i = 0;
            for (Map.Entry<String, String> e : shortToOrig.entrySet()) {
                map[i++] = e.getKey() + "\t" + e.getValue();
            }
            writer.addMetadata("general.tensor_name_map", map);
        }

        for (Map.Entry<String, Tensor> e : weights.entrySet()) {
            writer.addTensor(e.getKey(), e.getValue());
        }
        for (Map.Entry<String, Tensor> e : buffers.entrySet()) {
            writer.addTensor(e.getKey(), e.getValue());
        }
        writer.write();
        return file;
    }

    // ------------------------------------------------------------------
    // 参数收集
    // ------------------------------------------------------------------

    /** 收集 eager 模块的 {@code named_parameters(true)}。 */
    public static Map<String, Tensor> collectNamedParameters(Module module) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        if (module == null) return out;
        try {
            StringTensorDict dict = module.named_parameters(/*recurse=*/true);
            if (dict == null || dict.isNull()) return out;
            for (long i = 0; i < dict.size(); i++) {
                StringTensorDictItem item = dict.get(i);
                if (item == null || item.isNull()) continue;
                String key = item.key() != null ? item.key().getString() : null;
                Tensor val = item.value();
                if (key != null && val != null) out.put(key, val);
            }
        } catch (Throwable ignored) {
        }
        return out;
    }

    /** 收集 eager 模块的 {@code named_buffers(true)}。 */
    public static Map<String, Tensor> collectNamedBuffers(Module module) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        if (module == null) return out;
        try {
            StringTensorDict dict = module.named_buffers(/*recurse=*/true);
            if (dict == null || dict.isNull()) return out;
            for (long i = 0; i < dict.size(); i++) {
                StringTensorDictItem item = dict.get(i);
                if (item == null || item.isNull()) continue;
                String key = item.key() != null ? item.key().getString() : null;
                Tensor val = item.value();
                if (key != null && val != null) out.put(key, val);
            }
        } catch (Throwable ignored) {
        }
        return out;
    }

    /** 收集 TorchScript 模块的 {@code named_parameters(true)}。 */
    public static Map<String, Tensor> collectNamedParameters(JitModule module) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        if (module == null) return out;
        try {
            org.bytedeco.pytorch.jit.named_parameter_list list =
                    module.named_parameters(/*recurse=*/true);
            if (list == null || list.isNull()) return out;
            org.bytedeco.pytorch.jit.named_parameter_iterator it = list.begin();
            org.bytedeco.pytorch.jit.named_parameter_iterator end = list.end();
            while (it.notEquals(end)) {
                org.bytedeco.pytorch.jit.NamedTensor nt = it.access();
                if (nt != null && !nt.isNull()) {
                    String key = nt.name() != null ? nt.name().getString() : null;
                    Tensor val = nt.value();
                    if (key != null && val != null) out.put(key, val);
                }
                it.increment();
            }
        } catch (Throwable ignored) {
        }
        return out;
    }

    /** 收集 TorchScript 模块的 {@code named_buffers(true)}。 */
    public static Map<String, Tensor> collectNamedBuffers(JitModule module) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        if (module == null) return out;
        try {
            org.bytedeco.pytorch.jit.named_buffer_list list =
                    module.named_buffers(/*recurse=*/true);
            if (list == null || list.isNull()) return out;
            org.bytedeco.pytorch.jit.named_buffer_iterator it = list.begin();
            org.bytedeco.pytorch.jit.named_buffer_iterator end = list.end();
            while (it.notEquals(end)) {
                org.bytedeco.pytorch.jit.NamedTensor nt = it.access();
                if (nt != null && !nt.isNull()) {
                    String key = nt.name() != null ? nt.name().getString() : null;
                    Tensor val = nt.value();
                    if (key != null && val != null) out.put(key, val);
                }
                it.increment();
            }
        } catch (Throwable ignored) {
        }
        return out;
    }
}
