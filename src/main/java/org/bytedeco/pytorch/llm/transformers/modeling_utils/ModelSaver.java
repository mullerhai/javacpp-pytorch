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
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
    20| * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.modeling_utils;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.nn.Module;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 模型落盘工具 —— 实现 HF 的 {@code save_pretrained} 语义。
 *
 * <p>写出的目录结构与 Python 完全一致，可以被 Python 的
 * {@code from_pretrained} 直接读回：</p>
 * <pre>
 *   out/
 *   ├── model.safetensors     # 权重
 *   ├── config.json           # 配置
 *   └── tokenizer/            # 可选：tokenizer.json 等
 * </pre>
 *
 * <p>权重统一用 {@link SafeTensors#saveModule} 写出 —— 它是 safetensors
 * 格式的 Java 实现，与 Python 的 {@code safetensors.torch.save_file} 字节兼容
 * （header 布局一致），因此 Java 训练出来的模型可以直接给 Python 用，
 * 反之亦然。这对「Java 侧预训练 / Python 侧微调」的混合工作流至关重要。</p>
 */
public final class ModelSaver {

    private ModelSaver() {}

    /**
     * 保存模型到 {@code dir}。
     *
     * @param model 模型
     * @param dir  目标目录（不存在则创建）
     * @return 写出的参数量
     */
    public static long save(Module model, Path dir) {
        if (model == null) throw new IllegalArgumentException("model must not be null");
        try {
            Files.createDirectories(dir);
        } catch (IOException e) {
            throw new IllegalStateException("Cannot create output dir: " + dir, e);
        }
        Path weights = dir.resolve("model.safetensors");
        try {
            int n = SafeTensors.saveModule(model, weights.toFile());
            return n;
        } catch (IOException e) {
            throw new IllegalStateException("Cannot write model.safetensors to " + weights, e);
        }
    }

    /**
     * 保存模型 + 配置文件。
     *
     * @param model  模型
     * @param dir   目标目录
     * @param configJson {@code config.json} 的内容（可为 null）
     */
    public static void save(Module model, Path dir, String configJson) {
        save(model, dir);
        if (configJson != null && !configJson.isBlank()) {
            try {
                Files.writeString(dir.resolve("config.json"), configJson);
            } catch (IOException e) {
                throw new IllegalStateException("Cannot write config.json", e);
            }
        }
    }

    /**
     * 把模型的参数收集成「名字 → 张量」映射。
     *
     * <p>名字来自 {@code named_parameters()} 的全限定路径
     * （如 {@code model.layers.0.self_attn.q_proj.weight}）——
     * 与 Python 的 {@code state_dict()} 键名一致。</p>
     */
    public static Map<String, Tensor> stateDict(Module model) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        org.bytedeco.pytorch.StringTensorDict dict = model.named_parameters(/*recurse=*/true);
        if (dict == null || dict.is_empty()) return out;
        org.bytedeco.pytorch.StringVector keys = dict.keys();
        TensorVector values = dict.values();
        long n = Math.min(keys.size(), values.size());
        for (long i = 0; i < n; i++) {
            out.put(keys.get(i).getString(), values.get(i));
        }
        return out;
    }

    /**
     * 把「名字 → 张量」写进模型（strict 模式会检查缺失 / 多余）。
     *
     * @return 实际绑定的参数个数
     */
    public static int loadStateDict(Module model, Map<String, Tensor> weights, boolean strict) {
        if (weights == null || weights.isEmpty()) return 0;
        return SafeTensors.loadIntoModule(model, weights, strict);
    }
}
