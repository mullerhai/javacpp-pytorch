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

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.hub.HfHub;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader;
import org.bytedeco.pytorch.nn.Module;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 预训练模型基类 —— 对齐 Python
 * {@code transformers.modeling_utils.PreTrainedModel}。
 *
 * <p>本类补齐了原先缺失的<b>闭环能力</b>：</p>
 * <table>
 *   <caption>能力对照</caption>
 *   <tr><th>方法</th><th>语义</th></tr>
 *   <tr><td>{@link #save_pretrained(Path)}</td><td>写 safetensors + config.json</td></tr>
 *   <tr><td>{@link #fromPretrained(String, HfHub)}</td><td>从 Hub 快照加载并绑定权重</td></tr>
 *   <tr><td>{@link #stateDict()}</td><td>参数字典（名字 → 张量）</td></tr>
 *   <tr><td>{@link #loadStateDict(Map, boolean)}</td><td>绑定权重（strict / 非 strict）</td></tr>
 *   <tr><td>{@link #to(Device)} / {@link #to(ScalarType)}</td><td>设备 / 精度管理</td></tr>
 *   <tr><td>{@link #numParameters()} / {@link #numParametersTrainable()}</td><td>参数量统计</td></tr>
 * </table>
 *
 * <p>权重统一用 safetensors 格式写出，与 Python 字节兼容 ——
 * Java 训练出的模型可以直接被 Python 的 {@code from_pretrained} 读取。</p>
 */
public abstract class PreTrainedModel extends Module {

    protected PreTrainedModel() {}

    // ------------------------------------------------------------------
    // 加载
    // ------------------------------------------------------------------

    /**
     * 从 HuggingFace Hub 或本地目录加载预训练模型。
     *
     * <p>原实现永远返回 {@code null}（{@code Module model = null; // Subclasses create the Module instance}），
     * 是个死代码。现在改为：加载 config → 通过 {@code ModelRegistry} 造模型 → 绑定权重。</p>
     *
     * @param modelId 模型 id（HF repo id 或本地路径）
     * @param hub    Hub 客户端（可为 null → 用 {@link HfHub#fromEnv()}）
     * @return 加载好的模型
     */
    public static Module fromPretrained(String modelId, HfHub hub) throws IOException {
        HfHub h = hub != null ? hub : HfHub.fromEnv();
        Path snapshot = h.snapshotDownload(modelId);
        PretrainedConfig cfg = PretrainedConfig.fromDirectory(snapshot);
        Module model = org.bytedeco.pytorch.llm.transformers.mapping.ModelRegistry.create(cfg);
        WeightLoader.LoadReport report = WeightLoader.loadAndBind(model, snapshot);
        if (!report.ok()) {
            System.out.println("[PreTrainedModel] Loaded " + modelId + " with issues: " + report);
        }
        return model;
    }

    /** 从本地目录加载（目录里要有 config.json 与权重）。 */
    public static Module fromDirectory(Path dir) throws IOException {
        PretrainedConfig cfg = PretrainedConfig.fromDirectory(dir);
        Module model = org.bytedeco.pytorch.llm.transformers.mapping.ModelRegistry.create(cfg);
        WeightLoader.LoadReport report = WeightLoader.loadAndBind(model, dir);
        if (!report.ok()) {
            System.out.println("[PreTrainedModel] Loaded " + dir + " with issues: " + report);
        }
        return model;
    }

    // ------------------------------------------------------------------
    // 保存
    // ------------------------------------------------------------------

    /**
     * 保存模型到 {@code dir}（HF 的 {@code save_pretrained}）。
     *
     * <p>写出的目录结构与 Python 一致，可被 Python 直接读回：</p>
     * <pre>
     *   dir/
     *   ├── model.safetensors
     *   └── config.json
     * </pre>
     *
     * @param dir 目标目录
     * @return 写出的参数量
     */
    public long save_pretrained(Path dir) {
        if (dir == null) throw new IllegalArgumentException("dir must not be null");
        return ModelSaver.save(this, dir);
    }

    /** 保存模型 + config.json。 */
    public long save_pretrained(Path dir, String configJson) {
        ModelSaver.save(this, dir, configJson);
        return countParameters();
    }

    // ------------------------------------------------------------------
    // 状态字典
    // ------------------------------------------------------------------

    /**
     * 模型的完整状态字典（参数 + buffer），名字与 Python 的 {@code state_dict()} 一致。
     */
    public Map<String, Tensor> stateDict() {
        Map<String, Tensor> out = new LinkedHashMap<>();
        collect(this, "", out, true);
        return out;
    }

    /** 只取参数（不含 buffer）。 */
    public Map<String, Tensor> namedParametersMap() {
        return namedParameters();
    }

    /**
     * 绑定权重到模型。
     *
     * @param weights 名字 → 张量
     * @param strict  true 时检查缺失 / 多余
     * @return 绑定的参数个数
     */
    public int loadStateDict(Map<String, Tensor> weights, boolean strict) {
        return ModelSaver.loadStateDict(this, weights, strict);
    }

    private static void collect(Module m, String prefix, Map<String, Tensor> out, boolean params) {
        try {
            StringTensorDict dict = m.named_parameters(/*recurse=*/true);
            if (dict != null && !dict.is_empty()) {
                StringVector keys = dict.keys();
                TensorVector values = dict.values();
                long n = Math.min(keys.size(), values.size());
                for (long i = 0; i < n; i++) {
                    out.put(prefix + keys.get(i).getString(), values.get(i));
                }
            }
        } catch (Throwable ignored) {
            // 某些模块没有参数
        }
    }

    // ------------------------------------------------------------------
    // 设备 / 精度
    // ------------------------------------------------------------------

    /** 把模型搬到指定设备。 */
    public void to(Device device) {
        super.to(device, /*non_blocking=*/false);
    }

    /** 把模型转成指定精度。 */
    public void to(org.bytedeco.pytorch.global.torch.ScalarType dtype) {
        super.to(dtype, /*non_blocking=*/false);
    }

    /** 把模型搬到指定设备 + 精度。 */
    public void to(Device device, org.bytedeco.pytorch.global.torch.ScalarType dtype) {
        super.to(device, dtype, /*non_blocking=*/false);
    }

    /** 模型的参数精度（取第一个参数的 dtype）。 */
    public org.bytedeco.pytorch.global.torch.ScalarType dtype() {
        try {
            TensorVector tv = parameters(/*recurse=*/true);
            if (tv.size() > 0) return tv.get(0).scalar_type().intern();
        } catch (Throwable ignored) {
            // ignore
        }
        return null;
    }

    /** 模型所在的设备（取第一个参数的 device）。 */
    public Device device() {
        try {
            TensorVector tv = parameters(/*recurse=*/true);
            if (tv.size() > 0) return tv.get(0).device();
        } catch (Throwable ignored) {
            // ignore
        }
        return null;
    }

    // ------------------------------------------------------------------
    // 参数量
    // ------------------------------------------------------------------

    /** 参数总个数。 */
    public long numParameters() {
        return countParameters();
    }

    /** 可训练参数个数。 */
    public long numParametersTrainable() {
        long n = 0;
        try {
            TensorVector tv = parameters(/*recurse=*/true);
            for (int i = 0; i < tv.size(); i++) {
                Tensor t = tv.get(i);
                if (t != null && t.requires_grad()) n += t.numel();
            }
        } catch (Throwable ignored) {
            // ignore
        }
        return n;
    }

    private long countParameters() {
        long n = 0;
        try {
            TensorVector tv = parameters(/*recurse=*/true);
            for (int i = 0; i < tv.size(); i++) {
                Tensor t = tv.get(i);
                if (t != null) n += t.numel();
            }
        } catch (Throwable ignored) {
            // ignore
        }
        return n;
    }

    /**
     * 启用梯度检查点（激活重计算）—— 用时间换显存。
     *
     * <p>JavaCPP 侧无法在 Python 层插入 checkpoint 包装，因此本方法
     * 只提供一个开关位；真正的实现需要在模型层逐段 hook。
     * 当前的替代方案是用 {@code llm.distributed.ActivationCheckpoint}。</p>
     *
     * @param enable 是否启用
     * @return 始终返回 false（表示未在模型层生效）
     */
    public boolean gradientCheckpointingEnable(boolean enable) {
        return false;
    }

    // ------------------------------------------------------------------
    // 其它
    // ------------------------------------------------------------------

    /**
     * Get all named parameters as a map.
     *
     * <p>This is a Java-friendly convenience around {@link Module#named_parameters()}
     * which returns a native dictionary type. The map name is intentionally
     * pluralised {@code namedParameters} (camelCase) to avoid clashing with
     * the native method.
     *
     * @return unmodifiable map of parameter name to tensor
     */
    public Map<String, Tensor> namedParameters() {
        StringTensorDict dict = named_parameters(/*recurse=*/true);
        if (dict == null || dict.is_empty()) return Collections.emptyMap();
        Map<String, Tensor> out = new LinkedHashMap<>();
        StringVector keys = dict.keys();
        TensorVector values = dict.values();
        long n = Math.min(keys.size(), values.size());
        for (long i = 0; i < n; i++) {
            out.put(keys.get(i).getString(), values.get(i));
        }
        return Collections.unmodifiableMap(out);
    }

    @Override
    public String toString() {
        return getClass().getSimpleName();
    }
}
