/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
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
package org.bytedeco.pytorch.distributed.trainer;

import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/**
 * 模块 state_dict 的命名参数收集 / 恢复工具。
 *
 * <p>为所有分布式训练器（{@link EnterpriseDDP}、FSDP、ZeRO、Pipeline 等）
 * 提供统一的「按名字保存 / 恢复参数」能力，使检查点可以跨 trainer 通用。</p>
 *
 * <p>对应 Python 的：</p>
 * <pre>{@code
 * state = model.state_dict()      # OrderedDict[str, Tensor]
 * model.load_state_dict(state)
 * }</pre>
 */
public final class ModelStateAdapter {
    private ModelStateAdapter() { }

    /**
     * 收集模块的命名参数（{@code named_parameters(recurse=true)}）。
     *
     * @return 名字 → 参数张量（张量为 live 引用，不做拷贝）
     */
    public static Map<String, Tensor> namedParameters(Module module) {
        Objects.requireNonNull(module, "module");
        Map<String, Tensor> out = new LinkedHashMap<>();
        try {
            StringTensorDict dict = module.named_parameters(/*recurse=*/ true);
            if (dict == null || dict.isNull()) return out;
            for (long i = 0; i < dict.size(); i++) {
                StringTensorDictItem item = dict.get(i);
                if (item == null || item.isNull()) continue;
                String key = item.key() != null ? item.key().getString() : null;
                Tensor val = item.value();
                if (key != null && val != null && !val.isNull()) {
                    out.put(key, val);
                }
            }
        } catch (Throwable ignored) {
            // named_parameters 不可用时返回空表，调用方自行回落
        }
        return out;
    }

    /**
     * 收集模块的命名 buffer（{@code named_buffers(recurse=true)}）。
     */
    public static Map<String, Tensor> namedBuffers(Module module) {
        Objects.requireNonNull(module, "module");
        Map<String, Tensor> out = new LinkedHashMap<>();
        try {
            StringTensorDict dict = module.named_buffers(/*recurse=*/ true);
            if (dict == null || dict.isNull()) return out;
            for (long i = 0; i < dict.size(); i++) {
                StringTensorDictItem item = dict.get(i);
                if (item == null || item.isNull()) continue;
                String key = item.key() != null ? item.key().getString() : null;
                Tensor val = item.value();
                if (key != null && val != null && !val.isNull()) {
                    out.put(key, val);
                }
            }
        } catch (Throwable ignored) {
        }
        return out;
    }

    /**
     * 把命名参数写回模块（按名字匹配）。
     *
     * @param module 目标模块
     * @param params 名字 → 参数张量
     * @return 实际恢复的参数个数
     */
    public static int loadNamedParameters(Module module, Map<String, Tensor> params) {
        if (module == null || params == null || params.isEmpty()) return 0;
        Map<String, Tensor> live = namedParameters(module);
        if (live.isEmpty()) return 0;
        int n = 0;
        for (Map.Entry<String, Tensor> e : params.entrySet()) {
            Tensor dst = live.get(e.getKey());
            Tensor src = e.getValue();
            if (dst == null || src == null || src.isNull()) continue;
            try {
                long[] a = dst.sizes().vec().get();
                long[] b = src.sizes().vec().get();
                if (a.length != b.length) continue;
                boolean same = true;
                for (int i = 0; i < a.length; i++) {
                    if (a[i] != b[i]) { same = false; break; }
                }
                if (!same) continue;
                dst.copy_(src);
                n++;
            } catch (Throwable ignored) {
                // 形状/设备不匹配时跳过，不中断整体恢复
            }
        }
        return n;
    }

    /**
     * 收集命名参数并深拷贝（用于生成不受后续训练影响的快照）。
     */
    public static Map<String, Tensor> snapshotParameters(Module module) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : namedParameters(module).entrySet()) {
            try {
                out.put(e.getKey(), e.getValue().clone().detach());
            } catch (Throwable ignored) {
            }
        }
        return out;
    }
}
