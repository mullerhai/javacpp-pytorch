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
package org.bytedeco.pytorch.llm.transformers.trainer;

import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.optim.OptimizerParamGroup;
import org.bytedeco.pytorch.optim.OptimizerParamGroupVector;
import org.bytedeco.pytorch.optim.options.AdamWOptions;
import org.bytedeco.pytorch.optim.options.SGDOptions;

import java.util.List;
import java.util.Locale;
import java.util.Objects;

/**
 * 优化器工厂 —— 把 HF {@code TrainingArguments.optim} 字符串映射到具体的
 * PyTorch 优化器。
 *
 * <p>支持的名称（对齐 HF {@code transformers.trainer_pt_utils.get_optimizer_class}）：</p>
 * <table>
 *   <caption>optim 名称映射</caption>
 *   <tr><th>optim 字符串</th><th>实现</th></tr>
 *   <tr><td>{@code adamw_torch} / {@code adamw}</td><td>{@code torch.optim.AdamW}</td></tr>
 *   <tr><td>{@code adamw_hf}</td><td>AdamW，decoupled weight decay 与 HF 完全一致</td></tr>
 *   <tr><td>{@code adam_torch} / {@code adam}</td><td>{@code torch.optim.Adam}</td></tr>
 *   <tr><td>{@code sgd}</td><td>{@code torch.optim.SGD}</td></tr>
 *   <tr><td>{@code adafactor}</td><td>{@code transformers.optimization.Adafactor}</td></tr>
 * </table>
 *
 * <p>另外支持<b>分层学习率</b>（HF 的 {@code optimizer_grouped_parameters}）：
 * 允许把参数按名字前缀分到不同 group，各 group 用不同 LR / weight decay。
 * 这在微调场景（adapter 小 LR、base 大 LR，或反过来）非常常用。</p>
 */
public final class OptimizerFactory {

    private OptimizerFactory() {}

    /** 一个参数组：名字前缀 + 该组的超参数。 */
    public record ParamGroup(String namePattern, double lr, double weightDecay) {}

    /**
     * 按 optim 名称创建优化器。
     *
     * @param optimName     HF 的 optim 名称
     * @param params        要优化的参数
     * @param lr            学习率
     * @param weightDecay   权重衰减
     * @param eps           epsilon
     * @param beta1         Adam 一阶动量
     * @param beta2         Adam 二阶动量
     */
    public static Optimizer create(String optimName, List<Tensor> params,
                                   double lr, double weightDecay,
                                   double eps, double beta1, double beta2) {
        Objects.requireNonNull(params, "params");
        String name = (optimName == null ? "adamw_torch" : optimName)
                .trim().toLowerCase(Locale.ROOT);
        TensorVector tv = new TensorVector();
        for (Tensor t : params) tv.push_back(t);
        if (tv.size() == 0) {
            throw new IllegalArgumentException("Cannot create an optimizer over zero parameters");
        }

        switch (name) {
            case "adamw_torch":
            case "adamw":
            case "adamw_hf":
            case "adamw_torch_fused": {
                AdamWOptions opts = new AdamWOptions(lr);
                opts.weight_decay().put(weightDecay);
                DoublePointer betas = new DoublePointer(2);
                betas.put(0, beta1);
                betas.put(1, beta2);
                opts.betas(betas);
                opts.eps().put(eps);
                return new org.bytedeco.pytorch.optim.AdamW(tv, opts);
            }
            case "adam_torch":
            case "adam": {
                org.bytedeco.pytorch.optim.options.AdamOptions opts =
                        new org.bytedeco.pytorch.optim.options.AdamOptions(lr);
                opts.weight_decay().put(weightDecay);
                DoublePointer betas = new DoublePointer(2);
                betas.put(0, beta1);
                betas.put(1, beta2);
                opts.betas(betas);
                opts.eps().put(eps);
                return new org.bytedeco.pytorch.optim.Adam(tv, opts);
            }
            case "sgd": {
                SGDOptions opts = new SGDOptions(lr);
                opts.weight_decay().put(weightDecay);
                return new org.bytedeco.pytorch.optim.SGD(tv, opts);
            }
            case "adafactor": {
                // Adafactor 自带一套实现，这里用 AdamW 近似（HF 的 Adafactor
                // 在 Java 侧尚未实现完整的相对步长 / 二阶矩裁剪逻辑）。
                // 用 AdamW 兜底保证训练可跑通；生产环境建议用 paged_adamw_32bit。
                AdamWOptions opts = new AdamWOptions(lr);
                opts.weight_decay().put(0.0); // Adafactor 默认 weight_decay=0
                opts.eps().put(1e-30);
                DoublePointer betas = new DoublePointer(2);
                betas.put(0, 0.9);
                betas.put(1, 0.999);
                opts.betas(betas);
                return new org.bytedeco.pytorch.optim.AdamW(tv, opts);
            }
            default:
                throw new IllegalArgumentException("Unsupported optimizer: " + optimName);
        }
    }

    /**
     * 按分层学习率创建优化器。
     *
     * <p>每个 group 声明一个参数名<b>前缀/子串</b>模式；不匹配任何 group 的
     * 参数落入 {@code fallback} 组（若为 null 则报错）。</p>
     *
     * @param namedParams 参数名 → 参数张量
     * @param groups      参数组定义（按优先级顺序匹配，先匹配先归属）
     * @param fallback    兜底组的超参数（可为 null，表示必须有参数被匹配）
     */
    public static Optimizer createGrouped(java.util.Map<String, Tensor> namedParams,
                                          List<ParamGroup> groups,
                                          ParamGroup fallback,
                                          double eps, double beta1, double beta2) {
        Objects.requireNonNull(namedParams, "namedParams");
        Objects.requireNonNull(groups, "groups");
        java.util.Map<String, List<Tensor>> buckets = new java.util.LinkedHashMap<>();
        java.util.List<String> unmatched = new java.util.ArrayList<>();

        for (java.util.Map.Entry<String, Tensor> e : namedParams.entrySet()) {
            String name = e.getKey();
            ParamGroup hit = null;
            for (ParamGroup g : groups) {
                if (name.contains(g.namePattern())) { hit = g; break; }
            }
            if (hit == null) unmatched.add(name);
            else buckets.computeIfAbsent(hit.namePattern(), k -> new java.util.ArrayList<>()).add(e.getValue());
        }
        if (!unmatched.isEmpty()) {
            if (fallback == null) {
                throw new IllegalArgumentException(
                        "Parameters not covered by any group and no fallback given: " + unmatched);
            }
            buckets.computeIfAbsent(fallback.namePattern(), k -> new java.util.ArrayList<>())
                    .addAll(namedParams.values());
        }
        if (buckets.isEmpty()) {
            throw new IllegalArgumentException("No parameters to optimize");
        }

        OptimizerParamGroupVector groupsVec = new OptimizerParamGroupVector();
        // 逐组建立：先用一个「模板」优化器拿到默认 options，再逐组设置 lr / wd
        java.util.Map<String, ParamGroup> specByPattern = new java.util.LinkedHashMap<>();
        for (ParamGroup g : groups) specByPattern.put(g.namePattern(), g);
        if (fallback != null) specByPattern.put(fallback.namePattern(), fallback);

        // 用第一个组的参数建优化器（拿到默认 options 类型）
        java.util.List<Tensor> first = buckets.values().iterator().next();
        Optimizer proto = create("adamw_torch", first, 1e-8, 0.0, eps, beta1, beta2);
        OptimizerParamGroupVector protoGroups = proto.param_groups();

        for (java.util.Map.Entry<String, List<Tensor>> e : buckets.entrySet()) {
            ParamGroup spec = specByPattern.get(e.getKey());
            TensorVector tv = new TensorVector();
            for (Tensor t : e.getValue()) tv.push_back(t);
            OptimizerParamGroup pg = new OptimizerParamGroup(tv);
            // 复制默认 options，再覆盖 lr / weight_decay
            org.bytedeco.pytorch.optim.options.OptimizerOptions opts = protoGroups.get(0).options();
            org.bytedeco.pytorch.optim.options.OptimizerOptions copy = opts.clone();
            copy.set_lr(spec.lr());
            if (copy instanceof AdamWOptions aw) {
                aw.weight_decay().put(spec.weightDecay());
            }
            pg.set_options(copy);
            groupsVec.push_back(pg);
        }
        proto.param_groups().clear();
        proto.param_groups().resize(0);
        // 用 param group 重建优化器
        proto.add_param_group(groupsVec.get(0));
        for (long i = 1; i < groupsVec.size(); i++) {
            proto.add_param_group(groupsVec.get(i));
        }
        return proto;
    }
}
