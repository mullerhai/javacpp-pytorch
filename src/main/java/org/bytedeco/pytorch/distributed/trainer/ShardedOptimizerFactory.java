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
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
    20| * limitations under the License.
 */
package org.bytedeco.pytorch.distributed.trainer;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.distributed.ShardLayout;
import org.bytedeco.pytorch.distributed.TrainerOps;
import org.bytedeco.pytorch.distributed.config.MixedPrecisionConfig;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.util.List;

/**
 * <b>分片优化器状态构建器（工厂）</b> —— 把 {@link ShardLayout} 与
 * {@link ProcessGroupWrapper} 绑定成可用的分片优化器。
 *
 * <p>之所以单独抽出来，是因为「用哪种优化器」是<b>训练配置</b>，
 * 而 {@link ZeroRedundancyOptimizerTrainer} 需要在<b>不知道</b>具体优化器
 * 类型的前提下执行分片更新 —— 二者通过接口解耦。</p>
 */
public final class ShardedOptimizerFactory {

    private ShardedOptimizerFactory() {}

    /** AdamW（ZeRO-1 主力），lr=1e-3，weightDecay=0.01。 */
    public static ShardedOptimizer adamW(ShardLayout layout, ProcessGroupWrapper pg) {
        return ShardedOptimizer.AdamW.create(layout, pg, 1e-3);
    }

    /** AdamW，完整超参。 */
    public static ShardedOptimizer adamW(ShardLayout layout, ProcessGroupWrapper pg,
                                         double lr, double beta1, double beta2,
                                         double eps, double weightDecay) {
        return ShardedOptimizer.AdamW.create(layout, pg, lr, beta1, beta2, eps,
                weightDecay, false, ScalarType.Float);
    }

    /** SGD（可选动量）。 */
    public static ShardedOptimizer sgd(ShardLayout layout, ProcessGroupWrapper pg,
                                       double lr, double momentum, double weightDecay) {
        return ShardedOptimizer.SGD.create(layout, pg, lr, momentum, weightDecay, false);
    }

    /**
     * 按名字创建（配置驱动的场景，如 JSON/YAML 训练配置）。
     *
     * @param name {@code "adamw"} / {@code "adam"} / {@code "sgd"}（大小写不敏感）
     */
    public static ShardedOptimizer create(String name, ShardLayout layout,
                                          ProcessGroupWrapper pg,
                                          MixedPrecisionConfig mp) {
        String n = name == null ? "adamw" : name.trim().toLowerCase();
        switch (n) {
            case "sgd":
                return sgd(layout, pg, 1e-3, 0.9, 0.0);
            case "adam":
            case "adamw":
            default:
                return adamW(layout, pg);
        }
    }

    /** 本 rank 的分片优化器状态字节数（用于显存预算报告）。 */
    public static long stateBytes(ShardedOptimizer opt) {
        return opt == null ? 0 : opt.stateBytes();
    }

    /** 便捷：直接从参数列表构建布局再创建 AdamW。 */
    public static ShardedOptimizer adamW(List<org.bytedeco.pytorch.Tensor> params,
                                         ProcessGroupWrapper pg) {
        return adamW(ShardLayout.of(params), pg);
    }
}
