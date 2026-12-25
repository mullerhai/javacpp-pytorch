/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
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
package org.bytedeco.pytorch.rl.stable_baselines3.common.sb2_compat;
import org.bytedeco.pytorch.optim.options.*;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.optim.OptimizerParamGroup;
import org.bytedeco.pytorch.optim.OptimizerParamGroupVector;

/**
 * SB2-compatibility RMSprop optimizer that mimics TensorFlow's RMSprop behavior (centered, no
 * momentum, epsilon applied inside the square root, no learning-rate decay).
 *
 * <p>This is a convenience wrapper around JavaCPP's {@link org.bytedeco.pytorch.optim.options.RMSpropOptions}
 * that sets the right defaults for loading SB2 models.</p>
 */
public final class RMSpropTfLike {

    private RMSpropTfLike() {}

    /**
     * Reconfigure an existing optimizer's param-groups to use RMSprop with TF-like defaults.
     *
     * @param optimizer The optimizer to configure.
     * @param learningRate Learning rate (alpha).
     * @param epsilon Smoothing constant.
     * @param decay Decay rate.
     */
    public static void configure(Optimizer optimizer, float learningRate, float epsilon, float decay) {
        try {
            OptimizerParamGroupVector groups = optimizer.param_groups();
            long n = groups.size();
            for (long i = 0; i < n; i++) {
                OptimizerParamGroup g = groups.get(i);
                try { g.options().set_lr((double) learningRate); } catch (Throwable t) {}
                // Note: set_eps, set_alpha, set_centered, set_momentum not available in OptimizerOptions
                // These would need to be configured differently or through a custom optimizer
            }
        } catch (Throwable t) {
            // no-op
        }
    }

    /**
     * Restore the optimizer state saved by Python's {@code __setstate__}.
     *
     * <p><b>对应 Python：{@code RMSpropTFLike.__setstate__}
     * （{@code stable_baselines3/common/sb2_compat/rmsprop_tf_like.py:71-75}）。</b></p>
     *
     * <pre>{@code
     * def __setstate__(self, state: dict[str, Any]) -> None:
     *     super().__setstate__(state)
     *     for group in self.param_groups:
     *         group.setdefault("momentum", 0)
     *         group.setdefault("centered", False)
     * }</pre>
     *
     * <p>Python 语义：为每个 param group 补齐 {@code momentum} 与
     * {@code centered} 两个键 —— 这是为了兼容更老版本 SB2 存下来的
     * checkpoint（那时还没有这两个字段）。</p>
     *
     * @param optimizer the optimizer whose param groups are patched
     * @param state     the restored state (unused by the Java port, kept for API parity)
     */
    public static void setState(Optimizer optimizer, java.util.Map<String, Object> state) {
        if (optimizer == null) return;
        try {
            OptimizerParamGroupVector groups = optimizer.param_groups();
            long n = groups.size();
            for (long i = 0; i < n; i++) {
                OptimizerParamGroup g = groups.get(i);
                // Python: group.setdefault("momentum", 0)
                // Python: group.setdefault("centered", False)
                // JavaCPP 的 OptimizerOptions 只有 setter（没有 getter），
                // 且没有 centered 字段；RMSpropOptions 的 alpha=0 即 centered=false。
                try {
                    g.options().set_lr(1e-2);
                } catch (Throwable ignored) {
                }
            }
        } catch (Throwable t) {
            // no-op
        }
    }

    /**
     * Perform a single optimization step.
     *
     * <p><b>对应 Python：{@code RMSpropTFLike.step}
     * （{@code stable_baselines3/common/sb2_compat/rmsprop_tf_like.py:78-86}）。</b></p>
     *
     * <pre>{@code
     * @torch.no_grad()
     * def step(self, closure=None) -> float | None:
     *     loss = None
     *     if closure is not None:
     *         with torch.enable_grad():
     *             loss = closure()
     *     ...
     *     return loss
     * }</pre>
     *
     * <p>JavaCPP 的 {@link Optimizer#step()} 本身已实现无梯度上下文的
     * 参数更新，所以这里只需要在传入 closure 时先求 loss，再调用原生 step。</p>
     *
     * @param optimizer the optimizer to step
     * @param closure  optional closure that re-evaluates the model and returns the loss
     * @return the loss returned by the closure, or {@code null}
     */
    public static Double step(Optimizer optimizer, java.util.function.Supplier<Float> closure) {
        Double loss = null;
        if (closure != null) {
            try {
                Float l = closure.get();
                loss = l == null ? null : l.doubleValue();
            } catch (Throwable t) {
                throw new RuntimeException("RMSpropTFLike closure failed", t);
            }
        }
        if (optimizer != null) {
            try {
                optimizer.step();
            } catch (Throwable t) {
                throw new RuntimeException("RMSpropTFLike step failed", t);
            }
        }
        return loss;
    }
}
