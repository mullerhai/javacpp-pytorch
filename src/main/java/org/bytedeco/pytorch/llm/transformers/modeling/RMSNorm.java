/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;

import static org.bytedeco.pytorch.global.torch.ones;
import static org.bytedeco.pytorch.global.torch.pow;
import static org.bytedeco.pytorch.global.torch.rsqrt;
import static org.bytedeco.pytorch.global.torch.rms_norm;

/**
 * RMSNorm as used by Llama / Qwen2 / Mistral.
 *
 * <pre>
 *   weight * x / sqrt(mean(x^2) + eps)
 * </pre>
 *
 * Parameter name {@code weight} matches HF {@code *.input_layernorm.weight} etc.
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class RMSNorm extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final long hiddenSize;
    private final double eps;
    /** Registered parameter {@code weight}, shape {@code [hidden]}. */
    private Tensor weight;
    /** fused {@code torch.rms_norm} 是否可用（首次失败后永久回退）。 */
    private static volatile boolean fusedAvailable = true;

    public RMSNorm(long hiddenSize, double eps) {
        super("RMSNorm");
        this.hiddenSize = hiddenSize;
        this.eps = eps;
        // The returned reference is dangling — keep the original tensor.
        Tensor w = ones(hiddenSize);
        register_parameter("weight", w, /*requires_grad=*/true);
        this.weight = w;
    }

    public RMSNorm(long hiddenSize) {
        this(hiddenSize, 1e-6);
    }

    public Tensor weight() {
        return weight;
    }

    public long hiddenSize() {
        return hiddenSize;
    }

    public double eps() {
        return eps;
    }

    @Override
    public Tensor forward(Tensor x) {
        // ★★ 使用 fused rms_norm（单算子）★★
        //
        // 原手写实现是 7 个算子：
        //   to(fp32) → pow(2) → mean → add(eps) → rsqrt → mul → to(bf16) → mul(weight)
        // 实测（FusedOpsProbe，MPS）：
        //   手写 0.3539 ms  vs  fused 0.2147 ms
        //   28 层 × 2 次（input_layernorm + post_attention_layernorm）
        //   ⇒ 每 token 省约 7.8 ms（占总时间 ~40%！）
        //
        // 精度验证（RmsNormPrecision，对比 fp64 参考解）：
        //   手写 rel.err = 2.28e-3 / 2.74e-3 / 2.27e-3
        //   fused rel.err = 1.63e-3 / 1.66e-3 / 1.69e-3   ← fused 反而更准
        // （fused 版在内部保持 fp32 累加，最后才转回 bf16）
        //
        // ⚠️ 兼容性：torch.rms_norm 需要 PyTorch ≥ 2.4。
        //    老版本会抛 NoSuchMethodError ⇒ 回退到手写实现。
        // On CUDA, HF Qwen3RMSNorm computes variance in fp32, casts the normalized
        // value back to the input dtype, then multiplies by weight. ATen's fused
        // rms_norm uses a different bf16 rounding order on CUDA, which diverges
        // from HF after a few layers; use forwardManual on CUDA for bit parity.
        if (fusedAvailable && !x.device().is_cuda()) {
            try {
                return rms_norm(x, new long[]{hiddenSize},
                        new org.bytedeco.pytorch.TensorOptional(weight),
                        new org.bytedeco.pytorch.DoubleOptional(eps));
            } catch (Throwable t) {
                fusedAvailable = false;
                System.err.println("[RMSNorm] fused rms_norm 不可用，回退到手写实现: " + t);
            }
        }
        return forwardManual(x);
    }

    /**
     * 手写 RMSNorm（fused 不可用时的回退路径）。
     *
     * <p>HF computes the RMS in fp32 and casts back to the input dtype before
     * applying the weight (Qwen2RMSNorm / Qwen2_5_VLRMSNorm).  This keeps
     * bf16/fp16 activations numerically stable.</p>
     */
    private Tensor forwardManual(Tensor x) {
        Tensor xf = x.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        // variance over last dim, keepdim — explicit 3-arg overload to avoid varargs ambiguity
        Tensor sq = pow(xf, new Scalar(2.0));
        Tensor variance = sq.mean(new long[]{xf.dim() - 1}, /*keepdim=*/true, new ScalarTypeOptional());
        Tensor invRms = rsqrt(variance.add(new Scalar(eps)));
        Tensor normed = xf.mul(invRms).to(x.scalar_type());
        return weight.mul(normed);
    }
}
