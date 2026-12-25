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
package org.bytedeco.pytorch.llm.transformers.generation;

import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM;
import org.bytedeco.pytorch.nn.Module;

import java.util.ArrayList;
import java.util.List;

/**
 * 缓存感知（CachedForward）模型的统一适配层。
 *
 * <p>Python HF 里，{@code model.forward} 接受 {@code past_key_values} 参数；
 * JavaCPP 的 {@code Module.forward(Tensor)} 只有一个入参，无法直接透传。
 * 解决办法是给每个支持缓存的模型家族加一个
 * {@code forwardCached(inputIds, positionOffset, pastKs, pastVs)} 方法，
 * 这里用类型分派把不同的方法签名统一起来。</p>
 *
 * <p>KV 的布局约定（与 {@code BatchedCausalLmRunner} 一致）：</p>
 * <ul>
 *   <li>{@code pastKs[l]} 形状 {@code [B, nHeads, maxPast, headDim]}；</li>
 *   <li>历史占据 {@code [0, maxPast)}，新 token 的 K/V 由模型产生；</li>
 *   <li>返回的 {@code newKs[l]} 是<b>本次新增</b>的部分 {@code [B, nHeads, T, headDim]}。</li>
 * </ul>
 */
public final class CachedModelAdapter {

    private CachedModelAdapter() {}

    /** 该模型是否支持缓存感知的前向。 */
    public static boolean supports(Module model) {
        return model instanceof LlamaForCausalLM
                || model instanceof Qwen2ForCausalLM
                || model instanceof Qwen3ForCausalLM
                || model instanceof GlmForCausalLM;
    }

    /**
     * 缓存感知前向。
     *
     * @param model         模型
     * @param inputIds      {@code [B, T]} token ids
     * @param positionOffset RoPE 起始位置（所有行相同）
     * @param pastKs        历史 K（可为 null）
     * @param pastVs        历史 V（可为 null）
     */
    public static CachedForwardResult forwardCached(Module model, Tensor inputIds,
                                                    long positionOffset,
                                                    Tensor[] pastKs, Tensor[] pastVs) {
        if (model instanceof LlamaForCausalLM m) {
            return m.forwardCached(inputIds, positionOffset, pastKs, pastVs);
        }
        if (model instanceof Qwen3ForCausalLM m) {
            return m.forwardCached(inputIds, positionOffset, pastKs, pastVs);
        }
        if (model instanceof Qwen2ForCausalLM m) {
            return m.forwardCached(inputIds, positionOffset, pastKs, pastVs);
        }
        if (model instanceof GlmForCausalLM m) {
            return m.forwardCached(inputIds, positionOffset, pastKs, pastVs);
        }
        throw new UnsupportedOperationException(
                "Model does not support cached forward: " + model.getClass().getName());
    }

    /**
     * 把每层的「新 K/V」与「历史 K/V」拼起来。
     *
     * <p>沿用 {@code BatchedCausalLmRunner} 的约定：新 KV 追加在历史之后。</p>
     */
    public static Tensor[] concat(Tensor[] past, Tensor[] fresh, int numLayers) {
        if (fresh == null) return past;
        if (past == null) return fresh;
        Tensor[] out = new Tensor[numLayers];
        for (int l = 0; l < numLayers; l++) {
            Tensor p = l < past.length ? past[l] : null;
            Tensor f = l < fresh.length ? fresh[l] : null;
            if (p == null) out[l] = f;
            else if (f == null) out[l] = p;
            else out[l] = org.bytedeco.pytorch.global.torch.cat(
                    new org.bytedeco.pytorch.TensorVector(p, f), 2);
        }
        return out;
    }

    /** 取最后一列的 logits（{@code [B, T, V]} → {@code [B, V]}）。 */
    public static Tensor lastStepLogits(Tensor logits) {
        long T = logits.size(1);
        return logits.slice(1, new LongOptional(T - 1), new LongOptional(T), 1)
                .squeeze(1)
                .contiguous();
    }

    /** 收集所有层的 K（用于缓存）。 */
    public static List<Tensor> keys(CachedForwardResult r) {
        List<Tensor> out = new ArrayList<>();
        if (r.newKs != null) {
            for (Tensor t : r.newKs) out.add(t);
        }
        return out;
    }
}
