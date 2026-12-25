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
 *     http://www.gnu.org/licenses/
 * http://www.gnu.org/licenses/licenses-2.0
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
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.transformers.configuration.Inkling2LoopConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.EmbeddingImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.EmbeddingOptions;
import org.bytedeco.pytorch.nn.options.LinearOptions;

/**
 * <b>Inkling2Loop 词嵌入</b> —— 对齐官方 {@code Inkling2LoopNormedEmbedding}。
 *
 * <pre>
 *   class Inkling2LoopNormedEmbedding(nn.Embedding):
 *       def __init__(self, num_embeddings, embedding_dim, padding_idx, norm_eps):
 *           super().__init__(num_embeddings, embedding_dim, padding_idx)
 *           self.embed_norm = Inkling2LoopRMSNorm(embedding_dim, eps=norm_eps)
 *
 *       def forward(self, input_ids):
 *           return self.embed_norm(super().forward(input_ids))
 * </pre>
 *
 * <p>官方是 {@code [batch, seq]} 的输入；本实现用 {@code [seq]}。</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class Inkling2LoopNormedEmbedding extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final EmbeddingImpl embedding;
    private final Tensor embedNormWeight;
    private final double eps;

    public Inkling2LoopNormedEmbedding(int vocabSize, int hiddenSize, double eps) {
        super("Inkling2LoopNormedEmbedding");
        this.eps = eps;
        this.embedding = register_module("embeddings",
                new EmbeddingImpl(new EmbeddingOptions(vocabSize, hiddenSize)));
        this.embedNormWeight = register_parameter("embed_norm.weight",
                torch.ones(new long[]{hiddenSize}, new TensorOptions(ScalarType.Float)));
    }

    /**
     * 前向。
     *
     * @param inputIds token id，{@code [seq_len]}
     * @return {@code [seq_len, hidden]}
     */
    public Tensor forward(Tensor inputIds) {
        Tensor emb = embedding.forward(inputIds);
        return Inkling2Ops.rmsNorm(emb, embedNormWeight, eps);
    }

    /** 原始嵌入（未经 norm），用于权重加载。 */
    public Tensor weight() { return embedding.weight(); }

    /** embed_norm 的 gamma。 */
    public Tensor embedNormWeight() { return embedNormWeight; }
}
