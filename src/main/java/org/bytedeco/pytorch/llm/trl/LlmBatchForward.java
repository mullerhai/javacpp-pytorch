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
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.trl;

import org.bytedeco.pytorch.Tensor;

import java.util.Map;

/**
 * A forward pass that consumes the <b>whole batch</b>, not just the token ids.
 *
 * <h2>Why this exists</h2>
 * <p>{@link LlmForward} only sees {@code (input_ids, attention_mask)}. That
 * is enough for a text model, but a vision-language model needs the pixels
 * and the patch grids as well: the vision tower has to run <b>before</b> the
 * language model, and its output is scattered into the embedding sequence at
 * the placeholder positions.</p>
 *
 * <p>Without a batch-aware forward the only way to run a VL model through
 * the TRL trainers is to pre-compute the visual features and smuggle them in
 * through a side channel — which breaks the moment the batch is re-batched
 * (continuous batching) or the images are cached by content. Passing the
 * whole batch keeps the visual path inside the trainer's own forward, so the
 * gradient flows through the vision tower when it is not frozen, and the
 * features are recomputed whenever the pixels change.</p>
 */
@FunctionalInterface
public interface LlmBatchForward {

    /**
     * Runs the forward pass over a whole batch.
     *
     * @param batch the batch; the multimodal entries are
     *              {@code pixel_values} ({@code [numPatches, C·t·p·p]}) and
     *              {@code image_grid_thw} ({@code [numImages, 3]})
     * @return the logits {@code [B, T, V]}
     */
    Tensor forward(Map<String, Tensor> batch);
}
