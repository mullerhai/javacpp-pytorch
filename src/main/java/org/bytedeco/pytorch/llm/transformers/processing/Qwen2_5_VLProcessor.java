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
package org.bytedeco.pytorch.llm.transformers.processing;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.image_processing.QwenVLImageProcessor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.util.ArrayList;
import java.util.List;

/**
 * Qwen2.5-VL 多模态处理器：把文本 + 图像 变成模型可吃的 token 序列与像素。
 *
 * <p>复刻 HF {@code Qwen2_5_VLProcessor} 的核心语义：
 *
 * <h2>占位符展开</h2>
 * <p>HF 用 {@code <|image_pad|>}（id 151655）作为图像占位符，但在真正的
 * tokenize 阶段会把<b>一个</b>占位符展开成 <b>N 个</b>（N = 视觉 token 数）。
 * 展开后的数量必须和 ViT+merger 产出的特征行数<b>严格一致</b>，否则
 * scatter 时会错位 —— 这是多模态推理最常见的静默 bug 来源。</p>
 *
 * <h2>视觉 token 数</h2>
 * <pre>
 *   smart_resize(H, W) → (h, w)       // h,w 必须是 patch*merge = 28 的倍数
 *   patch 数   = (h/14) × (w/14) × (t/2)
 *   视觉 token = patch 数 / (2×2) = (h/28) × (w/28) × (t/2)
 * </pre>
 */
public final class Qwen2_5_VLProcessor {

    private final QwenVLImageProcessor imageProcessor;
    private final int imageTokenId;
    private final int videoTokenId;
    private final int visionStartTokenId;
    private final int visionEndTokenId;

    public Qwen2_5_VLProcessor(QwenVLImageProcessor imageProcessor,
                               int imageTokenId, int videoTokenId,
                               int visionStartTokenId, int visionEndTokenId) {
        this.imageProcessor = imageProcessor;
        this.imageTokenId = imageTokenId;
        this.videoTokenId = videoTokenId;
        this.visionStartTokenId = visionStartTokenId;
        this.visionEndTokenId = visionEndTokenId;
    }

    /** 用 Qwen2.5-VL 的默认超参构造。 */
    public static Qwen2_5_VLProcessor qwen2_5_vl() {
        return new Qwen2_5_VLProcessor(
                QwenVLImageProcessor.qwen2Vl(),
                151655, 151656, 151652, 151653);
    }

    public QwenVLImageProcessor imageProcessor() { return imageProcessor; }
    public int imageTokenId() { return imageTokenId; }
    public int videoTokenId() { return videoTokenId; }

    /**
     * 处理结果。
     *
     * @param inputIds       展开后的 token id 序列（占位符已展开）
     * @param pixelValues    patchified 像素 {@code [numPatches, C, tPatch, p, p]}
     * @param gridTHW        每张图的 {@code (t, h, w)} patch 网格
     * @param visualTokenCount 视觉 token 总数（= 占位符展开数）
     */
    public record Prepared(int[] inputIds, Tensor pixelValues, int[][] gridTHW, int visualTokenCount) {
        public int numImages() { return gridTHW == null ? 0 : gridTHW.length; }
    }

    /**
     * 组装一个图文请求。
     *
     * @param textParts  文本片段，按出现顺序与 {@code images} 交替。
     *                   约定：{@code textParts[i]} 之后紧跟 {@code images[i]}。
     * @param images     图像张量 {@code [3, H, W]}（RGB，已归一化到 0..1 或原值均可，
     *                   处理器会做归一化）
     */
    public Prepared prepare(List<String> textParts, List<Tensor> images) {
        List<Tensor> imgs = images == null ? List.of() : images;
        List<String> texts = textParts == null ? List.of() : textParts;

        // ---- process the images → patches + grids ----
        List<Tensor> patchTensors = new ArrayList<>();
        List<int[]> grids = new ArrayList<>();
        int totalVisualTokens = 0;
        for (Tensor img : imgs) {
            QwenVLImageProcessor.Patches p = imageProcessor.process(img);
            patchTensors.add(p.pixelValues());
            int[] g = p.grid();
            grids.add(g);
            totalVisualTokens += visualTokenCountOf(g);
        }

        // ---- assemble the token sequence ----
        List<Integer> tokens = new ArrayList<>();
        // HF wraps each image in <|vision_start|> ... <|vision_end|>.
        // The text parts and the images alternate: textParts[i] is followed
        // by images[i]. When textParts is empty (the "vision-only" batch path
        // used by the engine), all images are appended after the (empty) text.
        int imgIdx = 0;
        for (int textIdx = 0; textIdx < texts.size(); textIdx++) {
            String part = texts.get(textIdx);
            if (part != null && !part.isEmpty()) {
                tokens.addAll(tokenizeText(part));
            }
            if (imgIdx < imgs.size()) {
                tokens.add(visionStartTokenId);
                for (int i = 0; i < visualTokenCountOf(grids.get(imgIdx)); i++) {
                    tokens.add(imageTokenId);
                }
                tokens.add(visionEndTokenId);
                imgIdx++;
            }
        }
        // Any images beyond the provided text parts.
        for (; imgIdx < imgs.size(); imgIdx++) {
            tokens.add(visionStartTokenId);
            for (int i = 0; i < visualTokenCountOf(grids.get(imgIdx)); i++) {
                tokens.add(imageTokenId);
            }
            tokens.add(visionEndTokenId);
        }

        // ---- concat the patches ----
        Tensor pixelValues = null;
        if (!patchTensors.isEmpty()) {
            Tensor[] arr = patchTensors.toArray(new Tensor[0]);
            pixelValues = org.bytedeco.pytorch.global.torch.cat(
                    new org.bytedeco.pytorch.TensorVector(arr), 0);
        }

        int[][] gridArr = new int[grids.size()][];
        for (int i = 0; i < grids.size(); i++) gridArr[i] = grids.get(i);

        int[] ids = new int[tokens.size()];
        for (int i = 0; i < ids.length; i++) ids[i] = tokens.get(i);

        return new Prepared(ids, pixelValues, gridArr, totalVisualTokens);
    }

    /** Number of merged visual tokens a grid produces. */
    private int visualTokenCountOf(int[] grid) {
        int m = imageProcessor.mergeSize();
        return (int) (grid[0] * ((grid[1] + m - 1) / m) * ((grid[2] + m - 1) / m));
    }

    /**
     * 极简文本 tokenize：按 UTF-8 字节映射到词表 id。
     *
     * <p>生产环境应当用 {@code FastTokenizer}；此处提供无依赖的兜底，
     * 便于在没有 tokenizer 资源时跑通管线。</p>
     */
    private List<Integer> tokenizeText(String text) {
        List<Integer> out = new ArrayList<>(text.length());
        byte[] bytes = text.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        for (byte b : bytes) {
            out.add(b & 0xFF);
        }
        return out;
    }
}
