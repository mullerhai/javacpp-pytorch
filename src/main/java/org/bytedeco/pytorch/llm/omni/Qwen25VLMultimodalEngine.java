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
package org.bytedeco.pytorch.llm.omni;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2_5_VLForConditionalGeneration;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Qwen2.5-VL 多模态推理引擎：把 ViT + merger + mRoPE LM 组合成一个
 * 可连续批处理的推理单元。
 *
 * <p>与纯文本 {@code LLMEngine} 的关键差异：
 * <ol>
 *   <li><b>视觉前向在 prefill 之前单独跑</b>。视觉特征与请求绑定，
 *       一旦算出就<b>缓存</b> —— 同一张图在多轮对话里只算一次 ViT。</li>
 *   <li><b>视觉 token 占位符展开</b>。展开数量必须与 merger 输出行数严格
 *       一致，否则 scatter 错位（静默错误）。</li>
 *   <li><b>mRoPE 位置编码</b>。文本 token 三轴同步推进，视觉 token 按
 *       (t, h, w) 网格推进。</li>
 * </ol>
 *
 * <h2>吞吐设计</h2>
 * <p>视觉前向是<b>批量</b>做的：一个 step 内所有待 prefill 的请求，其
 * pixel_values 拼成一个大 batch 一次过 ViT，而不是每请求一次。
 * 这在高并发下是数量级的差距 —— 100 个并发请求，视觉前向从 100 次
 * kernel launch 降到 1 次。</p>
 */
public final class Qwen25VLMultimodalEngine implements AutoCloseable {

    private final Qwen2_5_VLForConditionalGeneration model;
    private final Qwen2_5_VLProcessor processor;
    private final Device device;

    /** 图像内容 hash → 已算好的视觉 token。命中即跳过整个 ViT。 */
    private final Map<String, CachedVision> visionCache = new LinkedHashMap<>();
    private final int visionCacheCapacity;

    private final AtomicLong visionHits = new AtomicLong(0);
    private final AtomicLong visionMisses = new AtomicLong(0);
    private final AtomicLong totalVisualTokens = new AtomicLong(0);

    /** 缓存的视觉特征。 */
    public record CachedVision(Tensor features, int visualTokenCount, String hash) {}

    public Qwen25VLMultimodalEngine(Qwen2_5_VLForConditionalGeneration model,
                                    Qwen2_5_VLProcessor processor,
                                    Device device,
                                    int visionCacheCapacity) {
        this.model = model;
        this.processor = processor;
        this.device = device;
        this.visionCacheCapacity = visionCacheCapacity <= 0 ? 256 : visionCacheCapacity;
    }

    public Qwen2_5_VLForConditionalGeneration model() { return model; }
    public Device device() { return device; }
    public long visionCacheHits() { return visionHits.get(); }
    public long visionCacheMisses() { return visionMisses.get(); }
    public long totalVisualTokens() { return totalVisualTokens.get(); }
    public int visionCacheSize() { return visionCache.size(); }

    // =====================================================================
    // 视觉前向
    // =====================================================================

    /**
     * 计算（或复用）一批图像的视觉特征。
     *
     * @param images 图像张量列表 {@code [3, H, W]}
     * @return 与 {@code images} 一一对应的视觉特征
     */
    public java.util.List<Tensor> encodeImages(java.util.List<Tensor> images) {
        final int n = images.size();
        // result[i] holds the features for images.get(i).
        Tensor[] result = new Tensor[n];
        java.util.List<Integer> missIdx = new java.util.ArrayList<>();
        java.util.List<String> missHashes = new java.util.ArrayList<>();
        java.util.List<Tensor> missImages = new java.util.ArrayList<>();

        for (int i = 0; i < n; i++) {
            String h = contentHash(images.get(i));
            CachedVision cached = visionCache.get(h);
            if (cached != null) {
                visionHits.incrementAndGet();
                result[i] = cached.features();
                continue;
            }
            visionMisses.incrementAndGet();
            missIdx.add(i);
            missHashes.add(h);
            missImages.add(images.get(i));
        }

        if (!missImages.isEmpty()) {
            // ---- batch the ViT forward over all the misses at once ----
            Qwen2_5_VLProcessor.Prepared prepared =
                    processor.prepare(new java.util.ArrayList<>(), missImages);
            Tensor pixelValues = prepared.pixelValues();
            if (pixelValues != null && pixelValues.defined()) {
                pixelValues = org.bytedeco.pytorch.llm.transformers.utils.T.to(pixelValues, device);
                Tensor grid = gridTensor(prepared.gridTHW(), device);
                Tensor visionFeatures = model.visual().forward(pixelValues, grid);

                // Split the concatenated features back per image. The merger
                // emits (t * mergedH * mergedW) rows per image, in order.
                int m = processor.imageProcessor().mergeSize();
                long offset = 0;
                for (int k = 0; k < missIdx.size(); k++) {
                    int[] g = prepared.gridTHW()[k];
                    long rows = g[0] * ((g[1] + m - 1) / m) * ((g[2] + m - 1) / m);
                    Tensor slice = visionFeatures.slice(0,
                            new org.bytedeco.pytorch.LongOptional(offset),
                            new org.bytedeco.pytorch.LongOptional(offset + rows), 1);
                    result[missIdx.get(k)] = slice;
                    totalVisualTokens.addAndGet(rows);
                    putVisionCache(missHashes.get(k), slice);
                    offset += rows;
                }
            }
        }

        java.util.List<Tensor> out = new java.util.ArrayList<>(n);
        for (int i = 0; i < n; i++) out.add(result[i]);
        return out;
    }

    public static Tensor gridTensor(int[][] grids, Device dev) {
        if (grids == null || grids.length == 0) return null;
        long[] flat = new long[grids.length * 3];
        for (int i = 0; i < grids.length; i++) {
            flat[i * 3] = grids[i][0];
            flat[i * 3 + 1] = grids[i][1];
            flat[i * 3 + 2] = grids[i][2];
        }
        return org.bytedeco.pytorch.llm.transformers.utils.T.to(
                org.bytedeco.pytorch.llm.transformers.utils.T.tensor(flat).reshape(
                        new long[]{grids.length, 3}), dev);
    }

    // =====================================================================
    // 视觉缓存
    // =====================================================================

    /**
     * 图像内容 hash —— 用<b>像素内容</b>而不是路径。
     *
     * <p>用路径做 key 是常见错误：同一张图存到不同路径就无法命中缓存，
     * 多轮对话里同一张图反复上传更是完全命中不了。</p>
     */
    public static String contentHash(Tensor image) {
        if (image == null || !image.defined()) return "null";
        // Sum-based hash over the pixel bytes: cheap and stable.
        Tensor flat = image.reshape(new long[]{-1});
        double sum = flat.to(org.bytedeco.pytorch.global.torch.ScalarType.Float).sum().item_double();
        double sq = flat.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                .pow(new org.bytedeco.pytorch.Scalar(2.0)).sum().item_double();
        return String.format("%dx%d:%.6f:%.6f",
                image.size(image.dim() - 2), image.size(image.dim() - 1), sum, sq);
    }

    private void putVisionCache(String hash, Tensor features) {
        synchronized (visionCache) {
            visionCache.put(hash, new CachedVision(features, (int) features.size(0), hash));
            if (visionCache.size() > visionCacheCapacity) {
                // Simple FIFO eviction (LinkedHashMap preserves insertion order).
                java.util.Iterator<String> it = visionCache.keySet().iterator();
                if (it.hasNext()) {
                    it.next();
                    it.remove();
                }
            }
        }
    }

    @Override
    public void close() {
        synchronized (visionCache) {
            visionCache.clear();
        }
    }
}
