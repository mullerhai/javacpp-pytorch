/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the "License");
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
package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Tensor;

import java.util.ArrayList;
import java.util.List;

/**
 * ★ The KV-cached multimodal decode loop for Qwen2.5-VL.
 *
 * <h2>★ Why the previous loop had to be replaced</h2>
 * <p>{@code AutoModelForMultimodalLM.vlGenerate} re-ran the <b>whole</b>
 * sequence through the model on every decode step. For a 70-token prompt
 * that is O(T²) work and, worse, it re-runs the vision tower on every step.
 * On a 16 GB unified-memory machine the peak activation of the 36-layer
 * forward exceeds the headroom left by the ~7.8 GB of weights, and the
 * process is killed by the OS.</p>
 *
 * <p>This class does the right thing:</p>
 * <ul>
 *   <li>the vision tower runs <b>once</b>, and its output is reused;</li>
 *   <li>the KV cache is threaded through the steps, so each decode step
 *       computes <b>one</b> token instead of the whole prefix;</li>
 *   <li>autograd is off for the whole loop, so no activation graph is
 *       retained.</li>
 * </ul>
 *
 * <h2>★ The two phases</h2>
 * <pre>
 *   prefill:  [p0 p1 ... pT-1 | vis]  →  logits at the last position
 *   decode:   [t0]                   →  logits at the last position
 *   decode:   [t1]                   →  ...
 * </pre>
 */
public final class Qwen25VlCachedGenerator {

    private Qwen25VlCachedGenerator() {
    }

    /** The outcome of a cached generation run. */
    public static final class Result {
        private final int[] generatedIds;
        private final int promptLength;
        private final long prefillMs;
        private final long decodeMs;
        private final int steps;

        Result(int[] generatedIds, int promptLength, long prefillMs, long decodeMs, int steps) {
            this.generatedIds = generatedIds;
            this.promptLength = promptLength;
            this.prefillMs = prefillMs;
            this.decodeMs = decodeMs;
            this.steps = steps;
        }

        /** The generated token ids (prompt excluded). */
        public int[] generatedIds() { return generatedIds; }
        /** The prompt length in tokens. */
        public int promptLength() { return promptLength; }
        /** The prefill wall time in ms. */
        public long prefillMs() { return prefillMs; }
        /** The decode wall time in ms. */
        public long decodeMs() { return decodeMs; }
        /** The number of decode steps. */
        public int steps() { return steps; }
    }

    /**
     * Runs the cached multimodal generation.
     *
     * @param vl          the loaded model
     * @param inputIds    the prompt token ids (already expanded with the
     *                    {@code <|image_pad|>} placeholders)
     * @param pixelValues the patchified image, or {@code null} for a
     *                    text-only prompt
     * @param gridTHW     the patch grid, or {@code null}
     * @param maxNew      the maximum number of tokens to generate
     * @param eosId       the end-of-sequence token id
     * @return the result
     */
    public static Result generate(QwenVLForConditionalGeneration vl,
                                  int[] inputIds,
                                  Tensor pixelValues,
                                  Tensor gridTHW,
                                  int maxNew,
                                  int eosId) {
        if (inputIds == null || inputIds.length == 0) {
            return new Result(new int[0], 0, 0, 0, 0);
        }

        // ★ 推理全程关闭 autograd：权重已占 ~7.8GB，保留激活图必然 OOM。
        try (org.bytedeco.pytorch.NoGradGuard guard = new org.bytedeco.pytorch.NoGradGuard()) {

            // ---- the vision features are computed exactly once ----
            Tensor visionFeatures = null;
            if (pixelValues != null && pixelValues.defined()) {
                log("视觉塔开始, pixelValues=" + java.util.Arrays.toString(pixelValues.shape()));
                visionFeatures = vl.visual().forward(pixelValues, gridTHW);
                log("视觉塔完成, 输出=" + java.util.Arrays.toString(visionFeatures.shape()));
            }

            // ---- prefill: the whole prompt in one forward ----
            long t0 = System.nanoTime();
            long[] ids1d = new long[inputIds.length];
            for (int i = 0; i < inputIds.length; i++) ids1d[i] = inputIds[i];
            Tensor idsT = org.bytedeco.pytorch.global.torch.tensor(ids1d)
                    .reshape(new long[]{1, inputIds.length});

            log("预填充开始, prompt=" + inputIds.length + " token");
            Object[] pre = vl.forwardCached(idsT, visionFeatures, gridTHW,
                    null, null, 0L);
            Tensor logits = (Tensor) pre[0];
            Tensor[] pastKs = (Tensor[]) pre[1];
            Tensor[] pastVs = (Tensor[]) pre[2];
            long prefillMs = (System.nanoTime() - t0) / 1_000_000L;
            log("预填充完成, 耗时 " + prefillMs + " 毫秒, logits="
                    + java.util.Arrays.toString(logits.shape())
                    + ", KV 层数=" + pastKs.length);

            // The vision features are merged into the prompt embeddings during
            // the prefill only — the decode steps are pure text.
            if (visionFeatures != null) {
                visionFeatures.close();
                visionFeatures = null;
            }
            idsT.close();

            // ---- decode: one token per step, reusing the KV cache ----
            List<Integer> generated = new ArrayList<>();
            int next = argmaxLast(logits);
            long t1 = System.nanoTime();
            int steps = 0;

            while (next != eosId && generated.size() < maxNew) {
                generated.add(next);
                steps++;

                long[] one = new long[]{next};
                Tensor oneT = org.bytedeco.pytorch.global.torch.tensor(one)
                        .reshape(new long[]{1, 1});
                log("解码第 " + steps + " 步, token=" + next
                        + ", 缓存长度=" + (inputIds.length + steps - 1));
                Object[] step = vl.forwardCached(oneT, null, gridTHW,
                        pastKs, pastVs, inputIds.length + generated.size() - 1L);
                oneT.close();
                // ★ R3 红线：上一轮的 logits 必须关闭，否则 MPS 显存线性累积。
                logits.close();
                logits = (Tensor) step[0];
                pastKs = (Tensor[]) step[1];
                pastVs = (Tensor[]) step[2];
                next = argmaxLast(logits);
            }
            long decodeMs = (System.nanoTime() - t1) / 1_000_000L;
            logits.close();

            int[] out = new int[generated.size()];
            for (int i = 0; i < out.length; i++) out[i] = generated.get(i);
            return new Result(out, inputIds.length, prefillMs, decodeMs, steps);
        }
    }

    /**
     * 写一行日志并<b>立即 flush</b>。
     *
     * <p>必须 flush：进程被内核 SIGKILL 时，stdout 的缓冲内容会全部丢失，
     * 那样就看不出崩溃发生在哪一步了。</p>
     */
    private static void log(String msg) {
        System.out.println("[VL-生成] " + msg);
        System.out.flush();
    }

    /**
     * Picks the arg-max of the last position of a {@code [1, T, V]} logits
     * tensor without pulling the whole tensor to the host.
     */
    private static int argmaxLast(Tensor logits) {
        Tensor row = logits.dim() == 3
                ? logits.select(1, logits.size(1) - 1).select(0, 0)
                : logits.select(0, logits.size(0) - 1);
        return (int) org.bytedeco.pytorch.global.torch.argmax(row).item_long();
    }
}
