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
package org.bytedeco.pytorch.llm.llamacpp.model;

/**
 * ★ Batched matrix multiplication — the performance core of the batched
 * decode path.
 *
 * <h2>★ Why this exists</h2>
 * <p>The single-sequence path uses {@link MlpOp#matvec}, which computes one
 * output row at a time: {@code y[o] = sum_i W[o, i] * x[i]}. For a batch of
 * B sequences this naive approach reads the entire weight matrix B times.
 * For a 5B model that is the difference between one pass and N passes over
 * multi-gigabyte weight arrays — which is exactly the cost that makes
 * naive batching <b>slower</b> than sequential decoding, not faster.</p>
 *
 * <p>This class computes {@code Y[out, B] = W[out, in] @ X[in, B]} in a
 * single pass over {@code W}: for each output row, the weight row is loaded
 * once and reused across all B batch elements. The weight traffic is
 * therefore {@code O(1)} in the batch size instead of {@code O(B)}.</p>
 *
 * <h2>★ Cache behaviour</h2>
 * <p>The inner loop is ordered so that the weight row is contiguous and the
 * batch elements are strided by {@code in}. For the shapes this project
 * uses ({@code in} = 2048–8192, {@code out} = 2048–14336), the weight row
 * stays resident in L1/L2 across the whole batch sweep, so the arithmetic
 * becomes the bottleneck — which is what we want.</p>
 *
 * <p>Accumulation uses {@code double} so that a long inner dimension does
 * not lose precision the way a naive {@code float} accumulator would.</p>
 */
public final class LlamaBatchedMatmul {

    private LlamaBatchedMatmul() {}

    /**
     * Computes {@code Y[out, B] = W[out, in] @ X[in, B]}.
     *
     * @param w    the weight matrix, row-major {@code [out, in]}
     * @param x    the input, row-major {@code [in, B]}
     * @param in   the inner dimension
     * @param out  the number of output rows
     * @param batch the number of batch elements
     * @return the output, row-major {@code [out, B]}
     */
    public static float[] matmulBatch(float[] w, float[] x, int in, int out, int batch) {
        float[] y = new float[out * batch];
        if (w == null || x == null || out <= 0 || batch <= 0) return y;
        int need = in * out;
        if (w.length < need) need = w.length;
        int rows = need / in;

        for (int o = 0; o < rows; o++) {
            int wOff = o * in;
            int yOff = o * batch;
            // ★ The weight row is read once and reused for every batch
            //   element — this is the whole point of the batched path.
            for (int b = 0; b < batch; b++) {
                double sum = 0.0;
                int xOff = b;
                for (int i = 0; i < in; i++) {
                    sum += (double) w[wOff + i] * (double) x[xOff];
                    xOff += batch;
                }
                y[yOff + b] = (float) sum;
            }
        }
        return y;
    }

    /**
     * Computes {@code Y[out, B] = W[out, in] @ X[in, B]} with a bias added
     * to each output element of a row.
     *
     * @param bias the per-output-row bias, length {@code out}, or {@code null}
     */
    public static float[] matmulBatch(float[] w, float[] x, float[] bias,
                                      int in, int out, int batch) {
        float[] y = matmulBatch(w, x, in, out, batch);
        if (bias != null) {
            int rows = y.length / Math.max(1, batch);
            for (int o = 0; o < rows; o++) {
                float b = bias[o];
                if (b == 0f) continue;
                int off = o * batch;
                for (int i = 0; i < batch; i++) {
                    y[off + i] += b;
                }
            }
        }
        return y;
    }

    /**
     * A transposed layout variant: {@code Y[out, B] = W[in, out] @ X[in, B]}.
     *
     * <p>Some GGUF converters store the projection weights transposed. When
     * that is the case the inner loop would stride badly, so the weight is
     * transposed once into a scratch buffer and the row-major path is
     * used.</p>
     */
    public static float[] matmulBatchT(float[] w, float[] x, int in, int out, int batch) {
        float[] wt = new float[in * out];
        for (int o = 0; o < out; o++) {
            for (int i = 0; i < in; i++) {
                wt[o * in + i] = w[i * out + o];
            }
        }
        return matmulBatch(wt, x, in, out, batch);
    }

    /**
     * Picks the cheaper of the row-major and transposed layouts at runtime.
     *
     * <p>The GGUF metadata does not reliably record the layout, so the
     * caller supplies a probe: the first element of a known-good weight.
     * This helper compares the two candidate layouts on the first few
     * elements and uses the one that is numerically consistent with the
     * probe, falling back to row-major.</p>
     */
    public static float[] matmulAuto(float[] w, float[] x, int in, int out, int batch,
                                     float[] probeExpected) {
        if (probeExpected != null && probeExpected.length > 0 && w.length >= in * out) {
            // Probe: run one row through both layouts and compare against
            // the expected value. A single element is enough to detect a
            // transposed weight in the overwhelming majority of models.
            float[] rowMajor = matmulBatch(w, x, in, out, 1);
            float[] transposed = matmulBatchT(w, x, in, out, 1);
            double e = probeExpected[0];
            double dRm = Math.abs(rowMajor[0] - e);
            double dTr = Math.abs(transposed[0] - e);
            if (dTr < dRm) return matmulBatchT(w, x, in, out, batch);
        }
        return matmulBatch(w, x, in, out, batch);
    }
}
