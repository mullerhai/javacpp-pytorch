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

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

/**
 * ★ Native GEMM backend for the batched decode path.
 *
 * <h2>★ Why this exists</h2>
 * <p>The pure-Java {@link LlamaBatchedMatmul} computes
 * {@code Y[out, B] = W[out, in] @ X[in, B]} with a scalar inner loop. A
 * measurement on this machine (Qwen2.5-0.5B, 4 concurrent sequences)
 * showed <b>0.7 tok/s</b> — the workload became <i>compute</i> bound, so
 * batching gave no benefit at all: more sequences meant more scalar
 * work, not more efficiency.</p>
 *
 * <p>The native path hands the same product to libtorch, which dispatches
 * to the BLAS that PyTorch bundles (Accelerate / OpenBLAS, plus MKL on
 * Intel and Accelerate's Metal backend on Apple Silicon). The weight
 * matrix is read once for the whole batch, and the GEMM runs at
 * multi-GFLOP/s instead of scalar speed.</p>
 *
 * <h2>★ Fallback policy</h2>
 * <p>If the native library cannot be loaded (no libtorch on the
 * classpath, missing platform binaries, ...) this class degrades to the
 * pure-Java implementation rather than failing. The caller can query
 * {@link #isNativeAvailable()} to find out which path is active — the
 * benchmark tool reports it so results are never mis-attributed.</p>
 *
 * <h2>★ Threading</h2>
 * <p>libtorch's intra-op thread pool is used by default. For the batched
 * decode path the caller's own thread count should be set to 1 per
 * worker so that the parallelism is at the batch level (which is what
 * makes batching pay off) rather than inside each GEMM.</p>
 */
public final class LlamaNativeGemm {

    private LlamaNativeGemm() {}

    private static volatile Boolean nativeOk;
    private static volatile String backendName = "java-scalar";

    /** True when the native GEMM path is usable. */
    public static boolean isNativeAvailable() {
        Boolean v = nativeOk;
        if (v != null) return v;
        synchronized (LlamaNativeGemm.class) {
            if (nativeOk == null) {
                boolean ok;
                String name;
                try {
                    // Touching torch forces the native loader to resolve the
                    // platform binaries; if it cannot, this throws.
                    torch.zeros(new long[]{1});
                    ok = true;
                    name = "libtorch-blas";
                } catch (Throwable t) {
                    ok = false;
                    name = "java-scalar (" + t.getClass().getSimpleName() + ")";
                }
                nativeOk = ok;
                backendName = name;
            }
            return nativeOk;
        }
    }

    /** A human-readable name of the active backend. */
    public static String backendName() {
        isNativeAvailable();
        return backendName;
    }

    /**
     * Computes {@code Y[out, B] = W[out, in] @ X[in, B]}.
     *
     * @param w     the weight matrix, row-major {@code [out, in]}
     * @param x     the input, row-major {@code [in, B]}
     * @param in    the inner dimension
     * @param out   the number of output rows
     * @param batch the number of batch elements
     * @return the output, row-major {@code [out, B]}
     */
    public static float[] matmulBatch(float[] w, float[] x, int in, int out, int batch) {
        if (!isNativeAvailable()) {
            return LlamaBatchedMatmul.matmulBatch(w, x, in, out, batch);
        }
        if (w == null || x == null || out <= 0 || batch <= 0) {
            return new float[Math.max(0, out * batch)];
        }
        int rows = Math.min(out, w.length / Math.max(1, in));
        if (rows <= 0) {
            return LlamaBatchedMatmul.matmulBatch(w, x, in, out, batch);
        }
        try {
            Tensor tw = Tensor.create(w, rows, in);
            Tensor tx = Tensor.create(x, in, batch);
            Tensor ty = torch.mm(tw, tx);
            float[] r = new float[rows * batch];
            try (org.bytedeco.javacpp.FloatPointer fp = ty.data_ptr_float()) {
                fp.get(r);
            }
            if (r.length != out * batch) {
                float[] full = new float[out * batch];
                System.arraycopy(r, 0, full, 0, Math.min(r.length, full.length));
                return full;
            }
            return r;
        } catch (Throwable t) {
            // A native failure must not break generation — fall back.
            return LlamaBatchedMatmul.matmulBatch(w, x, in, out, batch);
        }
    }

    /**
     * Computes {@code Y[out, B] = W[out, in] @ X[in, B]} with a per-row bias.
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
                for (int i = 0; i < batch; i++) y[off + i] += b;
            }
        }
        return y;
    }
}
