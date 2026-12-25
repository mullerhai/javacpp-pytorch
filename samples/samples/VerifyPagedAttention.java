/*
 * Copyright (C) 2020-2026 Samuel Audet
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
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.attention.PagedAttention;

import java.util.Random;

/**
 * 验证分页注意力与「逐序列参考实现」数值一致。
 *
 * <p>参考实现按序列独立做标准 SDPA（因果 mask），完全不使用分页逻辑。
 * 分页实现必须与之逐元素一致（误差 &lt; 1e-5）。</p>
 */
public final class VerifyPagedAttention {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("========================================================================");
        System.out.println("  分页注意力（PagedAttention）数值一致性验证");
        System.out.println("========================================================================");

        verifyPrefillOnly();
        verifyDecodeWithPast();
        verifyVariableLengthBatch();
        verifyMaskCorrectness();

        System.out.println();
        System.out.println("------------------------------------------------------------------------");
        System.out.printf("  结果: %d 通过 / %d 失败%n", passed, failed);
        System.out.println("------------------------------------------------------------------------");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // 1. 纯 prefill（无 past）
    // ==================================================================
    private static void verifyPrefillOnly() {
        int B = 3, H = 4, T = 6, D = 8;
        Random rnd = new Random(1234);
        Tensor q = rand(B, H, T, D, rnd);
        Tensor k = rand(B, H, T, D, rnd);
        Tensor v = rand(B, H, T, D, rnd);

        PagedAttention attn = new PagedAttention(H, D);
        Tensor got = attn.forwardPrefill(q, k, v);

        // 参考：逐序列标准因果 SDPA
        double maxDiff = 0;
        for (int b = 0; b < B; b++) {
            Tensor ref = referenceSdpa(q.select(0, b), k.select(0, b), v.select(0, b));
            maxDiff = Math.max(maxDiff, maxAbsDiff(ref, got.select(0, b)));
        }
        check("纯 prefill（因果 mask）", maxDiff < 1e-5,
                String.format("maxAbsDiff=%.3e", maxDiff));
    }

    // ==================================================================
    // 2. decode（带 past）
    // ==================================================================
    private static void verifyDecodeWithPast() {
        int B = 2, H = 4, P = 5, T = 1, D = 8;
        Random rnd = new Random(4321);
        Tensor q = rand(B, H, T, D, rnd);
        Tensor kNew = rand(B, H, T, D, rnd);
        Tensor vNew = rand(B, H, T, D, rnd);
        Tensor pastK = rand(B, H, P, D, rnd);
        Tensor pastV = rand(B, H, P, D, rnd);

        long[] pastLens = new long[]{P, P};
        PagedAttention attn = new PagedAttention(H, D);
        Tensor got = attn.forward(q, kNew, vNew, pastK, pastV, pastLens);

        double maxDiff = 0;
        for (int b = 0; b < B; b++) {
            Tensor ref = referenceSdpaDecode(q.select(0, b), kNew.select(0, b),
                    vNew.select(0, b), pastK.select(0, b), pastV.select(0, b));
            maxDiff = Math.max(maxDiff, maxAbsDiff(ref, got.select(0, b)));
        }
        check("decode（带 past，causal）", maxDiff < 1e-5,
                String.format("maxAbsDiff=%.3e", maxDiff));
    }

    // ==================================================================
    // 3. 变长 batch（各序列历史长度不同）
    // ==================================================================
    private static void verifyVariableLengthBatch() {
        int B = 3, H = 4, P = 7, T = 1, D = 8;
        Random rnd = new Random(777);
        Tensor q = rand(B, H, T, D, rnd);
        Tensor kNew = rand(B, H, T, D, rnd);
        Tensor vNew = rand(B, H, T, D, rnd);
        Tensor pastK = rand(B, H, P, D, rnd);
        Tensor pastV = rand(B, H, P, D, rnd);

        // 序列 0: 7, 序列 1: 3, 序列 2: 5
        long[] pastLens = new long[]{7, 3, 5};
        PagedAttention attn = new PagedAttention(H, D);
        Tensor got = attn.forward(q, kNew, vNew, pastK, pastV, pastLens);

        double maxDiff = 0;
        for (int b = 0; b < B; b++) {
            int pl = pastLens[b];
            // 只取该序列有效的前 pl 列作为历史
            Tensor ref = referenceSdpaDecode(
                    q.select(0, b), kNew.select(0, b), vNew.select(0, b),
                    pastK.select(0, b).narrow(1, 0, pl),
                    pastV.select(0, b).narrow(1, 0, pl));
            maxDiff = Math.max(maxDiff, maxAbsDiff(ref, got.select(0, b)));
        }
        check("变长 batch（各序列历史长度不同）", maxDiff < 1e-5,
                String.format("maxAbsDiff=%.3e, pastLens=[7,3,5]", maxDiff));
    }

    // ==================================================================
    // 4. mask 语义：padding 列必须被屏蔽
    // ==================================================================
    private static void verifyMaskCorrectness() {
        // 构造一个能区分「屏蔽」与「不屏蔽」的用例：
        // 历史长度 2，新算 1 个 token。
        // 如果 mask 正确，输出只依赖 K[0..2] 和 V[0..2]。
        // 往 K/V 的第 3..P 列注入垃圾值，输出不应改变。
        int B = 1, H = 2, P = 6, T = 1, D = 4;
        Random rnd = new Random(999);
        Tensor q = rand(B, H, T, D, rnd);
        Tensor kNew = rand(B, H, T, D, rnd);
        Tensor vNew = rand(B, H, T, D, rnd);

        Tensor pastK = rand(B, H, P, D, rnd);
        Tensor pastV = rand(B, H, P, D, rnd);

        PagedAttention attn = new PagedAttention(H, D);
        long[] pastLens = new long[]{2};
        Tensor out1 = attn.forward(q, kNew, vNew, pastK, pastV, pastLens);

        // 用垃圾值覆盖第 3..P 列
        Tensor garbageK = rand(B, H, P - 2, D, new Random(31337));
        Tensor garbageV = rand(B, H, P - 2, D, new Random(31337));
        Tensor pastK2 = pastK.clone();
        Tensor pastV2 = pastV.clone();
        pastK2.narrow(2, 2, P - 2).copy_(garbageK);
        pastV2.narrow(2, 2, P - 2).copy_(garbageV);

        Tensor out2 = attn.forward(q, kNew, vNew, pastK2, pastV2, pastLens);

        double diff = maxAbsDiff(out1, out2);
        check("padding 列被正确屏蔽（垃圾值不影响输出）", diff < 1e-6,
                String.format("maxAbsDiff=%.3e", diff));
    }

    // ==================================================================
    // 参考实现
    // ==================================================================

    /**
     * 标准因果 SDPA（无 past）。
     *
     * @param q [H, T, D]
     * @param k [H, T, D]
     * @param v [H, T, D]
     */
    private static Tensor referenceSdpa(Tensor q, Tensor k, Tensor v) {
        long H = q.size(0), T = q.size(1), D = q.size(2);
        // [H, T, D] x [H, D, T] → [H, T, T]
        Tensor scores = torch.matmul(q, k.transpose(-2, -1))
                .mul(new org.bytedeco.pytorch.Scalar(1.0 / Math.sqrt(D)));
        // 因果 mask: [1, T, T]
        Tensor ones = torch.ones(new long[]{T, T});
        Tensor mask = torch.triu(ones, 1).mul(new org.bytedeco.pytorch.Scalar(-1e9f))
                .unsqueeze(0);
        scores = scores.add(mask);
        Tensor probs = torch.softmax(scores, -1L);
        return torch.matmul(probs, v); // [H, T, D]
    }

    /**
     * 标准因果 SDPA（带 past）。
     *
     * @param q     [H, T, D]
     * @param kNew  [H, T, D]
     * @param vNew  [H, T, D]
     * @param pastK [H, P, D]
     * @param pastV [H, P, D]
     */
    private static Tensor referenceSdpaDecode(Tensor q, Tensor kNew, Tensor vNew,
                                               Tensor pastK, Tensor pastV) {
        long H = q.size(0), T = q.size(1), D = q.size(2);
        long P = pastK.size(1);

        Tensor k = torch.cat(new org.bytedeco.pytorch.TensorVector(pastK, kNew), 1); // [H, P+T, D]
        Tensor v = torch.cat(new org.bytedeco.pytorch.TensorVector(pastV, vNew), 1);

        // [H, T, D] x [H, D, P+T] → [H, T, P+T]
        Tensor scores = torch.matmul(q, k.transpose(-2, -1))
                .mul(new org.bytedeco.pytorch.Scalar(1.0 / Math.sqrt(D)));

        long total = P + T;
        // 因果 mask：新 token i 只能看 [0, P+i] → [1, T, total]
        // 注意：历史占 [0, P)，所以未来边界是 P+i 而不是 i。
        Tensor colIdx = torch.arange(new org.bytedeco.pytorch.Scalar(total))
                .reshape(new long[]{1, 1, total});
        Tensor rowIdx = torch.arange(new org.bytedeco.pytorch.Scalar(T))
                .reshape(new long[]{1, T, 1});
        Tensor mask = colIdx.gt(rowIdx.add(new org.bytedeco.pytorch.Scalar(P)))
                .to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                .mul(new org.bytedeco.pytorch.Scalar(-1e9f));
        scores = scores.add(mask);
        Tensor probs = torch.softmax(scores, -1L);
        return torch.matmul(probs, v); // [H, T, D]
    }

    private static Tensor rand(int B, int H, int T, int D, Random rnd) {
        long[] shape = new long[]{B, H, T, D};
        float[] data = new float[B * H * T * D];
        for (int i = 0; i < data.length; i++) data[i] = (float) (rnd.nextGaussian() * 0.5);
        return torch.tensor(data, new org.bytedeco.pytorch.TensorOptions(
                org.bytedeco.pytorch.global.torch.ScalarType.Float)).reshape(shape);
    }

    private static double maxAbsDiff(Tensor a, Tensor b) {
        Tensor d = a.sub(b).abs();
        return d.max().item_float();
    }

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.printf("  ✓ %-46s %s%n", name, detail);
        } else {
            failed++;
            System.out.printf("  ✗ %-46s %s%n", name, detail);
        }
    }
}
