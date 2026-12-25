package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;

import org.bytedeco.pytorch.Tensor;

/**
 * Probe: does the TP attention's fused QKV produce the expected per-head Q/K/V?
 *
 * <p>Runs in a single process with worldSize=1 semantics but simulates the
 * 2-way split, so the shard math can be checked without collectives.</p>
 */
public final class DbgAttn3 {
    public static void main(String[] args) {
        long hidden = 32, heads = 4, headDim = 8;
        long localHeads = heads / 2, localBlock = localHeads * headDim;
        long globalBlock = heads * headDim;

        // Reference dense weights
        org.bytedeco.pytorch.nn.modules.LinearImpl refQkv =
                new org.bytedeco.pytorch.nn.modules.LinearImpl(
                        new org.bytedeco.pytorch.nn.options.LinearOptions(hidden, 3 * hidden).bias(false));
        Tensor refW = refQkv.weight().detach();

        // Local shard for "rank 0"
        Tensor tpW = org.bytedeco.pytorch.global.torch.zeros(new long[]{localBlock * 3, hidden});
        for (int g = 0; g < 3; g++) {
            tpW.narrow(0, g * localBlock, localBlock)
                    .copy_(refW.narrow(0, g * globalBlock, localBlock));
        }

        org.bytedeco.pytorch.nn.modules.LinearImpl loc =
                new org.bytedeco.pytorch.nn.modules.LinearImpl(
                        new org.bytedeco.pytorch.nn.options.LinearOptions(hidden, localBlock * 3).bias(false));
        try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
            loc.weight().copy_(tpW);
        }

        Tensor x = org.bytedeco.pytorch.global.torch.ones(new long[]{2, 5, hidden});
        Tensor refOut = refQkv.forward(x);
        Tensor locOut = loc.forward(x);

        // The local output layout must be [Q_local(16) | K_local(16) | V_local(16)]
        // and must equal the dense output's corresponding head ranges.
        double dq = 0, dk = 0, dv = 0;
        for (long i = 0; i < 2; i++) {
            for (long j = 0; j < 5; j++) {
                for (long c = 0; c < localBlock; c++) {
                    dq = Math.max(dq, Math.abs(
                            refOut.reshape(-1).get((i * 5 + j) * 96 + c).item_double()
                          - locOut.reshape(-1).get((i * 5 + j) * 48 + c).item_double()));
                    dk = Math.max(dk, Math.abs(
                            refOut.reshape(-1).get((i * 5 + j) * 96 + globalBlock + c).item_double()
                          - locOut.reshape(-1).get((i * 5 + j) * 48 + localBlock + c).item_double()));
                    dv = Math.max(dv, Math.abs(
                            refOut.reshape(-1).get((i * 5 + j) * 96 + 2 * globalBlock + c).item_double()
                          - locOut.reshape(-1).get((i * 5 + j) * 48 + 2 * localBlock + c).item_double()));
                }
            }
        }
        System.out.println("Q diff=" + dq + "  K diff=" + dk + "  V diff=" + dv);

        // Now check the head assignment: Q_local head h should be global head rank*localHeads + h
        // With x = ones, Q_local[h*headDim .. ] = sum over input cols of tpW rows.
        for (long h = 0; h < localHeads; h++) {
            double localVal = locOut.reshape(-1).get(0 * 48 + h * headDim).item_double();
            double globalValHead = refOut.reshape(-1).get(0 * 96 + h * headDim).item_double();
            System.out.println("head " + h + ": local=" + localVal + " global=" + globalValHead);
        }
    }
}
