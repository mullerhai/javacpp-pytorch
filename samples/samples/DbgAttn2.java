package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;

import org.bytedeco.pytorch.Tensor;

/** Compare TP attention intermediate (QKV out) against a dense reference. */
public final class DbgAttn2 {
    public static void main(String[] args) {
        long hidden = 32, heads = 4, headDim = 8;
        long localHeads = heads / 2, localBlock = localHeads * headDim;
        long globalBlock = heads * headDim;

        // Reference QKV weight [96, 32]
        org.bytedeco.pytorch.nn.modules.LinearImpl ref =
                new org.bytedeco.pytorch.nn.modules.LinearImpl(
                        new org.bytedeco.pytorch.nn.options.LinearOptions(hidden, 3 * hidden).bias(false));
        Tensor refW = ref.weight().detach();

        // Local shard for rank 0: [48, 32]
        Tensor tpW = org.bytedeco.pytorch.global.torch.zeros(new long[]{localBlock * 3, hidden});
        for (int g = 0; g < 3; g++) {
            long globalOff = g * globalBlock + 0 * localBlock;
            long localOff = g * localBlock;
            tpW.narrow(0, localOff, localBlock).copy_(refW.narrow(0, globalOff, localBlock));
        }

        // x: [1, 3, hidden]
        Tensor x = org.bytedeco.pytorch.global.torch.ones(new long[]{1, 3, hidden});

        // dense qkv
        Tensor refOut = ref.forward(x);   // [1,3,96]
        // local qkv
        org.bytedeco.pytorch.nn.modules.LinearImpl loc =
                new org.bytedeco.pytorch.nn.modules.LinearImpl(
                        new org.bytedeco.pytorch.nn.options.LinearOptions(hidden, localBlock * 3).bias(false));
        try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
            loc.weight().copy_(tpW);
        }
        Tensor locOut = loc.forward(x);   // [1,3,48]

        // compare Q block: refOut[..., 0:16] vs locOut[..., 0:16]
        System.out.println("refOut numel=" + refOut.numel() + " locOut numel=" + locOut.numel());
        double dq = 0, dk = 0, dv = 0;
        for (long i = 0; i < 3; i++) {
            for (long j = 0; j < localBlock; j++) {
                dq = Math.max(dq, Math.abs(refOut.reshape(-1).get(i * 96 + j).item_double() - locOut.reshape(-1).get(i * 48 + j).item_double()));
                dk = Math.max(dk, Math.abs(refOut.reshape(-1).get(i * 96 + globalBlock + j).item_double()
                        - locOut.reshape(-1).get(i * 48 + localBlock + j).item_double()));
                dv = Math.max(dv, Math.abs(refOut.reshape(-1).get(i * 96 + 2 * globalBlock + j).item_double()
                        - locOut.reshape(-1).get(i * 48 + 2 * localBlock + j).item_double()));
            }
        }
        System.out.println("dq=" + dq + " dk=" + dk + " dv=" + dv);
    }
}
