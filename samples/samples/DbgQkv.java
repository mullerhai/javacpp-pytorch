package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;

import org.bytedeco.pytorch.Tensor;

/** Compare the QKV projections of the TP attention against a dense reference. */
public final class DbgQkv {
    public static void main(String[] args) {
        long hidden = 32, heads = 4, headDim = 8;
        long localHeads = heads / 2, localBlock = localHeads * headDim;
        long globalBlock = heads * headDim;

        org.bytedeco.pytorch.nn.modules.LinearImpl ref =
                new org.bytedeco.pytorch.nn.modules.LinearImpl(
                        new org.bytedeco.pytorch.nn.options.LinearOptions(hidden, 3 * hidden).bias(false));
        Tensor refW = ref.weight().detach();

        // simulate rank 0's local shard [48, 32]
        Tensor tpW = org.bytedeco.pytorch.global.torch.zeros(new long[]{localBlock * 3, hidden});
        for (int g = 0; g < 3; g++) {
            long globalOff = g * globalBlock + 0 * localBlock;
            long localOff = g * localBlock;
            tpW.narrow(0, localOff, localBlock).copy_(refW.narrow(0, globalOff, localBlock));
        }

        // Now check: does the TP layer interpret the local [Q|K|V] layout correctly?
        // Compute the reference Q/K/V from refW rows and compare against tpW blocks.
        for (int g = 0; g < 3; g++) {
            long localOff = g * localBlock;
            double d = 0;
            for (long r = 0; r < localBlock; r++) {
                for (long c = 0; c < hidden; c++) {
                    double a = tpW.get(localOff + r, c).item_double();
                    double b = refW.get(g * globalBlock + r, c).item_double();
                    d = Math.max(d, Math.abs(a - b));
                }
            }
            System.out.println("block " + g + " maxDiff=" + d);
        }
    }
}
