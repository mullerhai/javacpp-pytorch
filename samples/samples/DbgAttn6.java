package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;

/** Emulates the row-parallel output projection manually and compares with TP output. */
public final class DbgAttn6 {
    public static void main(String[] args) throws Exception {
        int rank = Integer.parseInt(args[0]);
        int worldSize = Integer.parseInt(args[1]);
        String storePath = args[2];
        final int HIDDEN = 32, HEADS = 4, BATCH = 4, SEQ = 32;
        final long SEED = 4242L;

        try (org.bytedeco.pytorch.distributed.DistributedStore store =
                     org.bytedeco.pytorch.distributed.DistributedStore.create(
                             new org.bytedeco.pytorch.distributed.DistributedStore.Options()
                                     .type(org.bytedeco.pytorch.distributed.enums.StoreType.FILE)
                                     .fileStorePath(storePath).timeout(60_000),
                             rank, worldSize);
             org.bytedeco.pytorch.distributed.ProcessGroupWrapper pg =
                     org.bytedeco.pytorch.distributed.ProcessGroupWrapper.create(
                             new org.bytedeco.pytorch.distributed.ProcessGroupWrapper.Options()
                                     .backend(org.bytedeco.pytorch.distributed.enums.BackendType.GLOO)
                                     .timeout(60_000),
                             rank, worldSize, store)) {

            org.bytedeco.pytorch.global.torch.manual_seed(SEED);
            org.bytedeco.pytorch.distributed.MegatronTensorParallel.TensorParallelAttention attn =
                    new org.bytedeco.pytorch.distributed.MegatronTensorParallel.TensorParallelAttention(
                            HIDDEN, HEADS, pg, rank, worldSize);

            org.bytedeco.pytorch.global.torch.manual_seed(SEED);
            org.bytedeco.pytorch.nn.modules.LinearImpl refQkv =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(
                            new org.bytedeco.pytorch.nn.options.LinearOptions(HIDDEN, 3 * HIDDEN).bias(false));
            org.bytedeco.pytorch.nn.modules.LinearImpl refWo =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(
                            new org.bytedeco.pytorch.nn.options.LinearOptions(HIDDEN, HIDDEN).bias(false));

            long localHeads = HEADS / worldSize;
            long headDim = HIDDEN / HEADS;
            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                Tensor refQkvW = refQkv.weight().detach();
                Tensor tpQkvW = attn.qkv().localLinear().weight();
                long globalBlock = HEADS * headDim, localBlock = localHeads * headDim;
                for (int gseg = 0; gseg < 3; gseg++) {
                    tpQkvW.narrow(0, gseg * localBlock, localBlock)
                            .copy_(refQkvW.narrow(0, gseg * globalBlock + rank * localBlock, localBlock));
                }
                Tensor refWoW = refWo.weight().detach();
                Tensor tpWoW = attn.outputProjection().localLinear().weight();
                long woStart = (long) rank * localHeads * headDim;
                tpWoW.copy_(refWoW.narrow(1, woStart, localHeads * headDim));
            }

            Tensor x = buildInput3D(BATCH, SEQ, HIDDEN);
            Tensor got = attn.forward(x);

            // Global ctx from reference qkv
            long b = BATCH, s = SEQ;
            Tensor qkvOut = refQkv.forward(x);
            Tensor q = qkvOut.narrow(-1, 0, HEADS * headDim).reshape(b, s, HEADS, headDim).transpose(1, 2);
            Tensor k = qkvOut.narrow(-1, HEADS * headDim, HEADS * headDim).reshape(b, s, HEADS, headDim).transpose(1, 2);
            Tensor v = qkvOut.narrow(-1, 2 * HEADS * headDim, HEADS * headDim).reshape(b, s, HEADS, headDim).transpose(1, 2);
            Tensor scores = org.bytedeco.pytorch.global.torch.matmul(q, k.transpose(-2, -1))
                    .mul_(new Scalar(1.0 / Math.sqrt(headDim)));
            Tensor ctx = org.bytedeco.pytorch.global.torch.matmul(scores.softmax(-1), v)
                    .transpose(1, 2).reshape(b, s, HEADS * headDim);
            Tensor want = refWo.forward(ctx);

            // Manual row-parallel emulation: local ctx slice -> matmul -> allreduce
            long localBlock = localHeads * headDim;
            Tensor myCtx = ctx.narrow(-1, rank * localBlock, localBlock);
            Tensor refWoW = refWo.weight().detach();
            Tensor partial = org.bytedeco.pytorch.global.torch.matmul(
                    myCtx, refWoW.narrow(1, rank * localBlock, localBlock).t());
            try {
                org.bytedeco.pytorch.distributed.Work w = pg.allreduce(partial);
                if (w != null && !w.isNull()) w._wait();
            } catch (Throwable t) { t.printStackTrace(); }

            System.out.println("[rank " + rank + "] tp    " + got.reshape(-1).narrow(0, 0, 8));
            System.out.println("[rank " + rank + "] manual" + partial.reshape(-1).narrow(0, 0, 8));
            System.out.println("[rank " + rank + "] want  " + want.reshape(-1).narrow(0, 0, 8));
            System.out.println("[rank " + rank + "] ctx slice " + myCtx.reshape(-1).narrow(0, 0, 6));
        }
    }

    private static Tensor buildInput3D(int rows, int seq, int cols) {
        Tensor x = org.bytedeco.pytorch.global.torch.zeros(new long[]{rows, seq, cols});
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < seq; j++) {
                for (int k = 0; k < cols; k++) {
                    x.narrow(0, i, 1).narrow(1, j, 1).narrow(2, k, 1)
                            .fill_(new Scalar((double) ((i * 13 + j * 7 + k * 3) % 11)));
                }
            }
        }
        return x;
    }
}
