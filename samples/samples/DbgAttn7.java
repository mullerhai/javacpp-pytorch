package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;

/** Compares the TP-local attention context against the global reference slice. */
public final class DbgAttn7 {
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
            long d = localHeads * headDim;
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
            long b = BATCH, s = SEQ;

            // Global reference ctx
            Tensor qkvOut = refQkv.forward(x);
            Tensor q = qkvOut.narrow(-1, 0, HEADS * headDim).reshape(b, s, HEADS, headDim).transpose(1, 2);
            Tensor k = qkvOut.narrow(-1, HEADS * headDim, HEADS * headDim).reshape(b, s, HEADS, headDim).transpose(1, 2);
            Tensor v = qkvOut.narrow(-1, 2 * HEADS * headDim, HEADS * headDim).reshape(b, s, HEADS, headDim).transpose(1, 2);
            Tensor scores = org.bytedeco.pytorch.global.torch.matmul(q, k.transpose(-2, -1))
                    .mul_(new Scalar(1.0 / Math.sqrt(headDim)));
            Tensor gctx = org.bytedeco.pytorch.global.torch.matmul(scores.softmax(-1), v)
                    .transpose(1, 2).reshape(b, s, HEADS * headDim);

            // Local ctx, computed exactly like TensorParallelAttention does
            Tensor lqkv = attn.qkv().localLinear().forward(x);
            Tensor lq = lqkv.narrow(-1, 0, d).reshape(b, s, localHeads, headDim).transpose(1, 2);
            Tensor lk = lqkv.narrow(-1, d, d).reshape(b, s, localHeads, headDim).transpose(1, 2);
            Tensor lv = lqkv.narrow(-1, 2 * d, d).reshape(b, s, localHeads, headDim).transpose(1, 2);
            Tensor lscores = org.bytedeco.pytorch.global.torch.matmul(lq, lk.transpose(-2, -1))
                    .div_(new Scalar(1.0 / Math.sqrt(headDim)));
            Tensor lctx = org.bytedeco.pytorch.global.torch.matmul(lscores.softmax(-1), lv)
                    .transpose(1, 2).reshape(b, s, d);

            Tensor myCtx = gctx.narrow(-1, rank * d, d);

            System.out.println("[rank " + rank + "] localCtx " + lctx.reshape(-1).narrow(0, 0, 8));
            System.out.println("[rank " + rank + "] myCtx   " + myCtx.reshape(-1).narrow(0, 0, 8));
            System.out.println("[rank " + rank + "] diff    " + maxAbsDiff(lctx, myCtx));

            // Also check the local qkv against the global qkv segments
            System.out.println("[rank " + rank + "] lqkvQ   " + lqkv.narrow(-1, 0, d).reshape(-1).narrow(0, 0, 4));
            System.out.println("[rank " + rank + "] glbQ    " + qkvOut.narrow(-1, rank * d, d).reshape(-1).narrow(0, 0, 4));
            System.out.println("[rank " + rank + "] lqkvK   " + lqkv.narrow(-1, d, d).reshape(-1).narrow(0, 0, 4));
            System.out.println("[rank " + rank + "] glbK    " + qkvOut.narrow(-1, HEADS*headDim + rank*d, d).reshape(-1).narrow(0, 0, 4));
        }
    }

    private static double maxAbsDiff(Tensor a, Tensor b) {
        long n = a.numel();
        double worst = 0.0;
        Tensor af = a.detach().reshape(-1);
        Tensor bf = b.detach().reshape(-1);
        for (long i = 0; i < n; i++) {
            double x = Math.abs(af.get(i).item_double() - bf.get(i).item_double());
            if (x > worst) worst = x;
        }
        return worst;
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
