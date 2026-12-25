package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.Tensor;

/** 2-rank probe: print the TP attention output vs the dense reference. */
public final class DbgAttn4 {
    public static void main(String[] args) throws Exception {
        int rank = Integer.parseInt(args[0]);
        int worldSize = Integer.parseInt(args[1]);
        String storePath = args[2];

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

            long hidden = 32, heads = 4, headDim = 8;
            long localHeads = heads / worldSize, localBlock = localHeads * headDim;
            long globalBlock = heads * headDim;

            org.bytedeco.pytorch.global.torch.manual_seed(4242L);
            org.bytedeco.pytorch.distributed.MegatronTensorParallel.TensorParallelAttention attn =
                    new org.bytedeco.pytorch.distributed.MegatronTensorParallel.TensorParallelAttention(
                            hidden, (int) heads, pg, rank, worldSize);

            org.bytedeco.pytorch.global.torch.manual_seed(4242L);
            org.bytedeco.pytorch.nn.modules.LinearImpl refQkv =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(
                            new org.bytedeco.pytorch.nn.options.LinearOptions(hidden, 3 * hidden).bias(false));
            org.bytedeco.pytorch.nn.modules.LinearImpl refWo =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(
                            new org.bytedeco.pytorch.nn.options.LinearOptions(hidden, hidden).bias(false));

            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                Tensor refQkvW = refQkv.weight().detach();
                Tensor tpQkvW = attn.qkv().localLinear().weight();
                for (int gseg = 0; gseg < 3; gseg++) {
                    tpQkvW.narrow(0, gseg * localBlock, localBlock)
                            .copy_(refQkvW.narrow(0, gseg * globalBlock + rank * localBlock, localBlock));
                }
                Tensor refWoW = refWo.weight().detach();
                Tensor tpWoW = attn.outputProjection().localLinear().weight();
                tpWoW.copy_(refWoW.narrow(1, rank * localBlock, localBlock));
            }

            Tensor x = org.bytedeco.pytorch.global.torch.ones(new long[]{1, 2, hidden});
            Tensor got = attn.forward(x);

            // dense reference
            Tensor qkvOut = refQkv.forward(x);
            Tensor q = qkvOut.narrow(-1, 0, globalBlock).reshape(1, 2, heads, headDim).transpose(1, 2);
            Tensor k = qkvOut.narrow(-1, globalBlock, globalBlock).reshape(1, 2, heads, headDim).transpose(1, 2);
            Tensor v = qkvOut.narrow(-1, 2 * globalBlock, globalBlock).reshape(1, 2, heads, headDim).transpose(1, 2);
            Tensor scores = org.bytedeco.pytorch.global.torch.matmul(q, k.transpose(-2, -1))
                    .mul_(new org.bytedeco.pytorch.Scalar(1.0 / Math.sqrt(headDim)));
            Tensor ctx = org.bytedeco.pytorch.global.torch.matmul(scores.softmax(-1), v)
                    .transpose(1, 2).reshape(1, 2, globalBlock);
            Tensor want = refWo.forward(ctx);

            System.out.println("[rank " + rank + "] got  = " + got.reshape(-1).narrow(0, 0, 6));
            System.out.println("[rank " + rank + "] want = " + want.reshape(-1).narrow(0, 0, 6));

            // also print the ctx (before Wo) for local vs global
            Tensor localCtx = null;
        }
    }
}
