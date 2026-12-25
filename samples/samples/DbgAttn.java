package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;

/** Debug the TP attention shape flow. */
public final class DbgAttn {
    public static void main(String[] args) {
        long b = 4, s = 32, hidden = 32, heads = 4;
        long headDim = hidden / heads;
        long localHeads = heads / 2;
        long d = localHeads * headDim;
        System.out.println("b=" + b + " s=" + s + " hidden=" + hidden
                + " headDim=" + headDim + " localHeads=" + localHeads + " d=" + d);

        Tensor x = org.bytedeco.pytorch.global.torch.zeros(new long[]{b, s, hidden});
        System.out.println("x shape dim=" + x.dim() + " sizes=" + x.sizes());
        System.out.println("x.sizes().get(0)=" + x.sizes().get(0) + " get(1)=" + x.sizes().get(1));

        Tensor qkv = org.bytedeco.pytorch.global.torch.zeros(new long[]{b, s, localHeads * headDim * 3});
        System.out.println("qkv numel=" + qkv.numel());
        Tensor q = qkv.narrow(-1, 0, d);
        System.out.println("q numel=" + q.numel() + " dim=" + q.dim());
        try {
            Tensor r = q.reshape(b, s, localHeads, headDim);
            System.out.println("reshape ok numel=" + r.numel());
        } catch (Throwable t) {
            System.out.println("reshape FAILED: " + t.getMessage());
        }
        try {
            Tensor q2 = qkv.narrow(-1, 0, d);
            Tensor r2 = q2.reshape(new long[]{b, s, localHeads, headDim});
            System.out.println("reshape via array ok numel=" + r2.numel());
        } catch (Throwable t) {
            System.out.println("reshape via array FAILED: " + t.getMessage());
        }
    }
}
