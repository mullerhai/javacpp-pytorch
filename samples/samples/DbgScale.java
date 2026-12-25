package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;

/** Single-process check of mul_ vs div_ by a Scalar, and softmax behaviour. */
public final class DbgScale {
    public static void main(String[] args) {
        Tensor t = org.bytedeco.pytorch.global.torch.rand(new long[]{4, 8});
        Tensor a = t.mul(new Scalar(0.35355339));
        Tensor b = t.div(new Scalar(0.35355339));
        System.out.println("mul_/div_ maxdiff = " + diff(a, b));

        Tensor s1 = t.clone();
        s1.mul_(new Scalar(0.35355339));
        Tensor s2 = t.clone();
        s2.div_(new Scalar(0.35355339));
        System.out.println("inplace mul_/div_ maxdiff = " + diff(s1, s2));

        // softmax over last dim
        Tensor sm1 = s1.softmax(-1);
        Tensor sm2 = s2.softmax(-1);
        System.out.println("softmax maxdiff = " + diff(sm1, sm2));

        // non-contiguous matmul sanity
        Tensor q = org.bytedeco.pytorch.global.torch.rand(new long[]{2, 3, 5, 4});
        Tensor k = org.bytedeco.pytorch.global.torch.rand(new long[]{2, 3, 5, 4});
        Tensor sc = org.bytedeco.pytorch.global.torch.matmul(q, k.transpose(-2, -1));
        System.out.println("scores shape " + sc.sizes());

        // split vs whole matmul consistency: split heads
        Tensor qh = q.narrow(1, 0, 1).contiguous().clone();
        Tensor kh = k.narrow(1, 0, 1).contiguous().clone();
        Tensor sch = org.bytedeco.pytorch.global.torch.matmul(qh, kh.transpose(-2, -1));
        System.out.println("head-split matmul maxdiff = " + diff(sc.narrow(1, 0, 1), sch));
    }

    private static double diff(Tensor a, Tensor b) {
        long n = a.numel();
        double worst = 0;
        for (long i = 0; i < n; i++) {
            double d = Math.abs(a.get(i).item_double() - b.get(i).item_double());
            if (d > worst) worst = d;
        }
        return worst;
    }
}
