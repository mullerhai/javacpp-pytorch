/*
 * Probes the MPS bf16 story: a 3B VL checkpoint in bf16 occupies ~7.8 GB.
 * If the MPS backend silently upcasts bf16 to fp32 the footprint doubles to
 * ~15.5 GB — more than a 16 GB machine can hold with the OS and the
 * activations. This prints the effective dtype and the resident bytes.
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;

public class MpsDtypeProbe {

    public static void main(String[] args) throws Exception {
        String dev = args.length > 0 ? args[0] : "mps";
        org.bytedeco.pytorch.Device d = "mps".equals(dev)
                ? new org.bytedeco.pytorch.Device(org.bytedeco.pytorch.global.torch.kMPS())
                : new org.bytedeco.pytorch.Device(org.bytedeco.pytorch.global.torch.kCPU());

        System.out.println("device = " + dev);

        // A small bf16 matrix.
        float[] src = new float[1024 * 1024];
        for (int i = 0; i < src.length; i++) src[i] = i % 97;
        Tensor bf16 = Tensor.create(src, 1024, 1024)
                .to(org.bytedeco.pytorch.global.torch.ScalarType.BFloat16);
        System.out.println("before .to(device): dtype=" + bf16.scalar_type()
                + " elsize=" + bf16.element_size());

        try {
            Tensor on = org.bytedeco.pytorch.llm.transformers.utils.T.to(bf16, d);
            System.out.println("after  .to(device): dtype=" + on.scalar_type()
                    + " elsize=" + on.element_size()
                    + " device=" + on.device());
        } catch (Throwable t) {
            System.out.println("bf16 .to(" + dev + ") FAILED: " + t);
        }

        // fp16 for comparison.
        try {
            Tensor h = org.bytedeco.pytorch.llm.transformers.utils.T.to(
                    Tensor.create(src, 1024, 1024)
                            .to(org.bytedeco.pytorch.global.torch.ScalarType.Half), d);
            System.out.println("fp16 on " + dev + ": dtype=" + h.scalar_type()
                    + " elsize=" + h.element_size());
        } catch (Throwable t) {
            System.out.println("fp16 .to(" + dev + ") FAILED: " + t);
        }

        // The real question: does an MPS matmul on bf16 work, and does it
        // silently upcast?
        try {
            Tensor a = org.bytedeco.pytorch.llm.transformers.utils.T.to(
                    Tensor.create(src, 1024, 1024)
                            .to(org.bytedeco.pytorch.global.torch.ScalarType.BFloat16), d);
            long t0 = System.currentTimeMillis();
            Tensor c = a.matmul(a);
            System.out.println("bf16 matmul on " + dev + ": ok in "
                    + (System.currentTimeMillis() - t0) + " ms"
                    + "  out dtype=" + c.scalar_type());
        } catch (Throwable t) {
            System.out.println("bf16 matmul on " + dev + " FAILED: " + t);
        }
    }
}
