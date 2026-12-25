/*
 * 探针：常量张量 scalar_type() 的真实返回值。
 *
 * 背景：生成的常量表 dtype 全是 0（at::kByte / uint8），
 * data_size = numel * 1（bf16 应该是 numel * 2），
 * 运行期报 "Failed to create function state object for: rms_norm_uchar"。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

public final class ScalarTypeProbe2 {

    private static void show(String tag, Tensor t) {
        torch.ScalarType st;
        try {
            st = t.scalar_type();
        } catch (Throwable e) {
            System.out.println("  " + tag + ": scalar_type() 抛异常 " + e);
            return;
        }
        System.out.println("  " + tag + ": st=" + st
                + " class=" + (st == null ? "null" : st.getClass().getName())
                + " isNull=" + (st == null ? "-" : String.valueOf(st == null))
                + " value=" + (st == null ? "-" : String.valueOf(st.value))
                + " numel=" + t.numel()
                + " nbytes(numel*2)=" + (t.numel() * 2));
    }

    public static void main(String[] args) {
        Device mps = new Device(torch.DeviceType.MPS);
        TensorOptions bf = new TensorOptions(torch.kBFloat16());
        TensorOptions bfMps = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(mps));

        Tensor a = torch.zeros(new long[]{4}, bf);
        System.out.println("=== CPU bf16 ===");
        show("cpu bf16", a);

        Tensor b = torch.zeros(new long[]{4}, bfMps);
        System.out.println("=== MPS bf16 ===");
        show("mps bf16", b);
        System.out.println("=== MPS bf16 .cpu() ===");
        show("mps->cpu", b.cpu());

        System.out.println("=== dtypeCode 映射验证 ===");
        // InductorCodegen.dtypeCode(BFLOAT16) 应该是 15
        System.out.println("  InductorCodegen.dtypeCode(BFLOAT16) = "
                + InductorCodegen.dtypeCode(
                        org.bytedeco.pytorch.inductor.InductorIr.DType.BFLOAT16));
        System.out.println("  InductorGraphCapture.dtypeOf(BFloat16) = "
                + org.bytedeco.pytorch.inductor.InductorGraphCapture
                        .dtypeOf(torch.ScalarType.BFloat16));
        System.out.println("  elementWidth(BFloat16) = "
                + org.bytedeco.pytorch.inductor.InductorGraphCapture
                        .elementWidth(torch.ScalarType.BFloat16));
    }
}
