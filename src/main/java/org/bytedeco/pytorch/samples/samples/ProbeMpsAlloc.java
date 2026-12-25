package org.bytedeco.pytorch.samples.samples;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/** Probe: streaming design — from_blob(target=device) + Parameter.set_data rebinding. */
public class ProbeMpsAlloc {
    static org.bytedeco.pytorch.Device mps() {
        return new org.bytedeco.pytorch.Device(torch.kMPS(), (byte) 0);
    }

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.Device mps = mps();

        // (1) from_blob over an MMAP'd region with target_device=mps — verify VALUES.
        try {
            Path p = Path.of("/tmp/probe_blob.bin");
            byte[] raw = new byte[4 * 8 * 4];
            ByteBuffer be = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < 32; i++) be.putFloat(i + 1.0f);
            Files.write(p, raw);
            try (FileChannel ch = FileChannel.open(p, StandardOpenOption.READ)) {
                MappedByteBuffer mb = ch.map(FileChannel.MapMode.READ_ONLY, 0, raw.length);
                mb.order(ByteOrder.LITTLE_ENDIAN);
                BytePointer ptr = new BytePointer(mb);
                TensorOptions o = new TensorOptions(torch.ScalarType.Float);
                org.bytedeco.pytorch.Tensor t = torch.from_blob(
                        ptr, new long[]{4, 8}, (org.bytedeco.pytorch.PointerConsumer) null, o,
                        new DeviceOptional(mps));
                t.retainReference();
                System.out.println("(1) from_blob(mmap,target=mps) dev=" + t.device().type()
                        + " first=" + t.flatten().get(0).item().toFloat()
                        + " last=" + t.flatten().get(31).item().toFloat());
            }
        } catch (Throwable t) {
            System.out.println("(1) FAILED: " + t);
        }

        // (2) Module Parameter.set_data(mpsTensor) — CPU param rebinding
        try {
            org.bytedeco.pytorch.nn.modules.LinearImpl lin =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(
                            new org.bytedeco.pytorch.nn.options.LinearOptions(8, 4).bias(false));
            System.out.println("(2a) before: dev=" + lin.weight().device().type()
                    + " dtype=" + lin.weight().scalar_type().intern());
            org.bytedeco.pytorch.Tensor mpsW = torch.ones(new long[]{4, 8},
                    new TensorOptions(torch.ScalarType.Float).device(new DeviceOptional(mps)));
            lin.weight().set_data(mpsW);
            System.out.println("(2b) after set_data: dev=" + lin.weight().device().type()
                    + " dtype=" + lin.weight().scalar_type().intern());
            org.bytedeco.pytorch.Tensor out = lin.forward(torch.ones(new long[]{1, 8}));
            System.out.println("(2c) forward dev=" + out.device().type()
                    + " val=" + out.get(0).item().toFloat());
        } catch (Throwable t) {
            System.out.println("(2) FAILED: " + t);
        }

        // (3) default dtype bf16 + Linear + set_data from an MPS bf16 tensor
        try {
            org.bytedeco.pytorch.TypeMeta tm = new org.bytedeco.pytorch.TypeMeta();
            tm.put(torch.kBFloat16());
            org.bytedeco.pytorch.TypeMeta old = torch.get_default_dtype();
            torch.set_default_dtype(tm);
            org.bytedeco.pytorch.nn.modules.LinearImpl lin =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(
                            new org.bytedeco.pytorch.nn.options.LinearOptions(8, 4).bias(false));
            torch.set_default_dtype(old);
            System.out.println("(3a) bf16 Linear weight dtype="
                    + lin.weight().scalar_type().intern()
                    + " dev=" + lin.weight().device().type());
            org.bytedeco.pytorch.Tensor mpsW = torch.ones(new long[]{4, 8},
                    new TensorOptions(torch.ScalarType.BFloat16).device(new DeviceOptional(mps)));
            lin.weight().set_data(mpsW);
            System.out.println("(3b) after set_data dev=" + lin.weight().device().type()
                    + " dtype=" + lin.weight().scalar_type().intern());
        } catch (Throwable t) {
            System.out.println("(3) FAILED: " + t);
        }

        // (4) named_parameters sees the rebound tensor?
        try {
            org.bytedeco.pytorch.nn.modules.LinearImpl lin =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(
                            new org.bytedeco.pytorch.nn.options.LinearOptions(8, 4).bias(false));
            org.bytedeco.pytorch.Tensor mpsW = torch.ones(new long[]{4, 8},
                    new TensorOptions(torch.ScalarType.Float).device(new DeviceOptional(mps)));
            lin.weight().set_data(mpsW);
            org.bytedeco.pytorch.StringTensorDict d = lin.named_parameters(true);
            System.out.println("(4) named_parameters n=" + d.size()
                    + " dev=" + d.get(0).value().device().type()
                    + " key=" + d.get(0).key().getString());
        } catch (Throwable t) {
            System.out.println("(4) FAILED: " + t);
        }
    }
}
