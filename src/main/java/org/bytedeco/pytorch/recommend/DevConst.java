/*
 * 设备安全的常量张量工具。
 *
 * <p><b>为什么需要这一层</b>：libtorch 里 {@code torch.ones} / {@code torch.zeros} /
 * {@code torch.arange} / {@code torch.full} 等常量创建函数<b>默认在 CPU 上</b>分配张量。
 * 在 CPU 模式下这完全无害（参数和激活都在 CPU），
 * 但切到 Apple Silicon 的 MPS 后就会出现
 * {@code "Passed CPU tensor to MPS op"} /
 * {@code "Expected all tensors to be on the same device, but found at least two devices"}。
 *
 * <p>这类割裂在推荐模型里非常常见：几乎每个「序列 + 掩码 + 位置编码」的模块
 * 都会在 forward 里造一个 {@code arange} / {@code ones} 掩码。</p>
 *
 * <p>本类提供「跟随参考张量设备」的常量创建方法，
 * 用法是把原来的 {@code torch.ones(shape, opts)} 换成
 * {@code DevConst.ones(ref, shape)}。</p>
 */
package org.bytedeco.pytorch.recommend;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

public final class DevConst {

    private DevConst() { }

    /** 参考张量所在设备；取不到时返回 null（调用方按 CPU 处理）。 */
    public static Device deviceOf(Tensor ref) {
        if (ref == null || ref.isNull() || !ref.defined()) return null;
        try {
            return ref.device();
        } catch (Throwable t) {
            return null;
        }
    }

    /** 把常量张量搬到参考张量的设备（同设备时原样返回）。 */
    public static Tensor align(Tensor ref, Tensor c) {
        if (c == null || c.isNull()) return c;
        try {
            Device rd = deviceOf(ref);
            Device cd = deviceOf(c);
            if (rd == null || cd == null) return c;
            if (rd.is_mps() == cd.is_mps() && rd.is_cuda() == cd.is_cuda()) return c;
            return c.to(rd, c.scalar_type());
        } catch (Throwable t) {
            return c;
        }
    }

    /** 全 1 张量，跟随参考张量设备。 */
    public static Tensor ones(Tensor ref, long... shape) {
        return align(ref, torch.ones(shape,
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float))));
    }

    /** 全 1 张量（指定 dtype），跟随参考张量设备。 */
    public static Tensor ones(Tensor ref, ScalarType dtype, long... shape) {
        return align(ref, torch.ones(shape,
                new TensorOptions().dtype(new ScalarTypeOptional(dtype))));
    }

    /** 全 0 张量，跟随参考张量设备。 */
    public static Tensor zeros(Tensor ref, long... shape) {
        return align(ref, torch.zeros(shape,
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float))));
    }

    /** 全 0 张量（指定 dtype），跟随参考张量设备。 */
    public static Tensor zeros(Tensor ref, ScalarType dtype, long... shape) {
        return align(ref, torch.zeros(shape,
                new TensorOptions().dtype(new ScalarTypeOptional(dtype))));
    }

    /** 等差序列 [0, end)，跟随参考张量设备。 */
    public static Tensor arange(Tensor ref, long end) {
        return align(ref, torch.arange(new Scalar(end),
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long))));
    }

    /** 等差序列 [0, end)（指定 dtype），跟随参考张量设备。 */
    public static Tensor arange(Tensor ref, ScalarType dtype, long end) {
        return align(ref, torch.arange(new Scalar(end),
                new TensorOptions().dtype(new ScalarTypeOptional(dtype))));
    }

    /** 全 1 张量（按给定 device 字符串），供构造期使用。 */
    public static Tensor onesOn(String device, ScalarType dtype, long... shape) {
        Tensor t = torch.ones(shape, new TensorOptions().dtype(new ScalarTypeOptional(dtype)));
        return toDevice(t, device, dtype);
    }

    /** 全 0 张量（按给定 device 字符串），供构造期使用。 */
    public static Tensor zerosOn(String device, ScalarType dtype, long... shape) {
        Tensor t = torch.zeros(shape, new TensorOptions().dtype(new ScalarTypeOptional(dtype)));
        return toDevice(t, device, dtype);
    }

    /** 按给定 device 字符串搬运张量。 */
    public static Tensor toDevice(Tensor t, String device, ScalarType dtype) {
        if (t == null || t.isNull()) return t;
        if (device == null || "cpu".equals(device)) return t;
        try {
            return t.to(new Device(device), dtype);
        } catch (Throwable e) {
            return t;
        }
    }

    /** 按给定 Device 搬运张量（dtype 保持不变）。 */
    public static Tensor toDevice(Tensor t, Device dev, ScalarType dtype) {
        if (t == null || t.isNull() || dev == null) return t;
        try {
            Device td = deviceOf(t);
            if (td != null && td.is_mps() == dev.is_mps() && td.is_cuda() == dev.is_cuda()) {
                return t;
            }
            return t.to(dev, dtype == null ? t.scalar_type() : dtype);
        } catch (Throwable e) {
            return t;
        }
    }
}
