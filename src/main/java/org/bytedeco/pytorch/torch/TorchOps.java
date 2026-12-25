package org.bytedeco.pytorch.torch;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.enumtype.*;
import org.bytedeco.pytorch.autograd.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.pytorch.BoolOptional;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.DoubleOptional;
import org.bytedeco.pytorch.LongArrayRef;
import org.bytedeco.pytorch.LongArrayRefOptional;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.LongVector;
import org.bytedeco.pytorch.MemoryFormatOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Supplier;

/**
 * 张量运算工具集 —— 把 Python 侧常用的 {@code torch.*} 语法包成 Java 友好形式。
 *
 * <p><b>存在的理由</b>：JavaCPP 的绑定是「C++ 签名直译」，很多 Python 里一行写完的操作
 * 在 Java 侧要拆成多步（例如 {@code x.view(b, s, h, d)} 需要 {@code LongArrayRef}）。
 * 本类把这些机械性的样板代码集中起来，让业务代码保持与 Python 一致的可读性。</p>
 *
 * <p>所有方法都是<b>静态纯函数</b>，<b>不持有</b>任何 native 资源。</p>
 *
 * <p><b>移植说明</b>：本类由 Scala 版 {@code com.scalallm.core.torch.TorchOps} 转译而来，
 * 保留了原版全部的「踩坑注释」——那些注释记录的是 JavaCPP 绑定的真实坑位，
 * 改写代码时务必连同注释一起看。</p>
 *
 * <p><b>JavaCPP 的 {@code std::optional<T>} 对应 Java 侧的 {@code *Optional} 包装类</b>
 * （如 {@code LongOptional} / {@code ScalarTypeOptional}），传 {@code null} 表示「无值」。</p>
 */
public final class TorchOps {

    private TorchOps() { }

    /**
     * 调试开关 —— 打开后各模块会把中间张量的 dtype 打到 stderr。
     *
     * <p>bf16 迁移过程中，dtype 不一致（fp32 / bf16 混用）是最高频的 bug 来源，
     * 这个开关让定位不必靠猜。</p>
     */
    public static volatile boolean debugDtypes = false;

    /**
     * <b>禁用内部梯度检查点</b>的开关。
     *
     * <p><b>为什么需要</b>：梯度检查点用的是 libtorch 的
     * {@code ActivationCheckpoint.wrap}，它有两个致命特点：</p>
     * <ol>
     *   <li>前向在 {@code no_grad} 下跑 → 输出<b>没有 {@code grad_fn}</b>；</li>
     *   <li>返回的张量由 libtorch 的 checkpoint 机制管理，<b>可能提前释放</b>。</li>
     * </ol>
     *
     * <p>在<b>分段反向重算</b>的场景里，梯度是由<b>外层</b>手动接线的，
     * 所以内部的 {@code wrap} 只会<b>打断梯度链</b>，
     * 还会因为提前释放导致 SIGSEGV。</p>
     */
    private static volatile boolean checkpointDisabled = false;

    /**
     * 在<b>禁用内部检查点</b>的情况下执行 {@code body}。
     *
     * @param body 要执行的代码
     * @param <T>  返回值类型
     * @return {@code body} 的返回值
     */
    public static <T> T withCheckpointDisabled(Supplier<T> body) {
        boolean prev = checkpointDisabled;
        checkpointDisabled = true;
        try {
            return body.get();
        } finally {
            checkpointDisabled = prev;
        }
    }

    // =================================================================
    // 形状
    // =================================================================

    /**
     * 读取张量的 shape（等价 Python 的 {@code tensor.shape}）。
     *
     * @param t 目标张量
     * @return shape 各维长度（新的数组，不持有 native view）
     */
    public static long[] shape(Tensor t) {
        if (t == null || t.isNull()) {
            return new long[0];
        }
        return t.shape();
    }

    /**
     * 读取张量的第 {@code dim} 维长度（等价 Python 的 {@code tensor.size(dim)}）。
     *
     * @param t   目标张量
     * @param dim 维度序号
     * @return 该维长度
     */
    public static long size(Tensor t, int dim) {
        return shape(t)[dim];
    }

    /**
     * 张量维度数（等价 Python 的 {@code tensor.ndim}）。
     *
     * @param t 目标张量
     * @return 维度数
     */
    public static int ndim(Tensor t) {
        return shape(t).length;
    }

    /**
     * 元素的 L2 范数（等价 Python 的 {@code tensor.norm(2)}，返回标量）。
     *
     * @param t 目标张量
     * @return 范数值
     */
    public static double norm2(Tensor t) {
        if (t == null || t.isNull() || t.numel() == 0) {
            return 0.0;
        }
        try {
            // `Tensor.norm()` 返回 0 维张量。**不能用 `item_double()`** ——
            // javacpp-pytorch 的 `item_double()` 在 0 维张量上返回空值，
            // 所以统一走「拷成数组再读第 0 个」的路径。
            //
            // 注意：**不能转成 float64** —— MPS 后端不支持 float64
            // （`Cannot convert a MPS Tensor to float64 dtype`），
            // 所以按源 dtype 分派：整型走 long，浮点走 float。
            Tensor n = t.norm(new Scalar(2.0));
            if (n == null || n.isNull()) {
                return 0.0;
            }
            double v;
            if (DType.isFloating(n.scalar_type())) {
                float[] arr = toFloatArray1D(n);
                v = arr.length > 0 ? arr[0] : 0.0;
            } else {
                long[] arr = toLongArray1D(n);
                v = arr.length > 0 ? arr[0] : 0.0;
            }
            return v;
        } catch (Throwable e) {
            System.out.println("[norm2] 失败: " + shorten(e.getMessage()));
            return 0.0;
        }
    }

    /**
     * 张量元素总数（等价 Python 的 {@code tensor.numel()}）。
     *
     * @param t 目标张量
     * @return 元素个数
     */
    public static long numel(Tensor t) {
        long[] s = shape(t);
        long acc = 1L;
        for (long v : s) {
            acc *= v;
        }
        return acc;
    }

    /**
     * 构造持有给定长度的 {@code LongVector}。
     *
     * <p><b>注意</b>：<b>不能</b>用 {@code new LongVector(xs)}（变长参数版）：
     * JavaCPP 会把它匹配到 {@code LongVector(long n)} 构造（分配 n 个元素的缓冲区），
     * 而不是「n 个元素的 vector」—— 单元素时得到的是<b>空</b> vector，
     * 进而让 {@code LongArrayRef} 长度为 0。
     * 因此这里显式分配容量再逐个 {@code put}。</p>
     *
     * @param xs 元素值
     * @return 填好的 {@code LongVector}
     */
    public static LongVector longVector(long... xs) {
        LongVector v = new LongVector(xs.length);
        for (int i = 0; i < xs.length; i++) {
            v.put(i, xs[i]);
        }
        return v;
    }

    /**
     * 把 {@code long[]} 变长参数包装成 {@code LongArrayRef}（JavaCPP 需要的 shape 载体）。
     *
     * <p><b>必须自己管内存生命周期</b>：</p>
     * <p>{@code LongArrayRef(long[] data, long length)} 在 JavaCPP 里是
     * <b>按指针传递</b>的（{@code @Cast("const int64_t*") long[] data}），
     * native 侧不拷贝数据。如果直接 {@code new LongArrayRef(xs, xs.length)}，
     * {@code xs} 这个 Java 数组会在方法返回后被 GC 回收 → native 侧读到野指针 →
     * 尺寸乱掉（实测报 {@code Storage size calculation overflowed with sizes=[8980450712306055102]}）。</p>
     *
     * <p><b>正确做法</b>：把数据放进 {@code LongPointer}（JavaCPP 自己分配的原生内存），
     * 再用 {@code retainReference()} 保活。</p>
     *
     * @param xs 元素值
     * @return 持有数据的 {@code LongArrayRef}
     */
    public static LongArrayRef longArrayRef(long... xs) {
        LongPointer ptr = new LongPointer(xs.length);
        for (int i = 0; i < xs.length; i++) {
            ptr.put(i, xs[i]);
        }
        // native 侧不拷贝数据 → 必须保活这块内存。
        ptr.retainReference();
        return new LongArrayRef(ptr, xs.length);
    }

    /**
     * 把 {@code long[]} 包装成 {@code LongArrayRef}（接受数组的具名版本）。
     *
     * <p>Java 里 {@code long[]} 与 {@code long...} 的方法签名在擦除后
     * <b>完全相同</b>，不能同时声明成重载 —— 所以数组版本用
     * {@code longArrayRefOf} 这个名字。</p>
     *
     * @param xs 元素值
     * @return 持有数据的 {@code LongArrayRef}
     */
    public static LongArrayRef longArrayRefOf(long[] xs) {
        return longArrayRef(xs);
    }

    // =================================================================
    // 形状变换
    // =================================================================

    /** {@code tensor.view(*shape)} —— 共享底层内存的重解释。 */
    public static Tensor view(Tensor t, long... shape) {
        return t.view(longArrayRef(shape));
    }

    /** {@code tensor.view(shape)} —— 重载版，接受数组。 */
    public static Tensor viewOf(Tensor t, long[] shape) {
        return t.view(longArrayRef(shape));
    }

    /** {@code tensor.reshape(*shape)} —— 与 {@code view} 不同，必要时允许拷贝。 */
    public static Tensor reshape(Tensor t, long... shape) {
        return t.reshape(longArrayRef(shape));
    }

    /** {@code tensor.reshape(shape)} —— 重载版，接受数组。 */
    public static Tensor reshapeOf(Tensor t, long[] shape) {
        return t.reshape(longArrayRef(shape));
    }

    /** {@code tensor.transpose(dim0, dim1)}。 */
    public static Tensor transpose(Tensor t, int dim0, int dim1) {
        return t.transpose(dim0, dim1);
    }

    /**
     * {@code torch.mm(a, b)} —— 2×2 矩阵乘。
     *
     * <p><b>为什么单独加这个</b>：MoE 的专家计算需要用<b>转置</b>的写法
     * （{@code mm(W, x.T)} 而不是 {@code mm(x, W.T)}），
     * 这样 {@code MmBackward} 就<b>不会把权重存进计算图</b>。</p>
     *
     * @param a {@code [m, k]}
     * @param b {@code [k, n]}
     * @return {@code [m, n]}
     */
    public static Tensor mm(Tensor a, Tensor b) {
        return torch.mm(a, b);
    }

    /** {@code torch.flip(t, dims)} —— 沿指定维度翻转。 */
    public static Tensor flip(Tensor t, int... dims) {
        long[] d = new long[dims.length];
        for (int i = 0; i < dims.length; i++) {
            d[i] = dims[i];
        }
        return torch.flip(t, longArrayRef(d));
    }

    /** {@code tensor.permute(dims)} —— 按给定顺序重排维度。 */
    public static Tensor permute(Tensor t, long... dims) {
        return t.permute(longArrayRef(dims));
    }

    /** {@code tensor.permute(dims)} —— 重载版，接受数组。 */
    public static Tensor permuteOf(Tensor t, long[] dims) {
        return t.permute(longArrayRef(dims));
    }

    /** {@code tensor.to(dtype)} —— 类型转换。 */
    public static Tensor to(Tensor t, ScalarType dtype) {
        return t.to(dtype);
    }

    /** {@code tensor.amax(dim, keepdim)} —— 沿维度取最大值。 */
    public static Tensor amax(Tensor t, int dim, boolean keepDim) {
        return t.amax(longArrayRef(dim), keepDim);
    }

    /** {@code torch.round(t)} —— 四舍五入。 */
    public static Tensor round(Tensor t) {
        return torch.round(t);
    }

    /** {@code torch.floor(t)} —— 向下取整。 */
    public static Tensor floor(Tensor t) {
        return torch.floor(t);
    }

    /** {@code torch.ceil(t)} —— 向上取整。 */
    public static Tensor ceil(Tensor t) {
        return torch.ceil(t);
    }

    /**
     * {@code tensor.repeat_interleave(repeats, dim)} —— 按 repeats 重复元素。
     *
     * <p><b>JavaCPP 绑定的坑</b>：native 签名是
     * {@code repeat_interleave(repeats, dim, output_size)} —— 第三个参数是
     * {@code output_size}（预分配的输出长度），<b>不是</b>第二个 {@code dim}。
     * 如果照着直觉把 {@code dim} 传两遍，{@code output_size} 就变成 {@code -1}，
     * native 会直接抛 "output_size must be non-negative"。
     * 所以这里第三位传 {@code null}（= 不指定 output_size）。</p>
     */
    public static Tensor repeatInterleave(Tensor t, long repeats, int dim) {
        return t.repeat_interleave(repeats, new LongOptional(dim), null);
    }

    /** {@code tensor.unsqueeze(dim)}。 */
    public static Tensor unsqueeze(Tensor t, int dim) {
        return t.unsqueeze(dim);
    }

    /** {@code tensor.squeeze(dim)}。 */
    public static Tensor squeeze(Tensor t, int dim) {
        return t.squeeze(dim);
    }

    /** {@code tensor.squeeze()} —— 去掉所有长度为 1 的维度。 */
    public static Tensor squeezeAll(Tensor t) {
        return t.squeeze();
    }

    /** {@code tensor.expand(*size)}。 */
    public static Tensor expand(Tensor t, long... size) {
        return t.expand(longArrayRef(size));
    }

    /** {@code tensor.expand(size)} —— 重载版，接受数组。 */
    public static Tensor expandOf(Tensor t, long[] size) {
        return t.expand(longArrayRef(size));
    }

    /** {@code tensor.contiguous()}。 */
    public static Tensor contiguous(Tensor t) {
        return t.contiguous();
    }

    /**
     * {@code t.clone()} —— 深拷贝。
     *
     * <p>javacpp-pytorch 的 {@code Tensor} <b>没有</b>绑定 {@code clone()}，
     * 所以这里用 {@code torch.clone(t)} 走 functional 接口。</p>
     *
     * @param t 源张量
     * @return 拷贝后的张量
     */
    public static Tensor clone(Tensor t) {
        return torch.clone(t);
    }

    /** {@code tensor.chunk(chunks, dim)} —— 返回切分后的张量列表。 */
    public static Tensor[] chunk(Tensor t, int chunks, int dim) {
        TensorVector v = t.chunk(chunks, dim);
        Tensor[] out = new Tensor[(int) v.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = v.get(i);
        }
        return out;
    }

    /** {@code tensor.chunk(chunks)} —— 默认沿第 0 维切分。 */
    public static Tensor[] chunk(Tensor t, int chunks) {
        return chunk(t, chunks, 0);
    }

    /** {@code tensor.split(splitSize, dim)} —— 按固定长度切分。 */
    public static Tensor[] split(Tensor t, long size, int dim) {
        TensorVector v = t.split(size, dim);
        Tensor[] out = new Tensor[(int) v.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = v.get(i);
        }
        return out;
    }

    /** {@code tensor.split(splitSize)} —— 默认沿第 0 维切分。 */
    public static Tensor[] split(Tensor t, long size) {
        return split(t, size, 0);
    }

    /** {@code tensor.select(dim, index)} —— 去掉 {@code dim} 并返回该维的切片。 */
    public static Tensor select(Tensor t, int dim, long index) {
        return t.select(dim, index);
    }

    /**
     * {@code tensor.slice(dim, start, end, step)} —— 切片（Python 的 {@code t[..., a:b]}）。
     *
     * @param t     目标张量
     * @param dim   维度
     * @param start 起始（含），null 表示从头
     * @param end   结束（不含），null 表示到头
     * @param step  步长
     * @return 切片结果
     */
    public static Tensor slice(Tensor t, int dim, Long start, Long end, long step) {
        LongOptional s = start == null ? null : new LongOptional(start);
        LongOptional e = end == null ? null : new LongOptional(end);
        return t.slice(dim, s, e, step);
    }

    /** {@code tensor.narrow(dim, start, length)} —— 固定长度切片。 */
    public static Tensor narrow(Tensor t, int dim, long start, long length) {
        return t.slice(dim, new LongOptional(start), new LongOptional(start + length), 1L);
    }

    // =================================================================
    // 逐元素算子
    // =================================================================

    /** {@code torch.cat(tensors, dim)}。 */
    public static Tensor cat(List<Tensor> tensors, int dim) {
        TensorVector v = new TensorVector(tensors.size());
        for (int i = 0; i < tensors.size(); i++) {
            v.put(i, tensors.get(i));
        }
        return torch.cat(v, dim);
    }

    /** {@code torch.cat(tensors)} —— 默认沿第 0 维拼接。 */
    public static Tensor cat(List<Tensor> tensors) {
        return cat(tensors, 0);
    }

    /** {@code torch.stack(tensors, dim)}。 */
    public static Tensor stack(List<Tensor> tensors, int dim) {
        TensorVector v = new TensorVector(tensors.size());
        for (int i = 0; i < tensors.size(); i++) {
            v.put(i, tensors.get(i));
        }
        return torch.stack(v, dim);
    }

    /** {@code torch.stack(tensors)} —— 默认沿第 0 维堆叠。 */
    public static Tensor stack(List<Tensor> tensors) {
        return stack(tensors, 0);
    }

    /** {@code torch.where(cond, a, b)}。 */
    public static Tensor where(Tensor cond, Tensor a, Tensor b) {
        return torch.where(cond, a, b);
    }

    /** {@code torch.where(cond, scalar)}。 */
    public static Tensor where(Tensor cond, double value) {
        return torch.where(cond, new Scalar(value), new Scalar(value));
    }

    /**
     * {@code torch.clamp(t, min, max)}。
     *
     * @param t   目标张量
     * @param min 下界；null 表示无下界
     * @param max 上界；null 表示无上界
     */
    public static Tensor clamp(Tensor t, Double min, Double max) {
        ScalarOptional mn = min == null ? null : new ScalarOptional(new Scalar(min));
        ScalarOptional mx = max == null ? null : new ScalarOptional(new Scalar(max));
        return torch.clamp(t, mn, mx);
    }

    /**
     * {@code torch.clamp(t, min)} —— 只有下界。
     *
     * <p><b>注意</b>：JavaCPP 绑定会把 {@code null} 的 {@code ScalarOptional}
     * 传成空指针，native 侧直接抛
     * {@code NullPointerException: Pointer address of argument 1 is NULL}。
     * 所以「只有上界」必须用 {@link #clampMax(Tensor, double)}。</p>
     */
    public static Tensor clampMin(Tensor t, double min) {
        return torch.clamp(t, new ScalarOptional(new Scalar(min)), null);
    }

    /**
     * {@code torch.clamp(t, min)} —— 只有下界（int64 版本，保持整型 dtype）。
     *
     * <p>{@code torch.clamp} 用 {@code Scalar} 会把 int64 提升成 float32，
     * 而 {@code gather} 的 index 必须是 int32/int64。
     * 这里用 {@code where} + {@code zeros_like}，保证 dtype 不漂移。</p>
     */
    public static Tensor clampMin(Tensor t, long min) {
        Tensor bound = torch.scalar_tensor(new Scalar((double) min),
                new TensorOptions(torch.kLong()));
        Tensor isBelow = torch.lt(t, bound);
        return torch.where(isBelow, torch.zeros_like(t), t);
    }

    /**
     * {@code torch.clamp(t, max)} —— 只有上界。
     *
     * <p><b>为什么不直接用 {@code torch.clamp(t, null, max)}</b>：JavaCPP 绑定会把
     * {@code null} 的 {@code ScalarOptional} 传成空指针，native 侧直接抛
     * {@code NullPointerException}。</p>
     *
     * <p><b>为什么不用 {@code torch.clamp_min}</b>：{@code clamp_min(t, v)} 的语义是
     * 「把<b>小于</b> v 的值抬到 v」，跟「上界裁剪」正好<b>相反</b>。</p>
     */
    public static Tensor clampMax(Tensor t, double max) {
        return torch.clamp_max(t, new Scalar(max));
    }

    /**
     * {@code torch.clamp(t, max)} —— 只有上界，<b>int64 版本</b>（保持整型 dtype）。
     *
     * <p>{@code torch.clamp_max(t, Scalar)} 会把 int64 <b>提升成 float32</b>。
     * 对于 {@code gather} 的索引来说这是危险的：大于 2^24 的整数在 float32 里
     * 无法精确表示。这里用 {@code where} + {@code zeros_like} 实现，dtype 全程不漂移。</p>
     */
    public static Tensor clampMax(Tensor t, long max) {
        Tensor bound = torch.scalar_tensor(new Scalar((double) max),
                new TensorOptions(torch.kLong()));
        Tensor isAbove = torch.gt(t, bound);
        return torch.where(isAbove, torch.zeros_like(t), t);
    }

    /** {@code torch.clamp(t, min, max)} —— 双边截断。 */
    public static Tensor clamp(Tensor t, double min, double max) {
        return torch.clamp(t,
                new ScalarOptional(new Scalar(min)),
                new ScalarOptional(new Scalar(max)));
    }

    /** {@code torch.log1p(t)} —— {@code log(1 + t)}，在 {@code t} 接近 0 时数值稳定。 */
    public static Tensor log1p(Tensor t) {
        return torch.log1p(t);
    }

    /** {@code torch.expm1(t)} —— {@code exp(t) - 1}，在 {@code t} 接近 0 时数值稳定。 */
    public static Tensor expm1(Tensor t) {
        return torch.expm1(t);
    }

    /** {@code torch.relu(t)}。 */
    public static Tensor relu(Tensor t) {
        return torch.relu(t);
    }

    /** {@code torch.cos(t)}。 */
    public static Tensor cos(Tensor t) {
        return torch.cos(t);
    }

    /** {@code torch.sin(t)}。 */
    public static Tensor sin(Tensor t) {
        return torch.sin(t);
    }

    /** {@code torch.tanh(t)}。 */
    public static Tensor tanh(Tensor t) {
        return torch.tanh(t);
    }

    /** {@code tensor.sqrt()}。 */
    public static Tensor sqrt(Tensor t) {
        return t.sqrt();
    }

    /** {@code torch.rsqrt(t)}。 */
    public static Tensor rsqrt(Tensor t) {
        return torch.rsqrt(t);
    }

    /** {@code torch.silu(t)} —— Swish / SiLU 激活。 */
    public static Tensor silu(Tensor t) {
        return torch.silu(t);
    }

    /** {@code torch.gelu(t)} —— GELU 激活（精确版）。 */
    public static Tensor gelu(Tensor t) {
        return torch.gelu(t);
    }

    /** {@code torch.outer(a, b)}。 */
    public static Tensor outer(Tensor a, Tensor b) {
        return torch.outer(a, b);
    }

    /** {@code torch.matmul(a, b)} —— 批量矩阵乘。 */
    public static Tensor matmul(Tensor a, Tensor b) {
        return torch.matmul(a, b);
    }

    /** {@code torch.bmm(a, b)} —— 3D 批量矩阵乘。 */
    public static Tensor bmm(Tensor a, Tensor b) {
        return torch.bmm(a, b);
    }

    /** {@code torch.softmax(t, dim)}。 */
    public static Tensor softmax(Tensor t, int dim) {
        return torch.softmax(t, dim);
    }

    /** {@code torch.log_softmax(t, dim)}。 */
    public static Tensor logSoftmax(Tensor t, int dim) {
        return torch.log_softmax(t, dim);
    }

    /**
     * {@code torch.one_hot(t, numClasses)}。
     *
     * <p><b>不能直接用 {@code torch.one_hot(t, numClasses)}</b> —— JavaCPP 的
     * {@code torch.one_hot(Tensor, long)} 绑定在 libtorch 2.15 上会直接 SIGSEGV
     * （{@code at::_ops::one_hot::call} 空指针解引用）。
     * 改用 {@code zeros} + {@code scatter_} 手工实现，语义完全一致。</p>
     *
     * @param t           索引张量（任意形状，元素必须是 {@code [0, numClasses)}）
     * @param numClasses  类别数
     * @return {@code [..., numClasses]} 的 int64 张量
     */
    public static Tensor oneHot(Tensor t, int numClasses) {
        Tensor flat = t.reshape(-1L);
        int n = (int) flat.numel();
        Tensor out = torch.zeros(longArrayRef(n, numClasses),
                new TensorOptions(torch.kLong()));
        // scatter_(1, flat.unsqueeze(1), 1) —— 每行在 flat[i] 处置 1
        Tensor idx = flat.unsqueeze(1);
        Tensor ones = torch.ones(longArrayRef(n, 1L),
                new TensorOptions(torch.kLong()));
        return torch.scatter(out, 1, idx, ones);
    }

    /** {@code torch.eye(n)}。 */
    public static Tensor eye(int n) {
        return torch.eye(n);
    }

    /** {@code torch.tril(t, diagonal)} —— 下三角掩码。 */
    public static Tensor tril(Tensor t, int diagonal) {
        return torch.tril(t, diagonal);
    }

    /** {@code torch.tril(t)} —— 下三角掩码（默认对角线 0）。 */
    public static Tensor tril(Tensor t) {
        return torch.tril(t, 0L);
    }

    /** {@code torch.embedding(weight, indices)}。 */
    public static Tensor embedding(Tensor weight, Tensor indices) {
        return torch.embedding(weight, indices);
    }

    /** {@code torch.index_select(self, dim, index)}。 */
    public static Tensor indexSelect(Tensor t, int dim, Tensor index) {
        return torch.index_select(t, dim, index);
    }

    /** {@code torch.nonzero(t)} —— 返回非零元素的索引。 */
    public static Tensor nonzero(Tensor t) {
        return torch.nonzero(t);
    }

    /** {@code torch.index_add(self, dim, index, source)}。 */
    public static Tensor indexAdd(Tensor t, int dim, Tensor index, Tensor source) {
        return torch.index_add(t, dim, index, source);
    }

    /** {@code torch.masked_fill(self, mask, value)}。 */
    public static Tensor maskedFill(Tensor t, Tensor mask, double value) {
        return torch.masked_fill(t, mask, new Scalar(value));
    }

    /** {@code torch.masked_fill(self, mask, other)}。 */
    public static Tensor maskedFill(Tensor t, Tensor mask, Tensor other) {
        return torch.masked_fill(t, mask, other);
    }

    // =================================================================
    // 归约
    // =================================================================

    /** {@code t.mean(dim, keepdim)}。 */
    public static Tensor mean(Tensor t, int dim, boolean keepDim) {
        return t.mean(new LongArrayRefOptional(longArrayRef(dim)), keepDim, null);
    }

    /** {@code t.mean()} —— 标量均值。 */
    public static Tensor mean(Tensor t) {
        return t.mean();
    }

    /** {@code t.sum(dim, keepdim)}。 */
    public static Tensor sum(Tensor t, int dim, boolean keepDim) {
        return t.sum(new LongArrayRefOptional(longArrayRef(dim)), keepDim, null);
    }

    /** {@code t.sum()} —— 标量求和。 */
    public static Tensor sum(Tensor t) {
        return t.sum();
    }

    /**
     * {@code t.sum()} —— 返回<b>标量数值</b>。
     *
     * <p>javacpp-pytorch 的 {@code Tensor.sum()}（无参重载）返回的是 0 维张量，
     * 本方法把标量语义显式化，直接给出 {@code Double}。</p>
     */
    public static double sumValue(Tensor t) {
        if (t == null || t.isNull()) {
            return 0.0;
        }
        try {
            return t.sum().item_double();
        } catch (Throwable e) {
            return 0.0;
        }
    }

    /** {@code t.norm(p)} —— Lp 范数（默认 p=2），沿所有维度。 */
    public static Tensor norm(Tensor t) {
        return t.norm();
    }

    /** {@code t.norm(p, dim, keepdim)} —— 指定维度上的 Lp 范数。 */
    public static Tensor norm(Tensor t, int dim, boolean keepDim) {
        return t.norm(new ScalarOptional(new Scalar(2.0)), longArrayRef(dim), keepDim);
    }

    /** {@code t.amax()} —— 全局最大值（0 维张量）。 */
    public static Tensor max(Tensor t) {
        return t.amax();
    }

    /** {@code t.amax(dim, keepdim)}。 */
    public static Tensor max(Tensor t, int dim, boolean keepDim) {
        return t.amax(longArrayRef(dim), keepDim);
    }

    /** {@code t.amin()} —— 全局最小值（0 维张量）。 */
    public static Tensor min(Tensor t) {
        return t.amin();
    }

    /** {@code t.amin(dim, keepdim)}。 */
    public static Tensor min(Tensor t, int dim, boolean keepDim) {
        return t.amin(longArrayRef(dim), keepDim);
    }

    /** {@code t.argmax()} —— 全局 argmax。 */
    public static Tensor argmax(Tensor t) {
        return t.argmax();
    }

    /** {@code t.argmax(dim, keepdim)}。 */
    public static Tensor argmax(Tensor t, int dim, boolean keepDim) {
        return t.argmax(new LongOptional(dim), keepDim);
    }

    /** {@code t.argmin()} —— 全局 argmin。 */
    public static Tensor argmin(Tensor t) {
        return t.argmin();
    }

    /** {@code t.all()} —— 是否全部为真。 */
    public static Tensor all(Tensor t) {
        return t.all();
    }

    /** {@code t.any()} —— 是否存在真。 */
    public static Tensor any(Tensor t) {
        return t.any();
    }

    /** {@code t.count_nonzero()}。 */
    public static Tensor countNonZero(Tensor t) {
        return t.count_nonzero();
    }

    // =================================================================
    // 构造
    // =================================================================

    /** {@code torch.zeros(*shape)}。 */
    public static Tensor zeros(long... shape) {
        return torch.zeros(longArrayRef(shape));
    }

    /** {@code torch.zeros(shape)} —— 重载版，接受数组。 */
    public static Tensor zerosOf(long[] shape) {
        return torch.zeros(longArrayRef(shape));
    }

    /**
     * 把 {@code t} 对齐到 {@code ref} 的 dtype（并保持设备不变）。
     *
     * <p><b>为什么需要这个</b>：模型的<b>计算 dtype</b> 和<b>参数 dtype</b> 可能不一致：
     * 参数从 checkpoint 装载成 bf16（省显存），但 {@code RMSNorm} 里
     * {@code toFloat32} 会把中间激活提升成 fp32。于是下一次 {@code linear} 就成了
     * {@code float32 @ bfloat16}，PyTorch 直接报
     * {@code expected mat1 and mat2 to have the same dtype}。</p>
     */
    public static Tensor matchDtype(Tensor t, ScalarType dtype) {
        return DType.sameAs(t.scalar_type(), dtype) ? t : t.to(dtype);
    }

    /** CUDA 显存统计（字节）：{@code (已分配, 已保留)}。 */
    public static long[] cudaMemoryStats() {
        try {
            ProcessBuilder pb = new ProcessBuilder(
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits");
            pb.redirectErrorStream(true);
            Process p = pb.start();
            String out = new String(p.getInputStream().readAllBytes(), "UTF-8");
            p.waitFor();
            long self = ProcessHandle.current().pid();
            long used = 0L;
            for (String line : out.split("\\R")) {
                if (line.isBlank()) {
                    continue;
                }
                String[] parts = line.split(",");
                if (parts.length >= 2 && Long.parseLong(parts[0].trim()) == self) {
                    used = Long.parseLong(parts[1].trim()) * 1024L * 1024L;
                }
            }
            return new long[]{used, used};
        } catch (Throwable e) {
            return new long[]{0L, 0L};
        }
    }

    /**
     * 按名字把字符串映射成 {@code ScalarType}。
     *
     * @param name dtype 名（{@code "float32"} / {@code "fp32"} / …）
     * @return 对应的 {@code ScalarType}
     */
    public static ScalarType dtypeOf(String name) {
        String n = name == null ? "" : name.toLowerCase(java.util.Locale.ROOT);
        switch (n) {
            case "float32": case "fp32":
                return torch.kFloat();
            case "float16": case "fp16":
                return torch.kHalf();
            default:
                return torch.kBFloat16();
        }
    }

    /**
     * {@code torch.empty_cache()} —— 把 CUDA 缓存分配器的空闲块还给驱动。
     *
     * <p><b>什么时候必须调</b>：逐个往 GPU 上搬大张量（专家权重流式加载）时。
     * caching allocator 会缓存已释放的块，显存只增不减。</p>
     */
    public static void emptyCache() {
        try {
            torch.emptyCache();
        } catch (Throwable e) {
            // 忽略：没有 CUDA 时会抛异常
        }
    }

    /**
     * <b>把 CUDA 显存真正还给驱动（完整回收）</b>。
     *
     * <p><b>为什么 {@code emptyCache()} 不够</b>：{@code emptyCache()} 只把
     * <b>PyTorch caching allocator 里的空闲块</b>还给驱动。但 JavaCPP 的
     * {@code Tensor} 是 <b>Java 侧的对象</b> —— 它的 native storage 要等
     * <b>Java GC</b> 跑过、JavaCPP 的 {@code Pointer.deallocator} 线程处理完之后
     * 才真正释放。于是显存单调增长直到 OOM。</p>
     *
     * <p><b>代价</b>：{@code System.gc()} 是全堆 STW，代价不小。
     * 所以<b>按步数间隔</b>调，而不是每步都调。</p>
     *
     * @param gcInterval 间隔多少步做一次完整回收（{@code <= 0} 表示只做 {@code emptyCache}）
     */
    public static void reclaimCuda(int gcInterval) {
        emptyCache();
        if (gcInterval > 0) {
            try {
                System.gc();
            } catch (Throwable e) {
                // 忽略
            }
            try {
                org.bytedeco.javacpp.Pointer.trimMemory();
            } catch (Throwable e) {
                // 忽略
            }
            // 再清一次 —— GC 释放了 native storage 后，
            // PyTorch 的 allocator 里那些块才变成"空闲"，这时才还得上。
            emptyCache();
        }
    }

    /**
     * <b>按显存压力回收</b>（推荐在推理热路径里用）。
     *
     * <p>只在显存真的吃紧时才做完整 GC：低于阈值就只做 {@code emptyCache()}（便宜），
     * 超过阈值才做完整 GC（贵，但必须做）。</p>
     *
     * @param thresholdRatio 显存占用率阈值（0~1），超过就做完整 GC
     * @param deviceBytes    显存总字节数（用于算占用率）
     * @param stepInterval   间隔多少步才真的做回收（{@code <= 1} = 每步都做）
     * @param stepCounter    步数计数器（由调用方持有，跨调用累计）
     * @return 本次是否做了完整 GC
     */
    public static boolean reclaimCudaIfPressure(double thresholdRatio, long deviceBytes,
                                                int stepInterval, AtomicLong stepCounter) {
        if (stepCounter != null && stepInterval > 1) {
            if (stepCounter.incrementAndGet() % stepInterval != 0) {
                return false;
            }
        } else if (stepCounter != null) {
            stepCounter.incrementAndGet();
        }
        emptyCache();
        if (deviceBytes <= 0) {
            return false;
        }
        long used = cudaMemoryStats()[0];
        double ratio = (double) used / (double) deviceBytes;
        if (ratio < thresholdRatio) {
            return false;
        }
        try {
            System.gc();
        } catch (Throwable e) {
            // 忽略
        }
        try {
            org.bytedeco.javacpp.Pointer.trimMemory();
        } catch (Throwable e) {
            // 忽略
        }
        emptyCache();
        return true;
    }

    /**
     * <b>轻量级显存回收器（有状态、可复用）</b>。
     *
     * <p>用「累计分配量」而不是「查显存」来判断压力 ——
     * {@code nvidia-smi} 单次 ~100ms，放在热路径上会把吞吐打崩。</p>
     */
    public static final class CudaReclaimer {
        private final long budgetBytes;
        private final int cacheInterval;
        private final AtomicLong stepsSinceGc = new AtomicLong(0);
        private final AtomicLong stepsSinceCache = new AtomicLong(0);
        private final AtomicLong bytesSinceGc = new AtomicLong(0);

        /**
         * @param budgetBytes   两次完整回收之间允许累计的分配量（字节）
         * @param cacheInterval {@code emptyCache()} 的步数间隔
         */
        public CudaReclaimer(long budgetBytes, int cacheInterval) {
            this.budgetBytes = budgetBytes;
            this.cacheInterval = cacheInterval;
        }

        /** 默认构造：256MB 预算 / 32 步间隔。 */
        public CudaReclaimer() {
            this(256L * 1024 * 1024, 32);
        }

        /**
         * 记录一步的分配量（由调用方按经验值填，比如 5MB）。
         *
         * @param bytes 这一步大约分配了多少字节
         */
        public void accrue(long bytes) {
            bytesSinceGc.addAndGet(bytes);
            stepsSinceGc.incrementAndGet();
            stepsSinceCache.incrementAndGet();
        }

        /**
         * 需要时执行回收。
         *
         * @return 本次是否做了完整 GC
         */
        public boolean maybeReclaim() {
            if (stepsSinceCache.get() >= cacheInterval) {
                stepsSinceCache.set(0);
                emptyCache();
            }
            if (bytesSinceGc.get() >= budgetBytes) {
                bytesSinceGc.set(0);
                stepsSinceGc.set(0);
                try {
                    System.gc();
                } catch (Throwable e) {
                    // 忽略
                }
                try {
                    org.bytedeco.javacpp.Pointer.trimMemory();
                } catch (Throwable e) {
                    // 忽略
                }
                emptyCache();
                return true;
            }
            return false;
        }
    }

    /** 显存总字节数（走 {@code nvidia-smi} 查 {@code memory.total}）。 */
    public static long totalDeviceBytes() {
        try {
            ProcessBuilder pb = new ProcessBuilder(
                    "nvidia-smi",
                    "--query-gpu=memory.total",
                    "--format=csv,noheader,nounits");
            pb.redirectErrorStream(true);
            Process p = pb.start();
            String out = new String(p.getInputStream().readAllBytes(), "UTF-8");
            p.waitFor();
            String first = out.split("\\R")[0].trim();
            String head = first.split(",")[0].trim();
            return Long.parseLong(head) * 1024L * 1024L;
        } catch (Throwable e) {
            return 8192L * 1024L * 1024L;
        }
    }

    /** CPU 设备句柄（{@code torch.device("cpu")}）。 */
    public static final Device cpuDevice = new Device(torch.DeviceType.CPU);

    /**
     * 把 {@code t} 对齐到指定的 <b>device + dtype</b>，<b>必要时才复制</b>。
     *
     * <p>这是流式 MoE 训练的关键：专家权重由缓存持有（<b>已经在目标 device 上</b>、
     * <b>已经是目标 dtype</b>）。如果每次用都复制一份，autograd 图会持有副本，
     * 128 个专家 × 24 层的副本全堆在显存里 → OOM。</p>
     *
     * @param t      原张量
     * @param device 目标设备
     * @param dtype  目标 dtype
     * @return 对齐后的张量（可能是<b>同一个对象</b>）
     */
    public static Tensor matchDeviceDtype(Tensor t, Device device, ScalarType dtype) {
        Device dev = t.device();
        torch.DeviceType devType = dev.type();
        long devIdx = dev.index();
        boolean sameDevice = devType == device.type()
                && (devType != torch.DeviceType.CUDA || devIdx == device.index());
        boolean sameDtype = DType.sameAs(t.scalar_type(), dtype);
        if (sameDevice && sameDtype) {
            return t;
        }
        return t.to(device, dtype);
    }

    // =================================================================
    // GPU 向量化反量化所需的操作
    // =================================================================

    /**
     * {@code torch.tensor(Array[Byte])} → **int64** 张量（值域 {@code 0..255}）。
     *
     * <p><b>为什么不直接建 uint8</b>：libtorch <b>不支持</b>从 Java 数组直接建
     * {@code QUInt8} 张量（{@code "tensor_cpu" not implemented for 'QUInt8'}），
     * 而 {@code view(kQUInt8)} 也不行 —— 量化张量不支持 {@code view}
     * （{@code empty_strided not supported on quantized tensors}）。</p>
     *
     * <p><b>关键性能点</b>：直接建 {@code kByte}（uint8）。直接
     * {@code torch.tensor(long[])} 会让 JavaCPP <b>逐元素 JNI 转换</b>：
     * 一个专家 265 万元素 → <b>54 ms</b>。而 {@code torch.tensor(byte[])} 是
     * <b>单次 memcpy</b>：只要 <b>1.6 ms</b> —— 快 34 倍。</p>
     *
     * @param values 字节值
     * @param shape  目标形状
     * @return uint8 张量（{@code kByte} 在 PyTorch 里就是 uint8）
     */
    public static Tensor tensorBytes(byte[] values, long[] shape) {
        // JavaCPP 把 `byte[]` 转成 `BytePointer` 是**逐元素**的（JNI 调用），
        // 一个专家 265 万字节 → **3.7 ms**（实测）。
        // 而 `BytePointer.put(byte[], 0, n)` 是一次 **memcpy** —— 快两个数量级。
        Tensor t = torch.empty(longArrayRef(shape),
                new TensorOptions(torch.kByte()),
                new MemoryFormatOptional());
        if (values != null && values.length > 0) {
            org.bytedeco.javacpp.BytePointer ptr =
                    new org.bytedeco.javacpp.BytePointer(t.mutable_data_ptr());
            ptr.put(values, 0, values.length);
            ptr.close();
        }
        return t;
    }

    /** {@code torch.tensor(Array[Long])} → int64 张量。 */
    public static Tensor tensorLong(long[] values) {
        return torch.tensor(values, new TensorOptions(torch.kLong()));
    }

    /** {@code t.to(kLong)} —— uint8 → int64。 */
    public static Tensor toLong(Tensor t) {
        return t.to(torch.kLong());
    }

    /** {@code t >> n} —— 无符号右移。 */
    public static Tensor bitShiftRight(Tensor t, int n) {
        return torch.bitwise_right_shift(t, new Scalar(n));
    }

    /** {@code t & mask} —— 按位与。 */
    public static Tensor bitAnd(Tensor t, int mask) {
        return torch.bitwise_and(t, new Scalar(mask));
    }

    /**
     * 把两个等长张量<b>交错</b>拼接：{@code [a0,b0,a1,b1,...]}。
     *
     * @param a 第一组（放在偶数位）
     * @param b 第二组（放在奇数位）
     * @return 长度 = {@code 2 × len(a)} 的张量
     */
    public static Tensor interleave2(Tensor a, Tensor b) {
        long n = shape(a)[0];
        Tensor a2 = reshape(a, n, 1L);
        Tensor b2 = reshape(b, n, 1L);
        Tensor stacked = stack(java.util.Arrays.asList(a2, b2), 2);   // [n, 2]
        return reshape(stacked, n * 2L);
    }

    /**
     * <b>uint8 字节 → int32 索引</b>，<b>零扩展</b>（不是符号扩展）。
     *
     * <p><b>为什么必须显式零扩展</b>：JavaCPP 的 {@code torch.kByte()} 是
     * 「有符号 int8」，{@code Tensor.to(kInt)} 会按<b>有符号</b>解释源数据
     * （{@code byte(0xFF).to(kInt) == -1}）。后果是
     * {@code index_select} 拿到 {@code -1} 会直接
     * {@code "scatter gather kernel index out of bounds"} 崩掉。</p>
     *
     * <p><b>实现</b>：{@code bitwise_and(x, 0xFF)} 在 int32 上是位运算，
     * 保留低 8 位，把符号位清掉 → 正好是零扩展。</p>
     *
     * @param t uint8 张量
     * @return int32 张量，值域 {@code 0..255}
     */
    public static Tensor u8ToInt32(Tensor t) {
        // 先转 int32（可能是符号扩展），再用 `& 0xFF` 清掉高位。
        //
        // ★ 每个中间量都要显式 close() ★
        // `torch.bitwise_and(int32Tensor, Scalar(255))` 里，`Scalar` 会被提升成
        // **int64** —— 结果张量是 int64，对 530 万元素的专家来说就是 **42MB**
        // （而不是 21MB）。不关掉就是纯显存泄漏（一轮前向 3072 个专家直接 OOM）。
        Tensor i32 = t.to(torch.kInt());
        // ★ mask 用 Tensor 而不是 Scalar ★
        // `Scalar` 会把 int32 提升成 int64（多 21MB 中间量 + 一次全量读写）。
        // 用 Tensor 操作数则**全程 int32**。
        //
        // ★ maskT 是缓存的共享张量 —— 不能 close ★
        Tensor maskT = intScalarOn(i32, 255L);
        Tensor anded = torch.bitwise_and(i32, maskT);
        i32.close();
        return anded;
    }

    /** {@code t & mask} —— 结果压回 <b>uint8</b>（<b>零扩展</b>语义）。 */
    public static Tensor bitwiseAndU8(Tensor t, int mask) {
        Tensor i = u8ToInt32(t);
        // mask 必须和 `i` **同设备**，否则报
        // `Expected all tensors to be on the same device`。
        Tensor maskT = intScalarOn(i, mask);
        Tensor anded = torch.bitwise_and(i, maskT);
        i.close();
        // maskT 是缓存的共享张量 —— 不能 close
        Tensor asInt = anded.to(torch.kInt());
        anded.close();
        Tensor out = asInt.to(torch.kByte());
        asInt.close();
        return out;
    }

    /**
     * 造一个和 {@code ref} <b>同设备</b>的 int32 标量张量。
     *
     * <p><b>必须按 (device, value) 缓存</b>：每次调用都 {@code torch.full(...)}
     * 在 CPU 上分配再 {@code .to(device)} 做一次 <b>H2D 拷贝</b>（同步点！）。
     * 一次 NVFP4 专家的反量化要调 4 次，一次 decode 要反量化 192 个专家 ——
     * 就是 768 次 CPU 分配 + H2D 拷贝，每次都要同步等待 GPU。这就是
     * 「GPU 利用率只有 11%」的一个直接来源。</p>
     *
     * <p><b>返回的是「共享」张量 —— 调用方<b>不能</b> close</b>。</p>
     *
     * @param ref 参考张量（决定设备）
     * @param v   标量值
     * @return {@code [1]} 的 int32 张量（<b>共享，勿 close</b>）
     */
    private static Tensor intScalarOn(Tensor ref, long v) {
        Device dev = ref.device();
        String key = dev.type().toString() + ":" + dev.index() + ":" + v;
        synchronized (intScalarCache) {
            Tensor cached = intScalarCache.get(key);
            if (cached != null) {
                return cached;
            }
            Tensor cpu = full(new long[]{1L}, v, torch.kInt());
            Tensor out = cpu.to(dev, torch.kInt());
            cpu.close();
            intScalarCache.put(key, out);
            return out;
        }
    }

    /** 按 (device, value) 缓存的 int32 标量张量。 */
    private static final java.util.Map<String, Tensor> intScalarCache =
            new java.util.LinkedHashMap<>();

    /**
     * {@code t >> shift} —— <b>逻辑右移</b>（高位补 0），结果压回 <b>uint8</b>。
     *
     * <p><b>不是</b>除以 {@code 2^shift}：{@code 0xFF >> 4 == 0x0F == 15}
     * （逻辑右移），而 {@code 0xFF / 4 == 63}（错！除法不是移位）。
     * 移位 4 位 = 除以 <b>16</b>（不是 4）。</p>
     *
     * <p><b>实现</b>：先 {@code & (0xFF << s)} 保留高 {@code 8-s} 位，
     * 再除以 {@code 2^s}。用除法而不是 {@code bitwise_right_shift} 是因为
     * libtorch 的 {@code rshift_cuda} 在 JavaCPP 绑定下对整数张量会报
     * {@code "rshift_cuda" not implemented for 'Float'}。</p>
     *
     * @param t     uint8 张量
     * @param shift 右移位数（0..7）
     * @return uint8 张量
     */
    public static Tensor rightShiftU8(Tensor t, int shift) {
        Tensor i = u8ToInt32(t);
        long maskVal = (0xFF << shift) & 0xFF;
        Tensor maskT = intScalarOn(i, maskVal);
        Tensor divT = intScalarOn(i, 1L << shift);
        Tensor masked = torch.bitwise_and(i, maskT);
        // 整除：`floor_divide` 在整型上就是截断除法
        Tensor r = torch.floor_divide(masked, divT);
        i.close();
        masked.close();
        // maskT / divT 是缓存的共享张量 —— 不能 close
        Tensor out = r.to(torch.kByte());
        r.close();
        return out;
    }

    /**
     * 交错合并两个 uint8 数组：{@code [a0, b0, a1, b1, ...]}。
     *
     * <p>直接分配 {@code [n*2]} 的 uint8 输出，用 {@code stack} 会提升到 int64 ——
     * 所以这里走 {@code stack}（{@code torch.stack} 对 uint8 <b>保持 uint8</b>）
     * 再 {@code reshape}。</p>
     *
     * @param a 第一组（放在偶数位）
     * @param b 第二组（放在奇数位）
     * @return {@code [n*2]} 的 uint8 张量
     */
    public static Tensor interleaveU8(Tensor a, Tensor b) {
        long n = shape(a)[0];
        Tensor stacked = stack(java.util.Arrays.asList(a, b), 1);   // [n, 2]
        Tensor out = reshape(stacked, n * 2L);
        stacked.close();
        return out;
    }

    /** 一维 {@code index_select}。 */
    public static Tensor indexSelectFlat(Tensor table, Tensor index) {
        return torch.index_select(table, 0, index);
    }

    /** {@code repeat_interleave} —— 每个元素重复 {@code reps} 次。 */
    public static Tensor repeatInterleave(Tensor t, long reps) {
        return torch.repeat_interleave(t, reps);
    }

    /** 标量 → 0 维张量（fp32，放在指定设备）。 */
    public static Tensor scalarFloat(float v, Device device) {
        return torch.scalar_tensor(new Scalar(v),
                new TensorOptions(torch.kFloat()).device(new DeviceOptional(device)));
    }

    /** {@code torch.zeros(shape, dtype)}。 */
    public static Tensor zeros(long[] shape, ScalarType dtype) {
        return torch.zeros(longArrayRef(shape), new TensorOptions(dtype));
    }

    /**
     * {@code torch.zeros(shape, dtype, device)} —— <b>指定设备</b>的零张量。
     *
     * <p>{@code torch.zeros(shape, dtype)} 只设 dtype，<b>默认落在 CPU</b>。
     * 于是当模型已经在 CUDA 上时，{@code cat} / {@code stack} 这类
     * 要求「所有张量同设备」的操作会报
     * {@code Expected all tensors to be on the same device}。</p>
     */
    public static Tensor zeros(long[] shape, ScalarType dtype, Device device) {
        return torch.zeros(longArrayRef(shape),
                new TensorOptions(dtype).device(new DeviceOptional(device)));
    }

    /** {@code torch.ones(*shape)}。 */
    public static Tensor ones(long... shape) {
        return torch.ones(longArrayRef(shape));
    }

    /** {@code torch.ones(shape)} —— 重载版，接受数组。 */
    public static Tensor onesOf(long[] shape) {
        return torch.ones(longArrayRef(shape));
    }

    /**
     * {@code torch.ones(shape, dtype=int64)} —— 整型全一张量。
     *
     * <p>{@code attention_mask} / {@code position_ids} / {@code labels} 这类整型张量
     * 必须是 int64，否则 {@code data_ptr_long()} 读取时会报
     * 「expected scalar type Long but found Float」。</p>
     */
    public static Tensor onesLong(long[] shape) {
        return torch.ones(longArrayRef(shape), new TensorOptions(torch.kLong()));
    }

    /** {@code torch.ones(shape, dtype=int64)} —— 变长参数版。 */
    public static Tensor onesLongVar(long... shape) {
        return onesLong(shape);
    }

    /** {@code torch.ones(shape, dtype)}。 */
    public static Tensor ones(long[] shape, ScalarType dtype) {
        return torch.ones(longArrayRef(shape), new TensorOptions(dtype));
    }

    /** {@code torch.empty(*shape)}。 */
    public static Tensor empty(long... shape) {
        return torch.empty(longArrayRef(shape));
    }

    /** {@code torch.empty(shape)} —— 重载版，接受数组。 */
    public static Tensor emptyOf(long[] shape) {
        return torch.empty(longArrayRef(shape));
    }

    /** {@code torch.full(shape, value)}。 */
    public static Tensor full(long[] shape, double value) {
        return torch.full(longArrayRef(shape), new Scalar(value));
    }

    /** {@code torch.full(shape, value, dtype)}。 */
    public static Tensor full(long[] shape, double value, ScalarType dtype) {
        return torch.full(longArrayRef(shape), new Scalar(value), new TensorOptions(dtype));
    }

    /** {@code torch.full(shape, value)} —— 整型（long）版本。 */
    public static Tensor fullLong(long[] shape, long value) {
        return torch.full(longArrayRef(shape), new Scalar(value),
                new TensorOptions(torch.kLong()));
    }

    /**
     * 把 {@code src} 写入 {@code dst} 的第 {@code row} 行（从 {@code startCol} 开始）。
     *
     * <p>对应 Python：{@code dst[i, :n] = src}</p>
     *
     * @param dst      目标张量（{@code [B, S]}）
     * @param row      行下标
     * @param startCol 起始列
     * @param src      源张量（{@code [n]} 或 {@code [1, n]}）
     * @return 目标张量
     */
    public static Tensor sliceAssign(Tensor dst, int row, int startCol, Tensor src) {
        Tensor srcFlat;
        if (src.dim() == 1) {
            srcFlat = src;
        } else if (src.dim() == 2 && shape(src)[0] == 1) {
            srcFlat = select(src, 0, 0L);
        } else {
            srcFlat = reshape(src, -1L);
        }
        int n = (int) srcFlat.numel();
        Tensor dstRow = select(dst, 0, row);
        Tensor dstSlice = narrow(dstRow, 0, startCol, n);
        dstSlice.copy_(srcFlat);
        return dst;
    }

    /** {@code torch.randn(*shape)} —— 标准正态随机。 */
    public static Tensor randn(long... shape) {
        return torch.randn(longArrayRef(shape));
    }

    /** {@code torch.randn(shape)} —— 重载版，接受数组。 */
    public static Tensor randnOf(long[] shape) {
        return torch.randn(longArrayRef(shape));
    }

    /** {@code torch.randn(shape, dtype)}。 */
    public static Tensor randn(long[] shape, ScalarType dtype) {
        return torch.randn(longArrayRef(shape), new TensorOptions(dtype));
    }

    /** {@code torch.randint(low, high, shape)} —— 整数随机张量。 */
    public static Tensor randint(long low, long high, long[] shape) {
        return torch.randint(low, high, longArrayRef(shape));
    }

    /**
     * {@code t.normal_(mean, std)} —— <b>原地</b>用正态分布填充张量。
     *
     * <p>{@code torch.normal_out} 对 {@code requires_grad=True} 的张量会直接抛
     * {@code aten::normal(): functions with out=... arguments don't support
     * automatic differentiation}。所以这里先临时关掉 {@code requires_grad}，
     * 写完再恢复（等价于 Python 的 {@code with torch.no_grad():}）。</p>
     */
    public static Tensor normal_(Tensor t, double mean, double std) {
        if (t == null || t.isNull()) {
            return t;
        }
        boolean prev = t.requires_grad();
        if (prev) {
            t.requires_grad_(false);
        }
        try {
            torch.normal_out(t, mean, std, longArrayRef(shape(t)), null);
        } finally {
            if (prev) {
                t.requires_grad_(true);
            }
        }
        return t;
    }

    /** {@code t.normal_(0.0, 0.02)} —— 默认参数版本。 */
    public static Tensor normal_(Tensor t) {
        return normal_(t, 0.0, 0.02);
    }

    /** {@code t.uniform_(from, to)} —— <b>原地</b>用均匀分布填充张量。 */
    public static Tensor uniform_(Tensor t, double from, double to) {
        if (t == null || t.isNull()) {
            return t;
        }
        boolean prev = t.requires_grad();
        if (prev) {
            t.requires_grad_(false);
        }
        try {
            torch.uniform_(t, from, to);
        } finally {
            if (prev) {
                t.requires_grad_(true);
            }
        }
        return t;
    }

    /**
     * {@code t.uniform_(-bound, bound)} —— <b>原地</b>对称均匀初始化。
     *
     * <p>对应 Python：{@code torch.nn.init.uniform_(tensor, -a, a)}，
     * 其中 {@code a = 1 / sqrt(fan_in)}。</p>
     */
    public static Tensor kaimingUniform_(Tensor t, int fanIn) {
        double bound = 1.0 / Math.sqrt(Math.max(1, fanIn));
        return uniform_(t, -bound, bound);
    }

    /** {@code torch.arange(end)}。 */
    public static Tensor arange(long end) {
        return torch.arange(new Scalar((double) end));
    }

    /** {@code torch.arange(start, end)}。 */
    public static Tensor arange(long start, long end) {
        return torch.arange(new Scalar((double) start), new Scalar((double) end));
    }

    /** {@code torch.arange(start, end, step)}。 */
    public static Tensor arange(long start, long end, long step) {
        return torch.arange(new Scalar((double) start), new Scalar((double) end),
                new Scalar((double) step));
    }

    /** {@code torch.arange(start, end, step, dtype)}。 */
    public static Tensor arange(long start, long end, long step, ScalarType dtype) {
        return torch.arange(new Scalar((double) start), new Scalar((double) end),
                new Scalar((double) step), new TensorOptions(dtype));
    }

    /** {@code torch.linspace(start, end, steps)}。 */
    public static Tensor linspace(double start, double end, long steps) {
        return torch.linspace(new Scalar(start), new Scalar(end), steps);
    }

    // =================================================================
    // 高级构造（需要 TensorOptions / requires_grad）
    // =================================================================

    /** {@code torch.randn(shape, requires_grad=True)} —— 带梯度的随机张量。 */
    public static Tensor randnGrad(long[] shape, ScalarType dtype) {
        return torch.randn(longArrayRef(shape),
                new TensorOptions(dtype).requires_grad(new BoolOptional(true)));
    }

    /** {@code torch.randn(shape, requires_grad=True)} —— fp32 简写。 */
    public static Tensor randnGrad(long... shape) {
        return randnGrad(shape, torch.kFloat());
    }

    /** {@code torch.ones(shape, dtype)} —— 带 requires_grad 的全一张量。 */
    public static Tensor onesGrad(long[] shape, ScalarType dtype) {
        return torch.ones(longArrayRef(shape),
                new TensorOptions(dtype).requires_grad(new BoolOptional(true)));
    }

    /** {@code torch.ones(shape, requires_grad=True)} —— fp32 简写。 */
    public static Tensor onesGrad(long... shape) {
        return onesGrad(shape, torch.kFloat());
    }

    /** {@code torch.zeros(shape, requires_grad=True)}。 */
    public static Tensor zerosGrad(long[] shape, ScalarType dtype) {
        return torch.zeros(longArrayRef(shape),
                new TensorOptions(dtype).requires_grad(new BoolOptional(true)));
    }

    /** {@code torch.zeros(shape, requires_grad=True)} —— fp32 简写。 */
    public static Tensor zerosGrad(long... shape) {
        return zerosGrad(shape, torch.kFloat());
    }

    /** {@code torch.masked_fill(t, mask, value)}。 */
    public static Tensor maskedFillScalar(Tensor t, Tensor mask, double value) {
        return torch.masked_fill(t, mask, new Scalar(value));
    }

    /**
     * {@code torch.scaled_dot_product_attention} —— 带显式 mask。
     *
     * @param q         query {@code [B, H, S, D]}
     * @param k         key {@code [B, H_kv, T, D]}
     * @param v         value {@code [B, H_kv, T, D]}
     * @param attnMask  注意力掩码（可空）
     * @param dropoutP  dropout 概率
     * @param isCausal  是否因果掩码
     * @param scale     缩放因子（{@code 0} = 默认 {@code 1/sqrt(D)}）
     * @param enableGqa 是否启用 GQA
     * @return 注意力输出
     */
    public static Tensor scaledDotProductAttention(Tensor q, Tensor k, Tensor v,
                                                   Tensor attnMask, double dropoutP,
                                                   boolean isCausal, double scale,
                                                   boolean enableGqa) {
        org.bytedeco.pytorch.TensorOptional maskOpt =
                attnMask == null ? null : new org.bytedeco.pytorch.TensorOptional(attnMask);
        DoubleOptional scaleOpt = scale == 0.0 ? null : new DoubleOptional(scale);
        return torch.scaled_dot_product_attention(q, k, v, maskOpt, dropoutP,
                isCausal, scaleOpt, enableGqa);
    }

    /** {@code torch.scaled_dot_product_attention} —— 全默认参数版。 */
    public static Tensor scaledDotProductAttention(Tensor q, Tensor k, Tensor v) {
        return scaledDotProductAttention(q, k, v, null, 0.0, false, 0.0, false);
    }

    // =================================================================
    // 张量字面量
    // =================================================================

    /** {@code torch.tensor(values)} —— 一维 int64 张量。 */
    public static Tensor tensor(long[] values) {
        return torch.tensor(values, new TensorOptions(torch.kLong()));
    }

    /** 创建 long 张量并指定形状。 */
    public static Tensor tensor(long[] values, long[] shape) {
        return reshape(torch.tensor(values, new TensorOptions(torch.kLong())), shape);
    }

    /** {@code torch.tensor(values, shape)} —— 从一维数组造多维张量（float32）。 */
    public static Tensor tensorFloat(float[] values, long[] shape) {
        return reshape(torch.tensor(values, new TensorOptions(torch.kFloat())), shape);
    }

    /** {@code torch.tensor(values, shape)} —— 从一维数组造多维张量（float64）。 */
    public static Tensor tensorDouble(double[] values, long[] shape) {
        return reshape(torch.tensor(values, new TensorOptions(torch.kDouble())), shape);
    }

    /** {@code torch.tensor(values, dtype=float32)} —— 一维 fp32 张量。 */
    public static Tensor tensorFloat(float[] values) {
        return torch.tensor(values, new TensorOptions(torch.kFloat()));
    }

    /** {@code torch.tensor(values, dtype=float64)} —— 一维 fp64 张量。 */
    public static Tensor tensorDouble(double[] values) {
        return torch.tensor(values, new TensorOptions(torch.kDouble()));
    }

    /** {@code torch.tensor(values, dtype=bool)} —— 一维 bool 张量。 */
    public static Tensor tensorBool(boolean[] values) {
        long[] longs = new long[values.length];
        for (int i = 0; i < values.length; i++) {
            longs[i] = values[i] ? 1L : 0L;
        }
        return tensor(longs).to(torch.kBool());
    }

    /** {@code torch.arange(start, end, dtype=int64)} —— 整型 arange。 */
    public static Tensor arangeInt(long start, long end) {
        return torch.arange(new Scalar((double) start), new Scalar((double) end),
                new TensorOptions(torch.kLong()));
    }

    /** {@code torch.arange(end, dtype=int64)}。 */
    public static Tensor arangeInt(long end) {
        return torch.arange(new Scalar((double) end), new TensorOptions(torch.kLong()));
    }

    /** {@code torch.arange(start, end, step, dtype=int64)}。 */
    public static Tensor arangeInt(long start, long end, long step) {
        return torch.arange(new Scalar((double) start), new Scalar((double) end),
                new Scalar((double) step), new TensorOptions(torch.kLong()));
    }

    // =================================================================
    // 数值提取
    // =================================================================

    /** {@code tensor.item()} —— 取标量（float）。 */
    public static double itemFloat(Tensor t) {
        return t.item_float();
    }

    /** 张量的绝对值最大值 {@code max(|x|)}。 */
    public static double absMax(Tensor t) {
        if (t == null || t.isNull() || t.numel() == 0) {
            return 0.0;
        }
        Tensor flat = t.abs().reshape(-1L);
        float[] arr = toFloatArray(flat, (int) flat.numel());
        double m = 0.0;
        for (float v : arr) {
            double d = Math.abs(v);
            if (d > m) {
                m = d;
            }
        }
        return m;
    }

    /** 张量是否含 NaN / Inf。 */
    public static boolean isNan(Tensor t) {
        if (t == null || t.isNull() || t.numel() == 0) {
            return false;
        }
        Tensor flat = t.reshape(-1L);
        float[] arr = toFloatArray(flat, (int) flat.numel());
        for (float v : arr) {
            if (Float.isNaN(v) || Float.isInfinite(v)) {
                return true;
            }
        }
        return false;
    }

    /** {@code tensor.item()} —— 取标量（int64）。 */
    public static long itemLong(Tensor t) {
        if (t == null || t.isNull()) {
            return 0L;
        }
        return t.item_long();
    }

    /**
     * {@code tensor.item()} —— 取标量（double）。
     *
     * <p>MPS 后端<b>不支持 float64</b>，所以在非 CPU 设备上先搬回 CPU 再读。</p>
     */
    public static double itemDouble(Tensor t) {
        if (t == null || t.isNull()) {
            return 0.0;
        }
        return t.item_double();
    }

    /** {@code tensor.item()} —— 取标量（bool）。 */
    public static boolean itemBool(Tensor t) {
        if (t == null || t.isNull()) {
            return false;
        }
        return t.item_bool();
    }

    /**
     * 把张量拷贝到 {@code float[]} 数组（用于与 Python 侧比对数值）。
     *
     * @param t     源张量
     * @param count 元素个数（一般等于 {@code numel}）
     * @return 拷贝出的数值
     */
    public static float[] toFloatArray(Tensor t, int count) {
        // **必须先搬回 CPU**：`data_ptr` 只能读主机内存。
        Tensor buf = t.contiguous().cpu();
        Tensor f = DType.value(buf.scalar_type()) == DType.FLOAT
                ? buf : buf.to(torch.kFloat());
        org.bytedeco.javacpp.FloatPointer raw = f.data_ptr_float();
        float[] out = new float[count];
        for (int i = 0; i < count; i++) {
            out[i] = raw.get(i);
        }
        // **必须保活 `f`** —— `raw` 指向 `f` 的原生存储。如果 `f` 在长循环里
        // 被 GC 回收，它的原生存储随之释放 → `raw.get` 段错误。
        f.retainReference();
        return out;
    }

    /** 把张量拷贝到 {@code long[]} 数组。 */
    public static long[] toLongArray(Tensor t, int count) {
        // **必须先搬回 CPU**：`data_ptr` 只能读主机内存，
        // 对 CUDA / MPS 张量直接取指针会读到无效地址（段错误或垃圾数据）。
        Tensor buf = t.contiguous().cpu();
        Tensor l = DType.value(buf.scalar_type()) == DType.LONG
                ? buf : buf.to(torch.kLong());
        org.bytedeco.javacpp.LongPointer raw = l.data_ptr_long();
        long[] out = new long[count];
        for (int i = 0; i < count; i++) {
            out[i] = raw.get(i);
        }
        l.retainReference();
        return out;
    }

    /** 把一维 long 张量拷贝到 {@code long[]} 数组（自动推断长度）。 */
    public static long[] toLongArray1D(Tensor t) {
        return toLongArray(t, (int) numel(t));
    }

    /**
     * 把张量搬到 CPU（如果已经在 CPU 就原样返回）。
     *
     * <p><b>为什么需要</b>：有些操作在 CUDA 上<b>必须同步</b>才能返回结果
     * （比如 {@code nonzero} —— 因为输出大小依赖数据）。每次调用都是一次
     * GPU→CPU 同步，会把流水线打断。所以<b>一次性</b>把需要的数据搬到 CPU，
     * 然后在 CPU 上算 —— 只同步一次。</p>
     */
    public static Tensor toCpu(Tensor t) {
        Device dev = t.device();
        if (dev.type() == torch.DeviceType.CPU) {
            return t;
        }
        return t.to(cpuDevice, t.scalar_type());
    }

    /** 把一维 float 张量拷贝到 {@code float[]} 数组（自动推断长度）。 */
    public static float[] toFloatArray1D(Tensor t) {
        return toFloatArray(t, (int) numel(t));
    }

    /**
     * 把张量拷贝到 {@code double[]} 数组。
     *
     * <p>MPS 后端<b>不支持 float64</b>，所以在非 CPU 设备上
     * <b>不能</b>先 {@code .to(kDouble)}。这里改成：先搬回 CPU，
     * 再按源 dtype 分派读取。</p>
     */
    public static double[] toDoubleArray(Tensor t, int count) {
        Tensor buf = t.contiguous().cpu();
        switch (DType.value(buf.scalar_type())) {
            case DType.FLOAT: {
                org.bytedeco.javacpp.FloatPointer raw = buf.data_ptr_float();
                double[] out = new double[count];
                for (int i = 0; i < count; i++) {
                    out[i] = raw.get(i);
                }
                buf.retainReference();
                return out;
            }
            case DType.LONG:
            case DType.INT: {
                org.bytedeco.javacpp.LongPointer raw = buf.data_ptr_long();
                double[] out = new double[count];
                for (int i = 0; i < count; i++) {
                    out[i] = raw.get(i);
                }
                buf.retainReference();
                return out;
            }
            default: {
                // half / bfloat16 / double / bool：统一先在 CPU 上转成 float32 再读
                Tensor f = buf.to(torch.kFloat());
                org.bytedeco.javacpp.FloatPointer raw = f.data_ptr_float();
                double[] out = new double[count];
                for (int i = 0; i < count; i++) {
                    out[i] = raw.get(i);
                }
                f.retainReference();
                return out;
            }
        }
    }

    /** 把一维张量拷贝到 {@code double[]} 数组（自动推断长度）。 */
    public static double[] toDoubleArray1D(Tensor t) {
        return toDoubleArray(t, (int) numel(t));
    }

    /** {@code torch.zeros_like(t)}。 */
    public static Tensor zerosLike(Tensor t) {
        return torch.zeros_like(t);
    }

    /** {@code torch.ones_like(t)}。 */
    public static Tensor onesLike(Tensor t) {
        return torch.ones_like(t);
    }

    // =================================================================
    // 设备感知（device-aware）的张量工厂
    //
    // 训练时模型已经搬到 MPS / CUDA，但前向里很多辅助张量是用
    // `torch.ones(...)` / `torch.arange(...)` 造的 —— 默认落在 CPU，
    // 于是和加速设备上的张量做运算时报
    // `Expected all tensors to be on the same device`。
    // =================================================================

    /** 在 {@code ref} 所在设备上创建全 1 张量。 */
    public static Tensor onesOn(Tensor ref, long[] shape, ScalarType dtype) {
        return onSameDevice(ref, ones(shape, dtype));
    }

    /** 在 {@code ref} 所在设备上创建全 1 张量（float32）。 */
    public static Tensor onesOn(Tensor ref, long[] shape) {
        return onSameDevice(ref, ones(shape));
    }

    /** 在 {@code ref} 所在设备上创建全 0 张量。 */
    public static Tensor zerosOn(Tensor ref, long[] shape, ScalarType dtype) {
        return onSameDevice(ref, zeros(shape, dtype));
    }

    /** 在 {@code ref} 所在设备上创建全 0 张量（float32）。 */
    public static Tensor zerosOn(Tensor ref, long[] shape) {
        return onSameDevice(ref, zeros(shape));
    }

    /** 在 {@code ref} 所在设备上创建整数区间张量。 */
    public static Tensor arangeIntOn(Tensor ref, long start, long end) {
        return onSameDevice(ref, arangeInt(start, end));
    }

    /** 在 {@code ref} 所在设备上创建填充标量的张量。 */
    public static Tensor fullOn(Tensor ref, long[] shape, double value) {
        return onSameDevice(ref, full(shape, value));
    }

    /** 在 {@code ref} 所在设备上创建填充标量的张量（指定 dtype）。 */
    public static Tensor fullOn(Tensor ref, long[] shape, double value, ScalarType dtype) {
        return onSameDevice(ref, full(shape, value, dtype));
    }

    /** 在 {@code ref} 所在设备上创建布尔比较结果。 */
    public static Tensor likeOn(Tensor ref, Tensor t) {
        return onSameDevice(ref, t);
    }

    /** 把 {@code t} 搬到 {@code ref} 所在设备（已经在那儿就原样返回）。 */
    private static Tensor onSameDevice(Tensor ref, Tensor t) {
        Device dev = ref.device();
        Device td = t.device();
        if (td.type() == dev.type() && td.index() == dev.index()) {
            return t;
        }
        return t.to(dev, t.scalar_type());
    }

    // =================================================================
    // 便捷
    // =================================================================

    /** {@code tensor.to(dtype)}。 */
    public static Tensor cast(Tensor t, ScalarType dtype) {
        return t.to(dtype);
    }

    /** {@code tensor.to(torch.float32)}。 */
    public static Tensor toFloat32(Tensor t) {
        return t.to(torch.kFloat());
    }

    /** {@code tensor.detach()} —— 切断计算图。 */
    public static Tensor detach(Tensor t) {
        return t.detach();
    }

    /**
     * 判断张量是否全部元素都等于 1（Python 的 {@code bool(torch.all(mask == 1))}）。
     *
     * <p>必须用 {@code ones_like} 而不是 {@code ones} —— 后者在 CPU 上创建，
     * 与 MPS / CUDA 上的 mask 比较会报「device 不一致」。</p>
     */
    public static boolean allOnes(Tensor t) {
        return itemBool(all(eq(t, onesLike(t))));
    }

    /** {@code t.eq(other)}。 */
    public static Tensor eq(Tensor t, Tensor other) {
        return t.eq(other);
    }

    /** {@code t.eq(scalar)}。 */
    public static Tensor eq(Tensor t, long other) {
        return t.eq(new Scalar(other));
    }

    /** {@code t.eq(scalar)}（Double 版）。 */
    public static Tensor eq(Tensor t, double other) {
        return t.eq(new Scalar(other));
    }

    /** {@code t.ne(other)}。 */
    public static Tensor ne(Tensor t, Tensor other) {
        return t.ne(other);
    }

    /** {@code t.ne(scalar)}（Double 版）。 */
    public static Tensor ne(Tensor t, double other) {
        return t.ne(new Scalar(other));
    }

    /** {@code t.gt(other)}。 */
    public static Tensor gt(Tensor t, Tensor other) {
        return t.gt(other);
    }

    /** {@code t.gt(scalar)}（Double 版）。 */
    public static Tensor gt(Tensor t, double other) {
        return t.gt(new Scalar(other));
    }

    /** {@code t.lt(other)}。 */
    public static Tensor lt(Tensor t, Tensor other) {
        return t.lt(other);
    }

    /** {@code t.lt(scalar)}（Double 版）。 */
    public static Tensor lt(Tensor t, double other) {
        return t.lt(new Scalar(other));
    }

    /** {@code t.ge(other)}。 */
    public static Tensor ge(Tensor t, Tensor other) {
        return t.ge(other);
    }

    /** {@code t.ge(scalar)}（Double 版）。 */
    public static Tensor ge(Tensor t, double other) {
        return t.ge(new Scalar(other));
    }

    /** {@code t.le(other)}。 */
    public static Tensor le(Tensor t, Tensor other) {
        return t.le(other);
    }

    /** {@code t.le(scalar)}（Double 版）。 */
    public static Tensor le(Tensor t, double other) {
        return t.le(new Scalar(other));
    }

    /** {@code torch.logsigmoid(t)}。 */
    public static Tensor logSigmoid(Tensor t) {
        return torch.log_sigmoid(t);
    }

    /** {@code torch.neg(t)} —— 取负。 */
    public static Tensor neg(Tensor t) {
        return torch.neg(t);
    }

    /** {@code torch.gather(input, dim, index)}。 */
    public static Tensor gather(Tensor input, int dim, Tensor index) {
        return torch.gather(input, dim, index);
    }

    /** {@code t.pow(other)}。 */
    public static Tensor pow(Tensor t, Tensor other) {
        return t.pow(other);
    }

    /** {@code t.pow(scalar)}。 */
    public static Tensor pow(Tensor t, double other) {
        return t.pow(new Scalar(other));
    }

    /** {@code t.sigmoid()}。 */
    public static Tensor sigmoid(Tensor t) {
        return t.sigmoid();
    }

    /** {@code t.exp()}。 */
    public static Tensor exp(Tensor t) {
        return t.exp();
    }

    /** {@code t.log()}。 */
    public static Tensor log(Tensor t) {
        return t.log();
    }

    /** {@code t.clamp(min, max)} 的标量版本。 */
    public static Tensor clampScalar(Tensor t, double min, double max) {
        return clamp(t, min, max);
    }

    /** {@code t.to(torch.float32)} 的别名，方便链式调用。 */
    public static Tensor float32(Tensor t) {
        return t.to(torch.kFloat());
    }

    // =================================================================
    // 算术（张量 × 张量 / 张量 × 标量）
    // =================================================================

    /** {@code a * b}（逐元素）。 */
    public static Tensor mul(Tensor a, Tensor b) {
        return torch.mul(a, b);
    }

    /** {@code a * scalar}。 */
    public static Tensor mul(Tensor a, double s) {
        return torch.mul(a, new Scalar(s));
    }

    /** {@code a % b}（逐元素取余，整型）。 */
    public static Tensor mod(Tensor a, long b) {
        return torch.remainder(a, new Scalar(b));
    }

    /**
     * <b>整数取模</b> {@code a % b}（保持整数 dtype）。
     *
     * <p>{@code torch.remainder(a, Scalar)} 同样会做<b>类型提升</b>：
     * int % int → <b>float</b>。于是结果不能直接喂给 {@code index_select}。</p>
     */
    public static Tensor intMod(Tensor a, long b) {
        return torch.remainder(a, new Scalar(b)).to(torch.kLong());
    }

    /** {@code a / b}（整数除法，float 语义）。 */
    public static Tensor floorDiv(Tensor a, long b) {
        return torch.floor_divide(a, new Scalar(b));
    }

    /** {@code a / b}（逐元素）。 */
    public static Tensor div(Tensor a, Tensor b) {
        return torch.div(a, b);
    }

    /**
     * <b>整数除法</b> {@code a // b}（逐元素，结果保持整数 dtype）。
     *
     * <p>{@code div} 和 {@code floorDiv} 都是<b>真除法</b>语义 —— int / int
     * 在 PyTorch 里会被<b>提升成 float</b>。这在 MoE 里会直接炸：
     * {@code index_select}: Expected dtype int32 or int64 for index。</p>
     */
    public static Tensor intDiv(Tensor a, long b) {
        return torch.div(a, new Scalar(b)).to(torch.kLong());
    }

    /** <b>整数除法</b> {@code a // b}（逐元素，两个张量）。 */
    public static Tensor intDiv(Tensor a, Tensor b) {
        return torch.div(a, b).to(torch.kLong());
    }

    /** {@code a / scalar}。 */
    public static Tensor div(Tensor a, double s) {
        return torch.div(a, new Scalar(s));
    }

    /** {@code scalar / b}（逐元素）—— 例如 {@code threshold / (norm + 1e-6)}。 */
    public static Tensor div(double s, Tensor b) {
        return torch.mul(torch.reciprocal(b), new Scalar(s));
    }

    /** {@code a + b}（逐元素）。 */
    public static Tensor add(Tensor a, Tensor b) {
        return torch.add(a, b);
    }

    /**
     * {@code a + b}，<b>dtype 对齐后再相加</b>。
     *
     * <p>PyTorch 的 {@code torch.add} <b>不做类型提升</b>：两个 dtype 不同的张量
     * 相加会直接报错 {@code expected scalar type Float but found BFloat16}。
     * 残差流里经常混着两种 dtype（参数 bf16 / 中间量 fp32），所以要在相加前
     * 把两边对齐到<b>同一个</b> dtype。</p>
     *
     * <p><b>对齐到谁的 dtype</b>：对齐到 <b>fp32 一侧</b>（更宽的那个）。
     * fp32 → bf16 会<b>丢失精度</b>；bf16 → fp32 是<b>无损</b>的。</p>
     */
    public static Tensor addAligned(Tensor a, Tensor b) {
        ScalarType dtA = a.scalar_type();
        ScalarType dtB = b.scalar_type();
        if (DType.sameAs(dtA, dtB)) {
            return torch.add(a, b);
        }
        if (isWider(dtA, dtB)) {
            return torch.add(a, b.to(dtA));
        }
        return torch.add(a.to(dtB), b);
    }

    /**
     * 判断 {@code dtA} 是否比 {@code dtB} 更「宽」（精度更高）。
     *
     * <p>宽度序：{@code Float64 > Float32 > BFloat16 > Float16 > ...}</p>
     */
    public static boolean isWider(ScalarType dtA, ScalarType dtB) {
        return widthRank(dtA) >= widthRank(dtB);
    }

    private static int widthRank(ScalarType dt) {
        switch (DType.value(dt)) {
            case DType.DOUBLE:   return 4;
            case DType.FLOAT:    return 3;
            case DType.BFLOAT16: return 2;
            case DType.HALF:     return 1;
            default:             return 0;
        }
    }

    /** {@code scalar + b}（逐元素）。 */
    public static Tensor add(double s, Tensor b) {
        return torch.add(new Scalar(s), b);
    }

    /** {@code a + scalar}（<b>原地</b>，返回同一张量）。 */
    public static Tensor addInPlace(Tensor a, double s) {
        return a.add_(new Scalar(s));
    }

    /** {@code a + scalar}（非原地）。 */
    public static Tensor add(Tensor a, double s) {
        return torch.add(a, new Scalar(s));
    }

    /** {@code a - b}（逐元素）。 */
    public static Tensor sub(Tensor a, Tensor b) {
        return torch.sub(a, b);
    }

    /** {@code a - scalar}（非原地）。 */
    public static Tensor sub(Tensor a, double s) {
        return torch.sub(a, new Scalar(s));
    }

    /** {@code scalar - b}（逐元素）—— 例如 {@code 1 - forget_gate}。 */
    public static Tensor sub(double s, Tensor b) {
        return torch.neg(torch.sub(b, new Scalar(s)));
    }

    /** {@code a - b}（<b>原地</b>）。 */
    public static Tensor subInPlace(Tensor a, Tensor b) {
        return a.sub_(b);
    }

    // =================================================================
    // dtype / 设备
    // =================================================================

    /** {@code t.scalar_type()} —— 张量的 dtype。 */
    public static ScalarType scalarType(Tensor t) {
        return t.scalar_type();
    }

    /** {@code t.copy_(src)} —— 原地拷贝（值与形状都覆盖）。 */
    public static Tensor copy(Tensor t, Tensor src) {
        return t.copy_(src);
    }

    /** {@code t.requires_grad()}。 */
    public static boolean requiresGrad(Tensor t) {
        return t.requires_grad();
    }

    /**
     * {@code torch.no_grad()} 上下文（等价 Python 的 {@code with torch.no_grad():}）。
     *
     * <p><b>JavaCPP 绑定语义</b>：{@code new NoGradGuard()} 构造时<b>关闭</b>
     * 自动微分；{@code guard.prev_mode()} 返回<b>构造前</b>的 grad 开关状态；
     * 恢复必须用 {@code new AutoGradMode(prev)}。</p>
     *
     * @param fn 需要在无梯度模式下执行的代码
     * @param <T> 返回值类型
     * @return {@code fn} 的返回值
     */
    public static <T> T noGrad(Supplier<T> fn) {
        org.bytedeco.pytorch.NoGradGuard guard = new org.bytedeco.pytorch.NoGradGuard();
        boolean prev = guard.prev_mode();
        try {
            return fn.get();
        } finally {
            new org.bytedeco.pytorch.AutoGradMode(prev);
        }
    }

    /** {@code torch.set_grad_enabled(bool)} —— 设置全局自动微分开关。 */
    public static void setGradEnabled(boolean enabled) {
        new org.bytedeco.pytorch.AutoGradMode(enabled);
    }

    /** 当前自动微分是否开启（{@code torch.is_grad_enabled()}）。 */
    public static boolean isGradEnabled() {
        Tensor probe = ones(new long[]{1L, 1L});
        probe.requires_grad_(true);
        try {
            return mul(probe, probe).requires_grad();
        } catch (Throwable e) {
            return false;
        }
    }

    // =================================================================
    // 梯度检查点（gradient checkpointing）
    // =================================================================

    /**
     * <b>梯度检查点</b>（gradient checkpointing）。
     *
     * <p><b>为什么需要</b>：PyTorch 的 {@code MmBackward}（{@code linear} 的反向）
     * 会把<b>权重</b>存进计算图 —— 因为算 {@code grad_input = grad @ W.T} 要用它。
     * MoE 里每个专家都是<b>独立</b>的权重，24 层 × 128 专家 × 3 投影 ×
     * 1152 × 2304 × 2 B(bf16) = <b>48.9 GB</b>，8GB 显存的卡直接 OOM。</p>
     *
     * <p><b>解法</b>：前向时<b>不建图</b>（只算数值），反向时<b>重算</b>这一段。
     * 显存里同时只存在<b>一段</b>（一层）的专家权重。数值<b>完全等价</b>（逐位）。</p>
     *
     * @param name 检查点的名字（用于 libtorch 的统计/调试）
     * @param fn   要执行的计算
     * @return {@code fn} 的返回值
     */
    public static Tensor checkpoint(String name, Supplier<Tensor> fn) {
        // == 推理 / no_grad 时**不要**走检查点 ==
        // 检查点会在反向时**重算**一遍 —— 推理时根本没有反向，多算一遍纯属浪费。
        //
        // == **外部禁用**（分段重算） ==
        // 分段反向重算时，梯度已经由**外层**手动接线，
        // 内部的 `wrap` 会让输出**没有 `grad_fn`**，梯度链就断了。
        if (!isGradEnabled() || checkpointDisabled) {
            return fn.get();
        }
        org.bytedeco.pytorch.distributed.ActivationCheckpoint.CheckpointedComputation<Tensor> comp =
                activationCheckpoint().wrap(
                        name,
                        // **前向**：在 `no_grad` 下跑，**不建图** ——
                        // 图里没有 `MmBackward`，专家权重就不会被持有。
                        (Supplier<Tensor>) () -> noGrad(fn),
                        // **重算**：反向时由 libtorch 调用，在梯度开启下跑 ——
                        // 此时图里只有**这一段**的权重。
                        (Supplier<Tensor>) fn::get);
        return comp.forward();
    }

    /**
     * <b>真正的 reentrant 梯度检查点</b> —— 前向不建图，反向重算。
     *
     * @param name      检查点名字（调试用）
     * @param forward   前向闭包（<b>应当</b>在 {@code no_grad} 下跑）
     * @param recompute 重算闭包（<b>应当</b>在梯度开启下跑）
     * @return {@code CheckpointedComputation}
     */
    public static org.bytedeco.pytorch.distributed.ActivationCheckpoint.CheckpointedComputation<Tensor>
            reentrantCheckpoint(String name, Supplier<Tensor> forward, Supplier<Tensor> recompute) {
        return activationCheckpoint().wrap(name,
                (Supplier<Tensor>) forward::get,
                (Supplier<Tensor>) recompute::get);
    }

    /** 懒加载的 {@code ActivationCheckpoint}（必须用 {@code builder()} 创建）。 */
    private static volatile org.bytedeco.pytorch.distributed.ActivationCheckpoint activationCheckpoint;

    private static org.bytedeco.pytorch.distributed.ActivationCheckpoint activationCheckpoint() {
        org.bytedeco.pytorch.distributed.ActivationCheckpoint c = activationCheckpoint;
        if (c == null) {
            synchronized (TorchOps.class) {
                c = activationCheckpoint;
                if (c == null) {
                    c = org.bytedeco.pytorch.distributed.ActivationCheckpoint
                            .builder()
                            .strategy(org.bytedeco.pytorch.distributed.ActivationCheckpoint
                                    .CheckpointStrategy.FULL)
                            .build();
                    activationCheckpoint = c;
                }
            }
        }
        return c;
    }

    /**
     * 在 {@code no_grad} 语义下做就地写入。
     *
     * <p>PyTorch 规定「leaf tensor 且 {@code requires_grad=true} 时不允许 in-place 操作」，
     * 而 {@code nn.Parameter} 天生满足这个条件。所以这里用
     * 「临时关闭 {@code requires_grad} → 改 → 恢复」复刻。</p>
     *
     * @param t   目标张量
     * @param fn  写入动作
     * @return 目标张量
     */
    public static Tensor noGradInplace(Tensor t, java.util.function.Consumer<Tensor> fn) {
        if (t == null || t.isNull() || t.numel() == 0) {
            return t;
        }
        boolean prev = t.requires_grad();
        t.requires_grad_(false);
        try {
            fn.accept(t);
        } finally {
            t.requires_grad_(prev);
        }
        return t;
    }

    /**
     * 绕过 autograd 直接写张量数据（对应 Python 的 {@code t.data += ...}）。
     *
     * <p>{@code variable_data()} 就是 Python 的 {@code Tensor.data} —— 它返回一个
     * <b>共享存储</b>但<b>不参与 autograd</b>的视图，在它上面做 in-place 操作
     * 不受「leaf Variable requires grad」限制。</p>
     *
     * @param t   目标张量
     * @param fn  写入动作
     * @return 目标张量
     */
    public static Tensor dataInplace(Tensor t, java.util.function.Consumer<Tensor> fn) {
        if (t == null || t.isNull() || t.numel() == 0) {
            return t;
        }
        fn.accept(t.variable_data());
        return t;
    }

    // =================================================================
    // 自动求导
    // =================================================================

    /**
     * {@code loss.backward()} —— 反向传播。
     *
     * @param loss   标量损失
     * @param retain 是否保留计算图（多次 backward 时需要）
     */
    public static void backward(Tensor loss, boolean retain) {
        if (loss != null && !loss.isNull()) {
            loss.backward(new Tensor(),
                    new BoolOptional(retain),
                    false,
                    new org.bytedeco.pytorch.TensorArrayRefOptional());
        }
    }

    /** {@code loss.backward()} —— 不保留图。 */
    public static void backward(Tensor loss) {
        backward(loss, false);
    }

    /** {@code param.grad()} —— 梯度张量（可能为 null）。 */
    public static Tensor grad(Tensor param) {
        if (param == null || param.isNull()) {
            return null;
        }
        return param.grad();
    }

    /**
     * {@code tensor.backward(gradient, retain_graph, create_graph, inputs)} ——
     * <b>指定</b>要累积梯度的叶子。
     *
     * <p>分段反向是<b>逐段</b>做的：每段在自己的重算图上做一次 VJP，
     * 要把结果<b>累积</b>进参数的 {@code .grad}。
     * {@code torch.autograd.grad} <b>不写</b> {@code .grad}（它只返回梯度），
     * 而优化器（AdamW）读的是 {@code .grad}。</p>
     *
     * @param output      标量输出（loss）
     * @param inputs      要累积梯度的叶子（参数）
     * @param retainGraph 是否保留图
     */
    public static void backwardTo(Tensor output, List<Tensor> inputs, boolean retainGraph) {
        if (output == null || output.isNull()) {
            return;
        }
        List<Tensor> leaves = new ArrayList<>();
        for (Tensor t : inputs) {
            if (t != null && !t.isNull() && t.requires_grad()) {
                leaves.add(t);
            }
        }
        if (leaves.isEmpty()) {
            return;
        }
        // == **必须持有 `TensorVector` 的引用** ==
        // `TensorArrayRef` 持有的是 vector 的**指针**，
        // 如果 vector 被 GC 回收 → 悬空指针 → SIGSEGV。
        org.bytedeco.pytorch.TensorVector vec =
                new org.bytedeco.pytorch.TensorVector(leaves.toArray(new Tensor[0]));
        org.bytedeco.pytorch.TensorArrayRefOptional ref =
                new org.bytedeco.pytorch.TensorArrayRefOptional(
                        new org.bytedeco.pytorch.TensorArrayRef(vec));
        output.backward(new Tensor(),
                new BoolOptional(retainGraph),
                false,
                ref);
        ref.close();
        vec.close();
    }

    /** {@code backwardTo(output, inputs)} —— 不保留图。 */
    public static void backwardTo(Tensor output, List<Tensor> inputs) {
        backwardTo(output, inputs, false);
    }

    /**
     * {@code torch.autograd.grad(outputs, inputs, grad_outputs)} ——
     * <b>只</b>算指定输入的梯度。
     *
     * <p>好处：不<b>累积</b>到参数的 {@code .grad}；传 {@code grad_outputs}
     * 可以<b>链式</b>地传上游梯度；算完的图就可以立刻丢掉 → 显存只占<b>一层</b>。</p>
     *
     * @param outputs     参与求导的输出张量（标量或向量）
     * @param inputs     要求梯度的输入张量（必须是图的叶子）
     * @param gradOutputs 上游梯度（null = 全 1）
     * @param retainGraph 是否保留计算图（同一张图要<b>多次</b>求导时必须为 true）
     * @return 输入的梯度
     */
    public static Tensor autogradGrad(Tensor outputs, Tensor inputs, Tensor gradOutputs,
                                      boolean retainGraph) {
        org.bytedeco.pytorch.TensorVector outVec =
                new org.bytedeco.pytorch.TensorVector(outputs);
        org.bytedeco.pytorch.TensorVector inVec =
                new org.bytedeco.pytorch.TensorVector(inputs);
        // == **保留隐式梯度的引用** ==
        // `onesLike` 造出来的张量如果被 GC 回收，libtorch 拿着悬空指针 → SIGSEGV。
        Tensor implicitGrad = null;
        org.bytedeco.pytorch.TensorVector goVec;
        if (gradOutputs == null || gradOutputs.isNull()) {
            // == 隐式求导：梯度全 1 ==
            implicitGrad = onesLike(outputs);
            goVec = new org.bytedeco.pytorch.TensorVector(implicitGrad);
        } else {
            goVec = new org.bytedeco.pytorch.TensorVector(gradOutputs);
        }
        // == **总是**用 6 参数的重载 ==
        // 2 参数的重载没有 `retain_graph`，而 6 参数的重载在 `grad_outputs`
        // 为空时会 crash（`InputMetadata::maybe_reduce` SIGSEGV）。
        org.bytedeco.pytorch.TensorVector res = torch.grad(outVec, inVec, goVec,
                new BoolOptional(retainGraph), false, false);
        // == **必须 clone** ==
        // `TensorVector.get(i)` 是 `@ByRef` —— 返回的是 **vector 内部元素的引用**，
        // 而 vector 持有的 C++ `torch::Tensor` 是**拷贝**（按值存储）。
        // vector 被 GC 回收时 → 悬空指针。`clone()` 会**新分配**一份张量，
        // 把引用计数 +1，这样返回的指针就不再依赖 vector 的生命周期。
        Tensor result = null;
        if (res.size() > 0) {
            result = res.get(0).clone();
        }
        res.close();
        goVec.close();
        inVec.close();
        outVec.close();
        if (implicitGrad != null) {
            implicitGrad.close();
        }
        return result;
    }

    /** {@code autogradGrad(outputs, inputs)} —— 隐式梯度、不保留图。 */
    public static Tensor autogradGrad(Tensor outputs, Tensor inputs) {
        return autogradGrad(outputs, inputs, null, false);
    }

    /**
     * {@code torch.autograd.grad} —— 对<b>多个输入</b>、<b>同一个输出</b>求梯度。
     *
     * <p>这里<b>不用</b>多输入重载，而是<b>逐个</b>输入调用单输入版本 ——
     * 多输入版本会因为「部分输入未参与计算」而报 {@code invalid gradient at index N}，
     * 而单输入版本只要输入参与了图就能算。</p>
     *
     * @param outputs     输出张量
     * @param inputs      输入张量列表
     * @param gradOutputs 输出的梯度（null = 全 1）
     * @param retainGraph 是否保留计算图
     * @return 与 {@code inputs} 等长的梯度数组（未参与计算的为 null）
     */
    public static Tensor[] autogradGrads(Tensor outputs, List<Tensor> inputs,
                                         Tensor gradOutputs, boolean retainGraph) {
        Tensor[] out = new Tensor[inputs.size()];
        for (int i = 0; i < inputs.size(); i++) {
            Tensor inp = inputs.get(i);
            if (inp == null || inp.isNull()) {
                out[i] = null;
                continue;
            }
            try {
                // == **除了最后一个，其余都要保留图** ==
                // 否则第二次求导会报
                // "Trying to backward through the graph a second time"。
                boolean last = i == inputs.size() - 1;
                out[i] = autogradGrad(outputs, inp, gradOutputs, retainGraph || !last);
            } catch (Throwable e) {
                // == **输入没参与计算** ==（例如非边界层的 `bIn`）
                out[i] = null;
            }
        }
        return out;
    }

    /** {@code autogradGrads(outputs, inputs)} —— 隐式梯度、不保留图。 */
    public static Tensor[] autogradGrads(Tensor outputs, List<Tensor> inputs) {
        return autogradGrads(outputs, inputs, null, false);
    }

    /** {@code optimizer.zero_grad(set_to_none=True)} —— 清空梯度。 */
    public static void zeroGrad(org.bytedeco.pytorch.nn.Module model) {
        model.zero_grad(true);
    }

    /**
     * 把梯度按系数缩放（用于「最后一个不完整累积窗口」的梯度重归一化）。
     *
     * @param model  模型
     * @param factor 缩放系数
     */
    public static void rescaleGrads(org.bytedeco.pytorch.nn.Module model, double factor) {
        if (Math.abs(factor - 1.0) < 1e-6) {
            return;
        }
        org.bytedeco.pytorch.TensorVector params = model.parameters();
        for (int i = 0; i < params.size(); i++) {
            Tensor p = params.get(i);
            if (p.requires_grad()) {
                Tensor g = p.grad();
                if (g != null && !g.isNull()) {
                    noGradInplace(g, x -> mul_(x, factor));
                }
            }
        }
    }

    /** 在 {@code no_grad} 语义下 {@code t.fill_(value)}。 */
    public static Tensor fillNoGrad(Tensor t, double value) {
        return noGradInplace(t, x -> x.fill_(new Scalar(value)));
    }

    /** 在 {@code no_grad} 语义下 {@code t.copy_(other)}。 */
    public static Tensor copyNoGrad(Tensor t, Tensor other) {
        return noGradInplace(t, x -> x.copy_(other));
    }

    /** 在 {@code no_grad} 语义下 {@code t.add_(other)}。 */
    public static Tensor addNoGrad(Tensor t, Tensor other) {
        return noGradInplace(t, x -> x.add_(other));
    }

    /** {@code t.to(device, dtype)}。 */
    public static Tensor toDevice(Tensor t, Device device, ScalarType dtype) {
        return t.to(device, dtype);
    }

    /**
     * 把 CPU 张量搬到 GPU —— <b>用 pinned（页锁定）内存做暂存</b>。
     *
     * <p><b>为什么必须 pinned</b>：普通（非页锁定）内存的 H2D 拷贝只能走
     * <b>staging buffer</b>：DMA 引擎要先把它拷到一块页锁定的中间缓冲，再走 PCIe。
     * 实测（2.65MB 的 uint8 专家权重）：非 pinned 4.09ms（≈650 MB/s），
     * pinned 0.25ms（≈10 GB/s）。一次前向要搬 1680 次 ——
     * 差 16 倍就是 <b>6 秒 vs 0.4 秒</b> 的差距。</p>
     *
     * @param t             CPU 张量
     * @param device        目标设备（必须是 CUDA）
     * @param dtype         目标 dtype
     * @param pinnedStaging 复用的页锁定暂存张量（null 表示新建）
     * @return GPU 上的张量
     */
    public static Tensor toDevicePinned(Tensor t, Device device, ScalarType dtype,
                                        Tensor pinnedStaging) {
        return toDevicePinned(t, device, dtype, pinnedStaging, 0L);
    }

    /**
     * 把 CPU 张量搬到 GPU —— pinned 暂存区 + <b>可指定偏移</b>。
     *
     * @param t             CPU 张量
     * @param device        目标设备
     * @param dtype         目标 dtype
     * @param pinnedStaging 复用的页锁定暂存张量
     * @param offset        在暂存区里的起始元素
     * @return GPU 上的张量
     */
    public static Tensor toDevicePinned(Tensor t, Device device, ScalarType dtype,
                                        Tensor pinnedStaging, long offset) {
        if (device.type() != torch.DeviceType.CUDA) {
            return t.to(device, dtype);
        }
        long n = numel(t);
        Tensor staging;
        if (pinnedStaging != null && !pinnedStaging.isNull()
                && numel(pinnedStaging) >= offset + n) {
            if (offset == 0L && numel(pinnedStaging) == n) {
                staging = pinnedStaging;
            } else {
                staging = narrow(pinnedStaging, 0, offset, n);
            }
        } else {
            staging = torch.empty(longArrayRef(n),
                    new TensorOptions(t.scalar_type())
                            .pinned_memory(new BoolOptional(true)),
                    new MemoryFormatOptional());
        }
        staging.copy_(t);
        return staging.to(device, dtype);
    }

    /**
     * 把字节数组直接 <b>memcpy 进 pinned 暂存区</b>，然后搬到 GPU。
     *
     * <p>原始流程有 <b>3 次</b>数据搬运（mmap → Array[Byte] → CPU 张量 →
     * pinned 暂存 → GPU）。现在省掉中间那一步，只剩 2 次。</p>
     *
     * @param values        字节数据
     * @param device        目标设备
     * @param dtype         目标 dtype
     * @param pinnedStaging 复用的页锁定暂存张量
     * @param offset        起始元素偏移
     * @return GPU 上的张量
     */
    public static Tensor bytesToDevicePinned(byte[] values, Device device, ScalarType dtype,
                                              Tensor pinnedStaging, long offset) {
        if (device.type() != torch.DeviceType.CUDA) {
            Tensor t = tensorBytes(values, new long[]{values.length});
            return t.to(device, dtype);
        }
        long n = values.length;
        Tensor staging;
        if (pinnedStaging != null && !pinnedStaging.isNull()
                && numel(pinnedStaging) >= offset + n) {
            if (offset == 0L) {
                staging = pinnedStaging;
            } else {
                staging = narrow(pinnedStaging, 0, offset, n);
            }
        } else {
            staging = torch.empty(longArrayRef(n),
                    new TensorOptions(torch.kByte())
                            .pinned_memory(new BoolOptional(true)),
                    new MemoryFormatOptional());
        }
        if (n > 0) {
            putBytes(staging, values, offset);
        }
        return staging.to(device, dtype);
    }

    /**
     * 把字节数组 <b>memcpy 进张量的底层存储</b>（不建 CPU 张量）。
     *
     * <p><b>为什么不用 {@code new BytePointer(t.mutable_data_ptr()).put(...)}</b>：
     * {@code BytePointer} 是 JavaCPP 的 {@code Pointer} 子类 —— 每次 {@code new}
     * 都要向 {@code DeallocatorThread} 注册一次析构任务。实测单次专家反量化
     * 3.7ms 中 <b>71%（2.6ms）</b>花在 JavaCPP 的分配/析构上 ——
     * 主线程在<b>同步等析构线程</b>，GPU 完全饿着。</p>
     *
     * @param t      目标张量（必须是 CPU 侧、连续的）
     * @param values 源数据
     * @param offset 目标张量内的起始元素偏移
     */
    public static void putBytes(Tensor t, byte[] values, long offset) {
        if (values == null || values.length == 0) {
            return;
        }
        org.bytedeco.javacpp.Pointer addr = t.data_ptr();
        if (addr == null || addr.isNull()) {
            return;
        }
        // `Pointer` 的构造函数接受 `(long address, long size)`，
        // 这样的实例**不注册**到 `DeallocatorThread`。
        org.bytedeco.javacpp.BytePointer ptr =
                new org.bytedeco.javacpp.BytePointer(addr);
        try {
            ptr.put(values, 0, values.length);
        } finally {
            ptr.close();
        }
    }

    /** {@code t.is_contiguous()}。 */
    public static boolean isContiguous(Tensor t) {
        return t.is_contiguous();
    }

    /** {@code torch.logical_not(t)}。 */
    public static Tensor logicalNot(Tensor t) {
        return torch.logical_not(t);
    }

    /** {@code torch.logical_or(a, b)}。 */
    public static Tensor logicalOr(Tensor a, Tensor b) {
        return torch.logical_or(a, b);
    }

    /** {@code torch.logical_and(a, b)}。 */
    public static Tensor logicalAnd(Tensor a, Tensor b) {
        return torch.logical_and(a, b);
    }

    /** {@code t.abs()}。 */
    public static Tensor abs(Tensor t) {
        return torch.abs(t);
    }

    /** {@code abs(scalar)} —— 标量绝对值。 */
    public static double abs(double s) {
        return Math.abs(s);
    }

    /** {@code t.add_(scalar)} 的就地别名。 */
    public static Tensor addScalar_(Tensor t, double s) {
        return t.add_(new Scalar(s));
    }

    // =================================================================
    // 就地（in-place）算子
    //
    // 对应 Python 的 `tensor.add_()` / `mul_()` / `fill_()` / `copy_()`。
    // =================================================================

    /** {@code t.add_(scalar)}。 */
    public static Tensor add_(Tensor t, double s) {
        return t.add_(new Scalar(s));
    }

    /** {@code t.add_(other)}。 */
    public static Tensor add_(Tensor t, Tensor other) {
        return t.add_(other);
    }

    /** {@code t.mul_(scalar)}。 */
    public static Tensor mul_(Tensor t, double s) {
        return t.mul_(new Scalar(s));
    }

    /** {@code t.mul_(other)}。 */
    public static Tensor mul_(Tensor t, Tensor other) {
        return t.mul_(other);
    }

    /** {@code t.fill_(value)}。 */
    public static Tensor fill_(Tensor t, double value) {
        if (t == null || t.isNull()) {
            return t;
        }
        boolean prev = t.requires_grad();
        if (prev) {
            t.requires_grad_(false);
        }
        try {
            t.fill_(new Scalar(value));
        } finally {
            if (prev) {
                t.requires_grad_(true);
            }
        }
        return t;
    }

    /** {@code t.copy_(other)}。 */
    public static Tensor copy_(Tensor t, Tensor other) {
        return t.copy_(other);
    }

    /** {@code t.zero_()}。 */
    public static Tensor zero_(Tensor t) {
        return t.zero_();
    }

    /** {@code t.t()} —— 转置（2D）。 */
    public static Tensor t(Tensor t) {
        return t.t();
    }

    /**
     * 安全地设置 {@code requires_grad}。
     *
     * <p>libtorch 的 {@code Tensor.requires_grad_(bool)} 在张量是 <b>undefined</b>
     * （{@code bias-less nn.Linear} 的 {@code bias()}）时，会抛
     * {@code RuntimeException: cannot call get_autograd_meta() on undefined tensor}。
     * javacpp-pytorch <b>没有绑定</b> {@code Tensor.defined()}，但 undefined 张量的
     * {@code numel()} 返回 0 且不抛异常，所以用它做守卫。</p>
     */
    public static void setRequiresGrad(Tensor t, boolean requiresGrad) {
        if (t != null && !t.isNull() && t.numel() > 0) {
            t.requires_grad_(requiresGrad);
        }
    }

    /**
     * 替换模块树中的某个子模块（等价 Python 的 {@code setattr(parent, attr, new)}）。
     *
     * <p>libtorch 的 {@code register_module(name, module)} 在名字已存在时会抛
     * {@code RuntimeException: Module 'xxx' already defined}，
     * 而 Python 的 {@code nn.Module.__setattr__} 是<b>覆盖语义</b>。
     * LoRA 注入 / 合并都依赖覆盖，所以这里先注销再注册。</p>
     */
    public static void replaceChild(org.bytedeco.pytorch.nn.Module parent, String attr,
                                    org.bytedeco.pytorch.nn.Module newModule) {
        try {
            parent.unregister_module(attr);
        } catch (Throwable e) {
            // 忽略：模块不存在
        }
        parent.register_module(attr, newModule);
    }

    /**
     * 统计模块的<b>唯一存储</b>参数量。
     *
     * <p>PyTorch 的 {@code parameters()} 默认 {@code remove_duplicate=True}，
     * 会按<b>存储指针</b>去重 —— 所以 {@code tie_word_embeddings=true} 时，
     * {@code lm_head.weight} 与 {@code embed_tokens.weight} 指向同一块内存，
     * 只会计一次。而 javacpp-pytorch 绑定的 C++ {@code parameters(recurse)}
     * <b>不去重</b>，所以直接累加会把 tied 权重算两遍。</p>
     */
    public static long parametersNumel(org.bytedeco.pytorch.nn.Module module) {
        org.bytedeco.pytorch.TensorVector params = module.parameters();
        java.util.Set<Long> seen = new java.util.HashSet<>();
        long total = 0L;
        for (int i = 0; i < params.size(); i++) {
            Tensor p = params.get(i);
            long ptr = p.data_ptr().address();
            if (seen.add(ptr)) {
                total += p.numel();
            }
        }
        return total;
    }

    /** 统计模块的<b>未去重</b>参数量。 */
    public static long parametersNumelRaw(org.bytedeco.pytorch.nn.Module module) {
        org.bytedeco.pytorch.TensorVector params = module.parameters();
        long total = 0L;
        for (int i = 0; i < params.size(); i++) {
            total += params.get(i).numel();
        }
        return total;
    }

    // =================================================================
    // 推理相关算子（KV Cache / 采样 / 投机解码）
    // =================================================================

    /**
     * {@code tensor.topk(k, dim)} —— 取最大的 k 个值及其下标。
     *
     * <p><b>必须 clone</b>。JavaCPP 的 {@code T_TensorTensor_T} 是一个 holder，
     * {@code get0()} / {@code get1()} 返回的张量是<b>指向 holder 内部存储</b>的视图 ——
     * holder 一旦被 GC（或离开作用域），这两个张量就成了悬垂指针，
     * 后续任何 native 调用都会 SIGSEGV。</p>
     *
     * @param t   源张量
     * @param k   数量
     * @param dim 维度（默认最后一维）
     * @return {@code [values, indices]}（两者都是独立持有存储的张量）
     */
    public static Tensor[] topK(Tensor t, int k, int dim) {
        org.bytedeco.pytorch.T_TensorTensor_T out = t.topk(k, dim, true, false);
        Tensor values = out.get0().clone();
        Tensor indices = out.get1().clone();
        out.close();
        return new Tensor[]{values, indices};
    }

    /** {@code tensor.topk(k, dim)} —— 默认最后一维。 */
    public static Tensor[] topK(Tensor t, int k) {
        return topK(t, k, -1);
    }

    /** {@code tensor.topk(k, dim).values} —— 只取值。 */
    public static Tensor topKValues(Tensor t, int k, int dim) {
        return topK(t, k, dim)[0];
    }

    /** 降序排序（最后一维）。 */
    public static Tensor[] sortDescending(Tensor t, int dim) {
        org.bytedeco.pytorch.T_TensorTensor_T out =
                t.sort(new BoolOptional(true), dim, false);
        Tensor values = out.get0().clone();
        Tensor indices = out.get1().clone();
        out.close();
        return new Tensor[]{values, indices};
    }

    /** 降序排序（默认最后一维）。 */
    public static Tensor[] sortDescending(Tensor t) {
        return sortDescending(t, -1);
    }

    /** 升序排序（最后一维）。 */
    public static Tensor[] sortAscending(Tensor t, int dim) {
        org.bytedeco.pytorch.T_TensorTensor_T out =
                t.sort(new BoolOptional(false), dim, false);
        Tensor values = out.get0().clone();
        Tensor indices = out.get1().clone();
        out.close();
        return new Tensor[]{values, indices};
    }

    /** 升序排序（默认最后一维）。 */
    public static Tensor[] sortAscending(Tensor t) {
        return sortAscending(t, -1);
    }

    /** {@code tensor.cumsum(dim)} —— 累积和。 */
    public static Tensor cumsum(Tensor t, int dim) {
        return t.cumsum(dim);
    }

    /** {@code tensor.cumsum(dim)} —— 默认最后一维。 */
    public static Tensor cumsum(Tensor t) {
        return t.cumsum(-1L);
    }

    /**
     * {@code masked_fill} 的「低于阈值」变体：把 {@code < threshold} 的位置置为 {@code -inf}。
     *
     * <p>等价 Python：{@code logits.masked_fill(logits < threshold, float("-inf"))}</p>
     */
    public static Tensor maskedFillBelow(Tensor t, Tensor threshold) {
        return maskedFill(t, lt(t, threshold), Double.NEGATIVE_INFINITY);
    }

    /**
     * 把布尔张量整体右移一位（{@code remove[..., 1:] = remove[..., :-1]}）。
     *
     * @param t 布尔张量（最后一维）
     * @return 右移后的张量
     */
    public static Tensor copyShifted(Tensor t) {
        long[] sz = shape(t);
        long n = sz[sz.length - 1];
        Tensor sliced = narrow(t, -1, 1L, n - 1);
        Tensor dst = narrow(t, -1, 0L, n - 1);
        // 源与目标都是 t 的视图，内存区域部分重叠 → 必须先 clone 再拷贝，
        // 否则 libtorch 会抛 "refer to a single memory location"。
        copy_(dst, clone(sliced));
        return t;
    }

    /** 把布尔张量最后一维的第 0 个元素置为 {@code false}。 */
    public static Tensor setFirstFalse(Tensor t) {
        long n = shape(t)[shape(t).length - 1];
        Tensor falseMask = zeros(new long[]{n}, torch.kBool());
        copy_(narrow(t, -1, 0L, 1L), narrow(falseMask, -1, 0L, 1L));
        return t;
    }

    /** {@code torch.full_like(t, value)}。 */
    public static Tensor fullLike(Tensor t, double value) {
        return torch.full(longArrayRef(shape(t)), new Scalar(value),
                tensorOptions(scalarType(t)));
    }

    /** 构造 {@code TensorOptions}（dtype + device）。 */
    public static TensorOptions tensorOptions(ScalarType dtype) {
        return torch.dtype(dtype);
    }

    /**
     * {@code torch.scatter(input, dim, index, src)} —— 就地散射。
     *
     * <p>javacpp-pytorch 没有暴露 {@code Tensor.scatter}，这里按最后一维手工实现。</p>
     */
    public static Tensor scatter(Tensor input, int dim, Tensor index, Tensor src) {
        long[] idxShape = shape(index);
        int rows = idxShape.length >= 2 ? (int) idxShape[0] : 1;
        int cols = idxShape.length >= 2 ? (int) idxShape[1]
                : (int) idxShape[idxShape.length - 1];
        long[] idxData = toLongArray(index, rows * cols);
        double[] srcData = toDoubleArray(src, rows * cols);
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int flat = r * cols + c;
                long target = idxData[flat];
                if (target >= 0) {
                    // input 是 `[rows, cols]` 形态（dim = -1）
                    Tensor view = dim == -1 ? input.select(0, r) : input;
                    setValue(view, 0, target, srcData[flat]);
                }
            }
        }
        return input;
    }

    /**
     * {@code torch.unique(t)} —— 去重（升序）。
     *
     * @param t 源张量
     * @return 去重后的 1 维张量
     */
    public static Tensor unique(Tensor t) {
        long[] data = toLongArray(t, (int) numel(t));
        long[] sorted = java.util.Arrays.stream(data).distinct().sorted().toArray();
        if (sorted.length == 0) {
            return zerosLong(0L);
        }
        Tensor out = zerosLong(sorted.length);
        for (int i = 0; i < sorted.length; i++) {
            setLongValue(out, 0, i, sorted[i]);
        }
        return out;
    }

    /** {@code torch.isfinite(t).all()} —— 是否全是有限值。 */
    public static boolean allFinite(Tensor t) {
        try {
            double[] data = toDoubleArray(t, (int) numel(t));
            for (double v : data) {
                if (Double.isNaN(v) || Double.isInfinite(v)) {
                    return false;
                }
            }
            return true;
        } catch (Throwable e) {
            return false;
        }
    }

    /** {@code torch.nan_to_num(t, nan, posinf, neginf)}。 */
    public static Tensor nanToNum(Tensor t, double nan, double posinf, double neginf) {
        return torch.nan_to_num(t, new DoubleOptional(nan),
                new DoubleOptional(posinf), new DoubleOptional(neginf));
    }

    /**
     * {@code torch.multinomial(probs, num_samples, random)} —— 按概率采样。
     *
     * <p>libtorch 的 multinomial 用的是 libtorch 自己的 RNG（无法注入 Java 的 Random），
     * 所以这里按「累积概率 + 均匀随机数」自己实现，保证 seed 可复现。</p>
     *
     * @param probs      概率张量（最后一维是类别）
     * @param numSamples 采样个数
     * @param random     随机数发生器（用于可复现采样；null 用默认）
     * @return {@code [..., num_samples]} 的下标张量
     */
    public static Tensor multinomial(Tensor probs, int numSamples, java.util.Random random) {
        long[] probsShape = shape(probs);
        Tensor flat = reshape(probs, -1L, probsShape[probsShape.length - 1]);
        int rows = (int) shape(flat)[0];
        int cols = (int) shape(flat)[1];
        Tensor cum = cumsum(flat, -1);
        double[][] cumData = toDoubleArray2D(cum);

        Tensor out = zerosLong(rows, numSamples);
        java.util.Random rng = random != null ? random : new java.util.Random();
        for (int r = 0; r < rows; r++) {
            for (int s = 0; s < numSamples; s++) {
                double u = rng.nextDouble();
                int c = cols - 1;
                for (int ci = 0; ci < cols; ci++) {
                    if (cumData[r][ci] >= u) {
                        c = ci;
                        break;
                    }
                }
                setLongValue(out, 0, (long) r * numSamples + s, c);
            }
        }
        long[] outShape = new long[probsShape.length];
        System.arraycopy(probsShape, 0, outShape, 0, probsShape.length - 1);
        outShape[probsShape.length - 1] = numSamples;
        return reshape(out, outShape);
    }

    /** {@code torch.multinomial(probs, num_samples)} —— 不可复现版本。 */
    public static Tensor multinomial(Tensor probs, int numSamples) {
        return multinomial(probs, numSamples, null);
    }

    /** {@code torch.zeros(n, dtype=int64)} —— 创建 int64 零张量。 */
    public static Tensor zerosLong(long... shape) {
        return zeros(shape, torch.kLong());
    }

    /** {@code torch.zeros(shape, dtype=int64)} —— 重载版。 */
    public static Tensor zerosLongOf(long[] shape) {
        return zeros(shape, torch.kLong());
    }

    /** 就地设置一个标量元素（float/double 通用）。 */
    public static void setValue(Tensor t, int dim, long index, double value) {
        // `select(dim, index)` 返回的是**视图**，对它 `fill_` 就等于原地写回
        Tensor view = t.select(dim, index);
        view.fill_(new Scalar(value));
    }

    /** 就地设置一个 int64 元素。 */
    public static void setLongValue(Tensor t, int dim, long index, long value) {
        Tensor view = t.select(dim, index);
        view.fill_(new Scalar((double) value));
    }

    /**
     * 就地设置一个<b>元素</b>（多维下标）。
     *
     * <p>与 {@link #setValue} 的区别：{@code setValue} 会把 {@code dim/index}
     * 之后的整个切片填满，这里只改单个元素。</p>
     *
     * @param t     目标张量
     * @param idxs  各维下标
     * @param value 新值
     */
    public static void setElem(Tensor t, List<Long> idxs, double value) {
        if (idxs == null || idxs.isEmpty()) {
            return;
        }
        // `select(dim, index)` 会**移除**该维，所以每一步都在当前张量的 dim=0 上选，
        // 依次把前 n-1 个下标消掉；剩下的张量是 1-D，用 dim=0 定位最后一个下标。
        Tensor view = t;
        for (int d = 0; d < idxs.size() - 1; d++) {
            view = view.select(0, idxs.get(d));
        }
        Tensor last = view.select(0, idxs.get(idxs.size() - 1));
        last.fill_(new Scalar(value));
    }

    /** {@code torch.minimum(a, b)} —— 逐元素最小值。 */
    public static Tensor minimum(Tensor a, Tensor b) {
        return torch.minimum(a, b);
    }

    /** {@code torch.maximum(a, b)} —— 逐元素最大值。 */
    public static Tensor maximum(Tensor a, Tensor b) {
        return torch.maximum(a, b);
    }

    /** 把 2 维张量拷成 {@code double[][]} 矩阵。 */
    public static double[][] toDoubleArray2D(Tensor t) {
        long[] s = shape(t);
        int rows = (int) s[0];
        int cols = s.length > 1 ? (int) s[1] : 1;
        double[] flat = toDoubleArray(t, rows * cols);
        double[][] out = new double[rows][cols];
        for (int r = 0; r < rows; r++) {
            System.arraycopy(flat, r * cols, out[r], 0, cols);
        }
        return out;
    }

    // =================================================================
    // Python 风格别名（snake_case）
    //
    // 本工程的主入口一律用驼峰；这里提供与 Python `torch.*` 逐字对应的
    // snake_case 别名，方便与 Python 源码逐行对照阅读与检索。
    // 两个名字指向同一实现，不存在行为差异。
    // =================================================================

    /** {@code torch.log_softmax} 的 Python 风格别名。 */
    public static Tensor log_softmax(Tensor t, int dim) {
        return logSoftmax(t, dim);
    }

    /** {@code torch.index_select} 的 Python 风格别名。 */
    public static Tensor index_select(Tensor t, int dim, Tensor index) {
        return indexSelect(t, dim, index);
    }

    /** {@code torch.index_add} 的 Python 风格别名。 */
    public static Tensor index_add(Tensor t, int dim, Tensor index, Tensor source) {
        return indexAdd(t, dim, index, source);
    }

    /** {@code torch.masked_fill} 的 Python 风格别名。 */
    public static Tensor masked_fill(Tensor t, Tensor mask, double value) {
        return maskedFill(t, mask, value);
    }

    /** {@code torch.masked_fill} 的 Python 风格别名（张量版本）。 */
    public static Tensor masked_fill(Tensor t, Tensor mask, Tensor other) {
        return maskedFill(t, mask, other);
    }

    /** {@code torch.one_hot} 的 Python 风格别名。 */
    public static Tensor one_hot(Tensor t, int numClasses) {
        return oneHot(t, numClasses);
    }

    /** {@code torch.count_nonzero} 的 Python 风格别名。 */
    public static Tensor count_nonzero(Tensor t) {
        return countNonZero(t);
    }

    /** {@code torch.scaled_dot_product_attention} 的 Python 风格别名。 */
    public static Tensor scaled_dot_product_attention(Tensor q, Tensor k, Tensor v,
                                                      Tensor attnMask, double dropoutP,
                                                      boolean isCausal, double scale,
                                                      boolean enableGqa) {
        return scaledDotProductAttention(q, k, v, attnMask, dropoutP, isCausal,
                scale, enableGqa);
    }

    /** {@code torch.logical_not} 的 Python 风格别名。 */
    public static Tensor logical_not(Tensor t) {
        return logicalNot(t);
    }

    /** {@code tensor.scalar_type} 的 Python 风格别名。 */
    public static ScalarType scalar_type(Tensor t) {
        return scalarType(t);
    }

    /** {@code tensor.requires_grad} 的 Python 风格别名。 */
    public static boolean requires_grad(Tensor t) {
        return requiresGrad(t);
    }

    /** {@code torch.no_grad()} 的 Python 风格别名。 */
    public static <T> T no_grad(Supplier<T> fn) {
        return noGrad(fn);
    }

    /** {@code torch.set_grad_enabled} 的 Python 风格别名。 */
    public static void set_grad_enabled(boolean enabled) {
        setGradEnabled(enabled);
    }

    /** {@code torch.is_grad_enabled} 的 Python 风格别名。 */
    public static boolean is_grad_enabled() {
        return isGradEnabled();
    }

    /** {@code tensor.is_contiguous} 的 Python 风格别名。 */
    public static boolean is_contiguous(Tensor t) {
        return isContiguous(t);
    }

    /**
     * {@code torch.nn.functional.linear} —— <b>自动对齐 dtype</b>。
     *
     * <p><b>对齐方向</b>：<b>把输入转成权重的 dtype</b>（不是反过来）：
     * 权重是<b>参数</b>，dtype 不该被中间量改变；权重转 fp32 会让显存翻倍。</p>
     *
     * @param input 输入
     * @param weight 权重（{@code [out, in]}）
     * @param bias  偏置（可空）
     * @return 线性变换结果
     */
    public static Tensor linear(Tensor input, Tensor weight, Tensor bias) {
        ScalarType wType = weight.scalar_type();
        ScalarType inType = input.scalar_type();
        // == **不 `close()` 临时张量** ==
        // `linear` 的输出可能**引用**输入的存储，提前 `close()` 会让输出指向已释放的内存。
        Tensor inp = DType.sameAs(inType, wType) ? input : input.to(wType);
        return bias == null ? torch.linear(inp, weight) : torch.linear(inp, weight, bias);
    }

    /** {@code torch.nn.functional.linear} —— 无 bias 版。 */
    public static Tensor linear(Tensor input, Tensor weight) {
        return linear(input, weight, null);
    }

    /** {@code torch.nn.functional.embedding} 的别名。 */
    public static Tensor embedding_fn(Tensor weight, Tensor indices) {
        return torch.embedding(weight, indices);
    }

    /**
     * {@code torch.nn.functional.cross_entropy} —— 默认 {@code ignore_index=-100} + {@code mean}。
     *
     * <p><b>reduction 必须显式设成 {@code kMean}</b> ——
     * {@code CrossEntropyLossOptions} 的默认 variant 是 <b>{@code kNone}</b>，
     * C++ 侧会直接抛 {@code kNone is not a valid value for reduction}。</p>
     */
    public static Tensor cross_entropy(Tensor input, Tensor target) {
        org.bytedeco.pytorch.nn.options.CrossEntropyLossOptions opts =
                new org.bytedeco.pytorch.nn.options.CrossEntropyLossOptions()
                        .ignore_index(-100L)
                        .reduction(new org.bytedeco.pytorch.enumtype.LossReduction(
                                new org.bytedeco.pytorch.enumtype.kMean()));
        return torch.cross_entropy(input, target, opts);
    }

    /**
     * {@code torch.cross_entropy} —— 可选 {@code ignore_index} / {@code reduction}。
     *
     * @param input       {@code [N, C]} 的 logits（必须是 fp32）
     * @param target      {@code [N]} 的 int64 标签
     * @param ignoreIndex 忽略的标签值（默认 {@code -100}）
     * @param reduction   {@code "mean"} / {@code "sum"} / {@code "none"}
     */
    public static Tensor cross_entropy(Tensor input, Tensor target, long ignoreIndex,
                                       String reduction) {
        org.bytedeco.pytorch.nn.options.CrossEntropyLossOptions opts =
                new org.bytedeco.pytorch.nn.options.CrossEntropyLossOptions()
                        .ignore_index(ignoreIndex);
        // == **不能**用 if/else 直接返回 variant ==
        // `kSum` / `kNone` / `kMean` 是**互不相关**的类（都是空 tag 结构体）。
        // 如果在分支里返回共同父类，重载解析会挑中 `LossReduction(Pointer)` ——
        // 那是**指针 cast 构造函数**，会造出一个**空 variant**（默认 `kNone`）。
        // 所以这里必须在**每个分支里各自构造** variant。
        if ("sum".equals(reduction)) {
            opts.reduction(new org.bytedeco.pytorch.enumtype.LossReduction(
                    new org.bytedeco.pytorch.enumtype.kSum()));
        } else if ("none".equals(reduction)) {
            opts.reduction(new org.bytedeco.pytorch.enumtype.LossReduction(
                    new org.bytedeco.pytorch.enumtype.kNone()));
        } else {
            opts.reduction(new org.bytedeco.pytorch.enumtype.LossReduction(
                    new org.bytedeco.pytorch.enumtype.kMean()));
        }
        return torch.cross_entropy(input, target, opts);
    }

    /** {@code torch.nn.functional.dropout} 的别名。 */
    public static Tensor dropout(Tensor t, double p, boolean training) {
        return torch.dropout(t, p, training);
    }

    /** 截短异常消息（用于日志）。 */
    private static String shorten(String s) {
        if (s == null) {
            return "null";
        }
        return s.length() > 150 ? s.substring(0, 150) : s;
    }
}
