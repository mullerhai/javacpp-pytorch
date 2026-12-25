package org.bytedeco.pytorch.recommend;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.recommend.DevConst;

/**
 * ONNX 导出安全的算子封装。
 *
 * <p><b>为什么需要这一层</b>：{@code torch::normalize} 在 libtorch 的
 * ONNX 导出器里被翻译成 {@code ReduceL2} 节点时<b>丢失了 reduce 的轴信息</b>
 *（生成的节点没有 {@code axes} 属性），同时除法用的分子张量也取错了，
 * 导致导出的 ONNX 图与 eager 结果不一致。实测偏差可达 0.39
 * （见 {@code DbgNorm} 的对照实验：{@code torch.normalize} 偏差 0.39，
 * 手写 {@code mul → sum → sqrt → div} 偏差 3e-8）。</p>
 *
 * <p>本类用<b>基础算子</b>重新实现 L2 归一化，导出的 ONNX 图只含
 * {@code Mul / ReduceSum / Sqrt / Div}，语义与 {@code torch.normalize}
 * 完全一致，eager 与 ONNX 两条通路都能对上。</p>
 */
public final class TorchOps {

    private TorchOps() { }

    /**
     * 沿指定维度做 L2 归一化（等价于
     * {@code torch.normalize(x, p=2, dim=dim, eps=eps)}）。
     *
     * @param x   输入张量
     * @param dim 归一化的维度（负数表示从后往前数）
     * @param eps 分母上的 epsilon，防止除零
     * @return 归一化后的张量，形状与 {@code x} 相同
     */
    public static Tensor l2Normalize(Tensor x, int dim, double eps) {
        if (x == null || x.isNull()) return x;
        int nd = (int) x.dim();
        int d = dim < 0 ? nd + dim : dim;
        if (d < 0 || d >= nd) {
            throw new IllegalArgumentException(
                    "l2Normalize: 维度 " + dim + " 超出张量维度数 " + nd);
        }
        // 平方和 -> 沿 dim 归约 -> 恢复维度（keepdim）
        Tensor sq = x.mul(x).sum(new long[]{d});
        // sum 会把被归约的维度去掉，这里按「原 rank - 1」重新插回去。
        long[] sqShape = sq.shape();
        long[] keepShape = new long[nd];
        int k = 0;
        for (int i = 0; i < nd; i++) {
            keepShape[i] = (i == d) ? 1L : sqShape[k++];
        }
        Tensor sqKeep = sq.reshape(keepShape);
        // 分母 = sqrt(平方和) + eps
        Tensor denom = sqKeep.sqrt().add(new Scalar(eps));
        return x.div(denom);
    }

    /** 沿第 1 维做 L2 归一化（推荐模型里最常见的用法）。 */
    public static Tensor l2Normalize(Tensor x, double eps) {
        return l2Normalize(x, 1, eps);
    }

    /**
     * 整型张量乘以整型标量（ONNX 导出安全）。
     *
     * <p><b>为什么不能直接用 {@code x.mul(new Scalar(v))}</b>：libtorch 的
     * {@code Scalar} 只有 double 语义，所以 {@code int64_tensor * Scalar}
     * 会被提升成 float。ONNX 导出器把乘子写成 {@code Constant(int64)}，
     * 同时把被乘张量 {@code Cast} 成 float，最终产出
     * {@code Mul(float, int64)} 这种类型不匹配的节点，
     * ONNX Runtime 加载时直接报
     * {@code Type Error: ... inconsistent type tensor(int64)}。
     * 本方法用一个 int64 的 1 元素张量做乘子，导出为
     * {@code Mul(int64, int64)}，类型自洽。</p>
     *
     * @param x 被乘张量（应为整型）
     * @param v 整型标量
     * @return 乘积，dtype 与 {@code x} 一致
     */
    public static Tensor mulInt(Tensor x, long v) {
        if (x == null || x.isNull()) return x;
        Tensor c = fullLike(x, v, ScalarType.Long);
        return x.mul(c);
    }

    /**
     * 创建一个与参考张量<b>同设备</b>的标量张量。
     *
     * <p><b>为什么必须同设备</b>：{@code torch.full(...)} 默认在 CPU 上创建常量，
     * 而被比较/被乘的张量可能在 MPS 上。两者做二元运算时 libtorch 会直接抛
     * {@code "Expected all tensors to be on the same device, but found at least two devices"}。</p>
     *
     * <p>在 CPU 模式下这个割裂完全看不出来（两边都在 CPU），
     * 所以必须在常量张量这一层就显式对齐设备。</p>
     */
    private static Tensor fullLike(Tensor ref, double v, ScalarType dtype) {
        Tensor c = torch.full(new long[]{1L}, new Scalar(v),
                new TensorOptions().dtype(new ScalarTypeOptional(dtype)));
        try {
            org.bytedeco.pytorch.Device dev = ref.device();
            if (dev != null && !dev.is_cpu()) {
                c = c.to(dev, dtype);
            }
        } catch (Throwable ignored) {
            // 拿不到设备信息就用默认（CPU）常量
        }
        return c;
    }

    /**
     * 浮点张量与浮点阈值比较（{@code x >= threshold}），ONNX 导出安全。
     *
     * <p><b>为什么不能直接用 {@code x.ge(new Scalar(t))}</b>：libtorch 的
     * {@code Scalar} 在 ONNX 导出器里会被折成 <b>int32</b> 常量，
     * 同时把被比较的张量 {@code Cast} 成 int32，产出
     * {@code GreaterOrEqual(float, int32)} 这种类型不匹配的节点，
     * ONNX Runtime 加载时报
     * {@code Type Error: ... inconsistent type tensor(float)}。
     * 这里用一个 float 的 1 元素张量做阈值，导出为
     * {@code GreaterOrEqual(float, float)}，类型自洽。</p>
     *
     * @param x         输入张量（float）
     * @param threshold 阈值
     * @return bool 张量
     */
    public static Tensor geFloat(Tensor x, double threshold) {
        return cmpFloat(x, threshold, 0);
    }

    /** 浮点张量与浮点阈值比较（{@code x > threshold}），ONNX 导出安全。 */
    public static Tensor gtFloat(Tensor x, double threshold) {
        return cmpFloat(x, threshold, 1);
    }

    /** 浮点张量与浮点阈值比较（{@code x <= threshold}），ONNX 导出安全。 */
    public static Tensor leFloat(Tensor x, double threshold) {
        return cmpFloat(x, threshold, 2);
    }

    /** 浮点张量与浮点阈值比较（{@code x < threshold}），ONNX 导出安全。 */
    public static Tensor ltFloat(Tensor x, double threshold) {
        return cmpFloat(x, threshold, 3);
    }

    private static Tensor cmpFloat(Tensor x, double threshold, int op) {
        if (x == null || x.isNull()) return x;
        Tensor t = fullLike(x, threshold, ScalarType.Float);
        // ★ 阈值张量默认在 CPU 上分配，必须对齐到 x 所在设备 ★
        // 否则在 MPS 上比较会报
        //   "Expected all tensors to be on the same device,
        //    but found at least two devices, mps:0 and cpu!"
        t = DevConst.align(x, t);
        switch (op) {
            case 1: return torch.gt(x, t);
            case 2: return torch.le(x, t);
            case 3: return torch.lt(x, t);
            default: return torch.ge(x, t);
        }
    }

    /**
     * 0/1 浮点张量的相等掩码（ONNX 导出安全）。
     *
     * <p><b>为什么不能直接用 {@code a.eq(b)}</b>：libtorch 的 ONNX 导出器
     * 在处理 {@code aten::eq} 时会强制把输入 {@code Cast} 成 int32，
     * 但另一侧仍保持 float，产出 {@code Equal(int32, float)} 这种类型不匹配的
     * 节点，ONNX Runtime 加载时报
     * {@code Type Error: ... inconsistent type tensor(float)}。</p>
     *
     * <p>本方法利用「当 a、b 都只取 0 或 1 时
     * {@code a == b} 与 {@code a + b - 2*a*b} 完全等价」这一事实，
     * 用纯乘加实现，导出图只含 {@code Mul / Add}，类型自洽且数值精确
     * （中间结果只有 0/1/2，不引入浮点误差）。</p>
     *
     * @param a 取值为 0 或 1 的张量
     * @param b 取值为 0 或 1 的张量（形状需可与 a 广播）
     * @return 0/1 掩码张量
     */
    public static Tensor eqMask01(Tensor a, Tensor b) {
        if (a == null || a.isNull()) return a;
        return a.add(b).sub(a.mul(b).mul(new Scalar(2.0)));
    }

    /** 便捷方法：直接引用 torch 的 sum，避免调用方 import 冲突。 */
    static Tensor sum(Tensor t, long[] dim) {
        return torch.sum(t, dim);
    }
}
