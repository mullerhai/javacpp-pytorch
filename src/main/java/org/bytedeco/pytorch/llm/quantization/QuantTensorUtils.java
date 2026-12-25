package org.bytedeco.pytorch.llm.quantization;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;

import static org.bytedeco.pytorch.global.torch.stack;

/**
 * 量化模块内部的张量工具。
 *
 * <p><b>为什么需要</b>：JavaCPP 生成的 {@code Tensor} API 里
 * 没有 {@code toFloatArray()} 这种便捷方法，
 * {@code TensorVector} 也没有 {@code toTensor()}。
 * 本类把「读浮点数组」「分块拼接」这些高频操作封装起来，
 * 避免每个量化器重复写 JNI 细节。</p>
 *
 * <p><b>内存安全</b>：{@link #readFloats} 会把张量搬到 CPU 并
 * <b>持有强引用</b>直到读完 —— 否则中间 Tensor 可能被 GC 回收，
 * 之后读指针就是野指针（这正是之前 GGUF 验证崩溃的根因）。</p>
 */
final class QuantTensorUtils {

    private QuantTensorUtils() {}

    /**
     * 读取张量的全部浮点值。
     *
     * @param t 输入张量
     * @return 展平后的浮点数组
     */
    static float[] readFloats(Tensor t) {
        // ★ 必须持有 cpuT 的强引用，否则 GC 回收后指针悬空 ★
        Tensor cpuT = t.contiguous().flatten().to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        long n = cpuT.numel();
        float[] out = new float[(int) n];
        if (n == 0) return out;
        FloatPointer fp = cpuT.data_ptr_float();
        for (int i = 0; i < out.length; i++) {
            out[i] = fp.get(i);
        }
        return out;
    }

    /**
     * 读取张量的全部双精度值。
     */
    static double[] readDoubles(Tensor t) {
        Tensor cpuT = t.contiguous().flatten().to(org.bytedeco.pytorch.global.torch.ScalarType.Double);
        long n = cpuT.numel();
        double[] out = new double[(int) n];
        if (n == 0) return out;
        org.bytedeco.javacpp.DoublePointer dp = cpuT.data_ptr_double();
        for (int i = 0; i < out.length; i++) {
            out[i] = dp.get(i);
        }
        return out;
    }

    /**
     * 沿第 0 维把分块拼回一个张量。
     *
     * @param chunks 分块列表
     * @param shape  目标形状
     * @return 拼接后的张量
     */
    static Tensor concatChunks(TensorVector chunks, long[] shape) {
        Tensor t = stack(chunks, 0);
        return t.reshape(shape);
    }

    /**
     * 按第 0 维分块。
     *
     * @param t    输入张量（至少 2 维）
     * @param dim  分块维度
     * @return 分块列表
     */
    static TensorVector chunkFirstDim(Tensor t, long dim) {
        return t.chunk(dim, 0);
    }

    /**
     * 计算张量第 0 维的每行元素数。
     */
    static int elementsPerChannel(Tensor t) {
        long[] shape = t.shape();
        long per = 1;
        for (int i = 1; i < shape.length; i++) per *= shape[i];
        return (int) Math.max(1, per);
    }
}
