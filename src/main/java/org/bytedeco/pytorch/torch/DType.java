package org.bytedeco.pytorch.torch;

import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

/**
 * 张量类型（dtype）工具。
 *
 * <p>对应 Python 侧散落在各处的 {@code torch.float32} / {@code torch.bfloat16} 等枚举。</p>
 *
 * <p><b>JavaCPP 的 {@code ScalarType} 有两个坑</b>：</p>
 * <ol>
 *   <li><b>不能用 {@code ==} 比较</b>。{@code torch.kFloat()} 每次调用都会返回一个
 *       <b>新的包装对象</b>，而它的 {@code equals()} 是按 native 指针比较的，
 *       所以 {@code tensor.scalar_type() == torch.kFloat()} <b>永远为 false</b>
 *       （即使底层 dtype 完全一样）。</li>
 *   <li><b>{@code ordinal()} 不可靠</b>。JavaCPP 每次调用 {@code tensor.scalar_type()}
 *       都会新建一个枚举包装对象，它的 Java {@code ordinal()} 恒为 {@code 0}
 *       （枚举常量顺序与 PyTorch 的 {@code ScalarType} 数值不一致）。</li>
 * </ol>
 *
 * <p><b>正确做法</b>：读 {@code ScalarType.value}（public byte 字段），
 * 它就是 PyTorch {@code at::ScalarType} 的原始数值：</p>
 * <pre>
 * Byte=0, Char=1, Short=2, Int=3, Long=4, Half=5, Float=6, Double=7,
 * ComplexHalf=8, ComplexFloat=9, ComplexDouble=10, Bool=11,
 * QInt8=12, QUInt8=13, QInt32=14, BFloat16=15, ...
 * </pre>
 */
public final class DType {

    private DType() { }

    /** fp32 —— Python 的 {@code torch.float32}。 */
    public static final ScalarType Float32 = torch.kFloat();

    /** fp16 —— Python 的 {@code torch.float16}。 */
    public static final ScalarType Float16 = torch.kHalf();

    /** bf16 —— Python 的 {@code torch.bfloat16}。 */
    public static final ScalarType BFloat16 = torch.kBFloat16();

    /** fp64 —— Python 的 {@code torch.float64}。 */
    public static final ScalarType Float64 = torch.kDouble();

    /** int64 —— Python 的 {@code torch.int64}。 */
    public static final ScalarType Int64 = torch.kLong();

    /** int32 —— Python 的 {@code torch.int32}。 */
    public static final ScalarType Int32 = torch.kInt();

    /** bool —— Python 的 {@code torch.bool}。 */
    public static final ScalarType Bool = torch.kBool();

    // ---- PyTorch at::ScalarType 数值常量 --------------------------------

    public static final int BYTE = 0;
    public static final int CHAR = 1;
    public static final int SHORT = 2;
    public static final int INT = 3;
    public static final int LONG = 4;
    public static final int HALF = 5;
    public static final int FLOAT = 6;
    public static final int DOUBLE = 7;
    public static final int COMPLEX_HALF = 8;
    public static final int COMPLEX_FLOAT = 9;
    public static final int COMPLEX_DOUBLE = 10;
    public static final int BOOL = 11;
    public static final int QINT8 = 12;
    public static final int QUINT8 = 13;
    public static final int QINT32 = 14;
    public static final int BFLOAT16 = 15;

    /**
     * 取 {@code ScalarType} 的原始数值（PyTorch {@code at::ScalarType} 的值）。
     *
     * @param t 类型
     * @return 数值；{@code t} 为 null 时返回 -1
     */
    public static int value(ScalarType t) {
        return t == null ? -1 : t.value;
    }

    /**
     * 判断两个 {@code ScalarType} 是否相同（按 PyTorch 原始数值比较）。
     *
     * @param a 类型 A
     * @param b 类型 B
     * @return 是否相同
     */
    public static boolean sameAs(ScalarType a, ScalarType b) {
        if (a == null || b == null) {
            return a == b;
        }
        return a.value == b.value;
    }

    /**
     * 判断是否为浮点类型（fp16 / bf16 / fp32 / fp64）。
     *
     * @param t 类型
     * @return 是否为浮点
     */
    public static boolean isFloating(ScalarType t) {
        int v = value(t);
        return v == HALF || v == FLOAT || v == DOUBLE || v == BFLOAT16;
    }

    /**
     * 把 Python 侧的 dtype 字符串映射为 {@code ScalarType}。
     *
     * @param name Python 风格 dtype 名
     * @return 对应的 {@code ScalarType}
     * @throws IllegalArgumentException 名字不认识时
     */
    public static ScalarType fromName(String name) {
        String n = name == null ? "" : name.toLowerCase(java.util.Locale.ROOT);
        switch (n) {
            case "float32": case "float": case "fp32": case "f32":
                return Float32;
            case "float16": case "half": case "fp16": case "f16":
                return Float16;
            case "bfloat16": case "bf16":
                return BFloat16;
            case "float64": case "double": case "fp64": case "f64":
                return Float64;
            case "int64": case "long":
                return Int64;
            case "int32": case "int":
                return Int32;
            case "bool":
                return Bool;
            default:
                throw new IllegalArgumentException(
                        "未知的 dtype '" + name
                        + "'（支持 float32/float16/bfloat16/float64/int64/int32/bool）");
        }
    }

    /**
     * {@code ScalarType} → Python 风格 dtype 字符串（用于写 {@code config.json}）。
     *
     * @param t 待转换的类型
     * @return dtype 名
     */
    public static String toName(ScalarType t) {
        switch (value(t)) {
            case HALF:     return "float16";
            case FLOAT:    return "float32";
            case DOUBLE:   return "float64";
            case BFLOAT16: return "bfloat16";
            case LONG:     return "int64";
            case INT:      return "int32";
            case BOOL:     return "bool";
            case BYTE:     return "uint8";
            case CHAR:     return "int8";
            case SHORT:    return "int16";
            default:       return "unknown";
        }
    }

    /**
     * 每个元素占用的字节数（对应 Python 的 {@code torch.finfo(dtype).bits // 8}）。
     *
     * @param t 张量类型
     * @return 字节数（bool 按 1 字节算）
     */
    public static int elementSizeBytes(ScalarType t) {
        switch (value(t)) {
            case DOUBLE:   return 8;
            case HALF:     return 2;
            case FLOAT:    return 4;
            case BFLOAT16: return 2;
            case LONG:     return 8;
            case INT:      return 4;
            case BOOL:     return 1;
            case BYTE:     return 1;
            case CHAR:     return 1;
            case SHORT:    return 2;
            default:       return 4;
        }
    }
}
