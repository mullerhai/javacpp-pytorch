package org.bytedeco.pytorch.serving.onnxruntime;

/**
 * ONNX 张量的元素类型。
 *
 * <p>本项目用 {@code org.bytedeco:onnxruntime}（JavaCPP 绑定 ORT 的 C++ API），
 * 不再依赖官方 {@code com.microsoft.onnxruntime} 的 {@code ai.onnxruntime.OnnxJavaType}
 * —— 后者不暴露任何算子 / OpSchema 结构，且与 JavaCPP preset 自带的同名类冲突。
 *
 * <p>枚举顺序与 ORT 的 {@code ONNXTensorElementDataType} 一致，数值可以直接
 * 喂给 {@code OrtApi::CreateTensorWithDataAsOrtValue}。
 */
public enum ONNXTensorType {

    UNKNOWN(0),
    FLOAT(1),
    UINT8(2),
    INT8(3),
    UINT16(4),
    INT16(5),
    INT32(6),
    INT64(7),
    STRING(8),
    BOOL(9),
    FLOAT16(10),
    DOUBLE(11),
    UINT32(12),
    UINT64(13),
    COMPLEX64(14),
    COMPLEX128(15),
    BFLOAT16(16),
    FLOAT8E4M3FN(17),
    FLOAT8E4M3FNUZ(18),
    FLOAT8E5M2(19),
    FLOAT8E5M2FNUZ(20),
    UINT4(21),
    INT4(22),
    FLOAT4E2M1(23);

    private final int value;

    ONNXTensorType(int value) {
        this.value = value;
    }

    /** ORT {@code ONNXTensorElementDataType} 的数值。 */
    public int value() {
        return value;
    }

    /** 按数值解析（越界或未知返回 {@link #UNKNOWN}）。 */
    public static ONNXTensorType fromValue(int value) {
        for (ONNXTensorType t : values()) {
            if (t.value == value) return t;
        }
        return UNKNOWN;
    }

    /** 小写类型名，例如 {@code float32}。 */
    public String typeName() {
        switch (this) {
            case FLOAT: return "float32";
            case DOUBLE: return "float64";
            case INT64: return "int64";
            case INT32: return "int32";
            case INT16: return "int16";
            case INT8: return "int8";
            case UINT8: return "uint8";
            case UINT16: return "uint16";
            case UINT32: return "uint32";
            case UINT64: return "uint64";
            case BOOL: return "bool";
            case STRING: return "string";
            case FLOAT16: return "float16";
            case BFLOAT16: return "bfloat16";
            default: return "unknown";
        }
    }
}
