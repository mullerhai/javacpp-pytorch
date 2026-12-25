package org.bytedeco.pytorch.serving.onnxruntime;

/**
 * 归一化后的模型 IO 元信息（名字 + shape + 元素类型）。
 *
 * <p>原先这里包的是官方 {@code ai.onnxruntime.ValueInfo}；现在统一走
 * JavaCPP 的 ONNX Runtime（{@code org.bytedeco:onnxruntime}），所以这个类
 * 不再持有任何 ORT 句柄，只保存纯 Java 的元信息。
 */
public final class NodeInfo {

    private final String typeString;
    private final long[] shape;
    private final ONNXTensorType elementType;

    public NodeInfo(String typeString, long[] shape, ONNXTensorType elementType) {
        this.typeString = typeString != null ? typeString : "";
        this.shape = shape != null ? shape : new long[0];
        this.elementType = elementType != null ? elementType : ONNXTensorType.UNKNOWN;
    }

    public String getTypeString() {
        return typeString;
    }

    public long[] getShape() {
        return shape;
    }

    public ONNXTensorType getElementType() {
        return elementType;
    }
}
