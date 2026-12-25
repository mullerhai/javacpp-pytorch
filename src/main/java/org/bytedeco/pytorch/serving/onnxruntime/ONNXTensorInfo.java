package org.bytedeco.pytorch.serving.onnxruntime;

import java.util.Objects;

/**
 * Information about a single tensor in the ONNX model.
 */
public final class ONNXTensorInfo {

    private final String name;
    private final String type;
    private final long[] shape;
    private final ONNXTensorType elementType;

    public ONNXTensorInfo(String name, String type, long[] shape, ONNXTensorType elementType) {
        this.name = Objects.requireNonNull(name, "name");
        this.type = type;
        this.shape = shape != null ? shape : new long[0];
        this.elementType = elementType;
    }

    /**
     * Get tensor name.
     */
    public String getName() {
        return name;
    }

    /**
     * Get tensor type.
     */
    public String getType() {
        return type;
    }

    /**
     * Get tensor shape.
     */
    public long[] getShape() {
        return shape;
    }

    /**
     * Get element type.
     */
    public ONNXTensorType getElementType() {
        return elementType;
    }

    /**
     * Get element type as string.
     */
    public String getElementTypeString() {
        if (elementType == null) return "unknown";
        return elementType.typeName();
    }

    /**
     * Get total number of elements.
     */
    public long getNumElements() {
        long count = 1;
        for (long dim : shape) {
            if (dim > 0) {
                count *= dim;
            }
        }
        return count;
    }

    /**
     * Check if shape is dynamic (contains unknown dimensions).
     */
    public boolean hasDynamicShape() {
        for (long dim : shape) {
            if (dim < 0) return true;
        }
        return false;
    }

    /**
     * Get shape as string.
     */
    public String getShapeString() {
        if (shape == null || shape.length == 0) {
            return "[]";
        }
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < shape.length; i++) {
            if (i > 0) sb.append(", ");
            if (shape[i] < 0) {
                sb.append("?").append(-shape[i]);
            } else {
                sb.append(shape[i]);
            }
        }
        sb.append("]");
        return sb.toString();
    }

    @Override
    public String toString() {
        return name + ": " + getElementTypeString() + " " + getShapeString();
    }
}
