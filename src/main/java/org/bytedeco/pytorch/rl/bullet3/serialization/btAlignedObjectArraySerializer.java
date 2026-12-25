/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
package org.bytedeco.pytorch.rl.bullet3.serialization;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btAlignedObjectArray;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Serializer for Bullet's aligned object arrays.
 *
 * <p>Bullet uses aligned memory allocation for SIMD-optimized data structures.
 * This class handles serialization of these arrays, including proper padding
 * and alignment for compatibility with the Bullet binary format.</p>
 *
 * <p>Aligned arrays in Bullet include:</p>
 * <ul>
 *   <li>{@code btAlignedObjectArray<btVector3>} - Vertex arrays, normals</li>
 *   <li>{@code btAlignedObjectArray<int>} - Triangle indices</li>
 *   <li>{@code btAlignedObjectArray<btTriangleMeshShape>} - Mesh data</li>
 *   <li>{@code btAlignedObjectArray<btRigidBody>} - Physics bodies</li>
 * </ul>
 *
 * <p>Array serialization format:</p>
 * <pre>
 * +--------+--------+--------+--------+
 * | Array Length (int32)            |
 * +--------+--------+--------+--------+
 * | Element Size (int32)            |
 * +--------+--------+--------+--------+
 * | Padding (to 16-byte align)      |
 * +--------+--------+--------+--------+
 * | Element 0 Data                  |
 * +--------+--------+--------+--------+
 * | Element 1 Data                  |
 * +--------+--------+--------+--------+
 * | ...                             |
 * +--------+--------+--------+--------+
 * </pre>
 *
 * @see btSerializer
 * @see btDefaultSerializer
 * @see btAlignedObjectArray
 */
public class btAlignedObjectArraySerializer {

    /** Alignment boundary for SIMD operations (16 bytes). */
    public static final int SIMD_ALIGNMENT = 16;

    /**
     * Write a typed array to the serializer.
     *
     * <p>Handles the low-level details of array serialization including
     * length prefixing, element size specification, and alignment padding.</p>
     *
     * @param serializer the serializer to write to
     * @param array the array to serialize
     * @param elementSize the size of each element in bytes
     * @throws IOException if an I/O error occurs
     */
    public static void write(btSerializer serializer, Object array, int elementSize)
            throws IOException {
        if (array == null) {
            serializer.writeInt(0);  // Length = 0
            serializer.writeInt(0);  // Element size = 0
            return;
        }

        int length = getArrayLength(array);
        serializer.writeInt(length);
        serializer.writeInt(elementSize);

        // Write alignment padding if needed
        int currentPos = serializer.getCurrentBufferSize();
        int padding = btDefaultSerializer.getAlignmentPadding(
            currentPos, SIMD_ALIGNMENT);
        for (int i = 0; i < padding; i++) {
            serializer.writeChar((byte) 0);
        }

        // Write array data based on type
        writeArrayData(serializer, array, elementSize);
    }

    /**
     * Write a primitive double array.
     */
    public static void writeDoubleArray(btSerializer serializer, double[] array)
            throws IOException {
        if (array == null) {
            serializer.writeInt(0);
            serializer.writeInt(0);
            return;
        }

        serializer.writeInt(array.length);
        serializer.writeInt(8);  // sizeof(double)

        // Pad for alignment
        padToAlignment(serializer, 8);

        for (double val : array) {
            serializer.writeDouble(val);
        }
    }

    /**
     * Write a primitive float array.
     */
    public static void writeFloatArray(btSerializer serializer, float[] array)
            throws IOException {
        if (array == null) {
            serializer.writeInt(0);
            serializer.writeInt(0);
            return;
        }

        serializer.writeInt(array.length);
        serializer.writeInt(4);  // sizeof(float)

        padToAlignment(serializer, 4);

        for (float val : array) {
            serializer.writeFloat(val);
        }
    }

    /**
     * Write a primitive int array.
     */
    public static void writeIntArray(btSerializer serializer, int[] array)
            throws IOException {
        if (array == null) {
            serializer.writeInt(0);
            serializer.writeInt(0);
            return;
        }

        serializer.writeInt(array.length);
        serializer.writeInt(4);  // sizeof(int)

        padToAlignment(serializer, 4);

        for (int val : array) {
            serializer.writeInt(val);
        }
    }

    /**
     * Write a primitive short array.
     */
    public static void writeShortArray(btSerializer serializer, short[] array)
            throws IOException {
        if (array == null) {
            serializer.writeInt(0);
            serializer.writeInt(0);
            return;
        }

        serializer.writeInt(array.length);
        serializer.writeInt(2);  // sizeof(short)

        padToAlignment(serializer, 2);

        for (short val : array) {
            serializer.writeInt16(val);
        }
    }

    /**
     * Write a primitive byte array.
     */
    public static void writeByteArray(btSerializer serializer, byte[] array)
            throws IOException {
        if (array == null) {
            serializer.writeInt(0);
            serializer.writeInt(0);
            return;
        }

        serializer.writeInt(array.length);
        serializer.writeInt(1);  // sizeof(byte)

        // No alignment needed for bytes
        serializer.writeBytes(array, array.length);
    }

    /**
     * Read an aligned array from a buffer.
     *
     * @param buffer the input buffer
     * @return the deserialized array data
     */
    public static ArrayData read(ByteBuffer buffer) {
        int length = buffer.getInt();
        int elementSize = buffer.getInt();

        ArrayData data = new ArrayData();
        data.length = length;
        data.elementSize = elementSize;

        if (length == 0 || elementSize == 0) {
            data.data = new byte[0];
            return data;
        }

        // Calculate data size
        int dataSize = length * elementSize;

        // Read data
        data.data = new byte[dataSize];
        buffer.get(data.data);

        return data;
    }

    /**
     * Read a double array from a buffer.
     */
    public static double[] readDoubleArray(ByteBuffer buffer) {
        int length = buffer.getInt();
        int elementSize = buffer.getInt();

        if (length == 0) {
            return new double[0];
        }

        double[] result = new double[length];
        for (int i = 0; i < length; i++) {
            result[i] = buffer.getDouble();
        }
        return result;
    }

    /**
     * Read a float array from a buffer.
     */
    public static float[] readFloatArray(ByteBuffer buffer) {
        int length = buffer.getInt();
        int elementSize = buffer.getInt();

        if (length == 0) {
            return new float[0];
        }

        float[] result = new float[length];
        for (int i = 0; i < length; i++) {
            result[i] = buffer.getFloat();
        }
        return result;
    }

    /**
     * Read an int array from a buffer.
     */
    public static int[] readIntArray(ByteBuffer buffer) {
        int length = buffer.getInt();
        int elementSize = buffer.getInt();

        if (length == 0) {
            return new int[0];
        }

        int[] result = new int[length];
        for (int i = 0; i < length; i++) {
            result[i] = buffer.getInt();
        }
        return result;
    }

    /**
     * Read a short array from a buffer.
     */
    public static short[] readShortArray(ByteBuffer buffer) {
        int length = buffer.getInt();
        int elementSize = buffer.getInt();

        if (length == 0) {
            return new short[0];
        }

        short[] result = new short[length];
        for (int i = 0; i < length; i++) {
            result[i] = buffer.getShort();
        }
        return result;
    }

    /**
     * Read a byte array from a buffer.
     */
    public static byte[] readByteArray(ByteBuffer buffer) {
        int length = buffer.getInt();
        int elementSize = buffer.getInt();

        if (length == 0) {
            return new byte[0];
        }

        byte[] result = new byte[length];
        buffer.get(result);
        return result;
    }

    /**
     * Get the length of an array object.
     */
    private static int getArrayLength(Object array) {
        if (array instanceof Object[]) {
            return ((Object[]) array).length;
        } else if (array instanceof double[]) {
            return ((double[]) array).length;
        } else if (array instanceof float[]) {
            return ((float[]) array).length;
        } else if (array instanceof int[]) {
            return ((int[]) array).length;
        } else if (array instanceof short[]) {
            return ((short[]) array).length;
        } else if (array instanceof byte[]) {
            return ((byte[]) array).length;
        } else if (array instanceof long[]) {
            return ((long[]) array).length;
        } else if (array instanceof boolean[]) {
            return ((boolean[]) array).length;
        }
        return 0;
    }

    /**
     * Write array data to serializer.
     */
    private static void writeArrayData(btSerializer serializer, Object array,
                                       int elementSize) throws IOException {
        if (array instanceof double[]) {
            for (double val : (double[]) array) {
                serializer.writeDouble(val);
            }
        } else if (array instanceof float[]) {
            for (float val : (float[]) array) {
                serializer.writeFloat(val);
            }
        } else if (array instanceof int[]) {
            for (int val : (int[]) array) {
                serializer.writeInt(val);
            }
        } else if (array instanceof short[]) {
            for (short val : (short[]) array) {
                serializer.writeInt16(val);
            }
        } else if (array instanceof byte[]) {
            serializer.writeBytes((byte[]) array, ((byte[]) array).length);
        } else if (array instanceof long[]) {
            for (long val : (long[]) array) {
                serializer.writeInt64(val);
            }
        } else if (array instanceof Object[]) {
            for (Object obj : (Object[]) array) {
                if (obj instanceof btVector3Serializable) {
                    ((btVector3Serializable) obj).writeTo(serializer);
                }
            }
        }
    }

    /**
     * Add padding bytes to reach alignment boundary.
     */
    private static void padToAlignment(btSerializer serializer, int elementSize)
            throws IOException {
        int currentPos = serializer.getCurrentBufferSize();
        int padding = btDefaultSerializer.getAlignmentPadding(
            currentPos, SIMD_ALIGNMENT);
        for (int i = 0; i < padding; i++) {
            serializer.writeChar((byte) 0);
        }
    }

    /**
     * Convert raw array data to a typed array.
     *
     * @param data the raw array data
     * @param elementSize the size of each element
     * @param type the element type
     * @return the converted array
     */
    public static Object convertArray(byte[] data, int elementSize, Class<?> type) {
        int length = data.length / elementSize;
        if (type == double.class) {
            double[] result = new double[length];
            ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
                     .asDoubleBuffer().get(result);
            return result;
        } else if (type == float.class) {
            float[] result = new float[length];
            ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
                     .asFloatBuffer().get(result);
            return result;
        } else if (type == int.class) {
            int[] result = new int[length];
            ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
                     .asIntBuffer().get(result);
            return result;
        }
        return data;
    }

    /**
     * Container for deserialized array data.
     */
    public static class ArrayData {
        public int length;
        public int elementSize;
        public byte[] data;

        public ArrayData() {}

        public int getTotalSize() {
            return 8 + data.length;  // 4 + 4 + data
        }

        @Override
        public String toString() {
            return "ArrayData[length=" + length +
                   ", elementSize=" + elementSize +
                   ", dataSize=" + data.length + "]";
        }
    }

    /**
     * Interface for serializable vector types.
     */
    public interface btVector3Serializable {
        void writeTo(btSerializer serializer) throws IOException;
    }

    /**
     * Calculate alignment padding needed.
     *
     * @param currentPos the current position
     * @param alignment the target alignment
     * @return the number of padding bytes needed
     */
    public static int calculatePadding(int currentPos, int alignment) {
        return btDefaultSerializer.getAlignmentPadding(currentPos, alignment);
    }
}
