/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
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
 */
package org.bytedeco.pytorch.onnx;
import org.bytedeco.pytorch.quantizer.*;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;

/**
 * 纯 Java 的 ONNX protobuf 线格式编码器。
 *
 * <h2>为什么不用 javacpp 的 protobuf 绑定</h2>
 *
 * <p>javacpp 的 {@code org.bytedeco:onnx} preset 把 protobuf 的
 * {@code std::string} 字段绑成 {@code BytePointer}，但那些
 * {@code set_allocated_*} / {@code release_*} 方法是
 * <b>所有权转移</b>语义 —— protobuf 会接管指针并用 {@code delete}
 * 释放它。而 JavaCPP 的 {@code BytePointer} 是用 JavaCPP 自己的
 * 分配器（{@code javacppmalloc}）分配的，两者不匹配：</p>
 *
 * <ul>
 *   <li>{@code set_allocated_x(new BytePointer("s"))} → 字段读出来是
 *       {@code null}（protobuf 把 JavaCPP 指针当成了 {@code std::string*}，
 *       但内部 {@code std::string} 的 SSO/小字符串优化导致读出空）。</li>
 *   <li>{@code release_x()} → 直接 SIGSEGV
 *       （{@code StringAdapter<char>::operator char*()} 崩）。</li>
 *   <li>{@code mutable_x()} → 字段未设置时返回 {@code null}，
 *       没法写。</li>
 * </ul>
 *
 * <p>所以这里直接按 protobuf 的<b>线格式规范</b>编码字节，
 * 完全不碰 javacpp 的所有权语义 —— 产物是标准 ONNX，
 * ONNX Runtime / Python onnx 都能正常读。</p>
 *
 * <h2>线格式速查</h2>
 * <pre>
 * varint  : 0xxxxxxx 变长整数（int32/int64/bool/enum）
 * 64-bit   : 固定 8 字节小端（fixed64 / double）
 * 32-bit   : 固定 4 字节小端（fixed32 / float）
 * length   : varint 长度前缀 + 原始字节（string / bytes / 嵌套消息）
 * tag      : (field_number &lt;&lt; 3) | wire_type
 *   wire_type 0 = varint, 1 = 64bit, 2 = length, 5 = 32bit
 * </pre>
 */
public final class ONNXProtoEncoder {

    // ---- wire type ----
    private static final int WIRE_VARINT = 0;
    private static final int WIRE_64BIT = 1;
    private static final int WIRE_LENGTH = 2;
    private static final int WIRE_32BIT = 5;

    // ---- ONNX 字段号（来自 onnx.proto3）----
    // ModelProto
    static final int MODEL_IR_VERSION = 1;
    static final int MODEL_PRODUCER_NAME = 2;
    static final int MODEL_PRODUCER_VERSION = 3;
    static final int MODEL_DOMAIN = 4;
    static final int MODEL_MODEL_VERSION = 5;
    static final int MODEL_DOC_STRING = 6;
    static final int MODEL_GRAPH = 7;
    static final int MODEL_OPSET_IMPORT = 8;

    // GraphProto
    static final int GRAPH_NODE = 1;
    static final int GRAPH_NAME = 2;
    static final int GRAPH_INITIALIZER = 5;
    static final int GRAPH_DOC_STRING = 10;
    static final int GRAPH_INPUT = 11;
    static final int GRAPH_OUTPUT = 12;
    static final int GRAPH_VALUE_INFO = 13;

    // NodeProto
    static final int NODE_INPUT = 1;
    static final int NODE_OUTPUT = 2;
    static final int NODE_NAME = 3;
    static final int NODE_OP_TYPE = 4;
    static final int NODE_ATTRIBUTE = 5;
    static final int NODE_DOC_STRING = 6;
    static final int NODE_DOMAIN = 7;

    // AttributeProto
    static final int ATTR_NAME = 1;
    static final int ATTR_F = 2;
    static final int ATTR_I = 3;
    static final int ATTR_S = 4;
    static final int ATTR_T = 5;
    static final int ATTR_G = 6;
    static final int ATTR_FLOATS = 7;
    static final int ATTR_INTS = 8;
    static final int ATTR_STRINGS = 9;
    static final int ATTR_TENSORS = 10;
    static final int ATTR_GRAPHS = 11;
    static final int ATTR_DOC_STRING = 13;
    static final int ATTR_TYPE_PROTO = 14;
    static final int ATTR_TYPE = 20;

    // TensorProto
    static final int TENSOR_DIMS = 1;
    static final int TENSOR_DATA_TYPE = 2;
    static final int TENSOR_FLOAT_DATA = 4;
    static final int TENSOR_INT32_DATA = 5;
    static final int TENSOR_STRING_DATA = 6;
    static final int TENSOR_INT64_DATA = 7;
    static final int TENSOR_NAME = 8;
    static final int TENSOR_RAW_DATA = 9;
    static final int TENSOR_DOUBLE_DATA = 10;
    static final int TENSOR_UINT64_DATA = 11;
    /** TensorProto.external_data（repeated StringStringEntryProto）。 */
    static final int TENSOR_EXTERNAL_DATA = 13;
    /** TensorProto.data_location（DataLocation 枚举）。 */
    static final int TENSOR_DATA_LOCATION = 14;

    /** DataLocation.EXTERNAL。 */
    static final int DATA_LOCATION_EXTERNAL = 1;

    // StringStringEntryProto
    static final int ENTRY_KEY = 1;
    static final int ENTRY_VALUE = 2;

    // ValueInfoProto
    static final int VALUE_INFO_NAME = 1;
    static final int VALUE_INFO_TYPE = 2;
    static final int VALUE_INFO_DOC_STRING = 3;

    // TypeProto
    static final int TYPE_TENSOR_TYPE = 1;
    static final int TYPE_SEQUENCE_TYPE = 4;
    static final int TYPE_MAP_TYPE = 5;
    static final int TYPE_OPTIONAL_TYPE = 9;
    static final int TYPE_DENOTATION = 6;

    // TypeProto.Tensor
    static final int TENSOR_TYPE_ELEM_TYPE = 1;
    static final int TENSOR_TYPE_SHAPE = 2;

    // TensorShapeProto
    static final int SHAPE_DIM = 1;

    // TensorShapeProto.Dimension
    static final int DIM_DIM_VALUE = 1;
    static final int DIM_DIM_PARAM = 2;
    static final int DIM_DENOTATION = 3;

    // OperatorSetIdProto
    static final int OPSET_DOMAIN = 1;
    static final int OPSET_VERSION = 2;

    // ---- AttributeProto.AttributeType ----
    static final int ATTR_TYPE_UNDEFINED = 0;
    static final int ATTR_TYPE_FLOAT = 1;
    static final int ATTR_TYPE_INT = 2;
    static final int ATTR_TYPE_STRING = 3;
    static final int ATTR_TYPE_TENSOR = 4;
    static final int ATTR_TYPE_GRAPH = 5;
    static final int ATTR_TYPE_FLOATS = 6;
    static final int ATTR_TYPE_INTS = 7;
    static final int ATTR_TYPE_STRINGS = 8;
    static final int ATTR_TYPE_TENSORS = 9;
    static final int ATTR_TYPE_GRAPHS = 10;
    static final int ATTR_TYPE_SPARSE_TENSOR = 11;
    static final int ATTR_TYPE_SPARSE_TENSORS = 12;
    static final int ATTR_TYPE_TYPE_PROTO = 13;
    static final int ATTR_TYPE_TYPE_PROTOS = 14;

    private ONNXProtoEncoder() { }

    // ==================================================================
    // 基础编码原语
    // ==================================================================

    /** 写 varint。 */
    static void varint(ByteArrayOutputStream out, long v) {
        while (true) {
            if ((v & ~0x7FL) == 0) {
                out.write((int) v);
                return;
            }
            out.write(((int) v & 0x7F) | 0x80);
            v >>>= 7;
        }
    }

    /** 写 tag。 */
    static void tag(ByteArrayOutputStream out, int field, int wire) {
        varint(out, ((long) field << 3) | wire);
    }

    /** 写 varint 字段。 */
    static void fieldVarint(ByteArrayOutputStream out, int field, long v) {
        tag(out, field, WIRE_VARINT);
        varint(out, v);
    }

    /** 写 int32 字段（负数按 10 字节 varint）。 */
    static void fieldInt32(ByteArrayOutputStream out, int field, int v) {
        tag(out, field, WIRE_VARINT);
        if (v >= 0) {
            varint(out, v);
        } else {
            varint(out, v);
        }
    }

    /** 写 64-bit 固定字段。 */
    static void fieldFixed64(ByteArrayOutputStream out, int field, long v) {
        tag(out, field, WIRE_64BIT);
        for (int i = 0; i < 8; i++) {
            out.write((int) ((v >>> (8 * i)) & 0xFF));
        }
    }

    /** 写 32-bit 固定字段（float）。 */
    static void fieldFloat(ByteArrayOutputStream out, int field, float v) {
        tag(out, field, WIRE_32BIT);
        int bits = Float.floatToIntBits(v);
        for (int i = 0; i < 4; i++) {
            out.write((bits >>> (8 * i)) & 0xFF);
        }
    }

    /** 写 double 字段。 */
    static void fieldDouble(ByteArrayOutputStream out, int field, double v) {
        tag(out, field, WIRE_64BIT);
        long bits = Double.doubleToLongBits(v);
        for (int i = 0; i < 8; i++) {
            out.write((int) ((bits >>> (8 * i)) & 0xFF));
        }
    }

    /** 写 length-delimited 字段（string / bytes）。 */
    static void fieldBytes(ByteArrayOutputStream out, int field, byte[] data) {
        tag(out, field, WIRE_LENGTH);
        varint(out, data.length);
        out.write(data, 0, data.length);
    }

    /** 写 length-delimited 字段（string，UTF-8）。 */
    static void fieldString(ByteArrayOutputStream out, int field, String s) {
        fieldBytes(out, field, s.getBytes(StandardCharsets.UTF_8));
    }

    /** 写嵌套消息字段。 */
    static void fieldMessage(ByteArrayOutputStream out, int field, byte[] msg) {
        fieldBytes(out, field, msg);
    }

    /**
     * 写 packed repeated varint 字段。
     *
     * <p>protobuf3 里 repeated int64 默认是 packed，但 ONNX 的
     * {@code dims} / {@code ints} 是 unpacked。两种都能被读端接受，
     * 这里按 ONNX 官方写法用 unpacked（逐个 varint）。</p>
     */
    static void fieldRepeatedInt64(ByteArrayOutputStream out, int field, long[] values) {
        for (long v : values) {
            fieldVarint(out, field, v);
        }
    }

    /** 写 packed repeated varint 字段。 */
    static void fieldPackedInt64(ByteArrayOutputStream out, int field, long[] values) {
        if (values == null || values.length == 0) {
            return;
        }
        ByteArrayOutputStream tmp = new ByteArrayOutputStream();
        for (long v : values) {
            varint(tmp, v);
        }
        fieldBytes(out, field, tmp.toByteArray());
    }

    /** 写 packed repeated float 字段。 */
    static void fieldPackedFloat(ByteArrayOutputStream out, int field, float[] values) {
        if (values == null || values.length == 0) {
            return;
        }
        ByteArrayOutputStream tmp = new ByteArrayOutputStream();
        for (float v : values) {
            int bits = Float.floatToIntBits(v);
            for (int i = 0; i < 4; i++) {
                tmp.write((bits >>> (8 * i)) & 0xFF);
            }
        }
        fieldBytes(out, field, tmp.toByteArray());
    }

    // ==================================================================
    // 消息级编码
    // ==================================================================

    /** 编码 ModelProto。 */
    public static byte[] encodeModel(byte[] graph, List<int[]> opsets, String producerName,
                                     String producerVersion, long irVersion) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        fieldVarint(out, MODEL_IR_VERSION, irVersion);
        if (producerName != null && !producerName.isEmpty()) {
            fieldString(out, MODEL_PRODUCER_NAME, producerName);
        }
        if (producerVersion != null && !producerVersion.isEmpty()) {
            fieldString(out, MODEL_PRODUCER_VERSION, producerVersion);
        }
        if (graph != null) {
            fieldMessage(out, MODEL_GRAPH, graph);
        }
        if (opsets != null) {
            for (int[] opset : opsets) {
                // opset = {domain, version}
                fieldMessage(out, MODEL_OPSET_IMPORT,
                        encodeOpSetId(opset[0] == 0 ? "" : null, opset[1]));
            }
        }
        return out.toByteArray();
    }

    /** 编码 OperatorSetIdProto。 */
    public static byte[] encodeOpSetId(String domain, long version) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        if (domain != null && !domain.isEmpty()) {
            fieldString(out, OPSET_DOMAIN, domain);
        }
        fieldVarint(out, OPSET_VERSION, version);
        return out.toByteArray();
    }

    /** 编码 GraphProto。 */
    public static byte[] encodeGraph(String name,
                                     List<byte[]> nodes,
                                     List<byte[]> initializers,
                                     List<byte[]> inputs,
                                     List<byte[]> outputs) {
        return encodeGraph(name, nodes, initializers, inputs, outputs, null);
    }

    /**
     * 编码 GraphProto（带 value_info）。
     *
     * @param valueInfo 中间张量的类型/形状声明；可为 {@code null}
     */
    public static byte[] encodeGraph(String name,
                                     List<byte[]> nodes,
                                     List<byte[]> initializers,
                                     List<byte[]> inputs,
                                     List<byte[]> outputs,
                                     List<byte[]> valueInfo) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        if (nodes != null) {
            for (byte[] n : nodes) {
                fieldMessage(out, GRAPH_NODE, n);
            }
        }
        if (name != null && !name.isEmpty()) {
            fieldString(out, GRAPH_NAME, name);
        }
        if (initializers != null) {
            for (byte[] t : initializers) {
                fieldMessage(out, GRAPH_INITIALIZER, t);
            }
        }
        if (inputs != null) {
            for (byte[] v : inputs) {
                fieldMessage(out, GRAPH_INPUT, v);
            }
        }
        if (outputs != null) {
            for (byte[] v : outputs) {
                fieldMessage(out, GRAPH_OUTPUT, v);
            }
        }
        // ★ value_info：中间张量的形状声明 ★
        //
        // ONNX Runtime 的**形状推断**依赖它 —— 很多算子（GRU / LSTM / RNN /
        // Reshape / Concat）在没有中间形状声明时推不出下游的维度，
        // 报 "First input tensor must have rank 3"、
        // "Can't merge shape info" 之类的错。
        if (valueInfo != null) {
            for (byte[] v : valueInfo) {
                fieldMessage(out, GRAPH_VALUE_INFO, v);
            }
        }
        return out.toByteArray();
    }

    /** 编码 NodeProto。 */
    public static byte[] encodeNode(String opType, String name, String domain,
                                    List<String> inputs, List<String> outputs,
                                    List<byte[]> attributes) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        if (inputs != null) {
            for (String s : inputs) {
                fieldString(out, NODE_INPUT, s == null ? "" : s);
            }
        }
        if (outputs != null) {
            for (String s : outputs) {
                fieldString(out, NODE_OUTPUT, s == null ? "" : s);
            }
        }
        if (name != null && !name.isEmpty()) {
            fieldString(out, NODE_NAME, name);
        }
        if (opType != null && !opType.isEmpty()) {
            fieldString(out, NODE_OP_TYPE, opType);
        }
        if (attributes != null) {
            for (byte[] a : attributes) {
                fieldMessage(out, NODE_ATTRIBUTE, a);
            }
        }
        if (domain != null && !domain.isEmpty()) {
            fieldString(out, NODE_DOMAIN, domain);
        }
        return out.toByteArray();
    }

    /** 编码 AttributeProto（整型）。 */
    public static byte[] encodeIntAttribute(String name, long value) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        fieldString(out, ATTR_NAME, name);
        fieldVarint(out, ATTR_I, value);
        fieldVarint(out, ATTR_TYPE, ATTR_TYPE_INT);
        return out.toByteArray();
    }

    /** 编码 AttributeProto（浮点）。 */
    public static byte[] encodeFloatAttribute(String name, float value) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        fieldString(out, ATTR_NAME, name);
        fieldFloat(out, ATTR_F, value);
        fieldVarint(out, ATTR_TYPE, ATTR_TYPE_FLOAT);
        return out.toByteArray();
    }

    /** 编码 AttributeProto（字符串）。 */
    public static byte[] encodeStringAttribute(String name, String value) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        fieldString(out, ATTR_NAME, name);
        fieldString(out, ATTR_S, value == null ? "" : value);
        fieldVarint(out, ATTR_TYPE, ATTR_TYPE_STRING);
        return out.toByteArray();
    }

    /** 编码 AttributeProto（整型列表）。 */
    public static byte[] encodeIntsAttribute(String name, long[] values) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        fieldString(out, ATTR_NAME, name);
        for (long v : values) {
            fieldVarint(out, ATTR_INTS, v);
        }
        fieldVarint(out, ATTR_TYPE, ATTR_TYPE_INTS);
        return out.toByteArray();
    }

    /** 编码 AttributeProto（浮点列表）。 */
    public static byte[] encodeFloatsAttribute(String name, float[] values) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        fieldString(out, ATTR_NAME, name);
        for (float v : values) {
            fieldFloat(out, ATTR_FLOATS, v);
        }
        fieldVarint(out, ATTR_TYPE, ATTR_TYPE_FLOATS);
        return out.toByteArray();
    }

    /** 编码 AttributeProto（张量）。 */
    public static byte[] encodeTensorAttribute(String name, byte[] tensor) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        fieldString(out, ATTR_NAME, name);
        fieldMessage(out, ATTR_T, tensor);
        fieldVarint(out, ATTR_TYPE, ATTR_TYPE_TENSOR);
        return out.toByteArray();
    }

    /** 编码 TensorProto（用 raw_data 承载）。 */
    public static byte[] encodeTensor(String name, int dataType, long[] dims, byte[] rawData) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        if (dims != null) {
            for (long d : dims) {
                fieldVarint(out, TENSOR_DIMS, d);
            }
        }
        fieldVarint(out, TENSOR_DATA_TYPE, dataType);
        if (name != null && !name.isEmpty()) {
            fieldString(out, TENSOR_NAME, name);
        }
        if (rawData != null && rawData.length > 0) {
            fieldBytes(out, TENSOR_RAW_DATA, rawData);
        }
        return out.toByteArray();
    }

    /**
     * 编码 TensorProto（<b>外部数据</b>形态）。
     *
     * <p>对齐 Python 的 {@code torch.onnx.export(..., external_data=True)}：
     * 权重不内嵌在 protobuf 里，而是写到外部文件；{@code TensorProto} 只保留
     * {@code data_location = EXTERNAL} 和三条 {@code external_data} 条目
     * （{@code location} / {@code offset} / {@code length}）。</p>
     *
     * @param name        张量名
     * @param dataType    ONNX elem_type
     * @param dims        各维长度
     * @param location    外部数据文件名（相对模型文件）
     * @param offset      在外部数据文件里的起始字节
     * @param length      数据长度（字节）
     * @return TensorProto 字节
     */
    public static byte[] encodeExternalTensor(String name, int dataType, long[] dims,
                                              String location, long offset, long length) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        if (dims != null) {
            for (long d : dims) {
                fieldVarint(out, TENSOR_DIMS, d);
            }
        }
        fieldVarint(out, TENSOR_DATA_TYPE, dataType);
        if (name != null && !name.isEmpty()) {
            fieldString(out, TENSOR_NAME, name);
        }
        // data_location = EXTERNAL
        fieldVarint(out, TENSOR_DATA_LOCATION, DATA_LOCATION_EXTERNAL);
        // external_data 条目
        fieldMessage(out, TENSOR_EXTERNAL_DATA,
                encodeEntry("location", location == null ? "" : location));
        fieldMessage(out, TENSOR_EXTERNAL_DATA,
                encodeEntry("offset", Long.toString(offset)));
        fieldMessage(out, TENSOR_EXTERNAL_DATA,
                encodeEntry("length", Long.toString(length)));
        return out.toByteArray();
    }

    /** 编码一个 StringStringEntryProto（{@code key} / {@code value}）。 */
    private static byte[] encodeEntry(String key, String value) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        fieldString(out, ENTRY_KEY, key);
        fieldString(out, ENTRY_VALUE, value);
        return out.toByteArray();
    }

    /** 编码 ValueInfoProto（带张量类型 + 形状）。 */
    public static byte[] encodeValueInfo(String name, int elemType, long[] shape) {
        return encodeValueInfo(name, elemType, shape, null);
    }

    /**
     * 编码 ValueInfoProto（支持<b>符号维度</b>）。
     *
     * <p>ONNX 的形状有两种表达：
     * <ul>
     *   <li>{@code dim_value} —— 具体长度（静态形状）</li>
     *   <li>{@code dim_param} —— 符号名（动态形状），例如 {@code "batch"}</li>
     * </ul>
     * 两者互斥，一维只能选其一。{@code symbolicDims} 给出的下标对应
     * 的维度写成 {@code dim_param}。</p>
     *
     * @param name        张量名
     * @param elemType    ONNX elem_type（&lt;= 0 表示不写类型）
     * @param shape       各维长度（可为 {@code null}）
     * @param symbolicDims 维度下标 → 符号名（可为 {@code null}）
     * @return ValueInfoProto 字节
     */
    public static byte[] encodeValueInfo(String name, int elemType, long[] shape,
                                         Map<Integer, String> symbolicDims) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        if (name != null && !name.isEmpty()) {
            fieldString(out, VALUE_INFO_NAME, name);
        }
        if (elemType > 0) {
            ByteArrayOutputStream type = new ByteArrayOutputStream();
            ByteArrayOutputStream tensorType = new ByteArrayOutputStream();
            fieldVarint(tensorType, TENSOR_TYPE_ELEM_TYPE, elemType);
            if (shape != null) {
                ByteArrayOutputStream shapeMsg = new ByteArrayOutputStream();
                for (int i = 0; i < shape.length; i++) {
                    ByteArrayOutputStream dim = new ByteArrayOutputStream();
                    String sym = symbolicDims == null ? null : symbolicDims.get(i);
                    if (sym != null && !sym.isEmpty()) {
                        // 符号维：写 dim_param，不写 dim_value
                        fieldString(dim, DIM_DIM_PARAM, sym);
                    } else {
                        fieldVarint(dim, DIM_DIM_VALUE, shape[i]);
                    }
                    fieldMessage(shapeMsg, SHAPE_DIM, dim.toByteArray());
                }
                fieldMessage(tensorType, TENSOR_TYPE_SHAPE, shapeMsg.toByteArray());
            }
            fieldMessage(type, TYPE_TENSOR_TYPE, tensorType.toByteArray());
            fieldMessage(out, VALUE_INFO_TYPE, type.toByteArray());
        }
        return out.toByteArray();
    }

    // ==================================================================
    // 张量数据
    // ==================================================================

    /**
     * 把 ATen Tensor 编码成 TensorProto 的 raw_data 字节。
     *
     * @param t    源张量（会先转 CPU + contiguous）
     * @param dtype ONNX elem_type
     * @return raw_data 字节；不支持的类型返回 null
     */
    public static byte[] rawDataOf(Tensor t, int dtype) {
        try {
            // 注意：contiguous() / cpu() 返回的是新的 Tensor 引用，
            // 必须用局部变量持有，否则在读数据时对象已被回收 → 访问已释放内存。
            Tensor c = t.contiguous();
            if (c == null || c.isNull()) {
                return null;
            }
            Tensor cpu = c.cpu();
            if (cpu == null || cpu.isNull()) {
                return null;
            }
            long n = cpu.numel();
            int esz = elementSizeOf(dtype);
            if (esz <= 0 || n <= 0) {
                return null;
            }
            byte[] bytes = new byte[(int) (n * esz)];
            // 用 data_ptr()（无类型检查的裸指针）拿原始字节。
            // 不能用 data_ptr_char()：那是类型检查过的 Char 指针，
            // 对 Float 张量会抛 "expected scalar type Char but found Float"。
            org.bytedeco.javacpp.Pointer p = cpu.data_ptr();
            if (p == null || p.isNull()) {
                return null;
            }
            // 包成 BytePointer 再按字节读（裸 Pointer 没有 get(byte[])）。
            org.bytedeco.javacpp.BytePointer bp = new org.bytedeco.javacpp.BytePointer(p);
            bp.get(bytes);
            return bytes;
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * ★ 分块把张量字节写进输出流 ★
     *
     * <p>用于<b>外部数据</b>通路：大模型的权重有好几个 GB，如果先
     * {@code rawDataOf()} 成一个完整的 {@code byte[]}，再写进
     * {@code ByteArrayOutputStream}，同一份权重会在 Java 堆上出现
     * 3 份（原始 byte[] + BAOS 内部缓冲 + {@code toByteArray()} 的结果）。
     * 1GB 权重 → 3GB 堆占用，在 16GB 机器上直接 OOM。</p>
     *
     * <p>这里改成：按 {@code CHUNK} 大小分段读、直接写进目标流，
     * 内存占用恒定在一个 8MB 缓冲。</p>
     *
     * @param t      源张量（会先转 CPU + contiguous）
     * @param dtype  ONNX elem_type
     * @param out    目标流
     * @return 写入的字节数；失败返回 -1
     */
    public static long writeRawDataTo(Tensor t, int dtype,
                                      java.io.OutputStream out) throws java.io.IOException {
        try {
            Tensor c = t.contiguous();
            if (c == null || c.isNull()) {
                return -1;
            }
            Tensor cpu = c.cpu();
            if (cpu == null || cpu.isNull()) {
                return -1;
            }
            long n = cpu.numel();
            int esz = elementSizeOf(dtype);
            if (esz <= 0 || n <= 0) {
                return -1;
            }
            org.bytedeco.javacpp.Pointer p = cpu.data_ptr();
            if (p == null || p.isNull()) {
                return -1;
            }
            org.bytedeco.javacpp.BytePointer bp = new org.bytedeco.javacpp.BytePointer(p);
            // 分块大小取 8MB —— 足够摊平系统调用开销，又不会撑爆堆。
            final int chunk = 8 * 1024 * 1024;
            long total = n * esz;
            long written = 0;
            byte[] buf = new byte[chunk];
            while (written < total) {
                int want = (int) Math.min(chunk, total - written);
                bp.position(written);
                bp.get(buf, 0, want);
                out.write(buf, 0, want);
                written += want;
            }
            return written;
        } catch (java.io.IOException e) {
            throw e;
        } catch (Throwable e) {
            return -1;
        }
    }

    /** ONNX elem_type 的字节数。 */
    public static int elementSizeOf(int dtype) {
        switch (dtype) {
            case 1:  return 4;  // FLOAT
            case 2:  return 1;  // UINT8
            case 3:  return 1;  // INT8
            case 4:  return 2;  // UINT16
            case 5:  return 2;  // INT16
            case 6:  return 4;  // INT32
            case 7:  return 8;  // INT64
            case 9:  return 1;  // BOOL
            case 10: return 2;  // FLOAT16
            case 11: return 8;  // DOUBLE
            case 12: return 4;  // UINT32
            case 13: return 8;  // UINT64
            case 16: return 2;  // BFLOAT16
            // ---- FP8：1 字节/元素 ----
            case 17: return 1;  // FLOAT8E4M3FN
            case 18: return 1;  // FLOAT8E4M3FNUZ
            case 19: return 1;  // FLOAT8E5M2
            case 20: return 1;  // FLOAT8E5M2FNUZ
            // 4-bit 类型（UINT4=21 / INT4=22）是**半字节打包**：两个元素挤在一个字节里，
            // 所以「每元素字节数」是 0.5 —— 这个 int 返回值表达不了。
            // 而且 ONNX 的 4-bit 权重只走 MatMulNBits / MatMulIntegerToFloat 算子，
            // 不能当普通张量存进 TensorProto。正确做法是走
            // {@link org.bytedeco.pytorch.quantizer.QuantExporter} 的
            // MatMulNBits 通路（见 VerifyQwenTextOnnxInt4）。
            // 这里返回 -1（不支持），让上层退回 initializer / 量化专用通路。
            default: return -1;
        }
    }

    /** 收集成 list 的小工具。 */
    static <T> List<T> listOf(T... items) {
        List<T> l = new ArrayList<>();
        for (T t : items) {
            l.add(t);
        }
        return l;
    }
}
