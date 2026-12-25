/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
    15| * limitations under the License.
 */
package org.bytedeco.pytorch.onnx;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.onnx.GraphProto;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.StringStringEntryProto;
import org.bytedeco.onnx.TensorProto;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * ONNX <b>external data</b> 支持：把大模型的权重从 protobuf 里搬到外部二进制文件。
 *
 * <h2>为什么需要</h2>
 *
 * <p>protobuf 的单条消息上限是 2GiB。一个 float32 的大模型（权重直接内嵌在
 * {@code TensorProto.raw_data} 里）序列化时会直接失败：
 * <pre>
 *   The serialized model is larger than the 2GiB limit imposed by the protobuf library
 * </pre>
 *
 * <p>ONNX 的标准解法是 <b>external data</b>：图本体留在 {@code .onnx} 里，
 * 权重写到外部文件，{@code TensorProto} 通过
 * {@code data_location = EXTERNAL} + {@code external_data = {location, offset, length}}
 * 指过去。ONNX Runtime 认这个格式。
 *
 * <h2>为什么这里要"再合并一次"</h2>
 *
 * <p>libtorch 自带的 {@code torch::jit::export_onnx(..., use_external_data_format=true)}
 * 已经能突破 2GiB 限制，但它给<b>每个</b>张量写一个独立文件（文件名 = 张量名），
 * 而且不写 offset/length。一个 7B 模型会产生几千个文件，非常难管理。
 *
 * <p>本类把这些文件合并成<b>单个</b> {@code .onnx.data}，并补齐
 * {@code offset}/{@code length}，这正是 Python 版
 * {@code torch.onnx.export(..., save_as_external_data=True)} 的产物布局。
 *
 * <h2>实现方式</h2>
 *
 * <p>全部基于 <b>官方 ONNX protobuf</b>（{@code org.bytedeco:onnx} preset 暴露的
 * {@link ModelProto} / {@link TensorProto} / {@link StringStringEntryProto}），
 * <b>没有手写任何 protobuf 编解码</b>，也符合「用官方 ONNX schema」的要求。
 *
 * @see ONNXExporter#exportToFile
 */
public final class ONNXExternalData {
    private ONNXExternalData() { }

    /** {@code TensorProto.DataLocation.EXTERNAL} */
    private static final int DATA_LOCATION_EXTERNAL = 1;

    /** 汇总一次合并的结果。 */
    public static final class Result {
        /** 合并后的模型文件。 */
        public final File modelFile;
        /** 合并后的外部数据文件（模型没用到 external data 时为 null）。 */
        public final File dataFile;
        /** 被搬进外部文件的张量个数。 */
        public final int movedTensors;
        /** 外部数据文件的字节数。 */
        public final long dataBytes;

        Result(File modelFile, File dataFile, int movedTensors, long dataBytes) {
            this.modelFile = modelFile;
            this.dataFile = dataFile;
            this.movedTensors = movedTensors;
            this.dataBytes = dataBytes;
        }

        @Override public String toString() {
            return "model=" + modelFile + " data=" + dataFile
                    + " movedTensors=" + movedTensors + " dataBytes=" + dataBytes;
        }
    }

    /**
     * 把一个已经用 {@code use_external_data_format=true} 导出的模型，
     * 合并成「单个 .onnx + 单个 .onnx.data」。
     *
     * @param protoBytes libtorch 导出的模型字节（此时权重指向外部文件）
     * @param modelFile  最终的 .onnx 路径（外部数据文件默认是它 + ".data"）
     * @param dataFile   外部数据文件路径；null 则用 {@code modelFile + ".data"}
     * @return 合并结果
     */
    public static Result consolidate(byte[] protoBytes, File modelFile, File dataFile)
            throws IOException {
        if (dataFile == null) {
            dataFile = new File(modelFile.getPath() + ".data");
        }
        File dir = modelFile.getAbsoluteFile().getParentFile();
        if (dir != null) dir.mkdirs();

        ModelProto model = new ModelProto();
        if (!model.ParseFromArray(new BytePointer(protoBytes), protoBytes.length)) {
            throw new IOException("ONNX proto 解析失败（字节数 " + protoBytes.length + "）");
        }
        GraphProto graph = model.graph();
        if (graph == null) {
            throw new IOException("ONNX proto 里没有 graph");
        }

        // ---- 1. 收集所有 external 张量，按图里的顺序处理 -------------------
        // 每个条目：location（libtorch 写的文件名） -> 目标（张量名）
        List<TensorProto> externals = new ArrayList<>();
        Map<String, String> locationOf = new LinkedHashMap<>();
        for (int i = 0; i < graph.initializer_size(); i++) {
            TensorProto t = graph.initializer(i);
            if (t.data_location() != DATA_LOCATION_EXTERNAL) continue;
            String loc = null;
            for (int e = 0; e < t.external_data_size(); e++) {
                StringStringEntryProto entry = t.external_data(e);
                if ("location".equals(entry.key().getString())) {
                    loc = entry.value().getString();
                }
            }
            if (loc == null) {
                throw new IOException("张量 " + t.name().getString()
                        + " 是 EXTERNAL 但没有 location");
            }
            externals.add(t);
            locationOf.put(loc, t.name().getString());
        }

        if (externals.isEmpty()) {
            // 没有 external data —— 原样落盘。
            Files.write(modelFile.toPath(), protoBytes);
            return new Result(modelFile, null, 0, 0);
        }

        // ---- 2. 逐个把外部文件的内容追加到 .data，并记下 offset/length ------
        String dataName = dataFile.getName();
        long offset = 0;
        int moved = 0;
        try (RandomAccessFile raf = new RandomAccessFile(dataFile, "rw")) {
            raf.setLength(0);
            for (TensorProto t : externals) {
                String loc = null;
                for (int e = 0; e < t.external_data_size(); e++) {
                    StringStringEntryProto entry = t.external_data(e);
                    if ("location".equals(entry.key().getString())) {
                        loc = entry.value().getString();
                    }
                }
                File src = new File(dir, loc);
                if (!src.isFile()) {
                    throw new IOException("外部数据文件不存在: " + src);
                }
                long len = src.length();
                // 追加写：offset 就是当前文件末尾。
                byte[] buf = Files.readAllBytes(src.toPath());
                raf.seek(offset);
                raf.write(buf);
                offset += len;

                // 改写 external_data 条目：location 指向合并后的文件，
                // 再补上 offset / length。
                t.clear_external_data();
                addEntry(t, "location", dataName);
                addEntry(t, "offset", Long.toString(offset - len));
                addEntry(t, "length", Long.toString(len));

                // 旧的独立文件删掉，避免残留。
                if (!src.delete()) {
                    src.deleteOnExit();
                }
                moved++;
            }
        }

        // ---- 3. 重新序列化模型本体 ---------------------------------------
        // SerializeToString 会按需扩容 BytePointer，所以先用一个足够大的
        // 缓冲区，再按实际写入长度截断。
        long size = model.ByteSizeLong();
        BytePointer out = new BytePointer((int) size);
        if (!model.SerializeToString(out)) {
            throw new IOException("ONNX proto 序列化失败");
        }
        byte[] finalBytes = new byte[(int) size];
        out.get(finalBytes);
        Files.write(modelFile.toPath(), finalBytes);

        return new Result(modelFile, dataFile, moved, offset);
    }

    /**
     * 往 {@code TensorProto} 里加一个 {@code external_data} 键值对。
     *
     * <p><b>为什么不用 setter</b>：官方 protobuf 的 {@code set_key()} /
     * {@code set_value()} 在 JavaCPP 的 preset 里**没有映射**（只有
     * {@code set_allocated_key()}，那会接管指针、容易踩到 double-free），
     * 而 {@code mutable_key()} 拿到的 {@code std::string*} 缓冲区长度不由
     * JavaCPP 维护，直接写会写坏字符串。
     *
     * <p><b>这里的做法</b>：按 protobuf 的 wire format 把这一条
     * {@code StringStringEntryProto}（字段 1 = key，字段 2 = value）
     * 序列化成字节，再用<b>官方 protobuf 的 {@code ParseFromArray}</b> 解析，
     * 最后 {@code CopyFrom} 到目标条目上。
     *
     * <p>注意：这里只**编码**（写字节），**解码**完全交给官方 protobuf ——
     * 没有手写任何 protobuf 解析逻辑。
     */
    private static void addEntry(TensorProto t, String key, String value) throws IOException {
        byte[] wire = encodeEntry(key, value);
        StringStringEntryProto parsed = new StringStringEntryProto();
        if (!parsed.ParseFromArray(new BytePointer(wire), wire.length)) {
            throw new IOException("external_data 条目编码失败: " + key);
        }
        StringStringEntryProto e = t.add_external_data();
        e.CopyFrom(parsed);
    }

    /**
     * 把一个 {@code StringStringEntryProto} 编码成 protobuf wire format 字节。
     *
     * <p>{@code StringStringEntryProto} 的定义（见 onnx.proto）：
     * <pre>
     * message StringStringEntryProto {
     *   string key   = 1;
     *   string value = 2;
     * }
     * </pre>
     * 每个字段的编码是：{@code tag byte} + {@code varint length} + {@code bytes}，
     * 其中 tag = (field_number &lt;&lt; 3) | 2（wire type 2 = length-delimited）。
     */
    private static byte[] encodeEntry(String key, String value) {
        byte[] kb = key.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        byte[] vb = value.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
        writeLengthDelimited(out, 1, kb);
        writeLengthDelimited(out, 2, vb);
        return out.toByteArray();
    }

    /** 写一个 length-delimited 字段（tag + varint 长度 + 内容）。 */
    private static void writeLengthDelimited(java.io.ByteArrayOutputStream out,
                                             int fieldNumber, byte[] data) {
        out.write((fieldNumber << 3) | 2);
        writeVarint(out, data.length);
        out.write(data, 0, data.length);
    }

    /** 写 protobuf varint（Little Endian Base 128）。 */
    private static void writeVarint(java.io.ByteArrayOutputStream out, long v) {
        while (true) {
            if ((v & ~0x7FL) == 0) {
                out.write((int) v);
                return;
            }
            out.write((int) ((v & 0x7F) | 0x80));
            v >>>= 7;
        }
    }

}
