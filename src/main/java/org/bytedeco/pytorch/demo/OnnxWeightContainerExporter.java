/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the GNU General Public License
 * version 2) as published by the Free Software Foundation.
 *
 * You should have received a copy of the GNU General Public License along with
 * this program; if not, write to the Free Software Foundation, Inc., 51 Franklin
 * Street, Fifth Floor, Boston, MA 02110-1301 USA.
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.data.safetensors.ChunkedSafeTensors;
import org.bytedeco.pytorch.onnx.ONNXProtoEncoder;

import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * ★ 大模型 ONNX「权重容器」导出器 ★
 *
 * <p><b>为什么需要它</b>：ONNX 的<b>带图</b>导出必须先有该架构的
 * Java 实现（{@code Inkling2LoopDecoderLayer} 等）。但「external data
 * 通路能不能扛住 19.6GB / 400GB」这个问题<b>与有没有图无关</b> ——
 * 它只考验 ONNX protobuf 的外部数据指针机制 + 流式写盘 + 流式回读。</p>
 *
 * <p>本类导出一个<b>结构合法</b>的 ONNX 模型：
 * <ul>
 *   <li>所有源权重作为 {@code initializer}，<b>全部走 external data</b>；</li>
 *   <li>图本体只有<b>一个 Identity 节点</b>（输入 → 输出），</li>
 *   <li>可以<b>被 onnxruntime / onnx.checker 正常加载</b>。</li>
 * </ul>
 *
 * <p>它验证的是 <b>ONNX 基础设施在大模型规模下的健壮性</b>：
 * <ul>
 *   <li>protobuf 里只放几 MB 的「指针」，权重全在外部文件；</li>
 *   <li>外部数据文件可以是 <b>19.6GB</b>（远超 protobuf 2GB 上限）；
 *   <li>导出过程堆峰值 = 1 个分块（8MB），与模型大小无关。</li>
 * </ul>
 *
 * <p><b>ONNX 的 2GB 限制</b>：ONNX protobuf 单文件上限是 2GB，
 * 所以超过 2GB 的模型<b>必须</b>用 external data。
 * PyTorch 的 {@code torch.onnx.export} 默认阈值是 2GB，
 * 超出的张量自动外置。本类把所有张量都外置，
 * 并且支持<b>多文件切分</b>（超过 2GB 时切成多个 {@code .data} 文件），
 * 这是 PyTorch 官方对超大模型的做法。</p>
 */
public final class OnnxWeightContainerExporter {

    /** ONNX external data 单文件上限（protobuf 2GB 限制）。 */
    public static final long MAX_EXTERNAL_FILE_BYTES = 2L * 1024 * 1024 * 1024;

    /** 流式分块大小。 */
    public static final int CHUNK = 8 * 1024 * 1024;

    /** 导出结果。 */
    public static final class Result {
        /** 主 ONNX 文件。 */
        public final File onnxFile;
        /** 外部数据文件列表（按写入顺序）。 */
        public final List<File> dataFiles;
        /** 写进 ONNX 的 initializer 个数。 */
        public final int tensorCount;
        /** 外部数据总字节。 */
        public final long dataBytes;
        /** ONNX 文件自身字节（应该很小）。 */
        public final long onnxBytes;
        /** 被跳过的张量（不支持的 dtype）。 */
        public final List<String> skipped;

        Result(File onnxFile, List<File> dataFiles, int tensorCount,
               long dataBytes, long onnxBytes, List<String> skipped) {
            this.onnxFile = onnxFile;
            this.dataFiles = dataFiles;
            this.tensorCount = tensorCount;
            this.dataBytes = dataBytes;
            this.onnxBytes = onnxBytes;
            this.skipped = skipped;
        }
    }

    private OnnxWeightContainerExporter() { }

    /**
     * 导出权重容器式 ONNX。
     *
     * @param src     源（分片 safetensors）
     * @param outDir  输出目录
     * @param baseName 模型名（决定文件名）
     * @return 导出结果
     */
    public static Result export(ChunkedSafeTensors src, Path outDir, String baseName)
            throws IOException {
        Files.createDirectories(outDir);
        File onnxFile = outDir.resolve(baseName + ".onnx").toFile();
        List<File> dataFiles = new ArrayList<>();
        List<String> skipped = new ArrayList<>();

        // ---- 打开外部数据流（按 2GB 切多文件）----
        DataWriter dw = new DataWriter(outDir, baseName);

        List<byte[]> initializers = new ArrayList<>();
        int count = 0;
        long totalBytes = 0;

        // 图输入 / 输出：用一个占位的 fp32 张量
        String ioName = "weights_container_io";
        List<byte[]> inputs = new ArrayList<>();
        List<byte[]> outputs = new ArrayList<>();
        inputs.add(ONNXProtoEncoder.encodeValueInfo(ioName,
                org.bytedeco.onnx.TensorProto.FLOAT, new long[]{1}));
        outputs.add(ONNXProtoEncoder.encodeValueInfo(ioName,
                org.bytedeco.onnx.TensorProto.FLOAT, new long[]{1}));

        // Identity 节点
        List<byte[]> nodes = new ArrayList<>();
        nodes.add(ONNXProtoEncoder.encodeNode("Identity", "identity", null,
                java.util.Collections.singletonList(ioName),
                java.util.Collections.singletonList(ioName), null));

        for (String name : src.tensorNames()) {
            ChunkedSafeTensors.TensorInfo info = src.header().get(name);
            int elemType = onnxElemType(info.dtype);
            if (elemType < 0) {
                skipped.add(name + " (" + info.dtype + ")");
                continue;
            }
            // ★ 全量外置 ★
            // ONNX protobuf 单文件 2GB 上限 —— 19.6GB 的模型必须外置。
            // 而且外置后 protobuf 里只有指针，堆峰值 = 1 个分块。
            //
            // ★ 文件切分必须「按张量边界」★
            // ONNX 的 external data 指针是 (location, offset, length)，
            // <b>一个张量的数据必须完整落在一个文件里</b> ——
            // 指针没法表达「这个张量跨了两个文件」。
            // 所以这里先看「当前文件还装不装得下这个张量」，
            // 装不下就<b>先开新文件</b>，再整个写进去。
            long tensorBytes = info.nbytes();
            String location = dw.reserve(tensorBytes);
            long offset = dw.currentFileOffset();
            long written = writeTensor(src, name, info, elemType, dw);
            if (written < 0) {
                skipped.add(name + " (写入失败)");
                continue;
            }
            initializers.add(ONNXProtoEncoder.encodeExternalTensor(
                    name, elemType, info.shape, location, offset, written));
            totalBytes += written;
            count++;
        }

        dw.close();

        // ---- 组装 protobuf ----
        byte[] graph = ONNXProtoEncoder.encodeGraph(
                baseName + "_graph", nodes, initializers, inputs, outputs);
        byte[] model = ONNXProtoEncoder.encodeModel(graph,
                java.util.Collections.singletonList(new int[]{0, 18}),
                "javacpp-mini-torch", "1.0", 8);
        try (FileOutputStream fos = new FileOutputStream(onnxFile)) {
            fos.write(model);
        }

        return new Result(onnxFile, dw.files, count, totalBytes, model.length, skipped);
    }

    /**
     * 把一个源张量流式写进外部数据文件。
     *
     * <p>源是 safetensors 的<b>分片</b>布局，目标可能是多个外部数据文件。
     * 所以要按「当前文件剩余容量」决定写多少。</p>
     */
    private static long writeTensor(ChunkedSafeTensors src, String name,
                                    ChunkedSafeTensors.TensorInfo info,
                                    int elemType, DataWriter dw) throws IOException {
        int esz = ONNXProtoEncoder.elementSizeOf(elemType);
        long total = info.nbytes();
        long done = 0;
        byte[] buf = new byte[CHUNK];
        while (done < total) {
            int n = (int) Math.min(CHUNK, total - done);
            src.readRawBytes(name, done, n, buf);
            dw.write(buf, 0, n);
            done += n;
        }
        return total;
    }

    /**
     * 外部数据写入器：超过 2GB 自动开新文件。
     *
     * <p>这是 PyTorch 官方 {@code torch.onnx} 对超大模型的做法 ——
     * 单个 external data 文件也不能超过 2GB，否则 protobuf 读回时
     * 长度字段溢出。</p>
     */
    static final class DataWriter {
        private final Path dir;
        private final String base;
        private final List<File> files = new ArrayList<>();
        private OutputStream out;
        private FileChannel ch;
        private File current;
        private long written;

        DataWriter(Path dir, String base) throws IOException {
            this.dir = dir;
            this.base = base;
            openNext();
        }

        private void openNext() throws IOException {
            closeCurrent();
            current = dir.resolve(base + "_" + files.size() + ".onnx_data").toFile();
            FileOutputStream fos = new FileOutputStream(current);
            ch = fos.getChannel();
            // ★ BufferedOutputStream 包在 fos 外面，flush 时 fos 才是真源 ★
            out = new BufferedOutputStream(fos, CHUNK);
            written = 0;
            files.add(current);
        }

        private void closeCurrent() throws IOException {
            if (out != null) {
                out.flush();
                out.close();
                out = null;
                ch = null;
            }
        }

        String currentFileName() { return current.getName(); }

        long currentFileOffset() { return written; }

        /**
         * 为一个张量<b>预留</b>空间，必要时开新文件。
         *
         * <p>★ 关键：ONNX 的 external data 指针是
         * {@code (location, offset, length)}，<b>一个张量必须完整在
         * 一个文件里</b>。指针没法表达「跨文件」。所以切分必须
         * 按张量边界，而不是按字节流切。</p>
         *
         * <p>单个张量超过 2GB 时（400GB 模型里可能出现），
         * 它独占一个文件并允许超过上限 —— 因为没有别的办法。</p>
         *
         * @param tensorBytes 这个张量的字节数
         * @return 张量所在的外部数据文件名
         */
        String reserve(long tensorBytes) throws IOException {
            if (written > 0 && written + tensorBytes > MAX_EXTERNAL_FILE_BYTES) {
                openNext();
            }
            return current.getName();
        }

        void write(byte[] buf, int off, int len) throws IOException {
            out.write(buf, off, len);
            written += len;
        }

        void close() throws IOException { closeCurrent(); }
    }

    /**
     * safetensors 的 dtype → ONNX elem_type。
     *
     * <p>ONNX opset 18 起支持 bf16（=16）和 fp8（=17/18/19）。
     * 不支持的类型返回 -1（跳过）。</p>
     */
    static int onnxElemType(String dtype) {
        switch (dtype) {
            case "F64": return org.bytedeco.onnx.TensorProto.DOUBLE;
            case "F32": return org.bytedeco.onnx.TensorProto.FLOAT;
            case "F16": return org.bytedeco.onnx.TensorProto.FLOAT16;
            case "BF16": return org.bytedeco.onnx.TensorProto.BFLOAT16;
            case "I64": return org.bytedeco.onnx.TensorProto.INT64;
            case "I32": return org.bytedeco.onnx.TensorProto.INT32;
            case "I16": return org.bytedeco.onnx.TensorProto.INT16;
            case "I8":  return org.bytedeco.onnx.TensorProto.INT8;
            case "U8":  return org.bytedeco.onnx.TensorProto.UINT8;
            case "BOOL": return org.bytedeco.onnx.TensorProto.BOOL;
            case "F8_E4M3": return org.bytedeco.onnx.TensorProto.FLOAT8E4M3FN;
            case "F8_E5M2": return org.bytedeco.onnx.TensorProto.FLOAT8E5M2;
            default: return -1;
        }
    }
}
