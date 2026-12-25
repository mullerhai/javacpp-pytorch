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

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/**
 * ONNX 导出产物 —— 对齐 Python 的 {@code torch.onnx.export(...)} 返回值。
 *
 * <p>Python 侧的两种典型用法：</p>
 * <pre>{@code
 * # 1) 直接写文件，返回值只是「顺手」给的
 * torch.onnx.export(model, (x,), "net.onnx", opset_version=18)
 *
 * # 2) 拿返回值再存一次（等价于传 f）
 * prog = torch.onnx.export(model, (x,), "net.onnx", opset_version=18)
 * prog.save("net.onnx")
 *
 * # 3) 不传 f，先拿 prog 再决定存哪
 * prog = torch.onnx.export(model, (x,), opset_version=18)
 * prog.save("net.onnx")
 * }</pre>
 *
 * <p>Java 侧对应：</p>
 * <pre>{@code
 * // 1) 直接写文件
 * Exports.onnx(model, new Tensor[]{x}, new File("net.onnx"), options);
 *
 * // 2) 拿产物再存一次
 * OnnxExportProgram prog = Exports.onnxProgram(model, new Tensor[]{x}, options);
 * prog.save(new File("net.onnx"));
 *
 * // 3) 外部数据：产物是「图 + 数据文件」两个文件
 * prog = Exports.onnxProgram(model, new Tensor[]{x},
 *         new Exports.Options().externalData(true));
 * prog.save(new File("big.onnx"));   // 产出 big.onnx + big.onnx_data
 * }</pre>
 *
 * @see Exports#onnxProgram
 */
public final class OnnxExportProgram {

    /** 导出的 ONNX ModelProto 字节。 */
    private final byte[] bytes;

    /** 生成的节点数。 */
    private final int nodeCount;

    /** 导出过程中的警告。 */
    private final List<String> warnings;

    /** 没有 ONNX 映射而被跳过的 ATen 算子。 */
    private final List<String> unmapped;

    /**
     * 外部数据文件名（相对模型文件）。
     *
     * <p>非 {@code null} 时，{@link #save(File)} 会额外写出这个文件。
     * Python 侧对应 {@code external_data=True} 产出的 {@code big.onnx_data}。</p>
     */
    private final String externalDataFileName;

    /** 外部数据字节（模型文件里只有 location/offset/length 指针）。 */
    private final byte[] externalData;

    /**
     * 外部数据是否<b>已经在磁盘上</b>（流式通路）。
     *
     * <p>为 {@code true} 时 {@link #save(File)} <b>不会</b>再写外部数据文件
     * —— 导出阶段已经直接写进目标目录了。</p>
     */
    private boolean externalDataOnDisk;

    /** 导出时用的动态形状约束（供报告 / 复检使用）。 */
    private final DynamicShapes dynamicShapes;

    OnnxExportProgram(byte[] bytes, int nodeCount, List<String> warnings,
                      List<String> unmapped, String externalDataFileName,
                      byte[] externalData, DynamicShapes dynamicShapes) {
        this.bytes = bytes;
        this.nodeCount = nodeCount;
        this.warnings = warnings == null ? new ArrayList<>() : new ArrayList<>(warnings);
        this.unmapped = unmapped == null ? new ArrayList<>() : new ArrayList<>(unmapped);
        this.externalDataFileName = externalDataFileName;
        this.externalData = externalData;
        this.dynamicShapes = dynamicShapes;
    }

    /**
     * 标记「外部数据已经在磁盘上」，{@link #save(File)} 不再重复写。
     */
    void markExternalDataOnDisk() {
        this.externalDataOnDisk = true;
    }

    /** 外部数据是否已经在磁盘上（流式通路）。 */
    public boolean isExternalDataOnDisk() {
        return externalDataOnDisk;
    }

    // ------------------------------------------------------------------
    // 访问器
    // ------------------------------------------------------------------

    /** 导出的 ONNX ModelProto 字节。 */
    public byte[] getBytes() {
        return bytes;
    }

    /** 生成的节点数。 */
    public int getNodeCount() {
        return nodeCount;
    }

    /** 导出过程中的警告。 */
    public List<String> getWarnings() {
        return warnings;
    }

    /** 没有 ONNX 映射而被跳过的 ATen 算子。 */
    public List<String> getUnmapped() {
        return unmapped;
    }

    /** 外部数据文件名（相对模型文件）；没开外部数据时为 {@code null}。 */
    public String getExternalDataFileName() {
        return externalDataFileName;
    }

    /** 外部数据字节；没开外部数据时为 {@code null}。 */
    public byte[] getExternalData() {
        return externalData;
    }

    /** 是否用了外部数据。 */
    public boolean hasExternalData() {
        return externalData != null;
    }

    /** 导出时用的动态形状约束。 */
    public DynamicShapes getDynamicShapes() {
        return dynamicShapes;
    }

    // ------------------------------------------------------------------
    // 保存
    // ------------------------------------------------------------------

    /**
     * 把产物写到磁盘。
     *
     * <p>开了外部数据时，会写出<b>两个</b>文件：
     * {@code model.onnx}（图本体）+ {@code model.onnx_data}（权重），
     * 与 Python 侧 {@code torch.onnx.export(..., external_data=True)} 一致。</p>
     *
     * @param file 模型文件路径
     * @return 模型文件
     * @throws IOException 写文件失败
     */
    public File save(File file) throws IOException {
        File dir = file.getAbsoluteFile().getParentFile();
        if (dir != null) dir.mkdirs();
        java.nio.file.Files.write(file.toPath(), bytes);
        // 流式通路：外部数据已经在磁盘上（导出时直接写进目标目录），不重复写。
        if (externalDataOnDisk) {
            return file;
        }
        if (externalData != null && externalDataFileName != null) {
            File dataFile = new File(file.getAbsoluteFile().getParentFile(),
                    externalDataFileName);
            java.nio.file.Files.write(dataFile.toPath(), externalData);
        }
        return file;
    }

    /**
     * 把产物写到磁盘（路径形式）。
     *
     * @param path 模型文件路径
     * @return 模型文件
     * @throws IOException 写文件失败
     */
    public File save(String path) throws IOException {
        return save(new File(path));
    }

    /** 中文诊断报告（对齐 Python 的 {@code report=True} 输出）。 */
    public String getReport() {
        StringBuilder sb = new StringBuilder();
        sb.append("\n=========== Java ONNX 导出诊断 ===========\n");
        sb.append("生成节点数   : ").append(nodeCount).append('\n');
        sb.append("模型字节数   : ").append(bytes.length).append('\n');
        if (externalData != null) {
            sb.append("外部数据文件 : ").append(externalDataFileName).append('\n');
            sb.append("外部数据字节 : ").append(externalData.length).append('\n');
        }
        if (dynamicShapes != null && !dynamicShapes.isEmpty()) {
            sb.append("动态形状     : ").append(dynamicShapes).append('\n');
        }
        if (!warnings.isEmpty()) {
            sb.append("警告 (").append(warnings.size()).append(" 条):\n");
            for (String w : warnings) {
                sb.append("  - ").append(w).append('\n');
            }
        }
        if (!unmapped.isEmpty()) {
            sb.append("未映射算子 (").append(unmapped.size()).append(" 个):\n");
            for (String u : unmapped) {
                sb.append("  - ").append(u).append('\n');
            }
        }
        sb.append("============================================\n");
        return sb.toString();
    }

    @Override
    public String toString() {
        return "OnnxExportProgram(nodes=" + nodeCount + ", bytes=" + bytes.length
                + (externalData != null ? ", external=" + externalDataFileName : "") + ')';
    }
}
