/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * or as provided by the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.enterprise;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/**
 * <b>企业级模型格式注册表</b> —— 以「内容嗅探」为准的格式判定。
 *
 * <p>企业运维不可能记住扩展名；{@code .pt} 甚至同时被 TorchScript / AOT /
 * 原生 pickle 三者使用。因此本类<b>永远以文件内容为准</b>，扩展名只作提示。</p>
 *
 * <table border="1">
 *   <caption>支持的格式（≥ 6 种）</caption>
 *   <tr><th>格式</th><th>扩展名</th><th>内容判据</th><th>可推理</th></tr>
 *   <tr><td>{@code SAFETENSORS}</td><td>.safetensors/.bin</td><td>8 字节 LE 长度 + JSON 头</td><td>是</td></tr>
 *   <tr><td>{@code TORCHSCRIPT}</td><td>.pt/.ptc</td><td>ZIP 含 {@code code/} 或 {@code constants.pkl}</td><td>是</td></tr>
 *   <tr><td>{@code AOT}</td><td>.ptm</td><td>ZIP 含 {@code bytecode.pkl}</td><td>是</td></tr>
 *   <tr><td>{@code PICKLE}</td><td>.pt/.pth/.pkl</td><td>ZIP 含 {@code .format_version} / {@code data.pkl}</td><td>是（需 config）</td></tr>
 *   <tr><td>{@code ONNX}</td><td>.onnx</td><td>裸 protobuf，字段 1 = ir_version</td><td>是</td></tr>
 *   <tr><td>{@code GGUF}</td><td>.gguf/.ggml</td><td>魔数 {@code GGUF}</td><td>是（需 config）</td></tr>
 *   <tr><td>{@code HDF5}</td><td>.h5/.hdf5</td><td>魔数 {@code \211HDF}</td><td>权重级</td></tr>
 *   <tr><td>{@code NUMPY}</td><td>.npy/.npz</td><td>魔数 {@code \211NUMPY}</td><td>权重级</td></tr>
 * </table>
 */
public final class EnterpriseModelFormat {

    /** 模型格式。 */
    public enum Format {
        /** safetensors 权重（HF 标准）。 */
        SAFETENSORS("safetensors", "safetensors"),
        /** TorchScript 归档（{@code torch.jit.save}）。 */
        TORCHSCRIPT("torchscript", "pt"),
        /** AOT（ahead-of-time）Inductor 归档。 */
        AOT("aot", "ptm"),
        /** Python 原生 pickle（{@code torch.save}）。 */
        PICKLE("pickle", "pkl"),
        /** ONNX ModelProto。 */
        ONNX("onnx", "onnx"),
        /** GGUF / GGML 量化容器。 */
        GGUF("gguf", "gguf"),
        /** HDF5 权重容器。 */
        HDF5("hdf5", "h5"),
        /** NumPy 数组容器。 */
        NUMPY("numpy", "npy");

        private final String key;
        private final String extension;

        Format(String key, String extension) {
            this.key = key;
            this.extension = extension;
        }

        /** 稳定标识（配置 / 命令行）。 */
        public String key() { return key; }

        /** 推荐后缀。 */
        public String extension() { return extension; }

        /** 是否自带计算图（可直接 forward）。 */
        public boolean hasGraph() {
            return this == ONNX || this == AOT || this == TORCHSCRIPT;
        }

        /** 是否为纯权重容器（需要 config.json 复原结构）。 */
        public boolean isWeightsOnly() {
            return this == SAFETENSORS || this == GGUF || this == PICKLE
                    || this == HDF5 || this == NUMPY;
        }

        @Override
        public String toString() { return key; }

        /** 按名称解析。 */
        public static Format parse(String name) {
            if (name == null) throw new IllegalArgumentException("格式名不能为 null");
            String n = name.trim().toLowerCase(Locale.ROOT).replace('-', '_');
            switch (n) {
                case "onnx": return ONNX;
                case "aot": case "ptm": case "inductor": return AOT;
                case "torchscript": case "jit": case "ts": case "jit_pt": return TORCHSCRIPT;
                case "pickle": case "pkl": case "native_pt": case "state_dict": case "pt": case "pth": return PICKLE;
                case "safetensors": case "safe_tensors": case "st": return SAFETENSORS;
                case "gguf": case "ggml": return GGUF;
                case "hdf5": case "h5": return HDF5;
                case "numpy": case "npy": case "npz": return NUMPY;
                default: throw new IllegalArgumentException("无法识别的模型格式: " + name);
            }
        }
    }

    /** 嗅探结果。 */
    public static final class Detection {
        /** 判定出的格式。 */
        public final Format format;
        /** 判定依据。 */
        public final String reason;
        /** 置信度 0..1。 */
        public final double confidence;
        /** 目录中的 config.json（可能为 null）。 */
        public final Path configJson;

        Detection(Format format, String reason, double confidence, Path configJson) {
            this.format = format;
            this.reason = reason;
            this.confidence = confidence;
            this.configJson = configJson;
        }

        @Override
        public String toString() {
            return "Detection{format=" + format + ", confidence=" + confidence
                    + ", reason=" + reason + '}';
        }
    }

    private EnterpriseModelFormat() {}

    // ==================================================================
    // 入口
    // ==================================================================

    /** 嗅探路径（文件或 HF 目录）。 */
    public static Detection detect(Path path) throws IOException {
        if (path == null) throw new IllegalArgumentException("path 不能为 null");
        if (!Files.exists(path)) {
            throw new IOException("路径不存在: " + path);
        }
        return Files.isDirectory(path) ? detectDirectory(path) : detectFile(path);
    }

    /** 嗅探 HF 风格目录。 */
    private static Detection detectDirectory(Path dir) throws IOException {
        Path cfg = dir.resolve("config.json");
        if (Files.isRegularFile(cfg)) {
            String declared = readDeclaredFormat(cfg);
            if (declared != null) {
                return new Detection(Format.parse(declared),
                        "config.json 声明 model_format=" + declared, 0.99, cfg);
            }
        }
        String[] ordered = {"safetensors", "gguf", "ptm", "pt", "pth", "pkl", "onnx", "h5", "npy"};
        for (String ext : ordered) {
            Path found = findFirst(dir, ext);
            if (found != null) {
                Detection d = detectFile(found);
                return new Detection(d.format, "目录内含 " + found.getFileName() + "（" + d.reason + "）",
                        d.confidence, Files.isRegularFile(cfg) ? cfg : null);
            }
        }
        throw new IOException("无法识别目录中的模型格式: " + dir);
    }

    /** 嗅探单个文件（以内容为准）。 */
    public static Detection detectFile(Path file) throws IOException {
        String name = file.getFileName().toString().toLowerCase(Locale.ROOT);
        byte[] head = readHead(file, 16);

        // ---- GGUF：魔数 "GGUF" ----
        if (head.length >= 4 && head[0] == 'G' && head[1] == 'G' && head[2] == 'U' && head[3] == 'F') {
            return new Detection(Format.GGUF, "魔数 GGUF", 1.0, null);
        }

        // ---- NumPy：魔数 \x93NUMPY ----
        if (head.length >= 6 && (head[0] & 0xFF) == 0x93 && head[1] == 'N' && head[2] == 'U'
                && head[3] == 'M' && head[4] == 'P' && head[5] == 'Y') {
            return new Detection(Format.NUMPY, "魔数 \\x93NUMPY", 1.0, null);
        }

        // ---- HDF5：魔数 \x89HDF\r\n\x1a\n ----
        if (head.length >= 8 && (head[0] & 0xFF) == 0x89 && head[1] == 'H' && head[2] == 'D'
                && head[3] == 'F' && head[4] == '\r' && head[5] == '\n' && head[6] == 0x1A && head[7] == '\n') {
            return new Detection(Format.HDF5, "魔数 \\x89HDF", 1.0, null);
        }

        // ---- safetensors：8 字节 LE 长度 + JSON ----
        if (head.length >= 8) {
            long jsonLen = littleEndianLong(head, 0);
            if (jsonLen > 0 && jsonLen < 100L * 1024 * 1024) {
                byte[] jsonHead = readAt(file, 8, (int) Math.min(jsonLen, 512));
                String s = new String(jsonHead, StandardCharsets.UTF_8).trim();
                if (s.startsWith("{") && Files.size(file) >= 8 + jsonLen) {
                    return new Detection(Format.SAFETENSORS,
                            "safetensors 头 (JSON 长度=" + jsonLen + ")", 0.99, null);
                }
            }
        }

        // ---- ZIP 系（ONNX 是裸 protobuf；TorchScript / AOT / 原生 pt 是 ZIP）----
        if (isZip(file)) {
            List<String> entries = inspectZip(file);
            // 判别优先级（按可靠性）：
            //   1. bytecode.pkl            → AOT
            //   2. .format_version         → 原生 torch.save（Python 独有标记）
            //   3. code/ 或 constants.pkl  → TorchScript
            //   4. 仅 data.pkl             → 原生 pickle
            if (contains(entries, "bytecode.pkl")) {
                return new Detection(Format.AOT, "ZIP 含 bytecode.pkl（AOT 归档）", 0.99, null);
            }
            if (contains(entries, ".format_version")) {
                return new Detection(Format.PICKLE, "ZIP 含 .format_version（Python 原生 torch.save）", 0.97, null);
            }
            if (hasDirectory(entries, "code/") || contains(entries, "constants.pkl")) {
                return new Detection(Format.TORCHSCRIPT, "ZIP 含 code/ 或 constants.pkl（TorchScript 归档）", 0.98, null);
            }
            if (contains(entries, "data.pkl")) {
                if (contains(entries, "aot_inductor") || contains(entries, "aot_module")) {
                    return new Detection(Format.AOT, "ZIP 含 data.pkl + AOT 标记", 0.98, null);
                }
                return new Detection(Format.PICKLE, "ZIP 含 data.pkl（Python 原生 pickle）", 0.95, null);
            }
            return new Detection(Format.PICKLE, "ZIP 归档但无标准条目", 0.5, null);
        }

        // ---- ONNX：裸 protobuf（field 1 = ir_version）----
        if (head.length >= 2 && head[0] == 0x08) {
            int ir = head[1] & 0xFF;
            if (ir >= 3 && ir <= 20) {
                return new Detection(Format.ONNX, "ONNX ModelProto (ir_version=" + ir + ")", 0.9, null);
            }
        }

        // ---- 裸 pickle：\x80 pickle 协议头 ----
        if (head.length >= 2 && (head[0] & 0xFF) == 0x80 && head[1] <= 0x05) {
            return new Detection(Format.PICKLE, "pickle 协议头 0x80", 0.9, null);
        }

        // ---- 兜底：扩展名 ----
        if (name.endsWith(".onnx")) return new Detection(Format.ONNX, "扩展名 .onnx", 0.8, null);
        if (name.endsWith(".gguf") || name.endsWith(".ggml")) return new Detection(Format.GGUF, "扩展名", 0.7, null);
        if (name.endsWith(".safetensors")) return new Detection(Format.SAFETENSORS, "扩展名", 0.7, null);
        if (name.endsWith(".pkl") || name.endsWith(".pickle")) return new Detection(Format.PICKLE, "扩展名", 0.7, null);
        if (name.endsWith(".ptm")) return new Detection(Format.AOT, "扩展名 .ptm", 0.7, null);
        if (name.endsWith(".h5") || name.endsWith(".hdf5")) return new Detection(Format.HDF5, "扩展名", 0.7, null);
        if (name.endsWith(".npy") || name.endsWith(".npz")) return new Detection(Format.NUMPY, "扩展名", 0.7, null);
        if (name.endsWith(".pt") || name.endsWith(".pth")) {
            return new Detection(Format.TORCHSCRIPT, "扩展名 .pt（未识别出内容特征）", 0.4, null);
        }
        throw new IOException("无法识别模型格式: " + file);
    }

    // ==================================================================
    // 内部工具
    // ==================================================================

    private static boolean contains(List<String> entries, String name) {
        for (String x : entries) if (x.equals(name) || x.endsWith("/" + name)) return true;
        return false;
    }

    private static boolean hasDirectory(List<String> entries, String prefix) {
        for (String x : entries) {
            if (x.startsWith(prefix)) return true;
            if (x.indexOf('/' + prefix) >= 0) return true;
        }
        return false;
    }

    private static List<String> inspectZip(Path file) {
        List<String> names = new ArrayList<>();
        try (ZipFile zf = new ZipFile(file.toFile())) {
            java.util.Enumeration<? extends ZipEntry> en = zf.entries();
            while (en.hasMoreElements()) {
                names.add(en.nextElement().getName());
            }
        } catch (IOException e) {
            return names;
        }
        return names;
    }

    private static boolean isZip(Path file) throws IOException {
        byte[] head = readHead(file, 4);
        if (head.length < 4) return false;
        return head[0] == 'P' && head[1] == 'K'
                && (head[2] == 3 || head[2] == 5 || head[2] == 7);
    }

    private static byte[] readHead(Path file, int n) throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), "r")) {
            int len = (int) Math.min(n, raf.length());
            byte[] buf = new byte[len];
            raf.readFully(buf);
            return buf;
        }
    }

    private static byte[] readAt(Path file, long offset, int n) throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), "r")) {
            raf.seek(offset);
            byte[] buf = new byte[n];
            raf.readFully(buf);
            return buf;
        }
    }

    private static long littleEndianLong(byte[] b, int off) {
        long v = 0;
        for (int i = 7; i >= 0; i--) {
            v = (v << 8) | (b[off + i] & 0xFFL);
        }
        return v;
    }

    private static Path findFirst(Path dir, String ext) throws IOException {
        try (java.util.stream.Stream<Path> s = Files.list(dir)) {
            return s.filter(p -> p.getFileName().toString().toLowerCase(Locale.ROOT)
                            .endsWith("." + ext))
                    .sorted()
                    .findFirst()
                    .orElse(null);
        }
    }

    /** 读取 config.json 中显式声明的 model_format。 */
    private static String readDeclaredFormat(Path configJson) {
        try {
            String text = Files.readString(configJson, StandardCharsets.UTF_8);
            int idx = text.indexOf("\"model_format\"");
            if (idx < 0) return null;
            int colon = text.indexOf(':', idx);
            if (colon < 0) return null;
            int q1 = text.indexOf('"', colon);
            if (q1 < 0) return null;
            int q2 = text.indexOf('"', q1 + 1);
            if (q2 < 0) return null;
            String v = text.substring(q1 + 1, q2).trim().toLowerCase(Locale.ROOT);
            switch (v) {
                case "onnx": case "aot": case "ptm": case "torchscript": case "jit":
                case "pickle": case "pkl": case "safetensors": case "gguf":
                case "hdf5": case "numpy":
                    return v;
                default:
                    return null;
            }
        } catch (IOException e) {
            return null;
        }
    }
}
