/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.serving.core;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * 服务端模型格式注册表与<b>内容嗅探</b>（magic bytes）。
 *
 * <p>企业级模型服务必须能「给一个路径就干活」——不能指望运维记住扩展名。
 * 本类实现了与 Python 侧等价的格式判定：</p>
 *
 * <table border="1">
 *   <caption>六种格式的判定依据</caption>
 *   <tr><th>格式</th><th>扩展名</th><th>内容特征</th></tr>
 *   <tr><td>ONNX</td><td>.onnx</td><td>Protobuf：字段 1 = ir_version</td></tr>
 *   <tr><td>AOT</td><td>.ptm/.pt</td><td>ZIP 且含 {@code data.pkl} + 常量池</td></tr>
 *   <tr><td>TorchScript</td><td>.pt</td><td>ZIP 且含 {@code code/} 目录</td></tr>
 *   <tr><td>原生 PT (pickle)</td><td>.pt/.pth</td><td>ZIP 且含 {@code data.pkl}（无 code/）</td></tr>
 *   <tr><td>SAFETENSORS</td><td>.safetensors/.bin</td><td>8 字节 LE 长度 + JSON 头</td></tr>
 *   <tr><td>GGUF</td><td>.gguf/.ggml</td><td>魔数 {@code GGUF}</td></tr>
 * </table>
 *
 * <p><b>关键点</b>：{@code .pt} 后缀是有歧义的 —— TorchScript、原生 pickle、
 * AOT 三者都用 {@code .pt}。因此本类<b>永远以内容为准</b>，扩展名只作提示。</p>
 */
public final class ServingModelFormat {

    /** 服务端支持的模型格式。 */
    public enum Format {
        /** ONNX ModelProto。 */
        ONNX("onnx", "onnx"),
        /** AOT（ahead-of-time）Inductor 归档。 */
        AOT("aot", "ptm"),
        /** TorchScript 归档（{@code torch.jit.save}）。 */
        TORCHSCRIPT("torchscript", "pt"),
        /** Python 原生 pickle（{@code torch.save} 的 state_dict / 完整模块树）。 */
        PICKLE("pickle", "pkl"),
        /** safetensors 权重（+ config.json）。 */
        SAFETENSORS("safetensors", "safetensors"),
        /** GGUF / GGML。 */
        GGUF("gguf", "gguf");

        private final String key;
        private final String extension;

        Format(String key, String extension) {
            this.key = key;
            this.extension = extension;
        }

        /** 稳定的字符串标识（配置 / 命令行用）。 */
        public String key() { return key; }

        /** 推荐文件后缀（不含点）。 */
        public String extension() { return extension; }

        /** 是否为「带计算图」的格式（可直接 forward，无须复原结构）。 */
        public boolean hasGraph() {
            return this == ONNX || this == AOT || this == TORCHSCRIPT;
        }

        /** 是否为「纯权重」格式（需要 config.json 复原结构）。 */
        public boolean isWeightsOnly() {
            return this == SAFETENSORS || this == GGUF || this == PICKLE;
        }

        @Override
        public String toString() { return key; }

        /** 按名称解析格式。 */
        public static Format parse(String name) {
            if (name == null) throw new IllegalArgumentException("格式名不能为 null");
            String n = name.trim().toLowerCase(Locale.ROOT).replace('-', '_');
            switch (n) {
                case "onnx": return ONNX;
                case "aot": case "ptm": case "inductor": return AOT;
                case "torchscript": case "jit": case "jit_pt": case "ts": return TORCHSCRIPT;
                case "pickle": case "pkl": case "native_pt": case "state_dict": return PICKLE;
                case "safetensors": case "safe_tensors": case "st": return SAFETENSORS;
                case "gguf": case "ggml": return GGUF;
                default: throw new IllegalArgumentException("无法识别的模型格式: " + name);
            }
        }
    }

    /** 嗅探结果。 */
    public static final class Detection {
        /** 判定出的格式。 */
        public final Format format;
        /** 判定依据（供日志 / 排障）。 */
        public final String reason;
        /** 置信度 0..1。 */
        public final double confidence;
        /** 若是目录，检测到的 config.json 路径（可能为 null）。 */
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

    private ServingModelFormat() {}

    // ==================================================================
    // 入口
    // ==================================================================

    /**
     * 嗅探路径的模型格式。
     *
     * <p>目录按 HF 布局处理：先看 {@code config.json} 里的 {@code model_format}
     * 字段，再看目录里有哪些权重文件。</p>
     *
     * @param path 模型文件或目录
     * @return 嗅探结果；无法识别时抛 {@link IOException}
     */
    public static Detection detect(Path path) throws IOException {
        if (path == null) throw new IllegalArgumentException("path 不能为 null");
        if (!Files.exists(path)) {
            throw new IOException("路径不存在: " + path);
        }
        if (Files.isDirectory(path)) {
            return detectDirectory(path);
        }
        return detectFile(path);
    }

    /** 嗅探目录（HF 风格模型目录）。 */
    private static Detection detectDirectory(Path dir) throws IOException {
        // 1) config.json 里显式声明
        Path cfg = dir.resolve("config.json");
        if (Files.exists(cfg)) {
            String declared = readDeclaredFormat(cfg);
            if (declared != null) {
                Path st = findFirst(dir, "safetensors");
                Format f = Format.parse(declared);
                return new Detection(f, "config.json 声明 model_format=" + declared, 0.99, cfg);
            }
        }
        // 2) 目录里有 safetensors → 权重格式
        Path st = findFirst(dir, "safetensors");
        if (st != null) {
            return new Detection(Format.SAFETENSORS, "目录内含 safetensors 权重", 0.95, cfg);
        }
        // 3) 目录里有 gguf
        Path gguf = findFirst(dir, "gguf");
        if (gguf != null) {
            return new Detection(Format.GGUF, "目录内含 gguf 权重", 0.95, cfg);
        }
        // 4) 目录里有 ptm（AOT 移动端归档）
        Path ptm = findFirst(dir, "ptm");
        if (ptm != null) {
            return detectFile(ptm);
        }
        // 5) 目录里有 pt / pkl
        Path pt = findFirst(dir, "pt");
        if (pt != null) {
            return detectFile(pt);
        }
        Path pkl = findFirst(dir, "pkl");
        if (pkl != null) {
            return detectFile(pkl);
        }
        // 6) 目录里有 onnx
        Path onnx = findFirst(dir, "onnx");
        if (onnx != null) {
            return detectFile(onnx);
        }
        throw new IOException("无法识别目录中的模型格式: " + dir);
    }

    /** 嗅探单个模型文件（以内容为准）。 */
    public static Detection detectFile(Path file) throws IOException {
        String name = file.getFileName().toString().toLowerCase(Locale.ROOT);

        // ---- GGUF：魔数 "GGUF" ----
        byte[] head = readHead(file, 8);
        if (head.length >= 4 && head[0] == 'G' && head[1] == 'G' && head[2] == 'U' && head[3] == 'F') {
            return new Detection(Format.GGUF, "魔数 GGUF", 1.0, null);
        }

        // ---- safetensors：8 字节 LE 长度 + JSON ----
        if (head.length >= 8) {
            long jsonLen = littleEndianLong(head, 0);
            if (jsonLen > 0 && jsonLen < 100 * 1024 * 1024) {
                byte[] jsonHead = readAt(file, 8, (int) Math.min(jsonLen, 512));
                String s = new String(jsonHead, StandardCharsets.UTF_8).trim();
                if (s.startsWith("{")) {
                    // 进一步确认：长度应与文件大小吻合
                    long size = Files.size(file);
                    if (size >= 8 + jsonLen) {
                        return new Detection(Format.SAFETENSORS,
                                "safetensors 头 (JSON 长度=" + jsonLen + ")", 0.99, null);
                    }
                }
            }
        }

        // ---- ZIP 系（ONNX 是裸 protobuf；TorchScript / AOT / 原生 pt 是 ZIP）----
        if (isZip(file)) {
            ZipContents zc = inspectZip(file);
            // 判定优先级（依据 libtorch 三种归档的真实布局）：
            //
            //   AOT（torch.jit.save / _save_for_mobile 的 AOT 变体）：
            //       <root>/bytecode.pkl        ← AOT Inductor 编译产物
            //       <root>/constants/          ← 常量池
            //       <root>/.data/serialization_id
            //       <root>/code/               ← 移动端格式也会带 code/
            //
            //   TorchScript（torch.jit.save 标准归档）：
            //       <root>/code/__torch__.py
            //       <root>/constants/ + constants.pkl
            //       <root>/data/ + data.pkl
            //       <root>/.data/serialization_id
            //
            //   原生 pickle（torch.save(state_dict)）：
            //       <root>/data.pkl
            //       <root>/data/0, data/1, ...
            //       <root>/.format_version
            //
            // 关键判别点：
            //   * 有 bytecode.pkl              → 一定是 AOT（TorchScript 没有）
            //   * 有 data.pkl 且有 data/ 目录    → TorchScript（原生 pickle 的
            //     data.pkl 是根级文件，而 TorchScript 的是 <root>/data.pkl，
            //     但二者都含 data.pkl；用「是否同时含 data/ 目录下的张量文件」
            //     与「.format_version」进一步区分）
            //   * 有 .format_version            → 原生 torch.save（Python 侧）
            //   * 只有 data.pkl 且无 data/       → 原生 pickle
            if (zc.contains("bytecode.pkl")) {
                return new Detection(Format.AOT,
                        "ZIP 含 bytecode.pkl（AOT Inductor 归档）", 0.99, null);
            }
            if (zc.contains(".format_version")) {
                // 原生 torch.save 的独有标记
                return new Detection(Format.PICKLE,
                        "ZIP 含 .format_version（Python 原生 torch.save）", 0.97, null);
            }
            if (zc.hasDirectory("code/") || zc.contains("constants.pkl")) {
                return new Detection(Format.TORCHSCRIPT,
                        "ZIP 含 code/ 或 constants.pkl（TorchScript 归档）", 0.98, null);
            }
            if (zc.contains("data.pkl")) {
                // AOT 归档会有额外的 AOT 标记文件
                if (zc.contains("aot_inductor") || zc.contains("aot_module")) {
                    return new Detection(Format.AOT, "ZIP 含 data.pkl + AOT 标记", 0.98, null);
                }
                return new Detection(Format.PICKLE, "ZIP 含 data.pkl（Python 原生 pickle）", 0.95, null);
            }
            return new Detection(Format.PICKLE, "ZIP 归档但无标准条目", 0.5, null);
        }

        // ---- ONNX：裸 protobuf ----
        //
        // ModelProto 的第一个字段是 ir_version（field 1，varint）：
        //   字节 0 = 0x08（field 1, wire type 0）
        //   字节 1 = ir_version 的值（3..20）
        // 这个特征比扩展名可靠得多 —— ONNX 文件不一定叫 .onnx。
        if (head.length >= 2 && head[0] == 0x08) {
            int ir = head[1] & 0xFF;
            if (ir >= 3 && ir <= 20) {
                return new Detection(Format.ONNX, "ONNX ModelProto (ir_version=" + ir + ")", 0.9, null);
            }
        }
        if (name.endsWith(".onnx")) {
            return new Detection(Format.ONNX, ".onnx 扩展名", 0.8, null);
        }

        // ---- 裸 pickle：以 \x80 pickle 协议头开头 ----
        if (head.length >= 2 && (head[0] & 0xFF) == 0x80 && head[1] <= 0x05) {
            return new Detection(Format.PICKLE, "pickle 协议头 0x80", 0.9, null);
        }

        // ---- 兜底：按扩展名 ----
        if (name.endsWith(".onnx")) return new Detection(Format.ONNX, "扩展名 .onnx", 0.7, null);
        if (name.endsWith(".gguf") || name.endsWith(".ggml")) return new Detection(Format.GGUF, "扩展名", 0.7, null);
        if (name.endsWith(".safetensors")) return new Detection(Format.SAFETENSORS, "扩展名", 0.7, null);
        if (name.endsWith(".pkl") || name.endsWith(".pickle")) return new Detection(Format.PICKLE, "扩展名", 0.7, null);
        if (name.endsWith(".ptm")) return new Detection(Format.AOT, "扩展名 .ptm", 0.7, null);
        if (name.endsWith(".pt") || name.endsWith(".pth")) {
            // .pt 有歧义：默认按 TorchScript 处理（Python 侧 torch.jit.load 更常见）
            return new Detection(Format.TORCHSCRIPT, "扩展名 .pt（未识别出内容特征）", 0.4, null);
        }
        throw new IOException("无法识别模型格式: " + file);
    }

    // ==================================================================
    // 内部工具
    // ==================================================================

    /** ZIP 条目摘要。 */
    private static final class ZipContents {
        final List<String> names = new ArrayList<>();
        void add(String n) { names.add(n); }

        /** 条目名是否精确匹配（允许带归档根前缀，如 {@code model_aot/bytecode.pkl}）。 */
        boolean contains(String n) {
            for (String x : names) if (x.equals(n) || x.endsWith("/" + n)) return true;
            return false;
        }

        /**
         * 是否存在目录 {@code prefix}（或其下的任何文件）。
         *
         * <p>libtorch 的归档带一个根前缀（如 {@code model_ts/}），所以这里同时
         * 检查「路径中间出现 {@code /prefix}」的情况。</p>
         */
        boolean hasDirectory(String prefix) {
            for (String x : names) {
                if (x.startsWith(prefix)) return true;
                int idx = x.indexOf('/' + prefix);
                if (idx >= 0) return true;
            }
            return false;
        }
    }

    private static ZipContents inspectZip(Path file) throws IOException {
        ZipContents zc = new ZipContents();
        try (java.util.zip.ZipFile zf = new java.util.zip.ZipFile(file.toFile())) {
            java.util.Enumeration<? extends java.util.zip.ZipEntry> en = zf.entries();
            while (en.hasMoreElements()) {
                zc.add(en.nextElement().getName());
            }
        } catch (IOException e) {
            return zc;
        }
        return zc;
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

    /** 从 config.json 里读 model_format 声明（若存在）。 */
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
                    return v;
                default:
                    return null;
            }
        } catch (IOException e) {
            return null;
        }
    }
}
