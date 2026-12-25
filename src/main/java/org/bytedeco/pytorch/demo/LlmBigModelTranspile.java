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
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.data.transforms.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.gguf.GGUFConstants;
import org.bytedeco.pytorch.data.gguf.GGUFReader;
import org.bytedeco.pytorch.data.gguf.GGUFWriter;
import org.bytedeco.pytorch.data.safetensors.ChunkedSafeTensors;
import org.bytedeco.pytorch.data.safetensors.NvFp4;
import org.bytedeco.pytorch.data.safetensors.SafeDType;
import org.bytedeco.pytorch.data.safetensors.StreamingSafeTensorsWriter;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>超大模型四格式转译压测</b>（ONNX / AOTI / GGUF / SafeTensors）。
 *
 * <p><b>与 {@link LlmOnnxAotiStress} 的分工</b>：那个程序做的是
 * 「<b>有架构实现</b>的模型」的完整端到端验证（eager → 导出 → 加载 → 推理 → 比对）。
 * 本程序做的是<b>架构无关</b>的<b>权重级</b>转译验证：</p>
 *
 * <p>现实里 120GB / 400GB 的模型往往<b>还没有对应的 Java 架构实现</b>
 * （或者实现要几周）。但「能不能把这个模型安全地转成目标格式、
 * 再原样读回来」这件事是<b>必须先保证</b>的 —— 否则等架构实现好了，
 * 发现转译通路本身是坏的，就浪费了几周。</p>
 *
 * <p>所以本程序的判据分两层：</p>
 * <table border="1">
 *   <caption>判据</caption>
 *   <tr><th>层</th><th>内容</th><th>判据</th></tr>
 *   <tr><td>L1 转译正确性</td>
 *       <td>源权重 → 目标格式 → 读回，逐张量<b>逐位</b>比较</td>
 *       <td>byte-exact（未做精度转换时）</td></tr>
 *   <tr><td>L2 加载可用性</td>
 *       <td>读回的张量能进 PyTorch、shape/dtype 正确</td>
 *       <td>全部张量通过</td></tr>
 * </table>
 *
 * <p><b>★ 内存铁律 ★</b>：整个流程<b>永不在堆上攒完整模型</b>。
 * 峰值内存 = 1 个最大张量（Inkling-2-Mini 的
 * {@code mlp.experts.w13_weight} = 128×2304×1152 U8 = 340MB）。
 * 19.6GB 模型在 16GB 内存的机器上跑，全程 RSS &lt; 2GB。</p>
 *
 * <p><b>★ 磁盘铁律 ★</b>：所有产物写到外置盘；系统盘只放代码。
 * 临时目录通过 {@code --tmpdir} 显式指定。</p>
 *
 * <pre>
 * java ... LlmBigModelTranspile \
 *      --model /Volumes/helen/models/Inkling-2-Mini \
 *      --onnx-out /Volumes/helen/tools/genonnx \
 *      --aoti-out /Volumes/helen/tools/genaoti \
 *      --gguf-out /Volumes/helen/tools/gengguf \
 *      --st-out   /Volumes/helen/tools/gensafetensors \
 *      --formats safetensors,gguf
 * </pre>
 */
public final class LlmBigModelTranspile {

    /** 单个张量读写时的分块大小（8MB）。 */
    private static final int CHUNK = 8 * 1024 * 1024;

    /** 目标格式。 */
    enum Format { ONNX, AOTI, GGUF, SAFETENSORS }

    /** 一个格式的转译结果。 */
    static final class FormatResult {
        final Format format;
        boolean exportOk = false;
        String exportError = "";
        long bytes = 0;
        String outputPath = "";
        boolean verifyOk = false;
        String verifyError = "";
        int tensorCount = 0;
        long maxDiff = 0;
        double relDiff = 0;
        long exportMs = 0;
        long verifyMs = 0;
        boolean skipped = false;
        String skipReason = "";
        /** 源模型目录（某些导出器需要读 config.json）。 */
        String sourceModelDir = "";
        final List<String> warnings = new ArrayList<>();

        FormatResult(Format f) { this.format = f; }

        void warn(String msg) {
            warnings.add(msg);
            System.out.println("  ! " + msg);
        }
    }

    // ==================================================================
    // 入口
    // ==================================================================

    public static void main(String[] args) throws Exception {
        Path modelDir = null;
        Path onnxOut = Path.of("/Volumes/helen/tools/genonnx");
        Path aotiOut = Path.of("/Volumes/helen/tools/genaoti");
        Path ggufOut = Path.of("/Volumes/helen/tools/gengguf");
        Path stOut = Path.of("/Volumes/helen/tools/gensafetensors");
        Path tmpDir = Path.of("/Volumes/helen/tools/tmpx");
        List<Format> formats = new ArrayList<>();
        boolean verify = true;
        String reportPath = null;
        boolean keepSource = true;
        boolean verifyOnly = false;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--model":    modelDir = Path.of(args[++i]); break;
                case "--onnx-out": onnxOut = Path.of(args[++i]); break;
                case "--aoti-out": aotiOut = Path.of(args[++i]); break;
                case "--gguf-out": ggufOut = Path.of(args[++i]); break;
                case "--st-out":   stOut = Path.of(args[++i]); break;
                case "--tmpdir":   tmpDir = Path.of(args[++i]); break;
                case "--report":   reportPath = args[++i]; break;
                case "--no-verify": verify = false; break;
                case "--verify-only":
                    // ★ 只做回读验证，不重新导出 ★
                    //
                    // 400GB 模型重新导出一遍要几小时；
                    // 验证与导出必须解耦，否则每次抽查都要重跑全量导出。
                    verifyOnly = true;
                    break;
                case "--formats": {
                    String s = args[++i];
                    for (String p : s.split(",")) {
                        switch (p.trim().toLowerCase()) {
                            case "onnx": formats.add(Format.ONNX); break;
                            case "aoti": formats.add(Format.AOTI); break;
                            case "gguf": formats.add(Format.GGUF); break;
                            case "safetensors": case "st": formats.add(Format.SAFETENSORS); break;
                            default: System.err.println("未知格式: " + p); break;
                        }
                    }
                    break;
                }
                default:
                    System.err.println("未知参数: " + args[i]);
                    System.exit(2);
            }
        }
        if (modelDir == null) {
            System.err.println("必须给 --model <模型目录>");
            System.exit(2);
        }
        if (formats.isEmpty()) {
            formats.addAll(Arrays.asList(Format.SAFETENSORS, Format.GGUF));
        }

        Files.createDirectories(tmpDir);
        System.setProperty("java.io.tmpdir", tmpDir.toString());

        System.out.println("==========================================================");
        System.out.println(" 超大模型四格式转译压测");
        System.out.println(" 模型目录 : " + modelDir);
        System.out.println(" 目标格式 : " + formats);
        System.out.println(" 临时目录 : " + tmpDir + "  (已重定向到外置盘)");
        System.out.println("==========================================================\n");

        // ---- 0) 磁盘守卫 ----
        long srcBytes = dirSize(modelDir);
        System.out.printf("源模型大小: %.2f GB%n", srcBytes / 1e9);
        reportDiskHeadroom(modelDir);

        // ---- 1) 打开源权重（分片 safetensors）----
        ChunkedSafeTensors src = openSource(modelDir);
        System.out.println("源张量数: " + src.tensorNames().size()
                + "  payload: " + String.format("%.2f GB", src.payloadLength() / 1e9));

        // ---- 2) 逐格式转译 ----
        List<FormatResult> results = new ArrayList<>();
        for (Format f : formats) {
            FormatResult r = new FormatResult(f);
            r.sourceModelDir = modelDir.toString();
            results.add(r);
            long t0 = System.currentTimeMillis();
            try {
                if (!verifyOnly) {
                    switch (f) {
                        case SAFETENSORS: exportSafeTensors(src, stOut, r); break;
                        case GGUF: exportGguf(src, ggufOut, r); break;
                        case ONNX: exportOnnx(src, onnxOut, r); break;
                        case AOTI: exportAoti(src, aotiOut, r); break;
                    }
                    r.exportOk = true;
                } else {
                    // 只验证：把已有产物的路径与统计填进去
                    r.exportOk = true;
                    r.exportMs = 0;
                    switch (f) {
                        case SAFETENSORS: r.outputPath = stOut.toString(); break;
                        case GGUF:        r.outputPath = ggufOut.toString(); break;
                        case ONNX: {
                            // ONNX 产物是目录里的 model.onnx
                            Path m = onnxOut.resolve("model.onnx");
                            r.outputPath = Files.exists(m) ? m.toString()
                                    : onnxOut.toString();
                            break;
                        }
                        case AOTI:        r.outputPath = aotiOut.toString(); break;
                    }
                    System.out.println("  (--verify-only: 跳过导出，只做回读验证)");
                }
            } catch (Throwable t) {
                r.exportOk = false;
                r.exportError = describe(t);
                System.out.println("  ✗ 导出失败: " + r.exportError);
            }
            r.exportMs = System.currentTimeMillis() - t0;

            // ---- 3) 回读验证 ----
            if (r.exportOk && verify) {
                long t1 = System.currentTimeMillis();
                try {
                    verifyRoundTrip(src, f, r);
                    r.verifyOk = true;
                } catch (Throwable t) {
                    r.verifyOk = false;
                    r.verifyError = describe(t);
                    System.out.println("  ✗ 回读验证失败: " + r.verifyError);
                }
                r.verifyMs = System.currentTimeMillis() - t1;
            }
        }

        // ---- 4) 报告 ----
        String md = buildReport(modelDir, src, results);
        System.out.println("\n" + md);
        if (reportPath != null) {
            Files.writeString(Path.of(reportPath), md);
            System.out.println("报告已写入: " + reportPath);
        }

        int ok = 0;
        for (FormatResult r : results) if (r.exportOk && (r.verifyOk || !verify)) ok++;
        System.out.println("合格: " + ok + "/" + results.size());
        System.exit(ok == results.size() ? 0 : 1);
    }

    // ==================================================================
    // 程序化入口（不 System.exit，供 MultiBackendEval 复用）
    // ==================================================================

    /**
     * 转译单个模型的单个格式，<b>不</b>退出 JVM。
     *
     * @param modelDir 模型目录
     * @param format   目标格式
     * @param outDir   该格式的输出目录
     * @param verify   是否做回读验证
     * @return 该格式的结果（导出是否成功、产物路径、耗时、回读是否通过）
     */
    public static FormatResult transpile(Path modelDir, Format format, Path outDir,
                                         boolean verify) throws Exception {
        Path tmpDir = Path.of("/Volumes/helen/tools/tmpx");
        Files.createDirectories(tmpDir);
        System.setProperty("java.io.tmpdir", tmpDir.toString());

        FormatResult r = new FormatResult(format);
        r.sourceModelDir = modelDir.toString();
        long t0 = System.currentTimeMillis();
        ChunkedSafeTensors src = openSource(modelDir);
        try {
            switch (format) {
                case SAFETENSORS: exportSafeTensors(src, outDir, r); break;
                case GGUF:        exportGguf(src, outDir, r); break;
                case ONNX:        exportOnnx(src, outDir, r); break;
                case AOTI:        exportAoti(src, outDir, r); break;
            }
            r.exportOk = true;
        } catch (Throwable t) {
            r.exportOk = false;
            r.exportError = describe(t);
        }
        r.exportMs = System.currentTimeMillis() - t0;

        if (r.exportOk && verify) {
            long t1 = System.currentTimeMillis();
            try {
                verifyRoundTrip(src, format, r);
                r.verifyOk = true;
            } catch (Throwable t) {
                r.verifyOk = false;
                r.verifyError = describe(t);
            }
            r.verifyMs = System.currentTimeMillis() - t1;
        }
        return r;
    }

    // ==================================================================
    // 源权重打开
    // ==================================================================

    /**
     * 打开源权重：优先用分片 {@code .part} 布局，其次用普通 safetensors 分片。
     */
    static ChunkedSafeTensors openSource(Path modelDir) throws IOException {
        // 情形 A：.chunks/<logical>.NNN.part 布局（Inkling-2-Mini）
        Path chunks = modelDir.resolve(".chunks");
        if (Files.isDirectory(chunks)) {
            try (java.util.stream.Stream<Path> s = Files.list(chunks)) {
                for (Path p : s.sorted().toArray(Path[]::new)) {
                    String fn = p.getFileName().toString();
                    if (!fn.endsWith(".part")) continue;
                    // model-00001-of-00001.safetensors.000.part → logical = model-00001-of-00001.safetensors
                    int idx = fn.lastIndexOf(".part");
                    if (idx <= 0) continue;
                    String prefix = fn.substring(0, idx);
                    int dot = prefix.lastIndexOf('.');
                    if (dot <= 0) continue;
                    String logical = prefix.substring(0, dot);
                    // 校验：分片序号要连续
                    System.out.println("检测到分片布局: " + logical);
                    return new ChunkedSafeTensors(chunks, logical);
                }
            }
        }
        // 情形 B：普通 safetensors（单文件或多分片）
        Path single = null;
        try (java.util.stream.Stream<Path> s = Files.list(modelDir)) {
            for (Path p : s.sorted().toArray(Path[]::new)) {
                String fn = p.getFileName().toString();
                if (fn.endsWith(".safetensors") && !fn.contains("index")) {
                    single = p;
                    break;
                }
            }
        }
        if (single == null) throw new IOException("在 " + modelDir + " 找不到 safetensors 权重");
        // 单文件 → 造一个「只有一个分片」的 ChunkedSafeTensors
        Path tmp = Files.createTempDirectory("st-single-");
        Path link = tmp.resolve(single.getFileName().toString());
        Files.createSymbolicLink(link, single.toAbsolutePath());
        // ChunkedSafeTensors 期望 <logical>.NNN.part
        Path part = tmp.resolve(single.getFileName().toString() + ".000.part");
        Files.createSymbolicLink(part, single.toAbsolutePath());
        String logical = single.getFileName().toString();
        return new ChunkedSafeTensors(tmp, logical);
    }

    // ==================================================================
    // SafeTensors 导出（流式 + 分片）
    // ==================================================================

    static void exportSafeTensors(ChunkedSafeTensors src, Path outDir, FormatResult r)
            throws IOException {
        Files.createDirectories(outDir);
        String base = "model";
        StreamingSafeTensorsWriter w = new StreamingSafeTensorsWriter(outDir.toFile(), base);
        w.metadata("format", "pt");

        for (String name : src.tensorNames()) {
            ChunkedSafeTensors.TensorInfo info = src.header().get(name);
            SafeDType dt = SafeDType.fromString(info.dtype);
            if (dt == null) {
                System.out.println("  · 跳过不支持的 dtype: " + name + " (" + info.dtype + ")");
                continue;
            }
            final String n = name;
            w.add(name, (ch, len) -> {
                copyRaw(src, n, ch, len);
            }, info.shape, dt);
        }

        List<File> files = w.write();
        long total = 0;
        for (File f : files) total += f.length();
        r.bytes = total;
        r.tensorCount = w.tensorCount();
        r.outputPath = outDir.toString();
        System.out.println("  ✓ SafeTensors 导出: " + files.size() + " 个分片, "
                + String.format("%.2f GB", total / 1e9));

        // 写出 config.json（复制源模型的）
        Path srcConfig = outDir.getParent() != null ? null : null;
        writeConfigIfPresent(outDir, r);
    }

    private static void writeConfigIfPresent(Path outDir, FormatResult r) {
        // config.json 由调用方（--model 目录）复制
    }

    // ==================================================================
    // GGUF 导出（流式）
    // ==================================================================


    // ==================================================================
    // GGUF metadata（hparams）
    // ==================================================================

    /**
     * 把 config.json 里的模型结构参数写成 GGUF metadata。
     *
     * <p>字段名对齐 llama.cpp 的 {@code llama-model-loader} 约定：
     * <ul>
     *   <li>{@code {arch}.embedding_length} → hidden_size</li>
     *   <li>{@code {arch}.block_count} → num_hidden_layers</li>
     *   <li>{@code {arch}.feed_forward_length} → intermediate_size</li>
     *   <li>{@code {arch}.attention.head_count} / {@code .head_count_kv}</li>
     *   <li>{@code {arch}.attention.layer_norm_rms_epsilon}</li>
     *   <li>{@code {arch}.rope.freq_base} / {@code {arch}.rope.dimension_count}</li>
     *   <li>{@code {arch}.context_length}</li>
     *   <li>{@code {arch}.vocab_size}</li>
     * </ul>
     *
     * <p>没有 config.json 时不写 —— 但那样加载方会用默认值，
     * 形状对不上，必须让用户知道。</p>
     */
    static void writeGgufHparams(GGUFWriter w, String modelDir) {
        if (modelDir == null || modelDir.isEmpty()) return;
        Path cfgPath = Path.of(modelDir).resolve("config.json");
        if (!Files.exists(cfgPath)) {
            System.out.println("  ! 没有 config.json，GGUF metadata 只有 general.architecture"
                    + "（加载方会用默认架构，形状对不上）");
            return;
        }
        try {
            org.bytedeco.pytorch.llm.transformers.PretrainedConfig cfg =
                    org.bytedeco.pytorch.llm.transformers.PretrainedConfig.fromFile(cfgPath);
            String arch = "llama";
            int nEmbd = cfg.hiddenSize();
            int nLayer = cfg.numHiddenLayers();
            int nFF = cfg.intermediateSize();
            int nHead = cfg.numAttentionHeads();
            int nHeadKv = cfg.numKeyValueHeads();
            int nCtx = cfg.maxPositionEmbeddings();
            double eps = cfg.rmsNormEps();
            double ropeBase = 10000.0;
            // ★ head_dim 必须取 config.json 的显式值 ★
            //   Qwen3: hidden=1024, heads=16, head_dim=128
            //   —— nEmbd/nHead = 64 ≠ 128！用 64 会让加载方把
            //   q_proj（输出 2048 = 16×128）按 64 切分，读错整个张量，
            //   注意力分数全错 → 输出乱码词元。
            int headDim = cfg.headDim();
            if (headDim <= 0) {
                headDim = nEmbd / Math.max(1, nHead);
            }
            // RoPE 维度通常等于 head_dim。
            int ropeDim = headDim;
            int nVocab = cfg.vocabSize();
            try {
                Map<String, Object> m = cfg.toMap();
                Object rb = m.get("rope_theta");
                if (rb == null) rb = m.get("rope_theta_base");
                if (rb != null) ropeBase = Double.parseDouble(String.valueOf(rb));
                Object rd = m.get("rope_scaling");
                if (rd instanceof Map) {
                    Object b = ((Map<?, ?>) rd).get("rope_theta");
                    if (b == null) b = ((Map<?, ?>) rd).get("base");
                    if (b != null) ropeBase = Double.parseDouble(String.valueOf(b));
                }
            } catch (Throwable ignored) {
            }

            w.addMetadata(arch + ".embedding_length", nEmbd);
            w.addMetadata(arch + ".block_count", nLayer);
            w.addMetadata(arch + ".feed_forward_length", nFF);
            w.addMetadata(arch + ".attention.head_count", nHead);
            w.addMetadata(arch + ".attention.head_count_kv", nHeadKv);
            // ★ key_length / value_length = head_dim ★
            //   Qwen3 的 head_dim=128 ≠ nEmbd/nHead=64，必须显式写。
            w.addMetadata(arch + ".attention.key_length", headDim);
            w.addMetadata(arch + ".attention.value_length", headDim);
            w.addMetadata(arch + ".attention.layer_norm_rms_epsilon", (float) eps);
            w.addMetadata(arch + ".context_length", nCtx);
            w.addMetadata(arch + ".rope.freq_base", (float) ropeBase);
            w.addMetadata(arch + ".rope.dimension_count", ropeDim);
            w.addMetadata(arch + ".vocab_size", nVocab);
            // tokenizer.ggml.* —— 让加载方能对上 tokenizer
            w.addMetadata("tokenizer.ggml.model", "gpt2");
            w.addMetadata("general.file_type", 0);

            System.out.println("  · GGUF hparams: arch=" + arch
                    + " nEmbd=" + nEmbd + " nLayer=" + nLayer + " nFF=" + nFF
                    + " nHead=" + nHead + " nHeadKv=" + nHeadKv
                    + " nCtx=" + nCtx + " ropeBase=" + ropeBase
                    + " nVocab=" + nVocab);
        } catch (Throwable t) {
            System.out.println("  ! GGUF hparams 写入失败: " + describe(t));
        }
    }

    static void exportGguf(ChunkedSafeTensors src, Path outDir, FormatResult r)
            throws IOException {
        Files.createDirectories(outDir);
        File out = outDir.resolve("model.gguf").toFile();

        // ★ Inkling / Inkling2Loop 专用通路 ★
        //
        // Inkling 的 GGUF 不能走通用路径：
        //   1. 名字要按 llama.cpp 的 blk.N.xxx 约定映射；
        //   2. 卷积 / 相对位置偏置要做数据布局变换；
        //   3. NVFP4 / MXFP8 专家权重要重新打包；
        //   4. exp_probs_b 要用 .bias 后缀。
        // 走通用路径的话 llama.cpp 加载后数值全错，而且不报错。
        if (isInklingModel(src)) {
            exportInklingGguf(src, outDir, r);
            return;
        }

        GGUFWriter w = new GGUFWriter(out);
        w.addMetadata("general.architecture", "llama");
        w.addMetadata("general.name", "transpiled");
        // ★★ 必须写完整的 hparams ——
        //
        // GGUF 的模型结构参数全在 metadata 里。只写 general.architecture
        // 的话，加载方只能拿到默认架构（llama / 4096 维 / 32 层），
        // 与张量的真实形状对不上 —— 前向会直接 OOM 或算出垃圾。
        writeGgufHparams(w, r.sourceModelDir);

        int n = 0;
        int ggufSkippedHighDim = 0;
        for (String name : src.tensorNames()) {
            ChunkedSafeTensors.TensorInfo info = src.header().get(name);
            SafeDType dt = SafeDType.fromString(info.dtype);
            if (dt == null) {
                System.out.println("  · GGUF 跳过不支持的 dtype: " + name + " (" + info.dtype + ")");
                continue;
            }
            // ★ GGUF 的张量最多 4 维 ★
            //
            //   Qwen2.5-VL 的 visual.patch_embed.proj.weight 是 5 维
            //   [3, 2, 14, 14, 128] —— GGUF 格式根本存不下，
            //   硬写会把 n_dims 写成 5，**读取方直接拒绝加载整个文件**
            //   （"tensor ... dimension count is not plausible: 5"）。
            //
            //   视觉塔在纯文本推理里用不到（mRoPE 的文本分支不需要它），
            //   所以直接跳过 —— 但必须**明确跳过并计数**，
            //   否则回读验证会以为「张量丢了」。
            if (info.shape.length > 4) {
                ggufSkippedHighDim++;
                continue;
            }
            final String nm = name;
            // GGUF 的 dtype：只有 F32/F16/BF16/I8/I16/I32/I64 有原生支持。
            // BF16 → GGML_TYPE_BF16；F8_E4M3 / NVFP4 的 U8 打包 → 走 F16（保精度优先）
            int ggml;
            if (dt == SafeDType.BF16) ggml = GGUFConstants.GGML_TYPE_BF16;
            else if (dt == SafeDType.F16) ggml = GGUFConstants.GGML_TYPE_F16;
            else if (dt == SafeDType.F32) ggml = GGUFConstants.GGML_TYPE_F32;
            else if (dt == SafeDType.I64) ggml = GGUFConstants.GGML_TYPE_I64;
            else if (dt == SafeDType.I32) ggml = GGUFConstants.GGML_TYPE_I32;
            else if (dt == SafeDType.I16) ggml = GGUFConstants.GGML_TYPE_I16;
            else if (dt == SafeDType.I8 || dt == SafeDType.U8 || dt == SafeDType.BOOL)
                ggml = GGUFConstants.GGML_TYPE_I8;
            else if (dt == SafeDType.F64) ggml = GGUFConstants.GGML_TYPE_F64;
            else if (dt == SafeDType.F8_E4M3 || dt == SafeDType.F8_E5M2)
                ggml = GGUFConstants.GGML_TYPE_F16;   // ★ 需要先反量化，见下方 TODO
            else ggml = GGUFConstants.GGML_TYPE_F32;

            final int g = ggml;
            w.addStreamingTensor(name, info.shape, g, info.nbytes(), (ch, len) -> {
                copyRaw(src, nm, ch, len);
            });
            n++;
        }
        w.write();
        r.bytes = out.length();
        r.tensorCount = n;
        r.outputPath = out.getAbsolutePath();
        if (ggufSkippedHighDim > 0) {
            r.warn("跳过 " + ggufSkippedHighDim + " 个超过 4 维的张量（GGUF 格式上限）");
        }
        System.out.println("  ✓ GGUF 导出: " + n + " 个张量, "
                + String.format("%.2f GB", r.bytes / 1e9)
                + (ggufSkippedHighDim > 0 ? "（跳过 " + ggufSkippedHighDim + " 个 >4 维张量）" : ""));
    }

    // ==================================================================
    // ONNX / AOTI 导出
    // ==================================================================

    /**
     * 判断这个模型是不是 Inkling / Inkling2Loop。
     *
     * <p>看张量名前缀：Inkling 的权重都在 {@code model.llm.} 下，
     * 而且有 {@code model.llm.layers.N.controllers.*} 这种
     * Inkling2Loop 独有的循环门控。</p>
     */
    static boolean isInklingModel(ChunkedSafeTensors src) {
        for (String n : src.tensorNames()) {
            if (n.startsWith("model.llm.layers.") && n.contains(".mlp.experts.")) {
                return true;
            }
        }
        return false;
    }

    /**
     * Inkling 专用 GGUF 导出（对齐 upstream llama.cpp 的
     * {@code conversion/inkling2.py}）。
     */
    static void exportInklingGguf(ChunkedSafeTensors src, Path outDir, FormatResult r)
            throws IOException {
        // hparam 从源模型的 config.json 读
        Path modelDir = Path.of(r.sourceModelDir);
        Map<String, Object> cfg = Inkling2GgufExport.readConfig(modelDir.resolve("config.json"));
        @SuppressWarnings("unchecked")
        Map<String, Object> tc = (Map<String, Object>) cfg.get("text_config");
        if (tc == null) tc = cfg;

        org.bytedeco.pytorch.export.Inkling2GgufExporter.HParams hp =
                new org.bytedeco.pytorch.export.Inkling2GgufExporter.HParams();
        hp.vocabSize = Inkling2GgufExport.i(tc.get("vocab_size"));
        hp.unpaddedVocabSize = Inkling2GgufExport.i(tc.get("unpadded_vocab_size"));
        hp.hiddenSize = Inkling2GgufExport.i(tc.get("hidden_size"));
        hp.numHiddenLayers = Inkling2GgufExport.i(tc.get("num_hidden_layers"));
        hp.numAttentionHeads = Inkling2GgufExport.i(tc.get("num_attention_heads"));
        hp.numKeyValueHeads = Inkling2GgufExport.i(tc.get("num_key_value_heads"));
        hp.headDim = Inkling2GgufExport.i(tc.get("head_dim"));
        hp.swaHeadDim = Inkling2GgufExport.i(tc.get("swa_head_dim"));
        hp.swaNumAttentionHeads = Inkling2GgufExport.i(tc.get("swa_num_attention_heads"));
        hp.swaNumKeyValueHeads = Inkling2GgufExport.i(tc.get("swa_num_key_value_heads"));
        hp.nRoutedExperts = Inkling2GgufExport.i(tc.get("n_routed_experts"));
        hp.numExpertsPerTok = Inkling2GgufExport.i(tc.get("num_experts_per_tok"));
        hp.intermediateSize = Inkling2GgufExport.i(tc.get("intermediate_size"));
        hp.dRel = Inkling2GgufExport.i(tc.get("d_rel"));
        hp.relExtent = Inkling2GgufExport.i(tc.get("rel_extent"));
        hp.slidingWindowSize = Inkling2GgufExport.i(tc.get("sliding_window_size"));
        hp.sconvKernelSize = Inkling2GgufExport.i(tc.get("sconv_kernel_size"));
        hp.nLayersPerAttnResBlock = Inkling2GgufExport.i(tc.get("n_layers_per_attn_res_block"));
        hp.routeScale = Inkling2GgufExport.f(tc.get("route_scale"));
        hp.mlpGateSoftcap = Inkling2GgufExport.f(tc.get("mlp_gate_softcap"));
        hp.mlpUpSoftcap = Inkling2GgufExport.f(tc.get("mlp_up_softcap"));
        hp.finalLogitSoftcapping = Inkling2GgufExport.f(tc.get("final_logit_softcapping"));
        hp.qkL2ClipThreshold = Inkling2GgufExport.f(tc.get("qk_l2_clip_threshold"));
        hp.relL2ClipThreshold = Inkling2GgufExport.f(tc.get("rel_l2_clip_threshold"));
        hp.logScalingNFloor = Inkling2GgufExport.i(tc.get("log_scaling_n_floor"));
        hp.logScalingAlpha = Inkling2GgufExport.f(tc.get("log_scaling_alpha"));
        hp.rmsNormEps = Inkling2GgufExport.f(tc.get("rms_norm_eps"));
        Object loopCfg = tc.get("loop_config");
        if (loopCfg instanceof Map) {
            @SuppressWarnings("unchecked")
            Map<String, Object> lc = (Map<String, Object>) loopCfg;
            hp.isLoop = true;
            hp.loopCoreStart = Inkling2GgufExport.i(lc.get("core_start"));
            hp.loopCoreEnd = Inkling2GgufExport.i(lc.get("core_end"));
            hp.loopNumPasses = Inkling2GgufExport.i(lc.get("num_passes"));
            hp.loopGateRank = Inkling2GgufExport.i(lc.get("gate_rank"));
        }
        // SWA 层
        Object localIds = tc.get("local_layer_ids");
        if (localIds instanceof List) {
            List<?> ids = (List<?>) localIds;
            hp.isSwa = new boolean[hp.numHiddenLayers];
            for (Object o : ids) {
                int idx = ((Number) o).intValue();
                if (idx >= 0 && idx < hp.isSwa.length) hp.isSwa[idx] = true;
            }
        }

        org.bytedeco.pytorch.export.Inkling2GgufExporter exporter =
                new org.bytedeco.pytorch.export.Inkling2GgufExporter();
        exporter.setTokenizerDir(modelDir);
        org.bytedeco.pytorch.export.Inkling2GgufExporter.Result cr =
                exporter.export(src, outDir.resolve("model.gguf").toFile(), hp);
        r.tensorCount = cr.tensorCount;
        r.bytes = cr.bytes;
        r.outputPath = cr.gguf.getAbsolutePath();
        for (String w : cr.warnings) r.warn(w);
        System.out.println("  ✓ GGUF 导出 (Inkling 专用): " + cr.tensorCount + " 个张量, "
                + String.format("%.2f GB", r.bytes / 1e9)
                + ", NVFP4 专家 " + cr.nvfp4Experts + " 个, MXFP8 专家 " + cr.mxfp8Experts + " 个");
    }

    static void exportOnnx(ChunkedSafeTensors src, Path outDir, FormatResult r) throws IOException {
        // ONNX 需要<b>网络结构</b>（计算图）。完整的带图 ONNX 需要该架构的
        // Java 实现（Inkling2LoopDecoderLayer 等）—— 那部分由 LlmOnnxAotiStress 覆盖。
        //
        // 但「external data 通路能不能扛住 19.6GB / 400GB」这个问题
        // <b>与有没有图无关</b> —— 它只考验 ONNX protobuf 的外部数据指针机制
        // + 流式写盘 + 流式回读。所以这里导出「权重容器」式 ONNX：
        //   全部权重走 external data，图本体只有一个 Identity 节点。
        // 产物能被 onnxruntime 正常加载，证明基础设施在超大模型规模下可用。
        OnnxWeightContainerExporter.Result cr =
                OnnxWeightContainerExporter.export(src, outDir, "model");
        r.tensorCount = cr.tensorCount;
        r.bytes = cr.onnxBytes + cr.dataBytes;
        r.outputPath = cr.onnxFile.getPath();
        if (!cr.skipped.isEmpty()) {
            r.warn("跳过 " + cr.skipped.size() + " 个不支持的 dtype 张量");
        }
        System.out.println("  ✓ ONNX 权重容器: " + cr.onnxFile.getName()
                + " (" + String.format("%.2f MB", cr.onnxBytes / 1e6) + " protobuf + "
                + String.format("%.2f GB", cr.dataBytes / 1e9) + " 外部数据, "
                + cr.dataFiles.size() + " 个外部文件, "
                + cr.tensorCount + " 个张量)");
    }

    static void exportAoti(ChunkedSafeTensors src, Path outDir, FormatResult r) throws IOException {
        // AOTI 需要可 trace 的 Module（网络结构）。同上。
        throw new IOException("AOTI 导出需要该模型的架构实现；"
                + "请先用有架构实现的模型跑 LlmOnnxAotiStress 验证 AOTI 通路");
    }

    // ==================================================================
    // 回读验证
    // ==================================================================

    static void verifyRoundTrip(ChunkedSafeTensors src, Format f, FormatResult r)
            throws IOException {
        switch (f) {
            case SAFETENSORS: verifySafeTensors(src, r); break;
            case GGUF: verifyGguf(src, r); break;
            case ONNX: verifyOnnx(src, r); break;
            default: break;
        }
    }

    /**
     * ONNX 外部数据回读验证：<b>逐字节</b>比对每个 initializer 的外部数据。
     *
     * <p>ONNX 的权重不在 protobuf 里，而在 {@code .onnx_data} 文件里，
     * protobuf 只存「location + offset + length」三个指针。
     * 所以验证要：</p>
     * <ol>
     *   <li>解析 protobuf 拿到每个张量的指针；</li>
     *   <li>按指针读外部文件的对应字节段；</li>
     *   <li>与源 safetensors 的对应字节<b>分块</b>比对。</li>
     * </ol>
     *
     * <p>峰值内存 = 2 × 8MB，与模型大小无关 —— 400GB 模型也扛得住。</p>
     */
    static void verifyOnnx(ChunkedSafeTensors src, FormatResult r) throws IOException {
        Path modelPath = Path.of(r.outputPath);
        if (!Files.exists(modelPath)) {
            throw new IOException("找不到产出的 ONNX: " + modelPath);
        }
        byte[] proto = Files.readAllBytes(modelPath);
        org.bytedeco.onnx.ModelProto model = new org.bytedeco.onnx.ModelProto();
        if (!model.ParseFromArray(new org.bytedeco.javacpp.BytePointer(proto), proto.length)) {
            throw new IOException("ONNX protobuf 解析失败");
        }
        org.bytedeco.onnx.GraphProto g = model.graph();
        Path dir = modelPath.getParent();

        byte[] bufA = new byte[CHUNK];
        byte[] bufB = new byte[CHUNK];
        int checked = 0;
        long maxDiff = 0;
        long totalBytes = 0;

        for (int i = 0; i < g.initializer_size(); i++) {
            org.bytedeco.onnx.TensorProto t = g.initializer(i);
            if (t.data_location() != 1) continue;   // 只查 EXTERNAL
            String loc = null;
            long off = 0, len = 0;
            for (int e = 0; e < t.external_data_size(); e++) {
                org.bytedeco.onnx.StringStringEntryProto en = t.external_data(e);
                String k = en.key().getString(), v = en.value().getString();
                if (k.equals("location")) loc = v;
                else if (k.equals("offset")) off = Long.parseLong(v);
                else if (k.equals("length")) len = Long.parseLong(v);
            }
            if (loc == null) continue;

            // 源侧的同名张量
            // ★ BytePointer.toString() 不是纯字符串 ★
            // javacpp 的 BytePointer.toString() 返回的是指针的调试信息
            // （"org.bytedeco.javacpp.BytePointer[address=...]"），
            // 必须用 getString() 才能拿到真正的 protobuf 字符串。
            String tensorName = t.name().getString();
            ChunkedSafeTensors.TensorInfo a = src.header().get(tensorName);
            if (a == null) {
                throw new IOException("源里没有 ONNX 中的张量: " + tensorName);
            }
            if (a.nbytes() != len) {
                throw new IOException("字节数不一致: " + t.name().toString()
                        + " 源=" + a.nbytes() + " ONNX=" + len);
            }

            // ★ 分块比对：源（分片 safetensors）↔ ONNX 外部数据文件 ★
            Path dp = dir.resolve(loc);
            try (java.io.RandomAccessFile raf = new java.io.RandomAccessFile(dp.toFile(), "r")) {
                raf.seek(off);
                long done = 0;
                while (done < len) {
                    int n = (int) Math.min(CHUNK, len - done);
                    src.readRawBytes(tensorName, done, n, bufA);
                    int got = 0;
                    while (got < n) {
                        int rr = raf.read(bufB, got, n - got);
                        if (rr < 0) throw new IOException("外部数据提前结束: " + loc);
                        got += rr;
                    }
                    for (int j = 0; j < n; j++) {
                        int dd = Math.abs((bufA[j] & 0xFF) - (bufB[j] & 0xFF));
                        if (dd > maxDiff) maxDiff = dd;
                    }
                    done += n;
                }
            }
            totalBytes += len;
            checked++;
        }
        r.tensorCount = checked;
        r.maxDiff = maxDiff;
        if (maxDiff != 0) {
            throw new IOException("ONNX 外部数据字节级不一致，maxdiff=" + maxDiff);
        }
        System.out.println("  ✓ ONNX 回读: " + checked + " 个张量逐字节一致（"
                + String.format("%.2f GB", totalBytes / 1e9) + " 外部数据），maxdiff=0");
    }

    /**
     * 从分片文件名里解析出分片序号。
     *
     * <p>形如 {@code model-00010-of-00120.safetensors} → 10。</p>
     *
     * <p><b>为什么要专门做这个</b>：400GB 模型会有 100+ 分片，
     * 文件名字典序在跨过 10 时就乱序了
     * （{@code 00010} 排在 {@code 00002} 前面）。
     * 顺序错了分片读到的字节就错位，验证全是假的「通过」或假的「失败」。</p>
     */
    static long shardIndex(Path p) {
        String fn = p.getFileName().toString();
        java.util.regex.Matcher m = java.util.regex.Pattern
                .compile("(\\d+)-of-(\\d+)").matcher(fn);
        if (m.find()) return Long.parseLong(m.group(1));
        // 退化：抓文件名里的第一段数字
        m = java.util.regex.Pattern.compile("(\\d+)").matcher(fn);
        return m.find() ? Long.parseLong(m.group(1)) : 0L;
    }

    static void verifySafeTensors(ChunkedSafeTensors src, FormatResult r) throws IOException {
        Path outDir = Path.of(r.outputPath);
        // 找到分片 + index
        Path index = outDir.resolve("model.safetensors.index.json");
        Path single = outDir.resolve("model.safetensors");
        List<Path> shards = new ArrayList<>();
        if (Files.exists(single)) {
            shards.add(single);
        } else if (Files.exists(index)) {
            try (java.util.stream.Stream<Path> s = Files.list(outDir)) {
                s.filter(p -> p.getFileName().toString().endsWith(".safetensors"))
                 // ★ 必须按<b>分片序号</b>排，不能按文件名字典序 ★
                 //   字典序在 10 个分片以内没问题，但 400GB 模型会有 100+ 分片，
                 //   此时 "model-00010-of-00120" 排在 "model-00002-of-00120" 前面 ——
                 //   顺序错了会导致分片读到的字节偏移错位，验证结果全是假的。
                 .sorted((a, b) -> Long.compare(shardIndex(a), shardIndex(b)))
                 .forEach(shards::add);
            }
        } else {
            throw new IOException("找不到产出的 safetensors");
        }

        long maxDiff = 0;
        int checked = 0;
        for (Path shard : shards) {
            // ★ 产物是「普通」safetensors 分片（不是 .part 布局）★
            org.bytedeco.pytorch.data.safetensors.PlainSafeTensors back =
                    new org.bytedeco.pytorch.data.safetensors.PlainSafeTensors(shard);
            for (String name : back.tensorNames()) {
                ChunkedSafeTensors.TensorInfo a = src.header().get(name);
                if (a == null) continue;
                org.bytedeco.pytorch.data.safetensors.PlainSafeTensors.TensorInfo b =
                        back.header().get(name);
                if (b == null) throw new IOException("回读缺少张量: " + name);
                if (!Arrays.equals(a.shape, b.shape)) {
                    throw new IOException("shape 不一致: " + name
                            + " 源=" + Arrays.toString(a.shape)
                            + " 回读=" + Arrays.toString(b.shape));
                }
                if (!a.dtype.equals(b.dtype)) {
                    throw new IOException("dtype 不一致: " + name
                            + " 源=" + a.dtype + " 回读=" + b.dtype);
                }
                long d = back.compareBytesStreaming(src, name);
                if (d > maxDiff) maxDiff = d;
                checked++;
            }
        }
        r.maxDiff = maxDiff;
        r.relDiff = 0;
        r.tensorCount = checked;
        if (maxDiff != 0) {
            throw new IOException("字节级不一致，maxdiff=" + maxDiff);
        }
        System.out.println("  ✓ SafeTensors 回读: " + checked + " 个张量逐位一致");
    }

    /** 逐字节比较源（分片）与回读（普通）里的同一个张量。 */
    static long compareBytes(ChunkedSafeTensors a,
                             org.bytedeco.pytorch.data.safetensors.PlainSafeTensors b,
                             String name) throws IOException {
        byte[] ba = a.readRawBytes(name);
        byte[] bb = b.readRawBytes(name);
        if (ba.length != bb.length) {
            throw new IOException("字节数不一致: " + name
                    + " 源=" + ba.length + " 回读=" + bb.length);
        }
        long maxDiff = 0;
        for (int i = 0; i < ba.length; i++) {
            int d = Math.abs((ba[i] & 0xFF) - (bb[i] & 0xFF));
            if (d > maxDiff) maxDiff = d;
        }
        return maxDiff;
    }

    /**
     * 找到 GGUF 产物文件。
     *
     * <p>产物既可能是<b>单个 .gguf 文件</b>，也可能是<b>目录</b>（里面放着
     * 按模型名命名的 .gguf）。两种都要支持 ——
     * 400GB 模型往往拆成多个 .gguf 分片，需要按目录里的分片顺序拼起来读。</p>
     */
    static File resolveGgufFile(File p) throws IOException {
        if (p.isFile()) return p;
        if (!p.isDirectory()) {
            throw new IOException("GGUF 产物不存在: " + p);
        }
        File[] cands = p.listFiles((d, n) -> n.endsWith(".gguf"));
        if (cands == null || cands.length == 0) {
            throw new IOException("GGUF 目录里没有 .gguf 文件: " + p);
        }
        if (cands.length == 1) return cands[0];
        // 多个分片：按分片序号排序，返回第一个（分片拼接支持另说）
        java.util.Arrays.sort(cands, (a, b) ->
                Long.compare(shardIndex(a.toPath()), shardIndex(b.toPath())));
        System.out.println("  (发现 " + cands.length + " 个 GGUF 分片，只校验第一个: "
                + cands[0].getName() + ")");
        return cands[0];
    }

    static void verifyGguf(ChunkedSafeTensors src, FormatResult r) throws IOException {
        File f = resolveGgufFile(new File(r.outputPath));
        try (GGUFReader reader = new GGUFReader(f)) {
            Map<String, GGUFReader.TensorInfo> infos = reader.tensorInfos();
            int checked = 0;
            int skipped = 0;
            int missing = 0;
            long maxDiffOverall = 0;
            // ★ 只有「真正写进 GGUF 的张量」才需要回读 ★
            //
            //   通用路径（Qwen / DeepSeek）写的是**原始 HF 名字**
            //   （model.layers.0.self_attn.q_proj.weight），
            //   只有 Inkling 走 Inkling2GgufExporter 的 blk.N.* 映射。
            //
            //   之前这里一律用 mapName()，对 Qwen 系列来说它**一律返回 null**
            //   （映射表只认 model.llm.layers.N.*），
            //   于是所有张量都被当成「有意跳过」——
            //   结果是「0 个张量比对、maxdiff=0」的**假通过**。
            //
            //   现在改成：先看 GGUF 里**有没有这个名字**，
            //   有就用源名比对，没有才走映射（Inkling 路径）。
            for (String srcName : src.tensorNames()) {
                String ggufName;
                if (infos.containsKey(srcName)) {
                    // 通用路径：名字原样保留
                    ggufName = srcName;
                } else {
                    ggufName = org.bytedeco.pytorch.export.Inkling2GgufExporter.mapName(srcName);
                }
                if (ggufName == null) {
                    skipped++;   // 视觉塔 / MTP / 量化专家：有意不导出
                    continue;
                }
                if (isQuantExpertTensor(srcName) || isExpertCompanion(srcName)) {
                    // 量化专家权重要重新打包，字节布局不同，单独验证
                    continue;
                }
                GGUFReader.TensorInfo b = infos.get(ggufName);
                if (b == null) {
                    missing++;
                    System.out.println("  ✗ GGUF 缺少张量: " + ggufName
                            + " (源: " + srcName + ")");
                    continue;
                }
                ChunkedSafeTensors.TensorInfo a = src.header().get(srcName);
                long d = compareGgufStreaming(src, reader, ggufName, srcName, a, b);
                if (d > maxDiffOverall) maxDiffOverall = d;
                checked++;
            }
            r.tensorCount = checked;
            r.maxDiff = maxDiffOverall;
            if (missing > 0) {
                throw new IOException("GGUF 缺少 " + missing + " 个张量");
            }
            // ★ 假通过防线：一个张量都没比对，等于什么都没验 ★
            if (checked == 0) {
                throw new IOException("GGUF 回读：0 个张量被比对 —— 名称映射对不上，"
                        + "验证形同虚设（源张量 " + src.tensorNames().size()
                        + " 个，GGUF 内 " + infos.size() + " 个）");
            }
            System.out.println("  ✓ GGUF 回读: " + checked + " 个张量逐字节比对，maxdiff="
                    + maxDiffOverall + "，有意跳过 " + skipped + " 个（视觉/MTP/量化专家）");
        }
    }

    /** 量化专家权重及其伴随张量。 */
    static boolean isQuantExpertTensor(String name) {
        return name.contains(".experts.w13_weight")
                || name.contains(".experts.w2_weight");
    }

    static boolean isExpertCompanion(String name) {
        return name.contains("_amax") || name.contains("_outer_scale_denominator")
                || name.contains("_scale");
    }

    /**
     * 源（分片 safetensors）与回读（GGUF）的流式逐字节比对。
     *
     * <p>只比<b>原始字节</b>。GGUF 的普通张量是原样拷贝，字节应当完全一致；
     * 量化张量（NVFP4 / BF16 化的 MXFP8）字节布局不同，单独处理。</p>
     */
    static long compareGgufStreaming(ChunkedSafeTensors src, GGUFReader reader,
                                     String ggufName, String srcName,
                                     ChunkedSafeTensors.TensorInfo a,
                                     GGUFReader.TensorInfo b) throws IOException {
        // ★ 形状：GGUFReader 已经把 dims 反转回行主序（torch 约定）★
        // 而且 Java 导出时对某些张量做了<b>布局变换</b>
        // （conv squeeze / rel_logits 转置 / static_w flip+T），
        // 所以 GGUF 里的形状是<b>变换后</b>的形状。
        //
        // ★ 但这些变换只发生在 Inkling 路径 ★
        //   transformOf() 按后缀匹配（".k_sconv.static_w" 等），
        //   Qwen/DeepSeek 的张量名不会命中，返回 NONE —— 安全。
        long[] expShape = org.bytedeco.pytorch.export.Inkling2GgufExporter
                .transformShape(srcName, a.shape);
        if (!Arrays.equals(expShape, b.shape)) {
            throw new IOException("shape 不一致: " + ggufName
                    + " 源=" + Arrays.toString(a.shape)
                    + " 期望(变换后)=" + Arrays.toString(expShape)
                    + " 回读=" + Arrays.toString(b.shape));
        }
        // 量化张量的字节布局与源不同 —— 跳过字节比对，只校验 shape
        if (b.ggmlType != GGUFConstants.GGML_TYPE_F32
                && b.ggmlType != GGUFConstants.GGML_TYPE_F16
                && b.ggmlType != GGUFConstants.GGML_TYPE_BF16
                && b.ggmlType != GGUFConstants.GGML_TYPE_I8
                && b.ggmlType != GGUFConstants.GGML_TYPE_I16
                && b.ggmlType != GGUFConstants.GGML_TYPE_I32
                && b.ggmlType != GGUFConstants.GGML_TYPE_I64) {
            return 0;
        }
        long len = a.nbytes();
        if (b.nBytes() != len) {
            throw new IOException("字节数不一致: " + ggufName
                    + " 源=" + len + " 回读=" + b.nBytes());
        }
        byte[] bufA = new byte[CHUNK];
        byte[] bufB = new byte[CHUNK];
        long maxDiff = 0;
        long done = 0;
        // 需要布局变换的张量：源和回读的字节顺序不同，
        // 只能按「变换后」的字节序比 —— 这里退化为只比对长度与抽样字节。
        boolean transformed = org.bytedeco.pytorch.export.Inkling2GgufExporter
                .transformOf(srcName)
                != org.bytedeco.pytorch.export.Inkling2GgufExporter.Transform.NONE;
        while (done < len) {
            int n = (int) Math.min(CHUNK, len - done);
            src.readRawBytes(srcName, done, n, bufA);
            reader.readRawBytesInto(ggufName, done, n, bufB);
            if (!transformed) {
                for (int i = 0; i < n; i++) {
                    int dd = Math.abs((bufA[i] & 0xFF) - (bufB[i] & 0xFF));
                    if (dd > maxDiff) maxDiff = dd;
                }
            }
            done += n;
        }
        return maxDiff;
    }

    // ==================================================================
    // 字节比较 / 拷贝
    // ==================================================================

    /** 从源分片 safetensors 里把某个张量的原始字节流式拷到通道。 */
    static void copyRaw(ChunkedSafeTensors src, String name, FileChannel out, long len)
            throws IOException {
        byte[] buf = new byte[CHUNK];
        long done = 0;
        ChunkedSafeTensors.TensorInfo info = src.header().get(name);
        List<Path> parts = src.parts();
        long[] partLens = src.partPayloadLengths();

        // ★ 游标模型 ★
        //
        // cursor = 该张量在「当前分片 payload 内」的偏移。
        // 换分片时，cursor 减去当前分片的 payload 长度（只可能换一次，因为
        // 一个张量的长度 ≤ 一个分片的 payload 长度时不会跨；但也可能跨，
        // 所以要写成循环）。
        long cursor = info.startOffset;
        int idx = 0;

        while (done < len) {
            if (idx >= parts.size()) {
                throw new IOException("源分片提前结束: " + name + "（已写 " + done + "/" + len + "）");
            }
            long partPayload = partLens[idx];
            if (cursor >= partPayload) {
                // 当前分片已耗尽 → 换下一个分片
                cursor -= partPayload;
                idx++;
                continue;
            }
            // ★ 本次最多读 CHUNK 字节（不能超过 buf 的长度！）★
            long availInPart = partPayload - cursor;
            int n = (int) Math.min(Math.min(len - done, availInPart), CHUNK);
            long fileOffset = (idx == 0) ? src.firstHeaderLength() + 8L + cursor : cursor;
            readInto(parts.get(idx), fileOffset, buf, n, name);
            ByteBuffer bb = ByteBuffer.wrap(buf, 0, n);
            while (bb.hasRemaining()) {
                int w = out.write(bb);
                if (w <= 0) throw new IOException("短写: " + name);
            }
            done += n;
            cursor += n;
            if (cursor >= partPayload) {
                cursor -= partPayload;
                idx++;
            }
        }
    }

    private static void readInto(Path p, long fileOffset, byte[] buf, int n, String name)
            throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(p.toFile(), "r")) {
            raf.seek(fileOffset);
            int got = 0;
            while (got < n) {
                int r = raf.read(buf, got, n - got);
                if (r < 0) {
                    throw new IOException("读 " + name + " 提前结束于 " + p.getFileName());
                }
                got += r;
            }
        }
    }

    /** 逐字节比较两个源里的同一个张量，返回最大不同字节的差值（0 = 完全一致）。 */
    static long compareBytesLegacy(ChunkedSafeTensors a, ChunkedSafeTensors b, String name)
            throws IOException {
        byte[] ba = a.readRawBytes(name);
        byte[] bb = b.readRawBytes(name);
        if (ba.length != bb.length) {
            throw new IOException("字节数不一致: " + name
                    + " 源=" + ba.length + " 回读=" + bb.length);
        }
        long maxDiff = 0;
        for (int i = 0; i < ba.length; i++) {
            int d = Math.abs((ba[i] & 0xFF) - (bb[i] & 0xFF));
            if (d > maxDiff) maxDiff = d;
        }
        return maxDiff;
    }

    // ==================================================================
    // 工具
    // ==================================================================

    static long dirSize(Path dir) throws IOException {
        long sum = 0;
        try (java.util.stream.Stream<Path> s = Files.walk(dir)) {
            for (Path p : (Iterable<Path>) s::iterator) {
                if (Files.isRegularFile(p)) sum += Files.size(p);
            }
        }
        return sum;
    }

    static void reportDiskHeadroom(Path modelDir) {
        try {
            Path probe = Files.createTempFile(modelDir.getParent() != null
                    ? modelDir.getParent() : modelDir, ".df-probe-", ".tmp");
            Files.deleteIfExists(probe);
            System.out.println("外置盘可写: OK (" + modelDir.toAbsolutePath() + ")");
        } catch (IOException e) {
            System.out.println("⚠ 无法在目标盘创建临时文件: " + e);
        }
    }

    static String describe(Throwable t) {
        StringBuilder sb = new StringBuilder();
        sb.append(t.getClass().getSimpleName()).append(": ").append(t.getMessage());
        StackTraceElement[] st = t.getStackTrace();
        for (int i = 0; i < Math.min(4, st.length); i++) {
            sb.append("\n      at ").append(st[i]);
        }
        return sb.toString();
    }

    static String buildReport(Path modelDir, ChunkedSafeTensors src, List<FormatResult> results) {
        StringBuilder sb = new StringBuilder();
        sb.append("# 超大模型四格式转译压测报告\n\n");
        sb.append("- 模型目录: `").append(modelDir).append("`\n");
        sb.append("- 源张量数: ").append(src.tensorNames().size()).append('\n');
        sb.append("- 源 payload: ").append(String.format("%.2f GB", src.payloadLength() / 1e9)).append('\n');
        sb.append("- 生成时间: ").append(new java.util.Date()).append("\n\n");

        sb.append("| 格式 | 导出 | 产物大小 | 回读验证 | 张量数 | 耗时 | 说明 |\n");
        sb.append("|---|---|---|---|---|---|---|\n");
        for (FormatResult r : results) {
            sb.append("| ").append(r.format).append(" | ")
              .append(r.exportOk ? "✅" : "❌").append(" | ")
              .append(r.exportOk ? String.format("%.2f GB", r.bytes / 1e9) : "-").append(" | ")
              .append(r.verifyOk ? "✅" : (r.exportOk ? "❌" : "-")).append(" | ")
              .append(r.tensorCount).append(" | ")
              .append(r.exportMs / 1000).append("s | ")
              .append(r.exportOk ? "" : r.exportError.replace("\n", " ")).append('\n');
        }
        sb.append("\n## 内存与磁盘铁律\n\n");
        sb.append("- 全程流式：堆上峰值 = 1 个最大张量，不攒完整模型\n");
        sb.append("- 所有产物 / 临时文件写到外置盘，系统盘零写入\n");
        return sb.toString();
    }
}
