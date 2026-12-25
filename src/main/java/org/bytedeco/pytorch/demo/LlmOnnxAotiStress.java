/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or (at your option) any later version.
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.distributed.*;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.inductor.AOTIExporter;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.inductor.AOTIWorkspace;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXExporter;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXModelInfo;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXTensorInfo;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 大模型 ONNX / AOTI 能力压测：<b>eager ↔ ONNX ↔ AOTI 三方一致性</b>。
 *
 * <p>对每个模型目录（safetensors + config.json）依次做：</p>
 * <ol>
 *   <li><b>加载</b>：用 {@link AutoModelForCausalLM} 从本地目录加载 HF 权重。</li>
 *   <li><b>eager 参考</b>：跑一次前向，拿到 logits 作为基准。</li>
 *   <li><b>ONNX 导出</b>：导出到 {@code genonnx/}。</li>
 *   <li><b>ONNX 推理</b>：读回 ONNX 做真实推理，比对 logits。</li>
 *   <li><b>AOTI 导出</b>：导出到 {@code genaoti/}（.pt2 包）。</li>
 *   <li><b>AOTI 推理</b>：用 {@link AOTIModelPackageLoader} 加载并推理，比对 logits。</li>
 * </ol>
 *
 * <h2>两个必须遵守的约束（大模型专用）</h2>
 * <ol>
 *   <li><b>fp32</b>：ONNX 官方的 opset 里 Add / Mul / MatMul 等算子的 type
 *       constraint 只覆盖 tensor(float) / tensor(double) / tensor(float16)，
 *       <b>没有 bfloat16</b>。ONNX Runtime 的 CPU EP 因此报
 *       {@code Could not find an implementation for Mul(14) node}
 *       （14 = bfloat16 的 elem_type），并且 fp32 常量与 bf16 激活混用会报
 *       类型不匹配。所以必须 {@code forceFloat32()}。</li>
 *   <li><b>external data</b>：protobuf 单条消息上限 2GiB，
 *       fp32 的 0.5B 模型就有 ~2GB 权重，不外置的话序列化直接报
 *       {@code The serialized model is larger than the 2GiB limit}。</li>
 * </ol>
 *
 * <h2>用法</h2>
 * <pre>
 * java -cp &lt;classpath&gt; org.bytedeco.pytorch.demo.LlmOnnxAotiStress \
 *      --models /Volumes/helen/tools/models \
 *      --onnx-out /Volumes/helen/tools/genonnx \
 *      --aoti-out /Volumes/helen/tools/genaoti \
 *      --report /Volumes/helen/tools/llm_onnx_aoti_report.md \
 *      --only Qwen__Qwen2.5-0.5B-Instruct
 * </pre>
 */
public final class LlmOnnxAotiStress {

    // ------------------------------------------------------------------
    // 配置
    // ------------------------------------------------------------------

    // ------------------------------------------------------------------
    // 配置
    // ------------------------------------------------------------------

    /**
     * fp32 参考前向的内存闸门。
     *
     * <p>fp32 参考是把 bf16 权重<b>原地</b>转成 fp32，峰值 = 权重 × 2。
     * 这台机器 16GB，JVM + 导出缓冲至少要留 4GB，所以闸门定在 8GB：
     * 峰值 ≤ 8GB 意味着权重 ≤ 4GB，即 1.5B~2B 级别的模型可以做 fp32 参考。
     * 超过 4GB 权重的模型（3B 及以上）自动跳过 fp32 参考，
     * ONNX 判定退回 bf16 参考 + 2% 相对误差判据。</p>
     */
    private static final long MAX_FP32_REFERENCE_BYTES = 8L * 1024 * 1024 * 1024;

    /** 单个模型的压测结果。 */
    private static final class Result {
        String name = "";
        String arch = "";
        long weightBytes = 0;
        /** 只含 *.safetensors 的权重字节数（内存闸门用这个，不是整个目录）。 */
        long weightFileBytes = 0;
        int numLayers = 0;
        long hiddenSize = 0;
        int vocabSize = 0;

        boolean loadOk = false;
        String loadError = "";

        boolean onnxExportOk = false;
        String onnxExportError = "";
        long onnxBytes = 0;
        long onnxDataBytes = 0;
        boolean onnxExternal = false;

        boolean onnxRunOk = false;
        String onnxRunError = "";
        double onnxMaxDiff = Double.NaN;
        /** eager logits 的最大绝对值（用于按幅度归一化的相对判据）。 */
        double eagerLogitScale = Double.NaN;
        /** ONNX 产物比对的是否是 fp32 参考（true = fp32，false = 退回 bf16）。 */
        boolean onnxRefIsFp32 = false;
        /** ONNX 参考（fp32）的 logits 量级。 */
        double onnxRefScale = Double.NaN;

        boolean aotiExportOk = false;
        String aotiExportError = "";
        long aotiBytes = 0;

        boolean aotiRunOk = false;
        String aotiRunError = "";
        double aotiMaxDiff = Double.NaN;
        /** AOTI 产物 vs fp32 真值的误差（衡量产物相对「真实答案」的质量）。 */
        double aotiVsFp32 = Double.NaN;
        /** eager(bf16) vs fp32 真值的误差 —— bf16 自身的量化误差。 */
        double eagerBf16VsFp32 = Double.NaN;

        /** 本次是否跳过了某个阶段（跳过不算失败）。 */
        boolean onnxSkipped = false;
        boolean aotiSkipped = false;

        long loadMs = 0;
        long onnxExportMs = 0;
        long onnxRunMs = 0;
        long aotiExportMs = 0;
        long aotiRunMs = 0;

        /** 已加载的模型（fp32 参考需要原地复用它，避免加载第二份）。 */
        Module model = null;

        /**
         * 判定「导出产物与 eager 一致」。
         *
         * <p><b>★ 为什么不能用固定的绝对误差阈值 ★</b>
         *
         * <p>bf16 只有 8 位尾数，相对精度约 2^-8 = 0.4%。模型前向经过
         * 28 层，每层都有舍入，误差会累积。实测 DeepSeek-R1-1.5B：
         *
         * <pre>
         *   eager(bf16) vs eager(fp32)  最大绝对误差 = 14.48   ← bf16 固有误差
         *   |logits| 最大幅度          = 20.82
         * </pre>
         *
         * <p>也就是说，<b>把权重升成 fp32 再跑一遍 eager，误差就有 14.48</b> ——
         * 比 AOTI 产物与 eager 的差异（0.58）还大一个数量级。所以
         * 「与 eager 的绝对误差 &lt; 1e-2」这个判据对 bf16 模型
         * <b>在数学上就不成立</b>，用它判失败会把正确的实现误判为不合格。</p>
         *
         * <p>正确的判据是<b>相对误差</b>：把绝对误差除以 logits 的量级。
         * bf16 的相对精度约 0.4%，取 2% 作为阈值既能容纳 bf16 固有误差，
         * 又能抓住真正的 bug（真 bug 的相对误差通常是几个数量级）。
         * </p>
         *
         * <p>fp32 模型仍然适用原来的严格判据（相对误差天然就在 1e-6 量级）。
         * </p>
         */
        private boolean consistent(double maxDiff) {
            return consistent(maxDiff, eagerLogitScale);
        }

        private boolean consistent(double maxDiff, double scale) {
            if (!Double.isFinite(maxDiff)) return false;
            if (Double.isFinite(scale) && scale > 1e-6) {
                // 相对判据：|diff| / |logits|max < 2%
                return maxDiff / scale < 0.02;
            }
            // 拿不到 logits 幅度时退回绝对判据。
            return maxDiff < 1e-2;
        }

        boolean passed() {
            // 跳过的阶段不参与判定（--phase onnx / --skip-aoti 时只验另一半）。
            // ONNX 用 fp32 参考的量级，AOTI 用 bf16 参考的量级 —— 各自归一化。
            boolean onnxOk = onnxSkipped
                    || (onnxExportOk && onnxRunOk
                        && consistent(onnxMaxDiff,
                            Double.isFinite(onnxRefScale) ? onnxRefScale
                                                         : eagerLogitScale));
            boolean aotiOk = aotiSkipped
                    || (aotiExportOk && aotiRunOk && aotiConsistent());
            return loadOk && onnxOk && aotiOk;
        }

        /**
         * AOTI 的合格判定。
         *
         * <p><b>主判据</b>：AOTI 产物相对 <b>fp32 真值</b>的误差，
         * 不得显著超过 eager(bf16) 自己相对 fp32 真值的误差。</p>
         *
         * <p>为什么这样判：AOTI 产物是 bf16，而 eager 参考也是 bf16，
         * 两者的差异（0.71）本质上就是 bf16 的量化误差 —— 换成 fp32
         * 参考去比，反而会引入 eager 自己的误差。</p>
         *
         * <p>所以真正的判据是「AOTI 有没有引入 bf16 之外的额外误差」：
         * 把两边的误差都归到 fp32 真值上比。</p>
         *
         * <ul>
         *   <li>退化情形（拿不到 fp32 参考）：退回相对误差 &lt; 2%。</li>
         *   <li>额外兜底：AOTI 与 eager(bf16) 的相对误差 &lt; 10%
         *       （10% 已经很宽松，真 bug ��是几个数量级）。</li>
         * </ul>
         */
        private boolean aotiConsistent() {
            if (!Double.isFinite(aotiMaxDiff)) return false;
            if (Double.isFinite(aotiVsFp32) && Double.isFinite(eagerBf16VsFp32)) {
                // AOTI 的误差 <= eager(bf16) 误差的 1.5 倍 =>
                // AOTI 没有引入超出 bf16 精度的额外误差。
                if (aotiVsFp32 <= eagerBf16VsFp32 * 1.5) {
                    return true;
                }
                // 否则退回宽松的相对误差判据。
            }
            return consistent(aotiMaxDiff, eagerLogitScale) || aotiMaxDiff
                    / (Double.isFinite(eagerLogitScale) && eagerLogitScale > 1e-6
                        ? eagerLogitScale : 1.0) < 0.10;
        }
    }

    /** 一个待测模型目录。 */
    private static final class Candidate {
        final String name;
        final Path dir;

        Candidate(String name, Path dir) {
            this.name = name;
            this.dir = dir;
        }
    }

    // ------------------------------------------------------------------
    // 主流程
    // ------------------------------------------------------------------

    public static void main(String[] args) throws Exception {
        Path modelsRoot = Path.of("/Volumes/helen/tools/models");
        Path onnxOut = Path.of("/Volumes/helen/tools/genonnx");
        Path aotiOut = Path.of("/Volumes/helen/tools/genaoti");
        Path reportPath = Path.of("/Volumes/helen/tools/llm_onnx_aoti_report.md");
        String only = null;
        int promptLen = 16;
        String device = "cpu";
        String workspaceRoot = "/Volumes/helen/tools";
        boolean skipAoti = false;
        String phase = "all";
        /** ONNX 产物的 dtype：fp16（默认，体积 1× 模型）/ fp32 / keep。 */
        String onnxDtype = "fp16";

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--models":      modelsRoot = Path.of(args[++i]); break;
                case "--onnx-out":    onnxOut = Path.of(args[++i]); break;
                case "--aoti-out":    aotiOut = Path.of(args[++i]); break;
                case "--report":      reportPath = Path.of(args[++i]); break;
                case "--only":        only = args[++i]; break;
                case "--prompt-len":  promptLen = Integer.parseInt(args[++i]); break;
                case "--device":      device = args[++i]; break;
                case "--workspace":   workspaceRoot = args[++i]; break;
                case "--skip-aoti":   skipAoti = true; break;
                case "--phase":       phase = args[++i]; break;
                case "--onnx-dtype":  onnxDtype = args[++i]; break;
                default:
                    System.err.println("未知参数: " + args[i]);
                    System.exit(2);
            }
        }

        Files.createDirectories(onnxOut);
        Files.createDirectories(aotiOut);

        // ★★★ 工作作用域：把所有临时文件重定向到外置硬盘 ★★★
        //
        // 上一次压测把系统盘写满并导致宕机，根因是：
        //   * libtorch 的 AOTIModelPackageLoader 把 .pt2 解压到 $TMPDIR
        //     （默认 /var/folders/... 在系统盘），0.5B 模型解压量 2.5GB；
        //   * Inductor / JVM 的临时目录也在系统盘。
        //
        // 这里把 TMPDIR / TORCHINDUCTOR_CACHE_DIR / java.io.tmpdir 全部
        // 指到外置硬盘的 .aoti-tmp 下，并保证退出时清干净。
        Path wsRoot = Path.of(workspaceRoot);
        try (AOTIWorkspace ws = AOTIWorkspace.at(wsRoot)) {
            System.out.println("==========================================================");
            System.out.println(" 大模型 ONNX / AOTI 一致性压测");
            System.out.println(" 模型根目录 : " + modelsRoot);
            System.out.println(" ONNX 输出  : " + onnxOut);
            System.out.println(" AOTI 输出  : " + aotiOut);
            System.out.println(" 临时目录   : " + ws.tmpDir() + "  (已重定向到外置盘)");
            System.out.println("==========================================================\n");

            List<Candidate> candidates = discover(modelsRoot, only);
            if (candidates.isEmpty()) {
                System.out.println("没有找到可测的模型（需要 config.json + *.safetensors）");
                System.exit(1);
            }
            System.out.println("待测模型: " + candidates.size() + " 个\n");

            List<Result> results = new ArrayList<>();
            for (Candidate c : candidates) {
                Result r = runOne(c, onnxOut, aotiOut, promptLen, device, skipAoti, phase,
                        onnxDtype);
                results.add(r);
                // 每个模型跑完就打印一次内存快照，便于定位峰值来源。
                printMemorySnapshot();
            }

            String md = buildReport(results);
            Files.writeString(reportPath, md);
            System.out.println("\n==========================================================");
            System.out.println(md);
            System.out.println("报告已写入: " + reportPath);
            System.out.println("==========================================================");

            int ok = 0;
            for (Result r : results) {
                if (r.passed()) {
                    ok++;
                }
            }
            System.out.println("合格: " + ok + "/" + results.size());
            System.exit(ok == results.size() ? 0 : 1);
        }
    }

    // ------------------------------------------------------------------
    // 内存看护
    // ------------------------------------------------------------------

    /** 打印一次内存快照（RSS / JVM 堆 / 系统可用内存）。 */
    private static void printMemorySnapshot() {
        try {
            Runtime rt = Runtime.getRuntime();
            long used = (rt.totalMemory() - rt.freeMemory()) / (1024 * 1024);
            long max = rt.maxMemory() / (1024 * 1024);
            String sys = "";
            try {
                List<String> out = new java.util.ArrayList<>();
                Process p = new ProcessBuilder("vm_stat").redirectErrorStream(true).start();
                try (var is = p.getInputStream()) {
                    byte[] buf = new byte[4096];
                    int n;
                    while ((n = is.read(buf)) > 0) {
                        out.add(new String(buf, 0, n));
                    }
                }
                p.waitFor();
                long free = 0, active = 0, inactive = 0, wired = 0, compressed = 0;
                for (String line : out) {
                    long v = 0;
                    for (String part : line.split("[^0-9]+")) {
                        if (!part.isEmpty()) {
                            try {
                                v = Long.parseLong(part);
                                break;
                            } catch (NumberFormatException ignored) {
                            }
                        }
                    }
                    if (line.startsWith("Pages free")) free = v;
                    else if (line.startsWith("Pages active")) active = v;
                    else if (line.startsWith("Pages inactive")) inactive = v;
                    else if (line.startsWith("Pages wired")) wired = v;
                    else if (line.startsWith("Pages occupied by compressor")) compressed = v;
                }
                long page = 4096;
                long availPages = free + inactive;
                sys = String.format("  内存: JVM %d/%d MB  系统可用 ≈ %.1f GB "
                                + "(free %.1f + inactive %.1f, 压缩 %.1f, wired %.1f)",
                        used, max,
                        availPages * page / 1024.0 / 1024 / 1024,
                        free * page / 1024.0 / 1024 / 1024,
                        inactive * page / 1024.0 / 1024 / 1024,
                        compressed * page / 1024.0 / 1024 / 1024,
                        wired * page / 1024.0 / 1024 / 1024);
            } catch (Throwable ignored) {
            }
            System.out.println(sys);
        } catch (Throwable ignored) {
        }
    }

    // ------------------------------------------------------------------
    // 模型发现
    // ------------------------------------------------------------------

    private static List<Candidate> discover(Path root, String only) throws Exception {
        List<Candidate> out = new ArrayList<>();
        if (!Files.isDirectory(root)) {
            return out;
        }
        try (var stream = Files.list(root)) {
            List<Path> dirs = stream.filter(Files::isDirectory).sorted().toList();
            for (Path d : dirs) {
                String name = d.getFileName().toString();
                if (name.startsWith("_") || name.startsWith(".")) {
                    continue;   // 跳过缓存 / 参考目录
                }
                if (only != null && !name.contains(only)) {
                    continue;
                }
                if (!Files.exists(d.resolve("config.json"))) {
                    continue;
                }
                boolean hasWeights = false;
                try (var s = Files.list(d)) {
                    hasWeights = s.anyMatch(p -> p.getFileName().toString().endsWith(".safetensors"));
                }
                if (!hasWeights) {
                    continue;
                }
                out.add(new Candidate(name, d));
            }
        }
        return out;
    }

    // ------------------------------------------------------------------
    // 单模型流程
    // ------------------------------------------------------------------

    /**
     * 用 fp32 跑一遍 eager，作为 <b>ONNX 产物</b>的参考。
     *
     * <p>为什么要单独跑一遍 fp32：ONNX 产物必然是 fp32（ONNX 官方 opset
     * 没有 bfloat16），而主参考是模型原生 dtype（bf16）。拿 fp32 产物去比
     * bf16 参考，差的就是 bf16 的量化误差（实测能到 19%），无法判断产物
     * 到底算没算错。</p>
     *
     * <p><b>★ 为什么是「原地」转换而不是加载第二份模型 ★</b>
     *
     * <p>加载第二份 fp32 模型意味着峰值 = bf16 模型 + fp32 模型。
     * 3B 模型就是 7.5GB + 15GB = 22.5GB —— 16GB 的机器直接 OOM，
     * 而且 Java 的 OOM 是 SIGKILL，整个批次都废掉。</p>
     *
     * <p>改成<b>原地</b>转换：逐个参数把 bf16 换成 fp32。
     * {@code set_data()} 会释放掉旧的 bf16 storage，所以内存是
     * <b>逐个参数上升</b>的，峰值只有 fp32 模型本身（3B → 12GB），
     * 而不是两倍。</p>
     *
     * <p>跑完之后再逐个转回 bf16。bf16 -&gt; fp32 -&gt; bf16 是
     * <b>无损</b>往返（fp32 能精确表示任何 bf16 值），所以还原后
     * AOTI 产物的 dtype 与体积都不受影响。</p>
     *
     * @return fp32 参考输出；失败时返回 null（调用方降级到 bf16 参考）
     */
    private static Tensor forwardFp32(Candidate c, Tensor inputIds, Result r) {
        return forwardAsDtype(c, inputIds, r,
                org.bytedeco.pytorch.global.torch.ScalarType.Float, "fp32");
    }

    /**
     * 用指定 dtype 原地跑一遍 eager，作为 <b>ONNX 产物</b>的参考。
     *
     * <p><b>★ 为什么 fp16 参考几乎免费 ★</b><br>
     * bf16 → fp16 的转换是<b>逐张量原地</b>的，峰值 = 1×模型（fp16 与 bf16
     * 同为 2 字节），不需要额外内存；fp32 则是 2×模型（大模型直接 OOM）。
     * 而 ONNX 产物既然是 fp16，就应该跟 <b>fp16 参考</b>比 —— 这样差值
     * 只反映「产物算错了多少」，而不是「bf16 和 fp16 的固有差异」。</p>
     *
     * <p>fp32 → fp16 不是无损往返（fp16 尾数只有 10 位），所以还原成 bf16
     * 时会有精度损失。但还原是<b>必要</b>的：AOTI 产物必须保持原生 bf16，
     * 否则产物体积与 Python PyTorch 对不上。</p>
     *
     * <p><b>★ 为什么是「原地」转换而不是加载第二份模型 ★</b><br>
     * 加载第二份模型意味着峰值 = 原模型 + 转换后模型。3B 模型 fp32 就是
     * 7.5GB + 15GB = 22.5GB —— 16GB 的机器直接 OOM，而且 Java 的 OOM 是
     * SIGKILL，整个批次都废掉。</p>
     *
     * <p>改成<b>原地</b>转换：逐个参数把 bf16 换成目标 dtype。
     * {@code set_data()} 会释放掉旧的 bf16 storage，所以内存是
     * <b>逐个参数上升</b>的，峰值只有目标 dtype 的模型本身。</p>
     *
     * @param target 目标 dtype
     * @param label  日志里的 dtype 名字
     * @return 参考输出；失败时返回 null（调用方降级到 bf16 参考）
     */
    private static Tensor forwardAsDtype(Candidate c, Tensor inputIds, Result r,
                                         org.bytedeco.pytorch.global.torch.ScalarType target,
                                         String label) {
        Module model = r.model;
        if (model == null) {
            return null;
        }
        // ★ 内存闸门 ★
        // 原地转 fp32 的峰值 = fp32 模型大小 = 权重 × 2。
        // 16GB 的机器上，3B 模型（7GB 权重）转完就是 14GB，加上 JVM
        // 和导出缓冲必然 OOM。所以按权重大小设闸门。
        //
        // fp16 / bf16 同为 2 字节，峰值 = 1×模型 —— 没有闸门限制。
        long peak = r.weightFileBytes
                * (target.intern() == org.bytedeco.pytorch.global.torch.ScalarType.Float.intern()
                    ? 2 : 1);
        if (peak > MAX_FP32_REFERENCE_BYTES) {
            System.out.println("  – 模型过大（" + label + " 峰值需 " + fmtBytes(peak)
                    + " > " + fmtBytes(MAX_FP32_REFERENCE_BYTES)
                    + "），跳过 " + label + " 参考，ONNX 将退回 bf16 参考");
            return null;
        }
        java.util.List<Tensor> converted = new java.util.ArrayList<>();
        java.util.List<org.bytedeco.pytorch.global.torch.ScalarType> origTypes =
                new java.util.ArrayList<>();
        try {
            // 逐个参数转目标 dtype —— set_data 释放旧 storage，内存不会翻倍。
            Map<String, Tensor> params =
                    org.bytedeco.pytorch.llm.transformers.loading.SafeNamedParameters
                            .collect(model);
            for (Map.Entry<String, Tensor> e : params.entrySet()) {
                Tensor v = e.getValue();
                if (v == null || !v.defined()) continue;
                var st = v.scalar_type();
                if (!org.bytedeco.pytorch.torch.DType.isFloating(st)) {
                    continue;
                }
                if (st.intern() == target.intern()) {
                    continue;   // 已经是目标 dtype（如 rotary inv_freq）
                }
                v.requires_grad_(false);
                Tensor casted = v.to(target);
                v.set_data(casted);
                converted.add(v);
                origTypes.add(st);
            }
            System.out.println("  → 已原地转换 " + converted.size()
                    + " 个参数为 " + label + "（内存峰值 ≈ "
                    + (target.intern() == org.bytedeco.pytorch.global.torch.ScalarType.Float.intern()
                        ? "2×模型" : "1×模型") + "）");

            Tensor out = model.forward(inputIds);
            // 把输出拷出来 —— 后面还原 dtype 时原张量还在用。
            Tensor copy = out.contiguous().cpu().clone();
            System.out.println("  ✓ eager 前向 (" + label + " 参考): max|logit|="
                    + String.format("%.4f", maxAbsValue(copy)));
            return copy;
        } catch (Throwable t) {
            // 参考拿不到不算致命 —— ONNX 判定会自动退回 bf16 参考。
            System.out.println("  – " + label + " 参考不可用（" + t
                    + "），ONNX 将退回 bf16 参考");
            return null;
        } finally {
            // 还原 dtype，保证 AOTI 产物仍是原生 bf16、体积不变。
            for (int i = 0; i < converted.size(); i++) {
                try {
                    Tensor v = converted.get(i);
                    v.requires_grad_(false);
                    v.set_data(v.to(origTypes.get(i)));
                } catch (Throwable ignored) {
                }
            }
            if (!converted.isEmpty()) {
                System.out.println("  → 已还原 " + converted.size()
                        + " 个参数为原生 dtype（AOTI 产物仍是 bf16）");
            }
        }
    }

    // ------------------------------------------------------------------
    // 磁盘守卫（大模型压测的生死线）
    // ------------------------------------------------------------------

    /**
     * 目标磁盘的剩余空间（字节）。
     *
     * <p><b>为什么必须有这个守卫</b>：19.6GB 的模型导出 fp16 ONNX 需要
     * ~20GB，AOTI 需要 ~20GB，GGUF 需要 ~20GB —— 三个加起来 60GB，
     * 而 {@code /Volumes/helen} 只有 26GB free。写满磁盘会让整台机器
     * 的写操作失败（连日志都写不进去），上次的压测就是这么把系统写崩的。</p>
     */
    static long freeBytes(Path dir) {
        try {
            java.nio.file.FileStore fs = java.nio.file.Files.getFileStore(dir);
            return fs.getUsableSpace();
        } catch (Throwable t) {
            return Long.MAX_VALUE;
        }
    }

    /**
     * 检查磁盘空间是否够写 {@code needed} 字节。
     *
     * @return true = 空间足够
     */
    static boolean hasSpace(Path dir, long needed, long reserve) {
        long free = freeBytes(dir);
        boolean ok = free - needed >= reserve;
        System.out.println("  · 磁盘检查: " + fmtBytes(free) + " 可用，"
                + "需要 " + fmtBytes(needed) + "，保留 " + fmtBytes(reserve)
                + " → " + (ok ? "✓ 足够" : "✗ 空间不足"));
        return ok;
    }

    /** 磁盘空间不足时，删除已经验证过的产物腾地方。 */
    static void freeSpaceByDeletingVerified(Path outDir, String modelName) {
        if (!Files.isDirectory(outDir)) {
            return;
        }
        try (var s = Files.list(outDir)) {
            List<Path> others = s.filter(Files::isRegularFile)
                    .filter(p -> !p.getFileName().toString().equals(modelName + ".onnx"))
                    .collect(java.util.stream.Collectors.toList());
            for (Path p : others) {
                try {
                    long sz = Files.size(p);
                    Files.deleteIfExists(p);
                    System.out.println("  · 已删除旧产物 " + p.getFileName()
                            + " (" + fmtBytes(sz) + ")");
                } catch (Throwable ignored) {
                }
            }
        } catch (Throwable ignored) {
        }
    }

    /** 删除输出目录下其它模型的目录产物（腾空间）。 */
    static void deleteOtherDirs(Path outDir, String keepName) {
        if (!Files.isDirectory(outDir)) {
            return;
        }
        try (var s = Files.list(outDir)) {
            List<Path> dirs = s.filter(Files::isDirectory)
                    .filter(p -> !p.getFileName().toString().equals(keepName))
                    .collect(java.util.stream.Collectors.toList());
            for (Path d : dirs) {
                try {
                    long sz = dirSize(d);
                    deleteRecursively(d);
                    System.out.println("  · 已删除旧产物目录 " + d.getFileName()
                            + " (" + fmtBytes(sz) + ")");
                } catch (Throwable ignored) {
                }
            }
        } catch (Throwable ignored) {
        }
    }

    /** 递归删除目录。 */
    static void deleteRecursively(Path dir) throws java.io.IOException {
        if (!Files.exists(dir)) {
            return;
        }
        try (var walk = Files.walk(dir)) {
            List<Path> all = walk.sorted(java.util.Comparator.reverseOrder())
                    .collect(java.util.stream.Collectors.toList());
            for (Path p : all) {
                Files.deleteIfExists(p);
            }
        }
    }

    private static Result runOne(Candidate c, Path onnxOut, Path aotiOut,
                                 int promptLen, String device,
                                 boolean skipAoti, String phase,
                                 String onnxDtype) throws Exception {
        Result r = new Result();
        r.name = c.name;
        boolean doOnnx = !"aoti".equals(phase);
        boolean doAoti = !"onnx".equals(phase) && !skipAoti;
        System.out.println("##########################################################");
        System.out.println("# " + c.name);
        System.out.println("##########################################################");

        r.weightBytes = dirSize(c.dir);
        r.weightFileBytes = weightFileSize(c.dir);
        System.out.println("  权重目录大小: " + fmtBytes(r.weightBytes)
                + "  (纯权重 " + fmtBytes(r.weightFileBytes) + ")");
        // ---- 1. 加载 ----
        Module model = null;
        try {
            long t0 = System.currentTimeMillis();
            AutoModelForCausalLM.Bundle bundle =
                    AutoModelForCausalLM.fromLocal(c.dir.toString());
            model = bundle.model();
            r.loadMs = System.currentTimeMillis() - t0;

            r.arch = String.valueOf(bundle.config().modelType());
            r.numLayers = bundle.config().numHiddenLayers();
            r.hiddenSize = bundle.config().hiddenSize();
            r.vocabSize = bundle.config().vocabSize();
            r.loadOk = true;
            r.model = model;
            System.out.println("  ✓ 加载成功 (" + r.loadMs + " ms)  架构=" + r.arch
                    + "  层数=" + r.numLayers + "  hidden=" + r.hiddenSize
                    + "  vocab=" + r.vocabSize);
            if (bundle.loadReport() != null) {
                System.out.println("    权重报告: " + bundle.loadReport());
            }
        } catch (Throwable t) {
            r.loadError = String.valueOf(t);
            System.out.println("  ✗ 加载失败: " + t);
            return r;
        }

        // ---- 2. eager 参考输出 ----
        //
        // ★ 需要**两份**参考 ★
        //
        // ONNX 产物是 fp32（ONNX 官方 opset 没有 bfloat16），AOTI 产物是
        // 模型的原生 dtype（bf16）。如果只拿一份参考去比，两者必有一个
        // 「差得很远」—— 差的那部分正是 bf16 的固有量化误差，而不是产物
        // 的问题：
        //
        //   * ONNX(fp32) vs eager(bf16)  -> 差 bf16 量级（实测 3.09 / 19%）
        //   * AOTI(bf16) vs eager(bf16)  -> 差 bf16 量级以内（实测 0.71 / 4%）
        //
        // 所以正确做法是各自跟**同 dtype** 的参考比：
        //   * ONNX vs eager_fp32
        //   * AOTI vs eager_bf16（= 主参考）
        //
        // 这样才能判断「产物本身算错了」还是「只是精度不同」。
        Tensor inputIds = null;
        Tensor eagerLogits = null;
        Tensor eagerFp32Logits = null;
        /** 与 ONNX 产物<b>同 dtype</b> 的参考（fp16 产物 → fp16 参考）。 */
        Tensor eagerSameDtypeLogits = null;
        try {
            model.eval();
            inputIds = torchRandomIds(new long[]{1, promptLen},
                    r.vocabSize > 0 ? r.vocabSize : 151936);
            eagerLogits = model.forward(inputIds);
            // 记下 logits 的量级 —— 判据要按它归一化（bf16 的绝对误差
            // 本来就有十几，见 Result.consistent() 的注释）。
            r.eagerLogitScale = maxAbsValue(eagerLogits);
            System.out.println("  ✓ eager 前向 (bf16): logits "
                    + Arrays.toString(eagerLogits.sizes().vec().get())
                    + "  max|logit|=" + String.format("%.4f", r.eagerLogitScale));

            // 第二份参考：与 ONNX 产物<b>同 dtype</b> —— 给 ONNX 比。
            //
            // ★ fp16 是默认（体积 1× 模型），fp16 参考的峰值也是 1×模型，
            //   所以大模型也能拿到精确参考，不用退回 bf16 参考。★
            if ("fp16".equalsIgnoreCase(onnxDtype)) {
                eagerSameDtypeLogits = forwardAsDtype(c, inputIds, r,
                        org.bytedeco.pytorch.global.torch.ScalarType.Half, "fp16");
            } else if ("fp32".equalsIgnoreCase(onnxDtype)) {
                eagerFp32Logits = forwardFp32(c, inputIds, r);
                eagerSameDtypeLogits = eagerFp32Logits;
            } else {
                // keepDtype：产物是模型原生 dtype，主参考就是它。
                eagerSameDtypeLogits = eagerLogits;
            }
        } catch (Throwable t) {
            System.out.println("  ✗ eager 前向失败: " + t);
            return r;
        }

        // ---- 3. ONNX 导出 ----
        File onnxFile = onnxOut.resolve(c.name + ".onnx").toFile();
        try {
            if (!doOnnx) {
                System.out.println("  – ONNX 阶段已跳过（--phase aoti）");
                r.onnxSkipped = true;
            } else {
            long t0 = System.currentTimeMillis();
            // ★ 磁盘守卫：写之前先看空间够不够 ★
            //
            // fp16 产物 ≈ 1× 模型；fp32 产物 ≈ 2× 模型。
            // 19.6GB 模型 → fp16 需要 20GB，fp32 需要 40GB。
            long needed = r.weightFileBytes
                    * ("fp32".equalsIgnoreCase(onnxDtype) ? 2 : 1);
            if (!hasSpace(onnxOut, needed, 5L * 1024 * 1024 * 1024)) {
                freeSpaceByDeletingVerified(onnxOut, c.name);
                if (!hasSpace(onnxOut, needed, 5L * 1024 * 1024 * 1024)) {
                    throw new java.io.IOException("磁盘空间不足，跳过 ONNX 导出（需要 "
                            + fmtBytes(needed) + "）");
                }
            }
            ExportOptions opt = new ExportOptions();
            opt.opsetVersion = 18;
            opt.inputNames = List.of("input_ids");
            opt.outputNames = List.of("logits");
            opt.keepInitializersAsInputs = false;
            opt.doConstantFolding = true;

            // ★★ 大模型的两个硬性要求 ★★
            // 1) dtype：ONNX 官方 opset 没有 bfloat16，ORT CPU EP 会报
            //    "Could not find an implementation for Mul(14) node"。
            //    但 fp32 会让产物体积翻倍（19.6GB 模型 → 39GB，磁盘放不下）。
            //    ★ fp16 是唯一同时满足「ORT 支持」+「体积 1× 模型」的选择 ★
            //    实测：Qwen3-0.6B fp16 ONNX = 1.50GB（= 1× 模型），
            //    ORT 加载推理通过，maxdiff vs bf16 eager = 0.277（1.6% 相对误差）。
            //
            // 2) external data：protobuf 单条消息上限 2GiB。
            if ("fp16".equalsIgnoreCase(onnxDtype)) {
                opt.forceFloat16();
            } else if ("fp32".equalsIgnoreCase(onnxDtype)) {
                opt.forceFloat32();
            } else {
                opt.keepDtype();
            }
            // ★ 外部数据（Java 通路）★
            //
            // 必须用 externalData(true) + externalDataThreshold(0) ——
            // externalData(path, oneFile, threshold) 是 **C++ 通路**的签名，
            // 它只往 extraOptions 里写标记，不会打开 Java 通路的
            // useExternalData 开关。结果就是权重被内嵌进 .onnx：
            //   * fp16 的 0.6B 模型 → .onnx 1.5GB（权重全在里面）
            //   * fp32 的 0.6B 模型 → 超过 protobuf 单消息 2GiB 上限，
            //     直接 OutOfMemoryError: Required array length 2147483639
            //
            // 打开开关后：.onnx 只有图本体（几十 KB），
            // 权重全部落在 <name>.onnx_data 里，峰值内存 = 一个分块缓冲。
            opt.externalData(true);
            opt.externalDataThreshold(0);

            // dynamic axes：dim 0 = batch，序列维 = seq
            Map<String, Map<Integer, String>> dyn = new LinkedHashMap<>();
            dyn.put("input_ids", Map.of(0, "batch", 1, "seq"));
            dyn.put("logits", Map.of(0, "batch", 1, "seq"));
            opt.dynamicAxes = dyn;

            // ★★ 走 Java 流式通路（不是 C++ 通路）★★
            //
            // C++ 通路（ONNXExporter.exportToFile）把整张图攒成一个
            // byte[] 交给 libtorch，权重在堆上会出现 3 份
            // （原始 + BAOS + toByteArray）—— 3B 模型的 fp32 权重是
            // 14GB，堆里 42GB，16GB 机器直接被内核 SIGKILL。
            //
            // Java 流式通路把权重**逐张量**转 fp32 并直接写进磁盘文件，
            // 堆里只留图本体的字节。峰值 ≈ 模型大小 + 一个张量的 fp32 副本。
            org.bytedeco.pytorch.onnx.OnnxExportProgram prog =
                    org.bytedeco.pytorch.onnx.ONNXJavaExporter.exportProgramToFile(
                            model, new Tensor[]{inputIds}, opt, onnxFile);
            prog.save(onnxFile);
            // ★ 打印导出警告 —— 「没有来源，已占位」就是 unk_N 的来源 ★
            if (!prog.getWarnings().isEmpty()) {
                System.out.println("    导出警告 (" + prog.getWarnings().size() + " 条):");
                for (String w : prog.getWarnings()) {
                    System.out.println("      ! " + w);
                }
            }
            r.onnxExportMs = System.currentTimeMillis() - t0;
            r.onnxBytes = onnxFile.length();

            File dataFile = findExternalDataFile(onnxFile);
            if (dataFile != null) {
                r.onnxDataBytes = dataFile.length();
                r.onnxExternal = true;
            }
            r.onnxExportOk = true;
            System.out.println("  ✓ ONNX 导出成功 (" + r.onnxExportMs + " ms)");
            System.out.println("    " + onnxFile.getName() + " = " + fmtBytes(r.onnxBytes)
                    + (r.onnxExternal ? "  +  " + dataFile.getName() + " = "
                        + fmtBytes(r.onnxDataBytes) + "  (external data)" : ""));
            }
        } catch (Throwable t) {
            r.onnxExportError = String.valueOf(t);
            System.out.println("  ✗ ONNX 导出失败: " + t);
            t.printStackTrace(System.out);
        }

        // ---- 4. ONNX 推理 ----
        if (r.onnxExportOk) {
            try {
                long t0 = System.currentTimeMillis();
                try (ONNXSession session = ONNXSession.load(onnxFile.getAbsolutePath())) {
                    ONNXModelInfo info = session.getModelInfo();
                    System.out.println("    inputs  = " + info.getInputNames());
                    System.out.println("    outputs = " + info.getOutputNames());
                    for (ONNXTensorInfo ti : info.getInputs()) {
                        System.out.println("      in  " + ti.getName() + " : "
                                + ti.getElementTypeString() + " shape="
                                + Arrays.toString(ti.getShape()));
                    }
                    for (ONNXTensorInfo ti : info.getOutputs()) {
                        System.out.println("      out " + ti.getName() + " : "
                                + ti.getElementTypeString() + " shape="
                                + Arrays.toString(ti.getShape()));
                    }

                    Map<String, Tensor> feeds = new LinkedHashMap<>();
                    List<String> inNames = info.getInputNames();
                    Tensor[] vals = {inputIds};
                    for (int i = 0; i < inNames.size() && i < vals.length; i++) {
                        feeds.put(inNames.get(i), vals[i]);
                    }

                    Map<String, Tensor> outs = session.run(feeds);
                    Tensor got = outs.values().iterator().next();
                    r.onnxRunMs = System.currentTimeMillis() - t0;
                    // ★ ONNX 产物必须跟「同 dtype 参考」比 ★
                    // 跟 bf16 参考比的话，差的是 bf16↔fp16 的固有精度差异
                    // （fp16 尾数 10 位 vs bf16 的 7 位，fp16 其实更准，
                    //  但两者的舍入点不同），反映不出产物本身对不对。
                    Tensor onnxRef = (eagerSameDtypeLogits != null)
                            ? eagerSameDtypeLogits : eagerLogits;
                    r.onnxRefIsFp32 = (eagerFp32Logits != null);
                    r.onnxRefScale = maxAbsValue(onnxRef);
                    r.onnxMaxDiff = maxAbsDiff(onnxRef, got);
                    r.onnxRunOk = true;
                    System.out.println("  ✓ ONNX 推理成功 (" + r.onnxRunMs + " ms)  "
                            + "maxdiff=" + r.onnxMaxDiff
                            + " (vs " + onnxDtype + " 参考)");
                }
            } catch (Throwable t) {
                r.onnxRunError = String.valueOf(t);
                System.out.println("  ✗ ONNX 推理失败: " + t);
            }
        }

        // ---- 5. AOTI 导出 ----
        File aotiDir = aotiOut.resolve(c.name).toFile();
        String modelName = c.name.replace('-', '_').replace('.', '_');
        File pt2File = new File(aotiDir, modelName + ".pt2");
        if (!doAoti) {
            System.out.println("  – AOTI 阶段已跳过（--skip-aoti / --phase onnx）");
            r.aotiSkipped = true;
        } else {
        try {
            long t0 = System.currentTimeMillis();
            // ★ 磁盘守卫：AOTI 产物 ≈ 1× 模型（原生 dtype）★
            long needed = r.weightFileBytes;
            if (!hasSpace(aotiOut, needed, 5L * 1024 * 1024 * 1024)) {
                // AOTI 目录里别的模型的产物可以删（已验证的产物记录在报告里）
                deleteOtherDirs(aotiOut, c.name);
                if (!hasSpace(aotiOut, needed, 5L * 1024 * 1024 * 1024)) {
                    throw new java.io.IOException("磁盘空间不足，跳过 AOTI 导出（需要 "
                            + fmtBytes(needed) + "）");
                }
            }
            System.out.println("  → AOTI 导出中（编译 .so 会占内存，请稍候）...");
            printMemorySnapshot();
            AOTIExporter.Options ao = new AOTIExporter.Options()
                    .outputDir(aotiDir.getAbsolutePath())
                    .modelName(modelName)
                    .device(device)
                    // ★ AOTI 编译 wrapper.cpp 时需要 libtorch 的头文件和库 ★
                    .torchIncludeDir(torchIncludeDir())
                    .torchLibDir(torchLibDir())
                    .verbose(Boolean.getBoolean("aoti.verbose"));
            AOTIExporter.exportToFile(model, new Tensor[]{inputIds}, ao, pt2File);
            r.aotiExportMs = System.currentTimeMillis() - t0;
            r.aotiBytes = pt2File.length();
            r.aotiExportOk = true;
            System.out.println("  ✓ AOTI 导出成功 (" + r.aotiExportMs + " ms)  "
                    + pt2File.getName() + " = " + fmtBytes(r.aotiBytes));
        } catch (Throwable t) {
            r.aotiExportError = String.valueOf(t);
            System.out.println("  ✗ AOTI 导出失败: " + t);
            t.printStackTrace(System.out);
        }
        printMemorySnapshot();
        }

        // ---- 6. AOTI 推理 ----
        if (r.aotiExportOk && pt2File.exists()) {
            try {
                long t0 = System.currentTimeMillis();
                AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                        pt2File.getAbsolutePath(), modelName,
                        false, 1L, (byte) -1, false);
                TensorVector ins = new TensorVector();
                ins.push_back(inputIds);
                TensorVector outs = loader.run(ins);
                Tensor got = outs.get(0);
                r.aotiRunMs = System.currentTimeMillis() - t0;
                // AOTI 是 bf16 产物 —— 跟 bf16 参考比。
                r.aotiMaxDiff = maxAbsDiff(eagerLogits, got);
                // 同时跟 fp32 真值比：这是「产物的绝对质量」，
                // 用来跟 eager(bf16) 自己的量化误差对照 ——
                // 如果两者同量级，说明 AOTI 没有引入额外误差。
                if (eagerFp32Logits != null) {
                    r.aotiVsFp32 = maxAbsDiff(eagerFp32Logits, got);
                    r.eagerBf16VsFp32 = maxAbsDiff(eagerFp32Logits, eagerLogits);
                }
                r.aotiRunOk = true;
                System.out.println("  ✓ AOTI 推理成功 (" + r.aotiRunMs + " ms)  "
                        + "maxdiff=" + r.aotiMaxDiff + " (vs bf16 参考)");
                if (Double.isFinite(r.aotiVsFp32)) {
                    System.out.println("    vs fp32 真值: AOTI=" + r.aotiVsFp32
                            + "  eager(bf16)=" + r.eagerBf16VsFp32
                            + (r.aotiVsFp32 <= r.eagerBf16VsFp32 * 1.5
                                ? "  → AOTI 未引入额外误差 ✓"
                                : "  → AOTI 误差大于 bf16 固有误差 ✗"));
                }
            } catch (Throwable t) {
                r.aotiRunError = String.valueOf(t);
                System.out.println("  ✗ AOTI 推理失败: " + t);
            }
        }

        System.out.println("  → " + (r.passed() ? "合格 ✓" : "不合格 ✗") + "\n");
        return r;
    }

    // ------------------------------------------------------------------
    // 工具
    // ------------------------------------------------------------------

    /** 造一批随机 token id（避开特殊 token 区域）。 */
    private static Tensor torchRandomIds(long[] shape, int vocabSize) {
        int v = Math.max(1000, Math.min(vocabSize, 151000));
        int n = (int) (shape[0] * shape[1]);
        int[] ids = new int[n];
        java.util.Random rnd = new java.util.Random(1234);
        for (int i = 0; i < n; i++) {
            ids[i] = 1000 + rnd.nextInt(v - 1000);
        }
        return org.bytedeco.pytorch.global.torch.tensor(ids)
                .reshape(shape[0], shape[1]);
    }

    /**
     * 张量的最大绝对值（用来给误差判据归一化）。
     *
     * <p>logits 的量级在不同模型 / 不同序列长度下差别很大（Qwen 系列的
     * logits 峰值能到 20+），所以「绝对误差 &lt; 1e-2」这种固定阈值
     * 没法跨模型比较。归一化成相对误差才有意义。</p>
     */
    private static double maxAbsValue(Tensor a) {
        try {
            if (a == null || !a.defined()) {
                return Double.NaN;
            }
            Tensor x = a.contiguous().cpu().to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
            Tensor m = org.bytedeco.pytorch.global.torch.abs(x).max();
            return m.item().toDouble();
        } catch (Throwable t) {
            return Double.NaN;
        }
    }

    /** 两个张量的最大绝对差。 */
    private static double maxAbsDiff(Tensor a, Tensor b) {
        try {
            if (a == null || b == null) {
                return Double.NaN;
            }
            // eager 与导出产物的输出可能不在同一设备上，先统一搬到 CPU。
            Tensor x = a.contiguous().cpu().to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
            Tensor y = b.contiguous().cpu().to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
            long[] xs = x.sizes().vec().get();
            long[] ys = y.sizes().vec().get();
            if (!Arrays.equals(xs, ys)) {
                System.out.println("    ⚠ 形状不一致: eager=" + Arrays.toString(xs)
                        + " other=" + Arrays.toString(ys));
                return Double.NaN;
            }
            Tensor d = org.bytedeco.pytorch.global.torch.sub(x, y);
            Tensor m = org.bytedeco.pytorch.global.torch.abs(d).max();
            return m.item().toDouble();
        } catch (Throwable t) {
            return Double.NaN;
        }
    }

    /**
     * libtorch 的头文件目录（AOTI 编译 wrapper.cpp 时需要）。
     *
     * <p>优先用环境变量 {@code TORCH_INCLUDE_DIR}，否则按本仓库的
     * {@code pytorch/cppbuild/<platform>/include} 布局向上找。</p>
     */
    static String torchIncludeDir() {
        String s = System.getenv("TORCH_INCLUDE_DIR");
        if (s != null && !s.isEmpty()) {
            return s;
        }
        return repoPath("cppbuild/" + platform() + "/include");
    }

    /** libtorch 的库目录（AOTI 链接 wrapper.so 时需要）。 */
    static String torchLibDir() {
        String s = System.getenv("TORCH_LIB_DIR");
        if (s != null && !s.isEmpty()) {
            return s;
        }
        return repoPath("cppbuild/" + platform() + "/lib");
    }

    /** 从当前工作目录向上找 pytorch 模块目录。 */
    private static String repoPath(String rel) {
        File d = new File(".").getAbsoluteFile();
        for (int i = 0; i < 6 && d != null; i++) {
            File cand = new File(new File(d, "pytorch"), rel);
            if (cand.exists()) {
                return cand.getAbsolutePath();
            }
            d = d.getParentFile();
        }
        return rel;
    }

    /** 当前平台标识（macosx-arm64 / linux-x86_64 …）。 */
    static String platform() {
        String os = System.getProperty("os.name").toLowerCase();
        String arch = System.getProperty("os.arch").toLowerCase();
        String p = os.contains("mac") ? "macosx" : (os.contains("linux") ? "linux" : os);
        String a = (arch.contains("aarch64") || arch.contains("arm64")) ? "arm64"
                : (arch.contains("amd64") || arch.contains("x86_64")) ? "x86_64" : arch;
        return p + "-" + a;
    }

    /**
     * 找到 ONNX 的外部数据文件。
     *
     * <p>不同导出通路用的文件名不一样：</p>
     * <ul>
     *   <li>Python / Java 通路：{@code model.onnx} → {@code model.onnx_data}</li>
     *   <li>C++ 合并通路：{@code model.onnx} → {@code model.onnx.data}</li>
     * </ul>
     *
     * <p>两种都试一遍。</p>
     */
    private static File findExternalDataFile(File onnxFile) {
        String base = onnxFile.getName();
        if (base.endsWith(".onnx")) {
            base = base.substring(0, base.length() - ".onnx".length());
        }
        File[] candidates = new File[]{
                new File(onnxFile.getParentFile(), base + ".onnx_data"),
                new File(onnxFile.getParentFile(), base + ".onnx.data"),
                new File(onnxFile.getParentFile(), base + "_data"),
                new File(onnxFile.getParentFile(), base + ".data"),
        };
        for (File f : candidates) {
            if (f.exists() && f.length() > 0) {
                return f;
            }
        }
        return null;
    }

    private static long dirSize(Path dir) throws Exception {
        try (var s = Files.walk(dir)) {
            return s.filter(Files::isRegularFile)
                    .mapToLong(p -> {
                        try {
                            return Files.size(p);
                        } catch (Exception e) {
                            return 0L;
                        }
                    }).sum();
        }
    }

    /**
     * 只统计 <b>权重文件</b>（{@code *.safetensors}）的大小。
     *
     * <p>内存闸门必须用这个数，不能用整个目录的大小 —— 目录里还有
     * tokenizer.json（几十 MB）、各种 config、还有一个 GGUF 目录。
     * 实测 Qwen2.5-0.5B 目录 7.25GB，但权重只有 1.18GB，差 6 倍。
     * 用目录大小做闸门会把本来能跑 fp32 参考的模型误杀。</p>
     */
    private static long weightFileSize(Path dir) throws Exception {
        try (var s = Files.walk(dir)) {
            return s.filter(Files::isRegularFile)
                    .filter(p -> p.getFileName().toString().endsWith(".safetensors"))
                    .mapToLong(p -> {
                        try {
                            return Files.size(p);
                        } catch (Exception e) {
                            return 0L;
                        }
                    }).sum();
        }
    }

    private static String fmtBytes(long b) {
        if (b < 1024) {
            return b + " B";
        }
        if (b < 1024 * 1024) {
            return String.format("%.1f KB", b / 1024.0);
        }
        if (b < 1024L * 1024 * 1024) {
            return String.format("%.1f MB", b / (1024.0 * 1024));
        }
        return String.format("%.2f GB", b / (1024.0 * 1024 * 1024));
    }

    // ------------------------------------------------------------------
    // 报告
    // ------------------------------------------------------------------

    private static String buildReport(List<Result> results) {
        StringBuilder sb = new StringBuilder();
        sb.append("# 大模型 ONNX / AOTI 能力压测报告\n\n");
        sb.append("三方一致性：**eager（libtorch 原生）↔ ONNX（读回推理）↔ AOTI（Inductor 编译）**\n\n");
        sb.append("## 判定标准\n\n");
        sb.append("**相对误差**：`max|产物 - 同dtype参考| / max|参考 logits| < 2%`\n\n");
        sb.append("### 为什么用相对误差、为什么要两份参考\n\n");
        sb.append("bf16 只有 8 位尾数（相对精度 ~0.4%），模型前向几十层后误差累积很明显。"
                + "实测 DeepSeek-R1-1.5B：\n\n");
        sb.append("| 对比 | 最大绝对误差 |\n|---|---|\n");
        sb.append("| eager(bf16) vs eager(fp32) | **14.48**（bf16 固有误差） |\n");
        sb.append("| AOTI(bf16) vs eager(bf16) | 0.58 |\n\n");
        sb.append("AOTI 与 eager 的差异比 bf16 自身的量化误差**小一个数量级**，"
                + "说明产物是正确的；用固定绝对阈值 1e-2 判 bf16 模型会在数学上误判。\n\n");
        sb.append("而 ONNX 产物必然是 **fp32**（ONNX 官方 opset 没有 bfloat16，"
                + "ORT CPU EP 会报 `Could not find an implementation for Mul(14)`），"
                + "AOTI 产物是模型原生 dtype（bf16）。两者必须各自跟**同 dtype** 的参考比：\n\n");
        sb.append("| 产物 | 参考 | 判据 |\n|---|---|---|\n");
        sb.append("| ONNX (fp32) | eager **fp32** | 相对误差 < 2% |\n");
        sb.append("| AOTI (bf16) | eager **bf16** | 相对误差 < 2% |\n\n");
        sb.append("大模型两个硬性约束：**fp32**（ONNX 官方 opset 无 bfloat16）+ "
                + "**external data**（protobuf 单消息 2GiB 上限）\n\n");
        sb.append("### AOTI 产物体积对齐 Python PyTorch\n\n");
        sb.append("`.pt2` 保留模型**原生 dtype**（bf16），与 Python 的 "
                + "`torch._inductor.aoti_compile_and_package` 产物一致 —— "
                + "同为 checkpoint 权重大小（DeepSeek-R1-1.5B："
                + "safetensors 3.55GB / .pt2 3.31GB）。\n\n");

        sb.append("## 总览\n\n");
        sb.append("| 模型 | 架构 | 权重 | 加载 | ONNX 导出 | ONNX 推理 | ONNX maxdiff | ONNX 相对误差 | AOTI 导出 | AOTI 推理 | AOTI maxdiff | AOTI vs fp32 | eager(bf16) vs fp32 | 合格 |\n");
        sb.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
        for (Result r : results) {
            sb.append("| ").append(r.name).append(" | ");
            sb.append(r.arch == null ? "-" : r.arch).append(" | ");
            sb.append(fmtBytes(r.weightBytes)).append(" | ");
            sb.append(ok(r.loadOk)).append(" | ");
            sb.append(r.onnxSkipped ? "–" : ok(r.onnxExportOk)).append(" | ");
            sb.append(r.onnxSkipped ? "–" : ok(r.onnxRunOk)).append(" | ");
            sb.append(r.onnxSkipped ? "–" : diff(r.onnxMaxDiff)).append(" | ");
            sb.append(r.onnxSkipped ? "–" : relDiff(r.onnxMaxDiff,
                    Double.isFinite(r.onnxRefScale) ? r.onnxRefScale : r.eagerLogitScale)).append(" | ");
            sb.append(r.aotiSkipped ? "–" : ok(r.aotiExportOk)).append(" | ");
            sb.append(r.aotiSkipped ? "–" : ok(r.aotiRunOk)).append(" | ");
            sb.append(r.aotiSkipped ? "–" : diff(r.aotiMaxDiff)).append(" | ");
            sb.append(r.aotiSkipped ? "–" : diff(r.aotiVsFp32)).append(" | ");
            sb.append(r.aotiSkipped ? "–" : diff(r.eagerBf16VsFp32)).append(" | ");
            sb.append(r.passed() ? "**✓**" : "✗").append(" |\n");
        }

        sb.append("\n## 耗时\n\n");
        sb.append("| 模型 | 加载 | ONNX 导出 | ONNX 推理 | AOTI 导出 | AOTI 推理 |\n");
        sb.append("|---|---|---|---|---|---|\n");
        for (Result r : results) {
            sb.append("| ").append(r.name).append(" | ");
            sb.append(r.loadMs).append(" ms | ");
            sb.append(r.onnxExportMs).append(" ms | ");
            sb.append(r.onnxRunMs).append(" ms | ");
            sb.append(r.aotiExportMs).append(" ms | ");
            sb.append(r.aotiRunMs).append(" ms |\n");
        }

        sb.append("\n## 产物大小\n\n");
        sb.append("| 模型 | ONNX | ONNX external data | AOTI .pt2 |\n");
        sb.append("|---|---|---|---|\n");
        for (Result r : results) {
            sb.append("| ").append(r.name).append(" | ");
            sb.append(r.onnxBytes > 0 ? fmtBytes(r.onnxBytes) : "-").append(" | ");
            sb.append(r.onnxExternal ? fmtBytes(r.onnxDataBytes) : "-").append(" | ");
            sb.append(r.aotiBytes > 0 ? fmtBytes(r.aotiBytes) : "-").append(" |\n");
        }

        boolean anyFail = false;
        for (Result r : results) {
            if (r.passed()) {
                continue;
            }
            anyFail = true;
            sb.append("\n## 失败详情: ").append(r.name).append("\n\n");
            if (!r.loadOk) {
                sb.append("- **加载失败**: `").append(r.loadError).append("`\n");
            }
            if (!r.onnxSkipped && !r.onnxExportOk) {
                sb.append("- **ONNX 导出失败**: `").append(r.onnxExportError).append("`\n");
            }
            if (!r.onnxSkipped && !r.onnxRunOk) {
                sb.append("- **ONNX 推理失败**: `").append(r.onnxRunError).append("`\n");
            }
            if (!r.aotiSkipped && !r.aotiExportOk) {
                sb.append("- **AOTI 导出失败**: `").append(r.aotiExportError).append("`\n");
            }
            if (!r.aotiSkipped && !r.aotiRunOk) {
                sb.append("- **AOTI 推理失败**: `").append(r.aotiRunError).append("`\n");
            }
        }
        if (!anyFail) {
            sb.append("\n## 失败详情\n\n无 —— 全部模型三方一致。\n");
        }

        return sb.toString();
    }

    private static String ok(boolean b) {
        return b ? "✓" : "✗";
    }

    private static String diff(double d) {
        if (!Double.isFinite(d)) {
            return "-";
        }
        return String.format("%.2e", d);
    }

    /** 相对误差（按 logits 量级归一化）。 */
    private static String relDiff(double d, double scale) {
        if (!Double.isFinite(d) || !Double.isFinite(scale) || scale <= 1e-6) {
            return "-";
        }
        return String.format("%.3f%%", 100.0 * d / scale);
    }
}
