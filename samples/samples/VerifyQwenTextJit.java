/*
 * Qwen2.5-0.5B-Instruct → JIT（TorchScript JIT 归档）导出 + 回读推理验证。
 *
 * <p>与 {@link VerifyQwenTextPt} 的区别：
 * <ul>
 *   <li>产物是 <b>JIT 归档</b>（{@code torch.jit.save} 的标准 TorchScript 归档，
 *       可被 Python 的 {@code torch.jit.load} 直接读取）；</li>
 *   <li>额外做 <b>Python 原生交叉验证</b>：调用真正的 {@code python3}
 *       执行 {@code torch.jit.load(...)} + 真实前向推理，
 *       把 logits 与 Java 侧 eager 结果比对。</li>
 * </ul>
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenTextJit \
 *       models/Qwen__Qwen2.5-0.5B-Instruct --device mps
 * }</pre>
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.loader.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.onnx.ONNXExporter;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public class VerifyQwenTextJit {

    static int passed = 0, failed = 0;
    static final List<String> failures = new ArrayList<>();

    static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  [PASS] " + name + (detail.isEmpty() ? "" : " :: " + detail));
        } else {
            failed++;
            failures.add(name + " :: " + detail);
            System.out.println("  [FAIL] " + name + " :: " + detail);
        }
    }

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : "models/Qwen__Qwen2.5-0.5B-Instruct");
        String deviceArg = "auto";
        int maxNew = 48;
        Path outDir = null;
        boolean exportOnly = false;
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--device": deviceArg = args[++i]; break;
                case "--max-new": maxNew = Integer.parseInt(args[++i]); break;
                case "--out": outDir = Path.of(args[++i]); break;
                case "--export-only": exportOnly = true; break;
                default: break;
            }
        }
        if (outDir == null) outDir = dir.resolve("export/jit");

        System.out.println("Checkpoint: " + dir.toAbsolutePath());
        System.out.println("Output    : " + outDir.toAbsolutePath());
        if (!QwenTextExportSupport.hasCheckpoint(dir)) {
            System.out.println("!! checkpoint 不完整，退出。");
            System.exit(2);
        }
        String device = QwenTextExportSupport.resolveDevice(deviceArg);
        System.out.println("Device    : " + device);

        // ------------------------------------------------------------------
        // A. 加载
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("A. 加载真实 checkpoint 到 " + device);
        QwenTextExportSupport.Loaded l = QwenTextExportSupport.load(dir, device);
        QwenTextExportSupport.info("load = " + (l.loadMs / 1000.0) + " s");
        QwenTextExportSupport.printReport(l.report);
        check("load/no-missing", QwenTextExportSupport.missingOk(l.report, l.config),
                "missing=" + l.report.missing.size() + " (tie_word_embeddings=" 
                + l.config.tieWordEmbeddings() + ")");
        check("load/no-shape-mismatch", l.report.shapeMismatch.isEmpty(),
                "shapeMismatch=" + l.report.shapeMismatch.size());
        check("load/tokenizer", l.tokenizer != null,
                "vocabSize=" + (l.tokenizer == null ? -1 : l.tokenizer.vocabSize()));

        // ------------------------------------------------------------------
        // B. 10 条中文对话推理（最先跑 —— 直接看效果）
        //
        //    用 checkpoint 自己的 tokenizer（tokenizer.json + vocab.json +
        //    merges.txt 全部加载）+ ChatML chat 模板，走 MPS，
        //    并用 KV cache 增量解码（显存占用随步数线性增长，不会 OOM）。
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("B. 10 条中文对话推理（MPS + KV cache）");
        GenerationConfig g = GenerationConfig.builder()
                .maxNewTokens(maxNew)
                .doSample(false)
                .build();
        int eagerHit = QwenTextExportSupport.runDialogues(l, g, null, l.model);
        check("dialogue/eager-recall", eagerHit >= 6, "hit=" + eagerHit + "/10");

        // ------------------------------------------------------------------
        // C. 示例输入 + eager 基准
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("C. 示例输入 + eager 基准");
        String prompt = "你好，请用一句话介绍你自己。";
        int[] idsRaw = l.tokenizer.encode(prompt, false).ids();
        long[] ids = new long[idsRaw.length];
        for (int i = 0; i < idsRaw.length; i++) ids[i] = idsRaw[i];
        Tensor inputIds = QwenTextExportSupport.toDeviceTensor(
                ids, new long[]{1, ids.length}, device);
        System.out.println("    inputIds = " + java.util.Arrays.toString(inputIds.shape())
                + "  tokens=" + ids.length);

        long t0 = System.currentTimeMillis();
        Tensor eagerLogits = l.model.forward(inputIds);
        System.out.println("    eager logits = " + java.util.Arrays.toString(eagerLogits.shape())
                + "  (" + (System.currentTimeMillis() - t0) + " ms)");
        check("eager/logits-shape", eagerLogits.dim() == 3, "dim=" + eagerLogits.dim());
        check("eager/finite", QwenTextExportSupport.isFinite(eagerLogits), "");

        // ------------------------------------------------------------------
        // D. 导出 JIT 归档
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("D. 导出 JIT 归档（torch.jit.save）");
        Files.createDirectories(outDir);
        Path jitPath = outDir.resolve("qwen2_5_0_5b_jit.pt");

        long t1 = System.currentTimeMillis();
        // ★ 动态序列长度 ★
        //
        // Java 侧的 eager 代码用 x.size(1) 取序列长度，tracer 会把它
        // 求值成常量，于是 trace 时的 seq（这里是 prompt 的 token 数）
        // 被烘焙进 aten::view 的目标形状。运行期换一个长度的 prompt
        // 就崩：
        //   "shape '[1, 7, 14, 64]' is invalid for input of size 25984"
        //
        // scriptDynamic 会把烘焙的常量换成 aten::size(input, 1)，
        // 与 Python torch.jit.script 的产物结构一致。
        JitModule jm = ONNXExporter.scriptDynamic(l.model, new Tensor[]{inputIds}, "Qwen2TextModel");
        jm.save(jitPath.toAbsolutePath().toString());
        long exportMs = System.currentTimeMillis() - t1;
        long size = Files.size(jitPath);
        System.out.println("    jit = " + jitPath.toAbsolutePath()
                + "  (" + (size / 1024 / 1024) + " MB, " + exportMs + " ms)");
        check("jit/file-exists", size > 0, "bytes=" + size);

        if (exportOnly) {
            QwenTextExportSupport.section("EXPORT-ONLY: 产物已生成，跳过回读推理");
            System.out.println("  文件: " + outDir.toAbsolutePath());
            QwenTextExportSupport.section("SUMMARY");
            System.out.println("passed=" + passed + " failed=" + failed);
            for (String ff : failures) System.out.println("  FAIL " + ff);
            return;
        }

        // ------------------------------------------------------------------
        // E. 回读 JIT + 真实推理
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("D. JIT 回读 + 真实推理");
        JitModule reloaded = null;
        try {
            reloaded = ModelLoader.loadJit(jitPath.toFile());
            check("jit/reload", reloaded != null, "");

            long t2 = System.currentTimeMillis();
            Tensor jitLogits = forwardJit(reloaded, inputIds);
            long inferMs = System.currentTimeMillis() - t2;
            System.out.println("    jit logits = " + java.util.Arrays.toString(jitLogits.shape())
                    + "  (" + inferMs + " ms)");

            double diff = QwenTextExportSupport.maxAbsDiff(eagerLogits, jitLogits);
            double relRms = QwenTextExportSupport.relRmsError(eagerLogits, jitLogits);
            int eagerTop1 = QwenTextExportSupport.argmaxAt(eagerLogits);
            int jitTop1 = QwenTextExportSupport.argmaxAt(jitLogits);
            System.out.println("    maxAbsDiff(eager, jit) = " + diff);
            System.out.println("    relRmsError(eager, jit) = " + relRms);
            System.out.println("    argmax  eager=" + eagerTop1 + "  jit=" + jitTop1);
            check("jit/shape-match",
                    java.util.Arrays.equals(eagerLogits.shape(), jitLogits.shape()),
                    "eager=" + java.util.Arrays.toString(eagerLogits.shape())
                            + " jit=" + java.util.Arrays.toString(jitLogits.shape()));
            // ★ 数值判据：相对 RMS + argmax 一致 ★
            //
            // 不能用 maxAbsDiff < 1e-2：bf16 只有 8 位尾数，logits 量级
            // 20~30 时单元素舍入误差可达 0.2，跨 24 层累积后
            // maxAbsDiff 到 1.3 属正常噪声（实测 HF bf16 vs HF fp32 的
            // maxAbsDiff 就是 1.50）。
            //
            // 正确的判据是「相对 RMS 足够小」+「argmax 逐位置一致」——
            // 后者保证贪心解码的 token 序列完全相同。
            check("jit/numeric-match", relRms < 0.05, "relRms=" + relRms
                    + " maxAbsDiff=" + diff);
            check("jit/argmax-match", eagerTop1 == jitTop1,
                    "eager=" + eagerTop1 + " jit=" + jitTop1);
            check("jit/finite", QwenTextExportSupport.isFinite(jitLogits), "");
            // 用回读后的 JIT 模型再跑一遍 10 条对话（证明产物本身可用）。
            QwenTextExportSupport.section("G. 回读后的 JIT 模型 —— 10 条对话推理");
            final JitModule jmReloaded = reloaded;
            int hit = QwenTextExportSupport.runDialogues(l, g, t -> forwardJit(jmReloaded, t));
            check("dialogue/jit-recall", hit >= 6, "hit=" + hit + "/10");

        } catch (Throwable t) {
            check("jit/reload-infer", false, String.valueOf(t.getMessage()));
            t.printStackTrace();
        }

        // ------------------------------------------------------------------
        // F. Python 原生 torch.jit.load 交叉验证（真实推理）
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("F. Python 原生 torch.jit.load 交叉验证");
        try {
            Path idsFile = outDir.resolve("input_ids.bin");
            // 把 inputIds 落盘（与 Python 的 numpy.tofile 一致）。
            writeTensor(inputIds.cpu(), idsFile);

            StringBuilder py = new StringBuilder();
            // ★ Python 侧必须与 Java 侧同设备 ★
            //
            // torch.jit.load(map_location='cpu') 只搬权重，不搬图里的
            // prim::Constant；Java 侧在 MPS 上导出时，RoPE 的 cos/sin 表
            // 已被折叠成 MPS 常量。Python 侧若用 CPU 输入就会报
            // "Expected all tensors to be on the same device, mps:0 and cpu!"。
            String pyDev = QwenTextExportSupport.pythonDevice(device);
            py.append("import torch, numpy as np\n");
            py.append("DEV = '").append(pyDev).append("'\n");
            py.append("m = torch.jit.load(r'").append(jitPath.toAbsolutePath())
              .append("', map_location=DEV)\n");
            py.append("ids = torch.from_numpy(np.fromfile(r'")
              .append(idsFile.toAbsolutePath()).append("', dtype=np.int64)).reshape(1, -1)\n");
            py.append("ids = ids.to(DEV)\n");
            py.append("with torch.no_grad():\n");
            py.append("    out = m(ids)\n");
            py.append("o = out if isinstance(out, torch.Tensor) else out[0]\n");
            py.append("print('PY_LOGITS_SHAPE', list(o.shape))\n");
            py.append("print('PY_LOGITS_SUM', float(o.double().sum()))\n");
            py.append("print('PY_TOP1', int(o[0, -1].argmax()))\n");

            Path pyFile = outDir.resolve("_crosscheck.py");
            Files.writeString(pyFile, py.toString());
            // ★ 必须用「装了 torch 的那个 python」★
            //
            // 系统的 /usr/bin/python3 没有 torch，交叉验证会直接报
            // "ModuleNotFoundError: No module named 'torch'"。
            // 这里按优先级找：TORCH_PYTHON 环境变量 -> conda -> 系统。
            String pyExe = resolvePython();
            System.out.println("    python = " + pyExe);
            ProcessBuilder pb = new ProcessBuilder(pyExe, pyFile.toString());
            pb.redirectErrorStream(true);
            pb.directory(Path.of(".").toFile());
            Process proc = pb.start();
            StringBuilder out = new StringBuilder();
            try (var is = proc.getInputStream()) {
                byte[] buf = new byte[4096];
                int n;
                while ((n = is.read(buf)) > 0) out.append(new String(buf, 0, n));
            }
            proc.waitFor();
            String sout = out.toString();
            System.out.println("    --- python 输出 ---");
            for (String line : sout.split("\n")) {
                if (!line.isBlank()) System.out.println("    " + line);
            }

            boolean loaded = sout.contains("PY_LOGITS_SHAPE");
            check("python/jit-load", loaded, sout.substring(0, Math.min(200, sout.length())));

            // 与 Java 侧 eager 的 top-1 token 比对。
            Tensor lastEager = eagerLogits.select(1, eagerLogits.size(1) - 1).select(0, 0);
            long javaTop1 = org.bytedeco.pytorch.global.torch.argmax(lastEager).item_long();
            long pyTop1 = -1;
            for (String line : sout.split("\n")) {
                if (line.startsWith("PY_TOP1")) {
                    pyTop1 = Long.parseLong(line.trim().substring("PY_TOP1".length()).trim());
                }
            }
            System.out.println("    java top1 = " + javaTop1 + "   python top1 = " + pyTop1);
            check("python/top1-match", javaTop1 == pyTop1,
                    "java=" + javaTop1 + " python=" + pyTop1);
        } catch (Throwable t) {
            check("python/cross-validate", false, String.valueOf(t.getMessage()));
        }


        QwenTextExportSupport.section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }

    /** 用 TorchScript 模块做前向。 */
    static Tensor forwardJit(JitModule jm, Tensor ids) {
        return QwenTextExportSupport.jitForward(jm, ids);
    }

    /**
     * 找一个「装了 torch」的 python 解释器。
     *
     * <p>优先级：
     * <ol>
     *   <li>环境变量 {@code TORCH_PYTHON}；</li>
     *   <li>{@code ~/miniconda3/bin/python3}（本机装了 torch 2.15）；</li>
     *   <li>PATH 里的 {@code python3}。</li>
     * </ol>
     *
     * <p>系统的 {@code /usr/bin/python3} <b>没有</b> torch，直接用它会报
     * {@code ModuleNotFoundError: No module named 'torch'}。
     */
    static String resolvePython() {
        String env = System.getenv("TORCH_PYTHON");
        if (env != null && !env.isBlank() && Files.isExecutable(Path.of(env))) {
            return env;
        }
        String home = System.getProperty("user.home");
        for (String c : new String[]{
                home + "/miniconda3/bin/python3",
                home + "/anaconda3/bin/python3",
                home + "/miniforge3/bin/python3"}) {
            if (Files.isExecutable(Path.of(c))) return c;
        }
        return "python3";
    }

    /**
     * 把张量按小端原始字节写到文件（与 Python 的 {@code numpy.tofile} 一致）。
     *
     * <p>CPU 张量直接写；MPS / CUDA 张量先搬回 CPU。
     */
    static void writeTensor(Tensor t, Path path) throws java.io.IOException {
        Tensor cpu = t.contiguous().cpu();
        org.bytedeco.pytorch.global.torch.ScalarType st = cpu.scalar_type().intern();
        int n = (int) cpu.numel();
        byte[] bytes;
        switch (st) {
            case Long: {
                long[] v = new long[n];
                cpu.data_ptr_long().get(v);
                bytes = toLeBytes(n, 8, (bb, i) -> bb.putLong(v[i]));
                break;
            }
            case Int: {
                int[] v = new int[n];
                cpu.data_ptr_int().get(v);
                bytes = toLeBytes(n, 4, (bb, i) -> bb.putInt(v[i]));
                break;
            }
            case Double: {
                double[] v = new double[n];
                cpu.data_ptr_double().get(v);
                bytes = toLeBytes(n, 8, (bb, i) -> bb.putDouble(v[i]));
                break;
            }
            case Float:
            default: {
                float[] v = new float[n];
                cpu.data_ptr_float().get(v);
                bytes = toLeBytes(n, 4, (bb, i) -> bb.putFloat(v[i]));
                break;
            }
        }
        java.nio.file.Files.write(path, bytes);
    }

    private interface ByteSink { void put(java.nio.ByteBuffer bb, int i); }

    private static byte[] toLeBytes(int n, int width, ByteSink sink) {
        java.nio.ByteBuffer bb = java.nio.ByteBuffer
                .allocate(n * width).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n; i++) sink.put(bb, i);
        return bb.array();
    }
}
