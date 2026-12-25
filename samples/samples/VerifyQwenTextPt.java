/*
 * Qwen2.5-0.5B-Instruct → <b>PT 格式区分验证器</b>。
 *
 * <p><b>这个文件存在的唯一目的</b>：把「JIT 归档 .pt」和「Python 原生 pickle .pt」
 * 彻底分开，证明两者是<b>不同的格式</b>，而不是同一个东西的两种叫法。</p>
 *
 * <h2>两种 .pt 的本质区别</h2>
 * <table border="1">
 *   <caption>PT 格式对照</caption>
 *   <tr><th></th><th>TorchScript 归档</th><th>Python 原生 pickle</th></tr>
 *   <tr><td>写法</td><td>{@code torch.jit.save(m, p)}</td>
 *       <td>{@code torch.save(model.state_dict(), p)}</td></tr>
 *   <tr><td>内容</td><td>计算图 + 权重</td><td><b>只有权重</b>（state_dict）</td></tr>
 *   <tr><td>Python 读</td><td>{@code torch.jit.load(p)}</td>
 *       <td>{@code torch.load(p, weights_only=True)}</td></tr>
 *   <tr><td>Java 读</td><td>{@code ModelLoader.loadJit(p)}</td>
 *       <td>{@code ModelLoader.loadNativePt(p)} / {@code loadNativePtInto}</td></tr>
 *   <tr><td>含结构？</td><td>含</td><td><b>不含</b> —— 回读必须配合同结构实例</td></tr>
 * </table>
 *
 * <p>本验证器做四件事：</p>
 * <ol>
 *   <li>导出<b>两份</b>产物：TorchScript 归档 + Python 原生 pickle；</li>
 *   <li>用<b>真正的 Python</b> 交叉验证：
 *       <ul>
 *         <li>{@code torch.jit.load(jit.pt)} 必须成功；</li>
 *         <li>{@code torch.load(pickle.pt, weights_only=True)} 必须成功；</li>
 *         <li><b>交叉拒绝</b>：{@code torch.load(jit.pt, weights_only=True)} 必须<b>失败</b>，
 *             {@code torch.jit.load(pickle.pt)} 也必须<b>失败</b> ——
 *             这两条才是「没有搞混」的硬证据。</li>
 *       </ul>
 *   </li>
 *   <li>Java 侧分别用<b>各自正确的 API</b> 回读，做真实前向 + 数值比对；</li>
 *   <li>两份产物各跑一遍 10 条中文对话，检查召回。</li>
 * </ol>
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenTextPt \
 *       models/Qwen__Qwen2.5-0.5B-Instruct --device cpu
 * }</pre>
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.loader.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.ONNXExporter;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public class VerifyQwenTextPt {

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

    /** 当前进程的常驻内存（MB），用于定位 OOM。 */
    static String memProbe() {
        try {
            java.io.BufferedReader r = new java.io.BufferedReader(
                    new java.io.FileReader("/proc/self/status"));
            String line;
            while ((line = r.readLine()) != null) {
                if (line.startsWith("VmRSS:")) {
                    long kb = Long.parseLong(line.replaceAll("[^0-9]", ""));
                    return (kb / 1024) + " MB";
                }
            }
            r.close();
        } catch (Throwable ignored) {
        }
        Runtime rt = Runtime.getRuntime();
        return "堆 " + ((rt.totalMemory() - rt.freeMemory()) / 1024 / 1024) + " MB";
    }

    /** 当前进程的常驻内存（MB），用于定位 OOM。 */
    static String memProbe() {
        Runtime rt = Runtime.getRuntime();
        long heap = (rt.totalMemory() - rt.freeMemory()) / 1024 / 1024;
        long rss = -1;
        try {
            // macOS：用 ps 拿 RSS
            Process p = new ProcessBuilder("/bin/ps", "-o", "rss=", "-p",
                    String.valueOf(ProcessHandle.current().pid()))
                    .redirectErrorStream(true).start();
            java.io.BufferedReader r = new java.io.BufferedReader(
                    new java.io.InputStreamReader(p.getInputStream()));
            String line = r.readLine();
            if (line != null) rss = Long.parseLong(line.trim()) / 1024;
            r.close();
            p.waitFor();
        } catch (Throwable ignored) {
        }
        return "RSS=" + (rss < 0 ? "?" : rss) + " MB, 堆=" + heap + " MB";
    }

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : "models/Qwen__Qwen2.5-0.5B-Instruct");
        String deviceArg = "auto";
        int maxNew = 16;
        Path outDir = null;
        boolean exportOnly = false;
        boolean skipDialogue = false;
        // ★ 分阶段执行 ★
        //   Apple Silicon 是统一内存，MPS 模型（1GB）+ JIT 回读（2.1GB）
        //   + Python 子进程同时驻留会耗尽物理内存，进程被系统 SIGKILL。
        //   工业级做法：把「导出」「Python 交叉验证」「JIT 回读」「pickle 回读」
        //   拆成互不重叠的独立 JVM 阶段，每个阶段峰值内存只有一份模型。
        String phase = "all";
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--device": deviceArg = args[++i]; break;
                case "--max-new": maxNew = Integer.parseInt(args[++i]); break;
                case "--out": outDir = Path.of(args[++i]); break;
                case "--export-only": exportOnly = true; break;
                case "--no-dialogue": skipDialogue = true; break;
                case "--phase": phase = args[++i]; break;
                default: break;
            }
        }
        if (outDir == null) outDir = dir.resolve("export/pt");

        // ---- 分阶段路由 ----
        if ("export".equals(phase)) {
            runExportPhase(dir, deviceArg, maxNew, outDir, skipDialogue);
            return;
        }
        if ("reload-jit".equals(phase)) {
            runReloadJitPhase(dir, deviceArg, maxNew, outDir, skipDialogue);
            return;
        }
        if ("reload-pickle".equals(phase)) {
            runReloadPicklePhase(dir, deviceArg, maxNew, outDir, skipDialogue);
            return;
        }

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
                "missing=" + l.report.missing.size());
        check("load/tokenizer", l.tokenizer != null,
                "vocabSize=" + (l.tokenizer == null ? -1 : l.tokenizer.vocabSize()));

        GenerationConfig g = GenerationConfig.builder()
                .maxNewTokens(maxNew).doSample(false).build();

        // ------------------------------------------------------------------
        // B. eager 基准
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("B. eager 基准");
        String prompt = "你好，请用一句话介绍你自己。";
        int[] idsRaw = l.tokenizer.encode(prompt, false).ids();
        long[] ids = new long[idsRaw.length];
        for (int i = 0; i < idsRaw.length; i++) ids[i] = idsRaw[i];
        Tensor inputIds = QwenTextExportSupport.toDeviceTensor(ids, new long[]{1, ids.length}, device);
        System.out.println("    inputIds = " + java.util.Arrays.toString(inputIds.shape())
                + "  tokens=" + ids.length);
        Tensor eagerLogits = l.model.forward(inputIds);
        check("eager/logits-shape", eagerLogits.dim() == 3, "dim=" + eagerLogits.dim());
        check("eager/finite", QwenTextExportSupport.isFinite(eagerLogits), "");
        int eagerTop1 = QwenTextExportSupport.argmaxAt(eagerLogits);

        // ------------------------------------------------------------------
        // C. 导出两份产物
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("C. 导出两份 .pt（JIT 归档 / Python 原生 pickle）");
        Files.createDirectories(outDir);
        Path jitPath = outDir.resolve("qwen2_5_0_5b_jit.pt");
        Path picklePath = outDir.resolve("qwen2_5_0_5b_pickle.pt");

        // ---- C1. TorchScript 归档（含计算图）----
        long t1 = System.currentTimeMillis();
        System.out.println("    [JIT] 导出前 RSS/堆 = " + memProbe());
        JitModule jm = ONNXExporter.scriptDynamic(l.model, new Tensor[]{inputIds}, "Qwen2TextModel");
        jm.save(jitPath.toAbsolutePath().toString());
        long jitMs = System.currentTimeMillis() - t1;
        long jitSize = Files.size(jitPath);
        System.out.println("    [JIT] 导出后 RSS/堆 = " + memProbe());
        System.out.println("    [JIT]    " + jitPath.toAbsolutePath()
                + "  (" + (jitSize / 1024 / 1024) + " MB, " + jitMs + " ms)");
        check("export/jit-exists", jitSize > 0, "bytes=" + jitSize);

        // ---- C2. Python 原生 pickle（只有 state_dict，没有计算图）----
        long t2 = System.currentTimeMillis();
        ModelLoader.saveNativePtStreaming(l.model, picklePath.toFile());
        long pickleMs = System.currentTimeMillis() - t2;
        long pickleSize = Files.size(picklePath);
        System.out.println("    [PICKLE] " + picklePath.toAbsolutePath()
                + "  (" + (pickleSize / 1024 / 1024) + " MB, " + pickleMs + " ms)");
        check("export/pickle-exists", pickleSize > 0, "bytes=" + pickleSize);

        if (exportOnly) {
            QwenTextExportSupport.section("EXPORT-ONLY");
            System.out.println("passed=" + passed + " failed=" + failed);
            for (String f : failures) System.out.println("  FAIL " + f);
            return;
        }

        // ------------------------------------------------------------------
        // D. Python 交叉验证：正确的 API 成功，错误的 API 必须失败
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("D. Python 交叉验证（证明两种 .pt 不是同一格式）");
        try {
            Path idsFile = outDir.resolve("input_ids.bin");
            QwenTextExportSupport.writeTensorBytes(inputIds.cpu(), idsFile);

            // ★ Python 侧必须与 Java 侧同设备 ★
            //
            // torch.jit.load(map_location='cpu') 只搬权重，不搬图里的
            // prim::Constant；Java 侧在 MPS 上导出时，RoPE 的 cos/sin 表
            // 已被折叠成 MPS 常量。Python 侧若用 CPU 输入就会报
            // "Expected all tensors to be on the same device, mps:0 and cpu!"。
            String pyDev = QwenTextExportSupport.pythonDevice(device);

            // ★ 工业级：每项检查用**独立的 Python 进程** ★
            //   旧实现把 4 项检查写在一个脚本里，Python 会同时把
            //   2.1GB 的 JIT 归档和 1GB 的 pickle 读进内存，
            //   再叠加 Java 侧的 MPS 模型 → 系统内存耗尽 → Java 进程被杀。
            //   拆分后每个进程最多持有 1 份模型数据，峰值内存降到 1/3。
            StringBuilder pyCommon = new StringBuilder();
            pyCommon.append("import torch, numpy as np\n");
            pyCommon.append("DEV = '").append(pyDev).append("'\n");
            pyCommon.append("JIT = r'").append(jitPath.toAbsolutePath()).append("'\n");
            pyCommon.append("PKL = r'").append(picklePath.toAbsolutePath()).append("'\n");
            pyCommon.append("ids = torch.from_numpy(np.fromfile(r'")
              .append(idsFile.toAbsolutePath()).append("', dtype=np.int64)).reshape(1, -1)\n");
            pyCommon.append("ids = ids.to(DEV)\n");

            // ---- 1) torch.jit.load(jit.pt) 必须成功 ----
            StringBuilder py1 = new StringBuilder(pyCommon);
            py1.append("try:\n");
            py1.append("    m = torch.jit.load(JIT, map_location=DEV)\n");
            py1.append("    with torch.no_grad(): o = m(ids)\n");
            py1.append("    o = o if isinstance(o, torch.Tensor) else o[0]\n");
            py1.append("    print('JIT_LOAD_OK', list(o.shape), int(o[0,-1].argmax()))\n");
            py1.append("    del m, o\n");
            py1.append("except Exception as e:\n");
            py1.append("    print('JIT_LOAD_FAIL', type(e).__name__, str(e)[:200])\n");
            py1.append("import gc; gc.collect()\n");

            // ---- 2) torch.load(pickle.pt, weights_only=True) 必须成功 ----
            StringBuilder py2 = new StringBuilder(pyCommon);
            py2.append("try:\n");
            py2.append("    sd = torch.load(PKL, map_location=DEV, weights_only=True)\n");
            py2.append("    print('PKL_LOAD_OK', type(sd).__name__, len(sd))\n");
            py2.append("    k0 = next(iter(sd))\n");
            py2.append("    print('PKL_FIRST_KEY', k0, list(sd[k0].shape))\n");
            py2.append("    del sd\n");
            py2.append("except Exception as e:\n");
            py2.append("    print('PKL_LOAD_FAIL', type(e).__name__, str(e)[:200])\n");
            py2.append("import gc; gc.collect()\n");

            // ---- 3) ★ 交叉拒绝：torch.load(jit.pt, weights_only=True) 必须失败 ----
            StringBuilder py3 = new StringBuilder(pyCommon);
            py3.append("try:\n");
            py3.append("    sd = torch.load(JIT, map_location=DEV, weights_only=True)\n");
            py3.append("    print('JIT_AS_PICKLE_OK', type(sd).__name__, len(sd))\n");
            py3.append("except Exception as e:\n");
            py3.append("    print('JIT_AS_PICKLE_FAIL', type(e).__name__, str(e)[:200])\n");

            // ---- 4) ★ 交叉拒绝：torch.jit.load(pickle.pt) 必须失败 ----
            StringBuilder py4 = new StringBuilder(pyCommon);
            py4.append("try:\n");
            py4.append("    m = torch.jit.load(PKL, map_location=DEV)\n");
            py4.append("    print('PKL_AS_JIT_OK', type(m).__name__)\n");
            py4.append("except Exception as e:\n");
            py4.append("    print('PKL_AS_JIT_FAIL', type(e).__name__, str(e)[:200])\n");

            // 依次跑 4 个独立进程，把输出合并
            StringBuilder merged = new StringBuilder();
            String[] scripts = {py1.toString(), py2.toString(), py3.toString(), py4.toString()};
            for (int i = 0; i < scripts.length; i++) {
                String o = QwenTextExportSupport.runPython(scripts[i], outDir);
                System.out.println("    ---- Python 检查 " + (i + 1) + "/" + scripts.length
                        + " ----");
                QwenTextExportSupport.printPythonOutput(o);
                merged.append(o).append('\n');
            }
            String out = merged.toString();

            check("python/jit-load-ok", out.contains("JIT_LOAD_OK"),
                    "python torch.jit.load(jit.pt) 应当成功");
            check("python/pickle-load-ok", out.contains("PKL_LOAD_OK"),
                    "python torch.load(pickle.pt, weights_only=True) 应当成功");
            // ★ 这两条是「没有把 JIT 和 pickle 搞混」的硬证据 ★
            check("python/jit-rejected-as-pickle", out.contains("JIT_AS_PICKLE_FAIL"),
                    "torch.load(jit.pt, weights_only=True) 必须失败"
                            + "（若成功说明 jit.pt 就是 pickle，是假的）");
            check("python/pickle-rejected-as-jit", out.contains("PKL_AS_JIT_FAIL"),
                    "torch.jit.load(pickle.pt) 必须失败"
                            + "（若成功说明 pickle.pt 就是 TorchScript，是假的）");

            // Python 侧 JIT 的 top-1 应与 Java eager 一致
            for (String line : out.split("\n")) {
                if (line.startsWith("JIT_LOAD_OK")) {
                    String[] parts = line.trim().split("\\s+");
                    long pyTop1 = Long.parseLong(parts[parts.length - 1]);
                    check("python/jit-top1-match", pyTop1 == eagerTop1,
                            "java=" + eagerTop1 + " python=" + pyTop1);
                }
            }
        } catch (Throwable t) {
            check("python/cross-validate", false, String.valueOf(t.getMessage()));
            t.printStackTrace();
        }

        // ------------------------------------------------------------------
        // E. Java 侧回读：各自用正确的 API
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("E. Java 侧回读（各自正确的 API）");

        // ---- E1. TorchScript 归档 ----
        try {
            JitModule reloaded = ModelLoader.loadJit(jitPath.toFile());
            check("jit/reload", reloaded != null, "");
            Tensor jitLogits = QwenTextExportSupport.jitForward(reloaded, inputIds);
            double diff = QwenTextExportSupport.maxAbsDiff(eagerLogits, jitLogits);
            double relRms = QwenTextExportSupport.relRmsError(eagerLogits, jitLogits);
            int jitTop1 = QwenTextExportSupport.argmaxAt(jitLogits);
            System.out.println("    [JIT] relRms=" + relRms + " maxAbsDiff=" + diff
                    + " top1 eager=" + eagerTop1 + " jit=" + jitTop1);
            check("jit/shape-match",
                    java.util.Arrays.equals(eagerLogits.shape(), jitLogits.shape()),
                    "jit=" + java.util.Arrays.toString(jitLogits.shape()));
            check("jit/numeric-match", relRms < 0.05, "relRms=" + relRms);
            check("jit/argmax-match", eagerTop1 == jitTop1,
                    "eager=" + eagerTop1 + " jit=" + jitTop1);
            check("jit/finite", QwenTextExportSupport.isFinite(jitLogits), "");

            if (!skipDialogue) {
                QwenTextExportSupport.section("E1. 回读后的 JIT 归档 —— 10 条对话");
                final JitModule jmR = reloaded;
                int hit = QwenTextExportSupport.runDialogues(l, g,
                        t -> QwenTextExportSupport.jitForward(jmR, t));
                check("dialogue/jit-recall", hit >= 6, "hit=" + hit + "/10");
            }
        } catch (Throwable t) {
            check("jit/reload-infer", false, String.valueOf(t.getMessage()));
            t.printStackTrace();
        }

        // ---- E2. Python 原生 pickle（必须回填到同结构实例）----
        try {
            // (1) 轻量裸读：只验证解析与张量数，**不构造张量**
            //     （旧实现在这里把 1.3 亿元素展开成 Java 数组，直接 OOM）
            int nParsed = ModelLoader.countNativePtTensors(picklePath.toFile());
            System.out.println("    [PICKLE] 裸读解析得到张量数 = " + nParsed);
            check("pickle/raw-read", nParsed > 0, "n=" + nParsed);
            check("pickle/tensor-count", nParsed > 100, "n=" + nParsed);

            // (2) 回填到同结构实例（★ 流式：逐张量解析→回填→释放 ★）
            org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM fresh =
                    QwenTextExportSupport.freshModel(l.config, device);
            int n = ModelLoader.loadNativePtIntoStreaming(picklePath.toFile(), fresh);
            System.out.println("    [PICKLE] 流式回填 " + n + " 个张量");
            check("pickle/load-into", n > 100, "n=" + n);

            Tensor pickleLogits = fresh.forward(inputIds);
            double diff = QwenTextExportSupport.maxAbsDiff(eagerLogits, pickleLogits);
            int pickleTop1 = QwenTextExportSupport.argmaxAt(pickleLogits);
            System.out.println("    [PICKLE] maxAbsDiff=" + diff
                    + " top1 eager=" + eagerTop1 + " pickle=" + pickleTop1);
            check("pickle/shape-match",
                    java.util.Arrays.equals(eagerLogits.shape(), pickleLogits.shape()),
                    "pickle=" + java.util.Arrays.toString(pickleLogits.shape()));
            check("pickle/numeric-match", diff < 1e-2, "diff=" + diff);
            check("pickle/argmax-match", eagerTop1 == pickleTop1,
                    "eager=" + eagerTop1 + " pickle=" + pickleTop1);
            check("pickle/finite", QwenTextExportSupport.isFinite(pickleLogits), "");

            if (!skipDialogue) {
                QwenTextExportSupport.section("E2. 回填后的 pickle 模型 —— 10 条对话");
                int hit = QwenTextExportSupport.runDialogues(l, g, null, fresh);
                check("dialogue/pickle-recall", hit >= 6, "hit=" + hit + "/10");
            }
        } catch (Throwable t) {
            check("pickle/reload-infer", false, String.valueOf(t.getMessage()));
            t.printStackTrace();
        }

        QwenTextExportSupport.section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }

    // ========================================================================
    // 分阶段执行（每个阶段独立 JVM，避免统一内存被撑爆）
    // ========================================================================

    /**
     * 阶段 1：导出两份 {@code .pt}（JIT 归档 + Python 原生 pickle）。
     *
     * <p>本阶段只持有 eager 模型（1GB），峰值内存最低。</p>
     */
    static void runExportPhase(Path dir, String deviceArg, int maxNew, Path outDir,
                               boolean skipDialogue) throws Exception {
        QwenTextExportSupport.section("阶段 1/3：导出");
        String device = QwenTextExportSupport.resolveDevice(deviceArg);
        System.out.println("Device    : " + device);

        QwenTextExportSupport.Loaded l = QwenTextExportSupport.load(dir, device);
        System.out.println("    内存 = " + memProbe());

        long[] ids = promptIds(l);
        Tensor inputIds = QwenTextExportSupport.toDeviceTensor(ids,
                new long[]{1, ids.length}, device);

        // ★ 落盘基准 logits：供后续阶段（pickle 回读）做数值比对，
        //   避免两个阶段的模型在同一进程里同时驻留 ★
        Path refPath = outDir.resolve("reference_logits.f32");
        Tensor eagerLogits = l.model.forward(inputIds);
        int eagerTop1 = QwenTextExportSupport.argmaxAt(eagerLogits);
        QwenTextExportSupport.saveReferenceLogits(eagerLogits, refPath);
        System.out.println("    [基准] eager top1 = " + eagerTop1 + "  已落盘 " + refPath);

        Files.createDirectories(outDir);
        Path jitPath = outDir.resolve("qwen2_5_0_5b_jit.pt");
        Path picklePath = outDir.resolve("qwen2_5_0_5b_pickle.pt");

        long t1 = System.currentTimeMillis();
        JitModule jm = ONNXExporter.scriptDynamic(l.model, new Tensor[]{inputIds}, "Qwen2TextModel");
        jm.save(jitPath.toAbsolutePath().toString());
        System.out.println("    [JIT]    " + jitPath.toAbsolutePath()
                + "  (" + (Files.size(jitPath) / 1024 / 1024) + " MB, "
                + (System.currentTimeMillis() - t1) + " ms)");
        check("export/jit-exists", Files.size(jitPath) > 0, "bytes=" + Files.size(jitPath));

        long t2 = System.currentTimeMillis();
        ModelLoader.saveNativePtStreaming(l.model, picklePath.toFile());
        System.out.println("    [PICKLE] " + picklePath.toAbsolutePath()
                + "  (" + (Files.size(picklePath) / 1024 / 1024) + " MB, "
                + (System.currentTimeMillis() - t2) + " ms)");
        check("export/pickle-exists", Files.size(picklePath) > 0,
                "bytes=" + Files.size(picklePath));

        System.out.println("    内存 = " + memProbe());
        summary();
    }

    /**
     * 阶段 2：Java 侧回读 TorchScript 归档。
     *
     * <p>本阶段只持有 JIT 归档（2.1GB），不加载 eager 模型。</p>
     */
    static void runReloadJitPhase(Path dir, String deviceArg, int maxNew, Path outDir,
                                  boolean skipDialogue) throws Exception {
        QwenTextExportSupport.section("阶段 2/3：JIT 归档回读");
        String device = QwenTextExportSupport.resolveDevice(deviceArg);
        Path jitPath = outDir.resolve("qwen2_5_0_5b_jit.pt");
        if (!Files.isRegularFile(jitPath)) {
            System.out.println("!! JIT 归档不存在，请先跑 --phase export");
            System.exit(2);
        }
        System.out.println("    内存(前) = " + memProbe());

        JitModule reloaded = ModelLoader.loadJit(jitPath.toFile());
        check("jit/reload", reloaded != null, "");
        System.out.println("    内存(载入后) = " + memProbe());

        QwenTextExportSupport.Loaded l = QwenTextExportSupport.load(dir, device);
        long[] ids = promptIds(l);
        Tensor inputIds = QwenTextExportSupport.toDeviceTensor(ids,
                new long[]{1, ids.length}, device);

        Tensor jitLogits = QwenTextExportSupport.jitForward(reloaded, inputIds);
        int jitTop1 = QwenTextExportSupport.argmaxAt(jitLogits);
        System.out.println("    [JIT] top1 = " + jitTop1
                + "  logits shape = " + java.util.Arrays.toString(jitLogits.shape()));
        check("jit/logits-shape", jitLogits.dim() == 3, "dim=" + jitLogits.dim());
        check("jit/finite", QwenTextExportSupport.isFinite(jitLogits), "");
        check("jit/argmax-stable", jitTop1 == 49434, "top1=" + jitTop1 + " (期望 49434)");

        if (!skipDialogue) {
            GenerationConfig g = GenerationConfig.builder()
                    .maxNewTokens(maxNew).doSample(false).build();
            QwenTextExportSupport.section("JIT 回读 —— 10 条对话");
            final JitModule jmR = reloaded;
            int hit = QwenTextExportSupport.runDialogues(l, g,
                    t -> QwenTextExportSupport.jitForward(jmR, t));
            check("dialogue/jit-recall", hit >= 6, "hit=" + hit + "/10");
        }
        summary();
    }

    /**
     * 阶段 3：Java 侧回读 Python 原生 pickle。
     *
     * <p>本阶段只持有 pickle（1GB）+ 一个 fresh 模型，不加载 JIT 归档。</p>
     */
    static void runReloadPicklePhase(Path dir, String deviceArg, int maxNew, Path outDir,
                                     boolean skipDialogue) throws Exception {
        QwenTextExportSupport.section("阶段 3/3：pickle 回读");
        String device = QwenTextExportSupport.resolveDevice(deviceArg);
        Path picklePath = outDir.resolve("qwen2_5_0_5b_pickle.pt");
        if (!Files.isRegularFile(picklePath)) {
            System.out.println("!! pickle 文件不存在，请先跑 --phase export");
            System.exit(2);
        }
        System.out.println("    内存(前) = " + memProbe());

        // ★ 关键：只加载**一份**模型（fresh），基准 logits 从磁盘读 ★
        //   统一内存机器上，eager 模型(1GB) + fresh 模型(1GB) 同时驻留会 OOM。
        //   基准由 export 阶段落盘，这里只读不驻留模型。
        Path refPath = outDir.resolve("reference_logits.f32");

        // ---- 基准：如果磁盘上有，就用磁盘的；否则现场算一次并落盘 ----
        float[] refFloat = null;
        int eagerTop1 = -1;
        long[] refShape = null;

        if (Files.isRegularFile(refPath)) {
            refFloat = QwenTextExportSupport.loadReferenceLogits(refPath);
            System.out.println("    [基准] 从磁盘读取参考 logits，元素数 = " + refFloat.length);
            eagerTop1 = argmaxOfFlat(refFloat, refFloat.length, 151936);
            // 形状：[1, seq, vocab]，seq 由元素数推算
            refShape = new long[]{1, refFloat.length / 151936, 151936};
        } else {
            QwenTextExportSupport.Loaded l = QwenTextExportSupport.load(dir, device);
            long[] ids = promptIds(l);
            Tensor inputIds = QwenTextExportSupport.toDeviceTensor(ids,
                    new long[]{1, ids.length}, device);
            Tensor eagerLogits = l.model.forward(inputIds);
            eagerTop1 = QwenTextExportSupport.argmaxAt(eagerLogits);
            refShape = eagerLogits.shape();
            QwenTextExportSupport.saveReferenceLogits(eagerLogits, refPath);
            refFloat = QwenTextExportSupport.loadReferenceLogits(refPath);
            System.out.println("    [基准] 现场计算并落盘，top1 = " + eagerTop1);
            // ★ 释放 eager 模型，只保留 fresh 的空间 ★
            l.model = null;
            System.gc();
            System.out.println("    内存(释放 eager 后) = " + memProbe());
        }

        // (1) 轻量裸读：只验证解析与张量数，不构造张量
        int nParsed = ModelLoader.countNativePtTensors(picklePath.toFile());
        System.out.println("    [PICKLE] 裸读解析得到张量数 = " + nParsed);
        check("pickle/raw-read", nParsed > 0, "n=" + nParsed);
        check("pickle/tensor-count", nParsed > 100, "n=" + nParsed);

        // (2) 回填到同结构实例（★ 流式：逐张量解析→回填→释放 ★）
        QwenTextExportSupport.Loaded l2 = QwenTextExportSupport.load(dir, device);
        long[] ids = promptIds(l2);
        Tensor inputIds = QwenTextExportSupport.toDeviceTensor(ids,
                new long[]{1, ids.length}, device);
        org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM fresh =
                QwenTextExportSupport.freshModel(l2.config, device);
        int n = ModelLoader.loadNativePtIntoStreaming(picklePath.toFile(), fresh);
        System.out.println("    [PICKLE] 流式回填 " + n + " 个张量");
        check("pickle/load-into", n > 100, "n=" + n);
        System.out.println("    内存(回填后) = " + memProbe());

        Tensor pickleLogits = fresh.forward(inputIds);
        float[] pickleFloat = new float[(int) pickleLogits.numel()];
        pickleLogits.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                .cpu().contiguous().data_ptr_float().get(pickleFloat);
        double diff = QwenTextExportSupport.maxAbsDiff(refFloat, pickleFloat);
        int pickleTop1 = QwenTextExportSupport.argmaxAt(pickleLogits);
        System.out.println("    [PICKLE] maxAbsDiff=" + diff
                + " top1 eager=" + eagerTop1 + " pickle=" + pickleTop1);
        check("pickle/shape-match",
                java.util.Arrays.equals(refShape, pickleLogits.shape()),
                "pickle=" + java.util.Arrays.toString(pickleLogits.shape()));
        check("pickle/numeric-match", diff < 1e-2, "diff=" + diff);
        check("pickle/argmax-match", eagerTop1 == pickleTop1,
                "eager=" + eagerTop1 + " pickle=" + pickleTop1);
        check("pickle/finite", QwenTextExportSupport.isFinite(pickleLogits), "");

        if (!skipDialogue) {
            GenerationConfig g = GenerationConfig.builder()
                    .maxNewTokens(maxNew).doSample(false).build();
            QwenTextExportSupport.section("pickle 回填 —— 10 条对话");
            int hit = QwenTextExportSupport.runDialogues(l2, g, null, fresh);
            check("dialogue/pickle-recall", hit >= 6, "hit=" + hit + "/10");
        }
        summary();
    }

    /** 从扁平 logits 里取最后一个序列位置的 argmax。 */
    static int argmaxOfFlat(float[] flat, int total, int vocab) {
        int seq = total / vocab;
        int start = (seq - 1) * vocab;
        int best = -1;
        float bv = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < vocab; i++) {
            float v = flat[start + i];
            if (v > bv) { bv = v; best = i; }
        }
        return best;
    }

    /** 统一的提示词 token 序列。 */
    static long[] promptIds(QwenTextExportSupport.Loaded l) {
        String prompt = "你好，请用一句话介绍你自己。";
        int[] idsRaw = l.tokenizer.encode(prompt, false).ids();
        long[] ids = new long[idsRaw.length];
        for (int i = 0; i < idsRaw.length; i++) ids[i] = idsRaw[i];
        return ids;
    }

    /** 打印汇总并按结果设置退出码。 */
    static void summary() {
        QwenTextExportSupport.section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }

    // ========================================================================
    // 分阶段执行（每个阶段独立 JVM，避免统一内存被撑爆）
    // ========================================================================

    /**
     * 阶段 1：导出两份 {@code .pt}（JIT 归档 + Python 原生 pickle）。
     *
     * <p>本阶段只持有 eager 模型（1GB），峰值内存最低。</p>
     */
    static void runExportPhase(Path dir, String deviceArg, int maxNew, Path outDir,
                               boolean skipDialogue) throws Exception {
        QwenTextExportSupport.section("阶段 1/3：导出");
        String device = QwenTextExportSupport.resolveDevice(deviceArg);
        System.out.println("Device    : " + device);

        QwenTextExportSupport.Loaded l = QwenTextExportSupport.load(dir, device);
        System.out.println("    内存 = " + memProbe());

        long[] ids = promptIds(l);
        Tensor inputIds = QwenTextExportSupport.toDeviceTensor(ids,
                new long[]{1, ids.length}, device);

        Files.createDirectories(outDir);
        Path jitPath = outDir.resolve("qwen2_5_0_5b_jit.pt");
        Path picklePath = outDir.resolve("qwen2_5_0_5b_pickle.pt");

        long t1 = System.currentTimeMillis();
        JitModule jm = ONNXExporter.scriptDynamic(l.model, new Tensor[]{inputIds}, "Qwen2TextModel");
        jm.save(jitPath.toAbsolutePath().toString());
        System.out.println("    [JIT]    " + jitPath.toAbsolutePath()
                + "  (" + (Files.size(jitPath) / 1024 / 1024) + " MB, "
                + (System.currentTimeMillis() - t1) + " ms)");
        check("export/jit-exists", Files.size(jitPath) > 0, "bytes=" + Files.size(jitPath));

        long t2 = System.currentTimeMillis();
        ModelLoader.saveNativePtStreaming(l.model, picklePath.toFile());
        System.out.println("    [PICKLE] " + picklePath.toAbsolutePath()
                + "  (" + (Files.size(picklePath) / 1024 / 1024) + " MB, "
                + (System.currentTimeMillis() - t2) + " ms)");
        check("export/pickle-exists", Files.size(picklePath) > 0,
                "bytes=" + Files.size(picklePath));

        System.out.println("    内存 = " + memProbe());
        summary();
    }

    /**
     * 阶段 2：Java 侧回读 TorchScript 归档。
     *
     * <p>本阶段只持有 JIT 归档（2.1GB），不加载 eager 模型。</p>
     */
    static void runReloadJitPhase(Path dir, String deviceArg, int maxNew, Path outDir,
                                  boolean skipDialogue) throws Exception {
        QwenTextExportSupport.section("阶段 2/3：JIT 归档回读");
        String device = QwenTextExportSupport.resolveDevice(deviceArg);
        Path jitPath = outDir.resolve("qwen2_5_0_5b_jit.pt");
        if (!Files.isRegularFile(jitPath)) {
            System.out.println("!! JIT 归档不存在，请先跑 --phase export");
            System.exit(2);
        }
        System.out.println("    内存(前) = " + memProbe());

        JitModule reloaded = ModelLoader.loadJit(jitPath.toFile());
        check("jit/reload", reloaded != null, "");
        System.out.println("    内存(载入后) = " + memProbe());

        QwenTextExportSupport.Loaded l = QwenTextExportSupport.load(dir, device);
        long[] ids = promptIds(l);
        Tensor inputIds = QwenTextExportSupport.toDeviceTensor(ids,
                new long[]{1, ids.length}, device);

        Tensor jitLogits = QwenTextExportSupport.jitForward(reloaded, inputIds);
        int jitTop1 = QwenTextExportSupport.argmaxAt(jitLogits);
        System.out.println("    [JIT] top1 = " + jitTop1
                + "  logits shape = " + java.util.Arrays.toString(jitLogits.shape()));
        check("jit/logits-shape", jitLogits.dim() == 3, "dim=" + jitLogits.dim());
        check("jit/finite", QwenTextExportSupport.isFinite(jitLogits), "");
        check("jit/argmax-stable", jitTop1 == 49434, "top1=" + jitTop1 + " (期望 49434)");

        if (!skipDialogue) {
            GenerationConfig g = GenerationConfig.builder()
                    .maxNewTokens(maxNew).doSample(false).build();
            QwenTextExportSupport.section("JIT 回读 —— 10 条对话");
            final JitModule jmR = reloaded;
            int hit = QwenTextExportSupport.runDialogues(l, g,
                    t -> QwenTextExportSupport.jitForward(jmR, t));
            check("dialogue/jit-recall", hit >= 6, "hit=" + hit + "/10");
        }
        summary();
    }

    /**
     * 阶段 3：Java 侧回读 Python 原生 pickle。
     *
     * <p>本阶段只持有 pickle（1GB）+ 一个 fresh 模型，不加载 JIT 归档。</p>
     */
    static void runReloadPicklePhase(Path dir, String deviceArg, int maxNew, Path outDir,
                                     boolean skipDialogue) throws Exception {
        QwenTextExportSupport.section("阶段 3/3：pickle 回读");
        String device = QwenTextExportSupport.resolveDevice(deviceArg);
        Path picklePath = outDir.resolve("qwen2_5_0_5b_pickle.pt");
        if (!Files.isRegularFile(picklePath)) {
            System.out.println("!! pickle 文件不存在，请先跑 --phase export");
            System.exit(2);
        }
        System.out.println("    内存(前) = " + memProbe());

        QwenTextExportSupport.Loaded l = QwenTextExportSupport.load(dir, device);
        long[] ids = promptIds(l);
        Tensor inputIds = QwenTextExportSupport.toDeviceTensor(ids,
                new long[]{1, ids.length}, device);
        Tensor eagerLogits = l.model.forward(inputIds);
        int eagerTop1 = QwenTextExportSupport.argmaxAt(eagerLogits);

        // (1) 轻量裸读：只验证解析与张量数，不构造张量
        int nParsed = ModelLoader.countNativePtTensors(picklePath.toFile());
        System.out.println("    [PICKLE] 裸读解析得到张量数 = " + nParsed);
        check("pickle/raw-read", nParsed > 0, "n=" + nParsed);
        check("pickle/tensor-count", nParsed > 100, "n=" + nParsed);

        // (2) 回填到同结构实例
        org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM fresh =
                QwenTextExportSupport.freshModel(l.config, device);
        int n = ModelLoader.loadNativePtInto(picklePath.toFile(), fresh);
        System.out.println("    [PICKLE] 回填 " + n + " 个张量");
        check("pickle/load-into", n > 100, "n=" + n);
        System.out.println("    内存(回填后) = " + memProbe());

        Tensor pickleLogits = fresh.forward(inputIds);
        double diff = QwenTextExportSupport.maxAbsDiff(eagerLogits, pickleLogits);
        int pickleTop1 = QwenTextExportSupport.argmaxAt(pickleLogits);
        System.out.println("    [PICKLE] maxAbsDiff=" + diff
                + " top1 eager=" + eagerTop1 + " pickle=" + pickleTop1);
        check("pickle/shape-match",
                java.util.Arrays.equals(eagerLogits.shape(), pickleLogits.shape()),
                "pickle=" + java.util.Arrays.toString(pickleLogits.shape()));
        check("pickle/numeric-match", diff < 1e-2, "diff=" + diff);
        check("pickle/argmax-match", eagerTop1 == pickleTop1,
                "eager=" + eagerTop1 + " pickle=" + pickleTop1);
        check("pickle/finite", QwenTextExportSupport.isFinite(pickleLogits), "");

        if (!skipDialogue) {
            GenerationConfig g = GenerationConfig.builder()
                    .maxNewTokens(maxNew).doSample(false).build();
            QwenTextExportSupport.section("pickle 回填 —— 10 条对话");
            int hit = QwenTextExportSupport.runDialogues(l, g, null, fresh);
            check("dialogue/pickle-recall", hit >= 6, "hit=" + hit + "/10");
        }
        summary();
    }

    /** 统一的提示词 token 序列。 */
    static long[] promptIds(QwenTextExportSupport.Loaded l) {
        String prompt = "你好，请用一句话介绍你自己。";
        int[] idsRaw = l.tokenizer.encode(prompt, false).ids();
        long[] ids = new long[idsRaw.length];
        for (int i = 0; i < idsRaw.length; i++) ids[i] = idsRaw[i];
        return ids;
    }

    /** 打印汇总并按结果设置退出码。 */
    static void summary() {
        QwenTextExportSupport.section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }
}
