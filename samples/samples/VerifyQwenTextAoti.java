/*
 * Qwen2.5-0.5B-Instruct → <b>AOTInductor（AOTI）</b> .pt2 包导出 + 回读推理验证。
 *
 * <p><b>与 VerifyQwenTextAot 的区别</b>：后者走的是「老式 AOT」——
 * {@code torch.jit.freeze} + {@code torch.jit.save}，产物是 TorchScript 归档
 * （ZIP 里只有 data.pkl / constants.pkl / code/），本质上是<b>解释执行</b>，
 * 没有任何编译产物，也没有 .so。
 *
 * <p>本文件走的是真正的 <b>AOTI</b> 路线：trace 出来的 TorchScript 图会被
 * C++ 编译成独立的 {@code model.wrapper.so}（内嵌全部权重常量），
 * 再加上 {@code model.wrapper_metadata.json} 元数据，打包成 PT2 归档：
 * <pre>
 *   &lt;root&gt;/archive_format                        -&gt; "pt2"
 *   &lt;root&gt;/archive_version                       -&gt; "0"
 *   &lt;root&gt;/.data/version                         -&gt; "6\n"
 *   &lt;root&gt;/byteorder                              -&gt; "little"
 *   &lt;root&gt;/.data/serialization_id                 -&gt; 40 位十六进制串
 *   &lt;root&gt;/data/aotinductor/&lt;model&gt;/&lt;model&gt;.wrapper.so
 *   &lt;root&gt;/data/aotinductor/&lt;model&gt;/&lt;model&gt;.wrapper.cpp
 *   &lt;root&gt;/data/aotinductor/&lt;model&gt;/&lt;model&gt;.wrapper_metadata.json
 * </pre>
 * 加载时通过 {@code dlopen} + {@code dlsym} 调用 AOTInductorModelContainer*
 * 这套 C ABI —— 与 Python 侧 {@code torch._inductor.package.load_package}
 * 完全同一条路。
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenTextAoti \
 *       models/Qwen__Qwen2.5-0.5B-Instruct --device mps
 * }</pre>
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch.ArtifactKind;
import org.bytedeco.pytorch.inductor.AOTIExporter;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public class VerifyQwenTextAoti {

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
        String deviceArg = "mps";
        int maxNew = 48;
        Path outDir = null;
        String modelName = "qwen2_5_0_5b";
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--device": deviceArg = args[++i]; break;
                case "--max-new": maxNew = Integer.parseInt(args[++i]); break;
                case "--out": outDir = Path.of(args[++i]); break;
                case "--model-name": modelName = args[++i]; break;
                default: break;
            }
        }
        if (outDir == null) outDir = dir.resolve("export/aoti");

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
        check("load/tokenizer", l.tokenizer != null,
                "vocabSize=" + (l.tokenizer == null ? -1 : l.tokenizer.vocabSize()));

        // ------------------------------------------------------------------
        // B. 10 条中文对话推理（MPS + KV cache）—— 先看效果
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("B. 10 条中文对话推理（MPS + KV cache）");
        GenerationConfig g = GenerationConfig.builder()
                .maxNewTokens(maxNew)
                .doSample(false)
                .build();
        int eagerHit = QwenTextExportSupport.runDialogues(l, g, null, l.model);
        check("dialogue/eager-recall", eagerHit >= 6, "hit=" + eagerHit + "/10");

        // ------------------------------------------------------------------
        // C. eager 基准（固定长度的 prompt，便于与 AOTI 逐元素比对）
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("C. eager 基准");
        String prompt = "你好，请用一句话介绍你自己。";
        int[] idsRaw = l.tokenizer.encode(prompt, false).ids();
        long[] ids = new long[idsRaw.length];
        for (int i = 0; i < idsRaw.length; i++) ids[i] = idsRaw[i];
        Tensor inputIds = QwenTextExportSupport.toDeviceTensor(ids, new long[]{1, ids.length}, device);
        System.out.println("    inputIds = " + Arrays.toString(inputIds.shape())
                + "  tokens=" + ids.length);

        long t0 = System.currentTimeMillis();
        Tensor eagerLogits = l.model.forward(inputIds);
        long eagerMs = System.currentTimeMillis() - t0;
        System.out.println("    eager logits = " + Arrays.toString(eagerLogits.shape())
                + "  (" + eagerMs + " ms)");
        check("eager/logits-shape", eagerLogits.dim() == 3, "dim=" + eagerLogits.dim());
        check("eager/finite", QwenTextExportSupport.isFinite(eagerLogits), "");

        // ------------------------------------------------------------------
        // D. 导出 AOTI .pt2（真正的编译产物：.so + .json）
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("D. 导出 AOTI .pt2（编译成独立 .so）");
        Files.createDirectories(outDir);

        AOTIExporter.Options opt = new AOTIExporter.Options()
                .outputDir(outDir.toAbsolutePath().toString())
                .modelName(modelName)
                .device(AOTIExporter.Device.parse(device))
                .makePt2(true)
                .verbose(true)
                // 本地 libtorch 的头文件 / 库目录（cppbuild 里有一份完整的）。
                .torchIncludeDir(QwenTextExportSupport.torchIncludeDir())
                .torchLibDir(QwenTextExportSupport.torchLibDir());

        AOTIExporter.Result res = AOTIExporter.export(l.model, new Tensor[]{inputIds}, opt);
        System.out.println("    so   = " + res.soPath);
        System.out.println("    pt2  = " + res.pt2Path);
        System.out.println("    cpp  = " + res.wrapperCppPath);
        System.out.println("    numInputs=" + res.numInputs + " numOutputs=" + res.numOutputs);

        File pt2File = new File(res.pt2Path);
        check("aoti/so-exists", res.soPath != null && new File(res.soPath).length() > 0,
                "bytes=" + (res.soPath == null ? 0 : new File(res.soPath).length()));
        check("aoti/pt2-exists", pt2File.exists() && pt2File.length() > 0,
                "bytes=" + pt2File.length());

        // ---- 包结构校验（.so / .json 必须在里面）----
        QwenTextExportSupport.section("D. AOTI .pt2 包结构校验");
        List<String> entries = AOTIExporter.listEntries(pt2File);
        System.out.println("    包内条目 (" + entries.size() + "):");
        for (String e : entries) System.out.println("      " + e);

        String dirPrefix = "data/aotinductor/" + modelName + "/";
        check("aoti/archive_format", "pt2".equals(
                QwenTextExportSupport.trim(AOTIExporter.readTextEntry(pt2File, "archive_format"))),
                "archive_format=" + AOTIExporter.readTextEntry(pt2File, "archive_format"));
        check("aoti/archive_version", "0".equals(
                QwenTextExportSupport.trim(AOTIExporter.readTextEntry(pt2File, "archive_version"))),
                "archive_version=" + AOTIExporter.readTextEntry(pt2File, "archive_version"));
        check("aoti/byteorder", "little".equals(
                QwenTextExportSupport.trim(AOTIExporter.readTextEntry(pt2File, "byteorder"))),
                "byteorder=" + AOTIExporter.readTextEntry(pt2File, "byteorder"));
        String sid = QwenTextExportSupport.trim(
                AOTIExporter.readTextEntry(pt2File, ".data/serialization_id"));
        check("aoti/serialization_id", sid.length() == 40, "len=" + sid.length() + " (" + sid + ")");
        check("aoti/has-so", entries.contains(dirPrefix + modelName + ".wrapper.so"),
                "存在 " + dirPrefix + modelName + ".wrapper.so");
        check("aoti/has-cpp", entries.contains(dirPrefix + modelName + ".wrapper.cpp"),
                "存在 " + dirPrefix + modelName + ".wrapper.cpp");
        check("aoti/has-metadata-json",
                entries.contains(dirPrefix + modelName + ".wrapper_metadata.json"),
                "存在 " + dirPrefix + modelName + ".wrapper_metadata.json");
        String meta = AOTIExporter.readTextEntry(pt2File, dirPrefix + modelName + ".wrapper_metadata.json");
        check("aoti/metadata-has-device-key", meta != null && meta.contains("AOTI_DEVICE_KEY"),
                meta == null ? "(null)" : "含 AOTI_DEVICE_KEY");
        check("aoti/detect-kind", AOTIExporter.detectKind(pt2File) == ArtifactKind.AOTI_PT2,
                "kind=" + AOTIExporter.detectKind(pt2File));
        if (meta != null) {
            System.out.println("    wrapper_metadata.json:");
            for (String line : meta.split("\n")) System.out.println("      " + line);
        }

        // ------------------------------------------------------------------
        // E. 加载 .pt2 + 真实推理
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("E. 加载 .pt2 + 推理");
        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2File.getAbsolutePath(), modelName,
                /*run_single_threaded=*/false, /*num_runners=*/1L,
                /*device_index=*/(byte) -1, /*use_stream_affinity=*/false);
        check("aoti/loader", loader != null && !loader.isNull(), "");

        TensorVector inputs = new TensorVector();
        inputs.push_back(inputIds);
        long t2 = System.currentTimeMillis();
        TensorVector outputs = loader.run(inputs);
        long inferMs = System.currentTimeMillis() - t2;
        System.out.println("    AOTI 输出个数 = " + outputs.size() + "  (" + inferMs + " ms)");

        check("aoti/output-count", outputs.size() == 1, "实际 " + outputs.size());
        Tensor aotiLogits = outputs.get(0);
        System.out.println("    aoti logits = " + Arrays.toString(aotiLogits.shape()));
        check("aoti/shape-match",
                Arrays.equals(eagerLogits.shape(), aotiLogits.shape()),
                "eager=" + Arrays.toString(eagerLogits.shape())
                        + " aoti=" + Arrays.toString(aotiLogits.shape()));

        double diff = QwenTextExportSupport.maxAbsDiff(eagerLogits, aotiLogits);
        double scale = QwenTextExportSupport.maxAbs(eagerLogits);
        double rel = scale > 1e-9 ? diff / scale : diff;
        System.out.println("    maxAbsDiff(eager, aoti) = " + diff
                + "   (logits 量级 |max| = " + scale + ")");
        System.out.println("    相对误差 = " + String.format("%.4f%%", rel * 100));
        check("aoti/finite", QwenTextExportSupport.isFinite(aotiLogits), "");

        // 判据用「相对误差」而不是绝对误差：模型是 bf16 权重量化的，
        // logits 量级在 20~30，bf16 只有 8 位尾数，单个元素 1e-1 量级的
        // 绝对偏差完全正常（bf16 的 eps ≈ 0.0078，logits=25 时单元素
        // 舍入误差可达 0.2）。用绝对阈值 5e-1 会误报。
        // 真正要保证的是「语义等价」——即 argmax（贪心解码的每一步选词）
        // 完全一致，这比逐元素数值更贴近推理正确性。
        boolean argmaxSame = QwenTextExportSupport.argmaxEqual(eagerLogits, aotiLogits);
        System.out.println("    argmax 全部一致 = " + argmaxSame);
        check("aoti/numeric-match", rel < 0.05,
                String.format("rel=%.4f%%", rel * 100));
        check("aoti/argmax-match", argmaxSame, "argmax 不一致");

        QwenTextExportSupport.section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }
}
