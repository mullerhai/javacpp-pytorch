package org.bytedeco.pytorch.recommend.benchmarks;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;

/**
 * 「六格式验证」的三段式流程封装。
 *
 * <p>流程（每一步一个独立进程）：</p>
 * <ol>
 *   <li>{@link ModelListGenerator}：加载 libtorch，枚举模型名 → 写清单 → <b>退出</b>；</li>
 *   <li>{@link MultiFormatOrchestrator}：<b>不加载 libtorch</b>，读清单 → 串行派发子进程 → 汇总；</li>
 *   <li>子进程（{@link MultiFormatExportVerify}）：每个「模型 × 格式」一个 JVM，
 *       独占 Metal 设备在 <b>MPS</b> 上完成导出 / 回读 / 推理。</li>
 * </ol>
 *
 * <p><b>为什么要拆</b>：macOS 的 Metal 设备同一时刻只允许一个进程持有。
 * 父进程只要加载了 libtorch 就会占住 Metal 设备，
 * 子进程随即申请不到 MPS 而静默回退到 CPU，验证结论直接失真。</p>
 */
public final class VerifyPipeline {

    private VerifyPipeline() { }

    /**
     * 执行完整的三段式验证。
     *
     * @param outDir   输出目录
     * @param modelKeys 模型名集合（第一组用 PASSED_MODELS，第二组用差集）
     * @param formats  格式 id 列表
     * @param tag      分组标签（用于日志）
     * @param device   目标设备（默认 mps）
     * @return 编排器的退出码
     */
    public static int run(Path outDir, LinkedHashSet<String> modelKeys,
                          List<String> formats, String tag, String device)
            throws Exception {
        Files.createDirectories(outDir);
        Path listFile = outDir.resolve("_catalog.txt");

        String java = System.getProperty("java.home") + "/bin/java";
        String cp = System.getProperty("java.class.path");
        String libPath = System.getProperty("java.library.path");

        // ---------- 第 1 段：清单生成器（加载 libtorch 后立刻退出） ----------
        System.out.println("[流水线] 第 1 段：生成模型清单 …");
        ProcessBuilder gen = new ProcessBuilder(java,
                "-Djava.library.path=" + libPath,
                "-Dmf.list=" + listFile,
                "-Dorg.bytedeco.javacpp.pathsFirst=true",
                "--enable-native-access=ALL-UNNAMED",
                "-cp", cp,
                "org.bytedeco.pytorch.recommend.benchmarks.ModelListGenerator",
                "--out", listFile.toString());
        gen.redirectErrorStream(true);
        gen.redirectOutput(ProcessBuilder.Redirect.INHERIT);
        int genCode = gen.start().waitFor();
        if (genCode != 0) {
            System.out.println("[流水线] 清单生成失败，退出码 " + genCode);
            return genCode;
        }

        // ---------- 第 2 段：编排器（绝不加载 libtorch） ----------
        System.out.println("[流水线] 第 2 段：派发子进程（编排器不加载 libtorch）…");
        List<String> orchArgs = new ArrayList<>();
        orchArgs.add(java);
        orchArgs.add("-Djava.library.path=" + libPath);
        orchArgs.add("-Dmf.device=" + device);
        orchArgs.add("-Dmf.batch=" + System.getProperty("mf.batch", "4"));
        orchArgs.add("-Dorg.bytedeco.javacpp.pathsFirst=true");
        orchArgs.add("--enable-native-access=ALL-UNNAMED");
        orchArgs.add("-cp");
        orchArgs.add(cp);
        orchArgs.add("org.bytedeco.pytorch.recommend.benchmarks.MultiFormatOrchestrator");
        orchArgs.add("--out-dir");
        orchArgs.add(outDir.toString());
        orchArgs.add("--list");
        orchArgs.add(listFile.toString());
        orchArgs.add("--tag");
        orchArgs.add(tag);
        orchArgs.add("--formats");
        orchArgs.add(String.join(",", formats));

        ProcessBuilder orch = new ProcessBuilder(orchArgs);
        orch.redirectErrorStream(true);
        orch.redirectOutput(ProcessBuilder.Redirect.INHERIT);
        return orch.start().waitFor();
    }
}
