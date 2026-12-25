package org.bytedeco.pytorch.recommend.benchmarks;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

/**
 * 「六格式全量验证」的<b>轻量编排器</b>（不加载 libtorch）。
 *
 * <p><b>为什么必须有这个类</b></p>
 *
 * <p>macOS 的 Metal 设备在同一时刻<b>只允许一个进程持有</b>。
 * 只要父进程执行了 {@code Loader.load(torch.class)}，libtorch 就会
 * 初始化 MPS 后端并占住 Metal 设备；随后 fork 出来的子进程再申请
 * MPS 就会失败，于是 {@code mpsAvailable()} 返回 false，
 * 静默回退到 CPU —— 结果就是「报告说通过，实际跑在 CPU 上」，
 * 整个验证结论不可信。</p>
 *
 * <p>实测（Apple Silicon）：</p>
 * <ul>
 *   <li>父进程仅 {@code Loader.load}（不建任何张量）→ 子进程 MPS 探测<b>失败</b>；</li>
 *   <li>父进程完全不加载 libtorch → 子进程 MPS 探测<b>成功</b>。</li>
 * </ul>
 *
 * <p>所以父进程必须是一个**完全不碰 libtorch** 的纯 Java 进程：
 * 它只做「读清单 → fork 子进程 → 汇总日志」三件事。
 * 所有模型计算都发生在子进程里，每个子进程独占 Metal 设备，
 * 且串行执行（{@code waitFor()} 后才起下一个），因此不会互相抢占。</p>
 *
 * <p><b>用法</b></p>
 * <pre>
 *   java -cp ... MultiFormatOrchestrator \
 *        --out-dir /tmp/mf_passed \
 *        --list /tmp/mf_passed/_catalog.txt \
 *        --tag "第一组/已通过模型" \
 *        --formats onnx,aot,safetensors,gguf,pt,pickle \
 *        --device mps
 * </pre>
 */
public final class MultiFormatOrchestrator {

    private MultiFormatOrchestrator() { }

    /** 子进程要跑的主类（真正的验证逻辑在那边）。 */
    private static final String CHILD_MAIN =
            "org.bytedeco.pytorch.recommend.benchmarks.MultiFormatExportVerify";

    public static void main(String[] args) throws Exception {
        Path outDir = Paths.get(System.getProperty("mf.out", "/tmp/mf_verify"));
        Path listFile = null;
        String tag = "全量";
        List<String> formats = new ArrayList<>(java.util.Arrays.asList(
                "onnx", "aot", "safetensors", "gguf", "pt", "pickle"));
        String device = System.getProperty("mf.device", "mps");
        int childXmx = 1;

        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            if ("--out-dir".equals(a) && i + 1 < args.length) {
                outDir = Paths.get(args[++i]);
            } else if ("--list".equals(a) && i + 1 < args.length) {
                listFile = Paths.get(args[++i]);
            } else if ("--tag".equals(a) && i + 1 < args.length) {
                tag = args[++i];
            } else if ("--formats".equals(a) && i + 1 < args.length) {
                formats = new ArrayList<>(java.util.Arrays.asList(args[++i].split(",")));
            } else if ("--device".equals(a) && i + 1 < args.length) {
                device = args[++i];
            } else if ("--child-xmx".equals(a) && i + 1 < args.length) {
                childXmx = Integer.parseInt(args[++i]);
            }
        }

        if (listFile == null || !Files.exists(listFile)) {
            System.out.println("[编排器] 错误：找不到模型清单文件 " + listFile);
            System.exit(2);
        }
        System.exit(run(outDir, listFile, formats, tag, device, childXmx));
    }

    /**
     * 编排主流程（不加载 libtorch）。
     *
     * @param outDir   输出目录
     * @param listFile 模型清单文件（每行一个模型名）
     * @param formats  格式 id 列表
     * @param tag      分组标签
     * @param device   目标设备
     * @param childXmx 子进程堆上限（GB）
     * @return 0 = 全绿；1 = 有失败；2 = 参数错误
     */
    public static int run(Path outDir, Path listFile, List<String> formats,
                          String tag, String device, int childXmx) throws Exception {

        // ★★★ 本类刻意不 import / 不加载 libtorch ★★★
        // 只要加载了 libtorch，Metal 设备就会被本进程独占，
        // 子进程就再也拿不到 MPS（详见类注释）。
        System.out.println("[编排器] 本进程不加载 libtorch，只负责派发子进程");
        System.out.println("[编排器] 目标设备 = " + device + "（由子进程独占使用）");

        List<String> keys = new ArrayList<>();
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(Files.newInputStream(listFile), StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) {
                line = line.trim();
                if (!line.isEmpty()) keys.add(line);
            }
        }
        System.out.println("[编排器] 模型数 = " + keys.size()
                + "，格式数 = " + formats.size()
                + "，组合数 = " + keys.size() * formats.size());

        Files.createDirectories(outDir);
        Path isoLog = outDir.resolve("_isolate.log");
        // ★ 不能删除 _isolate.log ★
        // 断点续跑时，已完成的组合的结果还在这个文件里；
        // 删掉的话重启后统计就只剩增量，前面的结果全丢了。
        if (!Files.exists(isoLog)) {
            Files.writeString(isoLog, "");
        }

        String java = System.getProperty("java.home") + "/bin/java";
        String cp = System.getProperty("java.class.path");
        String libPath = System.getProperty("java.library.path");
        String batch = System.getProperty("mf.batch", "4");
        String timeoutSec = System.getProperty("mf.child.timeoutSec", "300");

        int total = 0;
        int done = 0;
        List<String> crashLog = new ArrayList<>();
        long t0 = System.currentTimeMillis();

        // ---- 断点续跑：已完成的组合直接跳过 ----
        // macOS 在内存压力下会杀掉编排器（jetsam），
        // 没有续跑能力的话几百个组合的跑批每次都要从头来。
        // 这里把「已完成」的组合记到 _done.txt，重启后自动跳过。
        Path doneFile = outDir.resolve("_done.txt");
        java.util.Set<String> doneKeys = new java.util.HashSet<>();
        if (Files.exists(doneFile)) {
            for (String line : Files.readAllLines(doneFile)) {
                line = line.trim();
                if (!line.isEmpty()) doneKeys.add(line);
            }
            System.out.println("[编排器] 断点续跑：已完成 " + doneKeys.size() + " 个组合，将跳过");
        }
        StringBuilder doneBuf = new StringBuilder();
        for (String k : doneKeys) doneBuf.append(k).append('\n');

        for (String key : keys) {
            for (String fmt : formats) {
                String comboKey = key + "@" + fmt;
                if (doneKeys.contains(comboKey)) {
                    done++;
                    continue;
                }
                total++;
                ProcessBuilder pb = new ProcessBuilder(java,
                        "-Djava.library.path=" + libPath,
                        "-Dmf.device=" + device,
                        "-Dmf.batch=" + batch,
                        "-Dmf.child.timeoutSec=" + timeoutSec,
                        "-Xmx" + childXmx + "g",
                        "-Dorg.bytedeco.javacpp.pathsFirst=true",
                        "--enable-native-access=ALL-UNNAMED",
                        "-cp", cp,
                        CHILD_MAIN,
                        "--out-dir", outDir.toString(),
                        "--formats", fmt,
                        "--isolate-child", key);
                pb.redirectErrorStream(true);
                pb.redirectOutput(ProcessBuilder.Redirect.appendTo(isoLog.toFile()));
                pb.environment().put("MF_ISOLATE_CHILD", "1");
                Process p = pb.start();
                int code = waitWithTimeout(p, timeoutSec);
                done++;
                if (code == -2) {
                    String msg = String.format("[超时] %-45s %-12s 超过 %s 秒%n",
                            key, fmt, timeoutSec);
                    crashLog.add(msg);
                    System.out.print(msg);
                    System.out.flush();
                } else if (code != 0 && code != 1) {
                    // 退出码 1 = 正常失败；>=2 或 128+ = 进程崩溃（native SIGSEGV）。
                    String msg = String.format("[崩溃] %-45s %-12s 子进程退出码 %d%n",
                            key, fmt, code);
                    crashLog.add(msg);
                    System.out.print(msg);
                    System.out.flush();
                }
                // 记录已完成（无论通过还是失败，重启后不再重跑）
                doneBuf.append(comboKey).append('\n');
                Files.writeString(doneFile, doneBuf.toString());
                // 子进程退出后，Metal 设备的释放有几十毫秒的延迟。
                // 立刻起下一个子进程会因为「设备还没释放完」而探测失败，
                // 进而静默回退到 CPU —— 所以这里留一点间隔。
                try {
                    Thread.sleep(120L);
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                }
                if (done % 20 == 0 || done == total) {
                    System.out.printf("[编排器] 进度 %d/%d  用时 %ds%n",
                            done, total, (System.currentTimeMillis() - t0) / 1000);
                    System.out.flush();
                }
            }
        }

        int pass = 0, fail = 0, skip = 0;
        if (Files.exists(isoLog)) {
            // ★ 去重统计 ★
            // 断点续跑时，_isolate.log 里可能残留上一次运行的结果行；
            // 直接按行计数会重复统计，所以按「模型@格式」去重。
            java.util.Set<String> seen = new java.util.HashSet<>();
            for (String line : Files.readAllLines(isoLog)) {
                String outcome = null;
                if (line.startsWith("[通过]")) outcome = "通过";
                else if (line.startsWith("[失败]")) outcome = "失败";
                else if (line.startsWith("[跳过]")) outcome = "跳过";
                if (outcome == null) continue;
                String combo = extractCombo(line);
                if (combo != null && !seen.add(combo)) continue;
                switch (outcome) {
                    case "通过": pass++; System.out.println(line); break;
                    case "失败": fail++; System.out.println(line); break;
                    default: skip++; System.out.println(line); break;
                }
            }
        }
        for (String line : crashLog) System.out.println(line);
        System.out.println();
        System.out.printf(" 隔离执行：%s 组合 %d 个 → 通过 %d  失败 %d  跳过 %d  崩溃 %d%n",
                tag, total, pass, fail, skip, crashLog.size());
        System.out.printf(" 耗时 %.1f 分钟%n", (System.currentTimeMillis() - t0) / 60000.0);
        System.out.println();
        System.out.println("  Python 交叉验证命令：");
        System.out.printf("    python scripts/verify_formats_python.py --model-dir %s%n",
                outDir.toAbsolutePath());
        return (fail > 0 || !crashLog.isEmpty()) ? 1 : 0;
    }

    /**
     * 从结果行里抽出「模型@格式」标识，用于去重。
     *
     * <p>结果行格式：{@code [通过] <family> <name> <format> <ms> <detail>}，
     * 用「family/name@format」作为唯一键。</p>
     */
    private static String extractCombo(String line) {
        String[] parts = line.trim().split("\\s+");
        if (parts.length < 4) return null;
        // parts[0] = [通过], parts[1] = family, parts[2] = name, parts[3] = format
        return parts[1] + "/" + parts[2] + "@" + parts[3];
    }

    /**
     * 等待子进程结束，带超时保护。
     *
     * @return 退出码；超时返回 -2
     */
    private static int waitWithTimeout(Process p, String timeoutSec) throws InterruptedException {
        int sec;
        try {
            sec = Integer.parseInt(timeoutSec.trim());
        } catch (NumberFormatException e) {
            sec = 300;
        }
        long deadline = System.currentTimeMillis() + sec * 1000L;
        while (true) {
            if (p.waitFor(200, java.util.concurrent.TimeUnit.MILLISECONDS)) {
                return p.exitValue();
            }
            if (System.currentTimeMillis() > deadline) {
                p.destroyForcibly();
                return -2;
            }
        }
    }

    /** 供其它 Runner 复用：把 key 集合写进清单文件。 */
    static void writeList(Path file, Set<String> keys) throws Exception {
        StringBuilder sb = new StringBuilder();
        for (String k : new LinkedHashSet<>(keys)) sb.append(k).append('\n');
        Files.writeString(file, sb.toString());
    }
}
