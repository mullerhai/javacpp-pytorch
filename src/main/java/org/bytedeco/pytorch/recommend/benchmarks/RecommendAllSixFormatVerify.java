package org.bytedeco.pytorch.recommend.benchmarks;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;

/**
 * 「推荐模型全量 × 六种格式」的总入口（<b>三段式流水线</b>）。
 *
 * <p>把三组模型合并成一次全量跑批：</p>
 * <ul>
 *   <li>第一组：{@link RecommendPassedSixFormatVerify#PASSED_MODELS}（135 个已通过模型）</li>
 *   <li>第二组：{@link RecommendShapeIssueVerify#SHAPE_ISSUE_MODELS}（形状/图结构待修）</li>
 *   <li>第三组：{@link RecommendCrashNumericVerify#CRASH_MODELS} + {@code NUMERIC_ISSUE_MODELS}（崩溃/数值偏差）</li>
 * </ul>
 *
 * <p><b>关键点</b>：本类<b>不加载 libtorch</b>，只负责把三段式流水线拉起来。
 * 真正加载 libtorch 的是「清单生成器」和各个「子进程」，
 * 这样 Metal 设备不会被父进程占住，子进程才能真正跑在 MPS 上。</p>
 *
 * <p><b>用法</b></p>
 * <pre>
 *   java -Dmf.device=mps -Dmf.out=/tmp/mf_all \
 *        org.bytedeco.pytorch.recommend.benchmarks.RecommendAllSixFormatVerify
 * </pre>
 */
public final class RecommendAllSixFormatVerify {

    private RecommendAllSixFormatVerify() { }

    public static void main(String[] args) throws Exception {
        Path outDir = Paths.get(System.getProperty("mf.out", "/tmp/mf_all"));
        List<String> formats = new ArrayList<>(Arrays.asList("onnx", "aot", "safetensors", "gguf", "pt", "pickle"));
        String device = System.getProperty("mf.device", "mps");
        List<String> groups = new ArrayList<>(Arrays.asList("all"));

        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            if ("--out-dir".equals(a) && i + 1 < args.length) {
                outDir = Paths.get(args[++i]);
            } else if ("--formats".equals(a) && i + 1 < args.length) {
                formats = new ArrayList<>(Arrays.asList(args[++i].split(",")));
            } else if ("--device".equals(a) && i + 1 < args.length) {
                device = args[++i];
            } else if ("--groups".equals(a) && i + 1 < args.length) {
                groups = new ArrayList<>(Arrays.asList(args[++i].split(",")));
            }
        }

        // ---- 组装模型清单（纯 Java 字符串操作，不碰 libtorch） ----
        // ★ 只引用 RecommendModelGroups（纯数据类）★
        //   引用 RecommendPassedSixFormatVerify 会连带初始化
        //   MultiFormatExportVerify -> DeviceSupport -> Loader.load(libtorch)，
        //   父进程一旦加载 libtorch 就占住 Metal 设备，
        //   子进程随即拿不到 MPS 而静默回退到 CPU。
        LinkedHashSet<String> passed = new LinkedHashSet<>(RecommendModelGroups.PASSED);
        LinkedHashSet<String> shape = new LinkedHashSet<>(RecommendModelGroups.SHAPE_ISSUE);
        LinkedHashSet<String> crash = new LinkedHashSet<>(RecommendModelGroups.CRASH);
        LinkedHashSet<String> numeric = new LinkedHashSet<>(RecommendModelGroups.NUMERIC_ISSUE);

        LinkedHashSet<String> all = new LinkedHashSet<>();
        all.addAll(passed);
        all.addAll(shape);
        all.addAll(crash);
        all.addAll(numeric);

        LinkedHashSet<String> selected = new LinkedHashSet<>();
        for (String g : groups) {
            switch (g.trim()) {
                case "passed", "1" -> selected.addAll(passed);
                case "shape", "2" -> selected.addAll(shape);
                case "crash", "3" -> selected.addAll(crash);
                case "numeric" -> selected.addAll(numeric);
                default -> selected.addAll(all);
            }
        }

        System.out.println("=".repeat(78));
        System.out.println(" 推荐模型全量 × 六种格式（三段式流水线，MPS 独占）");
        System.out.println("=".repeat(78));
        System.out.printf("  输出目录 = %s%n", outDir.toAbsolutePath());
        System.out.printf("  目标设备 = %s%n", device);
        System.out.printf("  格式     = %s%n", formats);
        System.out.printf("  模型数   = %d%n", selected.size());
        System.out.printf("  组合数   = %d%n", selected.size() * formats.size());
        System.out.println();

        Files.createDirectories(outDir);
        Path listFile = outDir.resolve("_catalog.txt");
        // ★ 保留已有的清单内容 ★
        // 断点续跑时，catalog 里可能已经有上一轮写入的模型名；
        // 直接覆盖会导致「已完成数 > 总数」，续跑逻辑失效。
        if (Files.exists(listFile)) {
            for (String line : Files.readAllLines(listFile)) {
                line = line.trim();
                if (!line.isEmpty()) selected.add(line);
            }
        }
        StringBuilder sb = new StringBuilder();
        for (String k : selected) sb.append(k).append('\n');
        Files.writeString(listFile, sb.toString());

        int rc = MultiFormatOrchestrator.run(outDir, listFile, formats,
                "全量/" + selected.size() + " 模型", device, 2);
        System.exit(rc);
    }
}
