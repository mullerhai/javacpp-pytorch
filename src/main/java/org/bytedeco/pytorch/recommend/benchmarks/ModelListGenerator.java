package org.bytedeco.pytorch.recommend.benchmarks;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * 「模型清单生成器」：加载 libtorch，枚举 catalog，把模型名写入清单文件，
 * 然后<b>立刻退出</b>。
 *
 * <p><b>为什么单独拆一个进程</b></p>
 *
 * <p>macOS 的 Metal 设备同一时刻只允许一个进程持有。
 * libtorch 一旦被加载就会初始化 MPS 后端并占住 Metal 设备，
 * 导致后续 fork 出来的子进程拿不到 MPS、静默回退到 CPU。</p>
 *
 * <p>所以流程被拆成三段，每段一个进程：</p>
 * <ol>
 *   <li><b>清单生成器</b>（本类）：加载 libtorch → 写清单 → 退出，
 *       释放 Metal 设备；</li>
 *   <li><b>编排器</b>（{@link MultiFormatOrchestrator}）：完全不加载 libtorch
 *       → 读清单 → 串行 fork 子进程 → 汇总；</li>
 *   <li><b>子进程</b>（{@link MultiFormatExportVerify}）：每个组合一个 JVM，
 *       独占 Metal 设备在 MPS 上完成导出 / 回读 / 推理。</li>
 * </ol>
 */
public final class ModelListGenerator {

    private ModelListGenerator() { }

    public static void main(String[] args) throws Exception {
        Path outFile = Paths.get(System.getProperty("mf.list", "/tmp/mf_catalog.txt"));
        List<String> only = new ArrayList<>();

        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            if ("--out".equals(a) && i + 1 < args.length) {
                outFile = Paths.get(args[++i]);
            } else if (!a.startsWith("--")) {
                only.add(a);
            }
        }

        org.bytedeco.javacpp.Loader.load(org.bytedeco.pytorch.presets.torch.class);
        // ★ 本进程一定要用 CPU：它只是枚举名字，不该占住 Metal 设备 ★
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.DeviceType.CPU);

        StringBuilder sb = new StringBuilder();
        int n = 0;
        for (Map.Entry<String, MultiFormatExportVerify.Case> e
                : MultiFormatExportVerify.catalog()) {
            String key = e.getKey();
            if (!only.isEmpty() && !only.contains(key)) continue;
            sb.append(key).append('\n');
            n++;
        }
        Files.createDirectories(outFile.toAbsolutePath().getParent());
        Files.writeString(outFile, sb.toString());
        System.out.println("[清单生成器] 已写出 " + n + " 个模型 → " + outFile);
        // 立刻退出，把 Metal 设备还回去。
        System.exit(0);
    }
}
