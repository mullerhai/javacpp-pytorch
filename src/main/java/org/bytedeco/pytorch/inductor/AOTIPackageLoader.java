/*
 * ★ AOTI 模型包加载器（带临时目录清理）★
 *
 * ============================ 为什么需要这个 ============================
 *
 * 上游 torch 的 AOTIModelPackageLoader 在加载 .pt2 时会把包里的
 * 常量 blob **解压到临时目录**（java.io.tmpdir/aotinductor_XXXX/）。
 *
 * ★ 问题 ★
 *   Qwen3-0.6B 的常量是 1.4GB → 每次加载都留 1.4GB 在临时目录，
 *   而且**从不清理**。
 *   实测连续跑 10 次 → 13GB 垃圾 → 磁盘满（可用空间从 18GB 掉到 977MB）
 *   → 后续所有运行都变慢 / zip 解压失败。
 *
 * ★ 解决办法 ★
 *   加载前记录临时目录里的 aotinductor_* 列表，
 *   加载后把新产生的那些删掉。
 *
 *   为什么要「记录前后」而不是「直接删全部」？
 *   因为可能有**别的进程**正在用同一个临时目录（多后端并行评测），
 *   删掉别人的会搞坏它们。
 */
package org.bytedeco.pytorch.inductor;

import java.io.File;
import java.util.HashSet;
import java.util.Set;

public final class AOTIPackageLoader {

    private AOTIPackageLoader() { }

    /**
     * 加载 .pt2 模型包，并在加载后清理它解压出的临时目录。
     *
     * @param modelPackagePath .pt2 路径
     * @param modelName        模型名（包内目录名）
     * @return runner
     */
    public static AOTIModelContainerRunner load(String modelPackagePath,
                                                String modelName) {
        File tmpRoot = new File(System.getProperty("java.io.tmpdir"));
        Set<String> before = listInductorDirs(tmpRoot);

        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                modelPackagePath, modelName, false, 1L, (byte) -1, false);
        AOTIModelContainerRunner runner = loader.get_runner();

        // ★ 清理本次加载产生的临时目录 ★
        // 必须在 get_runner() 之后 —— 那时常量已经解压并 mmap 住了，
        // 删掉目录不影响已加载的 runner（POSIX 下已打开的文件不受影响）。
        Set<String> after = listInductorDirs(tmpRoot);
        after.removeAll(before);
        for (String d : after) {
            deleteRecursive(new File(tmpRoot, d));
        }
        if (!after.isEmpty()) {
            System.out.printf("  ✓ 清理临时目录 %d 个（释放约 %.1f GB）%n",
                    after.size(), estimateGb(tmpRoot, after));
        }
        return runner;
    }

    /** 列出 tmpdir 下的 aotinductor_* 目录名。 */
    private static Set<String> listInductorDirs(File tmpRoot) {
        Set<String> r = new HashSet<>();
        File[] fs = tmpRoot.listFiles();
        if (fs == null) {
            return r;
        }
        for (File f : fs) {
            if (f.isDirectory() && f.getName().startsWith("aotinductor_")) {
                r.add(f.getName());
            }
        }
        return r;
    }

    /** 估算这些目录占多少 GB（只用于打印）。 */
    private static double estimateGb(File tmpRoot, Set<String> names) {
        long bytes = 0;
        for (String n : names) {
            bytes += dirSize(new File(tmpRoot, n));
        }
        return bytes / (1024.0 * 1024.0 * 1024.0);
    }

    /** 递归求目录大小。 */
    private static long dirSize(File f) {
        if (f == null || !f.exists()) {
            return 0;
        }
        if (f.isFile()) {
            return f.length();
        }
        long total = 0;
        File[] fs = f.listFiles();
        if (fs == null) {
            return 0;
        }
        for (File c : fs) {
            total += dirSize(c);
        }
        return total;
    }

    /** 递归删除。 */
    private static void deleteRecursive(File f) {
        if (f == null || !f.exists()) {
            return;
        }
        if (f.isDirectory()) {
            File[] fs = f.listFiles();
            if (fs != null) {
                for (File c : fs) {
                    deleteRecursive(c);
                }
            }
        }
        f.delete();
    }
}
