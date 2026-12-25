/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or (at your option) any later version.
 */
package org.bytedeco.pytorch.inductor;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 大模型导出 / 推理的<b>磁盘与临时文件管控</b>。
 *
 * <p><b>为什么需要这个类</b>：大模型（&gt;1GB）导出时，有好几处会
 * 在磁盘上产生临时文件，默认位置全在<b>系统盘</b>：</p>
 * <ul>
 *   <li><b>libtorch 的 AOTI 包解压目录</b> ——
 *       {@code torch::inductor::AOTIModelPackageLoader} 会把 {@code .pt2}
 *       解压到 {@code $TMPDIR} 下的临时目录。{@code TMPDIR} 默认是
 *       {@code /var/folders/xx/...}（系统盘）。0.5B 模型的解压量是 2.5GB，
 *       3B 模型 7GB+ —— 这就是「硬盘在下载东西」的元凶。</li>
 *   <li><b>Inductor 编译缓存</b> ——
 *       {@code $TORCHINDUCTOR_CACHE_DIR}，默认 {@code /tmp/torchinductor_root}。</li>
 *   <li><b>JVM 临时目录</b> —— {@code java.io.tmpdir}。</li>
 * </ul>
 *
 * <p>本类把上面这些统统重定向到<b>指定的工作根目录</b>（通常是外置硬盘），
 * 并提供一个「用完即删」的作用域，保证不往系统盘写任何大文件。</p>
 *
 * <h2>用法</h2>
 * <pre>{@code
 * try (AOTIWorkspace ws = AOTIWorkspace.at("/Volumes/helen/tools")) {
 *     ws.exportTo("genaoti");   // 中间产物、缓存、解压目录全在这里
 * }
 * }</pre>
 */
public final class AOTIWorkspace implements AutoCloseable {

    /** 导出 / 缓存 / 解压的根目录。 */
    private final Path root;

    /** 本次作用域内的临时目录（退出时删除）。 */
    private final Path tmpDir;

    /** 进入作用域前的环境变量快照（退出时还原）。 */
    private final Map<String, String> savedEnv = new LinkedHashMap<>();

    private boolean closed = false;

    private AOTIWorkspace(Path root, Path tmpDir) {
        this.root = root;
        this.tmpDir = tmpDir;
    }

    /**
     * 在指定根目录下创建一个工作作用域。
     *
     * <p>调用后，下列环境变量会被指向工作目录内的子目录
     * （退出作用域时自动还原）：</p>
     * <ul>
     *   <li>{@code TMPDIR} —— libtorch 的 AOTI 包解压目录</li>
     *   <li>{@code TORCHINDUCTOR_CACHE_DIR} —— Inductor 编译缓存</li>
     *   <li>{@code java.io.tmpdir} —— JVM 临时目录</li>
     *   <li>{@code TEMP} / {@code TMP} —— 通用临时目录</li>
     * </ul>
     *
     * @param root 工作根目录（通常在外置硬盘上）
     * @return 工作作用域，用完必须 close（会删掉临时目录）
     * @throws Exception 目录创建失败
     */
    public static AOTIWorkspace at(String root) throws Exception {
        return at(Path.of(root));
    }

    /** 在指定根目录下创建一个工作作用域（Path 形式）。 */
    public static AOTIWorkspace at(Path root) throws Exception {
        Files.createDirectories(root);
        Path tmp = root.resolve(".aoti-tmp");
        // 清理上一次可能残留的临时目录（上次进程崩溃时会留下）。
        deleteRecursively(tmp);
        Files.createDirectories(tmp);

        AOTIWorkspace ws = new AOTIWorkspace(root, tmp);
        ws.applyEnv();
        return ws;
    }

    // ------------------------------------------------------------------
    // 环境变量
    // ------------------------------------------------------------------

    private void applyEnv() {
        // libtorch 的 AOTI 包解压目录 —— 这是「系统盘被写满」的主因。
        setEnv("TMPDIR", tmpDir.toString());
        setEnv("TMP", tmpDir.toString());
        setEnv("TEMP", tmpDir.toString());
        // Inductor 编译缓存。
        setEnv("TORCHINDUCTOR_CACHE_DIR", tmpDir.resolve("inductor").toString());
        // TorchDynamo / Triton 缓存。
        setEnv("TRITON_CACHE_DIR", tmpDir.resolve("triton").toString());
        setEnv("TORCHINDUCTOR_FX_GRAPH_CACHE",
                tmpDir.resolve("fx-graph-cache").toString());
        // JVM 临时目录（JNA / javacpp 解压等）。
        setEnv("java.io.tmpdir", tmpDir.toString());
        System.setProperty("java.io.tmpdir", tmpDir.toString());
    }

    private void setEnv(String key, String value) {
        if (!savedEnv.containsKey(key)) {
            savedEnv.put(key, System.getenv(key));
        }
        try {
            // Java 没有直接改环境变量的 API，走 libc 的 setenv。
            // libtorch 自带 c10::utils::set_env（见 c10/util/Environment.h），
            // 内部就是对 setenv 的薄包装，跨平台。
            org.bytedeco.pytorch.global.torch.set_env(key, value, true);
        } catch (Throwable t) {
            System.err.println("[AOTIWorkspace] 设置环境变量 " + key + " 失败: " + t);
        }
    }

    // ------------------------------------------------------------------
    // 访问器
    // ------------------------------------------------------------------

    /** 工作根目录。 */
    public Path root() {
        return root;
    }

    /** 本次的临时目录（已重定向 TMPDIR 等环境变量）。 */
    public Path tmpDir() {
        return tmpDir;
    }

    /** 在工作目录下取一个子目录（自动创建）。 */
    public File subdir(String name) throws Exception {
        File d = root.resolve(name).toFile();
        if (!d.exists() && !d.mkdirs()) {
            throw new java.io.IOException("无法创建目录: " + d);
        }
        return d;
    }

    // ------------------------------------------------------------------
    // 清理
    // ------------------------------------------------------------------

    /** 删除本作用域的临时目录并还原环境变量。 */
    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        // 还原环境变量。
        for (Map.Entry<String, String> e : savedEnv.entrySet()) {
            try {
                if (e.getValue() == null) {
                    org.bytedeco.pytorch.global.torch.unset_env(e.getKey());
                } else {
                    org.bytedeco.pytorch.global.torch.set_env(e.getKey(), e.getValue(), true);
                }
            } catch (Throwable ignored) {
                // 还原失败不影响主流程。
            }
        }
        // 删掉临时目录（外置盘上的，不占系统盘）。
        try {
            deleteRecursively(tmpDir);
        } catch (Throwable ignored) {
            // 删除失败只是留垃圾，下次作用域会再清一次。
        }
    }

    /** 递归删除目录。 */
    public static void deleteRecursively(Path p) {
        if (p == null || !Files.exists(p)) {
            return;
        }
        try {
            if (Files.isDirectory(p)) {
                try (var s = Files.walk(p)) {
                    s.sorted((x, y) -> y.getNameCount() - x.getNameCount())
                     .forEach(f -> {
                         try {
                             Files.deleteIfExists(f);
                         } catch (Throwable ignored) {
                         }
                     });
                }
            } else {
                Files.deleteIfExists(p);
            }
        } catch (Throwable ignored) {
        }
    }

    /** 递归删除目录（File 形式）。 */
    public static void deleteRecursively(File f) {
        if (f == null || !f.exists()) {
            return;
        }
        deleteRecursively(f.toPath());
    }
}
