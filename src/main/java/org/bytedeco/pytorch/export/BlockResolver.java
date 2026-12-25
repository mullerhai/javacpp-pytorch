/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.export;

import org.bytedeco.pytorch.nn.Module;

import java.io.File;
import java.io.IOException;
import java.net.URL;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Enumeration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.jar.JarEntry;
import java.util.jar.JarFile;

/**
 * <b>自定义 layer block 的「类名 → Java 类」解析器</b>。
 *
 * <h2>为什么不能只靠注册表</h2>
 * <p>{@link CustomBlockRegistry} 要求用户<b>事先注册</b>每个自定义块。
 * 但推荐系统里有 200+ 个业务层 / 模型类（{@code MLP} / {@code FM} /
 * {@code CrossNetwork} / {@code MMOE} / {@code DIN} …），手工注册不现实，
 * 也不可能覆盖用户自己新写的类。</p>
 *
 * <p>本类改为<b>自动发现</b>：扫描 classpath 里所有「{@code extends Module}」
 * 的类，按<b>简单类名</b>建立索引。于是 config.json 里写
 * {@code "MLP"} / {@code "CrossNetwork"} 就能直接找到对应的 Java 类并构造。</p>
 *
 * <h2>解析优先级</h2>
 * <ol>
 *   <li>{@link CustomBlockRegistry} 里显式注册的（用户自定义优先）；</li>
 *   <li>classpath 扫描到的自定义类（简单类名精确匹配）；</li>
 *   <li>都不行 → 由 {@link LayerFactory} 按 libtorch 内置层处理。</li>
 * </ol>
 *
 * <h2>线程安全 / 性能</h2>
 * <p>扫描结果缓存在 {@code volatile} 字段里，只扫一次。扫描失败时回落到
 * 一个手工维护的小表，绝不因此崩掉。</p>
 */
public final class BlockResolver {
    private BlockResolver() { }

    // ==================================================================
    // 类索引
    // ==================================================================

    /** 简单类名（小写）→ Java 类。 */
    private static volatile Map<String, Class<?>> INDEX;
    /** 扫描是否成功。 */
    private static volatile boolean SCANNED;
    /** 扫描诊断信息。 */
    private static volatile String SCAN_INFO = "";

    /** 需要扫描的包前缀。 */
    private static final String[] SCAN_ROOTS = {
            "org.bytedeco.pytorch.recommend.models",
            "org.bytedeco.pytorch.recommend.basic",
            "org.bytedeco.pytorch.recommend.multimodal",
            "org.bytedeco.pytorch.recommend.modelops",
            "org.bytedeco.pytorch.nn.functional",
    };

    // ==================================================================
    // 查询
    // ==================================================================

    /**
     * 找自定义块对应的 Java 类。
     *
     * @param name 类名（简单名，如 {@code "MLP"}）
     * @return 找到的类；找不到返回 {@code null}
     */
    public static Class<?> find(String name) {
        if (name == null || name.isEmpty()) return null;
        // 先查注册表里的显式注册（用户自定义优先）
        Class<?> c = CustomBlockRegistry.classFor(name);
        if (c != null) return c;
        Map<String, Class<?>> idx = index();
        return idx.get(name.toLowerCase(Locale.ROOT));
    }

    /** 是否是已知的自定义块。 */
    public static boolean isCustomBlock(String name) {
        return find(name) != null;
    }

    /** 全部已知的自定义块类名（简单名，排序）。 */
    public static java.util.Set<String> knownNames() {
        return Collections.unmodifiableSet(new TreeSet<>(index().keySet()));
    }

    /** 扫描诊断信息。 */
    public static String scanInfo() {
        return SCAN_INFO;
    }

    // ==================================================================
    // 构造
    // ==================================================================

    /**
     * 构造一个自定义块。
     *
     * @param name  类名（简单名）
     * @param attrs 构造参数属性表
     * @return 构造好的模块；失败返回 {@code null}
     */
    public static Module create(String name, Map<String, String> attrs) {
        if (name == null) return null;
        // 1) 显式注册的工厂优先
        if (CustomBlockRegistry.isRegistered(name)) {
            Module m = CustomBlockRegistry.create(name, attrs);
            if (m != null) return m;
        }
        // 2) 自动发现的类
        Class<?> cls = find(name);
        if (cls == null) return null;
        // 3) 反射构造
        Module m = ConstructorArgs.construct(cls, attrs);
        if (m != null) return m;
        // 4) 注册表里显式给了类但属性不匹配时，再试注册表路径
        return CustomBlockRegistry.isRegistered(name)
                ? CustomBlockRegistry.create(name, attrs) : null;
    }

    // ==================================================================
    // 扫描
    // ==================================================================

    private static Map<String, Class<?>> index() {
        Map<String, Class<?>> m = INDEX;
        if (m != null) return m;
        synchronized (BlockResolver.class) {
            if (INDEX != null) return INDEX;
            Map<String, Class<?>> scanned = scan();
            if (scanned.isEmpty()) {
                scanned = fallback();
                SCANNED = false;
                SCAN_INFO = "classpath 扫描失败，使用内置回落表（" + scanned.size() + " 项）";
            } else {
                SCANNED = true;
                SCAN_INFO = "classpath 扫描到 " + scanned.size() + " 个自定义块";
            }
            INDEX = Collections.unmodifiableMap(scanned);
            return INDEX;
        }
    }

    /** 扫描 classpath，找出所有「extends Module 且不是 libtorch 内置层」的类。 */
    private static Map<String, Class<?>> scan() {
        Map<String, Class<?>> out = new TreeMap<>();
        try {
            URL url = org.bytedeco.pytorch.nn.Module.class.getProtectionDomain()
                    .getCodeSource().getLocation();
            if (url == null) return out;
            File root = new File(url.toURI());
            List<String> names = new ArrayList<>();
            if (root.isDirectory()) {
                for (String pkg : SCAN_ROOTS) {
                    collectDir(new File(root, pkg.replace('.', '/')), names);
                }
            } else {
                collectJar(root, names);
            }
            for (String cls : names) {
                Class<?> c = load(cls);
                if (c == null) continue;
                if (!isUserModule(c)) continue;
                String simple = c.getSimpleName();
                if (simple.isEmpty()) continue;
                // 冲突时保留先遇到的（classpath 顺序），但不允许被内置层覆盖
                out.putIfAbsent(simple.toLowerCase(Locale.ROOT), c);
            }
        } catch (Throwable t) {
            SCAN_INFO = "扫描异常: " + t;
        }
        return out;
    }

    /** 递归列出目录下的 class 文件名（全限定名）。 */
    private static void collectDir(File dir, List<String> out) {
        File[] fs = dir.listFiles();
        if (fs == null) return;
        for (File f : fs) {
            if (f.isDirectory()) {
                collectDir(f, out);
                continue;
            }
            String n = f.getName();
            if (!n.endsWith(".class") || n.contains("$")) continue;
            String rel = dir.getAbsolutePath().replace(File.separatorChar, '/');
            int i = rel.lastIndexOf("/org/");
            if (i < 0) continue;
            String pkg = rel.substring(i + 1).replace('/', '.');
            out.add(pkg + "." + n.substring(0, n.length() - ".class".length()));
        }
    }

    /** 列出 jar 里的 class。 */
    private static void collectJar(File jar, List<String> out) {
        try (JarFile jf = new JarFile(jar)) {
            Enumeration<JarEntry> en = jf.entries();
            while (en.hasMoreElements()) {
                JarEntry e = en.nextElement();
                String n = e.getName();
                if (!n.endsWith(".class") || n.contains("$")) continue;
                boolean hit = false;
                for (String r : SCAN_ROOTS) {
                    if (n.startsWith(r.replace('.', '/') + "/")) { hit = true; break; }
                }
                if (!hit) continue;
                out.add(n.substring(0, n.length() - ".class".length()).replace('/', '.'));
            }
        } catch (IOException ignored) { }
    }

    /**
     * 判断是不是「用户自定义的 Module」。
     *
     * <p>排除 libtorch 内置层（{@code *Impl}）与抽象基类。</p>
     */
    private static boolean isUserModule(Class<?> c) {
        if (c.isInterface() || c.isEnum() || c.isAnonymousClass()) return false;
        if (java.lang.reflect.Modifier.isAbstract(c.getModifiers())) return false;
        if (!Module.class.isAssignableFrom(c)) return false;
        if (c == Module.class) return false;
        // libtorch 内置层（*Impl / *ImplCloneable）由 LayerFactory 处理
        String n = c.getSimpleName();
        if (n.endsWith("Impl") || n.endsWith("ImplCloneable")) return false;
        // 抽象的自定义块也不该被直接实例化
        return true;
    }

    private static Class<?> load(String name) {
        try {
            return Class.forName(name);
        } catch (Throwable t) {
            return null;
        }
    }

    // ==================================================================
    // 回落表
    // ==================================================================

    /** 扫描不可用时的回落表（只放最常用的几个）。 */
    private static Map<String, Class<?>> fallback() {
        Map<String, Class<?>> out = new TreeMap<>();
        String[][] table = {
                {"MLP", "org.bytedeco.pytorch.recommend.basic.layers.MLP"},
                {"FM", "org.bytedeco.pytorch.recommend.basic.layers.FM"},
                {"EmbeddingLayer", "org.bytedeco.pytorch.recommend.basic.layers.EmbeddingLayer"},
                {"CrossNetwork", "org.bytedeco.pytorch.recommend.basic.layers.CrossNetwork"},
                {"PredictionLayer", "org.bytedeco.pytorch.recommend.basic.layers.PredictionLayer"},
                {"FunctionalDropout", "org.bytedeco.pytorch.nn.functional.FunctionalDropout"},
        };
        for (String[] row : table) {
            Class<?> c = load(row[1]);
            if (c != null) out.put(row[0].toLowerCase(Locale.ROOT), c);
        }
        return out;
    }
}
