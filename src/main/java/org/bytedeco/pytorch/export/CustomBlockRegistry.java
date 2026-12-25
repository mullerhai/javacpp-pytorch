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

import java.lang.reflect.Constructor;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * <b>用户自定义 layer block 的注册表</b> —— 让「非 libtorch 内置」的层
 * （业务层的 {@code MLP} / {@code FM} / {@code CIN} / {@code CrossNet} …）
 * 也能被 config.json 完整复原。
 *
 * <h2>为什么需要它</h2>
 * <p>{@link LayerFactory} 能覆盖全部 libtorch 内置层，但推荐系统里的
 * 业务层是<b>用户自己写的 Java 类</b>，它们的构造参数千差万别：</p>
 *
 * <pre>
 *   new MLP(inputDim, hiddenDims, outputDim, activation, dropout, useBatchNorm, device)
 *   new FM(embedDim, device)
 *   new CrossNet(layerNum, ...)
 * </pre>
 *
 * <p>要复原它们，必须知道「类型名 → 构造参数」的映射。本类就是这张表。</p>
 *
 * <h2>两种注册方式</h2>
 *
 * <h3>方式 A：声明式（推荐）</h3>
 * <p>给出类 + 构造参数名，工具用反射按名字喂参数：</p>
 * <pre>
 * CustomBlockRegistry.register("MLP", MLP.class,
 *         "inputDim", "hiddenDims", "outputDim", "activation",
 *         "dropout", "useBatchNorm", "useLayerNorm", "outputLayer", "device");
 * </pre>
 *
 * <h3>方式 B：工厂式（最灵活）</h3>
 * <p>直接给一个从属性表构造模块的 lambda：</p>
 * <pre>
 * CustomBlockRegistry.register("FM", attrs -&gt; new FM(
 *         Integer.parseInt(attrs.get("embedDim"))));
 * </pre>
 *
 * <h2>导出时的属性快照</h2>
 * <p>注册时如果没显式给「快照器」，工具会用<b>反射扫描 public getter</b>
 * 自动抓取（{@code embedDim()} → {@code embedDim=8}）。抓不到也没关系 ——
 * 可以显式给 {@code register(token, cls, ctorParams, snapshotter)}。</p>
 *
 * <h2>线程安全</h2>
 * <p>注册表用 {@link ConcurrentHashMap}，可在运行时动态注册。</p>
 */
public final class CustomBlockRegistry {
    private CustomBlockRegistry() { }

    /** 一个自定义块的注册项。 */
    public static final class Entry {
        /** 类型 token（大写）。 */
        final String token;
        /** 构造参数名（按顺序）。 */
        final String[] ctorParams;
        /** 目标类。 */
        final Class<?> cls;
        /** 自定义工厂（可空）。 */
        final Factory factory;
        /** 属性快照器（可空 → 用反射 getter 自动抓）。 */
        final Snapshotter snapshotter;

        Entry(String token, String[] ctorParams, Class<?> cls,
              Factory factory, Snapshotter snapshotter) {
            this.token = token;
            this.ctorParams = ctorParams;
            this.cls = cls;
            this.factory = factory;
            this.snapshotter = snapshotter;
        }
    }

    /** 从属性表构造模块。 */
    public interface Factory {
        Module create(Map<String, String> attrs) throws Exception;
    }

    /** 从模块抓属性快照。 */
    public interface Snapshotter {
        Map<String, String> capture(Module m);
    }

    private static final Map<String, Entry> ENTRIES = new ConcurrentHashMap<>();

    // ==================================================================
    // 注册
    // ==================================================================

    /**
     * 注册一个自定义块（声明式）。
     *
     * @param token      类型 token（如 {@code "MLP"}），大小写不敏感
     * @param cls        模块类
     * @param ctorParams 构造参数名（按顺序），用来把属性表喂给构造函数
     */
    public static void register(String token, Class<?> cls, String... ctorParams) {
        ENTRIES.put(key(token), new Entry(key(token), ctorParams, cls, null, null));
    }

    /**
     * 注册一个自定义块（声明式 + 自定义快照器）。
     */
    public static void register(String token, Class<?> cls, Snapshotter snapshotter,
                                String... ctorParams) {
        ENTRIES.put(key(token), new Entry(key(token), ctorParams, cls, null, snapshotter));
    }

    /**
     * 注册一个自定义块（工厂式）。
     */
    public static void register(String token, Factory factory) {
        ENTRIES.put(key(token), new Entry(key(token), null, null, factory, null));
    }

    /**
     * 注册一个自定义块（工厂式 + 快照器）。
     */
    public static void register(String token, Factory factory, Snapshotter snapshotter) {
        ENTRIES.put(key(token), new Entry(key(token), null, null, factory, snapshotter));
    }

    /** 注销。 */
    public static void unregister(String token) {
        ENTRIES.remove(key(token));
    }

    /** 是否已注册。 */
    public static boolean isRegistered(String token) {
        return token != null && ENTRIES.containsKey(key(token));
    }

    /**
     * 取已注册块对应的 Java 类。
     *
     * @param token 类型 token
     * @return 类；未注册或未记录类时返回 {@code null}
     */
    public static Class<?> classFor(String token) {
        Entry e = ENTRIES.get(key(token));
        return e == null ? null : e.cls;
    }

    /**
     * 注册一个「只声明类、不声明构造参数」的块。
     *
     * <p>这种注册会自动用 {@link ConstructorArgs} 反射匹配构造参数
     * （依赖 {@code -parameters} 编译选项保留参数名）。</p>
     */
    public static void registerClass(String token, Class<?> cls) {
        ENTRIES.put(key(token), new Entry(key(token), null, cls, null, null));
    }

    /** 已注册的 token 列表。 */
    public static java.util.Set<String> registeredTokens() {
        return Collections.unmodifiableSet(
                new java.util.TreeSet<>(ENTRIES.keySet()));
    }

    private static String key(String token) {
        return token == null ? null : token.toUpperCase(Locale.ROOT);
    }

    // ==================================================================
    // 构造
    // ==================================================================

    /**
     * 从属性表构造一个已注册的自定义块。
     *
     * @return 构造好的模块；未注册或构造失败时返回 {@code null}
     */
    public static Module create(String token, Map<String, String> attrs) {
        Entry e = ENTRIES.get(key(token));
        if (e == null) return null;
        try {
            // 1) 工厂优先
            if (e.factory != null) {
                return e.factory.create(attrs == null
                        ? Collections.emptyMap() : attrs);
            }
            // 2) 反射构造
            if (e.cls == null) return null;

            // 按「参数能凑齐」的顺序尝试各个构造函数
            for (Constructor<?> ctor : candidateConstructors(e.cls, e.ctorParams)) {
                Module m = tryConstruct(ctor, e.ctorParams, attrs);
                if (m != null) return m;
            }
            // 2b) 通用反射构造（按参数名精确匹配）
            Module m = ConstructorArgs.construct(e.cls, attrs);
            if (m != null) return m;
            return null;
        } catch (Throwable t) {
            return null;
        }
    }

    /** 尝试用某个构造函数构造模块；参数凑不齐就返回 {@code null}。 */
    private static Module tryConstruct(Constructor<?> ctor, String[] ctorParams,
                                       Map<String, String> attrs) {
        Class<?>[] types = ctor.getParameterTypes();
        java.lang.reflect.Parameter[] ps = ctor.getParameters();
        Object[] argv = new Object[types.length];
        for (int i = 0; i < types.length; i++) {
            String pname = (ctorParams != null && i < ctorParams.length)
                    ? ctorParams[i] : ps[i].getName();
            String v = attrs == null ? null : attrs.get(pname);
            if (v == null) {
                // 尝试小写变体
                v = attrs == null ? null : attrs.get(pname.toLowerCase(Locale.ROOT));
            }
            if (v == null) return null;   // 凑不齐 → 换下一个构造函数
            Object conv = coerce(v, types[i]);
            if (conv == null) return null;
            argv[i] = conv;
        }
        try {
            ctor.setAccessible(true);
            Object o = ctor.newInstance(argv);
            return (o instanceof Module) ? (Module) o : null;
        } catch (Throwable t) {
            return null;
        }
    }

    /**
     * 列出候选构造函数：参数个数与注册参数个数一致的排最前。
     */
    private static List<Constructor<?>> candidateConstructors(Class<?> cls, String[] params) {
        int want = params == null ? -1 : params.length;
        List<Constructor<?>> exact = new ArrayList<>();
        List<Constructor<?>> rest = new ArrayList<>();
        for (Constructor<?> c : cls.getDeclaredConstructors()) {
            c.setAccessible(true);
            if (want >= 0 && c.getParameterCount() == want) exact.add(c);
            else rest.add(c);
        }
        exact.addAll(rest);
        return exact;
    }

    /** 把属性值转成构造参数类型。 */
    private static Object coerce(String v, Class<?> target) {
        try {
            if (target == int.class || target == Integer.class) {
                return (int) Double.parseDouble(v.trim());
            }
            if (target == long.class || target == Long.class) {
                return (long) Double.parseDouble(v.trim());
            }
            if (target == float.class || target == Float.class) {
                return Float.parseFloat(v.trim());
            }
            if (target == double.class || target == Double.class) {
                return Double.parseDouble(v.trim());
            }
            if (target == boolean.class || target == Boolean.class) {
                return Boolean.parseBoolean(v.trim().toLowerCase(Locale.ROOT));
            }
            if (target == String.class) {
                return v;
            }
            if (target == long[].class) {
                return parseLongArray(v);
            }
            if (target == int[].class) {
                long[] a = parseLongArray(v);
                if (a == null) return null;
                int[] out = new int[a.length];
                for (int i = 0; i < a.length; i++) out[i] = (int) a[i];
                return out;
            }
            if (target == double[].class) {
                return parseDoubleArray(v);
            }
            if (target == float[].class) {
                double[] a = parseDoubleArray(v);
                if (a == null) return null;
                float[] out = new float[a.length];
                for (int i = 0; i < a.length; i++) out[i] = (float) a[i];
                return out;
            }
            if (target.isEnum()) {
                for (Object o : target.getEnumConstants()) {
                    if (String.valueOf(o).equalsIgnoreCase(v.trim())) return o;
                }
                return null;
            }
        } catch (Throwable ignored) {}
        return null;
    }

    private static long[] parseLongArray(String s) {
        if (s == null) return null;
        String t = s.trim();
        if (t.startsWith("[") && t.endsWith("]")) t = t.substring(1, t.length() - 1);
        if (t.isEmpty()) return new long[0];
        String[] parts = t.split(",");
        long[] out = new long[parts.length];
        for (int i = 0; i < parts.length; i++) {
            try {
                out[i] = (long) Double.parseDouble(parts[i].trim());
            } catch (NumberFormatException e) {
                out[i] = 0;
            }
        }
        return out;
    }

    private static double[] parseDoubleArray(String s) {
        if (s == null) return null;
        String t = s.trim();
        if (t.startsWith("[") && t.endsWith("]")) t = t.substring(1, t.length() - 1);
        if (t.isEmpty()) return new double[0];
        String[] parts = t.split(",");
        double[] out = new double[parts.length];
        for (int i = 0; i < parts.length; i++) {
            try {
                out[i] = Double.parseDouble(parts[i].trim());
            } catch (NumberFormatException e) {
                out[i] = 0;
            }
        }
        return out;
    }

    // ==================================================================
    // 属性快照
    // ==================================================================

    /**
     * 抓取自定义块的构造属性。
     *
     * <p>优先用注册的快照器；否则用<b>反射扫描 public getter</b>：</p>
     * <pre>
     *   public int embedDim()  →  embedDim=8
     *   public String device() →  device=cpu
     * </pre>
     *
     * @return 属性表；抓不到时返回空表
     */
    public static Map<String, String> capture(Module m, String token) {
        Entry e = ENTRIES.get(key(token));
        if (e != null && e.snapshotter != null) {
            try {
                Map<String, String> out = e.snapshotter.capture(m);
                return out == null ? Collections.emptyMap() : out;
            } catch (Throwable ignored) {}
        }
        return captureByGetters(m);
    }

    /**
     * 用反射扫描 public getter 抓属性。
     *
     * <p>只抓「无参、返回基本类型 / String」的 public 方法，
     * 且跳过 {@code getXxx}/{@code isXxx}/{@code forward}/{@code toString}
     * 这类通用方法。</p>
     */
    public static Map<String, String> captureByGetters(Module m) {
        Map<String, String> out = new LinkedHashMap<>();
        if (m == null) return out;
        try {
            Class<?> cls = m.getClass();
            for (Method meth : cls.getMethods()) {
                if (meth.getParameterCount() != 0) continue;
                if (Modifier.isStatic(meth.getModifiers())) continue;
                String name = meth.getName();
                if (name.equals("hashCode") || name.equals("toString")
                        || name.equals("getClass") || name.equals("forward")
                        || name.equals("equals") || name.equals("name")) continue;
                if (name.startsWith("get") && name.length() > 3) continue;
                if (name.startsWith("is") && name.length() > 2) continue;
                if (name.startsWith("set") || name.startsWith("options")) continue;

                Class<?> rt = meth.getReturnType();
                if (!rt.isPrimitive() && rt != String.class) continue;

                Object v;
                try {
                    meth.setAccessible(true);
                    v = meth.invoke(m);
                } catch (Throwable t) {
                    continue;
                }
                if (v == null) continue;
                if (rt == void.class) continue;
                if (rt == boolean.class || rt == Boolean.class) {
                    out.put(name, String.valueOf(v));
                } else if (rt == double.class || rt == Double.class
                        || rt == float.class || rt == Float.class) {
                    out.put(name, String.valueOf(v));
                } else if (rt == int.class || rt == Integer.class
                        || rt == long.class || rt == Long.class) {
                    out.put(name, String.valueOf(v));
                } else if (rt == String.class) {
                    out.put(name, String.valueOf(v));
                }
            }
        } catch (Throwable ignored) {}
        return out;
    }
}
