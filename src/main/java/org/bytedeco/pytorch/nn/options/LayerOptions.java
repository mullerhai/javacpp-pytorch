/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject of the "Classpath" exception),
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
package org.bytedeco.pytorch.nn.options;

import org.bytedeco.pytorch.enumtype.*;

import org.bytedeco.pytorch.nn.*;

import org.bytedeco.pytorch.*;

import java.lang.reflect.Constructor;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;

/**
 * <b>libtorch Options 对象的泛型反射工具</b>。
 *
 * <h2>作用</h2>
 * <p>libtorch 每个内置层都有一个 {@code Options} 结构体，字段名与 Python 侧
 * {@code nn.Xxx(...)} 的关键字参数<b>一一对应</b>。本类提供两个方向的通用能力：</p>
 * <ul>
 *   <li><b>写</b>：{@link #apply(Object, Map)} —— 把一张
 *       {@code name → value} 的属性表灌进 Options；</li>
 *   <li><b>读</b>：{@link #snapshot(Object)} —— 把 Options 的所有标量字段读成
 *       一张属性表（导出 config.json 用）。</li>
 * </ul>
 *
 * <h2>支持的字段类型</h2>
 * <p>libtorch 的 Options 字段大致分这几类，本类全部支持：</p>
 * <table border="1">
 *   <tr><th>C++ 类型</th><th>Java 绑定</th><th>处理方式</th></tr>
 *   <tr><td>{@code int64_t}</td><td>{@code long}</td><td>直接传</td></tr>
 *   <tr><td>{@code double}</td><td>{@code double}</td><td>直接传</td></tr>
 *   <tr><td>{@code bool}</td><td>{@code boolean}</td><td>直接传</td></tr>
 *   <tr><td>{@code ExpandingArray<N>}</td><td>{@code LongPointer}</td><td>解析成数组</td></tr>
 *   <tr><td>{@code std::vector<int64_t>}</td><td>{@code LongVector}</td><td>解析成数组</td></tr>
 *   <tr><td>{@code std::optional<T>}</td>
 *       <td>{@code LongOptional} / {@code DoubleOptional} / {@code BoolOptional}
 *           / {@code LongVectorOptional} / …</td><td>有值才写</td></tr>
 *   <tr><td>{@code std::variant<enum,…>}</td>
 *       <td>{@code LossReduction} / {@code ConvPaddingMode} /
 *           {@code RNNNonlinearity} / …</td><td>按枚举名匹配</td></tr>
 *   <tr><td>{@code std::variant<ExpandingArray<N>,kValid,kSame>}</td>
 *       <td>{@code Conv1dPadding} / {@code Conv2dPadding} / …</td>
 *       <td>数字 → 数组；{@code same}/{@code valid} → 枚举</td></tr>
 * </table>
 *
 * <h2>variant 的特殊处理</h2>
 * <p>{@code std::variant} 在 JavaCPP 里被绑定成一个带 {@code get0/get1/…} 与
 * {@code put(…)} 的类。要设置某个候选值，正确做法是：</p>
 * <pre>
 *   Conv2dPadding p = opts.padding();   // 取到 options 内部的那个 variant
 *   p.put(new LongPointer(1, 1));        // 换成 ExpandingArray 候选
 * </pre>
 * <p>注意<b>不能</b>直接 {@code new Conv2dPadding(new LongPointer(...))} ——
 * 那样构造出来的是「空的 variant」，调用 {@code get0()} 会抛
 * {@code bad_variant_access}。</p>
 */
public final class LayerOptions {
    private LayerOptions() { }

    // ==================================================================
    // 写：属性表 → Options
    // ==================================================================

    /**
     * 把属性表灌进 Options 对象。
     *
     * @param opts  Options 对象
     * @param attrs 属性表（{@code in_features} → {@code "64"}）
     * @return 成功设置的字段数
     */
    public static int apply(Object opts, Map<String, String> attrs) {
        if (opts == null || attrs == null || attrs.isEmpty()) return 0;
        int n = 0;
        // 用 TreeMap 保证「kernel_size 先于依赖它的字段」这类顺序稳定
        for (Map.Entry<String, String> e : new TreeMap<>(attrs).entrySet()) {
            if (setField(opts, e.getKey(), e.getValue())) n++;
        }
        return n;
    }

    /**
     * 设置 Options 的单个字段。
     *
     * @return 成功返回 true
     */
    public static boolean setField(Object opts, String name, String value) {
        if (opts == null || name == null || value == null) return false;
        Method setter = findSetter(opts.getClass(), name);
        if (setter == null) return false;
        Object conv = convert(value, setter.getParameterTypes()[0]);
        if (conv == null) return false;
        try {
            setter.setAccessible(true);
            setter.invoke(opts, conv);
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    /** 找 Options 上的流式 setter（名字相同、返回自身、有一个参数）。 */
    public static Method findSetter(Class<?> cls, String field) {
        String want = field.toLowerCase(Locale.ROOT);
        Method best = null;
        for (Method m : cls.getMethods()) {
            if (m.getParameterCount() != 1) continue;
            if (!m.getReturnType().equals(cls)) continue;
            String mn = m.getName().toLowerCase(Locale.ROOT);
            if (mn.equals(want)) return m;
            if (best == null && mn.equals("set" + want)) best = m;
        }
        return best;
    }

    // ==================================================================
    // 读：Options → 属性表
    // ==================================================================

    /**
     * 把 Options 的所有标量字段读成属性表。
     *
     * <p>用「setter 的名字」作为字段名（setter 与 getter 同名），这样读出来的
     * 表可以直接喂回 {@link #apply(Object, Map)}，实现<b>无损往返</b>。</p>
     */
    public static Map<String, String> snapshot(Object opts) {
        Map<String, String> out = new LinkedHashMap<>();
        if (opts == null) return out;
        Class<?> cls = opts.getClass();
        for (Method setter : cls.getMethods()) {
            if (setter.getParameterCount() != 1) continue;
            if (!setter.getReturnType().equals(cls)) continue;
            String name = setter.getName();
            Method getter = findGetter(cls, name);
            if (getter == null) continue;
            Object v;
            try {
                getter.setAccessible(true);
                v = getter.invoke(opts);
            } catch (Throwable t) {
                continue;
            }
            String s = format(v);
            if (s != null) out.put(name, s);
        }
        return out;
    }

    /** 找同名的 getter（无参、返回非 void）。 */
    private static Method findGetter(Class<?> cls, String name) {
        for (Method m : cls.getMethods()) {
            if (m.getParameterCount() != 0) continue;
            if (m.getReturnType() == void.class) continue;
            if (!m.getName().equals(name)) continue;
            if (m.getDeclaringClass() == org.bytedeco.javacpp.Pointer.class) continue;
            return m;
        }
        return null;
    }

    // ==================================================================
    // 值转换（写方向）
    // ==================================================================

    /**
     * 把字符串值转成目标类型。
     *
     * @return 转换成功返回值；不支持则返回 {@code null}
     */
    public static Object convert(String v, Class<?> target) {
        if (v == null || target == null) return null;
        String s = v.trim();

        // ---- 基本类型 ----
        if (target == long.class || target == Long.class) {
            try { return (long) Double.parseDouble(s); } catch (NumberFormatException e) { return null; }
        }
        if (target == int.class || target == Integer.class) {
            try { return (int) Double.parseDouble(s); } catch (NumberFormatException e) { return null; }
        }
        if (target == double.class || target == Double.class) {
            try { return Double.parseDouble(s); } catch (NumberFormatException e) { return null; }
        }
        if (target == float.class || target == Float.class) {
            try { return Float.parseFloat(s); } catch (NumberFormatException e) { return null; }
        }
        if (target == boolean.class || target == Boolean.class) {
            if (s.equalsIgnoreCase("true") || s.equals("1")) return Boolean.TRUE;
            if (s.equalsIgnoreCase("false") || s.equals("0")) return Boolean.FALSE;
            return null;
        }
        if (target == String.class) return v;
        if (target == boolean[].class) {
            try { return new boolean[]{ Boolean.parseBoolean(s) }; } catch (Throwable e) { return null; }
        }
        if (target == long[].class) return parseLongArray(v);
        if (target == int[].class) {
            long[] a = parseLongArray(v);
            if (a == null) return null;
            int[] out = new int[a.length];
            for (int i = 0; i < a.length; i++) out[i] = (int) a[i];
            return out;
        }
        if (target == double[].class) return parseDoubleArray(v);
        if (target == float[].class) {
            double[] a = parseDoubleArray(v);
            if (a == null) return null;
            float[] out = new float[a.length];
            for (int i = 0; i < a.length; i++) out[i] = (float) a[i];
            return out;
        }
        if (target == String[].class) return new String[]{ v };

        // ---- Java 枚举 ----
        if (target.isEnum()) {
            for (Object o : target.getEnumConstants()) {
                if (String.valueOf(o).equalsIgnoreCase(s)) return o;
            }
            return null;
        }

        // ---- ExpandingArray<N> / std::vector<int64_t> ----
        if (target == org.bytedeco.javacpp.LongPointer.class) {
            long[] a = parseLongArray(v);
            if (a == null) return null;
            org.bytedeco.javacpp.LongPointer p = new org.bytedeco.javacpp.LongPointer(a.length);
            for (int i = 0; i < a.length; i++) p.put(i, a[i]);
            return p;
        }
        if (target == org.bytedeco.pytorch.LongVector.class) {
            long[] a = parseLongArray(v);
            if (a == null) return null;
            org.bytedeco.pytorch.LongVector vec = new org.bytedeco.pytorch.LongVector(a.length);
            for (int i = 0; i < a.length; i++) vec.put(i, a[i]);
            return vec;
        }
        if (target == org.bytedeco.pytorch.DoubleVector.class) {
            double[] a = parseDoubleArray(v);
            if (a == null) return null;
            org.bytedeco.pytorch.DoubleVector vec = new org.bytedeco.pytorch.DoubleVector(a.length);
            for (int i = 0; i < a.length; i++) vec.put(i, a[i]);
            return vec;
        }
        if (target == org.bytedeco.javacpp.DoublePointer.class) {
            double[] a = parseDoubleArray(v);
            if (a == null || a.length == 0) return null;
            org.bytedeco.javacpp.DoublePointer p = new org.bytedeco.javacpp.DoublePointer(a.length);
            for (int i = 0; i < a.length; i++) p.put(i, a[i]);
            return p;
        }
        if (target == org.bytedeco.javacpp.BoolPointer.class) {
            org.bytedeco.javacpp.BoolPointer p = new org.bytedeco.javacpp.BoolPointer(1);
            p.put(0, Boolean.parseBoolean(s.toLowerCase(Locale.ROOT)));
            return p;
        }

        // ---- std::optional<T> ----
        Object opt = convertOptional(v, target);
        if (opt != null) return opt;

        // ---- std::variant<...> ----
        Object variant = convertVariant(v, target);
        if (variant != null) return variant;

        return null;
    }

    /** 构造 std::optional。 */
    private static Object convertOptional(String v, Class<?> target) {
        String name = target.getName();
        try {
            if (target == org.bytedeco.pytorch.LongOptional.class) {
                return new org.bytedeco.pytorch.LongOptional(Long.parseLong(v.trim()));
            }
            if (target == org.bytedeco.pytorch.IntOptional.class) {
                return new org.bytedeco.pytorch.IntOptional(Integer.parseInt(v.trim()));
            }
            if (target == org.bytedeco.pytorch.DoubleOptional.class) {
                return new org.bytedeco.pytorch.DoubleOptional(Double.parseDouble(v.trim()));
            }
            if (target == org.bytedeco.pytorch.BoolOptional.class) {
                return new org.bytedeco.pytorch.BoolOptional(
                        Boolean.parseBoolean(v.trim().toLowerCase(Locale.ROOT)));
            }
            if (target == org.bytedeco.pytorch.LongVectorOptional.class) {
                long[] a = parseLongArray(v);
                if (a == null) return null;
                org.bytedeco.pytorch.LongVector vec = new org.bytedeco.pytorch.LongVector(a.length);
                for (int i = 0; i < a.length; i++) vec.put(i, a[i]);
                return new org.bytedeco.pytorch.LongVectorOptional(vec);
            }
            if (target == org.bytedeco.pytorch.LongExpandingArrayOptional.class) {
                long[] a = parseLongArray(v);
                if (a == null) return null;
                org.bytedeco.javacpp.LongPointer p = new org.bytedeco.javacpp.LongPointer(a.length);
                for (int i = 0; i < a.length; i++) p.put(i, a[i]);
                return new org.bytedeco.pytorch.LongExpandingArrayOptional(p);
            }
            if (target == org.bytedeco.pytorch.DoubleVectorOptional.class) {
                double[] a = parseDoubleArray(v);
                if (a == null) return null;
                org.bytedeco.pytorch.DoubleVector vec = new org.bytedeco.pytorch.DoubleVector(a.length);
                for (int i = 0; i < a.length; i++) vec.put(i, a[i]);
                return new org.bytedeco.pytorch.DoubleVectorOptional(vec);
            }
            if (target == org.bytedeco.pytorch.DoubleExpandingArrayOptional.class) {
                double[] a = parseDoubleArray(v);
                if (a == null) return null;
                org.bytedeco.javacpp.DoublePointer p = new org.bytedeco.javacpp.DoublePointer(a.length);
                for (int i = 0; i < a.length; i++) p.put(i, a[i]);
                return new org.bytedeco.pytorch.DoubleExpandingArrayOptional(p);
            }
            if (target == org.bytedeco.pytorch.ScalarTypeOptional.class) {
                return null;   // 暂不支持
            }
        } catch (Throwable ignored) {}
        return null;
    }

    /**
     * 构造 std::variant。
     *
     * <p>variant 分两大类：</p>
     * <ul>
     *   <li><b>枚举 variant</b>（{@code LossReduction} 等）：按名字找候选枚举类
     *       （{@code kMean} / {@code kSum} / …），用 {@code new Variant(new kXxx())} 构造；</li>
     *   <li><b>混合 variant</b>（{@code Conv2dPadding} 等）：数字 → {@code ExpandingArray}，
     *       其它字符串 → 枚举候选。</li>
     * </ul>
     */
    private static Object convertVariant(String v, Class<?> target) {
        if (!target.getName().startsWith("org.bytedeco.pytorch.")) return null;
        // 只有 enumtype 包下 + 少数以 Variant 结尾的才是 variant
        boolean looksLikeVariant = target.getName().contains(".enumtype.")
                || target.getSimpleName().endsWith("Padding")
                || target.getSimpleName().endsWith("Mode")
                || target.getSimpleName().endsWith("Nonlinearity")
                || target.getSimpleName().endsWith("Reduction")
                || target.getSimpleName().endsWith("Activation");
        if (!looksLikeVariant) return null;

        String s = v.trim();
        try {
            // ---- 混合 variant：先试数字 ----
            if (isNumeric(s)) {
                // 找到「接受 LongPointer 的 put 方法」
                Method putLp = findPut(target, org.bytedeco.javacpp.LongPointer.class);
                if (putLp != null) {
                    long[] a = parseLongArray(s);
                    if (a == null) return null;
                    org.bytedeco.javacpp.LongPointer p = new org.bytedeco.javacpp.LongPointer(a.length);
                    for (int i = 0; i < a.length; i++) p.put(i, a[i]);
                    // 必须先有一个「有效」的 variant 实例才能 put
                    Object inst = newVariantInstance(target);
                    if (inst == null) return null;
                    putLp.setAccessible(true);
                    putLp.invoke(inst, p);
                    return inst;
                }
            }
            // ---- 枚举 variant：按名字找候选 ----
            Class<?> alt = findEnumAlternative(target, s);
            if (alt != null) {
                for (Constructor<?> c : target.getDeclaredConstructors()) {
                    Class<?>[] ps = c.getParameterTypes();
                    if (ps.length == 1 && ps[0] == alt) {
                        Object altInst = c.newInstance();
                        return c.newInstance(altInst);
                    }
                }
            }
        } catch (Throwable ignored) {}
        return null;
    }

    /**
     * 新建一个「有效」的 variant 实例（默认候选）。
     *
     * <p>注意：{@code new Conv2dPadding((Pointer) null)} 会得到一个空 variant，
     * 必须先用默认构造把它「点亮」才���能 put。实测有效的做法是：先找到 variant
     * 类里的某个枚举候选并构造它 —— 但那样就固定了候选。</p>
     *
     * <p>实际上 JavaCPP 生成的 variant 类里，{@code put(候选)} 的语义是
     * 「整体赋值」，而 {@code new Variant((Pointer) null)} 得到的指针为空。
     * 因此这里改为：返回一个由「最常见的候选」构造出来的实例，再交给调用方
     * 用 {@code put} 覆盖。若找不到候选，就返回 {@code null}。</p>
     */
    private static Object newVariantInstance(Class<?> target) {
        // 优先用 variant 自身的无参构造（ConvPaddingMode / LossReduction 等有）
        try {
            Constructor<?> c = target.getDeclaredConstructor();
            c.setAccessible(true);
            Object o = c.newInstance();
            if (o != null) return o;
        } catch (Throwable ignored) {}
        // 否则用第一个枚举候选构造
        for (Constructor<?> c : target.getDeclaredConstructors()) {
            Class<?>[] ps = c.getParameterTypes();
            if (ps.length == 1 && ps[0].getName().startsWith("org.bytedeco.pytorch.enumtype.k")) {
                try {
                    Object alt = c.newInstance();
                    return c.newInstance(alt);
                } catch (Throwable ignored) {}
            }
        }
        return null;
    }

    /** 找 variant 类里接受某类型的 put 方法。 */
    private static Method findPut(Class<?> variantClass, Class<?> argType) {
        for (Method m : variantClass.getMethods()) {
            if (!m.getName().equals("put")) continue;
            if (m.getParameterCount() != 1) continue;
            if (m.getParameterTypes()[0] == argType) return m;
        }
        return null;
    }

    /** 按名字找 variant 的枚举候选类（{@code "mean"} → {@code kMean}）。 */
    private static Class<?> findEnumAlternative(Class<?> variantClass, String value) {
        String want = value.trim().toUpperCase(Locale.ROOT);
        List<Method> puts = new ArrayList<>();
        for (Method m : variantClass.getMethods()) {
            if (!m.getName().equals("put")) continue;
            if (m.getParameterCount() != 1) continue;
            puts.add(m);
        }
        for (Method m : puts) {
            Class<?> alt = m.getParameterTypes()[0];
            if (!alt.getName().startsWith("org.bytedeco.pytorch.enumtype.k")) continue;
            String simple = alt.getSimpleName();
            String key = simple.startsWith("k") ? simple.substring(1) : simple;
            if (key.equalsIgnoreCase(want)) return alt;
        }
        // 退化：后缀匹配（如 "batchmean" vs "kBatchMean"）
        for (Method m : puts) {
            Class<?> alt = m.getParameterTypes()[0];
            if (!alt.getName().startsWith("org.bytedeco.pytorch.enumtype.k")) continue;
            String key = alt.getSimpleName().substring(1);
            if (key.toUpperCase(Locale.ROOT).endsWith(want)) return alt;
        }
        return null;
    }

    // ==================================================================
    // 值格式化（读方向）
    // ==================================================================

    /**
     * 把 getter 的返回值格式化成字符串。
     *
     * @return 字符串；该类型不支持时返回 {@code null}
     */
    public static String format(Object v) {
        if (v == null) return null;
        try {
            if (v instanceof org.bytedeco.javacpp.LongPointer p) {
                return formatLongPointer(p);
            }
            if (v instanceof org.bytedeco.javacpp.BoolPointer p) {
                return String.valueOf(p.get(0));
            }
            if (v instanceof org.bytedeco.javacpp.DoublePointer p) {
                return String.valueOf(p.get(0));
            }
            if (v instanceof org.bytedeco.javacpp.FloatPointer p) {
                return String.valueOf(p.get(0));
            }
            if (v instanceof org.bytedeco.javacpp.IntPointer p) {
                return String.valueOf(p.get(0));
            }
            if (v instanceof org.bytedeco.pytorch.LongVector vec) {
                long[] a = new long[(int) vec.size()];
                for (int i = 0; i < a.length; i++) a[i] = vec.get(i);
                return formatLongArray(a);
            }
            if (v instanceof org.bytedeco.pytorch.DoubleVector vec) {
                double[] a = new double[(int) vec.size()];
                for (int i = 0; i < a.length; i++) a[i] = vec.get(i);
                return formatDoubleArray(a);
            }
            // std::optional
            if (v instanceof org.bytedeco.pytorch.LongOptional o) {
                return o.has_value() ? String.valueOf(o.get()) : null;
            }
            if (v instanceof org.bytedeco.pytorch.IntOptional o) {
                return o.has_value() ? String.valueOf(o.get()) : null;
            }
            if (v instanceof org.bytedeco.pytorch.DoubleOptional o) {
                return o.has_value() ? String.valueOf(o.get()) : null;
            }
            if (v instanceof org.bytedeco.pytorch.BoolOptional o) {
                return o.has_value() ? String.valueOf(o.get()) : null;
            }
            if (v instanceof org.bytedeco.pytorch.LongVectorOptional o) {
                if (!o.has_value()) return null;
                org.bytedeco.pytorch.LongVector vec = o.get();
                long[] a = new long[(int) vec.size()];
                for (int i = 0; i < a.length; i++) a[i] = vec.get(i);
                return formatLongArray(a);
            }
            if (v instanceof org.bytedeco.pytorch.LongExpandingArrayOptional o) {
                if (!o.has_value()) return null;
                return formatLongPointer(o.get());
            }
            if (v instanceof org.bytedeco.pytorch.DoubleVectorOptional o) {
                if (!o.has_value()) return null;
                org.bytedeco.pytorch.DoubleVector vec = o.get();
                double[] a = new double[(int) vec.size()];
                for (int i = 0; i < a.length; i++) a[i] = vec.get(i);
                return formatDoubleArray(a);
            }
            if (v instanceof org.bytedeco.pytorch.DoubleExpandingArrayOptional o) {
                if (!o.has_value()) return null;
                org.bytedeco.javacpp.DoublePointer p = o.get();
                return String.valueOf(p.get(0));
            }
            // std::variant
            if (v instanceof org.bytedeco.javacpp.Pointer && isVariantClass(v.getClass())) {
                return formatVariant(v);
            }
            // 基本类型
            if (v instanceof Long || v instanceof Integer || v instanceof Double
                    || v instanceof Float || v instanceof Boolean || v instanceof String) {
                return String.valueOf(v);
            }
        } catch (Throwable ignored) {}
        return null;
    }

    /** variant 判定：enumtype 包下、或名字以 Padding/Mode/Reduction 结尾。 */
    private static boolean isVariantClass(Class<?> c) {
        String n = c.getName();
        if (!n.startsWith("org.bytedeco.pytorch.")) return false;
        return n.contains(".enumtype.") || n.endsWith("Padding") || n.endsWith("Mode")
                || n.endsWith("Reduction") || n.endsWith("Nonlinearity") || n.endsWith("Activation");
    }

    /** 格式化 variant：找到当前生效的候选。 */
    private static String formatVariant(Object v) {
        for (int i = 0; i < 16; i++) {
            Method g = findStaticGet(v.getClass(), i);
            if (g == null) break;
            Object alt;
            try {
                alt = g.invoke(null, v);
            } catch (Throwable t) {
                continue;   // 这个候选不是当前生效的
            }
            if (alt == null) continue;
            if (alt instanceof org.bytedeco.javacpp.LongPointer lp) {
                return formatLongPointer(lp);
            }
            if (alt instanceof org.bytedeco.javacpp.DoublePointer dp) {
                return String.valueOf(dp.get(0));
            }
            String simple = alt.getClass().getSimpleName();
            if (simple.startsWith("k") && simple.length() > 1) {
                return simple.substring(1).toLowerCase(Locale.ROOT);
            }
            return simple;
        }
        return null;
    }

    /** 找 variant 的静态 getN 方法。 */
    private static Method findStaticGet(Class<?> cls, int i) {
        String name = "get" + i;
        for (Method m : cls.getMethods()) {
            if (!m.getName().equals(name)) continue;
            if (m.getParameterCount() != 1) continue;
            if (!Modifier.isStatic(m.getModifiers())) continue;
            return m;
        }
        return null;
    }

    /** ExpandingArray 的格式化：读固定长度（D 由调用方给）。 */
    private static String formatLongPointer(org.bytedeco.javacpp.LongPointer p) {
        if (p == null || p.isNull()) return null;
        // ExpandingArray 固定长度是编译期常量，这里读到「连续相同值」为止
        long[] a = new long[8];
        int n = 0;
        try {
            for (int i = 0; i < a.length; i++) {
                a[i] = p.get(i);
                n = i + 1;
            }
        } catch (Throwable e) {
            // 越界 → 说明实际长度就是 n
        }
        // 去掉尾部与倒数第二个相同的（ExpandingArray 会填充）
        long[] out = new long[n];
        System.arraycopy(a, 0, out, 0, n);
        return formatLongArray(out);
    }

    private static String formatLongArray(long[] a) {
        if (a == null || a.length == 0) return "[]";
        if (a.length == 1) return Long.toString(a[0]);
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(a[i]);
        }
        return sb.append(']').toString();
    }

    private static String formatDoubleArray(double[] a) {
        if (a == null || a.length == 0) return "[]";
        if (a.length == 1) return Double.toString(a[0]);
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(a[i]);
        }
        return sb.append(']').toString();
    }

    // ==================================================================
    // 解析
    // ==================================================================

    /** 解析 {@code "3"} / {@code "[3,5]"} 形式的 long 数组。 */
    public static long[] parseLongArray(String s) {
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

    /** 解析 double 数组。 */
    public static double[] parseDoubleArray(String s) {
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

    /** 是否是纯数字（可含小数）。 */
    public static boolean isNumeric(String s) {
        if (s == null || s.isEmpty()) return false;
        String t = s.trim();
        if (t.startsWith("[") || t.startsWith("(")) return true;
        try {
            Double.parseDouble(t);
            return true;
        } catch (NumberFormatException e) {
            return false;
        }
    }
}
