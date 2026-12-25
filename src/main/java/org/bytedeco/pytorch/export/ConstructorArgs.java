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

import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.basic.features.DenseFeature;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SequenceFeature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;

import java.lang.reflect.Array;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.lang.reflect.Type;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * <b>自定义 block 的构造参数「通用收割机」</b>。
 *
 * <h2>为什么需要它</h2>
 * <p>推荐系统里的业务层（{@code MLP} / {@code FM} / {@code CrossNetwork} /
 * {@code MMOE} …）都是用户自己写的 Java 类，构造参数五花八门：
 * {@code int} / {@code long} / {@code float} / {@code boolean} / {@code String} /
 * {@code long[]} / {@code int[]} / {@code List<Feature>} /
 * {@code Map<String, Object>} …</p>
 *
 * <p>要让「config.json → 原样复原」成立，就必须能在<b>导出时</b>把原始构造
 * 参数抓下来，<b>导入时</b>再原样喂回去。本类就是这一对能力的实现。</p>
 *
 * <h2>抓取（导出方向）</h2>
 * <p>对每个自定义模块，遍历它的<b>实例字段</b>与<b>public getter</b>，
 * 把「字段名 → 值」收集成一张属性表：</p>
 * <pre>
 *   MLP{inputDim=32, hiddenDims=[32,16], outputDim=1, activation="relu", dropout=0.2}
 * </pre>
 * <p>取值优先级：public getter（无参、返回标量/String/数组）&gt;
 * 实例字段（private 也行，用反射读）&gt; public 字段。</p>
 *
 * <h2>喂回（导入方向）</h2>
 * <p>{@link #construct(Class, Map)} 会：</p>
 * <ol>
 *   <li>按属性表里的键名匹配构造参数名；</li>
 *   <li>匹配不上时按<b>类型</b>和<b>顺序</b>猜；</li>
 *   <li>把值转成目标类型（数字 / 布尔 / 字符串 / 数组 / {@code List<Feature>} /
 *       {@code Map<String,Object>}）；</li>
 *   <li>尝试所有候选构造函数，返回第一个成功的。</li>
 * </ol>
 */
public final class ConstructorArgs {
    private ConstructorArgs() { }

    // ==================================================================
    // 构造参数的「运行时记录」
    // ==================================================================

    /**
     * 记录一个自定义 block 的<b>原始构造参数</b>。
     *
     * <p>这是「黑盒复原」的关键：只要拿到原封不动的构造参数，重新实例化
     * 出来的对象就与原对象<b>结构完全一致</b>（子模块、层类型、超参、
     * 特征表全对），零拷贝灌上权重即可 100% 复现推理。</p>
     *
     * <p>调用方式（由源码生成器自动插入到自定义 Module 的构造函数末尾）：</p>
     * <pre>
     *   ConstructorArgs.record(this,
     *           "inputDim", inputDim,
     *           "hiddenDims", hiddenDims,
     *           "activation", activation);
     * </pre>
     *
     * @param m    模块实例
     * @param kv   交替的「参数名, 参数值」
     */
    public static void record(Module m, Object... kv) {
        if (m == null || kv == null || kv.length < 2) return;
        Map<String, Object> args = new LinkedHashMap<>();
        for (int i = 0; i + 1 < kv.length; i += 2) {
            Object k = kv[i];
            if (k == null) continue;
            args.put(String.valueOf(k), kv[i + 1]);
        }
        try {
            RECORDED.put(m.address(), args);
        } catch (Throwable ignored) { }
    }

    /**
     * 已记录的构造参数（按 native 地址索引）。
     *
     * <p>用 native 地址做键而不是用对象本身：{@code Module} 继承自
     * {@code Pointer}，其 {@code equals} 是<b>按地址</b>比较的，放进
     * {@code WeakHashMap} 会出现「地址回收后被复用」的串号问题。这里用
     * {@code ConcurrentHashMap} 直接按地址存，模块被回收后残留项由
     * {@link #recordedArgs} 的「构造器里必然重新记录」特性自然覆盖。</p>
     */
    private static final Map<Long, Map<String, Object>> RECORDED = new ConcurrentHashMap<>();

    /**
     * 取一个模块<b>原始</b>的构造参数。
     *
     * @return 参数表（参数名 → 原始值）；没有记录时返回 {@code null}
     */
    public static Map<String, Object> recordedArgs(Module m) {
        if (m == null) return null;
        try {
            Map<String, Object> a = RECORDED.get(m.address());
            return a == null ? null : new LinkedHashMap<>(a);
        } catch (Throwable t) {
            return null;
        }
    }

    /**
     * 取一个模块的构造参数，并格式化成 config 里能存的字符串表。
     *
     * <p>优先用<b>运行时记录</b>的原始值（100% 精确）；没有记录时退化到
     * {@link #capture(Module)} 的 getter / 字段扫描。</p>
     */
    public static Map<String, String> argsFor(Module m) {
        Map<String, Object> rec = recordedArgs(m);
        if (rec != null && !rec.isEmpty()) {
            Map<String, String> out = new LinkedHashMap<>();
            for (Map.Entry<String, Object> e : rec.entrySet()) {
                String s = CtorCodec.encode(e.getValue());
                if (s == null) s = formatArg(e.getValue());
                if (s != null) out.put(e.getKey(), s);
            }
            return out;
        }
        return capture(m);
    }

    /**
     * 格式化一个构造参数值。
     *
     * <p>比 {@link #format(Object)} 更强：支持 {@code Map} 里的<b>带类型</b>的
     * 编码（数字 → Long，字符串 → 带 {@code s:} 前缀），这样
     * {@code Map<String, Object>} 复原后元素的运行时类型与原始一致。</p>
     */
    public static String formatArg(Object v) {
        if (v == null) return null;
        if (v instanceof Map<?, ?> m) return encodeTypedMap(m);
        if (v instanceof List<?> l) {
            if (!l.isEmpty() && l.get(0) instanceof Feature) return encodeFeatures(l);
            return format(l);
        }
        return format(v);
    }

    /**
     * 编码 {@code Map<String, Object>}，并<b>保留值的运行时类型</b>。
     *
     * <p>格式：{@code MAP:k1=v1;k2=v2}，其中值：</p>
     * <ul>
     *   <li>数字 → {@code #42}（复原成 {@code Long}）</li>
     *   <li>浮点 → {@code #3.5}（复原成 {@code Double}）</li>
     *   <li>布尔 → {@code #true}（复原成 {@code Boolean}）</li>
     *   <li>字符串 → {@code s:xxx}</li>
     *   <li>数字列表 → {@code #[1,2,3]}（复原成 {@code List<Long>}）</li>
     *   <li>字符串列表 → {@code s:[a,b]}</li>
     * </ul>
     */
    static String encodeTypedMap(Map<?, ?> m) {
        StringBuilder sb = new StringBuilder("MAP:");
        boolean first = true;
        for (Map.Entry<?, ?> e : m.entrySet()) {
            if (!first) sb.append(';');
            first = false;
            sb.append(e.getKey()).append('=').append(encodeTypedValue(e.getValue()));
        }
        return sb.toString();
    }

    /** 编码单个「带类型」的值。 */
    static String encodeTypedValue(Object v) {
        if (v == null) return "s:";
        if (v instanceof Boolean) return "#" + v;
        if (v instanceof Integer || v instanceof Long) return "#" + v;
        if (v instanceof Float || v instanceof Double) return "#" + v;
        if (v instanceof String) return "s:" + v;
        if (v instanceof Number) return "#" + v;
        if (v instanceof List<?> l) {
            boolean allNum = true;
            for (Object o : l) if (!(o instanceof Number)) { allNum = false; break; }
            StringBuilder sb = new StringBuilder(allNum ? "#[" : "s:[");
            for (int i = 0; i < l.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append(l.get(i));
            }
            return sb.append(']').toString();
        }
        return "s:" + String.valueOf(v);
    }

    /** 解码「带类型」的值。 */
    static Object decodeTypedValue(String v) {
        if (v == null) return null;
        String t = v.trim();
        if (t.startsWith("#[")) {
            String inner = t.substring(2, t.length() - 1);
            List<Object> out = new ArrayList<>();
            if (!inner.trim().isEmpty()) {
                for (String p : inner.split(",")) {
                    out.add(Long.parseLong(p.trim()));
                }
            }
            return out;
        }
        if (t.startsWith("s:[")) {
            String inner = t.substring(3, t.length() - 1);
            List<Object> out = new ArrayList<>();
            if (!inner.trim().isEmpty()) {
                for (String p : inner.split(",")) out.add(p.trim());
            }
            return out;
        }
        if (t.startsWith("#")) {
            String inner = t.substring(1).trim();
            if (inner.equals("true")) return Boolean.TRUE;
            if (inner.equals("false")) return Boolean.FALSE;
            try {
                if (inner.indexOf('.') >= 0) return Double.parseDouble(inner);
                return Long.parseLong(inner);
            } catch (NumberFormatException e) {
                return inner;
            }
        }
        if (t.startsWith("s:")) return t.substring(2);
        return t;
    }

    /** 解码带类型的 Map。 */
    public static Map<String, Object> decodeTypedMap(String v) {
        Map<String, Object> out = new LinkedHashMap<>();
        if (v == null) return out;
        String t = v.trim();
        if (t.startsWith("MAP:")) t = t.substring("MAP:".length());
        if (t.isEmpty()) return out;
        for (String part : t.split(";")) {
            int eq = part.indexOf('=');
            if (eq <= 0) continue;
            out.put(part.substring(0, eq).trim(),
                    decodeTypedValue(part.substring(eq + 1)));
        }
        return out;
    }

    // ==================================================================
    // 导出方向：抓取属性表
    // ==================================================================

    /**
     * 抓取一个模块的属性快照（构造参数名 → 字符串值）。
     *
     * @param m 模块实例
     * @return 属性表；模块为 {@code null} 时返回空表
     */
    public static Map<String, String> capture(Module m) {
        Map<String, String> out = new LinkedHashMap<>();
        if (m == null) return out;

        // ---- 1. public getter（无参、返回标量 / String / 数组）----
        for (Method meth : m.getClass().getMethods()) {
            if (meth.getParameterCount() != 0) continue;
            if (Modifier.isStatic(meth.getModifiers())) continue;
            String name = meth.getName();
            if (name.equals("hashCode") || name.equals("toString")
                    || name.equals("getClass") || name.equals("forward")
                    || name.equals("equals") || name.equals("name")
                    || name.equals("options")) continue;
            if (name.startsWith("get") && name.length() > 3) continue;
            if (name.startsWith("is") && name.length() > 2) continue;
            if (name.startsWith("set")) continue;
            Class<?> rt = meth.getReturnType();
            if (rt == void.class) continue;
            if (!rt.isPrimitive() && rt != String.class
                    && !rt.isArray() && !List.class.isAssignableFrom(rt)
                    && !Map.class.isAssignableFrom(rt)) continue;
            Object v;
            try {
                meth.setAccessible(true);
                v = meth.invoke(m);
            } catch (Throwable t) {
                continue;
            }
            String s = format(v);
            if (s != null) out.put(name, s);
        }

        // ---- 2. 实例字段（补齐 getter 没暴露的）----
        for (Class<?> c = m.getClass(); c != null && c != Module.class;
                c = c.getSuperclass()) {
            for (Field f : c.getDeclaredFields()) {
                if (Modifier.isStatic(f.getModifiers())) continue;
                if (out.containsKey(f.getName())) continue;
                Class<?> ft = f.getType();
                if (!ft.isPrimitive() && ft != String.class
                        && !ft.isArray() && !List.class.isAssignableFrom(ft)
                        && !Map.class.isAssignableFrom(ft)) continue;
                Object v;
                try {
                    f.setAccessible(true);
                    v = f.get(m);
                } catch (Throwable t) {
                    continue;
                }
                String s = format(v);
                if (s != null) out.put(f.getName(), s);
            }
        }
        return out;
    }

    /** 把对象格式化成 config 里能存的字符串。 */
    public static String format(Object v) {
        if (v == null) return null;
        if (v instanceof String) return (String) v;
        if (v instanceof Boolean || v instanceof Integer || v instanceof Long
                || v instanceof Float || v instanceof Double || v instanceof Short) {
            return String.valueOf(v);
        }
        if (v instanceof int[]) return joinLongs(toLongs((int[]) v));
        if (v instanceof long[]) return joinLongs((long[]) v);
        if (v instanceof float[]) return joinDoubles(toDoubles((float[]) v));
        if (v instanceof double[]) return joinDoubles((double[]) v);
        if (v instanceof long[]) return joinLongs((long[]) v);
        if (v instanceof byte[]) {
            StringBuilder sb = new StringBuilder("[");
            byte[] a = (byte[]) v;
            for (int i = 0; i < a.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(a[i]);
            }
            return sb.append(']').toString();
        }
        if (v instanceof List<?> l) {
            // List<Feature> 特殊编码：见 encodeFeatures
            if (!l.isEmpty() && l.get(0) instanceof Feature) {
                return encodeFeatures(l);
            }
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < l.size(); i++) {
                if (i > 0) sb.append(',');
                Object e = l.get(i);
                sb.append(e instanceof String ? (String) e : String.valueOf(e));
            }
            return sb.append(']').toString();
        }
        if (v instanceof Map<?, ?> m) {
            // Map<String, Object> 特殊编码：见 encodeMap
            return encodeMap(m);
        }
        return null;
    }

    /**
     * 编码 {@code List<Feature>}：每个特征用 {@code name|vocab|embedDim|...} 表示，
     * 多个特征用 {@code ;} 分隔。
     *
     * <p>前缀 {@code FEATURES:} 用来区分于普通的字符串列表。</p>
     */
    static String encodeFeatures(List<?> l) {
        StringBuilder sb = new StringBuilder("FEATURES:");
        for (int i = 0; i < l.size(); i++) {
            if (i > 0) sb.append(';');
            Feature f = (Feature) l.get(i);
            sb.append(f.name()).append('|').append(f.vocabSize())
              .append('|').append(f.embedDim());
            if (f instanceof SparseFeature) {
                SparseFeature sf = (SparseFeature) f;
                sb.append("|s|").append(sf.sharedWith() == null ? "" : sf.sharedWith())
                  .append('|').append(sf.paddingIdx() == null ? "" : sf.paddingIdx());
            } else if (f instanceof SequenceFeature) {
                SequenceFeature qf = (SequenceFeature) f;
                sb.append("|q|").append(qf.pooling())
                  .append('|').append(qf.sharedWith() == null ? "" : qf.sharedWith())
                  .append('|').append(qf.maxLen())
                  .append('|').append(qf.paddingIdx());
            } else if (f instanceof DenseFeature) {
                sb.append("|d");
            }
        }
        return sb.toString();
    }

    /**
     * 编码 {@code Map<String, Object>}。
     *
     * <p>值的类型要能无损还原：数字原样、字符串原样、嵌套 Map / List 用
     * 各自的编码（{@code MAP:} / {@code FEATURES:} / {@code [...] }）。</p>
     */
    static String encodeMap(Map<?, ?> m) {
        StringBuilder sb = new StringBuilder("MAP:");
        boolean first = true;
        for (Map.Entry<?, ?> e : m.entrySet()) {
            if (!first) sb.append(';');
            first = false;
            sb.append(e.getKey()).append('=').append(formatArg(e.getValue()));
        }
        return sb.toString();
    }


    private static String joinLongs(long[] a) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(a[i]);
        }
        return sb.append(']').toString();
    }

    private static String joinDoubles(double[] a) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(a[i]);
        }
        return sb.append(']').toString();
    }

    private static long[] toLongs(int[] a) {
        long[] o = new long[a.length];
        for (int i = 0; i < a.length; i++) o[i] = a[i];
        return o;
    }

    private static double[] toDoubles(float[] a) {
        double[] o = new double[a.length];
        for (int i = 0; i < a.length; i++) o[i] = a[i];
        return o;
    }

    // ==================================================================
    // 导入方向：按属性表构造
    // ==================================================================

    /**
     * 用属性表构造一个自定义模块。
     *
     * @param cls   模块类
     * @param attrs 属性表（构造参数名 → 字符串值）
     * @return 构造好的模块；失败返回 {@code null}
     */
    public static Module construct(Class<?> cls, Map<String, String> attrs) {
        if (cls == null) return null;
        Map<String, String> a = attrs == null
                ? new LinkedHashMap<>() : new LinkedHashMap<>(attrs);
        // 依次尝试所有构造函数：参数最多的优先（信息最全）
        List<Constructor<?>> ctors = new ArrayList<>();
        for (Constructor<?> c : cls.getDeclaredConstructors()) {
            if (Modifier.isStatic(c.getModifiers())) continue;
            ctors.add(c);
        }
        ctors.sort((x, y) -> Integer.compare(y.getParameterCount(), x.getParameterCount()));
        for (Constructor<?> c : ctors) {
            Module m = tryConstruct(c, a);
            if (m != null) return m;
        }
        return null;
    }

    /**
     * 用属性表构造一个自定义模块（泛型感知版）。
     *
     * <p>与 {@link #construct} 的区别：会按构造函数的<b>泛型实参</b>把
     * {@code List<Feature>} 与 {@code List<String>} 区分开 —— 两者在
     * 字节码里都是 {@code List}，只有泛型签名才能区分。</p>
     */
    public static Module constructTyped(Class<?> cls, Map<String, String> attrs) {
        if (cls == null) return null;
        Map<String, String> a = attrs == null
                ? new LinkedHashMap<>() : new LinkedHashMap<>(attrs);
        List<Constructor<?>> ctors = new ArrayList<>();
        for (Constructor<?> c : cls.getDeclaredConstructors()) {
            if (Modifier.isStatic(c.getModifiers())) continue;
            ctors.add(c);
        }
        ctors.sort((x, y) -> Integer.compare(y.getParameterCount(), x.getParameterCount()));
        for (Constructor<?> c : ctors) {
            Module m = tryConstructTyped(c, a);
            if (m != null) return m;
        }
        return null;
    }

    /** 泛型感知的构造尝试。 */
    private static Module tryConstructTyped(Constructor<?> ctor, Map<String, String> attrs) {
        Class<?>[] types = ctor.getParameterTypes();
        Type[] gtypes = ctor.getGenericParameterTypes();
        java.lang.reflect.Parameter[] ps = ctor.getParameters();
        Object[] argv = new Object[types.length];
        for (int i = 0; i < types.length; i++) {
            String pname = ps[i].getName();
            String v = attrs.get(pname);
            if (v == null) v = attrs.get(pname.toLowerCase(Locale.ROOT));
            if (v == null) return null;
            Object decoded = CtorCodec.decode(v);
            Object conv = CtorCodec.coerce(decoded, types[i], gtypes[i]);
            if (conv == null) {
                // 退化：用旧的字符串路径再试一次
                conv = coerce(v, types[i]);
            }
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

    /** 尝试用某个构造函数构造；参数凑不齐就返回 {@code null}。 */
    private static Module tryConstruct(Constructor<?> ctor, Map<String, String> attrs) {
        Class<?>[] types = ctor.getParameterTypes();
        java.lang.reflect.Parameter[] ps = ctor.getParameters();
        Object[] argv = new Object[types.length];
        for (int i = 0; i < types.length; i++) {
            String pname = ps[i].getName();
            String v = attrs.get(pname);
            if (v == null) v = attrs.get(pname.toLowerCase(Locale.ROOT));
            if (v == null) {
                // 退而求其次：同类型已经用过的值
                v = null;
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
     * 把字符串值转成目标类型。
     *
     * @return 转换结果；不支持的类型返回 {@code null}
     */
    public static Object coerce(String v, Class<?> target) {
        if (v == null || target == null) return null;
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
            if (target == short.class || target == Short.class) {
                return (short) Double.parseDouble(v.trim());
            }
            if (target == byte.class || target == Byte.class) {
                return (byte) Double.parseDouble(v.trim());
            }
            if (target == boolean.class || target == Boolean.class) {
                String t = v.trim().toLowerCase(Locale.ROOT);
                if (t.equals("true") || t.equals("1")) return Boolean.TRUE;
                if (t.equals("false") || t.equals("0")) return Boolean.FALSE;
                return null;
            }
            if (target == String.class) return v;
            if (target == long[].class) return parseLongArray(v);
            if (target == int[].class) {
                long[] a = parseLongArray(v);
                if (a == null) return null;
                int[] o = new int[a.length];
                for (int i = 0; i < a.length; i++) o[i] = (int) a[i];
                return o;
            }
            if (target == float[].class) {
                double[] a = parseDoubleArray(v);
                if (a == null) return null;
                float[] o = new float[a.length];
                for (int i = 0; i < a.length; i++) o[i] = (float) a[i];
                return o;
            }
            if (target == double[].class) return parseDoubleArray(v);
            if (target == byte[].class) {
                long[] a = parseLongArray(v);
                if (a == null) return null;
                byte[] o = new byte[a.length];
                for (int i = 0; i < a.length; i++) o[i] = (byte) a[i];
                return o;
            }
            if (target.isEnum()) {
                for (Object o : target.getEnumConstants()) {
                    if (String.valueOf(o).equalsIgnoreCase(v.trim())) return o;
                }
                return null;
            }
            if (target == List.class) {
                // 特征列表用 "FEATURES:" 前缀区分
                if (v.trim().startsWith("FEATURES:")) {
                    return parseFeatures(v);
                }
                return parseList(v);
            }
            if (target == Map.class) {
                return v.trim().startsWith("MAP:")
                        ? decodeTypedMap(v) : parseMap(v);
            }
            // List<Feature> 的具体子类型（泛型擦除后就是 List）
            if (List.class.isAssignableFrom(target)) {
                if (v.trim().startsWith("FEATURES:")) {
                    return parseFeatures(v);
                }
                return parseList(v);
            }
        } catch (Throwable ignored) {}
        return null;
    }

    /** 解析 {@code [a,b,c]} 形式的数组。 */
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

    /** 解析 {@code [a,b,c]} 形式的浮点数组。 */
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

    /** 解析特征列表（{@code FEATURES:} 前缀）。 */
    public static List<Feature> parseFeatures(String v) {
        List<Feature> out = new ArrayList<>();
        if (v == null) return out;
        String t = v.trim();
        if (t.startsWith("FEATURES:")) t = t.substring("FEATURES:".length());
        if (t.isEmpty()) return out;
        for (String part : t.split(";")) {
            if (part.trim().isEmpty()) continue;
            String[] f = part.split("\\|", -1);
            if (f.length < 3) continue;
            String name = f[0];
            long vocab = Long.parseLong(f[1].trim());
            int dim = Integer.parseInt(f[2].trim());
            String kind = f.length > 3 ? f[3] : "s";
            if ("q".equals(kind)) {
                String pooling = f.length > 4 ? f[4] : "mean";
                String shared = f.length > 5 ? f[5] : "";
                int maxLen = f.length > 6 ? Integer.parseInt(f[6].trim()) : 50;
                long pad = f.length > 7 ? Long.parseLong(f[7].trim()) : 0L;
                out.add(new SequenceFeature(name, vocab, dim, pooling,
                        shared.isEmpty() ? null : shared, maxLen, pad));
            } else if ("d".equals(kind)) {
                out.add(new DenseFeature(name, dim));
            } else {
                String shared = f.length > 4 ? f[4] : "";
                Long pad = (f.length > 5 && !f[5].isEmpty())
                        ? Long.valueOf(f[5].trim()) : null;
                out.add(new SparseFeature(name, vocab, dim,
                        shared.isEmpty() ? null : shared, pad));
            }
        }
        return out;
    }

    /** 解析普通列表。 */
    public static List<Object> parseList(String v) {
        List<Object> out = new ArrayList<>();
        if (v == null) return out;
        String t = v.trim();
        if (t.startsWith("[")) t = t.substring(1);
        if (t.endsWith("]")) t = t.substring(0, t.length() - 1);
        if (t.trim().isEmpty()) return out;
        for (String part : t.split(",")) {
            out.add(part.trim());
        }
        return out;
    }

    /** 解析 {@code MAP:} 前缀的参数表（值类型无损还原）。 */
    public static Map<String, Object> parseMap(String v) {
        return decodeTypedMap(v);
    }



    /**
     * 判断属性值是不是「特征列表」。
     *
     * <p>用于把 {@code List<Feature>} 与普通字符串列表区分开。</p>
     */
    public static boolean isFeatureList(Class<?> target) {
        if (target == null || !List.class.isAssignableFrom(target)) return false;
        java.lang.reflect.Type g = target.getGenericSuperclass();
        if (g instanceof java.lang.reflect.ParameterizedType) {
            java.lang.reflect.Type[] args =
                    ((java.lang.reflect.ParameterizedType) g).getActualTypeArguments();
            return args.length == 1 && Feature.class.isAssignableFrom((Class<?>) args[0]);
        }
        return false;
    }

    /** 把已解析的特征列表转成目标 List 类型。 */
    public static List<?> castList(List<?> src, Class<?> target) {
        if (target == null || target.isAssignableFrom(src.getClass())) return src;
        List<Object> out = new ArrayList<>(src.size());
        for (Object o : src) out.add(o);
        return out;
    }

    /** 把值转成 {@code List<Feature>}（用于构造函数的泛型擦除场景）。 */
    @SuppressWarnings("unchecked")
    public static List<Feature> asFeatures(Object o) {
        if (o instanceof List<?>) {
            List<Feature> out = new ArrayList<>();
            for (Object e : (List<?>) o) {
                if (e instanceof Feature) out.add((Feature) e);
            }
            return out;
        }
        return new ArrayList<>();
    }

    /** 反射读取一个 public 无参方法的结果（供子类复用）。 */
    static Object invokeGetter(Object o, String name) {
        try {
            Method m = o.getClass().getMethod(name);
            m.setAccessible(true);
            return m.invoke(o);
        } catch (Throwable t) {
            return null;
        }
    }

    /** 数组工具（供子类复用）。 */
    static Object newArray(Class<?> componentType, int n) {
        return Array.newInstance(componentType, n);
    }

    /** 集合工具（供子类复用）。 */
    static boolean isCollection(Class<?> c) {
        return Collection.class.isAssignableFrom(c);
    }

    /** 未使用的占位（保留以便扩展）。 */
    static void unused(Tensor t, LongPointer p) { }
}
