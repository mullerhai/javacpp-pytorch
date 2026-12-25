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
import org.bytedeco.pytorch.recommend.basic.features.DenseFeature;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SequenceFeature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;

import java.lang.reflect.Array;
import java.lang.reflect.ParameterizedType;
import java.lang.reflect.Type;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>构造参数值的「无损编解码器」</b>。
 *
 * <h2>为什么不用简单的 "k=v,k=v" 字符串</h2>
 * <p>构造参数里有很多「本身带分隔符」的值：{@code hiddenDims=[256,128]}、
 * {@code expertParams={dims=[8,8], activation="relu"}}、
 * {@code features=[user|1000|8|s||, item|200|8|s||]}。
 * 用逗号分隔的字符串编码会把这���值切坏，导致复原时参数错位。</p>
 *
 * <h2>编码格式</h2>
 * <p>每个值一个「带类型前缀」的记号，自带边界，因此可���任意嵌套：</p>
 * <pre>
 *   ~              null
 *   b:true         boolean
 *   n:123          整数
 *   d:0.25         浮点
 *   s:text         字符串（转义 \ ; , = : ）
 *   e:NAME         枚举
 *   f:...          特征列表（name|vocab|dim|kind|... ; ...）
 *   m:k=v;k=v      Map（值递归编码）
 *   l:v1,v2        List（元素递归编码）
 * </pre>
 *
 * <p>还原时按构造函数的<b>真实参数类型</b>（含泛型实参）把解码出来的
 * 通用对象再转成目标类型：{@code List<Feature>} / {@code long[]} /
 * {@code Map<String,Object>} / 枚举 / …，保证复原出来的对象与原始对象
 * <b>运行时类型完全一致</b>。</p>
 */
public final class CtorCodec {
    private CtorCodec() { }

    // ==================================================================
    // 编码
    // ==================================================================

    /**
     * 编码一个构造参数值。
     *
     * @return 编码后的字符串；{@code null} 表示「不支持的类型」
     */
    public static String encode(Object v) {
        if (v == null) return "~";
        if (v instanceof Boolean) return "b:" + v;
        if (v instanceof Integer || v instanceof Long || v instanceof Short
                || v instanceof Byte) {
            return "n:" + v;
        }
        if (v instanceof Float || v instanceof Double) {
            return "d:" + v;
        }
        if (v instanceof String) return "s:" + escape((String) v);
        if (v instanceof Enum<?>) return "e:" + ((Enum<?>) v).name();
        if (v instanceof Feature) return "f:" + encodeFeatures((List<?>) java.util.Collections.singletonList(v));
        if (v instanceof Map<?, ?>) return encodeMap((Map<?, ?>) v);
        if (v instanceof List<?>) {
            List<?> l = (List<?>) v;
            if (!l.isEmpty() && l.get(0) instanceof Feature) {
                return "f:" + encodeFeatures(l);
            }
            return encodeList(l);
        }
        if (v.getClass().isArray()) {
            int n = Array.getLength(v);
            List<Object> l = new ArrayList<>(n);
            for (int i = 0; i < n; i++) l.add(Array.get(v, i));
            return encodeList(l);
        }
        return null;
    }

    /** 编码 Map。 */
    static String encodeMap(Map<?, ?> m) {
        StringBuilder sb = new StringBuilder("m:");
        boolean first = true;
        for (Map.Entry<?, ?> e : m.entrySet()) {
            if (!first) sb.append(';');
            first = false;
            sb.append(escape(String.valueOf(e.getKey()))).append('=');
            String v = encode(e.getValue());
            sb.append(v == null ? "~" : v);
        }
        return sb.toString();
    }

    /** 编码 List。 */
    static String encodeList(List<?> l) {
        StringBuilder sb = new StringBuilder("l:");
        boolean first = true;
        for (Object o : l) {
            if (!first) sb.append(',');
            first = false;
            String v = encode(o);
            sb.append(v == null ? "~" : v);
        }
        return sb.toString();
    }

    /** 编码 {@code List<Feature>}（复用 {@link ConstructorArgs} 的特征编码）。 */
    static String encodeFeatures(List<?> l) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < l.size(); i++) {
            if (i > 0) sb.append(';');
            Feature f = (Feature) l.get(i);
            sb.append(f.name()).append('|').append(f.vocabSize()).append('|').append(f.embedDim());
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

    /** 转义字符串里的分隔符。 */
    static String escape(String s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder(s.length() + 8);
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '\\': sb.append("\\\\"); break;
                case ';':  sb.append("\\;");  break;
                case ',':  sb.append("\\,");  break;
                case '=':  sb.append("\\=");  break;
                case ':':  sb.append("\\:");  break;
                default:   sb.append(c);
            }
        }
        return sb.toString();
    }

    /** 反转义。 */
    static String unescape(String s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && i + 1 < s.length()) {
                i++;
                sb.append(s.charAt(i));
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    // ==================================================================
    // 解码
    // ==================================================================

    /**
     * 解码一个构造参数值，得到「通用」Java 对象。
     *
     * @return Long / Double / Boolean / String / List&lt;Object&gt; /
     *         Map&lt;String,Object&gt; / List&lt;Feature&gt; / null
     */
    public static Object decode(String s) {
        if (s == null) return null;
        String t = s.trim();
        if (t.isEmpty()) return null;
        if (t.equals("~")) return null;
        char tag = t.charAt(0);
        // 记号是「单字符标签 + 冒号」，所以要跳过 2 个字符
        String rest = t.length() > 1 && t.charAt(1) == ':' ? t.substring(2) : t.substring(1);
        switch (tag) {
            case 'b': return Boolean.valueOf(rest);
            case 'n': {
                try { return Long.valueOf(rest.trim()); } catch (NumberFormatException e) { return null; }
            }
            case 'd': {
                try { return Double.valueOf(rest.trim()); } catch (NumberFormatException e) { return null; }
            }
            case 's': return unescape(rest);
            case 'e': return rest;
            case 'f': return decodeFeatures(rest);
            case 'm': return decodeMap(rest);
            case 'l': return decodeList(rest);
            default:  return unescape(t);
        }
    }

    /** 解码 Map。 */
    static Map<String, Object> decodeMap(String s) {
        Map<String, Object> out = new LinkedHashMap<>();
        for (String part : splitEscaped(s, ';')) {
            if (part.isEmpty()) continue;
            int eq = indexOfEscaped(part, '=');
            if (eq < 0) continue;
            out.put(unescape(part.substring(0, eq)), decode(part.substring(eq + 1)));
        }
        return out;
    }

    /** 解码 List。 */
    static List<Object> decodeList(String s) {
        List<Object> out = new ArrayList<>();
        for (String part : splitEscaped(s, ',')) {
            if (part.isEmpty()) continue;
            out.add(decode(part));
        }
        return out;
    }

    /** 解码特征列表。 */
    static List<Feature> decodeFeatures(String s) {
        List<Feature> out = new ArrayList<>();
        if (s == null || s.trim().isEmpty()) return out;
        for (String part : s.split(";")) {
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

    /** 按未转义的分隔符切分。 */
    static List<String> splitEscaped(String s, char sep) {
        List<String> out = new ArrayList<>();
        if (s == null || s.isEmpty()) return out;
        StringBuilder cur = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && i + 1 < s.length()) {
                cur.append(c).append(s.charAt(++i));
            } else if (c == sep) {
                out.add(cur.toString());
                cur.setLength(0);
            } else {
                cur.append(c);
            }
        }
        out.add(cur.toString());
        return out;
    }

    /** 找未转义的分隔符位置。 */
    static int indexOfEscaped(String s, char sep) {
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\') { i++; continue; }
            if (c == sep) return i;
        }
        return -1;
    }

    // ==================================================================
    // 按目标类型转换
    // ==================================================================

    /**
     * 把解码出来的通用对象转成构造函数的参数类型。
     *
     * @param v        解码后的通用对象
     * @param target   参数的原始类型（{@code Class}）
     * @param generic  参数的泛型类型（{@code Type}），用于区分
     *                 {@code List<Feature>} 与 {@code List<String>}
     * @return 转换结果；无法转换时返回 {@code null}
     */
    public static Object coerce(Object v, Class<?> target, Type generic) {
        if (target == null) return null;
        if (target.isPrimitive()) {
            if (target == boolean.class) {
                if (v == null) return Boolean.FALSE;
                if (v instanceof Boolean) return v;
                if (v instanceof Number) return ((Number) v).intValue() != 0;
                return null;
            }
            if (v == null) return null;
            if (!(v instanceof Number)) return null;
            Number n = (Number) v;
            if (target == int.class) return n.intValue();
            if (target == long.class) return n.longValue();
            if (target == float.class) return n.floatValue();
            if (target == double.class) return n.doubleValue();
            if (target == short.class) return n.shortValue();
            if (target == byte.class) return n.byteValue();
            return null;
        }
        if (target == String.class) return v == null ? null : String.valueOf(v);
        if (target == Boolean.class || target == boolean.class) {
            if (v instanceof Boolean) return v;
            return null;
        }
        if (target == Integer.class) return v instanceof Number ? ((Number) v).intValue() : null;
        if (target == Long.class) return v instanceof Number ? ((Number) v).longValue() : null;
        if (target == Float.class) return v instanceof Number ? ((Number) v).floatValue() : null;
        if (target == Double.class) return v instanceof Number ? ((Number) v).doubleValue() : null;
        if (target == Short.class) return v instanceof Number ? ((Number) v).shortValue() : null;
        if (target.isEnum()) {
            String name = v instanceof String ? (String) v : String.valueOf(v);
            for (Object o : target.getEnumConstants()) {
                if (String.valueOf(o).equalsIgnoreCase(name)) return o;
            }
            return null;
        }
        if (target.isArray()) {
            if (!(v instanceof List<?>)) return null;
            Class<?> comp = target.getComponentType();
            List<?> l = (List<?>) v;
            Object arr = Array.newInstance(comp, l.size());
            for (int i = 0; i < l.size(); i++) {
                Object e = coerce(l.get(i), comp, null);
                if (e == null && l.get(i) != null) return null;
                Array.set(arr, i, e);
            }
            return arr;
        }
        if (target == Map.class || Map.class.isAssignableFrom(target)) {
            if (!(v instanceof Map<?, ?>)) return null;
            return v;
        }
        if (List.class.isAssignableFrom(target)) {
            if (!(v instanceof List<?>)) return null;
            List<?> l = (List<?>) v;
            // 目标是 List<Feature>（含 List<? extends Feature>）
            if (wantsFeatures(generic)) {
                List<Feature> fs = new ArrayList<>(l.size());
                for (Object o : l) {
                    if (!(o instanceof Feature)) return null;
                    fs.add((Feature) o);
                }
                return fs;
            }
            return l;
        }
        // 其它：直接给
        return v;
    }

    /** 判断泛型实参是不是 {@code Feature}（含 {@code ? extends Feature}）。 */
    static boolean wantsFeatures(Type generic) {
        if (!(generic instanceof ParameterizedType)) return false;
        Type[] args = ((ParameterizedType) generic).getActualTypeArguments();
        if (args.length != 1) return false;
        Type a = args[0];
        if (a instanceof Class<?>) return Feature.class.isAssignableFrom((Class<?>) a);
        if (a instanceof ParameterizedType) {
            Type raw = ((ParameterizedType) a).getRawType();
            return raw instanceof Class<?> && Feature.class.isAssignableFrom((Class<?>) raw);
        }
        if (a instanceof java.lang.reflect.WildcardType) {
            for (Type b : ((java.lang.reflect.WildcardType) a).getUpperBounds()) {
                if (b instanceof Class<?> && Feature.class.isAssignableFrom((Class<?>) b)) return true;
            }
        }
        return false;
    }

    /** 便于调试：把参数表打印成可读形式。 */
    public static String pretty(Map<String, String> args) {
        if (args == null || args.isEmpty()) return "{}";
        StringBuilder sb = new StringBuilder("{");
        boolean first = true;
        for (Map.Entry<String, String> e : args.entrySet()) {
            if (!first) sb.append(", ");
            first = false;
            sb.append(e.getKey()).append('=').append(e.getValue());
        }
        return sb.append('}').toString();
    }

    /** 便于调试：数组 → List。 */
    static List<Object> toList(Object arr) {
        if (arr == null) return null;
        int n = Array.getLength(arr);
        List<Object> l = new ArrayList<>(n);
        for (int i = 0; i < n; i++) l.add(Array.get(arr, i));
        return l;
    }

    /** 便于调试：List → 字符串数组。 */
    static String[] toStringArray(List<?> l) {
        if (l == null) return new String[0];
        String[] out = new String[l.size()];
        for (int i = 0; i < l.size(); i++) out[i] = String.valueOf(l.get(i));
        return Arrays.copyOf(out, out.length);
    }
}
