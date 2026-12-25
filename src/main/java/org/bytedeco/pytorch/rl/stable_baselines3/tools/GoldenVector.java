/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.tools;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;

/**
 * 黄金参考向量（Golden Vectors）的读取与比对工具。
 *
 * <p><b>用途。</b>这是"一比一复刻"的<b>客观证明</b>：</p>
 * <ol>
 *   <li>Python 侧用上游 SB3 源码跑 {@code tools/gen_sb3_golden.py}，
 *       生成一组固定输入 → 固定输出的向量；</li>
 *   <li>Java 侧加载同一组输入，用自己的实现算输出；</li>
 *   <li>逐元素比对，容差 {@code 1e-5}。</li>
 * </ol>
 *
 * <p><b>为什么只测确定性前向。</b>
 * Python 的 {@code numpy.random.RandomState} 和 Java 的 {@code java.util.Random}
 * 序列不同，<b>无法</b>逐元素比对随机采样的结果。
 * 所以：</p>
 * <ul>
 *   <li>分布层（sample/log_prob/entropy）用<b>固定 logits + 固定动作</b>测
 *       —— 这部分是确定性的；</li>
 *   <li>训练过程用<b>统计量</b>测（reward 曲线相关性、参数均值）。</li>
 * </ul>
 */
public final class GoldenVector {

    private GoldenVector() {}

    /**
     * 比对两组浮点数组。
     *
     * @param expected Python 侧的期望值
     * @param actual   Java 侧的实际值
     * @param tol      容差
     * @param label    用于报错信息
     * @throws AssertionError 不匹配时抛出，并指出最大误差的位置
     */
    public static void assertClose(float[] expected, float[] actual, float tol, String label) {
        if (expected == null || actual == null) {
            throw new AssertionError(label + ": null array (expected="
                    + (expected == null ? "null" : expected.length)
                    + ", actual=" + (actual == null ? "null" : actual.length) + ")");
        }
        if (expected.length != actual.length) {
            throw new AssertionError(label + ": length mismatch, expected " + expected.length
                    + " but got " + actual.length);
        }
        float maxErr = 0f;
        int maxIdx = -1;
        for (int i = 0; i < expected.length; i++) {
            float err = Math.abs(expected[i] - actual[i]);
            if (err > maxErr) {
                maxErr = err;
                maxIdx = i;
            }
        }
        if (maxErr > tol) {
            throw new AssertionError(String.format(
                    "%s: mismatch, max abs error = %.3e at index %d (tol %.1e)%n"
                            + "  expected[%d] = %.8f%n  actual  [%d] = %.8f%n"
                            + "  (n=%d)",
                    label, maxErr, maxIdx, tol,
                    maxIdx, expected[maxIdx], maxIdx, actual[maxIdx], expected.length));
        }
    }

    /**
     * 比对嵌套的二维数组（行优先展开）。
     *
     * @param expected 期望值
     * @param actual   实际值
     * @param tol      容差
     * @param label    标签
     */
    public static void assertClose2D(float[][] expected, float[][] actual, float tol, String label) {
        float[] e = flatten(expected);
        float[] a = flatten(actual);
        assertClose(e, a, tol, label);
    }

    /**
     * 展平嵌套数组。
     *
     * @param data 嵌套数组
     * @return 展平结果
     */
    public static float[] flatten(float[][] data) {
        if (data == null) {
            return new float[0];
        }
        int n = 0;
        for (float[] row : data) {
            n += row == null ? 0 : row.length;
        }
        float[] out = new float[n];
        int k = 0;
        for (float[] row : data) {
            if (row == null) continue;
            for (float v : row) {
                out[k++] = v;
            }
        }
        return out;
    }

    /**
     * 把张量转成二维数组。
     *
     * @param t 张量
     * @return 二维数组
     */
    public static float[][] to2D(Tensor t) {
        if (t == null || t.isNull()) {
            return new float[0][];
        }
        long rows = t.size(0);
        long cols = t.dim() > 1 ? t.size(1) : 1;
        float[] flat = Utils.tensorToFloatArray(t.detach().reshape(new long[]{rows * cols}));
        float[][] out = new float[(int) rows][];
        for (int r = 0; r < rows; r++) {
            out[r] = new float[(int) cols];
            System.arraycopy(flat, r * (int) cols, out[r], 0, (int) cols);
        }
        return out;
    }

    /**
     * Read a golden vector from the JSON file.
     *
     * <p>★ Correctness note ★ — the original implementation used a plain
     * {@code json.indexOf("\"" + key + "\"")}, which finds the <b>first
     * occurrence anywhere</b> in the document, not the top-level key.  The
     * golden file nests the vectors by module, so e.g. {@code "log_prob"}
     * appears first inside {@code "squashed_gaussian"} (a flat 1-D array),
     * and the 2-D {@code "log_prob"} of another module was never reached.
     * The result was a silently empty array and a wall of bogus
     * "length mismatch" failures.
     *
     * <p>This implementation walks the JSON structurally: it descends into
     * the top-level object, and when it finds the requested key it parses
     * the value as either a flat array or an array of arrays.</p>
     *
     * @param path the file path
     * @param key  the top-level key
     * @return the parsed array; {@code null} when the key is absent
     * @throws IOException if the file cannot be read
     */
    public static float[][] read2D(Path path, String key) throws IOException {
        String json = new String(Files.readAllBytes(path), StandardCharsets.UTF_8);
        return parseTopLevel2D(json, key);
    }

    /**
     * Read a golden vector from a <b>named section</b> of the JSON file.
     *
     * <p>The golden file is grouped by module:
     * <pre>{@code
     * {
     *   "squashed_gaussian": { "mean_actions": [...], "log_prob": [...] },
     *   "categorical":       { "logits": [...],      "probs": [...] },
     *   ...
     * }
     * }</pre>
     * so the vectors must be looked up <em>inside</em> their section —
     * a plain top-level search would find the wrong (or no) entry.</p>
     *
     * @param path   the file path
     * @param section the section (module) name
     * @param key    the key inside the section
     * @return the parsed array, or {@code null} when either is absent
     * @throws IOException if the file cannot be read
     */
    public static float[][] read2D(Path path, String section, String key) throws IOException {
        String json = new String(Files.readAllBytes(path), StandardCharsets.UTF_8);
        String[] parts = key.split("\\.");
        if (parts.length == 1) {
            return parseSection2D(json, section, key);
        }
        // The path may name a *nested object* ("state_dict.policy_net.0.weight")
        // or a *flat key inside* a nested object ("state_dict.policy_net.0.weight"
        // where `state_dict` is the only nesting level and the rest of the
        // dotted path is a literal key).  Try the shortest nesting first and
        // fall back to treating the remainder as a literal member name.
        for (int depth = 1; depth < parts.length; depth++) {
            String leaf = String.join(".", java.util.Arrays.copyOfRange(parts, depth, parts.length));
            int rootOpen = json.indexOf('{');
            if (rootOpen < 0) {
                return null;
            }
            int objStart = locateSectionValueStart(json, section);
            if (objStart < 0) {
                return null;
            }
            for (int p = 0; p < depth; p++) {
                objStart = findMemberObjectStart(json, objStart, parts[p]);
                if (objStart < 0) {
                    break;
                }
            }
            if (objStart < 0) {
                continue;
            }
            float[][] r = parseObjectMember2D(json, objStart, leaf);
            if (r != null) {
                return r;
            }
        }
        return null;
    }

    /**
     * Find the index of a section's value inside the root object.
     *
     * @param json the JSON text
     * @param section the section name
     * @return the index of the section's value, or {@code -1}
     */
    private static int locateSectionValueStart(String json, String section) {
        int rootOpen = json.indexOf('{');
        if (rootOpen < 0) {
            return -1;
        }
        int i = rootOpen + 1;
        while (i < json.length()) {
            i = skipWhitespace(json, i);
            if (i >= json.length() || json.charAt(i) == '}') {
                return -1;
            }
            if (json.charAt(i) != '"') {
                i++;
                continue;
            }
            int keyEnd = json.indexOf('"', i + 1);
            if (keyEnd < 0) {
                return -1;
            }
            String name = json.substring(i + 1, keyEnd);
            int colon = json.indexOf(':', keyEnd);
            if (colon < 0) {
                return -1;
            }
            int valueStart = skipWhitespace(json, colon + 1);
            if (name.equals(section)) {
                return valueStart;
            }
            i = skipValue(json, valueStart);
        }
        return -1;
    }

    /**
     * Find the start of a named member's value inside a JSON object.
     *
     * @param json the JSON text
     * @param objectStart the index of the object's '{'
     * @param member the member name
     * @return the index of the member's value, or {@code -1}
     */
    private static int findMemberObjectStart(String json, int objectStart, String member) {
        if (objectStart >= json.length() || json.charAt(objectStart) != '{') {
            return -1;
        }
        int i = objectStart + 1;
        while (i < json.length()) {
            i = skipWhitespace(json, i);
            if (i >= json.length() || json.charAt(i) == '}') {
                return -1;
            }
            if (json.charAt(i) != '"') {
                i++;
                continue;
            }
            int keyEnd = json.indexOf('"', i + 1);
            if (keyEnd < 0) {
                return -1;
            }
            String name = json.substring(i + 1, keyEnd);
            int colon = json.indexOf(':', keyEnd);
            if (colon < 0) {
                return -1;
            }
            int valueStart = skipWhitespace(json, colon + 1);
            if (name.equals(member)) {
                return valueStart;
            }
            i = skipValue(json, valueStart);
        }
        return -1;
    }

    /**
     * Find a section in the root object and parse one of its keys.
     *
     * @param json the JSON text
     * @param section the section name
     * @param key the key inside the section
     * @return the parsed array, or {@code null}
     */
    private static float[][] parseSection2D(String json, String section, String key) {
        int rootOpen = json.indexOf('{');
        if (rootOpen < 0) {
            return null;
        }
        int i = rootOpen + 1;
        while (i < json.length()) {
            i = skipWhitespace(json, i);
            if (i >= json.length() || json.charAt(i) == '}') {
                return null;
            }
            if (json.charAt(i) != '"') {
                i++;
                continue;
            }
            int keyEnd = json.indexOf('"', i + 1);
            if (keyEnd < 0) {
                return null;
            }
            String name = json.substring(i + 1, keyEnd);
            int colon = json.indexOf(':', keyEnd);
            if (colon < 0) {
                return null;
            }
            int valueStart = skipWhitespace(json, colon + 1);
            if (name.equals(section)) {
                return parseObjectMember2D(json, valueStart, key);
            }
            i = skipValue(json, valueStart);
        }
        return null;
    }

    /**
     * Parse a key inside a JSON object.
     *
     * @param json the JSON text
     * @param objectStart the index of the object's '{'
     * @param key the member name
     * @return the parsed array, or {@code null}
     */
    private static float[][] parseObjectMember2D(String json, int objectStart, String key) {
        if (objectStart >= json.length() || json.charAt(objectStart) != '{') {
            return null;
        }
        int i = objectStart + 1;
        while (i < json.length()) {
            i = skipWhitespace(json, i);
            if (i >= json.length() || json.charAt(i) == '}') {
                return null;
            }
            if (json.charAt(i) != '"') {
                i++;
                continue;
            }
            int keyEnd = json.indexOf('"', i + 1);
            if (keyEnd < 0) {
                return null;
            }
            String name = json.substring(i + 1, keyEnd);
            int colon = json.indexOf(':', keyEnd);
            if (colon < 0) {
                return null;
            }
            int valueStart = skipWhitespace(json, colon + 1);
            if (name.equals(key)) {
                return parseValue2D(json, valueStart);
            }
            i = skipValue(json, valueStart);
        }
        return null;
    }

    /**
     * Find a top-level key in a JSON object and parse its value.
     *
     * @param json the JSON text
     * @param key  the top-level key
     * @return the parsed array, or {@code null}
     */
    private static float[][] parseTopLevel2D(String json, String key) {
        // Locate the start of the root object.
        int rootOpen = json.indexOf('{');
        if (rootOpen < 0) {
            return null;
        }
        int i = rootOpen + 1;
        while (i < json.length()) {
            i = skipWhitespace(json, i);
            if (i >= json.length() || json.charAt(i) == '}') {
                return null;
            }
            if (json.charAt(i) != '"') {
                i++;
                continue;
            }
            int keyEnd = json.indexOf('"', i + 1);
            if (keyEnd < 0) {
                return null;
            }
            String name = json.substring(i + 1, keyEnd);
            int colon = json.indexOf(':', keyEnd);
            if (colon < 0) {
                return null;
            }
            int valueStart = skipWhitespace(json, colon + 1);
            if (name.equals(key)) {
                return parseValue2D(json, valueStart);
            }
            // Skip this value entirely so nested keys are never matched.
            i = skipValue(json, valueStart);
        }
        return null;
    }

    /** Skip whitespace and return the new position. */
    private static int skipWhitespace(String json, int i) {
        while (i < json.length() && Character.isWhitespace(json.charAt(i))) {
            i++;
        }
        return i;
    }

    /**
     * Skip over a JSON value, returning the index just past it.
     *
     * @param json the JSON text
     * @param start the index of the first character of the value
     * @return the index just past the value
     */
    private static int skipValue(String json, int start) {
        int i = start;
        if (i >= json.length()) {
            return i;
        }
        char c = json.charAt(i);
        if (c == '"') {
            i++;
            while (i < json.length()) {
                if (json.charAt(i) == '\\') {
                    i += 2;
                    continue;
                }
                if (json.charAt(i) == '"') {
                    return i + 1;
                }
                i++;
            }
            return i;
        }
        if (c == '{' || c == '[') {
            int depth = 0;
            boolean inString = false;
            while (i < json.length()) {
                char d = json.charAt(i);
                if (inString) {
                    if (d == '\\') {
                        i += 2;
                        continue;
                    }
                    if (d == '"') {
                        inString = false;
                    }
                } else if (d == '"') {
                    inString = true;
                } else if (d == '{' || d == '[') {
                    depth++;
                } else if (d == '}' || d == ']') {
                    depth--;
                    if (depth == 0) {
                        return i + 1;
                    }
                }
                i++;
            }
            return i;
        }
        // A scalar: run to the next comma or closing brace.
        while (i < json.length() && json.charAt(i) != ',' && json.charAt(i) != '}') {
            i++;
        }
        return i;
    }

    /**
     * Parse a JSON value that is either a flat array of numbers or an array
     * of arrays of numbers.
     *
     * @param json the JSON text
     * @param start the index of the first character of the value
     * @return the parsed array, or {@code null} when the value is not an array
     */
    private static float[][] parseValue2D(String json, int start) {
        if (start >= json.length() || json.charAt(start) != '[') {
            return null;
        }
        // Find the matching close bracket.
        int depth = 0;
        int end = -1;
        for (int i = start; i < json.length(); i++) {
            char c = json.charAt(i);
            if (c == '[') {
                depth++;
            } else if (c == ']') {
                depth--;
                if (depth == 0) {
                    end = i;
                    break;
                }
            }
        }
        if (end < 0) {
            return null;
        }
        String body = json.substring(start + 1, end);

        // A flat array of numbers -> a single row.
        if (body.indexOf('[') < 0) {
            float[] flat = parseFloats(body);
            return flat.length == 0 ? new float[0][] : new float[][]{flat};
        }

        List<float[]> rows = new ArrayList<>();
        int i = 0;
        while (i < body.length()) {
            int rowOpen = body.indexOf('[', i);
            if (rowOpen < 0) {
                break;
            }
            int rowClose = body.indexOf(']', rowOpen);
            if (rowClose < 0) {
                break;
            }
            String rowBody = body.substring(rowOpen + 1, rowClose);
            rows.add(parseFloats(rowBody));
            i = rowClose + 1;
        }
        return rows.toArray(new float[0][]);
    }

    /**
     * 解析逗号分隔的数字列表。
     *
     * @param body 数字列表文本
     * @return 解析结果
     */
    public static float[] parseFloats(String body) {
        List<Float> out = new ArrayList<>();
        int i = 0;
        while (i < body.length()) {
            char c = body.charAt(i);
            if (c == '-' || c == '+' || c == '.' || (c >= '0' && c <= '9')
                    || c == 'e' || c == 'E') {
                int start = i;
                while (i < body.length()) {
                    char d = body.charAt(i);
                    if (d == '-' || d == '+' || d == '.' || (d >= '0' && d <= '9')
                            || d == 'e' || d == 'E') {
                        i++;
                    } else {
                        break;
                    }
                }
                try {
                    out.add(Float.parseFloat(body.substring(start, i)));
                } catch (NumberFormatException ignored) {
                    // 跳过无法解析的片段
                }
            } else {
                i++;
            }
        }
        float[] arr = new float[out.size()];
        for (int k = 0; k < arr.length; k++) {
            arr[k] = out.get(k);
        }
        return arr;
    }

    /**
     * 黄金向量文件的默认路径。
     *
     * @return {@code docs/sb3/golden/sb3_golden.json} 的路径
     */
    public static Path defaultPath() {
        return Paths.get("docs", "sb3", "golden", "sb3_golden.json");
    }
}
