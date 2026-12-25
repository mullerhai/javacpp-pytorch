/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.onnx;
import org.bytedeco.pytorch.nn.options.*;

/**
 * 动态维度的符号名与取值范围 —— 对齐 Python 的 {@code torch.export.Dim}。
 *
 * <p>Python 侧：
 * <pre>{@code
 * from torch.export import Dim
 *
 * batch = Dim("batch", min=1, max=64)
 * seq   = Dim("seq",   min=1, max=512)
 *
 * torch.onnx.export(
 *     model, (x,), "net.onnx",
 *     dynamic_shapes={"input": {0: batch}, "output": {0: batch}},
 *     opset_version=18,
 * )
 * }</pre>
 *
 * <p>Java 侧等价写法：
 * <pre>{@code
 * Dim batch = Dim.of("batch", 1, 64);
 * Dim seq   = Dim.of("seq", 1, 512);
 *
 * Exports.onnx(model, new Tensor[]{x}, new File("net.onnx"),
 *     new Exports.Options()
 *         .opsetVersion(18)
 *         .dynamicShapes(DynamicShapes.of("input", 0, batch))
 *         .dynamicShapes(DynamicShapes.of("output", 0, batch)));
 * }</pre>
 *
 * <p><b>语义</b>：{@code min} / {@code max} 是该维在运行期允许的范围
 * （对应 Python 的 {@code min} / {@code max}）。ONNX 的形状表示本身
 * 只有「具体值」或「符号名」两种，因此 {@link #getName()} 会作为
 * ONNX {@code dim_param} 写进图里；{@code min} / {@code max} 作为
 * <b>元信息</b>保留，供导出报告（{@code report=True}）输出，
 * 并可用于 {@code verify=True} 时的形状合法性检查。</p>
 *
 * @see DynamicShapes
 * @see ExportOptions
 */
public final class Dim implements Comparable<Dim> {

    /** 符号维度名（写进 ONNX 的 {@code dim_param}）。 */
    private final String name;

    /** 最小值（含）。{@code null} 表示不限。 */
    private final Long min;

    /** 最大值（含）。{@code null} 表示不限。 */
    private final Long max;

    private Dim(String name, Long min, Long max) {
        this.name = name;
        this.min = min;
        this.max = max;
    }

    // ------------------------------------------------------------------
    // 工厂方法
    // ------------------------------------------------------------------

    /**
     * 创建一个有名字、有范围的动态维度。
     *
     * @param name 符号名（不能为空）
     * @param min  最小值（含）；传 {@code null} 表示不限
     * @param max  最大值（含）；传 {@code null} 表示不限
     * @return 动态维度
     */
    public static Dim of(String name, Long min, Long max) {
        if (name == null || name.isEmpty()) {
            throw new IllegalArgumentException("Dim 的名字不能为空");
        }
        if (min != null && max != null && min > max) {
            throw new IllegalArgumentException(
                    "Dim(" + name + ") 的 min(" + min + ") 不能大于 max(" + max + ")");
        }
        return new Dim(name, min, max);
    }

    /**
     * 创建一个有名字、有范围的动态维度。
     *
     * @param name 符号名
     * @param min  最小值（含）
     * @param max  最大值（含）
     * @return 动态维度
     */
    public static Dim of(String name, long min, long max) {
        return of(name, Long.valueOf(min), Long.valueOf(max));
    }

    /**
     * 创建一个只有名字、没有范围限制的动态维度。
     *
     * @param name 符号名
     * @return 动态维度
     */
    public static Dim of(String name) {
        return of(name, null, null);
    }

    /** 无范围的动态维度（只有名字）。 */
    public static Dim unbounded(String name) {
        return of(name, null, null);
    }

    // ------------------------------------------------------------------
    // 访问器
    // ------------------------------------------------------------------

    /** 符号维度名。 */
    public String getName() {
        return name;
    }

    /** 最小值（含）；{@code null} 表示不限。 */
    public Long getMin() {
        return min;
    }

    /** 最大值（含）；{@code null} 表示不限。 */
    public Long getMax() {
        return max;
    }

    /** 返回一个改了名字的副本（用于给同一个 Dim 起别名）。 */
    public Dim rename(String newName) {
        return of(newName, min, max);
    }

    /** 返回一个改了范围的副本。 */
    public Dim withRange(Long newMin, Long newMax) {
        return of(name, newMin, newMax);
    }

    /**
     * 检查一个具体长度是否落在本维的合法范围内。
     *
     * @param length 待检查的长度
     * @return 合法返回 true
     */
    public boolean accepts(long length) {
        if (min != null && length < min) return false;
        if (max != null && length > max) return false;
        return true;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof Dim)) return false;
        Dim d = (Dim) o;
        return name.equals(d.name)
                && java.util.Objects.equals(min, d.min)
                && java.util.Objects.equals(max, d.max);
    }

    @Override
    public int hashCode() {
        return java.util.Objects.hash(name, min, max);
    }

    /** 按名字排序（名字相同时按 min / max）。 */
    @Override
    public int compareTo(Dim o) {
        int c = name.compareTo(o.name);
        if (c != 0) return c;
        c = Long.compare(min == null ? Long.MIN_VALUE : min,
                o.min == null ? Long.MIN_VALUE : o.min);
        if (c != 0) return c;
        return Long.compare(max == null ? Long.MAX_VALUE : max,
                o.max == null ? Long.MAX_VALUE : o.max);
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("Dim(").append(name);
        if (min != null) sb.append(", min=").append(min);
        if (max != null) sb.append(", max=").append(max);
        return sb.append(')').toString();
    }
}
