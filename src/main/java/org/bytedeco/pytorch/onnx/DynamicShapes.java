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

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.TreeMap;

/**
 * 动态形状约束 —— 对齐 Python 的 {@code torch.onnx.export(dynamic_shapes=...)}。
 *
 * <p>Python 侧的两种形态：</p>
 * <pre>{@code
 * # 按输入名 + 维度下标
 * dynamic_shapes={"input": {0: batch}, "output": {0: batch}}
 *
 * # 按位置（元组形态，用于 torch.export.export）
 * dynamic_shapes=({0: batch},)
 * }</pre>
 *
 * <p>Java 侧统一用「输入名 → 维度下标 → {@link Dim}」表达，
 * 位置形态用 {@link #of(String, int, Dim)} 逐个加即可
 * （第一个输入的默认名是 {@code input_0}，与
 * {@link ONNXJavaExporter} 的自动命名一致）。</p>
 *
 * <pre>{@code
 * DynamicShapes ds = new DynamicShapes()
 *     .of("input", 0, batch)
 *     .of("input", 1, seq)
 *     .of("output", 0, batch);
 * }</pre>
 *
 * @see Dim
 */
public final class DynamicShapes {

    /** 输入名 → (维度下标 → 动态维)。 */
    private final Map<String, Map<Integer, Dim>> byName = new LinkedHashMap<>();

    public DynamicShapes() { }

    // ------------------------------------------------------------------
    // 工厂方法
    // ------------------------------------------------------------------

    /**
     * 创建一份动态形状约束。
     *
     * @param byName 输入名 → (维度下标 → 动态维)
     * @return 动态形状约束
     */
    public static DynamicShapes of(Map<String, Map<Integer, Dim>> byName) {
        DynamicShapes ds = new DynamicShapes();
        if (byName != null) {
            for (Map.Entry<String, Map<Integer, Dim>> e : byName.entrySet()) {
                if (e.getValue() == null) continue;
                for (Map.Entry<Integer, Dim> d : e.getValue().entrySet()) {
                    if (d.getValue() != null) {
                        ds.set(e.getKey(), d.getKey(), d.getValue());
                    }
                }
            }
        }
        return ds;
    }

    /**
     * 创建一个「单个输入的单个维度是动态的」约束。
     *
     * @param inputName 输入名
     * @param dimIndex  维度下标
     * @param dim       动态维
     * @return 动态形状约束
     */
    public static DynamicShapes of(String inputName, int dimIndex, Dim dim) {
        return new DynamicShapes().set(inputName, dimIndex, dim);
    }

    /**
     * 创建一个「单个输入的多个维度是动态的」约束。
     *
     * @param inputName 输入名
     * @param dims      维度下标 → 动态维
     * @return 动态形状约束
     */
    public static DynamicShapes of(String inputName, Map<Integer, Dim> dims) {
        DynamicShapes ds = new DynamicShapes();
        if (dims != null) {
            for (Map.Entry<Integer, Dim> e : dims.entrySet()) {
                if (e.getValue() != null) {
                    ds.set(inputName, e.getKey(), e.getValue());
                }
            }
        }
        return ds;
    }

    // ------------------------------------------------------------------
    // 累积
    // ------------------------------------------------------------------

    /**
     * 追加一条约束。
     *
     * @param inputName 输入名
     * @param dimIndex  维度下标
     * @param dim       动态维
     * @return this（链式调用）
     */
    public DynamicShapes set(String inputName, int dimIndex, Dim dim) {
        if (inputName == null || inputName.isEmpty()) {
            throw new IllegalArgumentException("输入名不能为空");
        }
        if (dim == null) {
            throw new IllegalArgumentException("动态维不能为 null");
        }
        if (dimIndex < 0) {
            throw new IllegalArgumentException("维度下标不能为负数: " + dimIndex);
        }
        byName.computeIfAbsent(inputName, k -> new TreeMap<>()).put(dimIndex, dim);
        return this;
    }

    /** 合并另一份约束（同名同维以 {@code other} 为准）。 */
    public DynamicShapes merge(DynamicShapes other) {
        if (other != null) {
            for (Map.Entry<String, Map<Integer, Dim>> e : other.byName.entrySet()) {
                for (Map.Entry<Integer, Dim> d : e.getValue().entrySet()) {
                    set(e.getKey(), d.getKey(), d.getValue());
                }
            }
        }
        return this;
    }

    // ------------------------------------------------------------------
    // 访问器
    // ------------------------------------------------------------------

    /** 是否为空（没有任何动态约束）。 */
    public boolean isEmpty() {
        return byName.isEmpty();
    }

    /** 全部约束（输入名 → 维度下标 → 动态维）。 */
    public Map<String, Map<Integer, Dim>> toMap() {
        return byName;
    }

    /**
     * 取某个输入某个维度的动态维。
     *
     * @param inputName 输入名
     * @param dimIndex  维度下标
     * @return 动态维；没有约束时返回 {@code null}
     */
    public Dim get(String inputName, int dimIndex) {
        Map<Integer, Dim> m = byName.get(inputName);
        return m == null ? null : m.get(dimIndex);
    }

    /** 某个输入的全部约束。 */
    public Map<Integer, Dim> forInput(String inputName) {
        Map<Integer, Dim> m = byName.get(inputName);
        return m == null ? new TreeMap<>() : m;
    }

    /** 涉及的所有输入名。 */
    public java.util.Set<String> inputNames() {
        return byName.keySet();
    }

    @Override
    public String toString() {
        return "DynamicShapes" + byName;
    }
}
