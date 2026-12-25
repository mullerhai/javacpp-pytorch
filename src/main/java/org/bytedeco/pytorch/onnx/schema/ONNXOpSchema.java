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
package org.bytedeco.pytorch.onnx.schema;

import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

/**
 * 单个 ONNX 算子的 schema 快照（从原生 {@code org.bytedeco.onnx.OpSchema}
 * 拷贝出来的不可变 Java 对象）。
 *
 * <p>字段含义全部对齐 ONNX 官方 schema：</p>
 * <ul>
 *   <li>{@code sinceVersion} —— 该形态引入的 opset 版本；</li>
 *   <li>{@code minInputs} / {@code maxInputs} —— 输入个数区间
 *       （{@code maxInputs == -1} 表示不限，即 variadic）；</li>
 *   <li>{@code inputs} / {@code outputs} —— 形参名；</li>
 *   <li>{@code attributes} —— 该形态下合法的属性名。</li>
 * </ul>
 *
 * @see ONNXSchemaRegistry
 */
public final class ONNXOpSchema {

    private final String name;
    private final String domain;
    private final int sinceVersion;
    private final List<String> inputs;
    private final List<String> outputs;
    private final Set<String> attributes;
    private final int minInputs;
    private final int maxInputs;
    private final int minOutputs;
    private final int maxOutputs;

    ONNXOpSchema(String name, String domain, int sinceVersion,
                 List<String> inputs, List<String> outputs,
                 Set<String> attributes,
                 int minInputs, int maxInputs,
                 int minOutputs, int maxOutputs) {
        this.name = name;
        this.domain = domain;
        this.sinceVersion = sinceVersion;
        this.inputs = Collections.unmodifiableList(inputs);
        this.outputs = Collections.unmodifiableList(outputs);
        this.attributes = Collections.unmodifiableSet(
                new LinkedHashSet<>(attributes));
        this.minInputs = minInputs;
        this.maxInputs = maxInputs;
        this.minOutputs = minOutputs;
        this.maxOutputs = maxOutputs;
    }

    /** 算子名（如 "GRU"）。 */
    public String getName() { return name; }

    /** 算子域（"ai.onnx" / "ai.onnx.ml" / ...）。 */
    public String getDomain() { return domain; }

    /** 该形态引入的 opset 版本。 */
    public int getSinceVersion() { return sinceVersion; }

    /** 输入形参名列表。 */
    public List<String> getInputs() { return inputs; }

    /** 输出形参名列表。 */
    public List<String> getOutputs() { return outputs; }

    /** 该形态下合法的属性名集合。 */
    public Set<String> getAttributes() { return attributes; }

    /** 最少输入个数。 */
    public int getMinInputs() { return minInputs; }

    /** 最多输入个数（-1 = 不限，variadic）。 */
    public int getMaxInputs() { return maxInputs; }

    /** 最少输出个数。 */
    public int getMinOutputs() { return minOutputs; }

    /** 最多输出个数（-1 = 不限）。 */
    public int getMaxOutputs() { return maxOutputs; }

    /** 该算子是否允许指定属性。 */
    public boolean hasAttribute(String attr) {
        return attr != null && attributes.contains(attr);
    }

    /** 输入个数是否落在 schema 允许的区间内。 */
    public boolean acceptsInputCount(int n) {
        if (n < minInputs) {
            return false;
        }
        return maxInputs < 0 || n <= maxInputs;
    }

    /** 输出个数是否落在 schema 允许的区间内。 */
    public boolean acceptsOutputCount(int n) {
        if (n < minOutputs) {
            return false;
        }
        return maxOutputs < 0 || n <= maxOutputs;
    }

    @Override
    public String toString() {
        return name + "(域=" + domain + ", since=" + sinceVersion
                + ", 输入=" + inputs + ", 输出=" + outputs
                + ", 属性=" + attributes + ")";
    }
}
