/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.onnx.schema;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.onnx.NodeProto;

/**
 * ONNX 算子 &rarr; ATen 算子的<b>类级</b>映射与分发器。
 *
 * <h2>与 {@link ONNXAtenOpMap} 的区别</h2>
 *
 * <table border="1">
 *   <caption>两套映射的分工</caption>
 *   <tr><th></th><th>{@link ONNXAtenOpMap}</th><th>本类</th></tr>
 *   <tr><td>映射粒度</td><td>算子名（"GRU"）</td>
 *       <td><b>胶水类</b>（{@code GRU_Onnx_ver14.class}）</td></tr>
 *   <tr><td>作用</td><td>声明 ONNX 算子 &rarr; ATen 算子的规则</td>
 *       <td>把<b>每一个 opset 形态</b>绑到规则上，并做节点分发</td></tr>
 *   <tr><td>类型安全</td><td>字符串 key</td>
 *       <td>{@code Class<?>} key，编译期校验</td></tr>
 * </table>
 *
 * <p>{@link ONNXAtenOpMap} 里的字符串 key 是「算子名」，
 * 而同一个算子在不同 opset 下<b>输入输出结构可能完全不同</b>
 * （例如 {@code Attention} 从 ver7 的 2 输入变成 ver23 的 7 输入）。
 * 本类用<b>胶水类</b>作为 key，把这个版本差异显式表达出来，
 * 从而做到「switch 级别」的映射精度。</p>
 *
 * <h2>使用方式</h2>
 *
 * <pre>{@code
 * // 1. 按算子名 + opset 找映射
 * ONNXOpClassMapping m = ONNXOpClassMapping.forOp("Attention", 23, "ai.onnx");
 * if (m != null) {
 *     m.getAtenOp();          // "aten::scaled_dot_product_attention"
 *     m.getGlueClass();       // Class<Attention_Onnx_ver23>
 * }
 *
 * // 2. 直接按胶水类找映射
 * ONNXOpClassMapping m2 = ONNXOpClassMapping.forGlueClass(
 *         org.bytedeco.onnx.GRU_Onnx_ver14.class);
 *
 * // 3. 分发一个节点
 * ONNXOpClassMapping m3 = ONNXOpClassMapping.resolve(node, opset);
 * }</pre>
 *
 * @see ONNXSchemaGlueClasses
 * @see ONNXAtenOpMap
 */
public final class ONNXOpClassMapping {

    /** 一个「胶水类形态」到 ATen 规则的绑定。 */
    public static final class Entry {

        private final Class<?> glueClass;
        private final String operatorName;
        private final String domain;
        private final int sinceVersion;
        private final ONNXAtenOpMap.Rule rule;

        Entry(Class<?> glueClass, String operatorName, String domain,
                int sinceVersion, ONNXAtenOpMap.Rule rule) {
            this.glueClass = glueClass;
            this.operatorName = operatorName;
            this.domain = domain;
            this.sinceVersion = sinceVersion;
            this.rule = rule;
        }

        /** 对应的 javacpp 胶水类（{@code Xxx_Onnx_verN.class}）。 */
        public Class<?> getGlueClass() { return glueClass; }

        /** ONNX 算子名（"GRU"）。 */
        public String getOperatorName() { return operatorName; }

        /** 所属域（"ai.onnx" / "ai.onnx.ml" / "ai.onnx.preview.training"）。 */
        public String getDomain() { return domain; }

        /** 该形态引入的 opset 版本。 */
        public int getSinceVersion() { return sinceVersion; }

        /** 对应的 ATen 映射规则（可能为 null，表示尚未定义映射）。 */
        public ONNXAtenOpMap.Rule getRule() { return rule; }

        /** 目标 ATen 算子名（"aten::add"），无映射时返回 null。 */
        public String getAtenOp() {
            return rule == null ? null : rule.getAtenOp();
        }

        /** 映射方式（UNARY / BINARY / REDUCE ...），无映射时返回 null。 */
        public ONNXAtenOpMap.OpKind getKind() {
            return rule == null ? null : rule.getKind();
        }

        @Override
        public String toString() {
            return glueClass.getSimpleName() + " [" + domain + "::"
                    + operatorName + " since=" + sinceVersion + "] -> "
                    + (getAtenOp() == null ? "<未映射>" : getAtenOp());
        }
    }

    // -----------------------------------------------------------------
    // 索引
    // -----------------------------------------------------------------

    /** 胶水类 -> 绑定。 */
    private static final Map<Class<?>, Entry> BY_GLUE_CLASS = new LinkedHashMap<>();

    /** (域::算子名) -> 各版本的绑定（按 since 升序）。 */
    private static final Map<String, List<Entry>> BY_OPERATOR = new LinkedHashMap<>();

    private static volatile boolean initialized = false;

    private ONNXOpClassMapping() { }

    private static synchronized void init() {
        if (initialized) {
            return;
        }
        initialized = true;

        // 1. 先确保胶水类都已加载（触发 schema 注册）
        ONNXSchemaGlueClasses.loadAll();

        // 2. 为每一个胶水类建立绑定
        for (Class<?> c : ONNXSchemaGlueClasses.ALL) {
            Entry e = buildEntry(c);
            if (e != null) {
                BY_GLUE_CLASS.put(c, e);
                BY_OPERATOR.computeIfAbsent(
                        key(e.getDomain(), e.getOperatorName()),
                        k -> new ArrayList<>()).add(e);
            }
        }

        // 3. 每个算子的版本列表按 since 升序
        for (List<Entry> l : BY_OPERATOR.values()) {
            l.sort((a, b) -> Integer.compare(a.getSinceVersion(), b.getSinceVersion()));
        }
    }

    /**
     * 解析胶水类名 &rarr; (算子名, 域, 版本)。
     *
     * <p>类名形如 {@code GRU_Onnx_ver14} / {@code ZipMap_OnnxML_ver1}。</p>
     */
    private static Entry buildEntry(Class<?> c) {
        String simple = c.getSimpleName();
        int idx = simple.lastIndexOf("_ver");
        if (idx <= 0) {
            return null;
        }
        String prefix = simple.substring(0, idx);
        int ver;
        try {
            ver = Integer.parseInt(simple.substring(idx + 4));
        } catch (NumberFormatException e) {
            return null;
        }

        String opName;
        String domain;
        if (prefix.endsWith("_OnnxML")) {
            opName = prefix.substring(0, prefix.length() - "_OnnxML".length());
            domain = ONNXSchemaRegistry.DOMAIN_ONNX_ML;
        } else if (prefix.endsWith("_OnnxTraining")) {
            opName = prefix.substring(0, prefix.length() - "_OnnxTraining".length());
            domain = ONNXSchemaRegistry.DOMAIN_ONNX_TRAINING;
        } else if (prefix.endsWith("_Onnx")) {
            opName = prefix.substring(0, prefix.length() - "_Onnx".length());
            domain = ONNXSchemaRegistry.DOMAIN_ONNX;
        } else {
            return null;
        }

        // 从原生注册表取该形态的 schema，拿到权威的 since 版本
        ONNXOpSchema schema = ONNXSchemaRegistry.getInstance()
                .lookup(opName, ver, domain);
        int since = schema != null ? schema.getSinceVersion() : ver;

        ONNXAtenOpMap.Rule rule = ONNXAtenOpMap.rule(opName);
        return new Entry(c, opName, domain, since, rule);
    }

    private static String key(String domain, String opName) {
        return (domain == null || domain.isEmpty()
                ? ONNXSchemaRegistry.DOMAIN_ONNX : domain) + "::" + opName;
    }

    // -----------------------------------------------------------------
    // 查询
    // -----------------------------------------------------------------

    /**
     * 找某个算子在给定 opset 下的绑定。
     *
     * <p>取 since &lt;= opset 且 since 最大的那个形态（与 ONNX 的
     * 版本选择语义一致）；若没有，则取最新形态。</p>
     *
     * @param opName ONNX 算子名
     * @param opset  目标 opset 版本
     * @param domain 域；null / 空表示 {@code ai.onnx}
     * @return 绑定；该算子不存在时返回 null
     */
    public static Entry forOp(String opName, int opset, String domain) {
        init();
        List<Entry> l = BY_OPERATOR.get(key(domain, opName));
        if (l == null || l.isEmpty()) {
            return null;
        }
        Entry best = null;
        for (Entry e : l) {
            if (e.getSinceVersion() <= opset
                    && (best == null || e.getSinceVersion() > best.getSinceVersion())) {
                best = e;
            }
        }
        return best != null ? best : l.get(l.size() - 1);
    }

    /** 找某个算子最新形态的绑定。 */
    public static Entry forOp(String opName, String domain) {
        init();
        List<Entry> l = BY_OPERATOR.get(key(domain, opName));
        return (l == null || l.isEmpty()) ? null : l.get(l.size() - 1);
    }

    /**
     * 按胶水类找绑定。
     *
     * @param glueClass {@code Xxx_Onnx_verN.class}
     * @return 绑定；该类未登记时返回 null
     */
    public static Entry forGlueClass(Class<?> glueClass) {
        init();
        return glueClass == null ? null : BY_GLUE_CLASS.get(glueClass);
    }

    /**
     * 解析一个 ONNX 节点对应的绑定。
     *
     * @param node  ONNX 节点
     * @param opset 目标 opset
     * @return 绑定；节点为空或算子不存在时返回 null
     */
    public static Entry resolve(NodeProto node, int opset) {
        if (node == null || node.isNull()) {
            return null;
        }
        String opType = node.op_type().getString();
        String domain = node.domain() != null && !node.domain().isNull()
                ? node.domain().getString() : "";
        if (domain.isEmpty()) {
            domain = ONNXSchemaRegistry.DOMAIN_ONNX;
        }
        return forOp(opType, opset, domain);
    }

    /** 全部绑定（按算子分组顺序）。 */
    public static List<Entry> allEntries() {
        init();
        List<Entry> out = new ArrayList<>(BY_GLUE_CLASS.size());
        for (List<Entry> l : BY_OPERATOR.values()) {
            out.addAll(l);
        }
        return Collections.unmodifiableList(out);
    }

    /** 全部绑定的数量。 */
    public static int size() {
        init();
        return BY_GLUE_CLASS.size();
    }

    /** 某个算子的所有版本形态。 */
    public static List<Entry> versionsOf(String opName, String domain) {
        init();
        List<Entry> l = BY_OPERATOR.get(key(domain, opName));
        return l == null ? Collections.<Entry>emptyList()
                : Collections.unmodifiableList(l);
    }

    // -----------------------------------------------------------------
    // 自检
    // -----------------------------------------------------------------

    /**
     * 全量自检报告。
     *
     * <p>检查三件事：</p>
     * <ol>
     *   <li>634 个胶水类是否全部建立了绑定；</li>
     *   <li>每个绑定是否都能解析到 ATen 映射规则；</li>
     *   <li>每个绑定的胶水类在原生注册表里是否真的注册了 schema。</li>
     * </ol>
     *
     * @return 中文报告
     */
    public static String verify() {
        init();
        StringBuilder sb = new StringBuilder();
        List<String> noRule = new ArrayList<>();
        List<String> noSchema = new ArrayList<>();

        for (Entry e : allEntries()) {
            if (e.getRule() == null) {
                noRule.add(e.getGlueClass().getSimpleName());
            }
            ONNXOpSchema s = ONNXSchemaRegistry.getInstance()
                    .lookup(e.getOperatorName(), e.getSinceVersion(), e.getDomain());
            if (s == null) {
                noSchema.add(e.getGlueClass().getSimpleName());
            }
        }

        sb.append("\n=========== ONNX 算子类级映射自检 ===========\n");
        sb.append("胶水类总数（算子形态）  : ")
          .append(ONNXSchemaGlueClasses.TOTAL_GLUE_CLASSES).append('\n');
        sb.append("OpSet 聚合类           : ")
          .append(ONNXSchemaGlueClasses.TOTAL_OPSET_CLASSES).append('\n');
        sb.append("已建立类级绑定         : ").append(BY_GLUE_CLASS.size()).append('\n');
        sb.append("不同算子数             : ").append(BY_OPERATOR.size()).append('\n');
        sb.append("★ 无 ATen 映射的绑定   : ").append(noRule.size()).append('\n');
        if (!noRule.isEmpty()) {
            sb.append("   ").append(noRule).append('\n');
        }
        sb.append("★ 原生注册表查不到的   : ").append(noSchema.size()).append('\n');
        if (!noSchema.isEmpty()) {
            sb.append("   ").append(noSchema).append('\n');
        }
        sb.append(noRule.isEmpty() && noSchema.isEmpty()
                ? "结论：全部胶水类均已绑定到 ATen 算子。\n"
                : "结论：存在未完成的绑定。\n");
        sb.append("=============================================\n");
        return sb.toString();
    }
}
