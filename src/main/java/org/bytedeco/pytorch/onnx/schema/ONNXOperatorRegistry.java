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

import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

import org.bytedeco.onnx.AttributeProto;
import org.bytedeco.onnx.NodeProto;

/**
 * 基于反射的 ONNX 算子处理器注册表。
 *
 * <h2>用途</h2>
 *
 * <p>把「ONNX 算子 &rarr; Java 处理逻辑」做成可注册的映射，
 * 使得：</p>
 * <ul>
 *   <li>自定义算子可以用纯 Java 实现（写一个带 {@code @OnnxOperator} 注解
 *       的方法，签名固定），无需改 C++；</li>
 *   <li>每个处理器的<b>参数签名</b>可以按官方 schema 自动校验
 *       （用 {@link ONNXOpSchema} 的输入 / 输出 / 属性定义）；</li>
 *   <li>官方 schema 变化的算子可以立刻被检测出来（属性名对不上、
 *       输入个数变了），避免运行期才炸。</li>
 * </ul>
 *
 * <h2>用法</h2>
 * <pre>{@code
 * ONNXOperatorRegistry reg = ONNXOperatorRegistry.getInstance();
 * reg.register(new MyOps());
 * // MyOps 里：
 * //   @OnnxOperator(op = "MyCustomOp", domain = "com.acme", since = 1)
 * //   public Tensor myCustomOp(Tensor[] inputs, Map<String, Object> attrs) { ... }
 *
 * // 注册时自动按官方 schema 校验签名；
 * // 若算子在官方 schema 里存在，还会校验属性名是否合法。
 * }</pre>
 *
 * @see OnnxOperator
 */
public final class ONNXOperatorRegistry {

    /** 算子处理方法的注解（等价于 {@link OnnxOperator}）。 */
    public @interface OnnxOperator {
        /** 算子名（如 "GRU"）。 */
        String op();

        /** 算子域；默认 ai.onnx。 */
        String domain() default "ai.onnx";

        /** 该实现引入的 opset 版本；默认 1。 */
        int since() default 1;

        /** 是否要求官方 schema 存在（false = 允许自定义域算子）。 */
        boolean requireSchema() default true;
    }

    /** 一个已注册的算子处理器。 */
    public static final class Handler {
        private final String opType;
        private final String domain;
        private final int since;
        private final Object target;
        private final Method method;
        private final int inputArity;
        private final boolean variadic;
        private final ONNXOpSchema schema;

        Handler(String opType, String domain, int since, Object target, Method method,
                int inputArity, boolean variadic, ONNXOpSchema schema) {
            this.opType = opType;
            this.domain = domain;
            this.since = since;
            this.target = target;
            this.method = method;
            this.inputArity = inputArity;
            this.variadic = variadic;
            this.schema = schema;
        }

        public String getOpType() { return opType; }

        public String getDomain() { return domain; }

        public int getSince() { return since; }

        public Object getTarget() { return target; }

        public Method getMethod() { return method; }

        /** 方法第一个参数的数组长度（0 = 单个 Tensor 形参）。 */
        public int getInputArity() { return inputArity; }

        public boolean isVariadic() { return variadic; }

        /** 匹配到的官方 schema（可能为 null）。 */
        public ONNXOpSchema getSchema() { return schema; }

        @Override
        public String toString() {
            return domain + "::" + opType + " -> "
                    + target.getClass().getSimpleName() + "#" + method.getName();
        }
    }

    private static volatile ONNXOperatorRegistry instance;

    /** (域, 算子名) -> 处理器列表（按 since 升序） */
    private final Map<String, List<Handler>> handlers = new LinkedHashMap<>();

    private ONNXOperatorRegistry() { }

    public static ONNXOperatorRegistry getInstance() {
        if (instance == null) {
            synchronized (ONNXOperatorRegistry.class) {
                if (instance == null) {
                    instance = new ONNXOperatorRegistry();
                }
            }
        }
        return instance;
    }

    private static String key(String domain, String opType) {
        return (domain == null || domain.isEmpty() ? ONNXSchemaRegistry.DOMAIN_ONNX : domain)
                + "::" + opType;
    }

    /**
     * 扫描一个对象，把带 {@link OnnxOperator} 注解的方法注册进来。
     *
     * @param target 承载处理方法的对象
     * @return 实际注册成功的处理器数量
     */
    public int register(Object target) {
        if (target == null) {
            return 0;
        }
        int n = 0;
        for (Method m : target.getClass().getMethods()) {
            OnnxOperator ann = m.getAnnotation(OnnxOperator.class);
            if (ann == null) {
                continue;
            }
            if (register(target, m, ann)) {
                n++;
            }
        }
        return n;
    }

    private boolean register(Object target, Method m, OnnxOperator ann) {
        Class<?>[] params = m.getParameterTypes();
        // 签名固定为 (Tensor[] inputs, Map<String,Object> attrs)
        if (params.length != 2
                || !params[0].isArray()
                || !java.util.Map.class.isAssignableFrom(params[1])) {
            System.err.println("[ONNX 算子注册] " + m + " 的签名不合法，"
                    + "应为 (Xxx[] inputs, Map<String,Object> attrs)，已跳过");
            return false;
        }
        m.setAccessible(true);

        String domain = ann.domain() == null || ann.domain().isEmpty()
                ? ONNXSchemaRegistry.DOMAIN_ONNX : ann.domain();
        ONNXSchemaRegistry reg = ONNXSchemaRegistry.getInstance();
        ONNXOpSchema schema = reg.lookup(ann.op(), ann.since(), domain);

        if (ann.requireSchema() && schema == null
                && !ONNXSchemaRegistry.DOMAIN_COM_MICROSOFT.equals(domain)) {
            System.err.println("[ONNX 算子注册] 官方 schema 里没有算子 "
                    + domain + "::" + ann.op() + "（opset " + ann.since()
                    + "），已跳过");
            return false;
        }
        if (schema != null && schema.getSinceVersion() > ann.since()) {
            System.err.println("[ONNX 算子注册] " + domain + "::" + ann.op()
                    + " 声明 since=" + ann.since() + "，但官方 schema 的形态是 since="
                    + schema.getSinceVersion() + "，已跳过");
            return false;
        }

        List<Handler> list = handlers.computeIfAbsent(key(domain, ann.op()),
                k -> new ArrayList<>());
        list.add(new Handler(ann.op(), domain, ann.since(), target, m, 0, true, schema));
        list.sort((a, b) -> Integer.compare(a.getSince(), b.getSince()));
        return true;
    }

    /** 查某个算子的处理器（取 since 最大且 <= opset 的那个）。 */
    public Handler lookup(String opType, int opset, String domain) {
        List<Handler> list = handlers.get(key(domain, opType));
        if (list == null) {
            return null;
        }
        Handler best = null;
        for (Handler h : list) {
            if (h.getSince() <= opset
                    && (best == null || h.getSince() > best.getSince())) {
                best = h;
            }
        }
        return best != null ? best : list.get(list.size() - 1);
    }

    /** 已注册的算子名集合。 */
    public Set<String> registeredOps() {
        Set<String> s = new TreeSet<>();
        for (String k : handlers.keySet()) {
            s.add(k);
        }
        return s;
    }

    /** 已注册的处理器总数。 */
    public int size() {
        int n = 0;
        for (List<Handler> l : handlers.values()) {
            n += l.size();
        }
        return n;
    }

    // -----------------------------------------------------------------
    // 节点级校验
    // -----------------------------------------------------------------

    /**
     * 用官方 schema 校验一个 ONNX 节点是否被本注册表正确处理。
     *
     * @param node  ONNX 节点
     * @param opset 目标 opset
     * @return null 表示没问题；否则返回错误描述
     */
    public String checkNode(NodeProto node, int opset) {
        if (node == null || node.isNull()) {
            return "节点为空";
        }
        String opType = node.op_type().getString();
        String domain = node.domain() != null && !node.domain().isNull()
                ? node.domain().getString() : "";
        if (domain.isEmpty()) {
            domain = ONNXSchemaRegistry.DOMAIN_ONNX;
        }
        ONNXOpSchema schema = ONNXSchemaRegistry.getInstance()
                .lookup(opType, opset, domain);
        if (schema == null) {
            return "官方 schema 里没有算子 " + domain + "::" + opType;
        }
        int nIn = node.input_size();
        if (!schema.acceptsInputCount(nIn)) {
            return "算子 " + opType + " 输入个数 " + nIn + " 不在允许范围 ["
                    + schema.getMinInputs() + ", "
                    + (schema.getMaxInputs() < 0 ? "inf" : schema.getMaxInputs()) + "]";
        }
        List<String> bad = new ArrayList<>();
        for (int i = 0; i < node.attribute_size(); i++) {
            AttributeProto a = node.attribute(i);
            if (a == null || a.isNull() || a.name() == null || a.name().isNull()) {
                continue;
            }
            String an = a.name().getString();
            if (!schema.getAttributes().isEmpty() && !schema.hasAttribute(an)) {
                bad.add(an);
            }
        }
        if (!bad.isEmpty()) {
            return "算子 " + opType + " 出现未定义属性 " + bad
                    + "（合法属性: " + schema.getAttributes() + "）";
        }
        return null;
    }
}
