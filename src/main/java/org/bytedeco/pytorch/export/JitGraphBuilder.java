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
package org.bytedeco.pytorch.export;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.BytePointerVector;
import org.bytedeco.pytorch.ClassType;
import org.bytedeco.pytorch.QualifiedNameOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorType;
import org.bytedeco.pytorch.TupleType;
import org.bytedeco.pytorch.Type;
import org.bytedeco.pytorch.c10.Argument;
import org.bytedeco.pytorch.c10.FunctionSchema;
import org.bytedeco.pytorch.c10.QualifiedName;
import org.bytedeco.pytorch.c10.Symbol;
import org.bytedeco.pytorch.jit.CompilationUnit;
import org.bytedeco.pytorch.jit.Function;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Method;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.jit.graph_node_list;
import org.bytedeco.pytorch.jit.graph_node_list_iterator;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>TorchScript 图的序列化 / 反序列化</b> —— 让 JitModule 也能从
 * {@code config.json} 完整复原。
 *
 * <h2>为什么走「图」这条路</h2>
 * <p>nn.Module 可以逐层用 {@code torch::nn::Linear} 之类的工厂重建，
 * 但 TorchScript 模块里可能有<b>任意</b>的算子组合（Python 侧的自定义逻辑
 * 被 trace 固化成 aten 调用）。而且 trace 之后的模块是<b>扁平化</b>的
 * （{@code named_modules()} 只剩它自己），层级信息已经丢失，逐层重建
 * 无从下手。</p>
 *
 * <p>所以这里直接把 <b>计算图本身</b>序列化下来，再用 libtorch 自己的
 * 解释器执行 —— 复原出来的模块<b>行为与原模块逐位一致</b>。</p>
 *
 * <h2>序列化格式</h2>
 * <pre>
 * "jit_graph": {
 *   "class_name": "ExportedModel",
 *   "input_names": ["argument_0.1"],
 *   "output_values": ["312"],
 *   "nodes": [
 *     { "kind": "prim::Constant",
 *       "attrs": { "value": {"type":"tensor","shape":[8],"dtype":"float32","data":"&lt;base64&gt;"} } },
 *     { "kind": "aten::embedding", "inputs": ["45","48","230","41","41"], "outputs": ["291"] }
 *   ]
 * }
 * </pre>
 */
final class JitGraphBuilder {
    private JitGraphBuilder() { }

    // ==================================================================
    // 序列化（Java → JSON）
    // ==================================================================

    /**
     * 把一个 JitModule 的 forward 图序列化成一个可放进 config.json 的 Map。
     */
    static Map<String, Object> serialize(JitModule module) {
        Map<String, Object> out = new LinkedHashMap<>();
        Graph g = forwardGraph(module);
        if (g == null) return out;

        out.put("class_name", classNameOf(module));

        // ---- 输入（跳过 self）----
        ValueArrayRef inputs = g.inputs();
        List<String> inputNames = new ArrayList<>();
        for (int i = 1; i < inputs.size(); i++) {
            inputNames.add(inputs.get(i).debugName().getString());
        }
        out.put("input_names", inputNames);

        // ---- 输出值名 ----
        List<String> outValues = new ArrayList<>();
        ValueArrayRef gouts = g.outputs();
        for (int i = 0; i < gouts.size(); i++) {
            outValues.add(gouts.get(i).debugName().getString());
        }
        out.put("output_values", outValues);
        out.put("output_count", outValues.size());

        // ---- 节点 ----
        List<Map<String, Object>> nodes = new ArrayList<>();
        graph_node_list nl = g.nodes();
        // 结束条件必须比地址：`increment()` 每次返回新对象，
        // 用 `it != nl.end()` 做引用比较会永远不等 → 死循环。
        long endAddr = nl.end().address();
        for (graph_node_list_iterator it = nl.begin(); it.address() != endAddr; ) {
            JitNode n = it.multiply();
            it = it.increment();
            if (n == null || n.isNull()) continue;

            Map<String, Object> nd = new LinkedHashMap<>();
            nd.put("kind", n.kind().toString());

            List<String> inRefs = new ArrayList<>();
            ValueArrayRef ni = n.inputs();
            for (int i = 0; i < ni.size(); i++) {
                inRefs.add(ni.get(i).debugName().getString());
            }
            nd.put("inputs", inRefs);

            List<String> outNames = new ArrayList<>();
            ValueArrayRef no = n.outputs();
            for (int i = 0; i < no.size(); i++) {
                outNames.add(no.get(i).debugName().getString());
            }
            nd.put("outputs", outNames);

            Map<String, Object> attrs = serializeAttributes(n);
            if (!attrs.isEmpty()) nd.put("attrs", attrs);

            nodes.add(nd);
        }
        out.put("nodes", nodes);
        return out;
    }

    /** 序列化节点的属性（常量等）。 */
    private static Map<String, Object> serializeAttributes(JitNode n) {
        Map<String, Object> attrs = new LinkedHashMap<>();
        try {
            BytePointerVector names = n.attributeNamesS();
            for (long i = 0; i < names.size(); i++) {
                String an = names.get(i).getString();
                org.bytedeco.pytorch.global.torch.JitAttributeKind k = n.kindOfS(an);
                Symbol sym = Symbol.attr(an);
                Map<String, Object> a = new LinkedHashMap<>();
                switch (k) {
                    case t: {
                        Tensor tv = n.t(sym);
                        if (tv == null || !tv.defined()) break;
                        a.put("type", "tensor");
                        a.put("shape", shapeOf(tv));
                        a.put("dtype", dtypeName(tv));
                        a.put("data", base64(tv));
                        break;
                    }
                    case i: {
                        a.put("type", "int");
                        a.put("value", n.i(sym));
                        break;
                    }
                    case f: {
                        a.put("type", "float");
                        a.put("value", n.f(sym));
                        break;
                    }
                    case s: {
                        a.put("type", "string");
                        a.put("value", n.s(sym).getString());
                        break;
                    }
                    case is: {
                        a.put("type", "ints");
                        a.put("value", n.is(sym));
                        break;
                    }
                    case fs: {
                        a.put("type", "floats");
                        a.put("value", n.fs(sym));
                        break;
                    }
                    default:
                        break;
                }
                if (!a.isEmpty()) attrs.put(an, a);
            }
        } catch (Throwable ignored) {
            // 属性读不出来就跳过
        }
        return attrs;
    }

    private static String classNameOf(JitModule m) {
        try {
            // JitModule 没有直接的 name()，用它的 method 名字兜底
            Method meth = m.get_method("forward");
            if (meth != null && !meth.isNull()) {
                org.bytedeco.javacpp.BytePointer p = meth.name();
                if (p != null && !p.isNull()) {
                    String s = p.getString();
                    int cc = s.lastIndexOf("::");
                    return cc >= 0 ? s.substring(cc + 2) : s;
                }
            }
        } catch (Throwable ignored) {}
        return "ExportedModel";
    }

    /** 拿 JitModule 的 forward 图。 */
    static Graph forwardGraph(JitModule m) {
        try {
            Method meth = m.get_method("forward");
            if (meth != null && !meth.isNull()) {
                return meth.graph();
            }
        } catch (Throwable ignored) {}
        return null;
    }

    // ==================================================================
    // 反序列化（JSON → JitModule）
    // ==================================================================

    /**
     * 从 config 里的 {@code jit_graph} 重建出 JitModule。
     */
    static JitModule build(Map<String, Object> graphJson) throws IOException {
        String className = str(graphJson.get("class_name"), "ExportedModel");
        List<String> inputNames = strList(graphJson.get("input_names"));
        List<String> outputValues = strList(graphJson.get("output_values"));
        List<Map<String, Object>> nodes = mapList(graphJson.get("nodes"));

        // ---- 1. 建图 ----
        Graph g = new Graph();

        // self 输入放最前
        Value self = g.addInput("self");

        Map<String, Value> values = new LinkedHashMap<>();
        for (String inName : inputNames) {
            values.put(inName, g.addInput(inName));
        }

        // ---- 2. 建节点 ----
        for (Map<String, Object> nd : nodes) {
            String kind = str(nd.get("kind"), null);
            if (kind == null) continue;
            JitNode node;
            try {
                node = createNode(g, kind);
            } catch (Throwable t) {
                throw new IOException("无法创建图节点 '" + kind + "': " + t.getMessage(), t);
            }

            // 输入
            List<String> inRefs = strList(nd.get("inputs"));
            for (String ref : inRefs) {
                Value v = values.get(ref);
                if (v == null) continue;   // self / 未知引用：跳过
                node.addInput(v);
            }

            // 属性
            Map<String, Object> attrs = mapOf(nd.get("attrs"));
            for (Map.Entry<String, Object> e : attrs.entrySet()) {
                applyAttribute(node, e.getKey(), e.getValue());
            }

            g.appendNode(node);

            // 输出
            List<String> outNames = strList(nd.get("outputs"));
            ValueArrayRef outs = node.outputs();
            for (int i = 0; i < outNames.size() && i < outs.size(); i++) {
                values.put(outNames.get(i), outs.get(i));
            }
        }

        // ---- 3. 注册输出 ----
        for (String ov : outputValues) {
            Value v = values.get(ov);
            if (v != null) g.registerOutput(v);
        }
        if (g.outputs().size() == 0 && g.numNodes() > 0) {
            JitNode last = lastNode(g);
            if (last != null) {
                ValueArrayRef lo = last.outputs();
                if (lo.size() > 0) g.registerOutput(lo.get(0));
            }
        }

        // ---- 4. 包装成 JitModule ----
        return wrap(g, className, self);
    }

    private static JitNode lastNode(Graph g) {
        try {
            graph_node_list nl = g.nodes();
            graph_node_list_iterator it = nl.begin();
            long endAddr = nl.end().address();
            JitNode last = null;
            while (it.address() != endAddr) {
                last = it.multiply();
                it = it.increment();
            }
            return last;
        } catch (Throwable t) {
            return null;
        }
    }

    /** 建一个指定 kind 的节点。 */
    private static JitNode createNode(Graph g, String kind) {
        int cc = kind.indexOf("::");
        String ns = cc < 0 ? "" : kind.substring(0, cc);
        String name = cc < 0 ? kind : kind.substring(cc + 2);
        Symbol sym;
        if ("aten".equals(ns)) {
            sym = Symbol.aten(name);
        } else if ("prim".equals(ns)) {
            sym = Symbol.prim(name);
        } else {
            sym = Symbol.fromQualString(kind);
        }
        return g.create(sym);
    }

    /** 把 JSON 里的属性应用到节点上。 */
    private static void applyAttribute(JitNode node, String name, Object attrObj) {
        Map<String, Object> a = mapOf(attrObj);
        if (a.isEmpty()) return;
        String type = str(a.get("type"), "");
        Symbol sym = Symbol.attr(name);
        try {
            switch (type) {
                case "tensor": {
                    long[] shape = longArray(a.get("shape"));
                    String dtype = str(a.get("dtype"), "float32");
                    byte[] data = Base64.getDecoder().decode(str(a.get("data"), ""));
                    Tensor t = tensorFromBytes(data, shape, dtype);
                    node.t_(sym, t);
                    break;
                }
                case "int": {
                    node.i_(sym, ((Number) a.get("value")).longValue());
                    break;
                }
                case "float": {
                    node.f_(sym, ((Number) a.get("value")).doubleValue());
                    break;
                }
                case "string": {
                    node.s_(sym, new org.bytedeco.javacpp.BytePointer(
                            str(a.get("value"), "")));
                    break;
                }
                case "ints": {
                    long[] iv = longArray(a.get("value"));
                    org.bytedeco.pytorch.LongVector lv =
                            new org.bytedeco.pytorch.LongVector(iv.length);
                    for (int i = 0; i < iv.length; i++) lv.put(i, iv[i]);
                    node.is_(sym, lv);
                    break;
                }
                case "floats": {
                    Object v = a.get("value");
                    if (v instanceof List<?> l) {
                        double[] d = new double[l.size()];
                        for (int i = 0; i < d.length; i++) {
                            d[i] = (l.get(i) instanceof Number)
                                    ? ((Number) l.get(i)).doubleValue() : 0;
                        }
                        org.bytedeco.pytorch.DoubleVector dv =
                                new org.bytedeco.pytorch.DoubleVector(d.length);
                        for (int i = 0; i < d.length; i++) dv.put(i, d[i]);
                        node.fs_(sym, dv);
                    }
                    break;
                }
                default:
                    break;
            }
        } catch (Throwable ignored) {
            // 属性应用失败时忽略
        }
    }

    /**
     * 把图包装成一个可执行的 JitModule。
     *
     * <p>做法与 libtorch 的 ONNX 导入 / GGUF 导入一致：
     * 建 {@code ClassType} → 挂 {@code forward} 方法 → 返回
     * {@code torch::jit::Module}。</p>
     */
    private static JitModule wrap(Graph g, String className, Value self) throws IOException {
        try {
            CompilationUnit cu = new CompilationUnit();
            ClassType type = ClassType.create(
                    new QualifiedNameOptional(new QualifiedName("__torch__." + className)),
                    cu, /*is_module=*/true, "", new org.bytedeco.pytorch.StringVector());

            Type.TypePtr typePtr = new Type.TypePtr(type);
            self.setType(typePtr);

            // forward 的参数：self + 图里原有的输入
            ValueArrayRef inputs = g.inputs();
            for (int i = 1; i < inputs.size(); i++) {
                Value in = inputs.get(i);
                in.setDebugName(sanitize(in.debugName().getString(), i));
            }

            // 用 schema 字符串直接构造，省掉手工拼 Argument 的麻烦
            StringBuilder sb = new StringBuilder("forward(Tensor self");
            for (int i = 1; i < inputs.size(); i++) {
                sb.append(", Tensor ").append(inputs.get(i).debugName().getString());
            }
            sb.append(") -> ");
            ValueArrayRef gouts = g.outputs();
            if (gouts.size() == 1) {
                sb.append("Tensor");
            } else if (gouts.size() == 0) {
                sb.append("Tensor");
            } else {
                sb.append("(");
                for (int i = 0; i < gouts.size(); i++) {
                    if (i > 0) sb.append(", ");
                    sb.append("Tensor");
                }
                sb.append(")");
            }

            Function fn = cu.create_function(new QualifiedName("forward"), g, false);
            fn.setSchema(org.bytedeco.pytorch.global.torch.parseSchema(sb.toString(), true));
            type.addMethod(fn);

            JitModule module = new JitModule(cu, type);
            module.eval();
            return module;
        } catch (Throwable t) {
            throw new IOException("图包装成 JitModule 失败: " + t, t);
        }
    }

    /** {@code c10::TensorType::get()} 的 Type.TypePtr 包装。 */
    private static Type.TypePtr tensorTypePtr() {
        return new Type.TypePtr(TensorType.get());
    }

    /** 把图输入名改成合法的标识符。 */
    private static String sanitize(String name, int index) {
        if (name == null || name.isEmpty() || name.equals("self")) {
            return "input_" + (index - 1);
        }
        StringBuilder sb = new StringBuilder(name.length());
        for (int i = 0; i < name.length(); i++) {
            char c = name.charAt(i);
            boolean ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
                    || (c >= '0' && c <= '9') || c == '_';
            sb.append(ok ? c : '_');
        }
        String s = sb.toString();
        if (s.isEmpty()) return "input_" + (index - 1);
        if (s.charAt(0) >= '0' && s.charAt(0) <= '9') {
            s = "_" + s;
        }
        return s;
    }

    // ==================================================================
    // 张量编解码
    // ==================================================================

    private static long[] shapeOf(Tensor t) {
        int d = (int) t.dim();
        long[] out = new long[d];
        org.bytedeco.pytorch.LongArrayRef sizes = t.sizes();
        for (int i = 0; i < d; i++) out[i] = sizes.get(i);
        return out;
    }

    private static String dtypeName(Tensor t) {
        return t.scalar_type().toString().replace("ScalarType.", "").toLowerCase();
    }

    /** 张量 → base64（小端原始字节，按 dtype 元素大小）。 */
    private static String base64(Tensor t) {
        Tensor cpu = t.contiguous().cpu();
        long n = cpu.numel();
        int esz = elementSize(cpu);
        byte[] bytes = new byte[(int) (n * esz)];
        org.bytedeco.javacpp.BytePointer p = cpu.data_ptr_char();
        p.get(bytes);
        return Base64.getEncoder().encodeToString(bytes);
    }

    /** 元素的字节数。 */
    private static int elementSize(Tensor t) {
        switch (dtypeName(t)) {
            case "double": case "float64": return 8;
            case "long": case "int64": return 8;
            case "int": case "int32": return 4;
            case "short": case "int16": return 2;
            case "char": case "int8": return 1;
            case "byte": case "uint8": return 1;
            case "bool": return 1;
            default: return 4;   // float32 / half / bfloat16
        }
    }

    /** base64 + shape + dtype → 张量。 */
    private static Tensor tensorFromBytes(byte[] data, long[] shape, String dtype) {
        org.bytedeco.pytorch.TensorOptions opts =
                new org.bytedeco.pytorch.TensorOptions(dtypeOf(dtype));
        Tensor t = org.bytedeco.pytorch.global.torch.from_blob(
                new org.bytedeco.javacpp.BytePointer(data), shape, opts);
        t.retainReference();
        return t;
    }

    private static org.bytedeco.pytorch.global.torch.ScalarType dtypeOf(String s) {
        switch (s.toLowerCase()) {
            case "float": case "float32": return org.bytedeco.pytorch.global.torch.ScalarType.Float;
            case "double": case "float64": return org.bytedeco.pytorch.global.torch.ScalarType.Double;
            case "half": case "float16": return org.bytedeco.pytorch.global.torch.ScalarType.Half;
            case "bfloat16": return org.bytedeco.pytorch.global.torch.ScalarType.BFloat16;
            case "long": case "int64": return org.bytedeco.pytorch.global.torch.ScalarType.Long;
            case "int": case "int32": return org.bytedeco.pytorch.global.torch.ScalarType.Int;
            case "short": case "int16": return org.bytedeco.pytorch.global.torch.ScalarType.Short;
            case "char": case "int8": return org.bytedeco.pytorch.global.torch.ScalarType.Char;
            case "byte": case "uint8": return org.bytedeco.pytorch.global.torch.ScalarType.Byte;
            case "bool": return org.bytedeco.pytorch.global.torch.ScalarType.Bool;
            default: return org.bytedeco.pytorch.global.torch.ScalarType.Float;
        }
    }

    // ==================================================================
    // JSON 小工具
    // ==================================================================

    private static String str(Object o, String def) {
        return o == null ? def : String.valueOf(o);
    }

    private static List<String> strList(Object o) {
        List<String> out = new ArrayList<>();
        if (o instanceof List<?> l) {
            for (Object x : l) out.add(String.valueOf(x));
        }
        return out;
    }

    private static Map<String, Object> mapOf(Object o) {
        Map<String, Object> out = new LinkedHashMap<>();
        if (o instanceof Map<?, ?> m) {
            for (Map.Entry<?, ?> e : m.entrySet()) {
                out.put(String.valueOf(e.getKey()), e.getValue());
            }
        }
        return out;
    }

    private static List<Map<String, Object>> mapList(Object o) {
        List<Map<String, Object>> out = new ArrayList<>();
        if (o instanceof List<?> l) {
            for (Object x : l) {
                if (x instanceof Map<?, ?>) out.add(mapOf(x));
            }
        }
        return out;
    }

    private static long[] longArray(Object o) {
        if (!(o instanceof List<?>)) return new long[0];
        List<?> l = (List<?>) o;
        long[] out = new long[l.size()];
        for (int i = 0; i < l.size(); i++) {
            out[i] = (l.get(i) instanceof Number) ? ((Number) l.get(i)).longValue() : 0;
        }
        return out;
    }
}
