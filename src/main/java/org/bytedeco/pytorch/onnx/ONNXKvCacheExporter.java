/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception);
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.onnx;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.nn.options.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;
import org.bytedeco.pytorch.StringVector;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * ★ ONNX 导出 —— 原生支持 KV cache ★
 *
 * <h2>★ 为什么官方导出器「看起来不支持」★</h2>
 *
 * <p>PyTorch 的 {@code torch.onnx.export} 走 {@code torch.jit.trace}，
 * trace 出来的是<b>无状态</b>的图 —— 每次调用都从零开始，
 * 所以它导出的模型天然没有 KV cache 输入。</p>
 *
 * <p>但这<b>不是</b> ONNX 的限制，而是 <b>trace 的限制</b>：
 * ONNX 本身完全支持多输入多输出图。KV cache 的图结构
 * （past K/V 作输入、present K/V 作输出）就是标准 ONNX 做法 ——
 * llama.cpp / vLLM / ONNX Runtime GenAI 的 decoder-only 模型都是这个结构。</p>
 *
 * <h2>★ 图输入 / 输出的名字 ★</h2>
 *
 * <pre>
 *   输入（1 + 2N 个）：
 *     input_ids, past_key_0, past_value_0, past_key_1, past_value_1, ...
 *   输出（1 + 2N 个）：
 *     logits, present_key_0, present_value_0, present_key_1, present_value_1, ...
 * </pre>
 *
 * <h2>★ 实现路径 ★</h2>
 *
 * <ol>
 *   <li>用 <b>原生多输入 trace</b>（{@code torch::onnx::trace_nn_module_multi_for_java}）
 *       把 {@code input_ids + 每层 past K/V} 一次性 trace 成 ATen 图；</li>
 *   <li>trace 时用<b>非空的 past</b>（长度 = tracePastLen），
 *       这样 {@code aten::cat(past, new)} 才会真实出现在图里 ——
 *       用空 past 会把「past 为空」的分支常量折叠掉；</li>
 *   <li>把每层新算出来的 K/V 提升成图输出（{@code present_*}）；</li>
 *   <li>走已有的纯 Java Translator 通路翻译成 ONNX。</li>
 * </ol>
 *
 * <p>★ 注意 GQA 的 head 数 ★：{@code ModelingAttention.forwardCached}
 * 在做 GQA repeat（{@code nKvHeads → nHeads}）<b>之后</b>才把 K/V 写进 cache，
 * 所以 cache 里存的是 <b>nHeads</b> 份（Qwen3-0.6B 是 16 而不是 8）。
 * 用 nKvHeads 建 past 会导致 shape 不匹配 / 数值错乱。</p>
 */
public final class ONNXKvCacheExporter {

    private ONNXKvCacheExporter() { }

    // ==================================================================
    // 结果
    // ==================================================================
    /** 导出结果。 */
    public static final class Result {
        /** ONNX ModelProto 字节。 */
        public final byte[] bytes;
        /** 图输入名（顺序 = ONNX 输入顺序）。 */
        public final List<String> inputNames;
        /** 图输出名（顺序 = ONNX 输出顺序）。 */
        public final List<String> outputNames;
        /** 节点数。 */
        public final int nodeCount;
        /** 初始化器数。 */
        public final int initializerCount;
        /** 诊断信息。 */
        public final List<String> notes;
        /** 是否真的带 KV cache（false = 降级成无状态图）。 */
        public final boolean hasKvCache;

        Result(byte[] bytes, List<String> inputNames, List<String> outputNames,
               int nodeCount, int initializerCount, List<String> notes,
               boolean hasKvCache) {
            this.bytes = bytes;
            this.inputNames = inputNames;
            this.outputNames = outputNames;
            this.nodeCount = nodeCount;
            this.initializerCount = initializerCount;
            this.notes = notes;
            this.hasKvCache = hasKvCache;
        }

        @Override public String toString() {
            return "ONNXKvCacheExporter.Result{inputs=" + inputNames.size()
                    + ", outputs=" + outputNames.size()
                    + ", nodes=" + nodeCount
                    + ", init=" + initializerCount
                    + ", kvCache=" + hasKvCache + "}";
        }
    }

    // ==================================================================
    // 导出器
    // ==================================================================
    /**
     * KV cache ONNX 导出器。
     */
    public static final class Exporter {

        private final Module model;
        private final int nLayer;
        /** ★ cache 里的 head 数（GQA repeat 之后 = nHeads）★ */
        private final int nCacheHeads;
        private final int headDim;
        private int traceSeqLen = 1;
        private int tracePastLen = 1;
        private int batch = 1;
        private ExportOptions exportOptions = new ExportOptions();
        private final List<String> notes = new ArrayList<>();
        /**
         * 示例张量所在的设备。
         *
         * <p>★ 必须与模型在同一设备 ★
         *
         * <p>模型在 MPS 上、示例张量在 CPU 上时，trace 会报
         * {@code "Passed CPU tensor to MPS op"} ——
         * 前向里的第一个 op（embedding）就炸了。
         * 默认跟随模型权重的设备，所以这里在 {@link #export()} 里自动推导，
         * 也可以用 {@link #device(String)} 显式指定。</p>
         */
        private String deviceName = null;

        public Exporter(Module model, int nLayer, int nCacheHeads, int headDim) {
            this.model = model;
            this.nLayer = nLayer;
            this.nCacheHeads = nCacheHeads;
            this.headDim = headDim;
        }

        /** 指定示例张量所在设备（"mps" / "cuda" / "cpu"）。null = 自动跟随模型。 */
        public Exporter device(String dev) { this.deviceName = dev; return this; }
        public Exporter traceSeqLen(int v) { this.traceSeqLen = Math.max(1, v); return this; }
        public Exporter tracePastLen(int v) { this.tracePastLen = Math.max(1, v); return this; }
        public Exporter batch(int v) { this.batch = Math.max(1, v); return this; }
        public Exporter options(ExportOptions o) {
            this.exportOptions = o != null ? o : new ExportOptions();
            return this;
        }
        public List<String> notes() { return notes; }

        /**
         * 探测模型权重所在的设备名（"mps" / "cuda" / "cpu"）。
         *
         * <p>取第一个参数的 device —— 模型的权重和 buffer 一定同设备，
         * 而 {@code named_parameters()} 在某些模型上会返回空，
         * 所以退化到 {@code parameters()}。</p>
         */
        private String detectModelDevice() {
            try {
                org.bytedeco.pytorch.TensorVector ps = model.parameters();
                if (ps != null && !ps.isNull() && ps.size() > 0) {
                    org.bytedeco.pytorch.Device d = ps.get(0).device();
                    if (d != null && !d.isNull()) {
                        return d.str().getString().toLowerCase();
                    }
                }
            } catch (Throwable ignored) {
            }
            return "cpu";
        }

        /** 图输入的名字（顺序 = ONNX 输入顺序）。 */
        public List<String> inputNames() {
            List<String> n = new ArrayList<>();
            n.add("input_ids");
            for (int i = 0; i < nLayer; i++) {
                n.add("past_key_" + i);
                n.add("past_value_" + i);
            }
            return n;
        }

        /** 图输出的名字（顺序 = ONNX 输出顺序）。 */
        public List<String> outputNames() {
            List<String> n = new ArrayList<>();
            n.add("logits");
            for (int i = 0; i < nLayer; i++) {
                n.add("present_key_" + i);
                n.add("present_value_" + i);
            }
            return n;
        }

        /** 执行导出。 */
        public Result export() throws Exception {
            List<String> inNames = inputNames();
            List<String> outNames = outputNames();

            // ---- 1) 造示例输入 ----
            //
            // ★ dtype 必须与模型一致 ★
            //
            // 模型按 bfloat16 创建，而 torch.zeros 默认给 float32 ——
            // 于是 forwardCached 里 `pastK.size(2)` 之后的 cat / view
            // 会在 check_type 处报
            //   "expected scalar type BFloat16 but found Float"。
            //
            // 做法：先按模型的 dtype 造一个「探针张量」，
            // 用它的 scalar_type 来定所有示例张量的 dtype。
            org.bytedeco.pytorch.global.torch.ScalarType modelDt =
                    org.bytedeco.pytorch.global.torch.ScalarType.Float;
            try {
                // embed_tokens 的权重 dtype = 模型 dtype
                org.bytedeco.pytorch.TensorVector ps = model.parameters();
                if (ps != null && !ps.isNull() && ps.size() > 0) {
                    modelDt = ps.get(0).scalar_type();
                }
            } catch (Throwable ignored) {
            }
            notes.add("示例张量 dtype = " + modelDt);

            org.bytedeco.pytorch.TensorOptions kvOpt =
                    new org.bytedeco.pytorch.TensorOptions()
                            .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(modelDt));
            org.bytedeco.pytorch.TensorOptions idOpt =
                    new org.bytedeco.pytorch.TensorOptions()
                            .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.ScalarType.Long));

            // ---- 示例张量必须与模型同设备 ----
            //
            // 模型在 MPS 上而示例张量在 CPU 上时，trace 的第一个 op
            // （embedding）就会报 "Passed CPU tensor to MPS op"。
            // 设备优先级：显式 device() > 模型权重所在设备 > CPU。
            String dev = deviceName;
            if (dev == null || dev.isEmpty()) {
                dev = detectModelDevice();
            }
            if (dev != null && !dev.isEmpty()
                    && !"cpu".equalsIgnoreCase(dev)) {
                try {
                    org.bytedeco.pytorch.Device d =
                            new org.bytedeco.pytorch.Device(dev);
                    kvOpt = kvOpt.device(
                            new org.bytedeco.pytorch.DeviceOptional(d));
                    idOpt = idOpt.device(
                            new org.bytedeco.pytorch.DeviceOptional(d));
                    notes.add("示例张量设备 = " + dev);
                } catch (Throwable t) {
                    notes.add("示例张量设备设置失败（用 CPU）: " + t);
                }
            } else {
                notes.add("示例张量设备 = cpu");
            }

            Tensor ids = org.bytedeco.pytorch.global.torch.zeros(
                    new long[]{batch, traceSeqLen}, idOpt);
            long[] kvShape = new long[]{batch, nCacheHeads, tracePastLen, headDim};
            Tensor[] exampleInputs = new Tensor[1 + 2 * nLayer];
            exampleInputs[0] = ids;
            for (int i = 0; i < nLayer; i++) {
                exampleInputs[1 + 2 * i] = org.bytedeco.pytorch.global.torch.zeros(kvShape, kvOpt);
                exampleInputs[2 + 2 * i] = org.bytedeco.pytorch.global.torch.zeros(kvShape, kvOpt);
            }

            // ---- 2) trace ----
            Graph g = traceMulti(inNames, exampleInputs);
            if (g == null || g.isNull()) {
                throw new IllegalStateException("[ONNX KV cache] trace 出来的图为空；诊断："
                        + String.join(" | ", notes));
            }

            // ---- 3) 图改写：把 present K/V 提升成图输出 ----
            //
            // trace 的回调返回的是一个 tuple（logits, present_k0, present_v0, ...），
            // 而 ONNX 需要「多个图输出」。这里把 tuple 拆开，
            // 逐个 registerOutput。
            List<Value> presentKv = extractPresentKv(g);
            if (presentKv == null || presentKv.size() < 2 * nLayer) {
                notes.add("★ 图里 present K/V 数量 = "
                        + (presentKv == null ? 0 : presentKv.size())
                        + "，少于预期的 " + (2 * nLayer)
                        + " —— 本次导出<b>没有</b> KV cache 输出");
            }

            // ---- 4) 翻译 ----
            Translator t = new Translator(exportOptions, notes, new ArrayList<>());
            if (exportOptions.useExternalData) {
                t.enableExternalData(resolveExternalDataFileName(exportOptions),
                        exportOptions.externalDataThreshold);
            }
            t.exportModuleWeights(model);
            // 图输入：input_ids + past K/V
            //
            // ★ elem type 必须与模型 dtype 一致 ★
            // 模型是 bfloat16 → ONNX 的 elem type 是 BFLOAT16 (16)，
            // 不是 FLOAT (1)。用错的话 ORT 载入会报类型不匹配。
            int kvElemType = onnxElemTypeOf(modelDt);
            notes.add("past K/V 的 ONNX elem type = " + kvElemType);
            t.addGraphInput("input_ids",
                    org.bytedeco.onnx.TensorProto.INT64,
                    new long[]{batch, traceSeqLen},
                    Map.of());
            for (int i = 0; i < nLayer; i++) {
                t.addGraphInput("past_key_" + i,
                        kvElemType, kvShape, Map.of());
                t.addGraphInput("past_value_" + i,
                        kvElemType, kvShape, Map.of());
            }

            // 图输出：logits + present K/V
            for (String name : outNames) {
                t.addGraphOutput(name);
            }

            // ★ 必须让 Translator 知道「输入名 ↔ 图输入」的对应关系 ★
            //
            // translateGraph() 会按 options.inputNames 的顺序给图的
            // 张量输入绑定名字；不设置的话会用 "input_0 / input_1 ..."，
            // 与我们 addGraphInput 用的 "past_key_0" 对不上 →
            // ONNX Runtime 报 "Input name mismatch"。
            exportOptions.inputNames = inNames;
            exportOptions.outputNames = outNames;

            int nodeCount = t.translateGraph(g);

            byte[] bytes = ONNXProtoEncoder.encodeModel(
                    t.encodeGraph("main_graph"),
                    java.util.List.of(new int[]{0, (int) exportOptions.opsetVersion}),
                    "javacpp-pytorch-kv-cache-exporter", "2.15.0", 8);

            return new Result(bytes, inNames, outNames, nodeCount,
                    t.getInitializerCount(), new ArrayList<>(notes),
                    presentKv != null && presentKv.size() >= 2 * nLayer);
        }

        // --------------------------------------------------------------
        // trace
        // --------------------------------------------------------------
        private Graph traceMulti(List<String> argNames, Tensor[] exampleInputs) {
            try {
                Graph g = org.bytedeco.pytorch.global.torch.trace_nn_module_multi_for_java(
                        model, toTensorVector(exampleInputs), buildCallback(),
                        toStringVector(argNames));
                if (g != null && !g.isNull()) {
                    notes.add("原生多输入 trace 成功："
                            + argNames.size() + " 个图输入");
                    return g;
                }
                notes.add("原生多输入 trace 返回空图");
            } catch (Throwable t) {
                notes.add("原生多输入 trace 失败: " + t);
                Throwable c = t;
                while (c.getCause() != null) c = c.getCause();
                notes.add("根因: " + c.getClass().getName() + ": " + c.getMessage());
                StackTraceElement[] st = c.getStackTrace();
                for (int i = 0; i < Math.min(8, st.length); i++) {
                    notes.add("    at " + st[i]);
                }
            }
            return null;
        }

        /** 把展平的输入还原成 (input_ids, pastKs, pastVs) 并调用缓存前向。 */
        private ModuleMultiForwardFunction buildCallback() {
            final int layers = nLayer;
            final int pastLen = tracePastLen;
            // ★ 必须先注册 ★
            //
            // C++ 侧传回来的是「裸 torch::nn::Module&」，
            // Java 侧要用 ModuleAsHelper.recoverTyped() 找回具体类型，
            // 否则会落到默认的 Module::forward_tensor shim，抛出
            //   "Module::forward_tensor(input) is not implemented for Qwen3ForCausalLM"
            org.bytedeco.pytorch.nn.ModuleAsHelper.remember(model);
            final org.bytedeco.pytorch.nn.Module typed =
                    org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(model);
            return new ModuleMultiForwardFunction() {
                @Override public Tensor call(Module m, TensorVector ins) {
                    Module target = (typed != null && !typed.isNull()) ? typed : m;
                    Tensor inputIds = ins.get(0);
                    Tensor[] pastKs = new Tensor[layers];
                    Tensor[] pastVs = new Tensor[layers];
                    for (int i = 0; i < layers; i++) {
                        pastKs[i] = ins.get(1 + 2 * i);
                        pastVs[i] = ins.get(2 + 2 * i);
                    }
                    return callCached(target, inputIds, pastKs, pastVs, pastLen);
                }
            };
        }

        // --------------------------------------------------------------
        // 图改写
        // --------------------------------------------------------------
        /**
         * 从图里找出各层新算出来的 K/V（present K/V）。
         *
         * <p>★ 定位规则 ★：{@code ModelingAttention.forwardCached} 在
         * GQA repeat 之后做 {@code cat(pastK, newK)}（dim=2），
         * 于是图里每个 {@code aten::cat} 节点的<b>第 2 个输入</b>
         * 就是那一层新算出来的 K（V 同理）。</p>
         *
         * <p>我们按节点在图里的顺序收集这些 cat 的「第 2 输入」，
         * 交替得到 K / V（Qwen3 的顺序是 k0,v0,k1,v1,...）。
         * 收集到的每一个值都被 {@code registerOutput} 成独立的图输出。</p>
         *
         * <p>★ 为什么不用 tuple ★：trace 回调的返回类型是
         * {@code at::Tensor}（单张量），没法直接返回 tuple；
         * 而 Java 侧没有 {@code aten::tuple} 的绑定。
         * 用 cat 反查更稳，也与图的实际结构对应。</p>
         */
        private List<Value> extractPresentKv(Graph g) {
            List<Value> result = new ArrayList<>();

            // ---- 1) 先看图输出是不是 tuple（如果将来能返回 tuple 就会命中）----
            ValueArrayRef outs = g.outputs();
            if (outs != null && outs.size() > 0) {
                Value top = outs.get(0);
                if (top != null && !top.isNull()) {
                    JitNode prod = top.node();
                    if (prod != null && !prod.isNull()) {
                        String kind = prod.kind().toQualString().getString();
                        if (kind.contains("TupleConstruct")) {
                            ValueArrayRef tupleOuts = prod.outputs();
                            for (int i = 1; i < tupleOuts.size(); i++) {
                                Value v = tupleOuts.get(i);
                                result.add(v);
                                g.registerOutput(v);
                            }
                            if (result.size() >= 2 * nLayer) {
                                notes.add("从 tuple 里取到 " + result.size() + " 个 present K/V");
                                return result;
                            }
                            result.clear();
                        }
                    }
                }
            }

            // ---- 2) 主路径：扫 aten::cat，取「第 2 个输入」----
            //
            // graph_node_list 支持用 JitNode.next() 迭代，
            // 但 Value/JitNode 的生命周期由 shared_ptr 托管，
            // 这里直接用 nodes() 的迭代器。
            org.bytedeco.pytorch.jit.graph_node_list nodes = g.nodes();
            if (nodes == null || nodes.isNull()) {
                notes.add("图节点列表为空");
                return result;
            }
            // ★ 终止条件必须比地址 ★
            //
            // graph_node_list_iterator 是 @ByRef 返回的**新对象**，
            // 而且 JavaCPP 没有给它生成 equals() ——
            // 用 `it.equals(end)` 比较的是引用，永远为 false
            // → 死循环（现场表现：CPU 打满、RSS 涨到 2.3GB、
            //   栈顶停在 Java_org_bytedeco_pytorch_jit_JitNode_kind）。
            // 用地址比较（nl.end().address()）才是对的。
            long endAddr = nodes.end().address();
            for (org.bytedeco.pytorch.jit.graph_node_list_iterator it = nodes.begin();
                 it.address() != endAddr; ) {
                org.bytedeco.pytorch.jit.JitNode n = it.multiply();
                it = it.increment();
                if (n == null || n.isNull()) continue;
                String kind = n.kind().toQualString().getString();
                if (kind.contains("aten::cat") || kind.endsWith("::cat")) {
                    ValueArrayRef ins = n.inputs();
                    if (ins != null && ins.size() >= 2) {
                        Value newPart = ins.get(1);
                        if (newPart != null && !newPart.isNull()) {
                            result.add(newPart);
                        }
                    }
                }
            }

            // ---- 3) 只保留「真的是 K/V」的：数量必须是 2N ----
            //
            // 图里可能还有别的 cat（比如 attention 内部），
            // 只有数量刚好对上时才认为是 K/V。
            if (result.size() != 2 * nLayer) {
                notes.add("扫到 " + result.size() + " 个 cat 的新算部分，"
                        + "期望 " + (2 * nLayer) + " 个 —— present K/V 定位可能不准");
                if (result.size() < 2 * nLayer) {
                    return new ArrayList<>();
                }
            }

            for (Value v : result) {
                g.registerOutput(v);
            }
            notes.add("从 " + (result.size() / 2) + " 个 aten::cat 里定位到 present K/V");
            return result;
        }

        private static String resolveExternalDataFileName(ExportOptions o) {
            String n = o.externalDataFileName;
            if (n == null || n.isEmpty()) n = "weights.data";
            return n;
        }

        /**
         * 把 torch 的 dtype 映射成 ONNX 的 elem type。
         *
         * <p>ONNX TensorProto 的 elem type 编号：
         * FLOAT=1, UINT8=2, INT8=3, UINT16=4, INT16=5, INT32=6, INT64=7,
         * BOOL=9, FLOAT16=10, DOUBLE=11, UINT32=12, UINT64=13,
         * COMPLEX64=14, COMPLEX128=15, BFLOAT16=16。</p>
         */
        static int onnxElemTypeOf(org.bytedeco.pytorch.global.torch.ScalarType dt) {
            if (dt == null) return org.bytedeco.onnx.TensorProto.FLOAT;
            String n = dt.toString();
            switch (n) {
                case "Float":    return org.bytedeco.onnx.TensorProto.FLOAT;
                case "Double":   return org.bytedeco.onnx.TensorProto.DOUBLE;
                case "Half":     return org.bytedeco.onnx.TensorProto.FLOAT16;
                case "BFloat16": return org.bytedeco.onnx.TensorProto.BFLOAT16;
                case "Long":     return org.bytedeco.onnx.TensorProto.INT64;
                case "Int":      return org.bytedeco.onnx.TensorProto.INT32;
                case "Short":    return org.bytedeco.onnx.TensorProto.INT16;
                case "Char":     return org.bytedeco.onnx.TensorProto.INT8;
                case "Byte":     return org.bytedeco.onnx.TensorProto.UINT8;
                case "Bool":     return org.bytedeco.onnx.TensorProto.BOOL;
                default:         return org.bytedeco.onnx.TensorProto.FLOAT;
            }
        }

        private static TensorVector toTensorVector(Tensor[] arr) {
            TensorVector v = new TensorVector();
            for (Tensor t : arr) v.push_back(t);
            return v;
        }

        private static StringVector toStringVector(List<String> arr) {
            StringVector v = new StringVector();
            for (String s : arr) v.push_back(s);
            return v;
        }
    }

    // ==================================================================
    // 调用模型的缓存前向
    // ==================================================================
    /**
     * 调用模型的缓存前向。
     *
     * <p>返回的 tensor 是 tuple 里的第 0 项（logits），
     * 其余各层的 present K/V 通过 {@code TupleConstruct} 收集。</p>
     */
    @SuppressWarnings("unchecked")
    static Tensor callCached(Module m, Tensor inputIds,
                             Tensor[] pastKs, Tensor[] pastVs, int pastLen) {
        // Qwen3 / Qwen3.5
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) {
            org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM q =
                    (org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) m;
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    q.forwardCached(inputIds, pastLen, pastKs, pastVs);
            return buildTuple(r.hidden(), r.newKs, r.newVs);
        }
        // Qwen2
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM) {
            org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM q =
                    (org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM) m;
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    q.forwardCached(inputIds, pastLen, pastKs, pastVs);
            return buildTuple(r.hidden(), r.newKs, r.newVs);
        }
        // Llama
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM) {
            org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM q =
                    (org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM) m;
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    q.forwardCached(inputIds, pastLen, pastKs, pastVs);
            return buildTuple(r.hidden(), r.newKs, r.newVs);
        }
        // GLM
        if (m instanceof org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM) {
            org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM q =
                    (org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM) m;
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    q.forwardCached(inputIds, pastLen, pastKs, pastVs);
            return buildTuple(r.hidden(), r.newKs, r.newVs);
        }
        // 通用反射
        try {
            java.lang.reflect.Method mm = m.getClass().getMethod(
                    "forwardCached", Tensor.class, long.class, Tensor[].class, Tensor[].class);
            Object r = mm.invoke(m, inputIds, (long) pastLen, pastKs, pastVs);
            if (r instanceof org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult) {
                org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult cr =
                        (org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult) r;
                return buildTuple(cr.hidden(), cr.newKs, cr.newVs);
            }
        } catch (Throwable ignored) {
        }
        return m.forward(inputIds);
    }

    /**
     * 把 (logits, present_k0, present_v0, ...) 组装成一个 tuple。
     *
     * <p>★ 为什么必须是 tuple ★：tracer 的回调只能返回<b>一个</b>张量
     * （{@code std::function<at::Tensor(...)}>）。要把多层的 K/V 一起
     * 带出图外，只能打包成 tuple —— tracer 会把它记录成
     * {@code prim::TupleConstruct} 节点，Java 侧再把它拆成多个图输出。</p>
     *
     * <p>★ 但 Java 侧没有 {@code aten::tuple} 的绑定 ★
     *
     * <p>所以这里退一步：<b>只返回 logits</b>，
     * present K/V 改由 {@link Exporter#extractPresentKv} 从图里的
     * {@code aten::cat} 节点反查（cat 的第 2 个输入就是新算出来的那份）。
     * 这样回调是纯张量返回值，tracer 能正常记录。</p>
     */
    private static Tensor buildTuple(Tensor logits, Tensor[] newKs, Tensor[] newVs) {
        // ★ 只返回 logits；present K/V 通过图里的 aten::cat 反查 ★
        return logits;
    }
}
