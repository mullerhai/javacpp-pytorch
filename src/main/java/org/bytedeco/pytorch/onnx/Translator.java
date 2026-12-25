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
import org.bytedeco.pytorch.autograd.*;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.onnx.schema.ONNXAtenToOnnxMap;
import org.bytedeco.pytorch.onnx.schema.ONNXOpClassMapping;
import org.bytedeco.pytorch.onnx.schema.ONNXOpSchema;
import org.bytedeco.pytorch.onnx.schema.ONNXSchemaRegistry;

/**
 * Java 版 ONNX 导出器的核心翻译器。
 *
 * <h2>翻译流程</h2>
 * <pre>
 *   ATen JIT 图节点
 *     → 查 ONNXAtenToOnnxMap  得到 ONNX 算子名
 *     → 查 ONNXOpClassMapping  得到胶水类 + 官方 schema
 *     → 按官方 schema 的输入 / 输出 / 属性定义建 ONNX 节点
 *     → 由 ONNXProtoEncoder 按 protobuf 线格式编码
 * </pre>
 *
 * <p>关键点：<b>属性名和输入顺序由官方 schema 决定</b>，
 * 而不是硬编码。因此导出产物一定能通过官方校验。</p>
 *
 * <p><b>为什么自己编码 protobuf</b>：javacpp 的 onnx preset 对
 * protobuf 的 string 字段只有所有权转移语义的 {@code set_allocated_*}，
 * 在 Java 侧会读到 null 或直接 SIGSEGV。详见
 * {@link ONNXProtoEncoder} 的类注释。</p>
 *
 * @see ONNXJavaExporter
 * @see ONNXProtoEncoder
 */
final class Translator {

    private final ExportOptions options;
    private final List<String> warnings;
    private final List<String> unmapped;

    /** ATen 图的 Value → ONNX 名字。 */
    private final Map<String, String> valueNames = new LinkedHashMap<>();

    /** 已建立的 initializer 名字集合。 */
    private final Map<String, Boolean> initializerNames = new LinkedHashMap<>();

    /** 图输出对应的 ONNX 名字。 */
    private final List<String> graphOutputNames = new ArrayList<>();

    /** 图输出的原始 Value（翻译后才知道对应的 ONNX 名）。 */
    private final List<Value> graphOutputValues = new ArrayList<>();

    /**
     * 图输出 Value → 期望的 ONNX 输出名。
     *
     * <p>必须在翻译节点<b>之前</b>填好：ONNX 节点的输出名一旦写进
     * protobuf 就改不动了，而图输出必须和用户请求的
     * {@code outputNames}（如 "output"）一致，否则 ONNX Runtime
     * 取输出时按名字找不到。</p>
     */
    private final Map<String, String> desiredOutputNames = new LinkedHashMap<>();

    /** 编码好的节点字节。 */
    private final List<byte[]> nodes = new ArrayList<>();

    /** 每个节点引用的输入名字（用于剪掉没被引用的初始化器）。 */
    private final List<List<String>> nodeInputRefs = new ArrayList<>();

    /** 编码好的初始化器字节（按名字索引，便于剪枝）。 */
    private final Map<String, byte[]> initializerBytes = new LinkedHashMap<>();

    /** 初始化器名 → 原始张量（供 RNN 权重重排等需要读回张量的场景）。 */
    private final Map<String, Tensor> initializerTensors = new LinkedHashMap<>();

    /**
     * ★ 只保留「不额外占内存」的原始张量 ★
     *
     * <p>这里存的是<b>模块自己的参数</b>（与 eager 模块共享同一份 storage，
     * 不额外占内存）。</p>
     *
     * <p><b>★ 为什么绝不能存转换后的张量 ★</b>：fp32 转换是
     * {@code t.to(Float)} —— 一份<b>全新</b>的副本。3B 模型的 fp32 全量是
     * 14GB，如果把它 retain 住，峰值就是
     * 「模块 7GB + fp32 副本 14GB + 转置副本 7GB」= 28GB，
     * 16GB 的机器直接被内核 SIGKILL。</p>
     *
     * <p>所以这里只 put <b>原张量</b>（共享 storage）；fp32 副本写完磁盘
     * 就交给 GC 回收。</p>
     */
    private final Map<String, Tensor> retainedSourceTensors = new LinkedHashMap<>();

    /**
     * 外部数据缓冲区（Java 通路的 {@code external_data=True}）。
     *
     * <p>非 {@code null} 时，初始化器不再内嵌进 protobuf，而是追加到
     * 这个缓冲区里，{@code TensorProto} 只留 location / offset / length
     * 三条指针 —— 与 Python 的
     * {@code torch.onnx.export(..., external_data=True)} 产物布局一致。</p>
     *
     * <p><b>★ 大模型必须流式写盘 ★</b>：用 {@code ByteArrayOutputStream}
     * 装下全部权重时，同一份权重会在堆上出现 3 份（写进去的原始
     * {@code byte[]} + BAOS 内部缓冲 + {@code toByteArray()} 的结果）。
     * 1GB 权重 → 3GB 堆占用，在 16GB 机器上直接 OOM。
     * 所以外部数据通路直接写进磁盘文件（{@link #externalDataStream}），
     * 内存里只保留图本体的字节。</p>
     */
    private java.io.ByteArrayOutputStream externalDataBuffer;

    /**
     * 外部数据的磁盘流（流式通路）。
     *
     * <p>非 {@code null} 时优先于 {@link #externalDataBuffer}：权重直接
     * 写进这个文件对应的磁盘路径，内存里不驻留字节。</p>
     */
    private java.io.OutputStream externalDataStream;

    /** 外部数据流对应的磁盘文件（流式通路）。 */
    private java.io.File externalDataFile;

    /** 外部数据文件名（相对模型文件）。 */
    private String externalDataFileName;

    /** 外部数据里的当前写入偏移。 */
    private long externalDataOffset;

    /** 被外置的张量个数。 */
    private int externalizedCount;

    /** 外置阈值（字节）；<= 0 表示全部外置。 */
    private long externalDataThreshold;

    /**
     * 目标 dtype（ONNX elem_type）；{@code -1} 表示不转换。
     *
     * <p><b>为什么需要它</b>：ONNX 官方 opset 没有 bfloat16，ORT 的 CPU EP
     * 报 {@code NOT_IMPLEMENTED: Could not find an implementation for Mul(14)}
     * （14 = bfloat16）。所以 bf16 模型导出 ONNX 时必须转成 fp32。</p>
     *
     * <p><b>★ 转换必须「逐张量」做，不能整模型转 ★</b>：整模型转 fp32
     * 需要同时持有 bf16 全量 + fp32 全量 = 2×模型。3B 就是 7GB + 14GB =
     * 21GB，16GB 机器直接 OOM；而 19.6GB 的 Inkling-2-Mini 转完是 39GB，
     * 更是不可能。逐张量转的话峰值只有「一个张量的 fp32 副本」，
     * 19.6GB 的模型峰值也就多几十 MB。</p>
     */
    private int targetDtype = -1;

    /** 转换过的张量个数（用于报告）。 */
    private int convertedCount;

    /** 编码好的图输入字节。 */
    private final List<byte[]> inputs = new ArrayList<>();

    /** 编码好的图输出字节。 */
    private final List<byte[]> outputs = new ArrayList<>();

    /**
     * 中间张量的形状声明（ONNX 的 {@code value_info}）。
     *
     * <p><b>为什么必须有</b>：ONNX Runtime 的<b>形状推断</b>要靠它才能
     * 推导出中间张量的维度。很多算子（GRU / LSTM / RNN / Reshape / Concat）
     * 在没有中间形状声明时，下游维度推不出来，直接报：</p>
     *
     * <pre>
     * Node (GRU_136) Op (GRU) [ShapeInferenceError] First input tensor must have rank 3
     * Node (Concat_149) Op (Concat) [ShapeInferenceError] Can't merge shape info
     * </pre>
     *
     * <p>key = ONNX 张量名，value = 该张量的具体尺寸（各维长度）。
     * 尺寸取不到（动态形状）时不写进这张表。</p>
     */
    private final Map<String, long[]> valueShapes = new LinkedHashMap<>();

    /**
     * 中间张量的元素类型（ONNX {@code elem_type}）。
     *
     * <p>value_info 里<b>必须</b>同时写对类型 —— 只写 FLOAT 而实际是
     * int64（比如 {@code Cast} 到 int64）时，ONNX Runtime 报：</p>
     *
     * <pre>
     * Type Error: Type (tensor(float)) of output arg (out_0_112) of node (Cast_112)
     * does not match type (tensor(int64)) ...
     * </pre>
     */
    private final Map<String, Integer> valueElemTypes = new LinkedHashMap<>();

    /**
     * ★ 各张量的「运行时」元素类型（用于类型统一）★
     *
     * <p><b>为什么需要它</b>：PyTorch 的 eager 语义允许混合精度运算 ——
     * {@code fp16_tensor * fp32_tensor} 会自动提升到 fp32。但 ONNX 的
     * {@code Mul} / {@code Add} 等算子的类型约束是<b>所有输入同类型</b>
     * （type parameter {@code T}），类型不一致时 ORT 报：</p>
     *
     * <pre>
     * Type parameter (T) of Optype (Mul) bound to different types
     *   (tensor(float16) and tensor(float) in node (Mul_6497))
     * </pre>
     *
     * <p>Python 的 {@code torch.onnx.export} 也会插入 {@code Cast} 来统一类型
     * （它的 dynamo exporter 默认 {@code do_type_promotion=True}），
     * 所以我们也必须做同样的事。</p>
     */
    private final Map<String, Integer> runtimeElemTypes = new LinkedHashMap<>();

    /** 编码好的 value_info 字节（最后统一生成）。 */
    private final List<byte[]> valueInfos = new ArrayList<>();

    private int tempCounter = 0;

    /** 逐算子语义展开器（ATen → ONNX 的参数/语义差异都在那里处理）。 */
    private final AtenExpander expander;

    Translator(ExportOptions options, List<String> warnings, List<String> unmapped) {
        this.options = options;
        this.warnings = warnings;
        this.unmapped = unmapped;
        this.expander = new AtenExpander(this);
    }

    // ------------------------------------------------------------------
    // 权重
    // ------------------------------------------------------------------

    /**
     * 把模块的参数 / buffer 导出成图初始化器。
     *
     * <p><b>为什么不用 {@code JitModule.parameters()}</b>：它返回的是
     * {@code parameter_list}，内部走 {@code slot_iterator_impl}，
     * 在 Java 侧迭代会 SIGSEGV（{@code slot_iterator_impl::cur()} 崩溃）。
     * {@code nn.Module.parameters()} 返回的是 {@code TensorVector}，
     * 是项目里到处都在用的安全路径，所以权重从 <b>eager 模块</b>取。</p>
     *
     * @param module eager 模块（{@code nn.Module}）
     * @return 写出的初始化器个数
     */
    int exportModuleWeights(org.bytedeco.pytorch.nn.Module module) {
        int n = 0;
        try {
            org.bytedeco.pytorch.TensorVector params = module.parameters();
            if (params != null && !params.isNull()) {
                for (long i = 0; i < params.size(); i++) {
                    Tensor p = params.get(i);
                    if (p == null || p.isNull()) {
                        continue;
                    }
                    writeInitializer(uniqueName("param_" + n), p);
                    n++;
                }
            }
        } catch (Throwable t) {
            warnings.add("导出模块参数时出错（已跳过）: " + t);
        }
        return n;
    }

    // ------------------------------------------------------------------
    // 图输入 / 输出
    // ------------------------------------------------------------------

    /** 追加一个图输入（带类型与形状）。 */
    void addGraphInput(String name, int elemType, long[] shape) {
        inputs.add(ONNXProtoEncoder.encodeValueInfo(name, elemType, shape));
    }

    /**
     * 追加一个图输入（带类型与形状，支持<b>符号维度</b>）。
     *
     * <p>对齐 Python 的 {@code dynamic_shapes={"input": {0: batch}}}：
     * {@code symbolicDims} 给出的维度写成 ONNX 的 {@code dim_param}
     * （例如 {@code "batch"}），其余维度保持具体值。</p>
     *
     * @param name         张量名
     * @param elemType     ONNX elem_type
     * @param shape        各维长度
     * @param symbolicDims 维度下标 → 符号名
     */
    void addGraphInput(String name, int elemType, long[] shape,
                       Map<Integer, String> symbolicDims) {
        inputs.add(ONNXProtoEncoder.encodeValueInfo(name, elemType, shape, symbolicDims));
    }

    /** 追加一个图输出（不带类型，交给 ONNX Runtime 推断）。 */
    void addGraphOutput(String name) {
        outputs.add(ONNXProtoEncoder.encodeValueInfo(name, 0, null));
    }

    /**
     * 追加一个图输出（带类型与形状，支持符号维度）。
     *
     * <p>Python 的 {@code dynamic_shapes={"output": {0: batch}}} 里，
     * 图输出也要带符号维度，否则 ORT 的输出形状会是静态值，
     * 运行期换 batch 会取不到输出。</p>
     *
     * @param name         张量名
     * @param elemType     ONNX elem_type
     * @param shape        各维长度
     * @param symbolicDims 维度下标 → 符号名
     */
    void addGraphOutput(String name, int elemType, long[] shape,
                        Map<Integer, String> symbolicDims) {
        outputs.add(ONNXProtoEncoder.encodeValueInfo(name, elemType, shape, symbolicDims));
    }

    /** 查一个张量的形状（翻译时记录下来的）。 */
    long[] shapeOf(String name) {
        return name == null ? null : valueShapes.get(name);
    }

    /** 查一个张量的元素类型（翻译时记录下来的）。 */
    int elemTypeOf(String name) {
        Integer et = name == null ? null : valueElemTypes.get(name);
        return et != null ? et : org.bytedeco.onnx.TensorProto.FLOAT;
    }

    // ------------------------------------------------------------------
    // 主图翻译
    // ------------------------------------------------------------------

    /**
     * 翻译模块的 forward 图。
     *
     * <p><b>遍历方式</b>：从图输出<b>反向</b>深度优先回溯，而不是正向迭代
     * {@code graph_node_list}。</p>
     *
     * <p>原因：javacpp 绑定的 {@code graph_node_list_iterator} 在 Java 侧
     * 无法可靠地判断结束 —— {@code increment()} 是原地修改并返回同一个对象
     * （引用比较永远相等），而地址也保持不变。正向迭代会<b>无限循环</b>
     * 把内存打爆。反向回溯只依赖 {@code Value.unique()} 与
     * {@code Value.node()}，行为确定。</p>
     *
     * <p>回溯得到的顺序是「输出在前、输入在后」，正好是 ONNX 需要的
     * 拓扑序（ONNX 要求节点按拓扑顺序排列）。</p>
     *
     * @param module TorchScript 模块
     * @return 生成的节点数
     */
    int translateForwardGraph(JitModule module) {
        try {
            org.bytedeco.pytorch.jit.Method m = module.get_method("forward");
            if (m == null || m.isNull()) {
                warnings.add("拿不到 forward 方法");
                return 0;
            }
            org.bytedeco.pytorch.jit.Graph g = m.graph();
            if (g == null || g.isNull()) {
                warnings.add("拿不到 forward 图");
                return 0;
            }
            return translateGraph(g);
        } catch (Throwable t) {
            warnings.add("翻译 ATen 图时出错: " + t);
            return 0;
        }
    }

    /**
     * 翻译 eager 模块 trace 出来的原始 ATen 图。
     *
     * <p>这是 Java 通路的<b>主入口</b>：图与 C++ 通路
     * （{@code onnx_aten_converter.h}）看的是同一张，所以两条通路的
     * 产物可以逐节点对照。</p>
     *
     * <p>与 {@link #translateForwardGraph(JitModule)} 的区别：</p>
     * <ul>
     *   <li>这里拿到的图里是<b>未融合</b>的算子
     *       （{@code aten::addmm} / {@code aten::t} / {@code aten::relu}），
     *       而 script() 的图会把 addmm 规范化成 {@code aten::linear}
     *       并插入 {@code self} 输入；</li>
     *   <li>原始图的输入就是真正的张量输入（没有 self），
     *       与 ONNX 图输入一一对应。</li>
     * </ul>
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @return 生成的节点数
     */
    int translateTracedGraph(org.bytedeco.pytorch.nn.Module module,
                             Tensor[] exampleInputs) {
        try {
            org.bytedeco.pytorch.TensorVector inputs =
                    new org.bytedeco.pytorch.TensorVector();
            if (exampleInputs != null) {
                for (Tensor t : exampleInputs) {
                    inputs.push_back(t);
                }
            }
            org.bytedeco.pytorch.nn.ModuleForwardFunction forwardFn =
                    org.bytedeco.pytorch.nn.ModuleForwardBridge.create(module);
            org.bytedeco.pytorch.jit.Graph g =
                    org.bytedeco.pytorch.global.torch.trace_nn_module_for_java(
                            module, inputs, forwardFn);
            if (g == null || g.isNull()) {
                warnings.add("trace 出来的图为空");
                return 0;
            }
            return translateGraph(g);
        } catch (Throwable t) {
            warnings.add("trace 并翻译 ATen 图时出错: " + t);
            return 0;
        }
    }

    /**
     * 翻译一张 ATen 图。
     *
     * @param g TorchScript 图
     * @return 生成的节点数
     */
    int translateGraph(org.bytedeco.pytorch.jit.Graph g) {
        int count = 0;
        try {

            // ---- 图输入：名字要和导出器 addGraphInput 一致 ----
            //
            // ★ script() 造出来的图，inputs() 是 [self, argument_0, ...] ★
            //
            // self 是 build_jit_module_from_graph() 插入的 ClassType 输入，
            // 真正的张量输入从下标 1 开始。早期版本按下标 0 绑定，
            // 结果把 "self" 当成了张量输入喂给 ORT —— 形状不匹配。
            //
            // 判定方法：self 的 type 是 ClassType（不是 TensorType），
            // 而且它的 producer 是 prim::Param。
            List<String> inputNames = options.inputNames;
            ValueArrayRef ins = g.inputs();
            int tensorInputStart = 0;
            for (int i = 0; i < ins.size(); i++) {
                if (isSelfInput(ins.get(i))) {
                    tensorInputStart = i + 1;
                }
            }
            for (int i = tensorInputStart; i < ins.size(); i++) {
                Value v = ins.get(i);
                int k = i - tensorInputStart;
                String name = k < inputNames.size() ? inputNames.get(k)
                        : ("input_" + k);
                valueNames.put(valueKey(v), name);
            }
            if (options.verbose && tensorInputStart > 0) {
                System.out.println("[Java ONNX 导出] 跳过 " + tensorInputStart
                        + " 个非张量图输入（self），张量输入从下标 "
                        + tensorInputStart + " 开始");
            }

            // ---- 反向回溯收集节点 ----
            //
            // ★ 回溯得到的顺序是「消费者在前、生产者在后」 ★
            //
            // 例如 linear(x, w, b)：
            //   回溯顺序 = [linear, constant(w), constant(b)]
            // 但 ONNX 要求「生产者在前、消费者在后」，
            // 否则节点引用了还没生成的张量名（invalid model）。
            //
            // 所以回溯完再做一次**按依赖深度的拓扑排序**：
            // 深度 = 1 + max(输入深度)，图输入深度为 0。
            List<JitNode> backtracked = new ArrayList<>();
            Set<Long> seen = new LinkedHashSet<>();
            ValueArrayRef gouts = g.outputs();
            for (int i = 0; i < gouts.size(); i++) {
                Value gv = gouts.get(i);
                backtrack(gv, backtracked, seen, 0);
                // 图输出本身的名字（翻译完节点后才有对应的 ONNX 名）
                graphOutputValues.add(gv);
            }
            List<JitNode> ordered = topoSort(backtracked);
            if (options.verbose) {
                System.out.println("[Java ONNX 导出] 回溯得到 " + backtracked.size()
                        + " 个节点，拓扑排序后 " + ordered.size() + " 个");
            }

            // ---- 预登记图输出名 ----
            //
            // 必须在翻译节点之前定好：ONNX 节点的 output 名一旦写进
            // protobuf 就改不动。如果不预先登记，节点输出会是
            // "Add_out_5" 这种临时名，而图输出写的是用户要的 "output"，
            // ONNX Runtime 按名字取输出时找不到（invalid model）。
            List<String> wanted = resolveWantedOutputNames(graphOutputValues.size());
            for (int i = 0; i < graphOutputValues.size(); i++) {
                desiredOutputNames.put(valueKey(graphOutputValues.get(i)),
                        wanted.get(i));
            }

            for (JitNode node : ordered) {
                if (node == null || node.isNull()) {
                    continue;
                }
                boolean ok = translateNode(node);
                // 记录输出形状（供 ONNX value_info 用）
                recordNodeShapes(node);
                if (options.verbose) {
                    dumpAtenNode(node);
                }
                if (ok) {
                    count++;
                }
            }

            // ---- 图输出名 ----
            for (Value gv : graphOutputValues) {
                String n = valueNames.get(valueKey(gv));
                if (n == null) {
                    n = uniqueName("output_" + graphOutputNames.size());
                    valueNames.put(valueKey(gv), n);
                }
                graphOutputNames.add(n);

                // ★ 记录图输出的形状与元素类型 ★
                //
                // ONNX 的 checker 要求图输出的 value_info 必须带完整的
                // type（含 shape），否则报：
                //   Field 'shape' of 'type' is required but missing.
                //
                // 形状优先取「生产这个输出的那个节点」的输出形状 ——
                // 图输出 Value 自己的类型常常只有 dtype 没有尺寸
                // （aten::linear 的输出类型就是只带 elem_type 的
                //  TensorType），拿不到 concrete_sizes。
                long[] oshape = shapeOfProducingNode(gv);
                int oelem = elemTypeOfValue(gv);
                if (oshape == null || oshape.length == 0) {
                    oshape = concreteSizesOf(gv);
                }
                if (oshape != null && oshape.length > 0) {
                    recordShape(n, oshape, oelem);
                } else {
                    // 形状取不到时至少记下元素类型，让 value_info 有 type。
                    valueElemTypes.put(n, oelem);
                }
            }
        } catch (Throwable t) {
            warnings.add("翻译 ATen 图时出错: " + t);
        }
        return count;
    }

    /**
     * 诊断：打印一个 ATen 节点的类型 / rank / 具体尺寸。
     *
     * <p>只在 {@code options.verbose} 时调用。</p>
     */
    private void dumpAtenNode(JitNode node) {
        try {
            String kind = node.kind().toQualString().getString();
            StringBuilder sb = new StringBuilder();
            sb.append("[ATEN] ").append(kind);
            ValueArrayRef ins = node.inputs();
            for (int i = 0; i < ins.size(); i++) {
                sb.append("\n    in[").append(i).append("] ")
                  .append(describeValue(ins.get(i)));
            }
            ValueArrayRef outs = node.outputs();
            for (int i = 0; i < outs.size(); i++) {
                sb.append("\n    out[").append(i).append("] ")
                  .append(describeValue(outs.get(i)))
                  .append("  onnx=").append(valueNames.get(valueKey(outs.get(i))));
            }
            System.out.println(sb);
        } catch (Throwable ignored) {
            // 诊断输出失败不影响导出
        }
    }

    /** 诊断：把一个 Value 的类型 / rank / 尺寸描述出来。 */
    private static String describeValue(Value v) {
        try {
            if (v == null || v.isNull()) {
                return "null";
            }
            org.bytedeco.pytorch.Type.TypePtr tp = v.type();
            if (tp == null || tp.isNull()) {
                return "?";
            }
            org.bytedeco.pytorch.Type t = tp.get();
            if (t == null || t.isNull()) {
                return "?";
            }
            org.bytedeco.javacpp.BytePointer sp = t.str();
            if (sp == null || sp.isNull()) {
                return "?";
            }
            String s = sp.getString();
            if (!s.startsWith("Tensor")) {
                return s;
            }
            org.bytedeco.pytorch.TensorType tt = new org.bytedeco.pytorch.TensorType(t);
            StringBuilder sb = new StringBuilder(s);
            sb.append(" rank=").append(tt.dim().has_value() ? tt.dim().get() : -1);
            // 具体尺寸（concrete_sizes）—— 决定 squeeze 的 axes 是否合法
            try {
                org.bytedeco.pytorch.LongVectorOptional cs =
                        tt.sizes().concrete_sizes();
                if (cs != null && !cs.isNull() && cs.has_value()) {
                    org.bytedeco.pytorch.LongVector lv = cs.get();
                    sb.append(" sizes=[");
                    for (int i = 0; i < lv.size(); i++) {
                        sb.append(lv.get(i));
                        if (i < lv.size() - 1) sb.append(',');
                    }
                    sb.append(']');
                } else {
                    sb.append(" sizes=?");
                }
            } catch (Throwable ignored) {
                sb.append(" sizes=err");
            }
            return sb.toString();
        } catch (Throwable e) {
            return "err";
        }
    }

    /**
     * 决定各图输出应该用的 ONNX 名字。
     *
     * <p>用户显式指定 {@code outputNames}（如 "output"）时用用户的；
     * 否则退回自动生成的 {@code output_0} / {@code output_1}。</p>
     *
     * @param n 输出个数
     * @return 长度为 n 的名字列表
     */
    private List<String> resolveWantedOutputNames(int n) {
        List<String> out = new ArrayList<>();
        List<String> user = options.outputNames;
        if (user != null && !user.isEmpty()) {
            for (int i = 0; i < n; i++) {
                out.add(i < user.size() ? user.get(i) : ("output_" + i));
            }
            return out;
        }
        for (int i = 0; i < n; i++) {
            out.add("output_" + i);
        }
        return out;
    }

    /**
     * 给一个节点输出取名字。
     *
     * <p>如果这个 Value 是图输出，优先用预登记的期望名（图输出名），
     * 保证「节点输出名 == 图输出名」；否则用带序号的名字。</p>
     *
     * @param v   ATen Value
     * @param idx 同一节点内的输出序号
     * @return ONNX 名字
     */
    private String outputNameFor(Value v, int idx) {
        String desired = desiredOutputNames.get(valueKey(v));
        if (desired != null) {
            return desired;
        }
        return uniqueName("out_" + idx + "_" + tempCounter);
    }

    /**
     * 判断一个图输入是不是 {@code self}（Module 的 ClassType 输入）。
     *
     * <p>{@code script()} 造出来的图把 {@code self} 插在下标 0，
     * 它不是张量，不能当 ONNX 图输入。</p>
     *
     * @param v 图输入 Value
     * @return 是 self 返回 true
     */
    private static boolean isSelfInput(Value v) {
        try {
            if (v == null || v.isNull()) {
                return false;
            }
            // 名字是 "self" 且 producer 是 prim::Param —— 双重判定，
            // 避免误伤真的叫 self 的张量。
            JitNode pn = v.node();
            if (pn == null || pn.isNull()) {
                return false;
            }
            String kind = pn.kind().toQualString().getString();
            if (!kind.startsWith("prim::")) {
                return false;
            }
            return "self".equals(v.debugName().getString());
        } catch (Throwable e) {
            return false;
        }
    }

    /**
     * 把回溯得到的「消费者在前」顺序重排成 ONNX 要求的拓扑序。
     *
     * <p><b>为什么需要</b>：{@link #backtrack} 是从图输出反向走，
     * 得到的顺序里消费者在生产者之前。而 ONNX 要求节点按拓扑序排列 ——
     * 否则节点会引用尚未定义的张量名，ONNX Runtime 报
     * {@code invalid model}。</p>
     *
     * <p><b>排序依据</b>：节点的「依赖深度」= 1 + max(输入节点的深度)。
     * 图输入（prim::Param / 无 producer）的深度为 0。
     * 同深度的节点之间保持回溯的相对顺序（稳定）。</p>
     *
     * <p>用深度而不是 Kahn 算法，是因为深度计算天然处理了
     * 「多输出节点」与「共享子图」的情况 —— 同一个节点无论被多少个
     * 消费者依赖，深度都取自它自己的依赖，不会有歧义。</p>
     *
     * @param nodes 回溯得到的节点列表
     * @return 拓扑序的节点列表
     */
    private List<JitNode> topoSort(List<JitNode> nodes) {
        // 节点身份：JitNode 没有可靠的 unique()，用「首个输出的 unique()」
        // 作为代理标识（一个节点至少有一个输出）。
        Map<Long, JitNode> byId = new LinkedHashMap<>();
        Map<Long, Integer> depth = new LinkedHashMap<>();
        for (JitNode n : nodes) {
            long id = nodeId(n);
            if (id >= 0) {
                byId.put(id, n);
            }
        }
        // 迭代求深度（避免递归爆栈；图深通常 < 100）
        for (JitNode n : nodes) {
            computeDepth(n, byId, depth, 0);
        }
        List<JitNode> out = new ArrayList<>(nodes.size());
        List<Long> ids = new ArrayList<>();
        for (JitNode n : nodes) {
            ids.add(nodeId(n));
        }
        // 按 (深度, 原下标) 排序 —— 稳定且确定
        Integer[] idx = new Integer[nodes.size()];
        for (int i = 0; i < idx.length; i++) {
            idx[i] = i;
        }
        java.util.Arrays.sort(idx, (a, b) -> {
            int da = depth.getOrDefault(ids.get(a), 0);
            int db = depth.getOrDefault(ids.get(b), 0);
            if (da != db) {
                return Integer.compare(da, db);
            }
            return Integer.compare(a, b);
        });
        for (int i : idx) {
            out.add(nodes.get(i));
        }
        return out;
    }

    /** 迭代计算一个节点的依赖深度。 */
    private int computeDepth(JitNode n, Map<Long, JitNode> byId,
                             Map<Long, Integer> depth, int guard) {
        long id = nodeId(n);
        if (id < 0) {
            return 0;
        }
        Integer known = depth.get(id);
        if (known != null) {
            return known;
        }
        if (guard > 10000) {
            return 0;
        }
        int d = 0;
        try {
            ValueArrayRef ins = n.inputs();
            for (int i = 0; i < ins.size(); i++) {
                Value v = ins.get(i);
                if (v == null || v.isNull()) {
                    continue;
                }
                JitNode producer = v.node();
                if (producer == null || producer.isNull()) {
                    continue;
                }
                long pid = nodeId(producer);
                if (pid < 0 || !byId.containsKey(pid)) {
                    // 图输入（prim::Param）—— 深度 0
                    continue;
                }
                d = Math.max(d, computeDepth(producer, byId, depth, guard + 1) + 1);
            }
        } catch (Throwable e) {
            d = 0;
        }
        depth.put(id, d);
        return d;
    }

    /**
     * 节点的稳定标识。
     *
     * <p>用首个输出的 {@code unique()} 作代理 —— 它在图内唯一且稳定。
     * 取不到（没有输出）返回 -1。</p>
     */
    private static long nodeId(JitNode n) {
        try {
            if (n == null || n.isNull()) {
                return -1;
            }
            ValueArrayRef outs = n.outputs();
            if (outs.size() == 0) {
                return -1;
            }
            return outs.get(0).unique();
        } catch (Throwable e) {
            return -1;
        }
    }

    /**
     * 从一个 Value 反向回溯，收集它依赖的节点。
     *
     * @param v       起始 Value
     * @param ordered 收集到的节点（输出在前）
     * @param seen    已访问的 Value unique() 集合
     * @param depth   当前递归深度（防环）
     */
    private void backtrack(Value v, List<JitNode> ordered, Set<Long> seen, int depth) {
        if (v == null || v.isNull() || depth > 10000 || ordered.size() > 500000) {
            return;
        }
        // 用 Value 自己的 unique() 去重
        // （node.output() 对多输出节点会抛异常）。
        long id = v.unique();
        if (!seen.add(id)) {
            return;
        }
        JitNode n = v.node();
        if (n == null || n.isNull()) {
            return;
        }
        ordered.add(n);
        ValueArrayRef nodeIns = n.inputs();
        for (int i = 0; i < nodeIns.size(); i++) {
            backtrack(nodeIns.get(i), ordered, seen, depth + 1);
        }
    }

    /** 一个 ATen 节点 → 一个 ONNX 节点。 */
    private boolean translateNode(JitNode node) {
        String kind = "";
        try {
            org.bytedeco.pytorch.c10.Symbol k = node.kind();
            if (k == null || k.isNull()) {
                return false;
            }
            // 先用 is_prim() / is_aten() 做无分配的分类，
            // 只有 aten 算子才真的去取字符串（toQualString 会分配 std::string 副本）。
            if (k.is_prim()) {
                kind = primKindOf(node);
            } else if (k.is_aten()) {
                kind = "aten::" + atenNameOf(k);
            } else {
                // 其他命名空间：取全名
                kind = String.valueOf(k.toQualString().getString());
            }
        } catch (Throwable e) {
            return false;
        }
        if (kind.isEmpty()) {
            return false;
        }

        // ---- prim::Constant：转成 ONNX Constant 节点 --------------
        if (kind.equals("prim::Constant")) {
            return translateConstant(node);
        }
        // ---- prim::ListUnpack / TupleUnpack：多输出算子的拆包 ---------
        // ONNX 里多输出算子直接就有多个输出，不需要拆包节点，跳过。
        if (kind.equals("prim::ListUnpack") || kind.equals("prim::TupleUnpack")
                || kind.equals("prim::ListConstruct")) {
            return false;
        }

        String atenOp = kind.startsWith("aten::") ? kind.substring(6) : kind;
        String onnxOp = ONNXAtenToOnnxMap.toOnnxOp(atenOp);
        if (onnxOp == null) {
            unmapped.add(atenOp);
            return false;
        }

        // ---- aten::t：等价于 Transpose(perm=[1,0]) ----
        //
        // traced 图里 PyTorch 的 Linear 展开成
        //     aten::t(weight)  +  aten::addmm(bias, x, t_out)
        // aten::t 没有 perm 参数（固定转置前两维），如果不补 perm，
        // ONNX 的 Transpose 默认 perm 是「反转全部维度」，
        // 对 3 维以上张量会算错。
        if (atenOp.equals("t")) {
            return expandTranspose2D(node);
        }

        // ---- aten::size(x, dim)：取某一维的长度 ----
        //
        // ONNX 没有「取维度长度」的算子，要组合：
        //     s   = Shape(x)              # [rank] 的 int64 1-D
        //     g   = Gather(s, [dim])      # 标量
        //     out = Squeeze(g, axes=[])   # 0-D 标量
        if (atenOp.equals("size")) {
            return expandSize(node);
        }

        // ---- aten::addmm / aten::linear：拆成 MatMul + Add ----
        //
        // ★ 必须在这里（查 schema 之前）单独处理 ★
        //
        // 这两个算子在 ONNXAtenToOnnxMap 里映射到 "MatMul"，
        // 而 MatMul 的官方 schema 最多只收 2 个输入。
        // 如果走通用路径，输入会被截断成 2 个
        // （bias 被丢掉），expandMatMulBias 拿不到 3 个输入就返回 false，
        // 整个 linear 节点被跳过 —— 表现为「导出成功但图是空的」。
        //
        // ATen 语义：
        //     addmm(bias, x, wT, beta, alpha) = beta*bias + alpha*(x @ wT)
        //     linear(x, w, b)                 = x @ w.T + b
        // ONNX 的 MatMul 不带 bias，所以拆成：
        //     t1  = MatMul(x, w)
        //     out = Add(bias, t1)
        if (atenOp.equals("addmm") || atenOp.equals("linear")) {
            return expandMatMulBias(node, atenOp);
        }

        // ---- 用类级映射确认这个 ONNX 算子在该 opset 下的形态 --------
        int opset = (int) options.opsetVersion;

        // ★★ 先尝试「分解式」展开 ★★
        //
        // 有些 ATen 算子在 ONNX 标准算子集（ai.onnx）里<b>根本没有对应算子</b>：
        //   * aten::rsqrt —— ai.onnx 只有 Sqrt，没有 Rsqrt
        //   * aten::silu  —— ai.onnx 没有 Silu（那是 com.microsoft 扩展）
        //
        // 如果先查 schema，这些算子会因为「无官方形态」被直接跳过，
        // 它们的下游节点（Mul / Expand）就拿不到输入 → 占位成 unk_N，
        // 最后 ONNX Runtime 报：
        //   Invalid model. Node input 'unk_1' is not a graph input,
        //   initializer, or output of a previous node.
        //
        // 所以分解式展开必须<b>在 schema 查询之前</b>做 ——
        // 展开用的都是 Sqrt / Reciprocal / Sigmoid / Mul 这些真正存在的标准算子。
        if (expander.expandDecomposed(node, atenOp)) {
            return true;
        }

        ONNXOpClassMapping.Entry binding = ONNXOpClassMapping.forOp(onnxOp, opset, "ai.onnx");
        if (binding == null) {
            warnings.add("ONNX 算子 " + onnxOp + " 在 opset " + opset + " 下无官方形态，跳过");
            return false;
        }
        ONNXOpSchema schema = ONNXSchemaRegistry.getInstance()
                .lookup(onnxOp, opset, "ai.onnx");
        if (schema == null) {
            warnings.add("ONNX 算子 " + onnxOp + " 在 opset " + opset + " 下无官方 schema，跳过");
            return false;
        }

        // ---- 逐算子语义展开 --------------------------------------------
        //
        // ATen 与 ONNX 的算子不是一一对应的：参数位置不同（dim / axes /
        // alpha 在 ATen 是位置参数、在 ONNX 是属性或输入）、参数被拆成多个
        // 输入（Slice 要 starts/ends/axes/steps）、语义也不同
        // （aten::squeeze 只在尺寸为 1 时降维，ONNX Squeeze 无条件降维）。
        //
        // 这些差异由 AtenExpander 集中处理。展开成功就直接返回。
        if (expander.expand(node, atenOp, schema)) {
            return true;
        }

        // ---- 输入 ---------------------------------------------------
        List<String> nodeInputs = new ArrayList<>();
        ValueArrayRef nodeIns = node.inputs();
        int maxIn = schema.getMaxInputs();
        int nOnnxIns = (maxIn < 0) ? (int) nodeIns.size()
                : Math.min((int) nodeIns.size(), maxIn);
        for (int i = 0; i < nOnnxIns; i++) {
            Value v = nodeIns.get(i);
            String name = valueNames.get(valueKey(v));
            if (name == null) {
                // 这个值没有生产节点 —— 说明它来自 prim::Param（模型参数）
                // 或者图外。参数走 initializer，图外走图输入占位。
                JitNode producer = v.node();
                if (producer != null && !producer.isNull()) {
                    Tensor p = tryReadParam(producer);
                    if (p != null) {
                        String pname = uniqueName("param_" + (initializerNames.size()));
                        writeInitializer(pname, p);
                        name = pname;
                        valueNames.put(valueKey(v), name);
                    }
                }
                if (name == null) {
                    // 未知的值：当成图输入占位
                    name = uniqueName("unk_" + i);
                    valueNames.put(valueKey(v), name);
                    warnings.add("算子 " + onnxOp + " 的输入 #" + i + " 没有来源，已占位");
                }
            }
            nodeInputs.add(name);
        }
        // schema 允许但 ATen 没给的输入（可选输入）保持空。
        //
        // ★ 类型统一 ★
        // PyTorch eager 允许混合精度（fp16 * fp32 → fp32），
        // ONNX 的二元算子要求所有输入同类型。这里统一类型，
        // 必要时插入 Cast —— 对齐 Python torch.onnx.export 的
        // do_type_promotion 行为。
        unifyInputTypes(nodeInputs, node);

        // ---- 属性 ---------------------------------------------------
        List<byte[]> attributes = applyAtenAttributes(node, atenOp, schema);

        // ---- 输出 ---------------------------------------------------
        ValueArrayRef nodeOuts = node.outputs();

        List<String> nodeOutputs = new ArrayList<>();
        for (int i = 0; i < nodeOuts.size(); i++) {
            Value v = nodeOuts.get(i);
            String name = outputNameFor(v, i);
            nodeOutputs.add(name);
            valueNames.put(valueKey(v), name);
            // ★ 记录运行时类型（供类型统一用）★
            recordRuntimeType(name, elemTypeOfValue(v));
        }

        addNode(ONNXProtoEncoder.encodeNode(onnxOp,
                onnxOp + "_" + (tempCounter++), null, nodeInputs, nodeOutputs, attributes),
                nodeInputs);
        return true;
    }

    /**
     * 追加一个节点，并记录它引用的输入名（用于剪掉没人用的初始化器）。
     *
     * @param bytes 编码好的节点
     * @param refs  该节点引用的输入名
     */
    private void addNode(byte[] bytes, List<String> refs) {
        nodes.add(bytes);
        nodeInputRefs.add(refs);
    }

    /**
     * 记录一个中间张量的具体形状（供生成 ONNX 的 value_info）。
     *
     * <p>ONNX Runtime 的形状推断靠 value_info 才能推导出中间维度 ——
     * 否则 GRU / Reshape / Concat 这类算子的下游维度推不出来，
     * 会报 "First input tensor must have rank 3"、
     * "Can't merge shape info" 等错误。</p>
     *
     * @param name  ONNX 张量名
     * @param shape 具体尺寸；{@code null} 表示取不到（不记录）
     */
    void recordShape(String name, long[] shape) {
        if (name == null || shape == null || shape.length == 0) {
            return;
        }
        // 已经有更具体（更长）的记录就不覆盖
        long[] old = valueShapes.get(name);
        if (old != null && old.length >= shape.length) {
            return;
        }
        valueShapes.put(name, shape);
    }

    /**
     * 记录一个中间张量的形状<b>与元素类型</b>。
     *
     * @param name  ONNX 张量名
     * @param shape 具体尺寸；{@code null} 表示取不到（不记录）
     * @param elemType ONNX 元素类型
     */
    void recordShape(String name, long[] shape, int elemType) {
        recordShape(name, shape);
        if (name != null) {
            // ★ 不做 dtype 映射 ★
            //
            // fp16 导出走的是「先转参数再 trace」的路子 —— 图里的类型标注
            // 天然就是 fp16（除了模型显式 cast 的 fp32 局部变量，
            // 比如 RMSNorm 内部的 fp32 方差计算）。
            //
            // 如果这里强行把 fp32 也映射成 fp16，value_info 就与实际
            // 计算类型不符了。
            valueElemTypes.put(name, elemType);
        }
    }

    /**
     * 把浮点元素类型映射到 {@link #targetDtype}。
     *
     * <p><b>为什么必须有这一步</b>：导出时权重被逐张量转成了 fp16，
     * 但图里 {@code value_info} 的元素类型是从 ATen 的 Value 类型读的
     * —— 还是 bf16。ORT 加载时会报：</p>
     *
     * <pre>
     * Type Error: Type (tensor(bfloat16)) of output arg (out_0_5197)
     * of node (Gather_5197) does not match expected type (tensor(float16))
     * </pre>
     *
     * <p>因为 value_info 声明的类型和实际 initializer 的类型不一致。
     * 这里把所有浮点类型统一映射成 targetDtype（非浮点类型保持不变）。</p>
     *
     * @param elemType 原始 ONNX elem_type
     * @return 映射后的 elem_type
     */
    int mapFloatElemType(int elemType) {
        if (targetDtype < 0) {
            return elemType;
        }
        // 注意：ONNX 的 elem_type 常量不是编译期常量（来自动态类），
        // 不能写在 switch 的 case label 里，只能用 if/else。
        if (elemType == org.bytedeco.onnx.TensorProto.FLOAT
                || elemType == org.bytedeco.onnx.TensorProto.FLOAT16
                || elemType == org.bytedeco.onnx.TensorProto.BFLOAT16
                || elemType == org.bytedeco.onnx.TensorProto.DOUBLE
                || elemType == org.bytedeco.onnx.TensorProto.FLOAT8E4M3FN
                || elemType == org.bytedeco.onnx.TensorProto.FLOAT8E4M3FNUZ
                || elemType == org.bytedeco.onnx.TensorProto.FLOAT8E5M2
                || elemType == org.bytedeco.onnx.TensorProto.FLOAT8E5M2FNUZ) {
            return targetDtype;
        }
        return elemType;
    }

    /**
     * 把浮点元素类型映射到目标 dtype（供 {@link AtenExpander} 使用）。
     *
     * @param elemType 原始 ONNX elem_type
     * @return 映射后的 elem_type
     */
    int mapElemType(int elemType) {
        return mapFloatElemType(elemType);
    }

    /**
     * ★ 显式 cast 的目标类型 —— <b>不</b>跟着导出目标走 ★
     *
     * <p>模型里有些地方会<b>显式</b>把张量转成 fp32，比如 RMSNorm 内部
     * 用 fp32 算方差（Qwen2/Qwen3 的官方实现就是这样），目的是让
     * bf16/fp16 激活值在开方时不溢出。</p>
     *
     * <p>如果把这个显式 cast 也改成 fp16，fp16 的最大数是 65504，
     * 方差在 fp16 下算出来很容易溢出 → Inf → 整个 logits 变成 Inf
     * （实测：所有 2430976 个 logits 都是 Inf）。</p>
     *
     * @param elemType 原始 ONNX elem_type
     * @return 保持不变的 elem_type
     */
    int keepExplicitCast(int elemType) {
        return elemType;
    }

    /** 是不是浮点类型（ONNX elem_type）。 */
    static boolean isFloatOnnxType(int elemType) {
        return elemType == org.bytedeco.onnx.TensorProto.FLOAT
                || elemType == org.bytedeco.onnx.TensorProto.FLOAT16
                || elemType == org.bytedeco.onnx.TensorProto.BFLOAT16
                || elemType == org.bytedeco.onnx.TensorProto.DOUBLE
                || elemType == org.bytedeco.onnx.TensorProto.FLOAT8E4M3FN
                || elemType == org.bytedeco.onnx.TensorProto.FLOAT8E4M3FNUZ
                || elemType == org.bytedeco.onnx.TensorProto.FLOAT8E5M2
                || elemType == org.bytedeco.onnx.TensorProto.FLOAT8E5M2FNUZ;
    }

    /**
     * 记录一个**合成中间张量**（展开算子时临时生成的节点）的形状。
     *
     * <p>合成节点不是 ATen 的输出，{@link #recordNodeShapes} 扫不到它们。
     * 但 ORT 的形状推断是**逐节点**做的：某个节点（哪怕是临时的
     * {@code Transpose}）的输出形状推不出来，下游就可能整条链断掉 ——
     * 典型表现是 GRU 报
     * {@code "First input tensor must have rank 3"}：
     * 第一层 GRU 的输出 {@code Y} 是合成节点，形状没声明，
     * 第二层 GRU 的输入（它的 Y 经转置而来）就变成了 rank 未知的张量。</p>
     *
     * @param name    合成张量名
     * @param shape   具体尺寸；{@code null} 表示取不到（不记录）
     * @param elemType ONNX 元素类型
     */
    void recordTempShape(String name, long[] shape, int elemType) {
        recordShape(name, shape, elemType);
    }

    /**
     * 转置一个形状（用于合成 Transpose 节点的形状推导）。
     *
     * @param shape 原形状
     * @param perm  置换；{@code null} 或长度不匹配时返回 {@code null}
     * @return 转置后的形状
     */
    static long[] permutedShape(long[] shape, long[] perm) {
        if (shape == null || perm == null || perm.length != shape.length) {
            return null;
        }
        long[] out = new long[perm.length];
        for (int i = 0; i < perm.length; i++) {
            int p = (int) perm[i];
            if (p < 0) {
                p += perm.length;
            }
            if (p < 0 || p >= shape.length) {
                return null;
            }
            out[i] = shape[p];
        }
        return out;
    }

    /**
     * 记录一个 ATen 节点所有输出的具体形状与元素类型。
     *
     * @param node ATen 节点
     */
    void recordNodeShapes(JitNode node) {
        try {
            ValueArrayRef outs = node.outputs();
            for (int i = 0; i < outs.size(); i++) {
                Value v = outs.get(i);
                String name = valueNames.get(valueKey(v));
                if (name == null) {
                    continue;
                }
                int et = elemTypeOfValue(v);
                // ★ 运行时类型：给类型统一用 ★
                recordRuntimeType(name, et);
                long[] shape = concreteSizesOf(v);
                if (shape != null && shape.length > 0) {
                    recordShape(name, shape, et);
                }
            }
        } catch (Throwable ignored) {
            // 形状记录失败不影响导出
        }
    }

    /**
     * 当前导出的 ONNX opset 版本。
     *
     * <p>有些算子的**语义随 opset 变化**，必须按版本分支处理 ——
     * 最典型的就是 RNN 系算子的 {@code Y} 输出：</p>
     * <ul>
     *   <li>opset ≤ 13：{@code Y[seq, batch, hidden]}（3 维）</li>
     *   <li>opset ≥ 14：{@code Y[seq, num_dir, batch, hidden]}（4 维，多了方向维）</li>
     * </ul>
     *
     * @return opset 版本号
     */
    int opsetVersion() {
        return (int) options.opsetVersion;
    }

    /**
     * 取一个 ATen Value 的 ONNX 元素类型。
     *
     * @param v ATen Value
     * @return ONNX elem_type；读不到默认 FLOAT
     */
    static int elemTypeOfValue(Value v) {
        try {
            if (v == null || v.isNull()) {
                return org.bytedeco.onnx.TensorProto.FLOAT;
            }
            org.bytedeco.pytorch.Type.TypePtr tp = v.type();
            if (tp == null || tp.isNull()) {
                return org.bytedeco.onnx.TensorProto.FLOAT;
            }
            org.bytedeco.pytorch.Type t = tp.get();
            if (t == null || t.isNull()) {
                return org.bytedeco.onnx.TensorProto.FLOAT;
            }
            org.bytedeco.javacpp.BytePointer s = t.str();
            if (s == null || s.isNull() || !s.getString().startsWith("Tensor")) {
                return org.bytedeco.onnx.TensorProto.FLOAT;
            }
            org.bytedeco.pytorch.TensorType tt = new org.bytedeco.pytorch.TensorType(t);
            org.bytedeco.pytorch.ScalarTypeOptional st = tt.scalarType();
            if (st == null || st.isNull() || !st.has_value()) {
                return org.bytedeco.onnx.TensorProto.FLOAT;
            }
            return AtenExpander.atenScalarTypeToOnnx(st.get().value);
        } catch (Throwable e) {
            return org.bytedeco.onnx.TensorProto.FLOAT;
        }
    }

    /**
     * 生成 value_info 字节列表（供导出器组装 GraphProto）。
     *
     * @return value_info 列表
     */
    List<byte[]> buildValueInfos() {
        valueInfos.clear();
        for (Map.Entry<String, long[]> e : valueShapes.entrySet()) {
            Integer et = valueElemTypes.get(e.getKey());
            byte[] vi = ONNXProtoEncoder.encodeValueInfo(
                    e.getKey(),
                    et != null ? et : org.bytedeco.onnx.TensorProto.FLOAT,
                    e.getValue());
            if (vi != null) {
                valueInfos.add(vi);
            }
        }
        return valueInfos;
    }

    /**
     * 生成 value_info 字节列表（供导出器组装 GraphProto），支持符号维度。
     *
     * <p>与 {@link #buildValueInfos()} 的区别：这里把
     * {@code dynamicShapes} 里声明的维度写成 ONNX 的 {@code dim_param}，
     * 而不是具体值。</p>
     *
     * @param symbolicDims 张量名 → (维度下标 → 符号名)
     * @return value_info 列表
     */
    List<byte[]> buildValueInfos(Map<String, Map<Integer, String>> symbolicDims) {
        valueInfos.clear();
        for (Map.Entry<String, long[]> e : valueShapes.entrySet()) {
            Integer et = valueElemTypes.get(e.getKey());
            Map<Integer, String> sym = symbolicDims == null ? null : symbolicDims.get(e.getKey());
            byte[] vi = ONNXProtoEncoder.encodeValueInfo(
                    e.getKey(),
                    et != null ? et : org.bytedeco.onnx.TensorProto.FLOAT,
                    e.getValue(),
                    sym);
            if (vi != null) {
                valueInfos.add(vi);
            }
        }
        return valueInfos;
    }

    // =================================================================
    // 给 AtenExpander 用的辅助方法
    // =================================================================

    /** 记一条警告。 */
    void warn(String msg) {
        warnings.add(msg);
    }

    /**
     * 取一个 ATen 节点某个输入对应的 ONNX 名字。
     *
     * @param node ATen 节点
     * @param idx  输入下标
     * @return ONNX 名字；拿不到返回 null
     */
    String nameOfInput(JitNode node, int idx) {
        try {
            ValueArrayRef ins = node.inputs();
            if (idx >= ins.size()) {
                return null;
            }
            return valueNames.get(valueKey(ins.get(idx)));
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * 读一个 ATen 节点某个输入的常量列表（{@code int[]}）。
     *
     * <p>ATen 的列表常量有两种形态：</p>
     * <ul>
     *   <li>{@code prim::ListConstruct} 的输出 —— 元素是 int 常量；</li>
     *   <li>直接就是一个 int64 张量常量。</li>
     * </ul>
     *
     * @param node ATen 节点
     * @param idx  输入下标
     * @return 整型列表；读不到返回 null
     */
    /**
     * ★ 把节点的所有输入统一到同一个 dtype（必要时插入 Cast）★
     *
     * <p><b>为什么必须做</b>：PyTorch eager 允许混合精度运算
     * （{@code fp16 * fp32 → fp32}），而 ONNX 的二元算子要求所有输入
     * <b>同类型</b>。不统一就会报：</p>
     *
     * <pre>
     * Type parameter (T) of Optype (Mul) bound to different types
     *   (tensor(float16) and tensor(float) in node (Mul_6497))
     * </pre>
     *
     * <p><b>目标类型怎么定</b>：<b>用 ATen 节点自己的输出 dtype</b>。</p>
     *
     * <p>这是最权威的依据 —— TorchScript 的 trace 已经把 PyTorch 的
     * 类型提升规则<b>算完了</b>，节点的输出类型就是提升后的结果。
     * 比如 Qwen3 里的 {@code x_fp16 * cos_fp32}：PyTorch 的
     * <b>weak typing</b> 规则下，0 维张量不参与提升，
     * 1 维的 fp32 张量会提升 —— 最终输出是什么类型，
     * ATen 图里已经写好了。</p>
     *
     * <p>如果自己重新推导提升规则，很容易和 PyTorch 不一致
     * （尤其是 0 维张量的 weak typing 规则），
     * 结果就是插了错的 Cast，ORT 报：</p>
     *
     * <pre>
     * Type (tensor(float16)) of output arg (out_0_6527) of node (Mul_6527)
     *   does not match expected type (tensor(float))
     * </pre>
     *
     * <p>拿不到节点输出类型时，退回到「取最宽的浮点类型」。</p>
     *
     * @param nodeInputs 输入名列表（会被就地修改）
     * @return 是否成功（失败时保持原样）
     */
    private boolean unifyInputTypes(List<String> nodeInputs, JitNode node) {
        if (nodeInputs == null || nodeInputs.size() < 2) {
            return true;
        }
        // ---- 收集每个输入的类型 ----
        int[] types = new int[nodeInputs.size()];
        boolean hasUnknown = false;
        for (int i = 0; i < nodeInputs.size(); i++) {
            Integer t = runtimeElemTypes.get(nodeInputs.get(i));
            if (t == null) {
                t = valueElemTypes.get(nodeInputs.get(i));
            }
            if (t == null) {
                hasUnknown = true;
                types[i] = org.bytedeco.onnx.TensorProto.FLOAT;
                continue;
            }
            types[i] = t;
        }
        if (hasUnknown) {
            // 有输入的类型未知 —— 不敢乱插 Cast（可能插错）。
            // 这种情况下靠 value_info / ORT 的类型推断兜底。
            return true;
        }
        // ---- 算目标类型 ----
        int target = -1;
        // 优先用节点自己的输出类型（ATen 图里已算好的提升结果）
        if (node != null) {
            int outType = elemTypeOfNodeOutput(node, 0);
            if (isFloatOnnxType(outType)) {
                target = outType;
            }
        }
        if (target < 0) {
            for (int t : types) {
                if (!isFloatOnnxType(t)) {
                    continue;
                }
                if (target < 0) {
                    target = t;
                } else {
                    target = promote(target, t);
                }
            }
        }
        if (target < 0) {
            return true;   // 全是整型，不需要统一
        }
        boolean allSame = true;
        for (int t : types) {
            if (t != target) {
                allSame = false;
                break;
            }
        }
        if (allSame) {
            return true;
        }
        // ---- 插入 Cast ----
        for (int i = 0; i < nodeInputs.size(); i++) {
            if (types[i] == target) {
                continue;
            }
            String src = nodeInputs.get(i);
            String casted = emitCast(src, target);
            if (casted == null) {
                return false;
            }
            nodeInputs.set(i, casted);
        }
        return true;
    }

    /**
     * PyTorch 的类型提升规则（浮点部分）。
     *
     * @param a 类型 A
     * @param b 类型 B
     * @return 提升后的类型
     */
    static int promote(int a, int b) {
        // fp16 / bf16 互相混合 → fp32（PyTorch 不支持 bf16 参与 fp16 运算）
        if (a == org.bytedeco.onnx.TensorProto.FLOAT16
                && b == org.bytedeco.onnx.TensorProto.BFLOAT16) {
            return org.bytedeco.onnx.TensorProto.FLOAT;
        }
        if (a == org.bytedeco.onnx.TensorProto.BFLOAT16
                && b == org.bytedeco.onnx.TensorProto.FLOAT16) {
            return org.bytedeco.onnx.TensorProto.FLOAT;
        }
        // bf16 与 fp32 混合 → fp32
        if (a == org.bytedeco.onnx.TensorProto.BFLOAT16) {
            return b == org.bytedeco.onnx.TensorProto.DOUBLE
                    ? org.bytedeco.onnx.TensorProto.DOUBLE
                    : org.bytedeco.onnx.TensorProto.FLOAT;
        }
        if (b == org.bytedeco.onnx.TensorProto.BFLOAT16) {
            return a == org.bytedeco.onnx.TensorProto.DOUBLE
                    ? org.bytedeco.onnx.TensorProto.DOUBLE
                    : org.bytedeco.onnx.TensorProto.FLOAT;
        }
        // 其余取「更宽」的
        return widthOf(a) >= widthOf(b) ? a : b;
    }

    /** ONNX 浮点类型的字节宽度（fp16/bf16 = 2，fp32 = 4，fp64 = 8）。 */
    static int widthOf(int t) {
        if (t == org.bytedeco.onnx.TensorProto.FLOAT16
                || t == org.bytedeco.onnx.TensorProto.BFLOAT16) {
            return 2;
        }
        if (t == org.bytedeco.onnx.TensorProto.FLOAT) {
            return 4;
        }
        if (t == org.bytedeco.onnx.TensorProto.DOUBLE) {
            return 8;
        }
        return 0;
    }

    /**
     * 插一个 {@code Cast} 节点，把张量转成目标 dtype。
     *
     * @param src   源张量名
     * @param dtype 目标 ONNX elem_type
     * @return Cast 输出的张量名；失败返回 {@code null}
     */
    private String emitCast(String src, int dtype) {
        try {
            String outName = uniqueName("cast_" + (tempCounter++));
            List<byte[]> attrs = new ArrayList<>();
            attrs.add(ONNXProtoEncoder.encodeIntAttribute("to", dtype));
            List<String> ins = new ArrayList<>();
            ins.add(src);
            addNode(ONNXProtoEncoder.encodeNode("Cast",
                    "Cast_" + (tempCounter++), null, ins,
                    ONNXProtoEncoder.listOf(outName), attrs), ins);
            runtimeElemTypes.put(outName, dtype);
            valueElemTypes.put(outName, dtype);
            return outName;
        } catch (Throwable e) {
            warnings.add("插入类型统一 Cast 失败: " + e);
            return null;
        }
    }

    /** 记录一个张量的运行时元素类型（供类型统一用）。 */
    void recordRuntimeType(String name, int elemType) {
        if (name != null) {
            runtimeElemTypes.put(name, elemType);
        }
    }

    /** 追加一条导出警告（供 {@link AtenExpander} 使用）。 */
    void addWarning(String msg) {
        if (warnings != null) {
            warnings.add(msg);
        }
    }

    /**
     * 取一个 ATen 节点的输出元素类型（ONNX elem_type）。
     *
     * @param node ATen 节点
     * @param idx  输出序号
     * @return ONNX elem_type；读不到默认 FLOAT
     */
    int elemTypeOfNodeOutput(JitNode node, int idx) {
        try {
            ValueArrayRef outs = node.outputs();
            if (idx >= outs.size()) {
                return org.bytedeco.onnx.TensorProto.FLOAT;
            }
            return elemTypeOfValue(outs.get(idx));
        } catch (Throwable e) {
            return org.bytedeco.onnx.TensorProto.FLOAT;
        }
    }

    /**
     * 取一个 ATen 节点某个输入张量的<b>形状</b>。
     *
     * <p>用于 {@code *_like} 算子（{@code aten::zeros_like(x)}）——
     * 它们的目标形状来自被参照的张量，而不是 size 列表。</p>
     *
     * @param node ATen 节点
     * @param idx  输入下标
     * @return 具体形状；取不到返回 {@code null}
     */
    long[] shapeOfInput(JitNode node, int idx) {
        try {
            ValueArrayRef ins = node.inputs();
            if (idx >= ins.size()) {
                return null;
            }
            return concreteSizesOf(ins.get(idx));
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * 取一个 ATen 节点的输入个数。
     *
     * @param node ATen 节点
     * @return 输入个数；读不到返回 0
     */
    int numInputs(JitNode node) {
        try {
            ValueArrayRef ins = node.inputs();
            return (int) ins.size();
        } catch (Throwable e) {
            return 0;
        }
    }

    long[] readIntList(JitNode node, int idx) {        try {
            ValueArrayRef ins = node.inputs();
            if (idx >= ins.size()) {
                return null;
            }
            Value v = ins.get(idx);
            // 形态 1：ListConstruct
            JitNode producer = v.node();
            if (producer != null && !producer.isNull()
                    && "prim::ListConstruct".equals(producer.kind().toQualString().getString())) {
                ValueArrayRef elems = producer.inputs();
                long[] out = new long[(int) elems.size()];
                for (int i = 0; i < out.length; i++) {
                    AtenConst c = AtenConst.read(elems.get(i));
                    if (!c.isPresent()) {
                        return null;
                    }
                    out[i] = c.asLong();
                }
                return out;
            }
            // 形态 2：int64 张量常量
            AtenConst c = AtenConst.read(v);
            if (c.kind == AtenConst.Kind.TENSOR && c.tensor != null) {
                return intListFromTensor(c.tensor);
            }
            // 形态 3：单元素列表常量
            long[] l = c.asIntList();
            if (l != null) {
                return l;
            }
            return null;
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * 读一个 ATen 节点某个输入的<b>张量列表</b>（{@code Tensor[]}）。
     *
     * <p>对应 {@code prim::ListConstruct} 的元素都是张量 Value 的情形
     * （例如 {@code cat} 的输入列表、{@code gru} 的 params 列表）。</p>
     *
     * @param node ATen 节点
     * @param idx  输入下标
     * @return 张量对应的 ONNX 名字列表；读不到返回 null
     */
    List<String> readTensorList(JitNode node, int idx) {
        try {
            ValueArrayRef ins = node.inputs();
            if (idx >= ins.size()) {
                return null;
            }
            Value v = ins.get(idx);
            JitNode producer = v.node();
            if (producer == null || producer.isNull()
                    || !"prim::ListConstruct".equals(producer.kind().toQualString().getString())) {
                return null;
            }
            ValueArrayRef elems = producer.inputs();
            List<String> out = new ArrayList<>();
            for (int i = 0; i < elems.size(); i++) {
                String n = valueNames.get(valueKey(elems.get(i)));
                if (n == null) {
                    // 元素可能是常量张量（已写成 initializer）
                    AtenConst c = AtenConst.read(elems.get(i));
                    if (c.kind == AtenConst.Kind.TENSOR && c.tensor != null) {
                        n = makeInitializer("list_elem_" + i, c.tensor);
                    }
                }
                if (n == null) {
                    return null;
                }
                out.add(n);
            }
            return out;
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * 取一个 ATen 节点某个输入张量的 rank。
     *
     * <p>从 Value 的类型（{@code TensorType}）里读 {@code dim()}。
     * 读不到返回 -1。</p>
     */
    int rankOfInput(JitNode node, int idx) {
        try {
            ValueArrayRef ins = node.inputs();
            if (idx >= ins.size()) {
                return -1;
            }
            org.bytedeco.pytorch.TensorType tt = tensorTypeOf(ins.get(idx));
            if (tt == null) {
                return -1;
            }
            org.bytedeco.pytorch.SizeTOptional d = tt.dim();
            if (d == null || d.isNull() || !d.has_value()) {
                return -1;
            }
            return (int) d.get();
        } catch (Throwable e) {
            return -1;
        }
    }

    /**
     * 取一个 ATen 节点某个输入张量的<b>具体尺寸</b>（各维长度）。
     *
     * <p>与 {@link #rankOfInput} 不同，这里给的是<b>实际数值</b>
     * （例如 {@code [4, 8]}），不是维数。判断 squeeze 的 axes 是否合法、
     * matmul 两输入能否相乘，都需要它。</p>
     *
     * <p>取不到（动态形状 / 类型读不出来）返回 {@code null}。</p>
     */
    long[] sizesOfInput(JitNode node, int idx) {
        try {
            ValueArrayRef ins = node.inputs();
            if (idx >= ins.size()) {
                return null;
            }
            return concreteSizesOf(ins.get(idx));
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * 取一个 Value 的具体尺寸（各维长度）。
     *
     * @param v ATen Value
     * @return 尺寸数组；取不到返回 {@code null}
     */
    static long[] concreteSizesOf(Value v) {
        try {
            if (v == null || v.isNull()) {
                return null;
            }
            org.bytedeco.pytorch.Type.TypePtr tp = v.type();
            if (tp == null || tp.isNull()) {
                return null;
            }
            org.bytedeco.pytorch.Type t = tp.get();
            if (t == null || t.isNull()) {
                return null;
            }
            org.bytedeco.javacpp.BytePointer s = t.str();
            if (s == null || s.isNull() || !s.getString().startsWith("Tensor")) {
                return null;
            }
            org.bytedeco.pytorch.TensorType tt = new org.bytedeco.pytorch.TensorType(t);
            org.bytedeco.pytorch.LongVectorOptional cs = tt.sizes().concrete_sizes();
            if (cs == null || cs.isNull() || !cs.has_value()) {
                return null;
            }
            org.bytedeco.pytorch.LongVector lv = cs.get();
            if (lv == null || lv.isNull()) {
                return null;
            }
            long[] out = new long[(int) lv.size()];
            for (int i = 0; i < out.length; i++) {
                out[i] = lv.get(i);
            }
            return out;
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * 造一个 <b>0-D 标量</b> int64 张量常量，返回它的 ONNX 名字。
     *
     * <p>与 {@link #makeInt64Tensor} 的区别：维度是 <b>0</b> 而不是 1。</p>
     *
     * <p><b>为什么要 0-D</b>：ONNX 的 {@code Gather} 用 <b>1-D 索引</b>时
     * <b>不降维</b>，用 <b>0-D 标量索引</b>时才自动降维。
     * {@code aten::select(self, dim, index)} 是降维语义，
     * 所以必须用 0-D 索引。</p>
     *
     * @param value 整数值
     * @return 初始化器名
     */
    String makeInt64Scalar(long value) {
        byte[] raw = new byte[8];
        for (int i = 0; i < 8; i++) {
            raw[i] = (byte) ((value >> (8 * i)) & 0xFF);
        }
        String name = uniqueName("int_scalar_" + (initializerBytes.size()));
        byte[] proto = ONNXProtoEncoder.encodeTensor(name,
                org.bytedeco.onnx.TensorProto.INT64,
                new long[0], raw);
        initializerBytes.put(name, proto);
        initializerNames.put(name, Boolean.TRUE);
        runtimeElemTypes.put(name, org.bytedeco.onnx.TensorProto.INT64);
        return name;
    }

    /**
     * 取一个 ATen 节点某个输入张量的 ONNX 元素类型。
     *
     * <p>从 Value 的类型（{@code TensorType}）里读 {@code scalarType()}。
     * 读不到默认 FLOAT。</p>
     */
    int elemTypeOfInput(JitNode node, int idx) {
        try {
            ValueArrayRef ins = node.inputs();
            if (idx >= ins.size()) {
                return org.bytedeco.onnx.TensorProto.FLOAT;
            }
            org.bytedeco.pytorch.TensorType tt = tensorTypeOf(ins.get(idx));
            if (tt == null) {
                return org.bytedeco.onnx.TensorProto.FLOAT;
            }
            org.bytedeco.pytorch.ScalarTypeOptional st = tt.scalarType();
            if (st == null || st.isNull() || !st.has_value()) {
                return org.bytedeco.onnx.TensorProto.FLOAT;
            }
            // torch$ScalarType 是枚举，value 字段就是 at::ScalarType 的整数值
            return AtenExpander.atenScalarTypeToOnnx(st.get().value);
        } catch (Throwable e) {
            return org.bytedeco.onnx.TensorProto.FLOAT;
        }
    }

    /**
     * 把一个 ATen Value 的类型取成 {@code TensorType}。
     *
     * <p><b>为什么先看 {@code str()}</b>：JavaCPP 的 {@code Pointer}
     * 没有「动态转型」API，只能按地址重新包装。所以必须先确认
     * 它的类型确实是 {@code Tensor}（{@code str()} 返回 "Tensor"），
     * 否则 reinterpret 出来的指针读 {@code dim()} 会读到垃圾。</p>
     *
     * @param v ATen Value
     * @return TensorType；不是张量类型返回 null
     */
    private static org.bytedeco.pytorch.TensorType tensorTypeOf(Value v) {
        try {
            if (v == null || v.isNull()) {
                return null;
            }
            org.bytedeco.pytorch.Type.TypePtr tp = v.type();
            if (tp == null || tp.isNull()) {
                return null;
            }
            org.bytedeco.pytorch.Type t = tp.get();
            if (t == null || t.isNull()) {
                return null;
            }
            org.bytedeco.javacpp.BytePointer s = t.str();
            if (s == null || s.isNull()) {
                return null;
            }
            String str = s.getString();
            if (!str.startsWith("Tensor")) {
                return null;
            }
            return new org.bytedeco.pytorch.TensorType(t);
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * 造一个 int64 张量常量，返回它的 ONNX 名字。
     *
     * <p>作为<b>初始化器</b>（不是 Constant 节点）——
     * ONNX 的 {@code axes} / {@code shape} / {@code starts} 这些输入
     * 必须与主输入同类型（int64），用 initializer 最直接。</p>
     *
     * @param values 整数值
     * @return 初始化器名
     */
    String makeInt64Tensor(long[] values) {
        byte[] raw = new byte[values.length * 8];
        for (int i = 0; i < values.length; i++) {
            long v = values[i];
            for (int b = 0; b < 8; b++) {
                raw[i * 8 + b] = (byte) ((v >> (8 * b)) & 0xFF);
            }
        }
        String name = uniqueName("ints_" + (initializerBytes.size()));
        // ★ TensorProto 的 name 字段必须与注册名一致 ★
        // ONNX Runtime 读初始化器时用的是 TensorProto.name，
        // 如果这里写死成 "ints"（而注册名是 "ints_10"），
        // 节点引用的 "ints_10" 就找不到对应初始化器，
        // 报 "Node input 'ints_10' is not a graph input, initializer"。
        byte[] proto = ONNXProtoEncoder.encodeTensor(name,
                org.bytedeco.onnx.TensorProto.INT64,
                new long[]{values.length}, raw);
        initializerBytes.put(name, proto);
        initializerNames.put(name, Boolean.TRUE);
        runtimeElemTypes.put(name, org.bytedeco.onnx.TensorProto.INT64);
        return name;
    }

    /**
     * 造一个标量张量常量（给 Clip 的 min/max、Pow 的指数用）。
     *
     * <p><b>类型必须与主输入一致</b>，否则 ONNX Runtime 报
     * "Type parameter (T) of Optype (Clip) bound to different types"。</p>
     *
     * @param value  值
     * @param onnxType ONNX 元素类型
     * @return 初始化器名
     */
    String makeScalarTensor(double value, int onnxType) {
        // ★ 类型必须与主输入一致 ★
        // Clip 的 min/max 必须和被裁剪的张量同类型，
        // 否则 ORT 报 "Optype (Clip) bound to different types"。
        //
        // 注意：不能统一映射成导出目标 dtype —— 消费方的类型是
        // 由 ATen 图决定的（显式 fp32 的局部计算就是 fp32）。
        byte[] raw = scalarBytes(value, onnxType);
        String name = uniqueName("scalar_" + (initializerBytes.size()));
        // TensorProto.name 必须与注册名一致（见 makeInt64Tensor 的说明）
        byte[] proto = ONNXProtoEncoder.encodeTensor(name,
                onnxType, new long[]{1}, raw);
        initializerBytes.put(name, proto);
        initializerNames.put(name, Boolean.TRUE);
        runtimeElemTypes.put(name, onnxType);
        return name;
    }

    /**
     * 标量值 → 指定 ONNX 类型的原始字节。
     *
     * @param value    值
     * @param onnxType ONNX 元素类型
     * @return 原始字节
     */
    /**
     * 把一组浮点值编码成指定 ONNX 类型的原始字节。
     *
     * <p>fp16 时每个值占 2 字节（IEEE 754 binary16），
     * fp32 时每个值占 4 字节。</p>
     *
     * @param values   浮点值
     * @param onnxType ONNX elem_type（必须是 FLOAT / FLOAT16 / DOUBLE）
     * @return 原始字节（小端序）
     */
    byte[] floatListBytes(double[] values, int onnxType) {
        if (onnxType == org.bytedeco.onnx.TensorProto.FLOAT16) {
            byte[] b = new byte[values.length * 2];
            for (int i = 0; i < values.length; i++) {
                byte[] s = scalarBytes(values[i], org.bytedeco.onnx.TensorProto.FLOAT16);
                b[i * 2] = s[0];
                b[i * 2 + 1] = s[1];
            }
            return b;
        }
        if (onnxType == org.bytedeco.onnx.TensorProto.DOUBLE) {
            byte[] b = new byte[values.length * 8];
            for (int i = 0; i < values.length; i++) {
                byte[] s = scalarBytes(values[i], org.bytedeco.onnx.TensorProto.DOUBLE);
                System.arraycopy(s, 0, b, i * 8, 8);
            }
            return b;
        }
        byte[] b = new byte[values.length * 4];
        for (int i = 0; i < values.length; i++) {
            byte[] s = scalarBytes(values[i], org.bytedeco.onnx.TensorProto.FLOAT);
            System.arraycopy(s, 0, b, i * 4, 4);
        }
        return b;
    }

    byte[] scalarBytes(double value, int onnxType) {        if (onnxType == org.bytedeco.onnx.TensorProto.FLOAT) {
            byte[] b = new byte[4];
            int bits = Float.floatToIntBits((float) value);
            for (int i = 0; i < 4; i++) {
                b[i] = (byte) ((bits >> (8 * i)) & 0xFF);
            }
            return b;
        }
        if (onnxType == org.bytedeco.onnx.TensorProto.FLOAT16) {
            // IEEE 754 binary16：符号 1 位 + 指数 5 位 + 尾数 10 位
            byte[] b = new byte[2];
            int bits = Float.floatToIntBits((float) value);
            int sign = (bits >>> 16) & 0x8000;
            int exp = ((bits >>> 23) & 0xFF) - 127 + 15;
            int mant = bits & 0x7FFFFF;
            int h;
            if (exp <= 0) {
                // 下溢（含 ±0 与极小值）
                h = sign;
            } else if (exp >= 31) {
                // 上溢 → ±inf
                h = sign | 0x7C00;
            } else {
                h = sign | (exp << 10) | (mant >>> 13);
            }
            b[0] = (byte) (h & 0xFF);
            b[1] = (byte) ((h >> 8) & 0xFF);
            return b;
        }
        if (onnxType == org.bytedeco.onnx.TensorProto.DOUBLE) {
            byte[] b = new byte[8];
            long bits = Double.doubleToLongBits(value);
            for (int i = 0; i < 8; i++) {
                b[i] = (byte) ((bits >> (8 * i)) & 0xFF);
            }
            return b;
        }
        if (onnxType == org.bytedeco.onnx.TensorProto.INT64) {
            byte[] b = new byte[8];
            long v = (long) value;
            for (int i = 0; i < 8; i++) {
                b[i] = (byte) ((v >> (8 * i)) & 0xFF);
            }
            return b;
        }
        if (onnxType == org.bytedeco.onnx.TensorProto.INT32) {
            byte[] b = new byte[4];
            int v = (int) value;
            for (int i = 0; i < 4; i++) {
                b[i] = (byte) ((v >> (8 * i)) & 0xFF);
            }
            return b;
        }
        if (onnxType == org.bytedeco.onnx.TensorProto.BOOL) {
            return new byte[]{(byte) (value != 0 ? 1 : 0)};
        }
        return scalarBytes(value, org.bytedeco.onnx.TensorProto.FLOAT);
    }

    /**
     * 写一个张量成初始化器，返回名字。
     *
     * @param base 名字前缀
     * @param t    张量
     * @return 初始化器名
     */
    String makeInitializer(String base, Tensor t) {
        String name = uniqueName(base + "_" + (initializerBytes.size()));
        writeInitializer(name, t);
        return name;
    }

    /**
     * 发一个<b>中间节点</b>（不直接对应任何 ATen 节点的输出）。
     *
     * <p>用于「一个 ATen 节点要展开成多个 ONNX 节点」的场景
     * （例如 squeeze 需要先逐维降、再补回保留的维）。
     * 返回生成的张量名，供后续节点引用。</p>
     *
     * @param onnxOp ONNX 算子名
     * @param ins    输入名列表
     * @param attrs  属性列表
     * @return 输出的张量名；失败返回 {@code null}
     */
    String emitTemp(String onnxOp, List<String> ins, List<byte[]> attrs) {
        try {
            String outName = uniqueName("tmp_" + onnxOp.toLowerCase(java.util.Locale.ROOT)
                    + "_" + (tempCounter++));
            addNode(ONNXProtoEncoder.encodeNode(onnxOp, outName, null, ins,
                    ONNXProtoEncoder.listOf(outName), attrs), ins);
            // ★ 记录运行时类型 ★
            // 中间节点的类型与它的第一个输入一致（绝大多数算子如此）。
            // 不记录的话，类型统一会认为这个张量「类型未知」而放弃处理，
            // 下游就会报 "Optype (Mul) bound to different types"。
            if (!ins.isEmpty()) {
                Integer t = runtimeElemTypes.get(ins.get(0));
                if (t != null) {
                    runtimeElemTypes.put(outName, t);
                }
            }
            return outName;
        } catch (Throwable e) {
            warnings.add("生成中间节点 " + onnxOp + " 失败: " + e);
            return null;
        }
    }

    /**
     * 把一个已生成的张量挂到某个 ATen 节点的输出上。
     *
     * <p>用于「展开成多个 ONNX 节点」的场景：前面的中间节点已经产出结果，
     * 这里再发一个 {@code Identity} 把结果接到 ATen 节点的输出名上，
     * 这样下游节点引用的是正确的名字。</p>
     *
     * @param onnxOp  算子名（通常用 {@code Identity}）
     * @param node    ATen 节点
     * @param srcName 已生成的张量名
     * @param attrs   属性列表
     * @return 是否成功
     */
    boolean emitAs(String onnxOp, JitNode node, String srcName, List<byte[]> attrs) {
        try {
            ValueArrayRef outs = node.outputs();
            if (outs.size() < 1) {
                return false;
            }
            String outName = outputNameFor(outs.get(0), 0);
            addNode(ONNXProtoEncoder.encodeNode(onnxOp,
                    onnxOp + "_" + (tempCounter++), null,
                    java.util.Collections.singletonList(srcName),
                    ONNXProtoEncoder.listOf(outName), attrs),
                    java.util.Collections.singletonList(srcName));
            valueNames.put(valueKey(outs.get(0)), outName);
            for (int i = 1; i < outs.size(); i++) {
                valueNames.put(valueKey(outs.get(i)), outName);
            }
            // ★ 记录运行时类型（与源张量一致）★
            Integer srcType = runtimeElemTypes.get(srcName);
            if (srcType != null) {
                runtimeElemTypes.put(outName, srcType);
            }
            return true;
        } catch (Throwable e) {
            warnings.add("挂接 " + onnxOp + " 输出失败: " + e);
            return false;
        }
    }

    /**
     * 按名字取回一个初始化器对应的张量。
     *
     * <p>用于 RNN 权重重排 —— 需要拿到原始张量再重排门顺序。</p>
     *
     * <p>只返回<b>与模块共享 storage 的原始参数</b>；fp32 转换副本 /
     * 转置副本不会保留（否则内存峰值会翻倍）。</p>
     *
     * @param name 初始化器名
     * @return 张量；找不到返回 null
     */
    Tensor tensorOfInitializer(String name) {
        if (name == null) {
            return null;
        }
        Tensor t = retainedSourceTensors.get(name);
        return t;
    }

    /**
     * 从 int64 张量读出整型列表。
     *
     * @param t int64 张量
     * @return 整型列表；类型不对返回 null
     */
    long[] intListFromTensor(Tensor t) {
        if (t == null || !t.defined()) {
            return null;
        }
        try {
            if (!"Long".equals(t.scalar_type().toString())) {
                return null;
            }
            long n = t.numel();
            long[] out = new long[(int) n];
            org.bytedeco.javacpp.LongPointer p = t.contiguous().cpu().data_ptr_long();
            for (int i = 0; i < out.length; i++) {
                out[i] = p.get(i);
            }
            return out;
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * 发一个「单输出」的 ONNX 节点。
     *
     * @param onnxOp  ONNX 算子名
     * @param node   原 ATen 节点（取它的输出来命名）
     * @param ins    ONNX 输入名列表
     * @param attrs  属性
     * @return 是否成功
     */
    boolean emitSimple(String onnxOp, JitNode node, List<String> ins,
                       List<byte[]> attrs) {
        try {
            ValueArrayRef outs = node.outputs();
            if (outs.size() < 1) {
                return false;
            }
            String outName = outputNameFor(outs.get(0), 0);
            addNode(ONNXProtoEncoder.encodeNode(onnxOp,
                    onnxOp + "_" + (tempCounter++), null, ins,
                    ONNXProtoEncoder.listOf(outName), attrs), ins);
            valueNames.put(valueKey(outs.get(0)), outName);
            // 多输出算子（RNN 的 Y / Y_h）都指到同一个名字
            for (int i = 1; i < outs.size(); i++) {
                valueNames.put(valueKey(outs.get(i)), outName);
            }
            // ★ 记录运行时类型 ★
            // 输出类型就是 ATen 节点输出的类型（展开后的语义等价）。
            recordRuntimeType(outName, elemTypeOfNodeOutput(node, 0));
            return true;
        } catch (Throwable e) {
            warnings.add("生成 " + onnxOp + " 节点失败: " + e);
            return false;
        }
    }

    /**
     * 把 {@code aten::t} 翻成 ONNX 的 {@code Transpose(perm=[1,0])}。
     *
     * <p>{@code aten::t} 只对前两维做转置，而 ONNX {@code Transpose}
     * 不给 perm 时默认是「反转所有维度」，语义不等价。</p>
     *
     * @param node ATen 节点
     * @return 是否成功
     */
    private boolean expandTranspose2D(JitNode node) {
        try {
            ValueArrayRef ins = node.inputs();
            if (ins.size() < 1) {
                return false;
            }
            Value in = ins.get(0);
            String inName = valueNames.get(valueKey(in));
            if (inName == null) {
                return false;
            }
            ValueArrayRef outs = node.outputs();
            if (outs.size() < 1) {
                return false;
            }
            String outName = outputNameFor(outs.get(0), 0);
            byte[] perm = ONNXProtoEncoder.encodeIntsAttribute("perm",
                    new long[]{1, 0});
            addNode(ONNXProtoEncoder.encodeNode("Transpose",
                    "Transpose_" + (tempCounter++), null,
                    ONNXProtoEncoder.listOf(inName),
                    ONNXProtoEncoder.listOf(outName),
                    ONNXProtoEncoder.listOf(perm)),
                    ONNXProtoEncoder.listOf(inName));
            valueNames.put(valueKey(outs.get(0)), outName);
            return true;
        } catch (Throwable e) {
            warnings.add("展开 aten::t 失败: " + e);
            return false;
        }
    }

    /**
     * 把 {@code aten::size(x, dim)} 翻成 ONNX 的组合算子。
     *
     * <p>ONNX 没有「取维度长度」的算子，要组合出来：</p>
     * <pre>
     *   s   = Shape(x)            # [rank] 的 int64 1-D 张量
     *   g   = Gather(s, [dim])    # 1-D，元素是那一维的长度
     *   out = Squeeze(g)         # 0-D 标量
     * </pre>
     *
     * <p><b>为什么重要</b>：动态序列长度（{@code aten::size(input, 1)}）
     * 是「同一份模型跑不同长度输入」的关键。把它翻译错，
     * Reshape 的 shape 就会用错的常量，模型只能跑一种长度。</p>
     *
     * @param node ATen 节点
     * @return 是否成功
     */
    private boolean expandSize(JitNode node) {
        try {
            ValueArrayRef ins = node.inputs();
            if (ins.size() < 1) {
                return false;
            }
            Value in = ins.get(0);
            String inName = valueNames.get(valueKey(in));
            if (inName == null) {
                return false;
            }
            // dim：aten::size(x, dim) 的第 2 个输入是常量 int
            long dim = 0;
            if (ins.size() >= 2) {
                Tensor c = tryReadConstant(ins.get(1));
                if (c != null) {
                    dim = c.item().toLong();
                }
            }
            ValueArrayRef outs = node.outputs();
            if (outs.size() < 1) {
                return false;
            }
            String outName = outputNameFor(outs.get(0), 0);

            // 1) Shape(x)
            String shapeOut = uniqueName("Shape_out_" + tempCounter);
            addNode(ONNXProtoEncoder.encodeNode("Shape",
                    "Shape_" + (tempCounter++), null,
                    ONNXProtoEncoder.listOf(inName),
                    ONNXProtoEncoder.listOf(shapeOut),
                    null), ONNXProtoEncoder.listOf(inName));

            // 2) 常量 indices = [dim]
            String idxName = uniqueName("size_idx_" + tempCounter);
            byte[] idxTensor = ONNXProtoEncoder.encodeTensor(idxName,
                    org.bytedeco.onnx.TensorProto.INT64,
                    new long[]{1}, int64Bytes(dim));
            addNode(ONNXProtoEncoder.encodeNode("Constant",
                    "size_idx_const_" + (tempCounter++), null,
                    new ArrayList<String>(),
                    ONNXProtoEncoder.listOf(idxName),
                    ONNXProtoEncoder.listOf(
                            ONNXProtoEncoder.encodeTensorAttribute("value", idxTensor))),
                    new ArrayList<String>());

            // 3) Gather(shape, indices) -> [len]
            String gatherOut = uniqueName("Gather_out_" + tempCounter);
            addNode(ONNXProtoEncoder.encodeNode("Gather",
                    "Gather_" + (tempCounter++), null,
                    ONNXProtoEncoder.listOf(shapeOut, idxName),
                    ONNXProtoEncoder.listOf(gatherOut),
                    null), ONNXProtoEncoder.listOf(shapeOut, idxName));

            // 4) Squeeze -> 0-D 标量
            addNode(ONNXProtoEncoder.encodeNode("Squeeze",
                    "Squeeze_" + (tempCounter++), null,
                    ONNXProtoEncoder.listOf(gatherOut),
                    ONNXProtoEncoder.listOf(outName),
                    null), ONNXProtoEncoder.listOf(gatherOut));

            valueNames.put(valueKey(outs.get(0)), outName);
            return true;
        } catch (Throwable e) {
            warnings.add("展开 aten::size 失败: " + e);
            return false;
        }
    }

    /** long → 8 字节小端（ONNX int64 raw_data）。 */
    private static byte[] int64Bytes(long v) {
        byte[] b = new byte[8];
        for (int i = 0; i < 8; i++) {
            b[i] = (byte) ((v >> (8 * i)) & 0xFF);
        }
        return b;
    }

    /**
     * 把某个输入对应的<b>常量权重</b>转置成新初始化器，返回新名字。
     *
     * <p>用途：{@code aten::linear(x, w, b)} 的权重布局是 [out, in]，
     * 而 ONNX {@code MatMul(x, w)} 要求 [in, out]。</p>
     *
     * <p><b>为什么在初始化器层面转置</b>：</p>
     * <ul>
     *   <li>省掉运行期 Transpose 节点（少一次内存搬运）；</li>
     *   <li>与 C++ 通路（{@code onnx_aten_converter.h} 的 aten::t 分支
     *       把转置折进 initializer）形态一致；</li>
     *   <li>量化器（MatMulNBits）只认 initializer，
     *       转置后仍是 initializer，int4 导出不受影响。</li>
     * </ul>
     *
     * <p>如果该输入不是常量（例如权重来自图输入），返回 null ——
     * 调用方改走运行期 Transpose 节点。</p>
     *
     * @param node       ATen 节点
     * @param inputIndex 输入下标
     * @param currentName 当前使用的名字（回退用）
     * @return 转置后的初始化器名；无法转置返回 null
     */
    private String transposeInitializer(JitNode node, int inputIndex,
                                       String currentName) {
        try {
            ValueArrayRef ins = node.inputs();
            if (inputIndex >= ins.size()) {
                return null;
            }
            Value v = ins.get(inputIndex);
            Tensor t = tryReadConstant(v);
            if (t == null || t.dim() < 2) {
                return null;
            }
            // 已经在初始化器里了吗？是的话说明已经被转置过，别重复转。
            long[] shape = t.shape();
            if (shape[0] <= shape[1] && shape.length == 2) {
                // [out, in] 且 out <= in —— 可能是 [in, out]，
                // 无法从形状判断，只能靠「这个常量是否已被转置过」来判断。
                // 保守起见仍然转置（linear 的语义一定是 [out, in]）。
            }
            Tensor transposed = t.transpose(0, 1).contiguous();
            String newName = uniqueName(currentName + "_t");
            // ★ retain=false ★
            //
            // transposed 是**全新**的内存（转置必须复制）。
            // 留住它 = 内存峰值多一份模型。3B 就是 +7GB，直接 OOM。
            writeInitializer(newName, transposed, false);
            if (!initializerNames.containsKey(newName)) {
                return null;
            }
            return newName;
        } catch (Throwable e) {
            warnings.add("转置权重失败: " + e);
            return null;
        }
    }

    /**
     * 把 {@code addmm} / {@code linear} 拆成 ONNX 的 MatMul + Add 两个节点。
     *
     * <p>ATen 语义：</p>
     * <ul>
     *   <li>{@code addmm(bias, x, wT, beta, alpha)} =
     *       {@code beta * bias + alpha * (x @ wT)}</li>
     *   <li>{@code linear(x, w, b)} = {@code x @ w.T + b}</li>
     * </ul>
     *
     * <p>ONNX 的 {@code MatMul} 不带 bias，所以拆成两个节点：</p>
     * <pre>
     *   t1   = MatMul(x, wT)
     *   out  = Add(bias, t1)
     * </pre>
     *
     * <p><b>beta / alpha</b>：{@code addmm} 的这两个系数在 traced 图里
     * 是<b>节点属性</b>（{@code node.i("beta")}），不是输入张量 ——
     * 早期版本按「第 3/4 个输入是常量」去读，读到的其实是
     * {@code wT} 与 {@code beta}，导致 beta/alpha 被当成 1，
     * 非 1 的系数会算错。这里改成读属性，读不到再退回输入常量。</p>
     *
     * @param node       原始 ATen 节点
     * @param atenOp     ATen 算子名
     * @return 是否成功展开
     */
    private boolean expandMatMulBias(JitNode node, String atenOp) {
        try {
            ValueArrayRef ins = node.inputs();
            ValueArrayRef nodeOuts = node.outputs();
            if (ins.size() < 3 || nodeOuts.size() < 1) {
                return false;
            }

            // linear(x, w, b) 的权重布局与 addmm 不同：
            //   linear 用 w（[out, in]），ONNX 的 MatMul 要 [in, out]，需要转置；
            //   addmm 用的已经是转置好的 wT（[in, out]）。
            int xIdx;
            int wIdx;
            int bIdx;
            if (atenOp.equals("linear")) {
                xIdx = 0;
                wIdx = 1;
                bIdx = 2;
            } else {
                // addmm(bias, x, wT, beta, alpha)
                bIdx = 0;
                xIdx = 1;
                wIdx = 2;
            }

            String xName = valueNames.get(valueKey(ins.get(xIdx)));
            String wName = valueNames.get(valueKey(ins.get(wIdx)));
            String biasName = valueNames.get(valueKey(ins.get(bIdx)));
            if (xName == null || wName == null || biasName == null) {
                warnings.add("算子 " + atenOp + " 的输入尚未解析（拓扑序异常）");
                return false;
            }

            if (atenOp.equals("linear")) {
                // ★ 转置权重 ★
                //
                // ONNX 的 MatMul(x, w) 要求 w 的形状是 [in, out]，
                // 而 aten::linear 的权重是 [out, in]。
                // script() 的图里权重以 prim::Constant 出现，
                // 所以可以直接在**初始化器层面**转置（省掉运行期
                // Transpose 节点，也跟 C++ 通路的常量折叠一致）。
                wName = transposeInitializer(node, wIdx, wName);
                if (wName == null) {
                    return false;
                }
            }

            // ---- beta / alpha ----
            double beta = 1.0;
            double alpha = 1.0;
            if (!atenOp.equals("linear")) {
                beta = readDoubleAttr(node, "beta", 1.0);
                alpha = readDoubleAttr(node, "alpha", 1.0);
            }

            // MatMul 的中间结果名
            String mmOut = uniqueName("MatMul_out_" + tempCounter);

            // 1) MatMul
            addNode(ONNXProtoEncoder.encodeNode("MatMul",
                    "MatMul_" + (tempCounter++), null,
                    ONNXProtoEncoder.listOf(xName, wName),
                    ONNXProtoEncoder.listOf(mmOut),
                    null), ONNXProtoEncoder.listOf(xName, wName));

            // ---- alpha != 1：t1 = alpha * MatMul(x, wT) ----
            String scaled = mmOut;
            if (alpha != 1.0) {
                scaled = uniqueName("Mul_out_" + tempCounter);
                byte[] alphaAttr = ONNXProtoEncoder.encodeFloatAttribute("value",
                        (float) alpha);
                byte[] constNode = ONNXProtoEncoder.encodeNode("Constant",
                        "alpha_const_" + (tempCounter++), null,
                        new ArrayList<String>(),
                        ONNXProtoEncoder.listOf(scaled),
                        ONNXProtoEncoder.listOf(alphaAttr));
                addNode(constNode, new ArrayList<String>());
                addNode(ONNXProtoEncoder.encodeNode("Mul",
                        "Mul_" + (tempCounter++), null,
                        ONNXProtoEncoder.listOf(mmOut, scaled),
                        ONNXProtoEncoder.listOf(scaled + "_scaled"),
                        null), ONNXProtoEncoder.listOf(mmOut, scaled));
                scaled = scaled + "_scaled";
            }

            // ---- beta != 1：bias = beta * bias ----
            String biasVal = biasName;
            if (beta != 1.0) {
                String biasScaled = uniqueName("Mul_bias_" + tempCounter);
                byte[] betaAttr = ONNXProtoEncoder.encodeFloatAttribute("value",
                        (float) beta);
                addNode(ONNXProtoEncoder.encodeNode("Constant",
                        "beta_const_" + (tempCounter++), null,
                        new ArrayList<String>(),
                        ONNXProtoEncoder.listOf(biasScaled),
                        ONNXProtoEncoder.listOf(betaAttr)), new ArrayList<String>());
                addNode(ONNXProtoEncoder.encodeNode("Mul",
                        "Mul_bias_" + (tempCounter++), null,
                        ONNXProtoEncoder.listOf(biasName, biasScaled),
                        ONNXProtoEncoder.listOf(biasScaled + "_scaled"),
                        null), ONNXProtoEncoder.listOf(biasName, biasScaled));
                biasVal = biasScaled + "_scaled";
            }

            // 2) Add(bias, mmOut)
            Value outValue = nodeOuts.get(0);
            String outName = outputNameFor(outValue, 0);
            addNode(ONNXProtoEncoder.encodeNode("Add",
                    "Add_" + (tempCounter++), null,
                    ONNXProtoEncoder.listOf(biasVal, scaled),
                    ONNXProtoEncoder.listOf(outName),
                    null), ONNXProtoEncoder.listOf(biasVal, scaled));

            valueNames.put(valueKey(outValue), outName);

            // ★ 记录输出形状 ★
            //
            // aten::linear / addmm 的输出 Value 类型**只有 dtype 没有尺寸**
            // （torch.jit.script 出来就是 TensorType(elem_type) 而已），
            // concrete_sizes() 取不到东西。
            //
            // 但 ONNX 的 checker 要求图输出的 value_info 必须带 shape，
            // 否则报 "Field 'shape' of 'type' is required but missing"。
            //
            // 解法：从输入 x 的形状推导 —— MatMul(x, w) 的输出形状是
            // 「x 的形状，最后一维换成 w 的输出维」。
            recordLinearOutputShape(outName, ins.get(xIdx), node, wIdx, atenOp);

            // 如果 addmm 还有额外输出（比如 out= 变体），也指到同一个名字
            for (int i = 1; i < nodeOuts.size(); i++) {
                valueNames.put(valueKey(nodeOuts.get(i)), outName);
            }
            return true;
        } catch (Throwable e) {
            warnings.add("展开 " + atenOp + " 失败: " + e);
            return false;
        }
    }

    /**
     * 推导并记录 {@code linear} / {@code addmm} 的输出形状。
     *
     * <p>输出形状 = 输入 x 的形状，最后一维换成权重的输出维
     * （{@code linear} 的权重是 [out, in]，所以输出维是权重<b>第 0</b>维；
     * {@code addmm} 的权重已经是 [in, out]，输出维是<b>第 1</b>维）。</p>
     *
     * @param outName ONNX 输出名
     * @param xValue  输入 x 的 ATen Value
     * @param node    ATen 节点
     * @param wIdx    权重在节点输入里的下标
     * @param atenOp  ATen 算子名（{@code linear} / {@code addmm}）
     */
    private void recordLinearOutputShape(String outName, Value xValue, JitNode node,
                                          int wIdx, String atenOp) {
        try {
            long[] xShape = concreteSizesOf(xValue);
            if (xShape == null || xShape.length == 0) {
                return;
            }
            // 权重形状：[out, in]（linear）或 [in, out]（addmm）
            long[] wShape = null;
            ValueArrayRef ins = node.inputs();
            if (wIdx < ins.size()) {
                Tensor wt = tryReadConstant(ins.get(wIdx));
                if (wt != null) {
                    wShape = wt.shape();
                }
            }
            if (wShape == null || wShape.length < 2) {
                return;
            }
            long[] out = xShape.clone();
            long outDim = atenOp.equals("linear") ? wShape[0] : wShape[1];
            out[out.length - 1] = outDim;
            recordTempShape(outName, out, elemTypeOfValue(xValue));
        } catch (Throwable ignored) {
            // 形状推不出来不影响导出
        }
    }

    /**
     * 读一个 ATen 节点的数值属性（int / double / 布尔）。
     *
     * @param node  节点
     * @param name  属性名
     * @param def   读不到时的默认值
     * @return 属性值
     */
    private double readDoubleAttr(JitNode node, String name, double def) {
        try {
            if (!node.hasAttributeS(name)) {
                return def;
            }
            org.bytedeco.pytorch.c10.Symbol sym =
                    org.bytedeco.pytorch.c10.Symbol.attr(name);
            // 先试 int 属性，再试 double 属性。
            try {
                if (node.hasAttributeS(name)) {
                    long v = node.i(sym);
                    return (double) v;
                }
            } catch (Throwable ignored) {
                // 不是 int 属性，继续试 double
            }
            try {
                return node.f(sym);
            } catch (Throwable ignored) {
                return def;
            }
        } catch (Throwable e) {
            return def;
        }
    }

    /**
     * 把 ATen 节点的属性翻译成 ONNX 属性。
     *
     * <p>ATen 的属性名与 ONNX 大体一致（{@code dim} / {@code axis} /
     * {@code alpha} / {@code keepdim}），但有几个常见的改名与语义差异：</p>
     * <ul>
     *   <li>ATen 的 {@code dim} → ONNX 的 {@code axes}（int[]）；</li>
     *   <li>ATen 的 {@code keepdim} → ONNX 的 {@code keepdims}；</li>
     * </ul>
     */
    private List<byte[]> applyAtenAttributes(JitNode node, String atenOp,
                                             ONNXOpSchema schema) {
        List<byte[]> attrs = new ArrayList<>();
        // TorchScript 的节点属性不直接暴露给 JavaCPP，
        // 这里采用「从节点输入里读常量」的方式拿 dim / alpha 等。
        //
        // 常见形态：aten::add(Tensor, Tensor, Scalar alpha) —— alpha 是第 3 个输入；
        //           aten::sum(Tensor, int[1]? dim, bool keepdim) —— dim/keepdim 是后续输入。
        ValueArrayRef ins = node.inputs();
        for (int i = 0; i < ins.size(); i++) {
            Value v = ins.get(i);
            Tensor c = tryReadConstant(v);
            if (c == null) {
                continue;
            }
            // 已作为张量输入传出去的常量，不再作为属性重复。
            String attrName = null;
            Object value = null;
            if (atenOp.equals("add") || atenOp.equals("sub") || atenOp.equals("mul")) {
                if (i == 2) { attrName = "alpha"; value = scalarOf(c); }
            } else if (atenOp.startsWith("sum") || atenOp.startsWith("mean")
                    || atenOp.startsWith("prod") || atenOp.startsWith("amax")
                    || atenOp.startsWith("amin") || atenOp.startsWith("max")
                    || atenOp.startsWith("min") || atenOp.startsWith("argmax")
                    || atenOp.startsWith("argmin") || atenOp.equals("logsumexp")
                    || atenOp.equals("norm")) {
                if (i == 1) { attrName = "axes"; value = intListOf(c); }
                else if (i == 2) { attrName = "keepdims"; value = boolOf(c); }
            } else if (atenOp.equals("softmax") || atenOp.equals("log_softmax")) {
                if (i == 1) { attrName = "axis"; value = intScalarOf(c); }
            } else if (atenOp.equals("sigmoid") || atenOp.equals("tanh")
                    || atenOp.equals("relu")) {
                if (i == 1) { attrName = "axis"; value = intScalarOf(c); }
            } else if (atenOp.startsWith("view") || atenOp.startsWith("reshape")
                    || atenOp.equals("expand") || atenOp.equals("squeeze")
                    || atenOp.equals("unsqueeze") || atenOp.equals("flatten")) {
                if (i == 1) { attrName = "shape"; value = intListOf(c); }
            } else if (atenOp.equals("transpose")) {
                if (i == 1) { attrName = "perm"; value = intListOf(c); }
            } else if (atenOp.equals("clamp")) {
                if (i == 1) { attrName = "min"; value = scalarOf(c); }
                else if (i == 2) { attrName = "max"; value = scalarOf(c); }
            } else if (atenOp.equals("gather") || atenOp.equals("select")) {
                // aten::gather(self, dim, index) / aten::select(self, dim, index)
                //   -> ONNX Gather(data, indices, axis=dim)
                if (i == 1) { attrName = "axis"; value = intScalarOf(c); }
            }
            if (attrName == null || value == null) {
                continue;
            }
            // 只写官方 schema 声明过的属性，避免校验失败。
            if (!schema.getAttributes().isEmpty() && !schema.hasAttribute(attrName)) {
                continue;
            }
            byte[] attr = encodeAttribute(attrName, value);
            if (attr != null) {
                attrs.add(attr);
            }
        }
        return attrs;
    }

    // ------------------------------------------------------------------
    // 常量
    // ------------------------------------------------------------------

    /**
     * prim::Constant → ONNX 初始化器 / Constant 节点。
     *
     * <p><b>为什么多维张量常量写成 initializer</b>：traced 图里权重
     * （embedding 表、linear 权重）都是 {@code prim::Constant}。如果内联成
     * {@code Constant} 节点的 tensor 属性，ONNX Runtime 仍然能用，但：
     * <ul>
     *   <li>量化器（MatMulNBits / QLinearMatMul）只认 <b>initializer</b>，
     *       内联常量会被跳过 —— int4 导出会一个量化算子都没有；</li>
     *   <li>大模型权重内联会让图本体膨胀，与 C++ 通路
     *       （{@code onnx_aten_converter.h} 把权重写成 initializer）
     *       形态不一致。</li>
     * </ul>
     *
     * <p>标量 / 形状这类小常量仍内联成 {@code Constant} 节点 ——
     * 它们不是权重，没有量化需求。</p>
     */
    private boolean translateConstant(JitNode node) {
        ValueArrayRef outs = node.outputs();
        if (outs.size() == 0) {
            return false;
        }
        Value v = outs.get(0);
        Tensor t = tryReadConstant(v);
        if (t == null) {
            // 非张量常量（float / int / bool / 列表）——
            // TorchScript 把它们也编码成 prim::Constant，但属性是
            // "value" = IValue/标量，而不是 TensorAttr。
            // 这里统一写成 ONNX Constant 节点的 tensor 属性，
            // 否则消费它的算子会拿到一个没有来源的占位输入。
            AtenConst c = AtenConst.read(v);
            if (!c.isPresent()) {
                return false;
            }
            return writeScalarConstant(v, c);
        }
        String name = uniqueName("const_" + (tempCounter++));
        int dtype = onnxDataType(t);
        // ★ 类型与字节必须一致 ★
        //
        // 图的目标 dtype 是 fp16，但这个常量张量本身可能是 fp32
        // （例如非参数类的常量）。直接按 fp32 的字节写、声明成 fp16，
        // ORT 报 "raw_data size (4 bytes) does not match expected size
        // from shape and data type (2 bytes)"。
        //
        // 所以这里先按目标 dtype 转一遍，再取字节。
        if (targetDtype >= 0) {
            int cur = dtype;
            int want = mapFloatElemType(cur);
            if (want != cur && isFloatOnnxType(cur)) {
                Tensor src = t;
                try {
                    src = castTo(t, want);
                } catch (Throwable e) {
                    warnings.add("常量 " + name + " 转目标 dtype 失败（按原 dtype 写出）: " + e);
                    src = t;
                    want = cur;
                }
                t = src;
                dtype = want;
            }
        }
        byte[] raw = ONNXProtoEncoder.rawDataOf(t, dtype);
        if (raw == null) {
            // 不支持的 dtype：改成 initializer 形式
            writeInitializer(name, t);
            valueNames.put(valueKey(v), name);
            return true;
        }
        // 多维张量 → initializer；标量 → 内联 Constant 节点
        if (t.dim() >= 1 && t.numel() > 1) {
            writeInitializer(name, t);
            valueNames.put(valueKey(v), name);
            return true;
        }
        byte[] tensorProto = ONNXProtoEncoder.encodeTensor(name, dtype, t.shape(), raw);
        byte[] attr = ONNXProtoEncoder.encodeTensorAttribute("value", tensorProto);
        addNode(ONNXProtoEncoder.encodeNode("Constant", name, null,
                new ArrayList<String>(), ONNXProtoEncoder.listOf(name),
                ONNXProtoEncoder.listOf(attr)), new ArrayList<String>());
        valueNames.put(valueKey(v), name);
        return true;
    }

    /**
     * 把「标量 / 列表常量」写成 ONNX Constant 节点。
     *
     * <p>ONNX 的 Constant 节点只支持 tensor 属性，所以 int / float / bool
     * 要先转成对应的张量 dtype：
     * <ul>
     *   <li>INT / INT_LIST → INT64</li>
     *   <li>FLOAT / DOUBLE_LIST → FLOAT</li>
     *   <li>BOOL → BOOL</li>
     * </ul>
     * </p>
     */
    private boolean writeScalarConstant(Value v, AtenConst c) {
        int dtype;
        long[] dims;
        byte[] raw;
        if (c.isIntLike()) {
            long[] vals = c.asIntList();
            if (vals == null || vals.length == 0) {
                return false;
            }
            dtype = org.bytedeco.onnx.TensorProto.INT64;
            dims = new long[]{vals.length};
            java.nio.ByteBuffer bb = java.nio.ByteBuffer
                    .allocate(vals.length * 8).order(java.nio.ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < vals.length; i++) {
                bb.putLong(vals[i]);
            }
            raw = bb.array();
        } else if (c.kind() == AtenConst.Kind.BOOL) {
            dtype = org.bytedeco.onnx.TensorProto.BOOL;
            dims = new long[]{1};
            raw = new byte[]{(byte) (c.asDouble() != 0 ? 1 : 0)};
        } else if (c.kind() == AtenConst.Kind.DOUBLE_LIST) {
            double[] vals = c.asDoubleList();
            if (vals == null || vals.length == 0) {
                return false;
            }
            // ★ 常量的 dtype 必须跟「消费它的节点」一致 ★
            //
            // 不能统一映射成导出目标 dtype —— 模型里有显式 fp32 的
            // 局部计算（RMSNorm 内部用 fp32 算方差），那里的常量
            // 必须是 fp32。
            //
            // fp16 导出走的是「先转参数再 trace」，图里的类型标注
            // 天然就是对的（除了显式 cast），所以这里按常量自身的
            // 类型写就行。
            dtype = org.bytedeco.onnx.TensorProto.FLOAT;
            dims = new long[]{vals.length};
            raw = floatListBytes(vals, dtype);
        } else {
            // 标量 float
            dtype = org.bytedeco.onnx.TensorProto.FLOAT;
            dims = new long[]{1};
            raw = floatListBytes(new double[]{c.asDouble()}, dtype);
        }
        String name = uniqueName("const_" + (tempCounter++));
        byte[] tensorProto = ONNXProtoEncoder.encodeTensor(name, dtype, dims, raw);
        byte[] attr = ONNXProtoEncoder.encodeTensorAttribute("value", tensorProto);
        addNode(ONNXProtoEncoder.encodeNode("Constant", name, null,
                new ArrayList<String>(), ONNXProtoEncoder.listOf(name),
                ONNXProtoEncoder.listOf(attr)), new ArrayList<String>());
        valueNames.put(valueKey(v), name);
        runtimeElemTypes.put(name, dtype);
        return true;
    }

    // ------------------------------------------------------------------
    // 低层写入
    // ------------------------------------------------------------------

    /** 写一个图初始化器（权重）。 */
    void writeInitializer(String name, Tensor t) {
        writeInitializer(name, t, true);
    }

    /**
     * 写一个图初始化器（权重）。
     *
     * @param name   初始化器名
     * @param t      张量
     * @param retain 是否把张量保留在 {@link #retainedSourceTensors} 里
     *               （供 RNN 权重重排读回）。<b>只对「与模块共享 storage
     *               的原始参数」传 true</b> —— 转换出来的 fp32 副本、
     *               转置出来的副本都是<b>全新内存</b>，留住它们就是
     *               把内存峰值翻倍。
     */
    void writeInitializer(String name, Tensor t, boolean retain) {
        if (initializerNames.containsKey(name)) {
            return;
        }
        // ★ 逐张量 dtype 转换（fp32）★
        //
        // 必须在这里做，而且必须逐张量做：
        //   * 整模型转 fp32 → 峰值 2×模型 → 3B 就 21GB，直接 OOM；
        //   * 逐张量转 → 峰值 = 一个张量的 fp32 副本（几十 MB），
        //     19.6GB / 120GB 的模型都能扛。
        //
        // 转换只影响**写出去的字节**，不碰模块里的原始张量
        // —— 所以 AOTI 导出拿到的还是原生 bf16，产物体积不变。
        Tensor src = t;
        if (targetDtype >= 0) {
            int cur = onnxDataType(t);
            if (cur != targetDtype
                    && (cur == org.bytedeco.onnx.TensorProto.FLOAT
                        || cur == org.bytedeco.onnx.TensorProto.FLOAT16
                        || cur == org.bytedeco.onnx.TensorProto.BFLOAT16
                        || cur == org.bytedeco.onnx.TensorProto.DOUBLE)) {
                try {
                    src = castTo(t, targetDtype);
                    convertedCount++;
                } catch (Throwable e) {
                    warnings.add("张量 " + name + " 转 fp32 失败（按原 dtype 写出）: " + e);
                    src = t;
                }
            }
        }
        int dtype = onnxDataType(src);
        // ★ 记录运行时类型（供类型统一用）★
        runtimeElemTypes.put(name, dtype);

        // ---- 流式外部数据通路（大模型专用）----
        //
        // 权重直接写进磁盘文件，不在堆上生成完整 byte[]。
        // 这是大模型 ONNX 导出不再 OOM 的关键。
        if (externalDataStream != null) {
            long bytes = ONNXProtoEncoder.elementSizeOf(dtype)
                    * src.numel();
            if (bytes <= 0) {
                warnings.add("张量 " + name + " 的 dtype 不支持 ONNX 导出，已跳过");
                return;
            }
            if (externalDataThreshold <= 0 || bytes >= externalDataThreshold) {
                long offset = externalDataOffset;
                long written;
                try {
                    written = ONNXProtoEncoder.writeRawDataTo(
                            src, dtype, externalDataStream);
                } catch (java.io.IOException e) {
                    warnings.add("张量 " + name + " 写入外部数据失败: " + e);
                    return;
                }
                if (written < 0) {
                    warnings.add("张量 " + name + " 的 dtype 不支持 ONNX 导出，已跳过");
                    return;
                }
                externalDataOffset += written;
                externalizedCount++;
                initializerBytes.put(name, ONNXProtoEncoder.encodeExternalTensor(
                        name, dtype, src.shape(), externalDataFileName, offset, written));
                initializerNames.put(name, Boolean.TRUE);
                if (retain) {
                    retainedSourceTensors.put(name, t);
                }
                return;
            }
        }

        byte[] raw = ONNXProtoEncoder.rawDataOf(src, dtype);
        if (raw == null) {
            warnings.add("张量 " + name + " 的 dtype 不支持 ONNX 导出，已跳过");
            return;
        }
        if (externalDataBuffer != null) {
            // ---- 外部数据形态（内存缓冲，小模型用）----
            //
            // 权重不内嵌进 protobuf，而是追加到外部数据文件；
            // TensorProto 只保留 location / offset / length 三条指针。
            //
            // ★ 必须先写完整个张量再记 offset ★
            //   偏移量是「写入前」的位置，否则长度计算会错位。
            if (externalDataThreshold <= 0 || raw.length >= externalDataThreshold) {
                long offset = externalDataOffset;
                externalDataBuffer.write(raw, 0, raw.length);
                externalDataOffset += raw.length;
                externalizedCount++;
                initializerBytes.put(name, ONNXProtoEncoder.encodeExternalTensor(
                        name, dtype, src.shape(), externalDataFileName, offset, raw.length));
                initializerNames.put(name, Boolean.TRUE);
                if (retain) {
                    retainedSourceTensors.put(name, t);
                }
                return;
            }
        }
        initializerBytes.put(name,
                ONNXProtoEncoder.encodeTensor(name, dtype, src.shape(), raw));
        initializerNames.put(name, Boolean.TRUE);
        if (retain) {
            retainedSourceTensors.put(name, t);
        }
    }

    /**
     * 把张量转成目标 ONNX dtype（逐张量，峰值只有一个张量的副本）。
     *
     * @param t    原张量
     * @param dtype 目标 ONNX elem_type
     * @return 转换后的张量（调用方负责释放）
     */
    private static Tensor castTo(Tensor t, int dtype) {
        org.bytedeco.pytorch.global.torch.ScalarType st;
        // 注意：ONNX 的 elem_type 常量不是编译期常量（来自动态类），
        // 所以只能用 if/else，不能写在 switch 的 case label 里。
        if (dtype == org.bytedeco.onnx.TensorProto.FLOAT) {
            st = org.bytedeco.pytorch.global.torch.kFloat();
        } else if (dtype == org.bytedeco.onnx.TensorProto.FLOAT16) {
            st = org.bytedeco.pytorch.global.torch.kHalf();
        } else if (dtype == org.bytedeco.onnx.TensorProto.DOUBLE) {
            st = org.bytedeco.pytorch.global.torch.kDouble();
        } else if (dtype == org.bytedeco.onnx.TensorProto.BFLOAT16) {
            st = org.bytedeco.pytorch.global.torch.kBFloat16();
        } else if (dtype == org.bytedeco.onnx.TensorProto.FLOAT8E4M3FN) {
            st = org.bytedeco.pytorch.global.torch.kFloat8_e4m3fn();
        } else if (dtype == org.bytedeco.onnx.TensorProto.FLOAT8E4M3FNUZ) {
            st = org.bytedeco.pytorch.global.torch.kFloat8_e4m3fnuz();
        } else if (dtype == org.bytedeco.onnx.TensorProto.FLOAT8E5M2) {
            st = org.bytedeco.pytorch.global.torch.kFloat8_e5m2();
        } else if (dtype == org.bytedeco.onnx.TensorProto.FLOAT8E5M2FNUZ) {
            st = org.bytedeco.pytorch.global.torch.kFloat8_e5m2fnuz();
        } else {
            return t;
        }
        return t.to(st);
    }

    /**
     * 设置目标 dtype（ONNX elem_type）；{@code -1} 表示不转换。
     *
     * <p>见 {@link #targetDtype} 的说明 —— 转换是<b>逐张量</b>做的，
     * 内存峰值只有一个张量的副本，这是大模型（19.6GB / 120GB / 400GB）
     * 能导出的前提。</p>
     *
     * @param dtype 目标 ONNX elem_type
     */
    void setTargetDtype(int dtype) {
        this.targetDtype = dtype;
    }

    /** 转换过的张量个数。 */
    int convertedCount() {
        return convertedCount;
    }

    /**
     * 开启外部数据模式。
     *
     * <p>开启后，所有初始化器（超过阈值的）会被写到外部数据文件，
     * 图本体里只留指针。对齐 Python 的
     * {@code torch.onnx.export(..., external_data=True)}。</p>
     *
     * @param fileName  外部数据文件名（相对模型文件）
     * @param threshold 外置阈值（字节）；<= 0 表示全部外置
     */
    void enableExternalData(String fileName, long threshold) {
        this.externalDataFileName = fileName;
        this.externalDataThreshold = threshold;
        this.externalDataBuffer = new java.io.ByteArrayOutputStream();
    }

    /**
     * ★ 开启流式外部数据模式（大模型专用）★
     *
     * <p>与 {@link #enableExternalData} 的区别：权重<b>直接写进磁盘文件</b>，
     * 而不是在堆上攒一个 {@code ByteArrayOutputStream}。</p>
     *
     * <p>为什么必须这样：大模型权重有好几个 GB，走内存缓冲时同一份权重
     * 会在堆上出现 3 份（原始 {@code byte[]} + BAOS 内部缓冲 +
     * {@code toByteArray()} 的结果），1GB 权重 → 3GB 堆占用，
     * 在 16GB 机器上直接 OOM。流式通路只保留一个 8MB 分块缓冲。</p>
     *
     * @param fileName  外部数据文件名（相对模型文件）
     * @param threshold 外置阈值（字节）；<= 0 表示全部外置
     * @param dir       外部数据文件的存放目录
     * @throws java.io.IOException 打不开输出流
     */
    void enableStreamingExternalData(String fileName, long threshold,
                                     java.io.File dir) throws java.io.IOException {        this.externalDataFileName = fileName;
        this.externalDataThreshold = threshold;
        if (dir != null) {
            dir.mkdirs();
        }
        this.externalDataFile = new java.io.File(dir, fileName);
        this.externalDataStream = new java.io.BufferedOutputStream(
                new java.io.FileOutputStream(this.externalDataFile), 8 * 1024 * 1024);
        // 走流式通路后不再需要内存缓冲。
        this.externalDataBuffer = null;
    }

    /** 外部数据字节；没开外部数据时为 {@code null}。 */
    byte[] externalDataBytes() {
        return externalDataBuffer == null ? null : externalDataBuffer.toByteArray();
    }

    /** ★ 外部数据磁盘文件（流式通路）；没走流式时为 {@code null}。 */
    java.io.File externalDataFile() {
        return externalDataFile;
    }

    /**
     * 关闭外部数据流并把字节数刷盘。
     *
     * <p>必须在读 {@link #externalDataBytes()} 之前调用（流式通路下
     * 字节不在内存里，关闭后数据才真正落盘）。</p>
     */
    void closeExternalData() throws java.io.IOException {
        if (externalDataStream != null) {
            externalDataStream.flush();
            externalDataStream.close();
            externalDataStream = null;
        }
    }

    /** 外部数据文件名；没开外部数据时为 {@code null}。 */
    String externalDataFileName() {
        return externalDataFileName;
    }

    /** 被外置的张量个数。 */
    int externalizedCount() {
        return externalizedCount;
    }

    /** ATen Tensor → ONNX elem_type。 */
    private int onnxDataType(Tensor t) {
        try {
            org.bytedeco.pytorch.global.torch.ScalarType st = t.scalar_type();
            String n = st.toString();
            switch (n) {
                case "Float":  return org.bytedeco.onnx.TensorProto.FLOAT;
                case "Double": return org.bytedeco.onnx.TensorProto.DOUBLE;
                case "Half":   return org.bytedeco.onnx.TensorProto.FLOAT16;
                case "Long":   return org.bytedeco.onnx.TensorProto.INT64;
                case "Int":    return org.bytedeco.onnx.TensorProto.INT32;
                case "Short":  return org.bytedeco.onnx.TensorProto.INT16;
                case "Char":   return org.bytedeco.onnx.TensorProto.INT8;
                case "Byte":   return org.bytedeco.onnx.TensorProto.UINT8;
                case "Bool":   return org.bytedeco.onnx.TensorProto.BOOL;
                case "BFloat16": return org.bytedeco.onnx.TensorProto.BFLOAT16;
                // ---- FP8（ONNX opset 19+ 起支持）----
                case "Float8_e4m3fn":   return org.bytedeco.onnx.TensorProto.FLOAT8E4M3FN;
                case "Float8_e4m3fnuz": return org.bytedeco.onnx.TensorProto.FLOAT8E4M3FNUZ;
                case "Float8_e5m2":     return org.bytedeco.onnx.TensorProto.FLOAT8E5M2;
                case "Float8_e5m2fnuz": return org.bytedeco.onnx.TensorProto.FLOAT8E5M2FNUZ;
                default: return org.bytedeco.onnx.TensorProto.FLOAT;
            }
        } catch (Throwable e) {
            return org.bytedeco.onnx.TensorProto.FLOAT;
        }
    }

    /** 写一个 ONNX 属性（按值的 Java 类型分发）。 */
    private byte[] encodeAttribute(String name, Object value) {
        if (value instanceof Long) {
            return ONNXProtoEncoder.encodeIntAttribute(name, (Long) value);
        } else if (value instanceof Integer) {
            return ONNXProtoEncoder.encodeIntAttribute(name, (Integer) value);
        } else if (value instanceof Double) {
            return ONNXProtoEncoder.encodeFloatAttribute(name, ((Double) value).floatValue());
        } else if (value instanceof Float) {
            return ONNXProtoEncoder.encodeFloatAttribute(name, (Float) value);
        } else if (value instanceof Boolean) {
            return ONNXProtoEncoder.encodeIntAttribute(name, ((Boolean) value) ? 1 : 0);
        } else if (value instanceof long[]) {
            return ONNXProtoEncoder.encodeIntsAttribute(name, (long[]) value);
        } else if (value instanceof int[]) {
            long[] l = new long[((int[]) value).length];
            for (int i = 0; i < l.length; i++) {
                l[i] = ((int[]) value)[i];
            }
            return ONNXProtoEncoder.encodeIntsAttribute(name, l);
        } else if (value instanceof double[]) {
            float[] f = new float[((double[]) value).length];
            for (int i = 0; i < f.length; i++) {
                f[i] = (float) ((double[]) value)[i];
            }
            return ONNXProtoEncoder.encodeFloatsAttribute(name, f);
        } else if (value instanceof float[]) {
            return ONNXProtoEncoder.encodeFloatsAttribute(name, (float[]) value);
        } else if (value instanceof String) {
            return ONNXProtoEncoder.encodeStringAttribute(name, (String) value);
        }
        return null;
    }

    // ------------------------------------------------------------------
    // 常量读取
    // ------------------------------------------------------------------

    /**
     * 尝试把一个 Value 读成常量 Tensor。
     *
     * <p><b>实现要点</b>：用 {@code hasAttributeS("value")} 判断有没有
     * 常量属性，再用 {@code n.t(sym)} 取出来。</p>
     *
     * <p><b>不能用 {@code attributeNamesS()}</b>：它返回 {@code BytePointerVector}
     * （按值返回的 {@code std::vector<std::string>}），JavaCPP 的绑定在
     * Java 侧调用 {@code size()} 会挂死。同样不能用 {@code n.get(sym)}。</p>
     */
    private Tensor tryReadConstant(Value v) {
        try {
            JitNode n = v.node();
            if (n == null || n.isNull()) {
                return null;
            }
            if (!n.hasAttributeS("value")) {
                return null;
            }
            org.bytedeco.pytorch.c10.Symbol sym =
                    org.bytedeco.pytorch.c10.Symbol.attr("value");
            Tensor t = n.t(sym);
            if (t != null && t.defined()) {
                return t;
            }
            return null;
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * 读 prim::Param 节点持有的参数张量。
     *
     * <p>{@code prim::Param} 的属性名是 {@code "t"}（TensorAttr）。</p>
     */
    private Tensor tryReadParam(JitNode n) {
        try {
            if (!n.hasAttributeS("t")) {
                return null;
            }
            org.bytedeco.pytorch.c10.Symbol sym =
                    org.bytedeco.pytorch.c10.Symbol.attr("t");
            Tensor t = n.t(sym);
            if (t != null && t.defined()) {
                return t;
            }
            return null;
        } catch (Throwable e) {
            return null;
        }
    }

    /** 常量张量 → 浮点标量。 */
    private Double scalarOf(Tensor t) {
        try {
            if (t.numel() != 1) {
                return null;
            }
            return Double.valueOf(t.item().toDouble());
        } catch (Throwable e) {
            return null;
        }
    }

    /** 常量张量 → 整型标量。 */
    private Long intScalarOf(Tensor t) {
        try {
            if (t.numel() != 1) {
                return null;
            }
            return Long.valueOf(t.item().toLong());
        } catch (Throwable e) {
            return null;
        }
    }

    /** 常量张量 → int 列表。 */
    private long[] intListOf(Tensor t) {
        try {
            long n = t.numel();
            long[] out = new long[(int) n];
            for (int i = 0; i < n; i++) {
                Tensor s = t.select(0, i);
                out[i] = s.item().toLong();
            }
            return out;
        } catch (Throwable e) {
            return null;
        }
    }

    /** 常量张量 → bool。 */
    private Boolean boolOf(Tensor t) {
        try {
            if (t.numel() != 1) {
                return null;
            }
            return Boolean.valueOf(t.item().toInt() != 0);
        } catch (Throwable e) {
            return null;
        }
    }

    // ------------------------------------------------------------------
    // 工具
    // ------------------------------------------------------------------

    /** 造一个全局唯一的 ONNX 名字。 */
    String uniqueName(String base) {
        String name = base;
        int i = 1;
        while (initializerNames.containsKey(name) || valueNames.containsValue(name)) {
            name = base + "_" + (i++);
        }
        return name;
    }

    /** 取当前的临时计数器（RNN 展开时要预先生成输出名）。 */
    int getTempCounter() {
        return tempCounter;
    }

    /**
     * 发一个<b>多输出</b>的 ONNX 节点（RNN 的 Y / Y_h）。
     *
     * @param onnxOp 算子名
     * @param node   ATen 节点
     * @param ins    输入名列表
     * @param attrs  属性列表
     * @param out0   第 0 个输出的名字
     * @param out1   第 1 个输出的名字
     */
    void emitMultiOutput(String onnxOp, JitNode node, List<String> ins,
                         List<byte[]> attrs, String out0, String out1) {
        try {
            addNode(ONNXProtoEncoder.encodeNode(onnxOp,
                    onnxOp + "_" + (tempCounter++), null, ins,
                    ONNXProtoEncoder.listOf(out0, out1), attrs), ins);
        } catch (Throwable e) {
            warnings.add("生成多输出节点 " + onnxOp + " 失败: " + e);
        }
    }

    /**
     * 把某个张量名绑定到 ATen 节点的第 idx 个输出上。
     *
     * <p>用于「展开成多个 ONNX 节点」的场景（RNNE 的 Y 需要先转置，
     * 转置完再挂回 ATen 节点的输出名）。</p>
     *
     * @param node ATen 节点
     * @param idx  输出下标
     * @param name ONNX 张量名
     */
    void bindNodeOutput(JitNode node, int idx, String name) {
        try {
            ValueArrayRef outs = node.outputs();
            if (idx >= outs.size()) {
                return;
            }
            valueNames.put(valueKey(outs.get(idx)), name);
        } catch (Throwable e) {
            warnings.add("绑定节点输出失败: " + e);
        }
    }

    /**
     * 构造 ONNX RNN 的 {@code sequence_lens} 输入。
     *
     * <p>ONNX-14 起 {@code sequence_lens} 是<b>必填</b>的，而且：</p>
     * <ul>
     *   <li>类型必须是 <b>int32</b>（用 int64 ORT 直接拒收整张图：
     *       {@code Type 'tensor(int64)' of input parameter (243) of
     *       operator (GRU) is invalid}）；</li>
     *   <li>不能是空张量（ORT 推理时校验长度 == batch_size）；</li>
     *   <li>值必须等于每个样本的真实序列长度。</li>
     * </ul>
     *
     * <p>ATen 的 gru 不支持变长序列（所有样本都是满长），
     * 所以每个样本的 sequence_lens 都等于 X 的 seq 维长度。</p>
     *
     * <p>构造过程（X 是 ONNX 布局 {@code [seq, batch, input]}）：</p>
     * <pre>
     *   Shape(X)             -&gt; int64[3]
     *   Gather(Shape(X), 0)  -&gt; 标量 seq   (int64)
     *   Unsqueeze(seq, [0])  -&gt; [1]
     *   Cast([1], int32)     -&gt; [1]  (int32)
     *   Gather(Shape(X), 1)  -&gt; 标量 batch (int64)
     *   Unsqueeze(batch,[0]) -&gt; [1]  (int64)
     *   Expand([1] int32, [1] int64) -&gt; [batch] int32
     * </pre>
     *
     * @param xName ONNX 布局的 X 名字
     * @return sequence_lens 的 ONNX 名字；失败返回 {@code null}
     */
    String buildSequenceLens(String xName) {
        try {
            // Shape(X) -> int64[3]
            String shape = emitTemp("Shape",
                    java.util.Collections.singletonList(xName), new ArrayList<byte[]>());
            if (shape == null) {
                return null;
            }
            // Gather(Shape(X), 0) -> 标量 seq
            String seq = emitTemp("Gather",
                    java.util.Arrays.asList(shape, makeInt64Scalar(0)),
                    java.util.Collections.singletonList(
                            ONNXProtoEncoder.encodeIntAttribute("axis", 0)));
            if (seq == null) {
                return null;
            }
            // Unsqueeze(seq, [0]) -> [1]
            String seq1 = emitTemp("Unsqueeze",
                    java.util.Arrays.asList(seq, makeInt64Tensor(new long[]{0})),
                    new ArrayList<byte[]>());
            if (seq1 == null) {
                return null;
            }
            // Cast([1], int32) -> [1] int32
            // ★ ONNX GRU-14 的 sequence_lens 类型约束是 tensor(int32)，
            //   用 int64 ORT 直接拒收整张图。
            String seqInt32 = emitTemp("Cast",
                    java.util.Collections.singletonList(seq1),
                    java.util.Collections.singletonList(
                            ONNXProtoEncoder.encodeIntAttribute("to",
                                    org.bytedeco.onnx.TensorProto.INT32)));
            if (seqInt32 == null) {
                return null;
            }
            // Gather(Shape(X), 1) -> 标量 batch
            String batch = emitTemp("Gather",
                    java.util.Arrays.asList(shape, makeInt64Scalar(1)),
                    java.util.Collections.singletonList(
                            ONNXProtoEncoder.encodeIntAttribute("axis", 0)));
            if (batch == null) {
                return null;
            }
            // Unsqueeze(batch, [0]) -> [1] int64
            String batch1 = emitTemp("Unsqueeze",
                    java.util.Arrays.asList(batch, makeInt64Tensor(new long[]{0})),
                    new ArrayList<byte[]>());
            if (batch1 == null) {
                return null;
            }
            // Expand([1] int32, [1] int64) -> [batch] int32
            return emitTemp("Expand",
                    java.util.Arrays.asList(seqInt32, batch1), new ArrayList<byte[]>());
        } catch (Throwable e) {
            warnings.add("构造 sequence_lens 失败: " + e);
            return null;
        }
    }

    /**
     * ATen Value → 稳定的字符串键。
     *
     * <p>用 {@code Value.unique()}（图内唯一 id）而不是
     * {@code debugName()}：后者返回 {@code std::string} 副本，
     * 每次调用都要在 JavaCPP 侧分配 + 释放，长图上会把堆打爆。</p>
     */
    private String valueKey(Value v) {
        try {
            return "v" + v.unique();
        } catch (Throwable e) {
            return "v?";
        }
    }

    /**
     * 取「生产某个 Value 的那个节点」输出的具体形状。
     *
     * <p><b>为什么需要</b>：TorchScript 里一个 Value 的类型分两种 ——
     * 「有尺寸」和「只有 dtype」。图输出的 Value 常属于后者
     * （例如 {@code aten::linear} 的输出类型是只带 elem_type 的
     * {@code TensorType}），此时 {@code concrete_sizes()} 取不到东西，
     * ONNX 的 checker 就会报
     * {@code Field 'shape' of 'type' is required but missing}。</p>
     *
     * <p>解法：找到生产它的节点，看那个节点<b>自己的输出</b>的形状 ——
     * 节点输出的类型是带尺寸的（tracer 记录过）。</p>
     *
     * @param v 目标 Value
     * @return 具体形状；取不到时返回 {@code null}
     */
    private long[] shapeOfProducingNode(Value v) {
        try {
            if (v == null || v.isNull()) {
                return null;
            }
            JitNode n = v.node();
            if (n == null || n.isNull()) {
                return null;
            }
            ValueArrayRef outs = n.outputs();
            for (int i = 0; i < outs.size(); i++) {
                Value ov = outs.get(i);
                if (ov == null || ov.isNull()) {
                    continue;
                }
                // 同一个 Value（unique 相同）就是目标
                if (valueKey(ov).equals(valueKey(v))) {
                    long[] s = concreteSizesOf(ov);
                    if (s != null && s.length > 0) {
                        return s;
                    }
                }
            }
            // 拿不到精确匹配时，退而取该节点的第一个输出（多半就是它）
            if (outs.size() > 0) {
                long[] s = concreteSizesOf(outs.get(0));
                if (s != null && s.length > 0) {
                    return s;
                }
            }
        } catch (Throwable ignored) {
            // 取不到形状不影响导出
        }
        return null;
    }

    /**
     * prim 节点的种类名（少分配的取法）。
     *
     * <p>prim 常见种类就 Constant / ListUnpack / TupleUnpack / ListConstruct，
     * 用 {@code hasAttributeS("value")} 判断 Constant，其余按输入输出个数区分，
     * 避免每个节点都取一次 std::string 副本。</p>
     */
    private String primKindOf(JitNode node) {
        try {
            if (node.hasAttributeS("value")) {
                return "prim::Constant";
            }
            long nOut = node.outputs().size();
            long nIn = node.inputs().size();
            if (nOut > 1 && nIn == 1) {
                return "prim::ListUnpack";
            }
            if (nOut == 1 && nIn > 1) {
                return "prim::ListConstruct";
            }
            return "prim::TupleUnpack";
        } catch (Throwable e) {
            return "";
        }
    }

    /** ATen 算子名（去掉命名空间前缀）。 */
    private String atenNameOf(org.bytedeco.pytorch.c10.Symbol k) {
        try {
            String s = k.toUnqualString().getString();
            return s.startsWith("aten::") ? s.substring(6) : s;
        } catch (Throwable e) {
            return "";
        }
    }

    /**
     * 解析图输出对应的 ONNX 名字。
     *
     * @return 图输出的 ONNX 名字（可能为空）
     */
    List<String> resolveGraphOutputs() {
        List<String> names = new ArrayList<>();
        for (String n : graphOutputNames) {
            names.add(n);
        }
        return names;
    }

    /** 编码好的图（供导出器组装 ModelProto）。 */
    byte[] encodeGraph(String name) {
        // ---- 剪掉没被任何节点引用的初始化器 ----
        //
        // 死 initializer 不会让 ONNX 失效，但会让模型白白变大，
        // 也会触发 ORT 的 "appears in graph inputs" 警告
        // （因为它们被登记成图输入了）。
        Set<String> used = new LinkedHashSet<>();
        for (List<String> refs : nodeInputRefs) {
            used.addAll(refs);
        }
        List<byte[]> kept = new ArrayList<>();
        for (Map.Entry<String, byte[]> e : initializerBytes.entrySet()) {
            if (used.contains(e.getKey())) {
                kept.add(e.getValue());
            } else if (options.verbose) {
                System.out.println("[Java ONNX 导出] 剪掉未引用的初始化器: " + e.getKey());
            }
        }

        long total = 0;
        for (byte[] n : nodes) {
            total += n.length;
        }
        for (byte[] t : kept) {
            total += t.length;
        }
        if (options.verbose) {
            System.out.println("[Java ONNX 导出] 节点 " + nodes.size()
                    + " 个 / 初始化器 " + kept.size()
                    + " 个 / 编码后 " + total + " 字节");
        }
        // value_info：中间张量的形状声明 —— ONNX Runtime 的形状推断靠它
        //
        // 用 -Dontnx.valueinfo=false 可以临时关掉（调试形状推断冲突时用）。
        boolean withValueInfo = !"false".equals(System.getProperty("ontnx.valueinfo"));
        return ONNXProtoEncoder.encodeGraph(name, nodes, kept, inputs, outputs,
                withValueInfo ? buildValueInfos(symbolicDimsOfAll()) : null);
    }

    /**
     * 把 {@code dynamicShapes} 的符号维度摊平成「张量名 → (维度下标 → 符号名)」。
     *
     * <p>除了用户显式声明的输入 / 输出，同一个符号维（例如 {@code batch}）
     * 在<b>所有</b>张量上都要保持一致 —— 否则中间张量的 batch 维是具体值、
     * 图输入是符号名，ONNX Runtime 的形状推断会认为两者冲突。</p>
     *
     * @return 张量名 → (维度下标 → 符号名)
     */
    Map<String, Map<Integer, String>> symbolicDimsOfAll() {
        DynamicShapes ds = options.dynamicShapes;
        if (ds == null || ds.isEmpty()) {
            return null;
        }
        // 收集所有出现过的 (维度下标 → 符号名)
        Map<Integer, String> byIndex = new java.util.TreeMap<>();
        for (String name : ds.inputNames()) {
            for (Map.Entry<Integer, Dim> e : ds.forInput(name).entrySet()) {
                byIndex.put(e.getKey(), e.getValue().getName());
            }
        }
        if (byIndex.isEmpty()) {
            return null;
        }
        // 摊到每个已知张量上
        Map<String, Map<Integer, String>> out = new LinkedHashMap<>();
        for (String name : valueShapes.keySet()) {
            Map<Integer, String> m = new java.util.TreeMap<>(byIndex);
            out.put(name, m);
        }
        for (String name : ds.inputNames()) {
            out.putIfAbsent(name, new java.util.TreeMap<>(byIndex));
        }
        return out;
    }

    /** 已生成的节点数。 */
    int getNodeCount() {
        return nodes.size();
    }

    /** 已生成的初始化器数。 */
    int getInitializerCount() {
        return initializerBytes.size();
    }
}
