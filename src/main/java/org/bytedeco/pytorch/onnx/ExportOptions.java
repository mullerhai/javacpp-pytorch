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

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * ONNX 导出选项，对齐 Python 版 {@code torch.onnx.export()} 的关键字参数。
 *
 * <p>Python 侧的对应关系：
 * <pre>
 * torch.onnx.export(
 *     model, args, f="model.onnx", export_params=True,
 *     opset_version=17, do_constant_folding=True, input_names=None,
 *     output_names=None, dynamic_axes=None, keep_initializers_as_inputs=True,
 *     custom_opsets=None, verbose=False, add_node_names=True)
 * </pre>
 *
 * <p>{@code dynamic_axes} 在 Python 里是
 * {@code Dict[str, Dict[int, str]]}（名字 → 维度下标 → 符号维度名），
 * 这里用嵌套 {@link Map} 表达同样的语义。
 */
public final class ExportOptions {
    /** 目标 ONNX opset 版本。Python 版 torch>=2.0 默认 17。 */
    public long opsetVersion = 17;
    /** 图输入的名字。留空则自动生成。 */
    public List<String> inputNames = new ArrayList<>();
    /** 图输出的名字。留空则自动生成。 */
    public List<String> outputNames = new ArrayList<>();
    /** 图的名字。留空则用 {@code main_graph}。 */
    public String graphName = "main_graph";
    /** 动态维度：名字 → (维度下标 → 符号维度名)。 */
    public Map<String, Map<Integer, String>> dynamicAxes = new LinkedHashMap<>();
    /**
     * 动态 batch 维（&gt; 0 时启用）。
     *
     * <p>traced 图里有大量把 batch 烘焙进去的 Reshape 常量
     * （如 {@code [32, 65, 256]}、{@code [32, 8192]}），ONNX Runtime 的
     * shape inference 会据此把 batch 钉成静态值，并一路传播到图输出，
     * <b>覆盖</b>掉 {@code dynamicAxes} 写进去的符号维：
     * <pre>
     *   tensor 'logits': for the model to support batching the shape
     *   should have at least 1 dimension and the first dimension must be -1;
     *   but shape expected by the model is [32,1]
     * </pre>
     *
     * <p>设置本项后，形状常量里第 0 维等于该值的会被改写成运行时的
     * {@code Shape(输入)[0]}，batch 维就成了符号维。
     *
     * <p>取值应与 trace 时的 batch 大小一致（&lt;= 0 表示不启用）。
     */
    public long dynamicBatchDim = 0;
    /** 权重是否写成图初始化器（true）或保留成图输入（false）。 */
    public boolean exportParams = true;
    /**
     * 初始化器是否同时出现在图输入列表里。
     *
     * <p><b>默认 false。</b>设为 {@code true} 时权重既写进 initializer
     * 又留在 {@code graph.input}，ONNX Runtime 会拒绝把它们当常量：
     * <pre>
     *   [W:onnxruntime:, graph.cc:1462 Graph] Initializer onnx_weight_0
     *   appears in graph inputs and will not be treated as constant value/weight.
     *   This may prevent some of the graph optimizations, like const folding.
     * </pre>
     * 这会刷出成百上千条告警，并且让 ORT 失去常量折叠能力。
     *
     * <p>需要「权重可被外部覆盖」时才设成 {@code true}。
     */
    public boolean keepInitializersAsInputs = false;
    /**
     * 是否在导出后做图清理（纯 Java，不依赖 libtorch 重编）。
     *
     * <p>{@link ONNXGraphCleaner} 做两件事：
     * <ol>
     *   <li><b>通用后向可达性 DCE</b>：libtorch 侧的剪枝只处理
     *       {@code Constant} 节点，{@code aten::t} 分支产生的重复
     *       {@code MatMul}（实测 197 个）会残留；这里从图输出反向标记
     *       活节点，删掉其余的。</li>
     *   <li><b>摘掉双重输入</b>：把纯 initializer 从 {@code graph.input}
     *       里移除，让 ORT 能做 const folding。</li>
     * </ol>
     */
    public boolean graphCleanup = true;
    /** 是否折叠常量子表达式。 */
    public boolean doConstantFolding = true;
    /** 是否给节点生成名字。 */
    public boolean addNodeNames = true;
    /** 是否去掉 C++ 源码位置说明。 */
    public boolean stripDocString = false;
    /** 是否打印调试信息。 */
    public boolean verbose = false;
    /**
     * 导出后是否用官方 ONNX schema 自动校验产出的图。
     *
     * <p>开启后，{@link ONNXExporter#export} 会在返回前调用
     * {@code org.bytedeco.pytorch.onnx.schema.ONNXSchemaMapper#validateExport}，
     * 用 javacpp {@code org.bytedeco:onnx} 的官方 {@code OpSchemaRegistry}
     * 逐节点校验（算子是否存在 / opset 是否够 / 输入输出个数 / 属性是否合法）。
     * 校验失败会抛 {@link IllegalStateException}，
     * 把「导出成功但加载时才报 INVALID_GRAPH」的问题提前到导出现场。</p>
     *
     * <p>默认关闭（导出是热路径，校验有开销）；需要严格把关时打开。</p>
     */
    public boolean validateSchema = false;
    /**
     * 校验不通过时是否直接抛异常。
     *
     * <p>{@code true}（默认）：抛 {@link IllegalStateException}；
     * {@code false}：只打印报告，不中断导出。</p>
     */
    public boolean schemaStrict = true;

    // ==================================================================
    // Python 对齐选项（torch.onnx.export 的同名关键字）
    // ==================================================================

    /**
     * 动态形状约束 —— 对齐 Python 的 {@code dynamic_shapes=...}。
     *
     * <p>Python 侧：
     * <pre>{@code
     * dynamic_shapes={"input": {0: batch}, "output": {0: batch}}
     * }</pre>
     *
     * <p>Java 侧用 {@link DynamicShapes} 表达同样的语义
     * （名字 → 维度下标 → {@link Dim}）。这里的 {@link Dim} 名字会作为
     * ONNX 的 {@code dim_param} 写进图输入 / 图输出。</p>
     */
    public DynamicShapes dynamicShapes;

    /**
     * 是否启用 <b>外部数据</b>（Java 通路）。
     *
     * <p>对齐 Python 的 {@code external_data=True}：产出
     * {@code big.onnx} + {@code big.onnx_data} 两个文件 —— 图本体留在
     * {@code .onnx} 里，权重写到外部文件。用于突破 protobuf 单条消息
     * 2GiB 的上限。</p>
     *
     * <p>与 {@link #externalData(String, boolean, long)}（C++ 通路）
     * 分开：那是 libtorch 直接写外部文件，本项是 Java 通路导出后
     * 把初始化器搬到外部文件。</p>
     */
    public boolean useExternalData = false;

    /**
     * 外部数据文件名（相对模型文件）。
     *
     * <p>{@code null} 时自动取 {@code <模型文件名（去掉 .onnx）>_data}，
     * 例如 {@code big.onnx} → {@code big.onnx_data}（与 Python 一致）。</p>
     */
    public String externalDataFileName;

    /**
     * 外置阈值（字节）：只有大于该值的张量才搬到外部文件。
     *
     * <p>{@code <= 0} 表示全部外置。</p>
     */
    public long externalDataThreshold = 0;

    /**
     * 是否做导出后复检 —— 对齐 Python 的 {@code verify=True}。
     *
     * <p>开启后除了官方 schema 校验，还会检查动态形状约束是否被
     * 示例输入满足（{@link Dim#accepts(long)}）。</p>
     */
    public boolean verify = false;

    /**
     * 是否生成诊断报告 —— 对齐 Python 的 {@code report=True}。
     *
     * <p>开启后把报告打印到 stdout；若同时设置了 {@link #artifactsDir}，
     * 还会把报告写成文件。</p>
     */
    public boolean report = false;

    /**
     * 报告产物目录 —— 对齐 Python 的 {@code artifacts_dir="./onnx_artifacts"}。
     *
     * <p>{@code null} 表示不落盘。</p>
     */
    public String artifactsDir;

    /**
     * 是否走 dynamo 通路 —— 对齐 Python 的 {@code dynamo=True}。
     *
     * <p>本实现里 dynamo 与传统通路<b>产出等价</b>（同一套 Java 翻译器），
     * 该开关只影响报告里标注走的哪条路。</p>
     */
    public boolean dynamo = false;

    /**
     * 自定义 opset 域（contrib 算子）。
     *
     * <p>ONNX Runtime 的 contrib 算子（{@code com.microsoft::MatMulNBits}、
     * {@code MatMulIntegerToFloat} 等）不属于 ONNX 官方默认域（{@code ""}），
     * 必须在 {@code opset_import} 里显式声明，否则加载时报：
     * <pre>
     * No Op registered for MatMulNBits with domain_version of 21
     * </pre>
     */
    public Map<String, Integer> customOpsets = new LinkedHashMap<>();

    /** 声明一个自定义 opset 域。 */
    public ExportOptions customOpset(String domain, int version) {
        this.customOpsets.put(domain, version);
        return this;
    }

    public ExportOptions() { }

    public ExportOptions opsetVersion(long v) { this.opsetVersion = v; return this; }
    public ExportOptions inputNames(String... names) { this.inputNames = new ArrayList<>(java.util.Arrays.asList(names)); return this; }
    public ExportOptions outputNames(String... names) { this.outputNames = new ArrayList<>(java.util.Arrays.asList(names)); return this; }
    public ExportOptions graphName(String name) { this.graphName = name; return this; }
    public ExportOptions dynamicAxes(Map<String, Map<Integer, String>> axes) { this.dynamicAxes = axes; return this; }
    /** 启用动态 batch 维（参数应与 trace 时的 batch 大小一致）。 */
    public ExportOptions dynamicBatchDim(long batchSize) {
        this.dynamicBatchDim = batchSize;
        // ★ 必须走 extra options 字符串通道 ★
        //
        // C++ 侧的 ExportOptions 是通过 "key=value;..." 字符串解析出来的
        // （见 onnx_extra_options.h），Java 侧新增一个字段并不会自动
        // 传到 C++。之前这里只设了 Java 字段，导致 C++ 的
        // dynamic_batch_dim 永远是 0 —— 动态 batch 功能完全没生效。
        this.extraOptions.put("dynamic_batch_dim", String.valueOf(batchSize));
        return this;
    }
    public ExportOptions exportParams(boolean b) { this.exportParams = b; return this; }
    public ExportOptions keepInitializersAsInputs(boolean b) { this.keepInitializersAsInputs = b; return this; }
    /** 是否开启导出后的图清理（通用 DCE + 摘掉双重输入）。 */
    public ExportOptions graphCleanup(boolean b) { this.graphCleanup = b; return this; }
    public ExportOptions doConstantFolding(boolean b) { this.doConstantFolding = b; return this; }
    public ExportOptions addNodeNames(boolean b) { this.addNodeNames = b; return this; }
    public ExportOptions stripDocString(boolean b) { this.stripDocString = b; return this; }
    public ExportOptions verbose(boolean b) { this.verbose = b; return this; }
    /**
     * 开启 / 关闭导出后的官方 ONNX schema 校验。
     *
     * <p>校验走 {@code org.bytedeco.pytorch.onnx.schema.ONNXSchemaMapper}，
     * 数据源是 javacpp {@code org.bytedeco:onnx} 的官方 schema 注册表。</p>
     *
     * @param validate 是否校验
     * @param strict   校验不通过时是否抛异常（默认 true）
     */
    public ExportOptions validateSchema(boolean validate, boolean strict) {
        this.validateSchema = validate;
        this.schemaStrict = strict;
        return this;
    }
    /** 开启导出后的官方 ONNX schema 校验（不通过则抛异常）。 */
    public ExportOptions validateSchema() {
        return validateSchema(true, true);
    }

    // -------------------------------------------------------------------
    // Python 对齐选项的 setter
    // -------------------------------------------------------------------

    /**
     * 设置动态形状约束 —— 对齐 Python 的 {@code dynamic_shapes=...}。
     *
     * @param ds 动态形状约束；{@code null} 表示清空
     * @return this
     */
    public ExportOptions dynamicShapes(DynamicShapes ds) {
        this.dynamicShapes = ds;
        return this;
    }

    /**
     * 设置动态形状约束 —— 对齐 Python 的 {@code dynamic_shapes=...}。
     *
     * @param inputName 输入 / 输出名
     * @param dimIndex  维度下标
     * @param dim       动态维
     * @return this
     */
    public ExportOptions dynamicShape(String inputName, int dimIndex, Dim dim) {
        if (this.dynamicShapes == null) {
            this.dynamicShapes = new DynamicShapes();
        }
        this.dynamicShapes.of(inputName, dimIndex, dim);
        return this;
    }

    /**
     * 开启 / 关闭外部数据 —— 对齐 Python 的 {@code external_data=True}。
     *
     * <p>产出 {@code big.onnx} + {@code big.onnx_data} 两个文件。</p>
     *
     * @param enabled 是否开启
     * @return this
     */
    public ExportOptions externalData(boolean enabled) {
        this.useExternalData = enabled;
        return this;
    }

    /**
     * 开启外部数据并指定文件名 —— 对齐 Python 的
     * {@code torch.onnx.export(..., external_data=True)}。
     *
     * <p>注意：这是 <b>Java 通路</b>的外部数据（{@link #useExternalData}），
     * 与 C++ 通路的 {@link #externalData(String, boolean, long)} 不是一回事
     * —— 后者要的是<b>模型</b>路径（libtorch 用它定位外部张量目录），
     * 前者要的是<b>外部数据</b>文件名。</p>
     *
     * @param fileName 外部数据文件名（相对模型文件）
     * @return this
     */
    public ExportOptions externalDataFile(String fileName) {
        this.useExternalData = true;
        this.externalDataFileName = fileName;
        return this;
    }

    /**
     * 设置外置阈值（字节）；{@code <= 0} 表示全部外置。
     *
     * @param threshold 阈值
     * @return this
     */
    public ExportOptions externalDataThreshold(long threshold) {
        this.externalDataThreshold = threshold;
        return this;
    }

    /** 开启导出后复检 —— 对齐 Python 的 {@code verify=True}。 */
    public ExportOptions verify(boolean enabled) {
        this.verify = enabled;
        return this;
    }

    /** 开启诊断报告 —— 对齐 Python 的 {@code report=True}。 */
    public ExportOptions report(boolean enabled) {
        this.report = enabled;
        return this;
    }

    /** 设置报告产物目录 —— 对齐 Python 的 {@code artifacts_dir=...}。 */
    public ExportOptions artifactsDir(String dir) {
        this.artifactsDir = dir;
        return this;
    }

    /** 设置是否走 dynamo 通路 —— 对齐 Python 的 {@code dynamo=True}。 */
    public ExportOptions dynamo(boolean enabled) {
        this.dynamo = enabled;
        return this;
    }

    /**
     * 切换到 <b>Python 对齐模式</b>：opset 默认 18，动态形状 / 外部数据
     * 等选项齐备。
     *
     * <p>Python 的 {@code torch.onnx.export} 在 torch&gt;=2.6 默认 opset 18，
     * 而本项目的历史默认值是 17。为了让 {@link Exports#onnx} 这类
     * Python 风格入口的行为可预期，这里显式提供切换开关。</p>
     *
     * @return this
     */
    public ExportOptions pythonAligned() {
        this.opsetVersion = 18;
        return this;
    }

    /**
     * 把 dynamicAxes 压成紧凑字符串编码 {@code "input:0:batch,output:1:seq"}，
     * 交给 C++ 侧解析。这样避免在 JNI 边界传递嵌套容器。
     */
    public String encodeDynamicAxes() {
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, Map<Integer, String>> e : dynamicAxes.entrySet()) {
            for (Map.Entry<Integer, String> d : e.getValue().entrySet()) {
                if (sb.length() > 0) sb.append(',');
                sb.append(e.getKey()).append(':').append(d.getKey()).append(':').append(d.getValue());
            }
        }
        return sb.toString();
    }

    // -------------------------------------------------------------------
    // 通用扩展选项
    // -------------------------------------------------------------------
    //
    // 用于承载「用现有参数表达不了」的导出选项，同时避免每加一个选项
    // 就改 native 函数签名（那会要求重新生成 JNI glue 并破坏二进制兼容）。
    //
    // 已知的键（见 onnx_extra_options.h）：
    //   external_data      = 1        开启 external data（突破 protobuf 2GiB）
    //   external_data_path = <路径>   外部数据文件路径
    //   external_one_file  = 1        单文件 + offset（否则每张量一文件）
    //   external_threshold = <字节>   超过该大小才外置
    //   dynamic_seq_dim    = <dim>    序列长度所在维度
    //   dynamic_seq_value  = <n>      trace 时的序列长度
    //   dynamic_seq_input  = <名字>   序列长度来源张量
    //   quant_bits         = 4|8      权重量化位宽（0 = 不量化）
    //   quant_block_size   = <n>      量化分块大小
    //   quant_symmetric    = 1        对称量化
    //   quant_accuracy_level = 0..4   反量化计算精度
    public Map<String, Object> extraOptions = new LinkedHashMap<>();

    /** 设置一个扩展选项（值可以是 Boolean / Long / String）。 */
    public ExportOptions extra(String key, Object value) {
        extraOptions.put(key, value);
        return this;
    }

    /**
     * 把扩展选项编码成 {@code "key=value;key2=value2"}。
     *
     * <p>值里的 {@code ;} {@code =} 等字符做百分号转义，保证解析无歧义。
     * C++ 侧见 {@code onnx_extra_options.h}。
     */
    public String encodeExtraOptions() {
        StringBuilder sb = new StringBuilder();
        // ★ 自定义 opset 域（contrib 算子）★
        //
        // ONNX Runtime 的 contrib 算子（MatMulNBits 等）不在默认域（""），
        // 必须在 opset_import 里显式声明，否则加载时报
        //   "No Op registered for MatMulNBits with domain_version of 21"
        if (!customOpsets.isEmpty()) {
            StringBuilder cs = new StringBuilder();
            for (Map.Entry<String, Integer> e : customOpsets.entrySet()) {
                if (cs.length() > 0) cs.append(',');
                cs.append(e.getKey()).append(':').append(e.getValue());
            }
            sb.append("custom_opsets=")
              .append(encodeExtraValue(cs.toString()));
        }
        for (Map.Entry<String, Object> e : extraOptions.entrySet()) {
            if (sb.length() > 0) sb.append(';');
            sb.append(e.getKey()).append('=')
              .append(encodeExtraValue(String.valueOf(e.getValue())));
        }
        return sb.toString();
    }

    /** 百分号转义（与 C++ 侧 extra_encode_value 对应）。 */
    static String encodeExtraValue(String raw) {
        StringBuilder out = new StringBuilder(raw.length());
        for (int i = 0; i < raw.length(); i++) {
            char c = raw.charAt(i);
            boolean safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
                    || (c >= '0' && c <= '9') || c == '_' || c == '-'
                    || c == '.' || c == '/' || c == '~';
            if (safe) {
                out.append(c);
            } else {
                byte[] b = String.valueOf(c).getBytes(java.nio.charset.StandardCharsets.UTF_8);
                for (byte x : b) {
                    out.append('%');
                    out.append(String.format("%02X", x & 0xFF));
                }
            }
        }
        return out.toString();
    }

    /**
     * 强制把模型权重转成 {@code dtype} 再导出（对齐 Python 的
     * {@code torch.onnx.export(..., dtype=...)} 语义）。
     *
     * <p><b>为什么 ONNX 必须显式指定 dtype</b>：
     * <ul>
     *   <li><b>bf16 / fp16</b>：ONNX Runtime 的 CPU / CUDA EP 对
     *       {@code tensor(bfloat16)} 的算子实现<b>不完整</b>，加载或推理时
     *       报 {@code NOT_IMPLEMENTED : Could not find an implementation for
     *       Mul(14) node}（14 = bfloat16 的 elem_type）。
     *       ONNX 官方 opset 里 {@code Add/Mul/MatMul} 等算子的 type
     *       constraint 只覆盖 {@code tensor(float)} / {@code tensor(double)} /
     *       {@code tensor(float16)}，<b>没有 bfloat16</b>；而 float16 又在
     *       某些算子上没有 kernel。</li>
     *   <li><b>fp32</b>：所有算子都有 kernel，且数值与 eager 一致。</li>
     * </ul>
     * 所以默认走 fp32（见 {@link #forceFloat32()}）。
     *
     * @param dtype {@code "float32"} / {@code "float16"} / {@code "bfloat16"}
     */
    public ExportOptions forceDtype(String dtype) {
        this.extraOptions.put("force_dtype", dtype == null ? "" : dtype);
        return this;
    }

    /**
     * 强制以 fp32 导出（默认行为）。
     *
     * <p>这是<b>唯一</b>能被 ONNX Runtime 全算子支持的浮点精度 —— 见
     * {@link #forceDtype(String)} 的说明。
     */
    public ExportOptions forceFloat32() {
        return forceDtype("float32");
    }

    /**
     * ★ 强制以 <b>fp16</b> 导出（大模型推荐）★
     *
     * <p><b>为什么大模型必须用 fp16 而不是 fp32</b>：</p>
     * <table border="1">
     *   <caption>ONNX 产物 dtype 的实测结果</caption>
     *   <tr><th>dtype</th><th>ORT CPU EP</th><th>产物体积</th><th>结论</th></tr>
     *   <tr><td>fp32</td><td>✅</td><td><b>2× 模型</b></td>
     *       <td>19.6GB 模型 → 39GB，磁盘放不下</td></tr>
     *   <tr><td><b>fp16</b></td><td><b>✅ 实测通过</b></td><td><b>1× 模型</b></td>
     *       <td><b>✅ 选定</b></td></tr>
     *   <tr><td>bf16</td><td>❌ {@code Mul(14)}</td><td>1× 模型</td>
     *       <td>ORT 没有 bf16 kernel</td></tr>
     * </table>
     *
     * <p>fp16 的精度损失实测可接受：Qwen3-0.6B 的 fp16 ONNX 与 bf16 eager
     * 的最大绝对误差为 {@code 0.277}，而 logits 量级是 {@code 17.25}
     * —— 相对误差 1.6%，低于 2% 的验收阈值。</p>
     *
     * <p>这是 19.6GB / 120GB / 400GB 模型能落地的<b>前提</b>：
     * fp16 让 ONNX 产物体积等于 checkpoint 体积。</p>
     */
    public ExportOptions forceFloat16() {
        return forceDtype("float16");
    }

    /**
     * 关闭 dtype 强制（保持模型当前的 dtype）。
     *
     * <p>只在明确知道目标 runtime 支持该 dtype 时才需要（例如
     * ONNX Runtime 的 WebGPU EP、或 fp16 的 TensorRT EP）。
     */
    public ExportOptions keepDtype() {
        this.extraOptions.remove("force_dtype");
        return this;
    }

    /**
     * 开启 external data 格式。
     *
     * <p>protobuf 单条消息上限 2GiB，float32 的大模型会超限（序列化直接报
     * "The serialized model is larger than the 2GiB limit imposed by the
     * protobuf library"）。开启后：图本体写进 {@code onnxPath}，权重写进
     * 外部文件（默认 {@code <onnxPath>.data}）。
     *
     * <p><b>实现分两段</b>：
     * <ol>
     *   <li>libtorch 的 {@code export_onnx(..., use_external_data_format=true,
     *       onnx_file_path)} 负责把权重**逐个**写成外部文件（图本体仍然返回
     *       proto 字节，此时已经很小，不会撞 2GiB）；</li>
     *   <li>{@link ONNXExternalData#consolidate} 把这些零散文件合并成
     *       <b>单个</b> {@code .onnx.data}，并补齐 offset/length
     *       —— 这正是 Python 版 {@code torch.onnx.export(...,
     *       save_as_external_data=True)} 的产物布局。</li>
     * </ol>
     *
     * @param onnxPath   图文件路径（external data 依赖它定位）
     * @param oneFile    true = 所有张量写进同一个 .data（offset 定位，推荐）
     * @param threshold  超过该字节数的张量才外置，小张量内嵌
     */
    public ExportOptions externalData(String onnxPath, boolean oneFile, long threshold) {
        extraOptions.put("external_data", "1");
        // libtorch 用这个路径定位「外部张量文件所在目录」，
        // 同时它也是最终 .onnx 的落盘路径。
        extraOptions.put("external_data_path", onnxPath == null ? "" : onnxPath);
        // 合并后的单个 .data 文件路径（留空则默认 <onnxPath>.data）。
        extraOptions.put("external_data_file",
                onnxPath == null ? "" : onnxPath + ".data");
        extraOptions.put("external_one_file", oneFile ? "1" : "0");
        extraOptions.put("external_threshold", String.valueOf(threshold));
        return this;
    }

    /** 开启 external data 格式（默认合并成单个 {@code <onnxPath>.data}）。 */
    public ExportOptions externalData(String onnxPath) {
        return externalData(onnxPath, true, 0);
    }

    /**
     * 一键开启 dynamic axes（布尔开关）。
     *
     * <p>开启后：
     * <ul>
     *   <li>图输入 / 图输出的 batch 与 seq 维度变成符号维度
     *       （batch / seq），运行期可以换 prompt 长度；</li>
     *   <li>自动把 trace 时烘焙进图里的序列长度改写成运行时计算
     *       （Shape + Gather 链），见
     *       {@link #dynamicSeq(long, long, String)}。</li>
     * </ul>
     *
     * <p>与 {@link #dynamicAxes(Map)} 的区别：后者只设置<b>图层面的</b>
     * dynamic_axes（Python 语义），序列长度仍会被烘焙进 Reshape；
     * 本方法额外处理了「烘焙的 seq」，这正是 Java / C++ eager 代码
     * （用 {@code x.size(1)} 取长度）相对 Python 导出器缺失的那部分。
     *
     * @param enabled     是否开启
     * @param seqDim      序列长度所在维度（通常是 1）
     * @param traceValue  trace 时的序列长度（用来识别被烘焙的常量）
     * @param inputName   序列长度的来源张量名（通常是 "input_ids"）
     */
    public ExportOptions dynamicAxes(boolean enabled, long seqDim,
                                     long traceValue, String inputName) {
        if (!enabled) {
            extraOptions.remove("dynamic_seq_dim");
            extraOptions.remove("dynamic_seq_value");
            extraOptions.remove("dynamic_seq_input");
            return this;
        }
        return dynamicSeq(seqDim, traceValue, inputName);
    }

    /**
     * 开启动态序列长度。
     *
     * <p>Java / C++ 的 eager 代码用 {@code x.size(1)} 拿序列长度，tracer
     * 会把它求值成常量，于是 trace 时的 seq（例如 7）被烘焙进图里。运行期
     * 换个长度就崩：
     * <pre>
     *   "input_shape_size == requested_shape_size was false.
     *    Input shape:{1,31,128}, requested shape:{1,7,2,64}"
     * </pre>
     * 开启后，转换器会把烘焙的那一维改写成 Shape + Gather 链。
     *
     * @param dim        序列长度所在维度（通常是 1）
     * @param traceValue trace 时的序列长度（用来识别被烘焙的常量）
     * @param inputName  序列长度来源张量名（通常是 "input_ids"）
     */
    public ExportOptions dynamicSeq(long dim, long traceValue, String inputName) {
        extraOptions.put("dynamic_seq_dim", String.valueOf(dim));
        extraOptions.put("dynamic_seq_value", String.valueOf(traceValue));
        extraOptions.put("dynamic_seq_input", inputName == null ? "" : inputName);
        return this;
    }

    /**
     * 开启 int4 / int8 权重量化（ONNX Runtime 的 MatMulNBits 算子）。
     *
     * <p>权重被压成 UINT8 的 {@code [行数, block 数, 每 block 字节]}，
     * 配套一个 fp16 的 scales；反量化在 kernel 内部完成。
     *
     * @param bits        4 或 8
     * @param blockSize   分块大小（每多少个权重共享一个 scale），推荐 32
     * @param symmetric   是否对称量化
     * @param accuracyLevel 0=fp32 … 4=int8，指反量化的计算精度
     */
    public ExportOptions quantize(int bits, int blockSize, boolean symmetric,
                                 int accuracyLevel) {
        extraOptions.put("quant_bits", String.valueOf(bits));
        extraOptions.put("quant_block_size", String.valueOf(blockSize));
        extraOptions.put("quant_symmetric", symmetric ? "1" : "0");
        extraOptions.put("quant_accuracy_level", String.valueOf(accuracyLevel));
        // MatMulNBits 是 ONNX Runtime 的 contrib 算子，属于 com.microsoft 域
        // （since_version = 1）。不声明的话 opset_import 里没有这个域，
        // ORT 加载时报 "No Op registered for MatMulNBits with domain_version of 21"。
        customOpset("com.microsoft", 1);
        return this;
    }
}
