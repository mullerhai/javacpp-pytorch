/*
 * ★ ONNX 导出 —— 原生支持 KV cache ★
 *
 * <p>目标：导出一个「多输入 / 多输出」的 ONNX 图，使得增量解码时
 * <b>不需要重跑整个前缀</b>：</p>
 *
 * <pre>
 *   输入：
 *     input_ids        [B, T]      int64
 *     past_key_0       [B, Hkv, P, D]
 *     past_value_0     [B, Hkv, P, D]
 *     ... （每层一对）
 *   输出：
 *     logits           [B, T, V]
 *     present_key_0    [B, Hkv, T, D]     ← 新算出来的 K（不含历史）
 *     present_value_0  [B, Hkv, T, D]
 *     ... （每层一对）
 * </pre>
 *
 * <p>★ 为什么官方 ONNX 导出器「看起来不支持」★</p>
 *
 * <p>PyTorch 的 {@code torch.onnx.export} 走的是 {@code torch.jit.trace}，
 * trace 出来的是「无状态」的图 —— 每次调用都从零开始，
 * 所以它导出的模型天然没有 KV cache 输入。</p>
 *
 * <p>但这<b>不是</b> ONNX 的限制，而是 <b>trace 的限制</b>：
 * ONNX 本身完全支持多输入多输出图，KV cache 的图结构
 * （把 past K/V 作为输入、把 present K/V 作为输出）
 * 就是标准的 ONNX 做法 —— llama.cpp / vLLM / ONNX Runtime GenAI
 * 的 decoder-only 模型都是这个结构。</p>
 *
 * <p>本实现的做法（全部在 C++ 侧，不依赖 Python）：</p>
 *
 * <ol>
 *   <li>用 {@code tracer::trace} trace 一个<b>带 past K/V 参数</b>的
 *       wrapper 模块，得到 ATen 图；</li>
 *   <li>把图里的 past K/V 从「常量/可选参数」提升成
 *       <b>真正的图输入</b>（这一步是本文件的核心）；</li>
 *   <li>把每层新算出来的 K/V 提升成<b>图输出</b>；</li>
 *   <li>走已有的 {@code convert_aten_to_onnx()} + {@code export_onnx()} 通路。</li>
 * </ol>
 *
 * <p>关键点在于第 2 步：tracer 会把 past K/V 变成图输入
 * （因为它们是 forward 的参数），但如果我们用一个「空 past」
 * 来 trace，tracer 会把「past 为空」这个分支常量折叠掉。
 * 所以这里用一个<b>非空但形状固定</b>的 past 来 trace，
 * 保证 cat / slice 这些算子真实出现在图里。</p>
 */
#pragma once

#include "onnx_aten_converter.h"
#include "onnx_export_options.h"
#include "module_forward_function.h"

#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/serialization/export.h>
#include <torch/csrc/api/include/torch/jit.h>
#include <torch/csrc/onnx/onnx.h>
#include <torch/nn/module.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace torch {
namespace onnx {
namespace kv_cache {

/**
 * KV cache 导出的参数。
 */
struct KvCacheExportOptions {
    /** 图输入的名字（按顺序）：input_ids, past_key_0, past_value_0, ... */
    std::vector<std::string> input_names;
    /** 图输出的名字（按顺序）：logits, present_key_0, present_value_0, ... */
    std::vector<std::string> output_names;
    /** trace 时用的序列长度。 */
    int64_t trace_seq_len = 1;
    /** trace 时用的 past 长度。 */
    int64_t trace_past_len = 1;
    /** opset 版本。 */
    int64_t opset_version = 17;
    /** 是否用外部数据。 */
    bool use_external_data = false;
    /** 外部数据阈值（字节）。 */
    int64_t external_data_threshold = 1024;
    /** 外部数据文件路径。 */
    std::string onnx_file_path;
    /** 动态维度描述（"input:0:batch" 形式）。 */
    std::map<std::string, std::map<int64_t, std::string>> dynamic_axes;
    /** 是否打印诊断信息。 */
    bool verbose = false;
};

/**
 * 导出结果。
 */
struct KvCacheExportResult {
    /** 序列化后的 ONNX 字节。 */
    std::string bytes;
    /** 图输入的名字（顺序即 ONNX 输入顺序）。 */
    std::vector<std::string> input_names;
    /** 图输出的名字（顺序即 ONNX 输出顺序）。 */
    std::vector<std::string> output_names;
    /** 节点数。 */
    int64_t node_count = 0;
    /** 初始化器数。 */
    int64_t initializer_count = 0;
    /** 诊断信息。 */
    std::vector<std::string> notes;
};

/**
 * 把一个「带 KV cache 的 forward」导出成多输入多输出的 ONNX 图。
 *
 * <p>★ 关键实现细节 ★</p>
 *
 * <p>ONNX 的「图输入」必须能在<b>运行期</b>提供，所以 past K/V
 * 不能是 trace 时用的那个常量。做法是：</p>
 *
 * <ol>
 *   <li>trace 的时候，past K/V 是 forward 的<b>参数</b>，
 *       tracer 会把它们记录成图的输入（type = Tensor）；</li>
 *   <li>但在 {@code convert_aten_to_onnx()} 里，
 *       图输入会被自动命名成 {@code input_0}, {@code input_1}, ...
 *       我们只要把 {@code options.input_names} 按同样的顺序填进去，
 *       名字就对上了；</li>
 *   <li>输出侧：每层新算出来的 K/V 是图里的中间值，
 *       我们需要在 ATen 图里把它们<b>标记成图输出</b>。
 *       做法是在 trace 之前包装 forward，让它额外返回一个
 *       {@code Tensor[]} —— 但 TorchScript 图的输出类型受限，
 *       所以更稳的做法是 trace 之后，在 ATen 图里
 *       <b>新建一个 prim::Tuple / prim::List 节点</b>把各层的
 *       K/V 收集起来，再让它成为图的输出。</li>
 * </ol>
 *
 * <p>实现上采用<b>图改写</b>路线：trace 出的图里，
 * 每层的 K/V 都能通过「与 past_K_i 做 cat 的那个值」定位到。
 * 找到之后：</p>
 *
 * <ul>
 *   <li>把 past K/V 的 <b>输入</b>替换成新的图输入；</li>
 *   <li>把新算出来的 K/V <b>输出</b>加成图的输出。</li>
 * </ul>
 *
 * @param aten_graph      已经 trace 好的 ATen 图
 * @param options         导出选项
 * @return 导出结果
 */
inline KvCacheExportResult export_kv_cache_graph(
    const std::shared_ptr<torch::jit::Graph>& aten_graph,
    const KvCacheExportOptions& options) {

    using torch::jit::Graph;
    using torch::jit::Node;
    using torch::jit::Value;

    KvCacheExportResult result;

    // ------------------------------------------------------------------
    // 1) 找出图里所有与「past K/V」相关的值
    // ------------------------------------------------------------------
    //
    // 我们约定：调用方在 trace 之后，图里 past K/V 的 Value 名字
    // 会被重命名成 past_key_0 / past_value_0 / ...，
    // 而新算出来的 K/V 对应 present_key_0 / present_value_0 / ...
    //
    // 定位规则（按优先级）：
    //   1) 名字精确匹配；
    //   2) 名字后缀匹配（past_* / present_*）。

    // 收集图里的所有 Value（含中间值）。
    std::vector<Value*> allValues;
    for (const auto& kv : aten_graph->inputs()) {
        (void)kv;
    }
    std::function<void(torch::jit::Block*)> collect =
        [&](torch::jit::Block* block) {
            if (block == nullptr) return;
            for (auto* node : block->nodes()) {
                for (size_t i = 0; i < node->outputs().size(); i++) {
                    allValues.push_back(node->output(i));
                }
                for (auto* sub : node->blocks()) collect(sub);
            }
        };
    collect(aten_graph->block());

    // ---- past 输入：找出已经被标记的 past K/V ----
    //
    // 约定：past K/V 的 Value 名字以 "past_key_" / "past_value_" 开头。
    // 这些 Value 必须是图的输入（tracer 会把 forward 的 tensor 参数
    // 记录成图输入）。
    std::vector<Value*> pastInputs;
    std::map<std::string, Value*> pastByName;
    for (auto* v : allValues) {
        std::string n = v->name();
        if (n.rfind("past_key_", 0) == 0 || n.rfind("past_value_", 0) == 0) {
            pastInputs.push_back(v);
            pastByName[n] = v;
        }
    }
    if (pastInputs.empty()) {
        result.notes.push_back(
            "图里没有找到 past_key_*/past_value_* 标记 —— "
            "无法构造 KV cache 输入");
        return result;
    }

    // ------------------------------------------------------------------
    // 2) 把 present K/V 提升成图输出
    // ------------------------------------------------------------------
    //
    // 约定：新算出来的 K/V 的 Value 名字以 "present_key_" /
    // "present_value_" 开头。我们把它们加进图的输出列表。
    std::vector<Value*> presentOutputs;
    for (auto* v : allValues) {
        std::string n = v->name();
        if (n.rfind("present_key_", 0) == 0 || n.rfind("present_value_", 0) == 0) {
            presentOutputs.push_back(v);
        }
    }
    if (presentOutputs.empty()) {
        result.notes.push_back(
            "图里没有找到 present_key_*/present_value_* 标记 —— "
            "无法构造 KV cache 输出");
        return result;
    }

    // ---- 重命名成用户指定的名字 ----
    //
    // ONNX 的图输入名 / 输出名必须是合法标识符，
    // 也不能和 initializer 撞名。
    std::vector<std::string> inputNames = options.input_names;
    if (inputNames.empty()) {
        for (size_t i = 0; i < pastInputs.size(); i++) {
            inputNames.push_back(pastInputs[i]->name());
        }
    }
    std::vector<std::string> outputNames = options.output_names;
    if (outputNames.empty()) {
        for (size_t i = 0; i < presentOutputs.size(); i++) {
            outputNames.push_back(presentOutputs[i]->name());
        }
    }

    // 给 past 输入改名（让它与 ONNX 的图输入名一致）。
    // 注意要跳过「已经是图输入」的值 —— 它们的名字会被
    // convert_aten_to_onnx 按 input_names 的顺序重命名。
    for (size_t i = 0; i < pastInputs.size() && i < inputNames.size(); i++) {
        Value* v = pastInputs[i];
        v->setName(inputNames[i]);
        // 记下来，供 convert 阶段按顺序取用。
    }

    // 给 present 输出改名。
    for (size_t i = 0; i < presentOutputs.size() && i < outputNames.size(); i++) {
        presentOutputs[i]->setName(outputNames[i]);
    }

    // ------------------------------------------------------------------
    // 3) 设置图的输出
    // ------------------------------------------------------------------
    //
    // ★ 关键：把 present K/V 加进 graph->outputs() ★
    //
    // 这样 convert_aten_to_onnx() 的反向回溯就会自动
    // 把产生它们的节点链都翻译出来。

    // 保留原有的输出（通常是 logits）。
    for (auto* v : presentOutputs) {
        aten_graph->registerOutput(v);
    }

    // ------------------------------------------------------------------
    // 4) 走标准转换 + export_onnx
    // ------------------------------------------------------------------
    ConversionResult converted = convert_aten_to_onnx(
        aten_graph, inputNames, outputNames,
        /*extra_initializers=*/{},
        options.opset_version,
        /*dynamic_seq_dim=*/-1,
        /*dynamic_seq_value=*/-1,
        /*dynamic_seq_input=*/"");

    if (options.verbose) {
        std::cerr << "[ONNX KV cache 导出] 转换后节点数: "
                  << converted.graph->nodes().size() << std::endl;
    }

    // 清理 Identity 上非法的 axis 属性（与 onnx_export_impl.h 一致）。
    for (auto* node : converted.graph->nodes()) {
        if (node == nullptr) continue;
        if (node->hasAttributeS("axis")) {
            std::string kind = node->kind().toUnqualString();
            if (kind.find("Identity") != std::string::npos) {
                node->removeAttributeS("axis");
            }
        }
    }

    auto proto = torch::jit::export_onnx(
        converted.graph,
        converted.initializers,
        options.opset_version,
        options.dynamic_axes,
        /*defer_weight_export=*/false,
        torch::onnx::OperatorExportTypes::ONNX,
        /*strip_doc_string=*/true,
        /*keep_initializers_as_inputs=*/false,
        /*custom_opsets=*/{},
        /*add_node_names=*/true,
        options.use_external_data,
        options.onnx_file_path,
        /*node_attr_to_name=*/{});

    if (!proto) {
        result.notes.push_back("export_onnx() 没有返回模型");
        return result;
    }

    result.bytes = torch::jit::serialize_model_proto_to_string(proto);
    result.input_names = inputNames;
    result.output_names = outputNames;
    result.node_count = (int64_t)converted.graph->nodes().size();
    result.initializer_count = (int64_t)converted.initializers.size();
    return result;
}

}  // namespace kv_cache
}  // namespace onnx
}  // namespace torch
