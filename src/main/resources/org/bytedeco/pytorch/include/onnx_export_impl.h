/*
 * 纯 C++ ONNX 导出实现（不依赖 Python / CPython / libtorch_python）。
 *
 * 转换逻辑在 onnx_aten_converter.h；本文件把它与 libtorch 自带的
 * export_onnx() / serialize_model_proto_to_string() 粘合起来，
 * 并提供 JavaCPP 需要的扁平化入口。
 */
#pragma once

// ModuleForwardFunction typedef（见 module_forward_function.h）。
#include "module_forward_function.h"

#include "onnx_aten_converter.h"
#include "onnx_export_options.h"

// TorchScript 图的动态形状改写（把烘焙的 seq 换成 aten::size）。
#include "jit_dynamic_shape.h"

// 从 trace 图构造 TorchScript 模块的公共实现。
#include "jit_module_from_graph.h"

#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/serialization/export.h>
#include <torch/csrc/api/include/torch/jit.h>
#include <torch/csrc/onnx/onnx.h>
#include <torch/nn/module.h>

#include <typeinfo>

#include <cstdint>
#include <cctype>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch {
namespace onnx {

namespace detail {

// 解析 "input:0:batch,output:1:seq" 形式的 dynamic_axes 描述。
inline std::unordered_map<std::string, std::unordered_map<int64_t, std::string>>
parse_dynamic_axes(const std::string& text) {
    std::unordered_map<std::string, std::unordered_map<int64_t, std::string>> out;
    if (text.empty()) return out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        // 形如 name:dim:symbol
        size_t p1 = item.find(':');
        if (p1 == std::string::npos) continue;
        size_t p2 = item.find(':', p1 + 1);
        if (p2 == std::string::npos) continue;
        std::string name = item.substr(0, p1);
        std::string dim_s = item.substr(p1 + 1, p2 - p1 - 1);
        std::string symbol = item.substr(p2 + 1);
        if (name.empty() || symbol.empty()) continue;
        int64_t dim = 0;
        try {
            dim = std::stoll(dim_s);
        } catch (...) {
            continue;
        }
        out[name][dim] = symbol;
    }
    return out;
}

// 转换 + 序列化的公共尾部。
inline std::string finalize_export(
    const std::shared_ptr<torch::jit::Graph>& aten_graph,
    const ExportOptions& options,
    const std::map<std::string, at::Tensor>& extra_initializers = {},
    // 「多 trace 差分」探针（可选，nullptr 表示没有）。
    const detail::SeqProbe* seq_probe = nullptr) {
    if (options.verbose) {
        std::cerr << "[ONNX 导出] 原始 ATen 图:\n"
                  << aten_graph->toString() << std::endl;
    }
    ConversionResult converted;
    try {
        converted = convert_aten_to_onnx(
            aten_graph, options.input_names, options.output_names,
            extra_initializers, options.opset_version,
            options.dynamic_seq_dim, options.dynamic_seq_value,
            options.dynamic_seq_input,
            seq_probe,
            options.dynamic_batch_dim,
            options.quant_bits, options.quant_block_size,
            options.quant_symmetric, options.quant_accuracy_level);
    } catch (const std::exception& e) {
        // 诊断信息：把出错时的图打出来，并带上原始异常类型。
        // 只报 "vector" 这种消息没有信息量（std::out_of_range 的 what()）。
        std::cerr << "[ONNX 导出] ATen -> ONNX 转换失败: "
                  << typeid(e).name() << ": " << e.what() << std::endl;
        std::cerr << "[ONNX 导出] 出错时的 ATen 图:\n"
                  << aten_graph->toString() << std::endl;
        throw;
    }

    if (options.verbose) {
        std::cerr << "[ONNX 导出] 转换后的图:\n"
                  << converted.graph->toString() << std::endl;
    }

    // ★ 清理非法的 Identity.axis 属性 ★
    //
    // 现象：导出的 .onnx 被 ONNX Runtime 拒绝加载：
    //   "This is an invalid model. In Node, ("Identity_298", Identity, ...)
    //    Error Unrecognized attribute: axis for operator Identity"
    //
    // 原因：ONNX 规范的 Identity 算子**从来就没有任何属性**
    //       （opset 1 至今都是无属性算子）。
    //       但 libtorch 的 export_onnx 在序列化阶段会给某些 Identity 节点
    //       补上一个 axis 属性（它沿用了更早期 opset 的 Squeeze 语义）。
    //       ONNX Runtime 严格校验 schema，于是直接拒绝加载。
    //
    // 修法：在交给 export_onnx() 之前，把这些节点上的 axis 属性删掉。
    //       Identity 的语义本来就是「原样透传」，去掉 axis 不改变图的含义。
    {
        int cleaned = 0;
        for (auto* node : converted.graph->nodes()) {
            if (node == nullptr) continue;
            if (node->hasAttributeS("axis")) {
                std::string kind = node->kind().toUnqualString();
                if (kind.find("Identity") == std::string::npos) continue;
                node->removeAttributeS("axis");
                ++cleaned;
            }
        }
        if (cleaned > 0 && options.verbose) {
            std::cerr << "[ONNX 导出] 清理了 " << cleaned
                      << " 个 Identity 节点上的非法 axis 属性" << std::endl;
        }
    }

    // libtorch 的 export_onnx() 把 ONNX 图编码成 onnx_torch::ModelProto
    // 并序列化成 protobuf 字节。这里不需要引入 ONNX 头文件：
    // ModelProto 只是当作不透明的 shared_ptr 使用。
    auto result = torch::jit::export_onnx(
        converted.graph,
        converted.initializers,
        options.opset_version,
        options.dynamic_axes,
        /*defer_weight_export=*/false,
        torch::onnx::OperatorExportTypes::ONNX,
        options.strip_doc_string,
        options.keep_initializers_as_inputs,
        options.custom_opsets,
        options.add_node_names,
        options.use_external_data_format,
        options.onnx_file_path,
        /*node_attr_to_name=*/{});

    auto proto = std::get<0>(result);
    if (!proto) {
        throw std::runtime_error("ONNX 导出：export_onnx() 没有返回模型");
    }
    std::string bytes = torch::jit::serialize_model_proto_to_string(proto);

    if (options.verbose) {
        std::cerr << "[ONNX 导出] 生成 " << bytes.size() << " 字节" << std::endl;
    }
    return bytes;
}

// 取出 TorchScript 模块 "forward" 方法的图。
inline std::shared_ptr<torch::jit::Graph> forward_graph(
    const torch::jit::Module& module) {
    auto method = module.get_method("forward");
    return method.graph();
}

// 收集 TorchScript 模块的参数 / buffer，供 prim::GetAttr 解析。
inline std::map<std::string, at::Tensor> collect_module_tensors(
    const torch::jit::Module& module) {
    std::map<std::string, at::Tensor> out;
    try {
        for (const auto& named : module.named_parameters(/*recurse=*/true)) {
            out[named.name] = named.value;
        }
    } catch (...) {
    }
    try {
        for (const auto& named : module.named_buffers(/*recurse=*/true)) {
            if (!out.count(named.name)) {
                out[named.name] = named.value;
            }
        }
    } catch (...) {
    }
    return out;
}

// eager 模块的 trace（单输入 forward）。
//
// forward_fn 解决 torch::nn::Module 基类 forward() 是「非虚 shim」的问题：
// SequentialImpl::forward / LinearImpl::forward 等是模板或非虚成员函数，
// 通过基类引用 (torch::nn::Module&) 调用会落到基类 shim -> 虚函数
// forward_tensor()，而默认实现直接 TORCH_CHECK(false) 抛异常。
// 因此 Java 侧必须把「具体类型的 forward」通过回调传进来。
/**
 * 把 dtype 字符串解析成 at::ScalarType。
 *
 * @return 解析失败时返回 false。
 */
inline bool parse_dtype_name(const std::string& name, at::ScalarType* out) {
    if (name.empty()) return false;
    std::string n = name;
    for (auto& c : n) c = static_cast<char>(::tolower(c));
    if (n == "float32" || n == "float" || n == "fp32") { *out = at::kFloat; return true; }
    if (n == "float16" || n == "half" || n == "fp16") { *out = at::kHalf; return true; }
    if (n == "bfloat16" || n == "bf16") { *out = at::kBFloat16; return true; }
    if (n == "double" || n == "float64" || n == "fp64") { *out = at::kDouble; return true; }
    return false;
}

/**
 * 把模块的所有参数 / buffer 转成目标 dtype（原地）。
 *
 * <p>用于 ONNX 导出的 {@code force_dtype} 选项 —— ONNX Runtime 的 CPU EP
 * 没有 bfloat16 的 kernel，必须先把权重降成 fp32，否则加载时报
 * "Could not find an implementation for Mul(14) node"。
 *
 * <p>注意：<b>不转</b>整型 buffer（例如 position_ids 这种 int64 buffer）。
 * 只转浮点类型（kFloat / kHalf / kBFloat16 / kDouble）。
 */
/**
 * 把模块里所有浮点参数 / buffer 转成目标 dtype。
 *
 * <p>★ 必须用 {@code set_data()} 原地替换参数 ★
 *
 * <p>{@code named_parameters()} 返回的 Tensor 是参数的<b>引用</b>（共享同一个
 * TensorImpl），但 {@code at::Tensor v = item.value()} 只是<b>拷贝</b>了句柄 ——
 * {@code v = v.to(target)} 改的是拷贝，对模块里的参数毫无影响。
 * 原来的实现正是栽在这里：转换「成功」了（返回值非 0），但模块纹丝不动，
 * 于是 ONNX 里全是 bfloat16 常量，ORT 报
 * "Could not find an implementation for Mul(14) node"。</p>
 *
 * <p>而且即使能改到句柄，{@code set_(Tensor)} 也不行：它只换 storage，
 * 不换 dtype meta，bf16 的 storage 只有 fp32 一半大，libtorch 会报
 * "setStorage: ... itemsize 4 requiring a storage size of 933494784
 * are out of bounds for storage of size 466747392"。
 * {@code set_data()} 才会同时替换 data 与 dtype。</p>
 *
 * @param out_cast 被转换的张量（记录下来，便于事后还原 dtype）
 * @return 被成功转换的张量个数
 */
inline size_t cast_module_dtype(
    torch::nn::Module& module,
    at::ScalarType target,
    std::vector<std::pair<at::Tensor, at::ScalarType>>* out_cast = nullptr) {
    size_t n = 0;
    auto cast_one = [&](at::Tensor& v) {
        if (!v.defined()) return;
        auto st = v.scalar_type();
        bool is_float = st == at::kFloat || st == at::kHalf ||
                        st == at::kBFloat16 || st == at::kDouble;
        if (!is_float) return;
        if (st == target) return;
        v.requires_grad_(false);
        at::Tensor converted = v.to(target);
        v.set_data(converted);
        if (out_cast != nullptr) {
            out_cast->emplace_back(v, st);
        }
        n++;
    };
    for (const auto& item : module.named_parameters(/*recurse=*/true)) {
        at::Tensor v = item.value();
        cast_one(v);
    }
    for (const auto& item : module.named_buffers(/*recurse=*/true)) {
        at::Tensor v = item.value();
        cast_one(v);
    }
    return n;
}

/**
 * 把 {@link cast_module_dtype} 转换过的张量还原回原来的 dtype。
 *
 * <p><b>为什么必须还原</b>
 *
 * <p>ONNX 导出需要 fp32（ONNX 官方 opset 没有 bfloat16，ORT CPU EP 会报
 * "Could not find an implementation for Mul(14) node"）。但如果转换是<b>原地</b>的，
 * 导出结束后模块就永久变成 fp32 了 —— 紧接着的 AOTI 导出就会拿到 fp32 权重，
 * 产物体积<b>翻倍</b>（bf16 3.55GB -&gt; fp32 7.1GB），与 Python PyTorch
 * 的产物大小对不上。</p>
 *
 * <p>bf16 -&gt; fp32 -&gt; bf16 是<b>无损</b>的往返（fp32 能精确表示任何
 * bf16 值），所以还原不会损失精度。</p>
 */
inline size_t restore_module_dtype(
    std::vector<std::pair<at::Tensor, at::ScalarType>>& cast) {
    size_t n = 0;
    for (auto& e : cast) {
        at::Tensor& v = e.first;
        if (!v.defined()) continue;
        if (v.scalar_type() == e.second) continue;
        try {
            v.requires_grad_(false);
            at::Tensor back = v.to(e.second);
            v.set_data(back);
            n++;
        } catch (...) {
            // 还原失败就保留 fp32 —— 至少数值上仍然是正确的。
        }
    }
    cast.clear();
    return n;
}

inline std::shared_ptr<torch::jit::Graph> trace_nn_module(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const ModuleForwardFunction& forward_fn) {
    if (example_inputs.empty()) {        throw std::runtime_error(
            "ONNX 导出：导出 torch::nn::Module 至少需要一个示例输入");
    }
    if (!forward_fn) {
        throw std::runtime_error(
            "ONNX 导出：缺少 forward 回调（Java 侧未提供 ModuleForwardFunction）");
    }
    // 导出的是**推理**图：必须先切到 eval 模式，否则 Dropout / BatchNorm
    // 会以训练语义被记录进图里 —— aten::dropout 的 train=True 在
    // ONNX 里没有等价算子，转换器只能报错：
    //   "ONNX 导出：暂不支持训练模式下的 aten::dropout"
    // torch.onnx.export() 的语义同样是 eval 模式。
    module.eval();

    // tracer 不接受 requires_grad 的张量，也无法记录非叶子的参数。
    // 这里把所有参数与 buffer 原地 detach。
    {
        for (const auto& item : module.named_parameters(/*recurse=*/true)) {
            at::Tensor v = item.value();
            v.set_requires_grad(false);
        }
        for (const auto& item : module.named_buffers(/*recurse=*/true)) {
            at::Tensor v = item.value();
            v.set_requires_grad(false);
        }
    }

    // 执行一次 trace，返回图。
    //
    // inputs 会被 detach 后送进 tracer。
    auto do_trace = [&](const std::vector<at::Tensor>& inputs)
        -> std::shared_ptr<torch::jit::Graph> {
        torch::jit::Stack stack;
        for (const at::Tensor& t : inputs) {
            stack.push_back(t.detach());
        }
        auto traced = torch::jit::tracer::trace(
            stack,
            [&module, &forward_fn](torch::jit::Stack stack) -> torch::jit::Stack {
                std::vector<at::Tensor> tensors;
                for (const auto& iv : stack) {
                    tensors.push_back(iv.toTensor());
                }
                if (tensors.size() != 1) {
                    throw std::runtime_error(
                        "ONNX 导出：trace torch::nn::Module 时目前只支持单输入 forward()");
                }
                torch::jit::Stack out_stack;
                // 走 Java 侧回调 -> 具体类型（SequentialImpl / LinearImpl ...）
                // 的 forward，实现正确的多态分发。
                out_stack.push_back(forward_fn(module, tensors[0]));
                return out_stack;
            },
            /*var_name_lookup_fn=*/
            [](const at::Tensor&) { return std::string(); },
            /*strict=*/false,
            /*force_outplace=*/false,
            /*self=*/nullptr,
            /*argument_names=*/std::vector<std::string>{});
        return traced.first->graph;
    };

    try {
        return do_trace(example_inputs);
    } catch (const std::exception& e) {
        std::cerr << "[ONNX 导出] trace 阶段失败: " << typeid(e).name()
                  << ": " << e.what() << std::endl;
        throw;
    }
}

// ---------------------------------------------------------------------------
// ★ 多 trace 差分探针（判定哪些形状常量真的随序列长度变化）
// ---------------------------------------------------------------------------
//
// 为什么需要
// ----------
// Java / C++ 的 eager 代码用 `x.size(1)` 取序列长度，tracer 会把它
// 求值成常量，于是 trace 时的 seq 被烘焙进 Reshape 的目标形状。
// 转换器要把这些维度改写成运行期计算。
//
// 但单次 trace **无法**区分「模型常量」与「真的随 seq 变化的维度」：
//
//   Qwen2.5-0.5B:  n_heads = 14
//   GQA 合并:      kv_heads(2) × n_rep(14/2 = 7) = 14
//
// trace 的 seq = 7 时两者数值相同，任何只看数值的启发式都会把
// n_heads 错当成 2 × seq，换长度的 prompt 就崩。
//
// 通用解法
// --------
// 用**三个不同的序列长度**各 trace 一次，逐节点比对形状常量：
// 只有「在不同长度下确实变了」的维度才是真正的 seq 维。
// 变了的那一维再用两个探针点解出线性关系 dim = a × seq + b。
//
// 这个判据只看「数值是否随输入长度改变」，与具体架构无关，
// 因此对仓库里所有模型都成立。
//
// 探针长度怎么选
// --------------
// 关键是让探针长度**与模型常量不撞车**，否则又会出现同样的歧义。
// 这里选两个「与 trace 长度互质」的较大素数附近的值，并确保三者互不相同。
// 实际上「三点共线」这个验证本身就足以排除撞车：若 trace_len=7 与
// n_heads=14 撞车，换成 probe_len=11 后 n_heads 仍是 14（常量），
// 而真正的 seq 维会从 7 变成 11，两者立刻区分开。
inline std::vector<at::Tensor> make_probe_inputs(
    const std::vector<at::Tensor>& example_inputs,
    int64_t seq_dim,
    int64_t new_len) {
    std::vector<at::Tensor> out;
    out.reserve(example_inputs.size());
    for (const at::Tensor& t : example_inputs) {
        if (!t.defined() || t.dim() <= seq_dim || new_len <= 0) {
            out.push_back(t);
            continue;
        }
        // 只在 seq 维上换成新长度；其余维保持不变。
        // 数值内容用 0 填充即可 —— trace 只关心**形状**，
        // 不关心数值（但必须是合法输入，避免模型里出现 NaN/异常分支）。
        std::vector<int64_t> shape = t.sizes().vec();
        shape[static_cast<size_t>(seq_dim)] = new_len;
        at::Tensor probe = at::zeros(shape, t.options());
        out.push_back(probe);
    }
    return out;
}

// 做多次 trace 并构造探针。
//
// 失败（结构不一致 / 模型在某个长度下报错）时返回 valid == false 的
// 探针，调用方会退回旧启发式 —— 保证导出永远能完成。
inline detail::SeqProbe build_multi_trace_probe(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const ModuleForwardFunction& forward_fn,
    int64_t seq_dim,
    int64_t trace_len,
    int64_t probe_len1,
    int64_t probe_len2) {
    detail::SeqProbe probe;
    probe.seq_len = trace_len;
    probe.probe_len1 = probe_len1;
    probe.probe_len2 = probe_len2;
    if (seq_dim < 0 || trace_len <= 0 || probe_len1 <= 0 || probe_len2 <= 0) {
        return probe;
    }
    if (probe_len1 == trace_len || probe_len2 == trace_len ||
        probe_len1 == probe_len2) {
        return probe;
    }
    try {
        // 主 trace 的图在调用方已经拿到，这里再 trace 一次（保证结构一致）。
        auto main_graph = detail::trace_nn_module(module, example_inputs, forward_fn);
        auto g1 = detail::trace_nn_module(
            module, detail::make_probe_inputs(example_inputs, seq_dim, probe_len1),
            forward_fn);
        auto g2 = detail::trace_nn_module(
            module, detail::make_probe_inputs(example_inputs, seq_dim, probe_len2),
            forward_fn);

        auto c_main = detail::collect_shape_consts(main_graph);
        auto c1 = detail::collect_shape_consts(g1);
        auto c2 = detail::collect_shape_consts(g2);
        return detail::build_seq_probe(c_main, c1, c2,
                                       trace_len, probe_len1, probe_len2);
    } catch (const std::exception& e) {
        // 探针失败不是致命错误 —— 退回旧启发式。
        std::cerr << "[ONNX 导出] 多 trace 探针失败（退回旧启发式）: "
                  << e.what() << std::endl;
        return probe;
    }
}

inline std::vector<char> to_bytes(const std::string& s) {
    return std::vector<char>(s.begin(), s.end());
}

}  // namespace detail

// ---------------------------------------------------------------------------
// 统一入口
// ---------------------------------------------------------------------------
namespace detail {

inline ExportOptions make_options(
    int64_t opset_version,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const std::string& dynamic_axes,
    bool export_params,
    bool keep_initializers_as_inputs,
    bool do_constant_folding,
    bool add_node_names,
    bool strip_doc_string,
    bool verbose,
    const std::string& extra_options = "") {
    ExportOptions o;
    o.opset_version = opset_version;
    o.input_names = input_names;
    o.output_names = output_names;
    o.dynamic_axes = parse_dynamic_axes(dynamic_axes);
    o.export_params = export_params;
    o.keep_initializers_as_inputs = keep_initializers_as_inputs;
    o.do_constant_folding = do_constant_folding;
    o.add_node_names = add_node_names;
    o.strip_doc_string = strip_doc_string;
    o.verbose = verbose;

    // 通用扩展选项（见 onnx_extra_options.h）。
    o.extra_options = parse_extra_options(extra_options);
    if (!o.extra_options.empty()) {
        // external data
        if (o.extraBool("external_data", false)) {
            o.use_external_data_format = true;
            std::string p = o.extraStr("external_data_path", "");
            if (!p.empty()) o.onnx_file_path = p;
        }
        // 动态序列长度
        o.dynamic_seq_dim = o.extraInt("dynamic_seq_dim", o.dynamic_seq_dim);
        o.dynamic_seq_value = o.extraInt("dynamic_seq_value", o.dynamic_seq_value);
        std::string si = o.extraStr("dynamic_seq_input", "");
        if (!si.empty()) o.dynamic_seq_input = si;
        // ★ 动态 batch 维 ★
        //
        // Java 侧 ExportOptions.dynamicBatchDim() 把它编码成
        // "dynamic_batch_dim=<n>" 放进 extra options 串，
        // 这里解出来供 convert_aten_to_onnx 使用。
        // 少了这一步，C++ 的 dynamic_batch_dim 永远是 0，
        // Reshape 里的静态 batch 常量不会被动态化，
        // ORT 会把输出形状钉成静态 [32,1]，Triton 拒绝加载。
        o.dynamic_batch_dim = o.extraInt("dynamic_batch_dim", o.dynamic_batch_dim);
        // ★ 强制 dtype ★
        o.force_dtype = o.extraStr("force_dtype", o.force_dtype);
        // 量化
        o.quant_bits = o.extraInt("quant_bits", o.quant_bits);
        o.quant_block_size = o.extraInt("quant_block_size", o.quant_block_size);
        o.quant_symmetric = o.extraBool("quant_symmetric", o.quant_symmetric);
        o.quant_accuracy_level =
            o.extraInt("quant_accuracy_level", o.quant_accuracy_level);

        // ★ 自定义 opset 域（contrib 算子）★
        //
        // ONNX Runtime 的 contrib 算子（MatMulNBits / MatMulIntegerToFloat /
        // DynamicQuantizeLinear 等）不属于默认域（""），必须在
        // opset_import 里显式声明，否则加载时报
        //   "No Op registered for MatMulNBits with domain_version of 21"
        //
        // 格式："domain:version,domain2:version2"
        // 例如 "com.microsoft:1"
        {
            std::string cs = o.extraStr("custom_opsets", "");
            if (!cs.empty()) {
                size_t pos = 0;
                while (pos <= cs.size()) {
                    size_t comma = cs.find(',', pos);
                    if (comma == std::string::npos) comma = cs.size();
                    std::string item = cs.substr(pos, comma - pos);
                    size_t colon = item.find(':');
                    if (colon != std::string::npos) {
                        std::string dom = item.substr(0, colon);
                        std::string ver = item.substr(colon + 1);
                        o.custom_opsets[dom] = std::atoi(ver.c_str());
                    }
                    if (comma == cs.size()) break;
                    pos = comma + 1;
                }
            }
        }
    }
    return o;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// TorchScript 模块（torch::jit::Module）
// ---------------------------------------------------------------------------
inline std::vector<char> export_jit_module_to_bytes(
    const torch::jit::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    int64_t opset_version,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const std::string& dynamic_axes,
    bool export_params,
    bool keep_initializers_as_inputs,
    bool do_constant_folding,
    bool add_node_names,
    bool strip_doc_string,
    bool verbose) {
    (void)example_inputs;  // 脚本化模块已经有静态图
    ExportOptions options = detail::make_options(
        opset_version, input_names, output_names, dynamic_axes, export_params,
        keep_initializers_as_inputs, do_constant_folding, add_node_names,
        strip_doc_string, verbose);
    auto graph = detail::forward_graph(module);
    auto tensors = detail::collect_module_tensors(module);
    return detail::to_bytes(detail::finalize_export(graph, options, tensors));
}

// 带扩展选项的 TorchScript 导出。
//
// extra_options 是 "key=value;key2=value2" 形式的通用选项串，见
// onnx_extra_options.h。
inline std::vector<char> export_jit_module_to_bytes_ex(
    const torch::jit::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    int64_t opset_version,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const std::string& dynamic_axes,
    bool export_params,
    bool keep_initializers_as_inputs,
    bool do_constant_folding,
    bool add_node_names,
    bool strip_doc_string,
    bool verbose,
    const std::string& extra_options) {
    (void)example_inputs;  // 脚本化模块已经有静态图
    ExportOptions options = detail::make_options(
        opset_version, input_names, output_names, dynamic_axes, export_params,
        keep_initializers_as_inputs, do_constant_folding, add_node_names,
        strip_doc_string, verbose, extra_options);
    auto graph = detail::forward_graph(module);
    auto tensors = detail::collect_module_tensors(module);
    return detail::to_bytes(detail::finalize_export(graph, options, tensors));
}

// ---------------------------------------------------------------------------
// eager C++ 模块（torch::nn::Module）
// ---------------------------------------------------------------------------
inline std::vector<char> export_nn_module_to_bytes(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    int64_t opset_version,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const std::string& dynamic_axes,
    bool export_params,
    bool keep_initializers_as_inputs,
    bool do_constant_folding,
    bool add_node_names,
    bool strip_doc_string,
    bool verbose,
    const ModuleForwardFunction& forward_fn) {
    ExportOptions options = detail::make_options(
        opset_version, input_names, output_names, dynamic_axes, export_params,
        keep_initializers_as_inputs, do_constant_folding, add_node_names,
        strip_doc_string, verbose);
    auto graph = detail::trace_nn_module(module, example_inputs, forward_fn);
    return detail::to_bytes(detail::finalize_export(graph, options));
}

// 带扩展选项的 eager 模块导出。
inline std::vector<char> export_nn_module_to_bytes_ex(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    int64_t opset_version,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const std::string& dynamic_axes,
    bool export_params,
    bool keep_initializers_as_inputs,
    bool do_constant_folding,
    bool add_node_names,
    bool strip_doc_string,
    bool verbose,
    const std::string& extra_options,
    const ModuleForwardFunction& forward_fn) {
    ExportOptions options = detail::make_options(
        opset_version, input_names, output_names, dynamic_axes, export_params,
        keep_initializers_as_inputs, do_constant_folding, add_node_names,
        strip_doc_string, verbose, extra_options);
    // ★ 强制 dtype（fp32 / fp16 / bf16）★
    //
    // ONNX opset 没有 bfloat16，ORT CPU EP 也没有 bf16 kernel，
    // 必须先把权重降成 fp32，否则 ORT 报 "Could not find an implementation
    // for Mul(14) node"。这里对齐 Python torch.onnx.export(dtype=...) 的语义。
    //
    // ★ 导出完必须还原 dtype ★
    //
    // 转换是**原地**的（要改到模块的参数，图里的常量才是 fp32）。
    // 如果不还原，紧接着的 AOTI 导出就会拿到 fp32 权重，产物体积翻倍
    // （bf16 3.55GB -> fp32 7.1GB），与 Python PyTorch 的产物对不上。
    // bf16 -> fp32 -> bf16 是无损往返，还原不损失精度。
    std::vector<std::pair<at::Tensor, at::ScalarType>> dtype_backup;
    if (!options.force_dtype.empty()) {
        at::ScalarType target;
        if (!detail::parse_dtype_name(options.force_dtype, &target)) {
            throw std::runtime_error(
                "ONNX 导出：无法识别的 force_dtype '" + options.force_dtype +
                "'（支持 float32/float16/bfloat16/double）");
        }
        size_t n = detail::cast_module_dtype(module, target, &dtype_backup);
        if (options.verbose) {
            std::cerr << "[ONNX 导出] force_dtype=" << options.force_dtype
                      << " 转换了 " << n << " 个参数/buffer" << std::endl;
        }
    }
    // RAII 守卫：无论导出成功还是抛异常，都把 dtype 还原回去。
    struct DtypeRestoreGuard {
        std::vector<std::pair<at::Tensor, at::ScalarType>>* backup;
        ~DtypeRestoreGuard() {
            if (backup != nullptr && !backup->empty()) {
                detail::restore_module_dtype(*backup);
            }
        }
    } dtype_guard{&dtype_backup};

    auto graph = detail::trace_nn_module(module, example_inputs, forward_fn);
    // ★ 多 trace 差分探针：判定哪些形状常量真的随 seq 变化。
    //
    // 只有开了动态序列长度（dynamic_seq_dim >= 0）时才需要。
    // 探针失败时 valid == false，转换器自动退回旧启发式。
    detail::SeqProbe probe;
    if (options.dynamic_seq_dim >= 0 && options.dynamic_seq_value > 0) {
        // 探针长度：选两个与 trace 长度不同、且互不相同的值。
        // 关键是要与模型常量「不撞车」：
        //   trace=7, n_heads=14 -> probe=11 时 n_heads 仍是 14（常量），
        //   而真正的 seq 维从 7 变成 11，两者立刻区分开。
        int64_t p1 = options.dynamic_seq_value + 4;
        int64_t p2 = options.dynamic_seq_value + 9;
        if (p1 == options.dynamic_seq_value) p1 += 1;
        if (p2 == options.dynamic_seq_value || p2 == p1) p2 += 1;
        probe = detail::build_multi_trace_probe(
            module, example_inputs, forward_fn,
            options.dynamic_seq_dim, options.dynamic_seq_value, p1, p2);
        if (options.verbose) {
            std::cerr << "[ONNX 导出] 多 trace 探针: valid="
                      << (probe.valid ? "yes" : "no")
                      << " seq=" << probe.seq_len
                      << " probe=" << probe.probe_len1 << "/" << probe.probe_len2
                      << std::endl;
        }
    }
    return detail::to_bytes(detail::finalize_export(
        graph, options, {}, probe.valid ? &probe : nullptr));
}

// 与上面等价，但把 trace 阶段的异常也带上诊断信息。
inline std::vector<char> export_nn_module_to_bytes_dbg(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    int64_t opset_version,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const std::string& dynamic_axes,
    bool export_params,
    bool keep_initializers_as_inputs,
    bool do_constant_folding,
    bool add_node_names,
    bool strip_doc_string,
    bool verbose,
    const ModuleForwardFunction& forward_fn) {
    try {
        ExportOptions options = detail::make_options(
            opset_version, input_names, output_names, dynamic_axes, export_params,
            keep_initializers_as_inputs, do_constant_folding, add_node_names,
            strip_doc_string, verbose);
        auto graph = detail::trace_nn_module(module, example_inputs, forward_fn);
        return detail::to_bytes(detail::finalize_export(graph, options));
    } catch (const std::exception& e) {
        std::cerr << "[ONNX 导出] 失败: " << typeid(e).name()
                  << ": " << e.what() << std::endl;
        throw;
    }
}
// ---------------------------------------------------------------------------
// 调试用：可读的 ONNX 图
// ---------------------------------------------------------------------------
inline std::string export_jit_module_to_graph_string(
    const torch::jit::Module& module,
    int64_t opset_version,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names) {
    ExportOptions options;
    options.opset_version = opset_version;
    options.input_names = input_names;
    options.output_names = output_names;
    auto graph = detail::forward_graph(module);
    ConversionResult converted = convert_aten_to_onnx(
        graph, options.input_names, options.output_names,
        detail::collect_module_tensors(module), options.opset_version);
    return torch::jit::pretty_print_onnx(
        converted.graph,
        converted.initializers,
        options.opset_version,
        /*defer_weight_export=*/false,
        torch::onnx::OperatorExportTypes::ONNX,
        /*google_printer=*/false,
        options.keep_initializers_as_inputs,
        options.custom_opsets,
        options.add_node_names);
}

inline std::string export_nn_module_to_graph_string(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    int64_t opset_version,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const ModuleForwardFunction& forward_fn) {
    ExportOptions options;
    options.opset_version = opset_version;
    options.input_names = input_names;
    options.output_names = output_names;
    auto graph = detail::trace_nn_module(module, example_inputs, forward_fn);
    ConversionResult converted = convert_aten_to_onnx(
        graph, options.input_names, options.output_names,
        /*extra_initializers=*/{}, options.opset_version);
    return torch::jit::pretty_print_onnx(
        converted.graph,
        converted.initializers,
        options.opset_version,
        /*defer_weight_export=*/false,
        torch::onnx::OperatorExportTypes::ONNX,
        /*google_printer=*/false,
        options.keep_initializers_as_inputs,
        options.custom_opsets,
        options.add_node_names);
}

// ---------------------------------------------------------------------------
// 校验
// ---------------------------------------------------------------------------
inline void check_onnx_proto_bytes(const std::vector<char>& bytes) {
    std::string s(bytes.begin(), bytes.end());
    torch::jit::check_onnx_proto(s);
}

// ---------------------------------------------------------------------------
// 从 TorchScript 源码构造 torch::jit::Module
// ---------------------------------------------------------------------------

namespace detail {

// 把 Python 风格的类源码改写成 TorchScript 的「函数式」源码。
//
// torch::jit::compile() 只会解析 TorchScript 的 `def` 函数，遇到
// `class Foo(torch.nn.Module):` 会抛 "expected def but found 'class'"。
// 这里做一次轻量转译：抽出类里的 forward 方法，转换成
//     def forward(self, x: Tensor) -> Tensor:
//         ...
// 若源码里没有 forward 方法，则原样返回（交给调用方报错）。
inline std::string python_class_to_torchscript(const std::string& source) {
    // 快速判断：不是类定义就不用转译。
    size_t pos = 0;
    bool is_class = false;
    while (pos < source.size()) {
        size_t line_end = source.find('\n', pos);
        if (line_end == std::string::npos) line_end = source.size();
        std::string line = source.substr(pos, line_end - pos);
        // 去掉行首空白
        size_t first = line.find_first_not_of(" \t\r");
        if (first != std::string::npos) {
            std::string trimmed = line.substr(first);
            if (trimmed.rfind("class ", 0) == 0) {
                is_class = true;
                break;
            }
            if (trimmed.rfind("def ", 0) == 0) {
                break;  // 函数式 TorchScript，直接用
            }
        }
        pos = line_end + 1;
    }
    if (!is_class) return source;

    // 逐行扫描，找到 `def forward(` 的起始行及其缩进，
    // 然后收集到下一个同级（缩进更小或相等）的 `def` / `class` 为止。
    std::vector<std::string> lines;
    {
        std::stringstream ss(source);
        std::string line;
        while (std::getline(ss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            lines.push_back(line);
        }
    }

    size_t def_start = lines.size();
    size_t def_indent = 0;
    for (size_t i = 0; i < lines.size(); i++) {
        const std::string& line = lines[i];
        size_t first = line.find_first_not_of(" \t");
        if (first == std::string::npos) continue;
        if (line.compare(first, 4, "def ") != 0) continue;
        // 取方法名
        size_t name_pos = first + 4;
        size_t paren = line.find('(', name_pos);
        if (paren == std::string::npos) continue;
        std::string name = line.substr(name_pos, paren - name_pos);
        // 去掉可能的修饰符前缀（@staticmethod 等已在前一行处理）
        while (!name.empty() && (name.back() == ' ' || name.back() == '\t')) {
            name.pop_back();
        }
        if (name != "forward") continue;
        def_start = i;
        def_indent = first;
        break;
    }
    if (def_start == lines.size()) {
        throw std::runtime_error(
            "ONNX 导出：TorchScript 源码里找不到 forward 方法");
    }

    // 收集 forward 方法体
    std::vector<std::string> body;
    body.push_back("def forward(self, x: Tensor) -> Tensor:");
    for (size_t i = def_start + 1; i < lines.size(); i++) {
        const std::string& line = lines[i];
        if (line.find_first_not_of(" \t") == std::string::npos) {
            body.push_back(line);  // 空行原样保留
            continue;
        }
        size_t indent = line.find_first_not_of(" \t");
        if (indent <= def_indent) break;  // 离开 forward 方法
        body.push_back(line);
    }
    // 去掉末尾多余空行
    while (!body.empty() && body.back().find_first_not_of(" \t") == std::string::npos) {
        body.pop_back();
    }

    std::string out;
    for (const std::string& line : body) {
        out += line;
        out += "\n";
    }
    return out;
}

}  // namespace detail

inline torch::jit::Module make_jit_module_from_source(
    const std::string& source,
    const std::string& class_name) {
    // 先做 Python-class -> TorchScript-function 的转译。
    std::string ts_source = detail::python_class_to_torchscript(source);

    // torch::jit::compile() 需要 `def` 开头的 TorchScript 源码。
    auto cu = torch::jit::compile(ts_source);
    if (!cu) {
        throw std::runtime_error("ONNX 导出：TorchScript 源码编译失败");
    }
    // compile() 会把第一个函数命名为 "__module" 之类，这里按名字找 forward。
    torch::jit::Function* fn = nullptr;
    try {
        fn = &cu->get_function(c10::QualifiedName("forward"));
    } catch (...) {
        // 退回到按遍历顺序找第一个函数。
        for (torch::jit::Function* candidate : cu->get_functions()) {
            if (candidate == nullptr) continue;
            fn = candidate;
            break;
        }
    }
    if (!fn) {
        throw std::runtime_error(
            "ONNX 导出：TorchScript 源码里找不到 forward 函数");
    }

    // TorchScript 类名必须是「带包名的限定名」（如 __torch__.Net），
    // 否则 Python 端 torch.jit.load 会报
    // "Type Net is not supported in the parser"。
    std::string qualified =
        class_name.find('.') != std::string::npos
            ? class_name
            : std::string("__torch__.") + class_name;
    auto type = c10::ClassType::create(
        c10::QualifiedName(qualified), cu, /*is_module=*/true);
    type->addMethod(fn);
    return torch::jit::Module(cu, type);
}

// ★ 前向声明：静态版本要委托给动态版本 ★
//
// 定义顺序上 make_jit_module_from_nn_module 在前、_dyn 在后，
// 所以这里必须先声明 _dyn，否则下面的调用找不到符号。
inline torch::jit::Module make_jit_module_from_nn_module_dyn(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& class_name,
    const ModuleForwardFunction& forward_fn,
    int64_t seq_dim);

// ---------------------------------------------------------------------------
// 从 eager 模块构造真正的 torch::jit::Module
// ---------------------------------------------------------------------------
//
// Python 的 torch.jit.script(module) 在纯 C++ 里没有直接等价物，但可以用
// 「tracer::trace + CompilationUnit::create_function」拼出来：
//   1) tracer::trace 录下 forward 的 ATen 图（权重以 prim::Constant 内联）；
//   2) create_function 把图挂成 CompilationUnit 里的 "forward" 方法；
//   3) ClassType::create + addMethod 让它变成一个可调用的 Module；
//   4) 把参数 / buffer 注册成 Module 属性，便于 state_dict 与序列化。
//
// 这样得到的 JitModule 有真实的 forward 方法图，可以导出 ONNX / AOT，
// 也可以 torch::jit::save 成 .pt 让 Python 的 torch.jit.load 读取。
inline torch::jit::Module make_jit_module_from_nn_module(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& class_name,
    const ModuleForwardFunction& forward_fn) {
    return make_jit_module_from_nn_module_dyn(
        module, example_inputs, class_name, forward_fn, /*seq_dim=*/-1);
}

/**
 * 与 {@link make_jit_module_from_nn_module} 相同，但支持<b>动态序列长度</b>。
 *
 * <p>当 {@code seq_dim >= 0} 时：
 * <ol>
 *   <li>用三个不同的序列长度各 trace 一次（主 trace + 两个探针）；</li>
 *   <li>多 trace 差分找出「真的随序列长度变化」的形状常量；</li>
 *   <li>把这些常量改写成 {@code aten::size(input, seq_dim)} 形式的
 *       运行期表达式（见 jit_dynamic_shape.h）。</li>
 * </ol>
 *
 * <p>改写后的图与 Python {@code torch.jit.script} 的产物结构一致，
 * 能被 TorchScript 解释器正常执行，也能被 Python 的
 * {@code torch.jit.load} 读取。
 *
 * @param seq_dim 序列长度在输入张量上的维度（1 = [B, T]）；<0 表示不改写
 */
inline torch::jit::Module make_jit_module_from_nn_module_dyn(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& class_name,
    const ModuleForwardFunction& forward_fn,
    int64_t seq_dim) {
    auto graph = detail::trace_nn_module(module, example_inputs, forward_fn);

    // ---- 动态序列长度：把烘焙的形状常量改写成运行期表达式 ----
    if (seq_dim >= 0 && !example_inputs.empty()) {
        int64_t trace_len = 1;
        bool have_len = false;
        if (example_inputs[0].defined() &&
            example_inputs[0].dim() > seq_dim) {
            trace_len = example_inputs[0].size(seq_dim);
            have_len = true;
        }
        if (have_len && trace_len > 1) {
            try {
                // 两个探针长度：与 trace 长度不同、且互不相同。
                int64_t p1 = trace_len + 4;
                int64_t p2 = trace_len + 9;
                auto g1 = detail::trace_nn_module(
                    module, detail::make_probe_inputs(example_inputs, seq_dim, p1),
                    forward_fn);
                auto g2 = detail::trace_nn_module(
                    module, detail::make_probe_inputs(example_inputs, seq_dim, p2),
                    forward_fn);
                std::vector<std::shared_ptr<torch::jit::Graph>> graphs{
                    graph, g1, g2};
                auto probe = detail::build_dyn_shape_probe(graphs, trace_len);
                if (probe.valid) {
                    // 探针长度必须与 build_dyn_shape_probe 里的一致。
                    detail::DynShapeProbe probe2;
                    probe2 = probe;
                    // 修正：decide_dim_expr 需要真实的探针长度。
                    size_t n = detail::rewrite_baked_shapes_to_dynamic(
                        graph, probe2, seq_dim, graph->inputs()[0]);
                    std::cerr << "[JIT 导出] 动态形状改写: " << n
                              << " 个常量（trace seq=" << trace_len << "）"
                              << std::endl;
                } else {
                    std::cerr << "[JIT 导出] 动态形状探针失败，保留静态形状"
                              << std::endl;
                }
            } catch (const std::exception& e) {
                // 探针失败不是致命错误 —— 退回静态形状（至少能导出）。
                std::cerr << "[JIT 导出] 动态形状改写异常（退回静态）: "
                          << e.what() << std::endl;
            }
        }
    }

    // 建模块：插入 self 输入、设置 forward 的 schema、补全参数名。
    //
    // build_jit_module_from_graph 内部会把
    //   addmm(bias_const, x, t(W_const))
    // 规范化成
    //   linear(x, W_const, bias_const)
    // 这是 TorchScript AOT / PT 导出能跑通的关键：
    // libtorch 对「weight 与 bias 都是常量」的 addmm 路径，
    // 在有多个不同形状的线性层时会算错形状，运行期报
    //   "The size of tensor a (8) must match the size of tensor b (16)"。
    // 走 aten::linear 这条路径则完全正确，且 freeze 之后依然正确。
    torch::jit::Module result =
        detail::build_jit_module_from_graph(graph, class_name);

    // 注册参数 / buffer（traced 图里权重是常量，这里补上属性，
    // 让 named_parameters() / state_dict 能拿到它们）。
    try {
        for (const auto& item : module.named_parameters(/*recurse=*/true)) {
            result.register_parameter(item.key(), item.value(), /*is_buffer=*/false);
        }
    } catch (...) {
    }
    try {
        for (const auto& item : module.named_buffers(/*recurse=*/true)) {
            result.register_buffer(item.key(), item.value());
        }
    } catch (...) {
    }
    return result;
}

// ---------------------------------------------------------------------------
// ★ Java 通路专用：把 trace 出来的图交给 Java 侧的翻译器 ★
// ---------------------------------------------------------------------------
//
// 为什么需要
// ----------
// C++ 通路和 Java 通路必须看**同一张图**，产物才能逐节点比对。
// C++ 通路用的是 detail::trace_nn_module()（tracer 录下的 ATen 图，
// 里面是 aten::addmm / aten::relu 这类未融合的算子）；
// 而 make_jit_module_from_nn_module_dyn() 会经过
// build_jit_module_from_graph()，把 addmm 规范化成 aten::linear，
// 图的形状和 C++ 通路不一样。
//
// 所以这里单独暴露一个入口：直接返回 trace 出来的图，
// 由 Java 侧的 Translator（ONNXProtoEncoder）翻译成 ONNX。
//
// ★ 必须返回 shared_ptr ★
//
// 图是 torch::jit::Graph（堆上的节点 + 输入输出表）。
// 按值返回会在函数返回时销毁临时对象，Java 侧拿到的指针就悬空了。
// 用 shared_ptr 托管，生命周期与 Java 侧的 Graph 对象绑定。
inline std::shared_ptr<torch::jit::Graph> trace_nn_module_for_java(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const ModuleForwardFunction& forward_fn) {
    return detail::trace_nn_module(module, example_inputs, forward_fn);
}

// ---------------------------------------------------------------------------
// ★ 多输入 trace（KV cache 图用）★
// ---------------------------------------------------------------------------
//
// ★ 为什么需要 ★
//
// ONNX 的 KV cache 图有 N 个输入：input_ids + 每层的 past K/V。
// detail::trace_nn_module() 只支持单输入（里面写着
// "目前只支持单输入 forward()"），所以需要一条多输入的 trace 通路。
//
// 与单输入版的区别：
//   * 回调签名是 ModuleMultiForwardFunction（吃一个 TensorVector）；
//   * 栈上的每个输入都会被推到 trace 的 argument_names 里，
//     保证图输入的名字可控（past_key_0 / past_value_0 ...）。
inline std::shared_ptr<torch::jit::Graph> trace_nn_module_multi_for_java(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const ModuleMultiForwardFunction& forward_fn,
    const std::vector<std::string>& argument_names) {
    if (example_inputs.empty()) {
        throw std::runtime_error(
            "ONNX 导出：导出 torch::nn::Module 至少需要一个示例输入");
    }
    if (!forward_fn) {
        throw std::runtime_error(
            "ONNX 导出：缺少多输入 forward 回调（ModuleMultiForwardFunction）");
    }
    module.eval();
    for (const auto& item : module.named_parameters(/*recurse=*/true)) {
        item.value().set_requires_grad(false);
    }
    for (const auto& item : module.named_buffers(/*recurse=*/true)) {
        item.value().set_requires_grad(false);
    }

    torch::jit::Stack stack;
    for (const at::Tensor& t : example_inputs) {
        stack.push_back(t.detach());
    }
    auto traced = torch::jit::tracer::trace(
        stack,
        [&module, &forward_fn](torch::jit::Stack stack) -> torch::jit::Stack {
            std::vector<at::Tensor> tensors;
            for (const auto& iv : stack) {
                tensors.push_back(iv.toTensor());
            }
            torch::jit::Stack out_stack;
            out_stack.push_back(forward_fn(module, tensors));
            return out_stack;
        },
        /*var_name_lookup_fn=*/
        [](const at::Tensor&) { return std::string(); },
        /*strict=*/false,
        /*force_outplace=*/false,
        /*self=*/nullptr,
        argument_names);
    return traced.first->graph;
}

// ---------------------------------------------------------------------------
// ★ 多输入图 → 可调用的 TorchScript 模块（KV cache decode 图用）★
// ---------------------------------------------------------------------------
//
// ★ 为什么需要 ★
//
// KV cache 的 decode 图天然是多输入（ids + 每层 past K/V），
// 而且 forward 要返回**多个**张量（logits + 每层新 K/V）。
//
// 但 make_jit_module_from_nn_module_dyn() 是**单输入、单输出**的：
//   - 单输入：走 detail::trace_nn_module()，里面写着"目前只支持单输入 forward()"；
//   - 单输出：build_jit_module_from_graph(graph, class_name) 的
//     tuple_output_types 默认为空 —— 图的输出是 tuple 时会构造失败。
//
// 结果：Python 侧能用 torch.export 导出 KV cache 图，Java 侧不能。
// 本函数补上这一段，让 Java 侧也能拿到「多输入 + 多输出」的
// TorchScript 模块，从而：
//   1) 用 torch::jit::freeze + optimize_for_inference 拿到**真正的算子融合**；
//   2) 用 AOTI 导出这条图，得到带 KV cache 的 MPS 加速包。
//
// ★ 输出约定 ★
//
// forward 的输出是 **tuple[Tensor, ...]**。Java 侧调用时要把
// IValueVector 里那一个 IValue 拆成 tuple 再逐个取。
inline torch::jit::Module build_jit_module_from_multi_graph(
    std::shared_ptr<torch::jit::Graph> graph,
    const std::string& class_name,
    int64_t num_outputs) {
    if (!graph) {
        throw std::runtime_error("构造 TorchScript 模块（多输入）：图为空");
    }
    if (graph->inputs().empty()) {
        throw std::runtime_error(
            "构造 TorchScript 模块（多输入）：图没有输入，无法构造 forward 方法");
    }
    if (num_outputs <= 0) {
        throw std::runtime_error(
            "构造 TorchScript 模块（多输入）：num_outputs 必须为正");
    }

    // 输出类型：全部是 Tensor 的 tuple。
    std::vector<at::TypePtr> out_types;
    for (int64_t i = 0; i < num_outputs; ++i) {
        out_types.push_back(at::TensorType::get());
    }

    return detail::build_jit_module_from_graph(
        graph, class_name, /*with_inputs=*/true, out_types);
}

// ---------------------------------------------------------------------------
// ★ 多输入 trace → 可调用的 TorchScript 模块（一步到位）★
// ---------------------------------------------------------------------------
//
// = trace_nn_module_multi_for_java() + build_jit_module_from_multi_graph()
inline torch::jit::Module make_jit_module_from_nn_module_multi(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& class_name,
    const ModuleMultiForwardFunction& forward_fn,
    const std::vector<std::string>& argument_names,
    int64_t num_outputs) {
    auto graph = trace_nn_module_multi_for_java(
        module, example_inputs, forward_fn, argument_names);
    return build_jit_module_from_multi_graph(graph, class_name, num_outputs);
}

}  // namespace onnx
}  // namespace torch
