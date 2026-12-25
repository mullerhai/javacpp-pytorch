/*
 * 纯 C++ ONNX 导出 —— 对齐 Python 版 torch.onnx.export() 的语义。
 *
 * 不依赖 Python / CPython / libtorch_python：
 *   * ATen -> ONNX 图转换：onnx_aten_converter.h（本项目自研，纯 C++）
 *   * ONNX 图 -> ModelProto 字节：libtorch 自带的
 *     torch::jit::export_onnx() + torch::jit::serialize_model_proto_to_string()
 *
 * 支持两种模型对象：
 *   * torch::jit::Module  （TorchScript / ScriptModule）
 *   * torch::nn::Module   （eager 模块，通过 tracer::trace 获得图）
 *
 * 本文件是「JavaCPP 可解析」的声明头：JavaCPP Parser 只会看到下面这些
 * 简单声明，真正的实现放在 onnx_export_impl.h 里（只参与 JNI 编译）。
 */
#pragma once

// eager 模块 forward 回调类型的 typedef（JavaCPP 通过它映射到 Java 侧的
// ModuleForwardFunction）。
#include "module_forward_function.h"

// 重实现（含重型 C++ 模板），只编译、不解析。
// JavaCPP Parser 不递归展开 #include，所以 Parser 只看到下面的简单声明；
// 而 JNI 编译 jnitorch.cpp 时会真正展开本文件，从而得到 inline 实现。
#include "onnx_export_impl.h"

#include <torch/csrc/jit/api/module.h>
#include <torch/nn/module.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace torch {
namespace onnx {

// ---------------------------------------------------------------------------
// TorchScript 模块（torch::jit::Module）导出
// ---------------------------------------------------------------------------
//
// dynamic_axes 采用紧凑字符串编码："input:0:batch,output:1:seq"
// 表示把名为 input 的张量的第 0 维标记为符号维 batch。
std::vector<char> export_jit_module_to_bytes(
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
    bool verbose);

// ---------------------------------------------------------------------------
// eager C++ 模块（torch::nn::Module）导出
// ---------------------------------------------------------------------------
//
// forward_fn 用于解决 torch::nn::Module 基类 forward() 是非虚 shim 的问题：
// SequentialImpl / LinearImpl 等具体类型的 forward() 是非虚成员函数，
// 通过基类引用无法正确分发，必须由 Java 侧提供具体类型的 forward 回调。
//
// forward_fn 的类型是 ModuleForwardFunction（见上面的 typedef），Java 侧对应
// org.bytedeco.pytorch.nn.ModuleForwardFunction。
//
// 为空时退化为 C++ 侧的动态类型分派（dynamic_cast），仅支持 forward 为
// 普通（非模板）成员函数的模块。
std::vector<char> export_nn_module_to_bytes(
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
    const ModuleForwardFunction& forward_fn);

// ---------------------------------------------------------------------------
// 带扩展选项的导出（推荐使用）
// ---------------------------------------------------------------------------
//
// extra_options 是 "key=value;key2=value2" 形式的通用选项串，见
// onnx_extra_options.h。支持的键：
//
//   external_data        = 1        开启 external data 格式
//   external_data_path   = <路径>   外部数据文件路径
//   external_one_file    = 1        单文件 + offset（否则每张量一文件）
//   external_threshold   = <字节>   超过该大小才外置
//   dynamic_seq_dim      = <dim>    序列长度所在维度
//   dynamic_seq_value    = <n>      trace 时的序列长度
//   dynamic_seq_input    = <名字>   序列长度来源张量
//   quant_bits           = 4|8      权重量化位宽（0 = 不量化）
//   quant_block_size     = <n>      量化分块大小
//   quant_symmetric      = 1        对称量化
//   quant_accuracy_level = 0..4     反量化计算精度
//
// 之所以用字符串通道而不是加参数：JavaCPP 的 native 签名改动会要求
// 重新生成 JNI glue 并破坏二进制兼容性；字符串通道让以后新增选项
// 不需要动 native 签名，保持模块通用。
std::vector<char> export_nn_module_to_bytes_ex(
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
    const ModuleForwardFunction& forward_fn);

// TorchScript 模块的对应版本。
std::vector<char> export_jit_module_to_bytes_ex(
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
    const std::string& extra_options);

// ---------------------------------------------------------------------------
// 调试用：导出转换后的 ONNX 图的可读形式
// ---------------------------------------------------------------------------
std::string export_jit_module_to_graph_string(
    const torch::jit::Module& module,
    int64_t opset_version,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names);

std::string export_nn_module_to_graph_string(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    int64_t opset_version,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const ModuleForwardFunction& forward_fn);

// ---------------------------------------------------------------------------
// 校验导出的字节是否是合法的 ONNX ModelProto（抛异常表示非法）
// ---------------------------------------------------------------------------
void check_onnx_proto_bytes(const std::vector<char>& bytes);

// ---------------------------------------------------------------------------
// 从 TorchScript 源码构造一个 torch::jit::Module（便于 Java 侧测试）
// ---------------------------------------------------------------------------
// source 可以是：
//   1) 函数式 TorchScript： "def forward(self, x: Tensor) -> Tensor:\n    return ..."
//   2) Python 类式源码：   "class SimpleNet(torch.nn.Module):\n    def forward(self, x): ..."
//      —— 会自动抽取 forward 定义并改写为函数式 TorchScript。
torch::jit::Module make_jit_module_from_source(
    const std::string& source,
    const std::string& class_name);

// ---------------------------------------------------------------------------
// 从 eager 模块构造一个真正的 torch::jit::Module（TorchScript 模块）
// ---------------------------------------------------------------------------
//
// 这是 Python 里 torch.jit.script(module) 的纯 C++ 等价物：
//   1) 用 tracer::trace 记录 forward 的 ATen 计算图；
//   2) 把图挂到 CompilationUnit 的 "forward" 方法上；
//   3) 建 ClassType 并注册参数 / buffer。
//
// 得到的模块带真实的 forward 方法图，可以：
//   * 导出 ONNX（export_jit_module_to_bytes）
//   * 导出 AOT（torch::jit::save / save_to_buffer）
//   * 序列化成 .pt 后由 Python 的 torch.jit.load 读取
//
// forward_fn 的说明见 export_nn_module_to_bytes。
torch::jit::Module make_jit_module_from_nn_module(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& class_name,
    const ModuleForwardFunction& forward_fn);

// ---------------------------------------------------------------------------
// ★ 动态序列长度的 TorchScript 模块
// ---------------------------------------------------------------------------
//
// 与 make_jit_module_from_nn_module 相同，但额外做「动态形状改写」：
// 把 trace 时烘焙进图的序列长度（例如 view(B, 7, 14, 64) 里的 7）
// 换成运行期表达式 aten::size(input, seq_dim)。
//
// 不改写的话，换一个长度的 prompt 就崩：
//   "shape '[1, 7, 14, 64]' is invalid for input of size 25984"
//
// 改写后的图与 Python torch.jit.script 的产物结构一致，
// 能被 TorchScript 解释器执行，也能被 Python 的 torch.jit.load 读取。
//
// seq_dim < 0 表示不改写（保持静态形状）。
torch::jit::Module make_jit_module_from_nn_module_dyn(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& class_name,
    const ModuleForwardFunction& forward_fn,
    int64_t seq_dim);

// ---------------------------------------------------------------------------
// ★ Java 通路专用：把 trace 出来的图交给 Java 侧的翻译器 ★
// ---------------------------------------------------------------------------
//
// C++ 通路和 Java 通路必须看同一张图，产物才能逐节点比对。
// C++ 通路用的是 tracer 录下的 ATen 图（aten::addmm / aten::relu 这类
// 未融合的算子）；make_jit_module_from_nn_module_dyn 会把 addmm
// 规范化成 aten::linear，图的结构和 C++ 通路不一样。
//
// 这里单独暴露一个入口：直接返回 trace 出来的图，
// 由 Java 侧的 Translator（ONNXProtoEncoder）翻译成 ONNX。
//
// ★ 必须用 shared_ptr ★
//
// 图是 torch::jit::Graph（堆上的节点 + 输入输出表）。
// 按值返回会在函数返回时销毁临时对象，Java 侧拿到的指针就悬空了。
// 用 shared_ptr 托管，生命周期与 Java 侧的 Graph 对象绑定。
std::shared_ptr<torch::jit::Graph> trace_nn_module_for_java(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const ModuleForwardFunction& forward_fn);

// ---------------------------------------------------------------------------
// ★ 多输入 trace（ONNX KV cache 导出用）★
// ---------------------------------------------------------------------------
//
// ★ 为什么需要 ★
//
// ONNX 的 KV cache 图有 N 个输入：input_ids 加上每层的 past K/V。
// 单输入版 trace_nn_module_for_java 表达不了（内部只支持一个张量输入）。
//
// 这里让 Java 侧按固定顺序把多个张量摊平成 TensorVector 传进来，
// trace 出来的图就有 N 个输入，且 argument_names 可控 ——
// 这正是 KV cache 图需要的（past_key_0 / past_value_0 ...）。
//
// ★ argument_names 的长度必须与 example_inputs 一致 ★
//
// 少一个会报 "argument_names 的长度与输入不符"。
std::shared_ptr<torch::jit::Graph> trace_nn_module_multi_for_java(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const ModuleMultiForwardFunction& forward_fn,
    const std::vector<std::string>& argument_names);

// ---------------------------------------------------------------------------
// ★ 多输入图 → 可调用的 TorchScript 模块（KV cache decode 图用）★
// ---------------------------------------------------------------------------
//
// ★ 为什么需要 ★
//
// KV cache 的 decode 图天然是多输入（ids + 每层 past K/V），
// forward 还要返回多个张量（logits + 每层新 K/V）。
//
// 但 make_jit_module_from_nn_module_dyn 是单输入单输出的：
//   - trace 走 detail::trace_nn_module()，只支持一个张量输入；
//   - build_jit_module_from_graph(graph, name) 的 tuple_output_types
//     默认为空 —— 图输出是 tuple 时构造失败。
//
// 本函数补上这一段，让 Java 侧也能拿到「多输入 + 多输出」的
// TorchScript 模块，从而：
//   1) 用 torch::jit::freeze + optimize_for_inference 拿到真正的算子融合；
//   2) 用 AOTI 导出这条图，得到带 KV cache 的 MPS 加速包。
//
// ★ 输出约定 ★
//
// forward 的输出是 tuple[Tensor, ...]。Java 侧调用时要把 IValueVector 里
// 那一个 IValue 拆成 tuple 再逐个取。
torch::jit::Module build_jit_module_from_multi_graph(
    std::shared_ptr<torch::jit::Graph> graph,
    const std::string& class_name,
    int64_t num_outputs);

// ---------------------------------------------------------------------------
// ★ 多输入 trace → 可调用的 TorchScript 模块（一步到位）★
// ---------------------------------------------------------------------------
//
// = trace_nn_module_multi_for_java() + build_jit_module_from_multi_graph()
torch::jit::Module make_jit_module_from_nn_module_multi(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& class_name,
    const ModuleMultiForwardFunction& forward_fn,
    const std::vector<std::string>& argument_names,
    int64_t num_outputs);

}  // namespace onnx
}  // namespace torch
