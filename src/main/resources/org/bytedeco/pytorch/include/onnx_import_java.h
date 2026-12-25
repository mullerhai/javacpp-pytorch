/*
 * ONNX 模型加载的 JavaCPP 可见声明（纯 C++，不依赖 Python / libtorch_python）。
 *
 * 对应 Python 侧：
 *   torch.onnx.load("model.onnx")            -> load_onnx_module
 *   torch.onnx.load("model.onnx", opset)    -> load_onnx_module（带 opset）
 *
 * 返回的是 torch::jit::Module（含 forward 方法），
 * 同时也能通过 load_onnx_weights_as_module 转成 nn.Module（权重容器）。
 */
#pragma once

// 实现（只参与 JNI 编译，JavaCPP Parser 看不到）。
// 注意：jit_module_from_graph.h 必须先包含，
// 因为 onnx_import_impl.h 会调用 detail::build_jit_module_from_graph。
#include "jit_module_from_graph.h"
#include "onnx_import_impl.h"

#include <torch/csrc/jit/api/module.h>
#include <torch/nn/module.h>

#include <string>

namespace torch {
namespace onnx {

// 从 ONNX 文件加载，返回带 forward 方法的 TorchScript 模块。
torch::jit::Module load_onnx_module(const std::string& path);

// 从 ONNX 文件加载，并把权重注册成 nn.Module（扁平参数名）。
torch::nn::Module load_onnx_weights_as_module(const std::string& path);

}  // namespace onnx
}  // namespace torch
