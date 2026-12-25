/*
 * 模型加载的 JavaCPP 可见声明（纯 C++，不依赖 Python / libtorch_python）。
 *
 * 对应 Python 侧：
 *   torch.jit.load(path)                      -> load_torchscript_module
 *   torch.jit.load(path, map_location=...)    -> load_torchscript_module（带设备）
 *
 * safetensors / GGUF 的读取在 Java 层完成（纯 Java 实现，见
 * org.bytedeco.pytorch.data.safetensors / data.gguf），
 * 再通过 load_weights_into_module 变成 nn.Module。
 */
#pragma once

// 实现（只参与 JNI 编译，JavaCPP Parser 看不到）。
#include "model_loader_impl.h"

#include <torch/csrc/jit/api/module.h>
#include <torch/nn/module.h>

#include <map>
#include <string>

namespace torch {
namespace loader {

// 加载 TorchScript 模型（.pt / .ptm）。
torch::jit::Module load_torchscript_module(const std::string& path);

// 加载 TorchScript 模型并放到指定设备（"cpu" / "mps" / "cuda:0"）。
torch::jit::Module load_torchscript_module(
    const std::string& path,
    const std::string& map_location);

// 把权重 / buffer 注册成一个 nn.Module（扁平参数名）。
torch::nn::Module load_weights_into_module(
    const std::map<std::string, at::Tensor>& weights,
    const std::map<std::string, at::Tensor>& buffers);

}  // namespace loader
}  // namespace torch
