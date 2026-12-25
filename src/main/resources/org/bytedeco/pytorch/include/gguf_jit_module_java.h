/*
 * GGUF -> TorchScript 模块的 JavaCPP 可见声明（纯 C++，不依赖 Python）。
 *
 * 对应 Python 侧没有直接等价物；这里提供的是：
 *   llama.cpp 的 gguf -> torch.jit.Module（带 forward 的完整计算图）
 *
 * 说明：JavaCPP Parser 只解析本文件里的 C++ 声明，
 * 命名空间由 namespace 块推导（torch::gguf），
 * 实现（inline 函数体）放在 gguf_jit_module.h 里，Parser 不展开 #include。
 */
#pragma once

#include <torch/csrc/jit/api/module.h>
#include <torch/nn/module.h>

#include <map>
#include <string>

namespace torch {
namespace gguf {

/**
 * 从 GGUF 权重与元数据构造 TorchScript 模块（带 forward 方法）。
 *
 * @param weights    GGUF 张量（名字 -> Tensor）
 * @param kv         GGUF 元数据（键 -> 字符串形式）
 * @param class_name TorchScript 类名
 */
torch::jit::Module build_gguf_jit_module(
    const std::map<std::string, at::Tensor>& weights,
    const std::map<std::string, std::string>& kv,
    const std::string& class_name);

}  // namespace gguf
}  // namespace torch
