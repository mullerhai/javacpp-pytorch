/*
 * 纯 C++ 模型加载器（不依赖 Python / CPython / libtorch_python）。
 *
 * 支持把下列模型文件加载成 torch::nn::Module 或 torch::jit::Module：
 *
 *   1. TorchScript 归档（.pt）      —— torch::jit::load
 *   2. TorchScript 移动端（.ptm）   —— torch::jit::load + mobile
 *   3. safetensors + config.json    —— 纯权重，需要 config 描述结构
 *   4. GGUF                          —— llama.cpp 权重容器
 *
 * 对应 Python 侧的等价物：
 *   torch.jit.load / torch.jit.load_mobile
 *   safetensors.torch.load_file + transformers.AutoModel.from_pretrained
 *   gguf 读取器
 */
#pragma once

#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/serialization/import.h>
#include <torch/nn/module.h>

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch {
namespace loader {

// ---------------------------------------------------------------------------
// TorchScript
// ---------------------------------------------------------------------------

/**
 * 加载 TorchScript 模型（.pt / .ptm）。
 *
 * @param path      模型文件路径
 * @param map_location 设备名（"cpu" / "mps" / "cuda:0"），空表示不指定
 */
inline torch::jit::Module load_torchscript(
    const std::string& path,
    const std::string& map_location = "") {
    if (map_location.empty()) {
        return torch::jit::load(path);
    }
    // Python 允许 "cuda" / "cuda:0" / "cpu" 等，这里直接交给 torch::Device。
    return torch::jit::load(path, torch::Device(map_location));
}

inline torch::jit::Module load_torchscript_module(
    const std::string& path) {
    return load_torchscript(path);
}

inline torch::jit::Module load_torchscript_module(
    const std::string& path,
    const std::string& map_location) {
    return load_torchscript(path, map_location);
}

// ---------------------------------------------------------------------------
// safetensors / GGUF -> nn.Module
// ---------------------------------------------------------------------------

/**
 * 用一组权重张量构造一个 torch::nn::Module。
 *
 * 所有权重以「扁平名」（如 "0.weight"）注册成该模块的参数，
 * 因此调用方可以用 named_parameters() 取回，也方便再导出。
 *
 * 注意：{@code torch::nn::Module::register_parameter} 要求参数名是合法的
 * C++ 标识符，不能含 '.'（TorchScript / safetensors 的嵌套名字用 '.' 分隔）。
 * 这里把 '.' 换成 '_'，保证扁平权重能被安全注册。
 */
inline std::string sanitize_param_name(const std::string& name) {
    std::string out = name;
    for (size_t i = 0; i < out.size(); i++) {
        char c = out[i];
        if (c == '.') {
            out[i] = '_';
        } else if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                     (c >= '0' && c <= '9') || c == '_')) {
            out[i] = '_';
        }
    }
    // 标识符不能以数字开头。
    if (!out.empty() && out[0] >= '0' && out[0] <= '9') {
        out.insert(out.begin(), '_');
    }
    return out;
}

inline torch::nn::Module load_weights_into_module(
    const std::map<std::string, at::Tensor>& weights,
    const std::map<std::string, at::Tensor>& buffers) {
    torch::nn::Module module;
    for (const auto& kv : weights) {
        module.register_parameter(sanitize_param_name(kv.first), kv.second, /*is_buffer=*/false);
    }
    for (const auto& kv : buffers) {
        module.register_buffer(sanitize_param_name(kv.first), kv.second);
    }
    return module;
}

// Java 侧传进来的是 std::unordered_map<std::string, at::Tensor>，
// 这里提供一个重载。
inline torch::nn::Module load_weights_into_module(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::unordered_map<std::string, at::Tensor>& buffers) {
    torch::nn::Module module;
    for (const auto& kv : weights) {
        module.register_parameter(sanitize_param_name(kv.first), kv.second, /*is_buffer=*/false);
    }
    for (const auto& kv : buffers) {
        module.register_buffer(sanitize_param_name(kv.first), kv.second);
    }
    return module;
}

/**
 * 把 TorchScript 模块「拍平」成权重映射 + 配置，
 * 用于转换成 safetensors / GGUF 等纯权重格式。
 */
inline void collect_module_weights(
    const torch::jit::Module& module,
    std::map<std::string, at::Tensor>* weights,
    std::map<std::string, at::Tensor>* buffers) {
    if (weights) {
        for (const auto& named : module.named_parameters(/*recurse=*/true)) {
            (*weights)[named.name] = named.value;
        }
    }
    if (buffers) {
        for (const auto& named : module.named_buffers(/*recurse=*/true)) {
            (*buffers)[named.name] = named.value;
        }
    }
}

inline void collect_module_weights(
    torch::nn::Module& module,
    std::map<std::string, at::Tensor>* weights,
    std::map<std::string, at::Tensor>* buffers) {
    if (weights) {
        for (const auto& item : module.named_parameters(/*recurse=*/true)) {
            (*weights)[item.key()] = item.value();
        }
    }
    if (buffers) {
        for (const auto& item : module.named_buffers(/*recurse=*/true)) {
            (*buffers)[item.key()] = item.value();
        }
    }
}

}  // namespace loader
}  // namespace torch
