/*
 * 纯 C++ AOT 导出的实现细节（只参与 JNI 编译，不参与 JavaCPP 解析）。
 */
#pragma once

// ModuleForwardFunction typedef（见 module_forward_function.h）。
#include "module_forward_function.h"

// 本文件需要 AOTDevice 枚举（aot_export_java.h 里声明）。
// 用 #pragma once 保护后，两种包含顺序都安全：
//   1) 先 aot_export_java.h：其末尾 include 本文件 -> 本文件再 include
//      aot_export_java.h 被跳过（已在处理中），枚举已可见。
//   2) 先本文件：include aot_export_java.h -> 其末尾 include 本文件被跳过
//      -> 本文件继续输出实现。
#include "aot_export_java.h"

#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/serialization/import.h>
#include <torch/csrc/jit/serialization/export.h>
#include <torch/nn/module.h>

// 从 trace 图构造 TorchScript 模块的公共实现（与 ONNX 导出共用）。
#include "jit_module_from_graph.h"

#include <cstdint>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace torch {
namespace aot {

namespace detail {

// 把参数与 buffer 原地 detach，避免 tracer 报错。
inline void detach_parameters(torch::nn::Module& module) {
    for (const auto& item : module.named_parameters(/*recurse=*/true)) {
        at::Tensor v = item.value();
        v.set_requires_grad(false);
    }
    for (const auto& item : module.named_buffers(/*recurse=*/true)) {
        at::Tensor v = item.value();
        v.set_requires_grad(false);
    }
}

// trace 一个 eager 模块，返回 TorchScript 图。
//
// forward_fn 与 ONNX 导出用的是同一个机制：torch::nn::Module 基类的
// forward() 是非虚 shim，必须由 Java 侧提供具体类型的 forward 回调，
// 否则会落到默认的 forward_tensor() 并抛异常。
inline std::shared_ptr<torch::jit::Graph> trace_graph(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const ModuleForwardFunction& forward_fn) {
    if (example_inputs.empty()) {
        throw std::runtime_error(
            "AOT 导出：导出 torch::nn::Module 至少需要一个示例输入");
    }
    if (!forward_fn) {
        throw std::runtime_error(
            "AOT 导出：缺少 forward 回调（Java 侧未提供 ModuleForwardFunction）");
    }
    detach_parameters(module);

    torch::jit::Stack inputs;
    for (const at::Tensor& t : example_inputs) {
        inputs.push_back(t.detach());
    }

    auto traced = torch::jit::tracer::trace(
        inputs,
        [&module, &forward_fn](torch::jit::Stack stack) -> torch::jit::Stack {
            std::vector<at::Tensor> tensors;
            for (const auto& iv : stack) {
                tensors.push_back(iv.toTensor());
            }
            if (tensors.size() != 1) {
                throw std::runtime_error(
                    "AOT 导出：trace torch::nn::Module 时目前只支持单输入 forward()");
            }
            torch::jit::Stack out_stack;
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
}

// 由图构造一个 torch::jit::Module，forward 方法名固定为 "forward"。
//
// 注意：不能简单地 create_function + addMethod。forward 作为「方法」被调用时，
// libtorch 会隐式压入 self（模块自身），所以图与 schema 的第一个参数
// 必须是 self，否则 Python 端 torch.jit.load 后调用会报
//   "Expected a value of type 'Tensor' for argument 'mat1'
//    but instead found type '__torch__.AOTModule'"。
inline torch::jit::Module graph_to_jit_module(
    std::shared_ptr<torch::jit::Graph> graph) {
    return torch::onnx::detail::build_jit_module_from_graph(
        graph, "AOTModule");
}

// 把模块移动到目标设备。
inline void move_to_device(torch::jit::Module& module, AOTDevice device) {
    at::DeviceType t = to_device_type(device);
    // 不可用的后端直接跳过（例如在没有 CUDA 的机器上导出 cuda 模型）。
    if (t == at::kCUDA && !at::hasCUDA()) return;
    if (t == at::kMPS && !at::hasMPS()) return;
    module.to(at::Device(t, 0));
}

/**
 * 在 <b>trace 之前</b>把 eager 模块与示例输入移动到目标设备。
 *
 * <p>为什么必须在 trace 之前：trace 之后参数就变成图里的
 * {@code prim::Constant} 节点，{@code module.to()} 再也改不动它们 ——
 * 那样导出的 .pt2 里常量仍然在 CPU 上，跑到 MPS / CUDA 上就会因为
 * device 不一致而失败。
 *
 * <p>后端不可用时<b>抛异常</b>而不是静默跳过：静默跳过会让用户以为
 * 导出到了 GPU，结果包在加载时才报错，非常难排查。
 */
inline void move_module_to_device(
    torch::nn::Module& module,
    std::vector<at::Tensor>& example_inputs,
    AOTDevice device) {
    at::DeviceType t = to_device_type(device);
    if (t == at::kCUDA && !at::hasCUDA()) {
        throw std::runtime_error(
            "AOT 导出：目标设备是 cuda，但当前 libtorch 未编译 CUDA 支持"
            "（at::hasCUDA() == false）");
    }
    if (t == at::kMPS && !at::hasMPS()) {
        throw std::runtime_error(
            "AOT 导出：目标设备是 mps，但当前 libtorch 未编译 MPS 支持"
            "（at::hasMPS() == false）");
    }
    if (t == at::kCPU) {
        return;  // CPU 本来就是默认位置
    }
    at::Device dev(t, 0);
    module.to(dev);
    for (size_t i = 0; i < example_inputs.size(); ++i) {
        example_inputs[i] = example_inputs[i].to(dev);
    }
}

// 保存到文件。mobile=true 用移动端格式，否则用标准归档格式。
inline int64_t save_to_file(
    torch::jit::Module& module,
    const std::string& path,
    bool mobile,
    bool debug_info) {
    if (mobile) {
        module._save_for_mobile(path, {}, debug_info, /*use_flatbuffer=*/false);
    } else {
        module.save(path, {});
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.good()) {
        throw std::runtime_error("AOT 导出：写文件失败 " + path);
    }
    return static_cast<int64_t>(in.tellg());
}

}  // namespace detail

inline AOTDevice parse_aot_device(const std::string& name) {
    std::string n;
    for (char c : name) n.push_back(static_cast<char>(::tolower(c)));
    // 去掉 ":0" 这样的下标后缀。
    size_t colon = n.find(':');
    if (colon != std::string::npos) n = n.substr(0, colon);
    if (n == "cpu") return AOTDevice::CPU;
    if (n == "mps" || n == "metal") return AOTDevice::MPS;
    if (n == "cuda" || n == "gpu" || n == "nvidia") return AOTDevice::CUDA;
    if (n == "xpu") return AOTDevice::XPU;
    if (n == "mpi") return AOTDevice::MPI;
    if (n == "gloo") return AOTDevice::GLOO;
    if (n == "nccl") return AOTDevice::NCCL;
    throw std::runtime_error("AOT 导出：不支持的设备 '" + name + "'");
}

inline c10::DeviceType to_device_type(AOTDevice device) {
    switch (device) {
        case AOTDevice::MPS: return at::kMPS;
        case AOTDevice::CUDA:
        case AOTDevice::NCCL: return at::kCUDA;  // NCCL 跑在 CUDA 张量上
        case AOTDevice::XPU: return at::kXPU;
        case AOTDevice::MPI:
        case AOTDevice::GLOO:
        case AOTDevice::CPU:
        default: return at::kCPU;  // MPI / GLOO 用 CPU 张量 + 进程间通信
    }
}

/** 设备的规范名字（用于 AOTI_DEVICE_KEY）。 */
inline std::string aot_device_name(AOTDevice device) {
    switch (device) {
        case AOTDevice::MPS: return "mps";
        case AOTDevice::CUDA:
        case AOTDevice::NCCL: return "cuda";
        case AOTDevice::XPU: return "xpu";
        case AOTDevice::MPI:
        case AOTDevice::GLOO:
        case AOTDevice::CPU:
        default: return "cpu";
    }
}

inline torch::jit::Module trace_nn_module_to_jit(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs_in,
    const std::string& device_name,
    const ModuleForwardFunction& forward_fn) {
    AOTDevice device = parse_aot_device(device_name);
    // 先把模块与示例输入移到目标设备（必须在 trace 之前 —— trace 之后
    // 参数就变成图里的 prim::Constant 节点，module.to() 不再起作用）。
    std::vector<at::Tensor> example_inputs = example_inputs_in;
    detail::move_module_to_device(module, example_inputs, device);
    auto graph = detail::trace_graph(module, example_inputs, forward_fn);
    auto jit_module = detail::graph_to_jit_module(graph);
    detail::move_to_device(jit_module, device);
    return jit_module;
}

inline int64_t export_nn_module_to_aot(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& path,
    const std::string& device_name,
    bool freeze,
    bool optimize,
    bool mobile,
    bool debug_info,
    const ModuleForwardFunction& forward_fn) {
    auto jit_module = trace_nn_module_to_jit(
        module, example_inputs, device_name, forward_fn);
    return export_jit_module_to_aot(
        jit_module, path, device_name, freeze, optimize, mobile, debug_info);
}

inline int64_t export_jit_module_to_aot(
    const torch::jit::Module& module,
    const std::string& path,
    const std::string& device_name,
    bool freeze,
    bool optimize,
    bool mobile,
    bool debug_info) {
    AOTDevice device = parse_aot_device(device_name);
    torch::jit::Module m = module;
    detail::move_to_device(m, device);

    if (freeze) {
        // torch.jit.freeze：把参数/buffer 常量化，产物体积更小、推理更快。
        m = torch::jit::freeze(m, /*preserved_attrs=*/std::nullopt,
                               /*optimize_numerics=*/true);
    }
    if (optimize) {
        // torch.jit.optimize_for_inference：常量折叠 + 算子融合。
        m = torch::jit::optimize_for_inference(m);
    }
    return detail::save_to_file(m, path, mobile, debug_info);
}

inline torch::jit::Module load_aot_module(const std::string& path) {
    return torch::jit::load(path);
}

}  // namespace aot
}  // namespace torch
