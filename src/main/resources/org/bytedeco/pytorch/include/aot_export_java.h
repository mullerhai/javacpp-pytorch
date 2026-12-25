/*
 * 纯 C++ AOT / Ahead-Of-Time 模型导出（不依赖 Python / CPython）。
 *
 * 与 Python 版 torch.export(...).save(...) / torch.jit.save(...) 的对应关系：
 *   * torch::jit::freeze()             == torch.jit.freeze()
 *   * torch::jit::optimize_for_inference() == torch.jit.optimize_for_inference()
 *   * Module::_save_for_mobile()       == torch.jit.save(..., _extra_files=...)
 *   * Module::save()                   == torch.jit.save()
 *
 * AOT（Ahead-Of-Time）产物有两种：
 *   1. TorchScript 移动端格式（.ptm）—— 由 freeze + _save_for_mobile 得到，
 *      Python 侧可以用 torch.jit.load(path) 直接加载验证。
 *   2. 标准 TorchScript 归档（.pt）—— 由 freeze + save 得到，
 *      Python 侧同样用 torch.jit.load 加载。
 *
 * 设备支持：cpu / mps / cuda / mpi，通过 at::DeviceType 分派。
 */
#pragma once

// eager 模块 forward 回调类型的 typedef（JavaCPP 通过它映射到 Java 侧的
// ModuleForwardFunction）。
#include "module_forward_function.h"

#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/runtime/symbolic_script.h>
#include <torch/csrc/jit/serialization/export.h>
#include <torch/nn/module.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace torch {
namespace aot {

/** 设备类型。
 *
 * 注意区分两类：
 *   * <b>硬件设备</b>（CPU / MPS / CUDA / XPU）—— 张量实际跑在哪；
 *   * <b>分布式后端</b>（MPI / GLOO / NCCL）—— 只决定进程间通信方式，
 *     不改变张量所在设备。GLOO 与 MPI 跑在 CPU 张量上，NCCL 需要 CUDA。
 */
enum class AOTDevice : int32_t {
    CPU = 0,
    MPS = 1,
    CUDA = 2,
    MPI = 3,
    XPU = 4,
    GLOO = 5,
    NCCL = 6,
};

/** 把 "cpu" / "mps" / "cuda" / "xpu" / "mpi" / "gloo" / "nccl" 解析成 AOTDevice。 */
AOTDevice parse_aot_device(const std::string& name);

/** AOTDevice -> at::DeviceType。 */
c10::DeviceType to_device_type(AOTDevice device);

/** AOTDevice -> 规范名字。 */
std::string aot_device_name(AOTDevice device);

/**
 * 把 eager 模块 trace 成 TorchScript 模块（不做 freeze）。
 *
 * forward_fn 用于解决 torch::nn::Module 基类 forward() 是非虚 shim 的问题：
 * 必须由 Java 侧提供具体类型（SequentialImpl / LinearImpl ...）的 forward。
 */
torch::jit::Module trace_nn_module_to_jit(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& device_name,
    const ModuleForwardFunction& forward_fn);

/**
 * 导出 AOT 模型到文件。
 *
 * @param module       eager 模块（会被 trace）
 * @param example_inputs 示例输入（用于 trace）
 * @param path         输出文件路径
 * @param device_name  目标设备："cpu" / "mps" / "cuda" / "mpi"
 * @param freeze       是否冻结参数（torch.jit.freeze）
 * @param optimize     是否做推理优化（torch.jit.optimize_for_inference）
 * @param mobile       true 输出移动端格式（_save_for_mobile），false 用标准 save
 * @param debug_info   是否保留调试信息
 * @param forward_fn   Java 侧的具体类型 forward 回调
 * @return 写入的字节数
 */
int64_t export_nn_module_to_aot(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& path,
    const std::string& device_name,
    bool freeze,
    bool optimize,
    bool mobile,
    bool debug_info,
    const ModuleForwardFunction& forward_fn);

/**
 * 导出 TorchScript 模块到 AOT 文件。
 */
int64_t export_jit_module_to_aot(
    const torch::jit::Module& module,
    const std::string& path,
    const std::string& device_name,
    bool freeze,
    bool optimize,
    bool mobile,
    bool debug_info);

/**
 * 加载 AOT / TorchScript 模型文件，返回 torch::jit::Module。
 */
torch::jit::Module load_aot_module(const std::string& path);

// 关键：必须在所有声明之后包含实现头。JavaCPP 生成的 jnitorch.cpp
// 只会展开本文件，若不包含 aot_export_impl.h，export_nn_module_to_aot /
// export_jit_module_to_aot / load_aot_module 的 inline 定义就进不了
// JNI 编译单元，链接期符号缺失，运行期跳转到 pc=0x0 直接 SIGSEGV。
//
// 注意：实现头不能反向 include 本文件（否则 AOTDevice 枚举还没声明
// 就被使用），所以声明在前、实现头在文件末尾引入。
//
// 重要：这个 #include 必须位于所有 namespace 之外！如果放在
// `namespace torch { namespace aot {` 内部，实现文件里的 `namespace torch {`
// 会变成嵌套的 `torch::aot::torch`，从而让 `torch::nn::Module` /
// `torch::jit::Module` 全部解析失败。
}  // namespace aot
}  // namespace torch

#include "aot_export_impl.h"
