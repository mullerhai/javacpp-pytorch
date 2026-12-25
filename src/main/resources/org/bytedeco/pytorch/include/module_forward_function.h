/*
 * eager 模块 forward 回调类型（ONNX 导出 / AOT 导出共用）。
 *
 * 单独放在一个头文件里，是因为：
 *   * onnx_export_java.h / aot_export_java.h 里的 typedef 需要被 JavaCPP
 *     Parser 看到（它会把 typedef 映射成 Java 侧的 FunctionPointer 子类）；
 *   * 对应的 *_impl.h 里 inline 实现的签名也要用到同一个类型。
 *
 * 为什么要这个回调：torch::nn::Module::forward(const Tensor&) 在 libtorch 里
 * 是<b>非虚</b>的 inline shim（转发到虚函数 forward_tensor），而
 * SequentialImpl / LinearImpl 等具体类型的 forward() 是<b>非虚</b>成员函数，
 * 没有覆写 forward_tensor。通过 torch::nn::Module& 无法正确分发到具体类型，
 * 必须由 Java 侧提供具体类型的 forward 回调。
 *
 * 由于 torch::jit::tracer::trace 使用线程局部 TracingState，Java 回调在
 * 同一线程内发出的 ATen 算子会被无缝记录进 trace 图。
 */
#pragma once

#include <torch/nn/module.h>

#include <functional>
#include <vector>

namespace torch {
namespace onnx {

/**
 * eager 模块的 forward 回调（Java 侧：ModuleForwardFunction）。
 *
 * 签名必须与 Java 侧 ModuleForwardFunction.call(@ByRef Module, @ByRef Tensor)
 * 生成的裸函数指针完全一致：
 *     at::Tensor (*)(torch::nn::Module&, at::Tensor&)
 *
 * 否则 JavaCPP 生成的 JNI 调用代码无法把它转换成 std::function：
 * std::function<at::Tensor(Module&, Tensor&)> 的构造要求可调用对象能以
 * (Module&, Tensor&) 调用；带 const 的版本则无法接受非 const 裸指针。
 *
 * 由于 JavaCPP 传进来的是裸函数指针（而不是 std::function 对象），
 * C++ 侧必须能通过隐式转换把它包成 std::function，因此这里的参数
 * 必须是非 const 引用。
 */
using ModuleForwardFunction =
    std::function<at::Tensor(torch::nn::Module&, at::Tensor&)>;

}  // namespace onnx

namespace onnx {

/**
 * eager 模块的「多输入」forward 回调（ONNX KV cache 导出用）。
 *
 * <p>★ 为什么需要它 ★</p>
 *
 * <p>KV cache 的 ONNX 图有 <b>N 个输入</b>：{@code input_ids} 加上
 * 每层的 past K/V。单张量回调只能表达一个输入。</p>
 *
 * <p>这里把多个输入展平成「一个 Tensor 向量」：Java 侧按固定顺序
 * 把张量摊平成一个列表传进来，回调再按同样的顺序还原成
 * {@code Tensor[]} 传给模型。trace 出来的图会有 N 个输入，
 * 顺序与传入顺序严格一致 —— 这正是 KV cache 图需要的。</p>
 *
 * <p>对应 Java 侧：
 * {@code org.bytedeco.pytorch.nn.ModuleMultiForwardFunction}</p>
 */
using ModuleMultiForwardFunction = std::function<at::Tensor(
    torch::nn::Module&, std::vector<at::Tensor>&)>;

}  // namespace onnx

namespace aot {

/** eager 模块的 forward 回调（Java 侧：ModuleForwardFunction）。 */
using ModuleForwardFunction =
    std::function<at::Tensor(torch::nn::Module&, at::Tensor&)>;

}  // namespace aot

namespace aoti {

/**
 * eager 模块的 forward 回调（Java 侧：ModuleForwardFunction）。
 *
 * 与 torch::onnx::ModuleForwardFunction / torch::aot::ModuleForwardFunction
 * 是同一个类型（std::function 的别名），这里单独起一个名字是为了让
 * aoti_export_java.h 不必依赖 onnx / aot 命名空间。
 */
using ModuleForwardFunction =
    std::function<at::Tensor(torch::nn::Module&, at::Tensor&)>;

/**
 * eager 模块的「多输入」forward 回调。
 *
 * 为什么需要它：推荐系统（recommend 包）里的模型大多不是单张量输入，
 * 而是 forward(Map<String, Tensor> sparse, Map<String, Tensor> dense) 这类
 * 结构化输入，单张量回调无法表达它们。
 *
 * 这里把多个输入展平成「一个 Tensor 向量」：Java 侧把 Map 里的各个
 * 张量按固定顺序摊平成一个列表传进来，回调再按同样的顺序还原成
 * Map 调用模型。C++ 侧 trace 出来的图会有 N 个输入，导出的 .pt2 包
 * 的 forward 也就有 N 个参数，与 Python 的 torch.export 对多输入模型
 * 的处理一致。
 *
 * 对应 Java 侧：org.bytedeco.pytorch.nn.ModuleMultiForwardFunction
 */
using ModuleMultiForwardFunction = std::function<at::Tensor(
    torch::nn::Module&, std::vector<at::Tensor>&)>;

}  // namespace aoti
}  // namespace torch
