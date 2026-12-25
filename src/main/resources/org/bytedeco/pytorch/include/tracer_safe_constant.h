/*
 * ★ tracer 安全的常量张量构造 ★
 *
 * 背景（一个非常隐蔽、影响面极大的 bug）
 * ------------------------------------
 * Java 侧用 {@code torch.tensor(float[])} 造张量时，JavaCPP 绑定走的是
 * {@code at::tensor(at::ArrayRef<float>)}。这个函数的实现是：
 *
 *     Tensor result = at::detail::empty_cpu(values.size(), ...);  // dispatched
 *     result.copy_(at::from_blob(values.data(), ...));            // 内存直拷
 *     return result;
 *
 * 关键点有两个：
 *   1) {@code empty_cpu} 走 <b>dispatcher</b>，所以在 tracer 语境下会被
 *      <b>记录成 {@code aten::empty}</b> 节点；
 *   2) 随后的 {@code copy_} 是「从 blob 拷到已有张量」的快路径，
 *      <b>不经过 dispatcher</b>，所以 tracer <b>看不到</b>这次拷贝。
 *
 * 结果：trace 出来的图里只剩
 *
 *     %9  = aten::empty([4096], dtype=float)      ← 未初始化内存
 *     %12 = aten::reshape(%9, [64, 64])
 *     %25 = aten::linear(%22, %12, %18)
 *
 * <b>权重的内容完全没有进图</b>。运行期 {@code aten::empty} 返回的是
 * 上一页的残留内存，于是：
 *   * 同一段代码两次运行结果不同（2.168 / 0.020）；
 *   * 前 16 字节常被清零（典型的 freelist 元数据覆盖）；
 *   * 与 eager 的数值差异可达 O(1)，完全不可预测。
 *
 * Python 侧没有这个问题，因为 {@code torch.tensor([...])} 在 Python 绑定里
 * 走的是「先构造 TensorImpl 再 lift」的路径，tracer 会把它记成
 * {@code prim::Constant[value= 1 2 3 4]}（数据完整）。
 *
 * 修法
 * ----
 * 用<b>不经过 dispatcher</b> 的 {@code at::detail::empty_cpu} 分配内存，
 * 再用 {@code memcpy} 直接写内容。这样：
 *   * 没有 {@code aten::empty} 节点；
 *   * tracer 会把结果记成带数据的 {@code prim::Constant}。
 *
 * 已用 {@code scripts/cpp_trace_tensor_factory.cpp} 在 C++ 层验证过 4 条路径：
 *   A) at::tensor(ArrayRef<float>)        → aten::empty（内容丢失）★ 当前 bug
 *   B) at::detail::empty_cpu + memcpy     → prim::Constant（内容完整）✓
 *   C) 张量在 trace 之外创建              → prim::Constant（内容完整）✓
 *   D) at::from_blob + clone              → prim::Constant（内容完整）✓
 *
 * 本文件给 Java 侧提供统一的入口。
 */
#pragma once

#include <ATen/EmptyTensor.h>
#include <ATen/core/Tensor.h>
#include <c10/core/Allocator.h>
#include <c10/core/ScalarType.h>

#include <cstring>
#include <string>
#include <vector>

namespace torch {
namespace onnx {

namespace detail {

/**
 * 在 CPU 上分配一个未初始化的张量（<b>不经过 dispatcher</b>）。
 *
 * <p>device 必须是 cpu / mps / cuda 之外的 CPU —— 其它设备请用
 * {@link detail::constant_tensor_on_device}。</p>
 */
inline at::Tensor constant_tensor_cpu(
    at::IntArrayRef sizes,
    at::ScalarType dtype,
    const void* data,
    size_t nbytes) {
    at::Tensor t = at::detail::empty_cpu(sizes, dtype);
    if (data != nullptr && nbytes > 0) {
        std::memcpy(t.data_ptr(), data, nbytes);
    }
    return t;
}

/**
 * 按元素个数与形状创建常量张量（float32）。
 *
 * <p>形状为空时按一维（{@code sizes = {n}}）处理。</p>
 */
inline at::Tensor constant_f32(
    const std::vector<int64_t>& sizes,
    const float* data,
    int64_t count) {
    std::vector<int64_t> shape = sizes;
    if (shape.empty()) shape.push_back(count);
    return constant_tensor_cpu(shape, at::kFloat, data,
                                static_cast<size_t>(count) * sizeof(float));
}

inline at::Tensor constant_i64(
    const std::vector<int64_t>& sizes,
    const int64_t* data,
    int64_t count) {
    std::vector<int64_t> shape = sizes;
    if (shape.empty()) shape.push_back(count);
    return constant_tensor_cpu(shape, at::kLong, data,
                                static_cast<size_t>(count) * sizeof(int64_t));
}

inline at::Tensor constant_i32(
    const std::vector<int64_t>& sizes,
    const int32_t* data,
    int64_t count) {
    std::vector<int64_t> shape = sizes;
    if (shape.empty()) shape.push_back(count);
    return constant_tensor_cpu(shape, at::kInt, data,
                                static_cast<size_t>(count) * sizeof(int32_t));
}

inline at::Tensor constant_f64(
    const std::vector<int64_t>& sizes,
    const double* data,
    int64_t count) {
    std::vector<int64_t> shape = sizes;
    if (shape.empty()) shape.push_back(count);
    return constant_tensor_cpu(shape, at::kDouble, data,
                                static_cast<size_t>(count) * sizeof(double));
}

inline at::Tensor constant_bool(
    const std::vector<int64_t>& sizes,
    const bool* data,
    int64_t count) {
    std::vector<int64_t> shape = sizes;
    if (shape.empty()) shape.push_back(count);
    return constant_tensor_cpu(shape, at::kBool, data,
                                static_cast<size_t>(count) * sizeof(bool));
}

}  // namespace detail
}  // namespace onnx
}  // namespace torch
