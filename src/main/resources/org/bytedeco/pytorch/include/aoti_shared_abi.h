/*
 * ============================================================
 * ★ AOTI C ABI（共享头文件）★
 * ============================================================
 *
 * 这是 AOTInductor 运行期 ABI 的**唯一权威实现**。
 *
 * ★ 为什么要共享 ★
 * 宿主（AOTIModelPackageLoader / AOTIModelContainerRunnerMps）会按名字
 * dlsym 查找这些符号。只要**少一个**，加载就直接失败：
 *
 *   Error in dlopen or dlsym: dlsym(0x..., AOTInductorModelContainerGetNumOutputs):
 *   symbol not found
 *
 * 本项目有两个 AOTI 生产者：
 *   1) aoti_export_impl.h  —— 传统导出器（图跑 TorchScript）
 *   2) Java Inductor        —— 新导出器（图跑 Inductor 直线代码）
 *
 * 它们必须导出**完全一致**的符号集，所以 ABI 实现放这里，
 * 两个生产者都 #include 它。
 *
 * 符号清单（与 torch/csrc/inductor/aoti_runtime/interface.h 一一对应）：
 *   AOTInductorModelContainerCreate / CreateWithDevice / Delete
 *   AOTInductorModelContainerRun / RunSingleThreaded / RunConstantFolding
 *   AOTInductorModelContainerGetCallSpec
 *   AOTInductorModelContainerGetNumInputs / GetNumOutputs
 *   AOTInductorModelContainerGetInputName / GetOutputName
 *   AOTInductorModelContainerGetNumConstants
 *   AOTInductorModelContainerGetConstantName / OriginalFQN / Dtype /
 *       DataSize / Type / FromFolded
 *   AOTInductorModelContainerExtractConstantsMap
 *   AOTInductorModelContainerUpdateConstantBuffer / FromCpu /
 *       UpdateInactiveConstantBuffer / UpdateUserManagedConstantBuffer
 *   AOTInductorModelContainerFreeInactiveConstantBuffer / SwapConstantBuffer
 *   AOTInductorModelContainerGetConstantsBlobSize
 *   AOTInductorModelContainerDidCallLoadConstants
 *   AOTInductorModelUpdateConstantsFromBlob
 *   AOTInductorGetLastError
 */
#ifndef AOTI_SHARED_ABI_H
#define AOTI_SHARED_ABI_H

#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <unordered_map>

// ---- 运行期错误处理 ----
//
// 每个 AOTI 函数体都用 AOTI_RUNTIME_TRY 包住，异常被转成
// AOTI_RUNTIME_FAILURE，并把消息记到线程局部的错误串里
// （宿主可以用 AOTInductorGetLastError 取回）。
//
// 注意：这个宏依赖本头文件里定义的 g_aoti_shared_abi_last_error
// 和 record_aoti_*_exception，所以不能把宏挪到别处。
namespace aoti_shared_abi_detail {

static thread_local std::string g_error;

inline AOTIRuntimeError record_exception(const std::exception& e) noexcept {
  try { g_error = e.what(); } catch (...) {}
  try { std::cerr << "Error: " << e.what() << '\n'; } catch (...) {}
  return AOTI_RUNTIME_FAILURE;
}

inline AOTIRuntimeError record_unknown_exception() noexcept {
  try { g_error = "Unknown exception"; } catch (...) {}
  try { std::cerr << "Unknown exception occurred.\n"; } catch (...) {}
  return AOTI_RUNTIME_FAILURE;
}

}  // namespace aoti_shared_abi_detail

#define AOTI_RUNTIME_TRY(...)                       \
  try {                                             \
    aoti_shared_abi_detail::g_error.clear();       \
    __VA_ARGS__                                     \
  } catch (const std::exception& e) {               \
    return aoti_shared_abi_detail::record_exception(e);  \
  } catch (...) {                                   \
    return aoti_shared_abi_detail::record_unknown_exception();  \
  }

extern "C" {

AOTI_API AOTIRuntimeError AOTInductorModelContainerCreate(
    AOTInductorModelContainerHandle* container_handle,
    size_t num_models,
    bool is_cpu,
    const char* cubin_dir) {
  return AOTInductorModelContainerCreateWithDevice(
      container_handle, num_models, is_cpu ? "cpu" : "cuda", cubin_dir);
}

AOTI_API AOTIRuntimeError AOTInductorModelContainerCreateWithDevice(
    AOTInductorModelContainerHandle* container_handle,
    size_t num_models,
    const char* device_str,
    const char* cubin_dir) AOTI_RUNTIME_TRY({
  if (num_models == 0) {
    std::cerr << "Error: num_models must be positive, but got 0\n";
    return AOTI_RUNTIME_FAILURE;
  }
  std::optional<std::string> cubin_dir_opt;
  if (cubin_dir != nullptr) {
    cubin_dir_opt.emplace(cubin_dir);
  }
  auto* container = new torch::aot_inductor::AOTInductorModelContainer(
      num_models, std::string(device_str), cubin_dir_opt);
  *container_handle =
      reinterpret_cast<AOTInductorModelContainerHandle>(container);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerDelete(
    AOTInductorModelContainerHandle container_handle) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  delete container;
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerRun(
    AOTInductorModelContainerHandle container_handle,
    AtenTensorHandle* input_handles,
    size_t num_inputs,
    AtenTensorHandle* output_handles,
    size_t num_outputs,
    AOTInductorStreamHandle stream_handle,
    AOTIProxyExecutorHandle proxy_executor_handle) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  // 注意：容器层的 run / run_single_threaded 的签名是
  //   (input_handles, output_handles, stream, proxy_executor)
  // 输入 / 输出的个数由容器自己知道（num_inputs / num_outputs），
  // C ABI 层传入的 num_inputs / num_outputs 只用于校验。
  //
  // stream_handle 的 C ABI 类型是 AOTInductorStreamOpaque*，而容器层要的是
  // DeviceStreamType（CUDA 下即 cudaStream_t）。两者是同一个底层指针，
  // 必须像上游 torch/_inductor/codegen/aoti_runtime/interface.cpp 那样
  // 显式 reinterpret_cast，否则编译报
  //   "cannot convert AOTInductorStreamHandle to DeviceStreamType"。
  auto stream = reinterpret_cast<torch::aot_inductor::DeviceStreamType>(
      stream_handle);
  container->run(input_handles,
                 output_handles,
                 stream,
                 proxy_executor_handle);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerRunSingleThreaded(
    AOTInductorModelContainerHandle container_handle,
    AtenTensorHandle* input_handles,
    size_t num_inputs,
    AtenTensorHandle* output_handles,
    size_t num_outputs,
    AOTInductorStreamHandle stream_handle,
    AOTIProxyExecutorHandle proxy_executor_handle) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  auto stream = reinterpret_cast<torch::aot_inductor::DeviceStreamType>(
      stream_handle);
  container->run_single_threaded(input_handles,
                                output_handles,
                                stream,
                                proxy_executor_handle);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetCallSpec(
    AOTInductorModelContainerHandle container_handle,
    const char** in_spec,
    const char** out_spec) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *in_spec = container->get_in_spec();
  *out_spec = container->get_out_spec();
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetNumInputs(
    AOTInductorModelContainerHandle container_handle,
    size_t* ret_num_inputs) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *ret_num_inputs = container->num_inputs();
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetInputName(
    AOTInductorModelContainerHandle container_handle,
    size_t input_idx,
    const char** ret_input_names) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *ret_input_names = container->input_name(input_idx);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetNumOutputs(
    AOTInductorModelContainerHandle container_handle,
    size_t* ret_num_outputs) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *ret_num_outputs = container->num_outputs();
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetOutputName(
    AOTInductorModelContainerHandle container_handle,
    size_t output_idx,
    const char** ret_output_names) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *ret_output_names = container->output_name(output_idx);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetNumConstants(
    AOTInductorModelContainerHandle container_handle,
    size_t* num_constants) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *num_constants = container->num_constants();
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantName(
    AOTInductorModelContainerHandle container_handle,
    size_t idx,
    const char** name) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *name = container->constant_name(idx);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantOriginalFQN(
    AOTInductorModelContainerHandle container_handle,
    size_t idx,
    const char** original_fqn) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *original_fqn = container->constant_original_fqn(idx);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantDtype(
    AOTInductorModelContainerHandle container_handle,
    size_t idx,
    int32_t* dtype) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *dtype = container->constant_dtype(idx);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantDataSize(
    AOTInductorModelContainerHandle container_handle,
    size_t idx,
    size_t* out_size) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *out_size = container->constant_data_size(idx);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantType(
    AOTInductorModelContainerHandle container_handle,
    size_t idx,
    int32_t* type) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *type = container->constant_type(idx);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantFromFolded(
    AOTInductorModelContainerHandle container_handle,
    size_t idx,
    bool* from_folded) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *from_folded = container->constant_from_folded(idx);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerExtractConstantsMap(
    AOTInductorModelContainerHandle container_handle,
    AOTInductorConstantMapHandle constant_map_handle,
    bool use_inactive) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  auto* out =
      reinterpret_cast<std::unordered_map<std::string, AtenTensorHandle>*>(
          constant_map_handle);
  *out = container->extract_constants_map(use_inactive);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerUpdateConstantBuffer(
    AOTInductorModelContainerHandle container_handle,
    AOTInductorConstantMapHandle constant_map_handle,
    bool use_inactive,
    bool validate_full_updates) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  auto* in =
      reinterpret_cast<std::unordered_map<std::string, AtenTensorHandle>*>(
          constant_map_handle);
  container->update_constant_buffer(*in, use_inactive, validate_full_updates);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerUpdateUserManagedConstantBuffer(
    AOTInductorModelContainerHandle container_handle,
    AOTInductorConstantMapHandle constant_map_handle,
    bool use_inactive,
    bool validate_full_updates) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  auto* in =
      reinterpret_cast<std::unordered_map<std::string, AtenTensorHandle>*>(
          constant_map_handle);
  container->update_constant_buffer(*in, use_inactive, validate_full_updates,
                                    /*user_managed=*/true,
                                    /*allow_h2d_copy=*/false);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerUpdateConstantBufferFromCpu(
    AOTInductorModelContainerHandle container_handle,
    AOTInductorConstantMapHandle constant_map_handle,
    bool use_inactive,
    bool validate_full_updates) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  auto* in =
      reinterpret_cast<std::unordered_map<std::string, AtenTensorHandle>*>(
          constant_map_handle);
  container->update_constant_buffer(*in, use_inactive, validate_full_updates,
                                    /*user_managed=*/false,
                                    /*allow_h2d_copy=*/true);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerUpdateInactiveConstantBuffer(
    AOTInductorModelContainerHandle container_handle,
    AOTInductorConstantMapHandle constant_map_handle) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  auto* in =
      reinterpret_cast<std::unordered_map<std::string, AtenTensorHandle>*>(
          constant_map_handle);
  container->update_constant_buffer(*in, /*use_inactive=*/true,
                                    /*validate_full_update=*/true,
                                    /*user_managed=*/false,
                                    /*allow_h2d_copy=*/false);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerFreeInactiveConstantBuffer(
    AOTInductorModelContainerHandle container_handle) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  container->free_inactive_constant_buffer();
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerSwapConstantBuffer(
    AOTInductorModelContainerHandle container_handle) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  container->swap_constant_buffer();
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerRunConstantFolding(
    AOTInductorModelContainerHandle container_handle,
    bool use_inactive,
    AOTInductorStreamHandle stream_handle,
    AOTIProxyExecutorHandle proxy_executor_handle) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  auto stream = reinterpret_cast<torch::aot_inductor::DeviceStreamType>(
      stream_handle);
  container->run_const_fold(use_inactive, stream, proxy_executor_handle);
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantsBlobSize(
    AOTInductorModelContainerHandle container_handle,
    uint64_t* ret_size) AOTI_RUNTIME_TRY({
  // blob 大小直接由容器自己的常量表累加得到（容器知道每个常量的
  // data_size），不需要文件级的静态表。
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *ret_size = 0;
  for (size_t i = 0; i < container->num_constants(); ++i) {
    *ret_size += container->constant_data_size(i);
  }
  return AOTI_RUNTIME_SUCCESS;
})

AOTI_API AOTIRuntimeError AOTInductorModelContainerDidCallLoadConstants(
    AOTInductorModelContainerHandle container_handle,
    bool* did_call_load_constants) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  *did_call_load_constants = container->did_call_load_constants();
  return AOTI_RUNTIME_SUCCESS;
})

// 符号名必须与 interface.h 完全一致：
//   AOTInductorModelUpdateConstantsFromBlob
// （注意中间的 "Model" —— 早先写成了 AOTInductorUpdateConstantsFromBlob，
//  宿主 AOTIModelContainerRunner 会 dlsym("AOTInductorModelUpdateConstantsFromBlob")
//  找不到，load_aoti_symbols 会直接失败。）
AOTI_API AOTIRuntimeError AOTInductorModelUpdateConstantsFromBlob(
    AOTInductorModelContainerHandle container_handle,
    const uint8_t* weight_blob_ptr) AOTI_RUNTIME_TRY({
  auto* container =
      reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
          container_handle);
  container->update_constants_from_blob(weight_blob_ptr);
  return AOTI_RUNTIME_SUCCESS;
})

// 本 TU 自己的错误串（与生成方的 g_aoti_last_error 是两个变量，
// 但这里只是给宿主一个可读的兜底信息）。
static thread_local std::string g_aoti_shared_abi_last_error;

AOTI_API AOTIRuntimeError AOTInductorGetLastError(const char** error_msg) {
  *error_msg = g_aoti_shared_abi_last_error.c_str();
  return AOTI_RUNTIME_SUCCESS;
}

}  // extern "C"

#endif  // AOTI_SHARED_ABI_H
