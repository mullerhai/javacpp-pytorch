// 探针：验证 aoti_torch_mps_cat 在 list 参数下的行为
//
// 背景：Qwen3-0.6B 的 AOTI 图里有 112 个 aten::cat，
// 我们把它们编成 aoti_torch_mps_cat(aoti_tlist_N, len, dim, &out)。
//
// 崩溃点：resolve_tensor_list_dispatch_flags(AtenTensorOpaque* const*, long long)
//        → 解引用 nullptr
//
// 两个可能的根因：
//   (A) 数组元素在声明时被拷成 nullptr（我们的 codegen bug，已修）
//   (B) aoti_torch_mps_cat 的签名不是 (const AtenTensorHandle*, len, dim, ret)
//       而是 (const AtenTensorHandle**, len, dim, ret) —— 指针的指针！
//
// 本探针把两种签名都试一遍，直接验证 (B)。
#include <torch/csrc/inductor/aoti_runtime/model_container_runner/mps/../model_container_runner.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>

#include <cstdio>
#include <vector>

using torch::aot_inductor::AtenTensorHandle;
using torch::aot_inductor::resolve_tensor_dispatch_flags;

int main() {
  at::Tensor a = at::ones({2, 3}, at::TensorOptions().dtype(at::kFloat));
  at::Tensor b = at::ones({2, 3}, at::TensorOptions().dtype(at::kFloat));

  // 手柄（不接管所有权）
  AtenTensorHandle ha = torch::aot_inductor::tensor_pointer_to_tensor_handle(
      const_cast<at::Tensor*>(&a));
  AtenTensorHandle hb = torch::aot_inductor::tensor_pointer_to_tensor_handle(
      const_cast<at::Tensor*>(&b));

  printf("=== 1) 数组声明后立刻赋值（模拟我们的修复后 codegen）===\n");
  AtenTensorHandle arr[2];
  arr[0] = ha;
  arr[1] = hb;

  printf("=== 2) 直接调 aoti_torch_mps_cat(arr, 2, 0, &out) ===\n");
  AtenTensorHandle out = nullptr;
  AOTITorchError err = aoti_torch_mps_cat(arr, 2, 0, &out);
  printf("err=%d out=%p\n", (int)err, (void*)out);
  if (err == AOTI_TORCH_SUCCESS && out != nullptr) {
    at::Tensor* t = reinterpret_cast<at::Tensor*>(out);
    printf("OK shape=%zu\n", t->sizes().size());
    for (int64_t s : t->sizes()) printf("  dim=%ld\n", (long)s);
  }

  printf("=== 3) 指针的指针签名 aoti_torch_mps_cat(&arr, 2, 0, &out) ===\n");
  AtenTensorHandle* parr[2] = {&ha, &hb};
  AtenTensorHandle out2 = nullptr;
  AOTITorchError err2 = aoti_torch_mps_cat(parr, 2, 0, &out2);
  printf("err=%d out=%p\n", (int)err2, (void*)out2);

  printf("=== 4) resolve_tensor_list_dispatch_flags(arr, 2) 直接调 ===\n");
  try {
    auto v = torch::aot_inductor::resolve_tensor_list_dispatch_flags(arr, 2);
    printf("OK size=%zu\n", v.size());
  } catch (const std::exception& e) {
    printf("EXCEPTION: %s\n", e.what());
  }

  printf("DONE\n");
  return 0;
}
