// 探针：确认 AOTI 的 dtype 编号与 at::ScalarType 编号是否一致。
//
// 图里的 aten::to(Tensor, ScalarType, ...) 的 dtype 参数是 TorchScript 的
// prim::Constant[value=15]（at::ScalarType 编号）。但直接调 at:: 时需要
// at::ScalarType；如果 AOTI 编号不同，就不能直接复用。
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <ATen/ATen.h>
#include <cstdio>

int main() {
  printf("aoti float32   = %d\n", aoti_torch_dtype_float32());
  printf("aoti float16   = %d\n", aoti_torch_dtype_float16());
  printf("aoti bfloat16  = %d\n", aoti_torch_dtype_bfloat16());
  printf("aoti int64     = %d\n", aoti_torch_dtype_int64());
  printf("aoti int32     = %d\n", aoti_torch_dtype_int32());
  printf("aoti bool      = %d\n", aoti_torch_dtype_bool());
  printf("--- at:: ---\n");
  printf("at kFloat      = %d\n", (int)at::kFloat);
  printf("at kHalf       = %d\n", (int)at::kHalf);
  printf("at kBFloat16   = %d\n", (int)at::kBFloat16);
  printf("at kLong       = %d\n", (int)at::kLong);
  printf("at kInt        = %d\n", (int)at::kInt);
  printf("at kBool       = %d\n", (int)at::kBool);
  printf("--- device ---\n");
  printf("aoti mps       = %d\n", aoti_torch_device_type_mps());
  printf("aoti cpu       = %d\n", aoti_torch_device_type_cpu());
  return 0;
}
