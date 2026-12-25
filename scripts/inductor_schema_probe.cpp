// 检查我们用到的 aten 算子在 c10::Dispatcher 里能不能用
// findSchemaOrThrow(name, "") 找到。
//
// ★ 为什么要查这个 ★
//
// aten 有一批算子有多个 overload：
//   aten::to.device / aten::to.dtype / aten::to.other
//   aten::slice.Tensor / aten::slice
//   aten::unsqueeze.dim
//   aten::transpose.int
//   aten::view / aten::view.dtype
// findSchemaOrThrow(name, "") 里的 overload 名如果是空串，
// 只有当该算子**确实有**空 overload 时才能找到。
//
// 如果找不到，run_impl 会在第一次 dispatch 时抛异常 ——
// 而这正是我们要避免的（整张图都跑不起来）。
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>

#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;

static void check(const char* name, const char* overload) {
  try {
    c10::Dispatcher::singleton().findSchemaOrThrow(name, overload);
    printf("  ✓ %s (overload=\"%s\")\n", name, overload);
  } catch (const std::exception& e) {
    printf("  ✗ %s (overload=\"%s\") → %s\n", name, overload, e.what());
    failures++;
  }
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  printf("=== 1) 我们生成代码里用到的算子（overload = \"\"）===\n");
  const char* ops[] = {
      "aten::embedding",     "aten::rms_norm",   "aten::t",
      "aten::matmul",        "aten::view",       "aten::transpose",
      "aten::slice",         "aten::arange",     "aten::unsqueeze",
      "aten::div",           "aten::neg",        "aten::exp",
      "aten::cos",           "aten::to",         "aten::sin",
      "aten::sub",           "aten::expand",     "aten::contiguous",
      "aten::scaled_dot_product_attention", "aten::silu",
      "aten::add",           "aten::mul",        "aten::cat",
      "aten::narrow",        "aten::reshape",
  };
  for (const char* o : ops) {
    check(o, "");
  }

  printf("\n=== 2) 带 overload 的算子（可能的候选）===\n");
  const char* ov[] = {
      "aten::to.dtype",  "aten::to.device",  "aten::to.other",
      "aten::to.prim_Device", "aten::to.prim_dtype",
      "aten::slice.Tensor",   "aten::slice.copy",
      "aten::unsqueeze.dim",  "aten::unsqueeze.copy",
      "aten::transpose.int",  "aten::transpose_copy",
      "aten::view.dtype",     "aten::view.copy",
      "aten::expand.other",   "aten::expand_copy",
  };
  for (const char* o : ov) {
    check(o, "");
  }

  printf("\n%s (failures=%d)\n", failures == 0 ? "ALL PASS" : "SOME FAILED",
         failures);
  return 0;
}
