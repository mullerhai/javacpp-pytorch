// 确认 c10::Dispatcher 的 overload 名格式。
//
// findSchemaOrThrow(name, overload_name) 的 overload_name 是
// **schema 里的 overload 后缀**，不是 "op.overload" 的拼法。
//   aten::transpose.int  →  name="aten::transpose", overload="int"
//   aten::to.dtype      →  name="aten::to",     overload="dtype"
//
// 而且有些算子**只有**具名 overload（没有 "" 空 overload），
// 所以 findSchemaOrThrow("aten::transpose", "") 会抛异常。
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>

#include <cstdio>
#include <string>

static int failures = 0;

static void check(const char* name, const char* overload) {
  try {
    c10::Dispatcher::singleton().findSchemaOrThrow(name, overload);
    printf("  ✓ %-42s overload=\"%s\"\n", name, overload);
  } catch (const std::exception& e) {
    printf("  ✗ %-42s overload=\"%s\"\n", name, overload);
    failures++;
  }
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  printf("=== 具名 overload（我们图里用到的）===\n");
  check("aten::transpose", "int");
  check("aten::transpose_copy", "");   // 不存在，应该是 transpose.int
  check("aten::slice", "Tensor");
  check("aten::slice", "");
  check("aten::unsqueeze", "dim");
  check("aten::unsqueeze", "");
  check("aten::div", "Tensor");
  check("aten::div", "Scalar");
  check("aten::sub", "Tensor");
  check("aten::sub", "Scalar");
  check("aten::add", "Tensor");
  check("aten::add", "Scalar");
  check("aten::mul", "Tensor");
  check("aten::mul", "Scalar");
  check("aten::to", "dtype");
  check("aten::to", "device");
  check("aten::to", "other");
  check("aten::view", "");
  check("aten::expand", "");
  check("aten::expand_copy", "");
  check("aten::embedding", "");
  check("aten::rms_norm", "");
  check("aten::scaled_dot_product_attention", "");
  check("aten::arange", "");
  check("aten::cat", "");
  check("aten::narrow", "");
  check("aten::reshape", "");
  check("aten::contiguous", "");
  check("aten::silu", "");
  check("aten::t", "");
  check("aten::matmul", "");
  check("aten::neg", "");
  check("aten::exp", "");
  check("aten::cos", "");
  check("aten::sin", "");

  printf("\n=== 列出 aten::transpose 的全部 overload ===\n");
  // findAllSchemaOrThrow / getAllOpNames 不好用，直接试常见后缀
  const char* tr[] = {"int", "dim", "copy", ""};
  for (const char* o : tr) {
    try {
      auto h = c10::Dispatcher::singleton().findSchemaOrThrow("aten::transpose", o);
      printf("  aten::transpose overload=\"%s\" → %s\n", o,
             h.schema().operator_name().name.c_str());
    } catch (const std::exception&) {
      printf("  aten::transpose overload=\"%s\" → 不存在\n", o);
    }
  }
  printf("\n=== 列出 aten::to 的全部 overload ===\n");
  const char* to[] = {"dtype", "device", "other", "prim_Device", "prim_dtype", ""};
  for (const char* o : to) {
    try {
      auto h = c10::Dispatcher::singleton().findSchemaOrThrow("aten::to", o);
      printf("  aten::to overload=\"%s\" → %s\n", o,
             h.schema().operator_name().name.c_str());
    } catch (const std::exception&) {
      printf("  aten::to overload=\"%s\" → 不存在\n", o);
    }
  }

  printf("\n%s (failures=%d)\n", failures == 0 ? "ALL PASS" : "SOME FAILED",
         failures);
  return 0;
}
