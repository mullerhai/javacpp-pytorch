// 打印我们图里用到的所有 aten 算子的 schema 字符串。
//
// ★ 为什么要看 schema ★
//
// 1) findSchemaOrThrow(name, overload) 的 overload 名必须**精确**匹配
//    （aten::transpose 只有 "int"，aten::unsqueeze 只有 ""）。
// 2) list 参数到底是 int[] 还是 SymInt[]，决定了 boxed kernel
//    期望的 IValue 类型 —— 搞错了就是类型不匹配异常。
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>

#include <cstdio>
#include <string>
#include <vector>

static void dump(const char* name, const char* overload) {
  try {
    auto h = c10::Dispatcher::singleton().findSchemaOrThrow(name, overload);
    printf("  %-30s ov=\"%s\"  →  %s\n", name, overload,
           h.schema().operator_name().name.c_str());
  } catch (const std::exception&) {
    printf("  %-30s ov=\"%s\"  →  不存在\n", name, overload);
  }
}

// 用 schema 的 arguments() 打印完整签名
static void dumpFull(const char* name, const char* overload) {
  try {
    auto h = c10::Dispatcher::singleton().findSchemaOrThrow(name, overload);
    const auto& s = h.schema();
    printf("  === aten::%s (ov=\"%s\") ===\n", s.operator_name().name.c_str(),
           s.overload_name().c_str());
    for (size_t i = 0; i < s.arguments().size(); i++) {
      const auto& a = s.arguments()[i];
      printf("      arg[%zu] %-18s : %s\n", i, a.name().c_str(),
             a.type()->str().c_str());
    }
    printf("      ret : %s\n", s.returns()[0].type()->str().c_str());
  } catch (const std::exception& e) {
    printf("  === aten::%s (ov=\"%s\") → 不存在 ===\n", name, overload);
  }
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  printf("=== 完整 schema ===\n");
  dumpFull("aten::embedding", "");
  dumpFull("aten::rms_norm", "");
  dumpFull("aten::t", "");
  dumpFull("aten::matmul", "");
  dumpFull("aten::view", "");
  dumpFull("aten::transpose", "int");
  dumpFull("aten::slice", "Tensor");
  dumpFull("aten::arange", "");
  dumpFull("aten::unsqueeze", "");
  dumpFull("aten::div", "Scalar");
  dumpFull("aten::div", "Tensor");
  dumpFull("aten::neg", "");
  dumpFull("aten::exp", "");
  dumpFull("aten::cos", "");
  dumpFull("aten::sin", "");
  dumpFull("aten::to", "dtype");
  dumpFull("aten::sub", "Tensor");
  dumpFull("aten::expand", "");
  dumpFull("aten::contiguous", "");
  dumpFull("aten::scaled_dot_product_attention", "");
  dumpFull("aten::silu", "");
  dumpFull("aten::add", "Tensor");
  dumpFull("aten::mul", "Tensor");
  dumpFull("aten::cat", "");
  dumpFull("aten::narrow", "");
  dumpFull("aten::reshape", "");
  return 0;
}
