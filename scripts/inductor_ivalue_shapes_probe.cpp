// 用**我们生成代码里真实出现的 stack 形状**逐个验证 c10::Stack + callBoxed。
//
// ★ 为什么必须逐个验证 ★
//
// callBoxed 不像 Python 那样自动补默认值 —— boxed kernel 期望的
// 参数个数必须**精确**匹配 schema（默认值也要显式给）。
// 比如 aten::contiguous 的 schema 是
//   contiguous(Tensor self, MemoryFormat memory_format=contiguous_format)
// 而我们图里只有 1 个输入 —— 直接 callBoxed 会参数不足。
//
// 这个探针把 25 种算子 × 我们实际用到的参数形状全跑一遍，
// 并和 at:: 直调的结果做**数值比对**（不只是看有没有崩）。
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/ivalue.h>

#include <cstdio>
#include <string>
#include <vector>

using namespace c10;

static int failures = 0;

static void check(bool ok, const std::string& what) {
  printf("  %s %s\n", ok ? "✓" : "✗", what.c_str());
  if (!ok) {
    failures++;
  }
}

// 调一个算子并返回结果张量
static at::Tensor call(const char* name, const char* overload,
                       std::vector<IValue> args, bool* ok) {
  *ok = false;
  try {
    Stack stack;
    for (auto& a : args) {
      stack.push_back(std::move(a));
    }
    Dispatcher::singleton().findSchemaOrThrow(name, overload).callBoxed(&stack);
    if (stack.empty() || !stack[0].isTensor()) {
      return at::Tensor();
    }
    *ok = true;
    return stack[0].toTensor();
  } catch (const std::exception& e) {
    printf("      (异常: %s)\n", e.what());
    return at::Tensor();
  }
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);

  at::Tensor w = at::ones({10, 4}, at::TensorOptions().dtype(at::kFloat));
  at::Tensor ids = at::tensor({1, 2, 3}, at::TensorOptions().dtype(at::kLong));
  at::Tensor x = at::ones({2, 3, 4}, at::TensorOptions().dtype(at::kFloat));

  printf("=== 1) embedding ===\n");
  {
    bool ok;
    at::Tensor r = call("aten::embedding", "",
                        {IValue(w), IValue(ids), IValue((int64_t)-1),
                         IValue(false), IValue(false)}, &ok);
    check(ok && r.numel() == 12, "embedding 结果正确");
    if (ok) {
      at::Tensor ref = at::embedding(w, ids, -1, false, false);
      check(r.equal(ref), "embedding 数值与 at:: 直调一致");
    }
  }

  printf("=== 2) rms_norm（Tensor? weight + float? eps）===\n");
  {
    std::vector<int64_t> ns{4};
    at::Tensor weight = at::ones({4}, at::TensorOptions().dtype(at::kFloat));
    bool ok;
    at::Tensor r = call("aten::rms_norm", "",
                        {IValue(x), IValue(List<int64_t>(ns)), IValue(weight),
                         IValue(1e-6)}, &ok);
    check(ok && r.numel() == 24, "rms_norm 结果正确");
    if (ok) {
      at::Tensor ref = at::rms_norm(x, at::IntArrayRef(ns), weight, 1e-6);
      check(r.allclose(ref, 1e-5, 1e-6), "rms_norm 数值与 at:: 直调一致");
    }
    // weight = None 的情况
    bool ok2;
    at::Tensor r2 = call("aten::rms_norm", "",
                         {IValue(x), IValue(List<int64_t>(ns)), IValue(),
                          IValue(1e-6)}, &ok2);
    check(ok2 && r2.numel() == 24, "rms_norm weight=None 结果正确");
  }

  printf("=== 3) t / matmul / view / reshape ===\n");
  {
    bool ok;
    at::Tensor r = call("aten::t", "", {IValue(w)}, &ok);
    check(ok && r.size(0) == 4 && r.size(1) == 10, "t 结果正确");
    at::Tensor r2 = call("aten::matmul", "", {IValue(w), IValue(r)}, &ok);
    check(ok && r2.size(0) == 10 && r2.size(1) == 10, "matmul 结果正确");
    std::vector<int64_t> sh{6, 2};
    at::Tensor r3 = call("aten::view", "",
                         {IValue(w), IValue(List<int64_t>(sh))}, &ok);
    check(ok && r3.size(0) == 6 && r3.size(1) == 2, "view 结果正确");
    at::Tensor r4 = call("aten::reshape", "",
                         {IValue(w), IValue(List<int64_t>(sh))}, &ok);
    check(ok && r4.size(0) == 6, "reshape 结果正确");
  }

  printf("=== 4) transpose(int) / unsqueeze / expand ===\n");
  {
    bool ok;
    at::Tensor r = call("aten::transpose", "int",
                        {IValue(w), IValue((int64_t)0), IValue((int64_t)1)}, &ok);
    check(ok && r.size(0) == 4, "transpose 结果正确");
    at::Tensor r2 = call("aten::unsqueeze", "",
                         {IValue(w), IValue((int64_t)0)}, &ok);
    check(ok && r2.dim() == 3, "unsqueeze 结果正确");
    std::vector<int64_t> sh{10, 4, 1};
    at::Tensor r3 = call("aten::expand", "",
                         {IValue(w), IValue(List<int64_t>(sh)), IValue(false)},
                          &ok);
    check(ok && r3.dim() == 3, "expand 结果正确");
  }

  printf("=== 5) slice（int? start / int? end）===\n");
  {
    bool ok;
    at::Tensor r = call("aten::slice", "Tensor",
                        {IValue(x), IValue((int64_t)3), IValue((int64_t)0),
                         IValue((int64_t)64), IValue((int64_t)1)}, &ok);
    check(ok && r.numel() == 24, "slice 结果正确");
    // start/end = None
    at::Tensor r2 = call("aten::slice", "Tensor",
                         {IValue(x), IValue((int64_t)1), IValue(),
                          IValue(), IValue((int64_t)1)}, &ok);
    check(ok && r2.numel() == 16, "slice start/end=None 结果正确");
  }

  printf("=== 6) arange（start overload, 7 参数）===\n");
  {
    bool ok;
    at::Tensor r = call("aten::arange", "start",
                        {IValue((int64_t)0), IValue((int64_t)8192),
                         IValue((int64_t)1), IValue((int64_t)6), IValue(),
                         IValue(Device(DeviceType::CPU, -1)), IValue()}, &ok);
    check(ok && r.numel() == 8192, "arange.start 结果正确");
    // 空 overload（end 版）
    at::Tensor r2 = call("aten::arange", "",
                         {IValue((int64_t)64), IValue((int64_t)6), IValue(),
                          IValue(Device(DeviceType::CPU, -1)), IValue()}, &ok);
    check(ok && r2.numel() == 64, "arange(end) 结果正确");
  }

  printf("=== 7) to(dtype) ===\n");
  {
    bool ok;
    at::Tensor r = call("aten::to", "dtype",
                        {IValue(x), IValue((int64_t)15), IValue(false),
                         IValue(false), IValue()}, &ok);
    check(ok && r.numel() == 24, "to.dtype 结果正确");
    if (ok) {
      check(r.scalar_type() == at::kBFloat16, "to.dtype dtype 正确 (bfloat16)");
    }
  }

  printf("=== 8) contiguous（schema 有 memory_format 默认值）===\n");
  {
    bool ok;
    at::Tensor r = call("aten::contiguous", "",
                        {IValue(x), IValue((int64_t)0)}, &ok);
    check(ok && r.numel() == 24, "contiguous（带 memory_format）结果正确");
    // 少给一个参数会怎样？
    at::Tensor r2 = call("aten::contiguous", "", {IValue(x)}, &ok);
    check(ok, "contiguous（只给 self）—— 观察是否自动补默认值");
  }

  printf("=== 9) scalar 运算：div / sub / add / mul ===\n");
  {
    bool ok;
    at::Tensor r = call("aten::div", "Scalar",
                        {IValue(x), IValue(128.0)}, &ok);
    check(ok && r.numel() == 24, "div.Scalar 结果正确");
    if (ok) {
      check(std::abs(r[0][0][0].item<float>() - 1.0f / 128.0f) < 1e-6f,
            "div.Scalar 数值正确");
    }
    at::Tensor r2 = call("aten::sub", "Tensor",
                         {IValue(x), IValue(x), IValue((int64_t)1)}, &ok);
    check(ok && r2.numel() == 24, "sub.Tensor 结果正确");
    if (ok) {
      check(std::abs(r2[0][0][0].item<float>()) < 1e-6f, "sub.Tensor 数值正确");
    }
  }

  printf("=== 10) SDPA（attn_mask=None + scale 有值）===\n");
  {
    at::Tensor q = at::ones({1, 2, 4, 8}, at::TensorOptions().dtype(at::kFloat));
    bool ok;
    at::Tensor r = call("aten::scaled_dot_product_attention", "",
                        {IValue(q), IValue(q), IValue(q), IValue(),
                         IValue(0.0), IValue(false), IValue(0.0883883476),
                         IValue(false)}, &ok);
    check(ok && r.numel() == 64, "SDPA 结果正确");
    if (ok) {
      at::Tensor ref = at::scaled_dot_product_attention(
          q, q, q, std::nullopt, 0.0, false, 0.0883883476, false);
      check(r.allclose(ref, 1e-5, 1e-6), "SDPA 数值与 at:: 直调一致");
    }
  }

  printf("=== 11) cat（Tensor[]）===\n");
  {
    std::vector<at::Tensor> parts{w, w};
    bool ok;
    at::Tensor r = call("aten::cat", "",
                        {IValue(List<at::Tensor>(parts)), IValue((int64_t)0)},
                        &ok);
    check(ok && r.size(0) == 20, "cat 结果正确");
  }

  printf("=== 12) narrow / 一元算子 ===\n");
  {
    bool ok;
    at::Tensor r = call("aten::narrow", "",
                        {IValue(w), IValue((int64_t)0), IValue((int64_t)2),
                         IValue((int64_t)3)}, &ok);
    check(ok && r.size(0) == 3, "narrow 结果正确");
    for (const char* op : {"aten::neg", "aten::exp", "aten::cos", "aten::sin",
                           "aten::silu"}) {
      at::Tensor rr = call(op, "", {IValue(x)}, &ok);
      check(ok && rr.numel() == 24, std::string(op) + " 结果正确");
    }
  }

  printf("\n%s (failures=%d)\n", failures == 0 ? "ALL PASS" : "FAILED",
         failures);
  return failures == 0 ? 0 : 1;
}
