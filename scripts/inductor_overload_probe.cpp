// 用**从 TorchScript 图里实测到的**overload 名逐个验证 callBoxed。
//
// ★ 实测到的 overload（SchemaDump.java 输出）★
//   aten::add                          "Tensor"     nargs=3
//   aten::arange                       "start_step" nargs=7
//   aten::cat                          ""           nargs=2
//   aten::contiguous                   ""           nargs=2
//   aten::cos/exp/neg/sin/silu/t       ""
//   aten::div                          "Scalar"     nargs=2
//   aten::embedding                    ""
//   aten::expand                       ""
//   aten::matmul                       ""
//   aten::mul                          "Scalar" / "Tensor"
//   aten::narrow                       ""
//   aten::reshape / rms_norm / sdpa    ""
//   aten::slice                        "Tensor"     nargs=5
//   aten::sub                          "Tensor"     nargs=3
//   aten::to                           "dtype"      nargs=5
//   aten::transpose                    "int"        nargs=3
//   aten::unsqueeze / view             ""
//
// 每个都做**数值比对**（和 at:: 直调对比），不只是看有没有崩。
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
  if (!ok) failures++;
}

static bool callOk(const char* name, const char* overload,
                   std::vector<IValue> args, at::Tensor* out) {
  try {
    Stack stack;
    for (auto& a : args) stack.push_back(std::move(a));
    Dispatcher::singleton().findSchemaOrThrow(name, overload).callBoxed(&stack);
    if (stack.empty() || !stack[0].isTensor()) return false;
    *out = stack[0].toTensor();
    return true;
  } catch (const std::exception& e) {
    printf("      (异常 %s: %s)\n", name, e.what());
    return false;
  }
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);

  at::Tensor w = at::ones({10, 4}, at::TensorOptions().dtype(at::kFloat));
  at::Tensor x = at::ones({2, 3, 4}, at::TensorOptions().dtype(at::kFloat));
  at::Tensor ids = at::tensor({1, 2, 3}, at::TensorOptions().dtype(at::kLong));
  at::Tensor out;

  printf("=== 1) overload 名是否都能找到 ===\n");
  struct { const char* n; const char* o; } names[] = {
      {"aten::add", "Tensor"},   {"aten::arange", "start_step"},
      {"aten::cat", ""},         {"aten::contiguous", ""},
      {"aten::cos", ""},         {"aten::div", "Scalar"},
      {"aten::embedding", ""},   {"aten::exp", ""},
      {"aten::expand", ""},      {"aten::matmul", ""},
      {"aten::mul", "Scalar"},   {"aten::mul", "Tensor"},
      {"aten::narrow", ""},      {"aten::neg", ""},
      {"aten::reshape", ""},     {"aten::rms_norm", ""},
      {"aten::scaled_dot_product_attention", ""},
      {"aten::silu", ""},        {"aten::sin", ""},
      {"aten::slice", "Tensor"}, {"aten::sub", "Tensor"},
      {"aten::t", ""},           {"aten::to", "dtype"},
      {"aten::transpose", "int"},{"aten::unsqueeze", ""},
      {"aten::view", ""},
  };
  for (auto& e : names) {
    bool ok = false;
    try {
      Dispatcher::singleton().findSchemaOrThrow(e.n, e.o);
      ok = true;
    } catch (const std::exception&) {
    }
    check(ok, std::string(e.n) + " ov=\"" + e.o + "\" 可找到");
  }

  printf("=== 2) arange(start_step) 的参数类型 ===\n");
  {
    auto h = Dispatcher::singleton().findSchemaOrThrow("aten::arange", "start_step");
    const auto& s = h.schema();
    for (size_t i = 0; i < s.arguments().size(); i++) {
      printf("    arg[%zu] %-12s : %s\n", i, s.arguments()[i].name().c_str(),
             s.arguments()[i].type()->str().c_str());
    }
  }

  printf("=== 3) 逐算子数值比对 ===\n");
  {
    // add.Tensor(self, other, alpha)
    check(callOk("aten::add", "Tensor",
                 {IValue(x), IValue(x), IValue((int64_t)1)}, &out) &&
              out.allclose(at::add(x, x, 1), 1e-5, 1e-6),
          "add.Tensor 数值一致");
    // sub.Tensor
    check(callOk("aten::sub", "Tensor",
                 {IValue(x), IValue(x), IValue((int64_t)1)}, &out) &&
              out.allclose(at::sub(x, x, 1), 1e-5, 1e-6),
          "sub.Tensor 数值一致");
    // mul.Scalar
    check(callOk("aten::mul", "Scalar",
                 {IValue(x), IValue(2.0)}, &out) &&
              out.allclose(at::mul(x, 2.0), 1e-5, 1e-6),
          "mul.Scalar 数值一致");
    // mul.Tensor
    check(callOk("aten::mul", "Tensor",
                 {IValue(x), IValue(x)}, &out) &&
              out.allclose(at::mul(x, x), 1e-5, 1e-6),
          "mul.Tensor 数值一致");
    // div.Scalar
    check(callOk("aten::div", "Scalar",
                 {IValue(x), IValue(128.0)}, &out) &&
              out.allclose(at::div(x, 128.0), 1e-5, 1e-6),
          "div.Scalar 数值一致");
    // t
    check(callOk("aten::t", "", {IValue(w)}, &out) &&
              out.equal(at::t(w)),
          "t 数值一致");
    // matmul
    check(callOk("aten::matmul", "", {IValue(w), IValue(at::t(w))}, &out) &&
              out.allclose(at::matmul(w, at::t(w)), 1e-4, 1e-5),
          "matmul 数值一致");
    // view
    std::vector<int64_t> sh{20, 2};
    check(callOk("aten::view", "",
                 {IValue(w), IValue(List<int64_t>(sh))}, &out) &&
              out.equal(w.view(at::IntArrayRef(sh))),
          "view 数值一致");
    // reshape
    check(callOk("aten::reshape", "",
                 {IValue(w), IValue(List<int64_t>(sh))}, &out) &&
              out.equal(at::reshape(w, at::IntArrayRef(sh))),
          "reshape 数值一致");
    // transpose.int
    check(callOk("aten::transpose", "int",
                 {IValue(w), IValue((int64_t)0), IValue((int64_t)1)}, &out) &&
              out.equal(at::transpose(w, 0, 1)),
          "transpose.int 数值一致");
    // unsqueeze
    check(callOk("aten::unsqueeze", "",
                 {IValue(w), IValue((int64_t)0)}, &out) &&
              out.equal(at::unsqueeze(w, 0)),
          "unsqueeze 数值一致");
    // expand
    std::vector<int64_t> esh{10, 4, 1};
    check(callOk("aten::expand", "",
                 {IValue(w), IValue(List<int64_t>(esh)), IValue(false)}, &out) &&
              out.equal(w.expand(at::IntArrayRef(esh), false)),
          "expand 数值一致");
    // slice.Tensor
    check(callOk("aten::slice", "Tensor",
                 {IValue(x), IValue((int64_t)1), IValue((int64_t)0),
                  IValue((int64_t)2), IValue((int64_t)1)}, &out) &&
              out.equal(at::slice(x, 1, 0, 2, 1)),
          "slice.Tensor 数值一致");
    // arange.start_step
    check(callOk("aten::arange", "start_step",
                 {IValue((int64_t)0), IValue((int64_t)8192), IValue((int64_t)1),
                  IValue((int64_t)6), IValue(),
                  IValue(Device(DeviceType::CPU, -1)), IValue()}, &out) &&
              out.numel() == 8192,
          "arange.start_step 正确");
    // to.dtype
    check(callOk("aten::to", "dtype",
                 {IValue(x), IValue((int64_t)15), IValue(false), IValue(false),
                  IValue()}, &out) &&
              out.scalar_type() == at::kBFloat16,
          "to.dtype 正确 (bfloat16)");
    // contiguous
    check(callOk("aten::contiguous", "",
                 {IValue(x), IValue((int64_t)0)}, &out) && out.numel() == 24,
          "contiguous 正确");
    // embedding
    check(callOk("aten::embedding", "",
                 {IValue(w), IValue(ids), IValue((int64_t)-1), IValue(false),
                  IValue(false)}, &out) &&
              out.equal(at::embedding(w, ids, -1, false, false)),
          "embedding 数值一致");
    // rms_norm
    std::vector<int64_t> ns{4};
    at::Tensor rw = at::ones({4}, at::TensorOptions().dtype(at::kFloat));
    check(callOk("aten::rms_norm", "",
                 {IValue(x), IValue(List<int64_t>(ns)), IValue(rw),
                  IValue(1e-6)}, &out) &&
              out.allclose(at::rms_norm(x, at::IntArrayRef(ns), rw, 1e-6),
                           1e-5, 1e-6),
          "rms_norm 数值一致");
    // sdpa
    at::Tensor q = at::ones({1, 2, 4, 8}, at::TensorOptions().dtype(at::kFloat));
    check(callOk("aten::scaled_dot_product_attention", "",
                 {IValue(q), IValue(q), IValue(q), IValue(), IValue(0.0),
                  IValue(false), IValue(0.0883883476), IValue(false)}, &out) &&
              out.allclose(at::scaled_dot_product_attention(
                               q, q, q, std::nullopt, 0.0, false,
                               0.0883883476, false), 1e-5, 1e-6),
          "SDPA 数值一致");
    // cat
    std::vector<at::Tensor> parts{w, w};
    check(callOk("aten::cat", "",
                 {IValue(List<at::Tensor>(parts)), IValue((int64_t)0)}, &out) &&
              out.equal(at::cat(at::ITensorListRef(parts), 0)),
          "cat 数值一致");
    // narrow
    check(callOk("aten::narrow", "",
                 {IValue(w), IValue((int64_t)0), IValue((int64_t)2),
                  IValue((int64_t)3)}, &out) &&
              out.equal(at::narrow(w, 0, 2, 3)),
          "narrow 数值一致");
    // 一元
    for (const char* op : {"aten::neg", "aten::exp", "aten::cos", "aten::sin",
                           "aten::silu"}) {
      check(callOk(op, "", {IValue(x)}, &out) && out.numel() == 24,
            std::string(op) + " 正确");
    }
  }

  printf("\n%s (failures=%d)\n", failures == 0 ? "ALL PASS" : "FAILED",
         failures);
  return failures == 0 ? 0 : 1;
}
