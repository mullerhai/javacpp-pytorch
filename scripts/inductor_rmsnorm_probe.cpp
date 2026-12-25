// 探针：哪些 aten 算子能用 callBoxed 跑通？c10::IValue 栈怎么填？
//
// ★ 关键发现 ★
// aten::rms_norm 的 schema 是
//   rms_norm(Tensor input, SymInt[] normalized_shape, Tensor? weight=None, float? eps=None)
// 里面是 **SymInt[]**，而 callBoxed 走的是「boxed kernel」——
// boxed kernel 只接受**具体类型**（IntArrayRef），不接受 SymInt。
// 所以 callBoxed 会报
//   "Failed to create function state object for: rms_norm_uchar"
//
// 而 unboxed（直接调 at:: 函数）则完全没问题。
#include <torch/csrc/stable/tensor_struct.h>
#include <torch/csrc/stable/stableivalue_conversions.h>
#include <ATen/ATen.h>
#include <ATen/ops/rms_norm.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>
#include <torch/library.h>
#include <ATen/core/dispatch/Dispatcher.h>

#include <cstdio>
#include <vector>

using namespace torch::aot_inductor;
using torch::jit::Stack;

static int failures = 0;
static void check(bool ok, const char* what) {
  printf("  %s %s\n", ok ? "✓" : "✗", what);
  if (!ok) failures++;
}

static inline c10::IValue iv_tensor(at::Tensor t) {
  return c10::IValue(t);
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);

  at::Tensor x = at::ones({2, 8}, at::TensorOptions().dtype(at::kFloat));
  at::Tensor w = at::ones({8}, at::TensorOptions().dtype(at::kFloat));
  std::vector<int64_t> nshape{8};

  printf("=== 1) callBoxed + aten::rms_norm ===\n");
  {
    Stack st;
    st.push_back(iv_tensor(x));
    st.push_back(c10::IValue(c10::List<int64_t>(nshape)));
    st.push_back(iv_tensor(w));
    st.push_back(c10::IValue(1e-6));
    try {
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("aten::rms_norm", "")
          .callBoxed(&st);
      check(st.size() > 0 && st[0].isTensor(), "callBoxed rms_norm 成功");
    } catch (const std::exception& e) {
      printf("  ✗ callBoxed rms_norm 失败: %s\n", e.what());
      failures++;
    }
  }

  printf("=== 2) callBoxed + aten::rms_norm (weight=None) ===\n");
  {
    Stack st;
    st.push_back(iv_tensor(x));
    st.push_back(c10::IValue(c10::List<int64_t>(nshape)));
    st.push_back(c10::IValue());
    st.push_back(c10::IValue(1e-6));
    try {
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("aten::rms_norm", "")
          .callBoxed(&st);
      check(st.size() > 0 && st[0].isTensor(), "callBoxed rms_norm(None) 成功");
    } catch (const std::exception& e) {
      printf("  ✗ callBoxed rms_norm(None) 失败: %s\n", e.what());
      failures++;
    }
  }

  printf("=== 2b) callBoxed + aten::rms_norm (MPS bf16) ===\n");
  {
    at::Tensor xm = at::ones({2, 8}, at::TensorOptions().dtype(at::kBFloat16).device(at::kMPS));
    at::Tensor wm = at::ones({8}, at::TensorOptions().dtype(at::kBFloat16).device(at::kMPS));
    c10::Stack st;
    st.push_back(iv_tensor(xm));
    st.push_back(c10::IValue(c10::List<int64_t>(nshape)));
    st.push_back(iv_tensor(wm));
    st.push_back(c10::IValue(1e-6));
    try {
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("aten::rms_norm", "")
          .callBoxed(&st);
      check(st.size() > 0 && st[0].isTensor(), "callBoxed rms_norm MPS bf16 成功");
    } catch (const std::exception& e) {
      printf("  ✗ callBoxed rms_norm MPS bf16 失败: %s\n", e.what());
      failures++;
    }
  }

  printf("=== 3) at:: 直调 rms_norm ===\n");
  {
    at::Tensor r = at::rms_norm(x, at::IntArrayRef(nshape),
                               std::optional<at::Tensor>(w),
                               std::optional<double>(1e-6));
    check(r.numel() == 16, "at::rms_norm 直调可用");
  }

  printf("=== 4) at:: 直调其它关键算子 ===\n");
  {
    at::Tensor q = at::ones({1, 2, 4, 8}, at::TensorOptions().dtype(at::kFloat));
    at::Tensor r = at::scaled_dot_product_attention(
        q, q, q, std::optional<at::Tensor>(), 0.0, false,
        std::optional<double>(), false);
    check(r.numel() == 64, "at::sdpa 直调可用");
  }
  {
    at::Tensor e = at::embedding(at::ones({10, 8},
        at::TensorOptions().dtype(at::kFloat)), at::zeros({2}, at::kLong));
    check(e.numel() == 16, "at::embedding 直调可用");
  }
  {
    at::Tensor a = at::arange(0, 8192, 1,
        at::TensorOptions().dtype(at::kFloat).device(at::kMPS));
    check(a.numel() == 8192, "at::arange 直调可用 (MPS)");
  }

  printf("\n%s (failures=%d)\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
