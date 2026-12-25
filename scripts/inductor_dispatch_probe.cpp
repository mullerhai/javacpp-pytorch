// aoti_torch_call_dispatcher 的精确用法探针。
//
// ★ 关键发现 ★
// aoti_torch_aten_new_empty(nullptr, ...) 会崩 —— 它内部调
// resolve_tensor_dispatch_flags(self)，self 为 null 直接解引用空指针。
// 必须用 at::empty 造张量。
//
// 这个探针验证：StableIValue stack 的**正确编码**，
// 特别是 optional 参数和 list 参数。

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/inductor/aoti_torch/generated/c_shim_aten.h>
#include <torch/csrc/inductor/aoti_runtime/utils.h>
#include <torch/csrc/stable/tensor_struct.h>
#include <torch/csrc/stable/stableivalue_conversions.h>

#include <ATen/ATen.h>

#include <cstdio>
#include <vector>

using namespace torch::aot_inductor;

static int failures = 0;
static void check(bool ok, const char* what) {
  printf("  %s %s\n", ok ? "✓" : "✗", what);
  if (!ok) failures++;
}

static AtenTensorHandle mk(at::Tensor t) {
  return reinterpret_cast<AtenTensorHandle>(new at::Tensor(std::move(t)));
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);

  at::Tensor base = at::ones({2, 3}, at::TensorOptions().dtype(at::kFloat));
  AtenTensorHandle hBase = mk(base);

  printf("=== 1) neg(Tensor) —— 1 个参数 ===\n");
  {
    StableIValue stack[] = {
        torch::stable::detail::from(torch::stable::Tensor(hBase)),
    };
    AOTITorchError e = aoti_torch_call_dispatcher("aten::neg", "", stack);
    check(e == 0, "neg 返回成功");
    AtenTensorHandle out = torch::stable::detail::to<AtenTensorHandle>(stack[0]);
    check(out != nullptr, "结果句柄非空");
    if (out) {
      at::Tensor* t = reinterpret_cast<at::Tensor*>(out);
      check(t->numel() == 6, "结果 numel 正确");
      aoti_torch_delete_tensor_object(out);
    }
  }

  printf("=== 2) view(Tensor, int[]) —— list 参数 ===\n");
  {
    std::vector<int64_t> shape{3, 2};
    torch::headeronly::IntHeaderOnlyArrayRef ref{shape};
    StableIValue stack[] = {
        torch::stable::detail::from(torch::stable::Tensor(hBase)),
        torch::stable::detail::from(ref),
    };
    AOTITorchError e = aoti_torch_call_dispatcher("aten::view", "", stack);
    check(e == 0, "view 返回成功");
    AtenTensorHandle out = torch::stable::detail::to<AtenTensorHandle>(stack[0]);
    if (out) {
      at::Tensor* t = reinterpret_cast<at::Tensor*>(out);
      check(t->size(0) == 3 && t->size(1) == 2, "view 结果 shape 正确");
      aoti_torch_delete_tensor_object(out);
    }
  }

  printf("=== 3) rms_norm(Tensor, int[], Tensor?, float?) —— optional ===\n");
  {
    std::vector<int64_t> nshape{2, 3};
    torch::headeronly::IntHeaderOnlyArrayRef ref{nshape};
    StableIValue stack[] = {
        torch::stable::detail::from(torch::stable::Tensor(hBase)),
        torch::stable::detail::from(ref),
        torch::stable::detail::from(nullptr),   // weight = None
        torch::stable::detail::from(1e-6),      // eps
    };
    AOTITorchError e = aoti_torch_call_dispatcher("aten::rms_norm", "", stack);
    check(e == 0, "rms_norm 返回成功");
    AtenTensorHandle out = torch::stable::detail::to<AtenTensorHandle>(stack[0]);
    if (out) {
      at::Tensor* t = reinterpret_cast<at::Tensor*>(out);
      check(t->numel() == 6, "rms_norm 结果 numel 正确");
      aoti_torch_delete_tensor_object(out);
    }
  }

  printf("=== 4) scaled_dot_product_attention —— 2 个 optional ===\n");
  {
    at::Tensor q = at::ones({1, 2, 4, 8}, at::TensorOptions().dtype(at::kFloat));
    AtenTensorHandle hq = mk(q);
    StableIValue stack[] = {
        torch::stable::detail::from(torch::stable::Tensor(hq)),
        torch::stable::detail::from(torch::stable::Tensor(hq)),
        torch::stable::detail::from(torch::stable::Tensor(hq)),
        torch::stable::detail::from(nullptr),   // attn_mask = None
        torch::stable::detail::from(0.0),       // dropout_p
        torch::stable::detail::from(false),     // is_causal
        torch::stable::detail::from(nullptr),   // scale = None
        torch::stable::detail::from(false),     // enable_gqa
    };
    AOTITorchError e = aoti_torch_call_dispatcher(
        "aten::scaled_dot_product_attention", "", stack);
    check(e == 0, "sdpa 返回成功");
    AtenTensorHandle out = torch::stable::detail::to<AtenTensorHandle>(stack[0]);
    if (out) {
      at::Tensor* t = reinterpret_cast<at::Tensor*>(out);
      check(t->numel() == 64, "sdpa 结果 numel 正确");
      aoti_torch_delete_tensor_object(out);
    }
  }

  printf("=== 5) at:: 直调对比 ===\n");
  {
    std::vector<int64_t> nshape{2, 3};
    at::Tensor r = at::rms_norm(base, at::IntArrayRef(nshape),
                               std::optional<at::Tensor>(),
                               std::optional<double>(1e-6));
    check(r.numel() == 6, "at::rms_norm 直调可用");
  }

  printf("\n%s (failures=%d)\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
