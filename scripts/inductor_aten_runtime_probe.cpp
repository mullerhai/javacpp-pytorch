// ATen 直调路径的**运行期**验证（不只是编译过）。
//
// 动机：
//   aoti_torch_call_dispatcher 这条路要打包 StableIValue，
//   而 StableIValue 在 C ABI 里是 uint64_t（见 aoti_torch/c/shim.h:491），
//   optional / list 的编码极易出错，而且实测直接崩在
//   to_ivalue(...) 上。
//
//   而 at:: 直调完全绕开这层：
//     - AtenTensorHandle 就是 at::Tensor*（官方 AOTI 自己这么转）
//     - at::Tensor 是值语义，拷贝 = 引用计数 +1，没有所有权歧义
//     - list 参数直接吃 IntArrayRef / ITensorListRef
//     - optional 参数直接吃 std::nullopt
//
// 这个探针验证：句柄互转、list 参数、optional 参数、
// 以及输出句柄的交回方式，全部能真正跑出正确数值。

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/inductor/aoti_torch/generated/c_shim_aten.h>
#include <torch/csrc/inductor/aoti_torch/generated/c_shim_mps.h>
#include <torch/csrc/inductor/aoti_runtime/utils.h>

#include <ATen/ATen.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/rms_norm.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <ATen/ops/embedding.h>
#include <ATen/ops/arange.h>
#include <ATen/ops/transpose.h>
#include <ATen/ops/unsqueeze.h>
#include <ATen/ops/narrow.h>
#include <ATen/ops/matmul.h>
#include <ATen/ops/t.h>
#include <ATen/ops/slice.h>

#include <cstdio>
#include <vector>

namespace torch::aot_inductor {
inline at::Tensor* th2t(AtenTensorHandle h) {
  return reinterpret_cast<at::Tensor*>(h);
}
inline AtenTensorHandle t2th(at::Tensor* t) {
  return reinterpret_cast<AtenTensorHandle>(t);
}
}  // namespace torch::aot_inductor

using namespace torch::aot_inductor;

static int failures = 0;

static void check(bool ok, const char* what) {
  printf("  %s %s\n", ok ? "✓" : "✗", what);
  if (!ok) {
    failures++;
  }
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);

  // ---- 造一个 2x3 的 CPU float32 张量 ----
  // 注意：**不能**用 aoti_torch_aten_new_empty(nullptr, ...) ——
  // 它内部会 resolve_tensor_dispatch_flags(self)，self 为 null 直接崩。
  // 直接用 at::empty 更稳（这也是我们新 codegen 要走的路）。
  at::Tensor base = at::ones({2, 3}, at::TensorOptions().dtype(at::kFloat));
  base[0][0] = 5.0f;   // [5,1,1]
  base[0][1] = 7.0f;   // [5,7,1]
  AtenTensorHandle hBase = t2th(new at::Tensor(base));

  printf("=== 1) 句柄互转 ===\n");
  {
    at::Tensor* p = th2t(hBase);
    check(p != nullptr, "AtenTensorHandle → at::Tensor*");
    check(p->numel() == 6, "解引用得到正确的张量");
    check(p->size(0) == 2 && p->size(1) == 3, "shape 正确");
  }

  printf("=== 2) 简单算子（成员方法）===\n");
  {
    at::Tensor r = th2t(hBase)->neg();
    check(r.numel() == 6, "neg");
    check(r[0][0].item<float>() == -5.0f, "neg 数值正确");
  }

  printf("=== 3) list 参数（int[] shape）===\n");
  {
    std::vector<int64_t> shape{3, 2};
    at::Tensor r = th2t(hBase)->view(at::IntArrayRef(shape));
    check(r.size(0) == 3 && r.size(1) == 2, "view(IntArrayRef) shape 正确");
    check(r[0][0].item<float>() == 5.0f, "view 数值正确");

    at::Tensor r2 = th2t(hBase)->reshape(at::IntArrayRef(shape));
    check(r2.size(0) == 3 && r2.size(1) == 2, "reshape(IntArrayRef)");

    at::Tensor r3 = th2t(hBase)->expand(at::IntArrayRef(std::vector<int64_t>{2, 3}), false);
    check(r3.size(0) == 2 && r3.size(1) == 3, "expand(IntArrayRef)");
  }

  printf("=== 4) 张量列表（Tensor[]）===\n");
  {
    std::vector<at::Tensor> parts;
    parts.push_back(*th2t(hBase));
    parts.push_back(*th2t(hBase));
    at::Tensor r = at::cat(at::ITensorListRef(parts), 0);
    check(r.size(0) == 4, "cat(ITensorListRef) shape 正确");
    check(r[2][0].item<float>() == 5.0f, "cat 数值正确");
  }

  printf("=== 5) optional 参数 ===\n");
  {
    // 6 个元素 → reshape 成 [2,3]，normalized_shape 取 [2,3]
    std::vector<int64_t> nshape{2, 3};
    at::Tensor flat = th2t(hBase)->reshape(at::IntArrayRef(nshape));
    std::optional<at::Tensor> weight = std::nullopt;
    std::optional<double> eps = 1e-6;
    at::Tensor r = at::rms_norm(flat, at::IntArrayRef(nshape), weight, eps);
    check(r.numel() == 6, "rms_norm(optional weight=nullopt)");

    // 有 weight 的情况：weight 形状必须与 normalized_shape 相同
    at::Tensor w = at::ones({2, 3}, at::TensorOptions().dtype(at::kFloat));
    std::optional<at::Tensor> weight2 = w;
    at::Tensor r2 = at::rms_norm(flat, at::IntArrayRef(nshape), weight2, eps);
    check(r2.numel() == 6, "rms_norm(optional weight=有值)");
  }

  printf("=== 6) SDPA（optional attn_mask / scale）===\n");
  {
    at::Tensor q = at::ones({1, 2, 4, 8}, at::TensorOptions().dtype(at::kFloat));
    at::Tensor r = at::scaled_dot_product_attention(
        q, q, q, /*attn_mask=*/std::nullopt, /*dropout_p=*/0.0,
        /*is_causal=*/false, /*scale=*/std::nullopt, /*enable_gqa=*/false);
    check(r.numel() == 1 * 2 * 4 * 8, "sdpa(optional 全 nullopt)");
    check(std::abs(r[0][0][0][0].item<float>() - 1.0f) < 1e-3f,
          "sdpa 数值正确（全 1 的 q/k/v → 输出 1）");
  }

  printf("=== 7) 其它算子 ===\n");
  {
    check(th2t(hBase)->t().size(0) == 3, "t()");
    check(th2t(hBase)->transpose(0, 1).size(0) == 3, "transpose");
    check(th2t(hBase)->unsqueeze(0).size(0) == 1, "unsqueeze");
    check(th2t(hBase)->narrow(0, 0, 1).size(0) == 1, "narrow");
    check(th2t(hBase)->slice(0, 0, 1, 1).size(0) == 1, "slice");
    check(at::matmul(*th2t(hBase), th2t(hBase)->t()).size(0) == 2, "matmul");
    check(th2t(hBase)->contiguous().numel() == 6, "contiguous");
    check(at::arange(0, 5, 1, at::TensorOptions().dtype(at::kLong)).numel() == 5,
          "arange");
  }

  printf("=== 8) 输出句柄交回 AOTI 世界 ===\n");
  {
    at::Tensor r = th2t(hBase)->neg();
    AtenTensorHandle out = t2th(new at::Tensor(std::move(r)));
    check(out != nullptr, "新句柄非空");
    check(th2t(out)->numel() == 6, "新句柄可解引用");
    // 用 AOTI 的删除接口回收
    aoti_torch_delete_tensor_object(out);
    check(true, "aoti_torch_delete_tensor_object 正常返回");
  }

  printf("\n%s (failures=%d)\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
