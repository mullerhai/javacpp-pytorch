// 验证：ATen 直调路径 与 AOTI C ABI 头文件能否在同一个 TU 里共存，
// 以及 AtenTensorHandle ↔ at::Tensor* 的互转是否成立。
//
// ★ 关键结论候选：at::Tensor 的**成员方法**直接吃 IntArrayRef，
//   比 at::view(self, IntArrayRef) 自由函数方便得多 ——
//   自由函数 view/expand/contiguous 在 ATen/ops/*.h 里只暴露在
//   `namespace symint` 模板里（要用 at::_ops::xxx::call + SymIntArrayRef）。
//   成员方法则是普通 at::Tensor 成员，签名就是 IntArrayRef。
//
// 这条路径是 Java Inductor 处理「带 list / optional 参数」的算子的关键：
//   - dispatcher 路径需要 StableIValue，list 参数要构造 StableListHandle
//   - at:: 直调路径直接吃 std::vector<int64_t> / std::vector<at::Tensor>

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/inductor/aoti_torch/generated/c_shim_aten.h>
#include <torch/csrc/inductor/aoti_torch/generated/c_shim_mps.h>
#include <torch/csrc/inductor/aoti_runtime/interface.h>
#include <torch/csrc/inductor/aoti_runtime/model.h>
#include <torch/csrc/inductor/aoti_runtime/model_base.h>
#include <torch/csrc/inductor/aoti_runtime/model_container.h>
#include <torch/csrc/inductor/aoti_runtime/utils.h>

// StableIValue（list 参数要走 dispatcher 路径时需要）
#include <torch/csrc/stable/tensor_struct.h>
#include <torch/csrc/stable/stableivalue_conversions.h>

// ATen 直调需要的头
#include <ATen/ATen.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/rms_norm.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <ATen/ops/embedding.h>
#include <ATen/ops/arange.h>
#include <ATen/ops/transpose.h>
#include <ATen/ops/narrow.h>
#include <ATen/ops/matmul.h>
#include <ATen/ops/t.h>
#include <ATen/ops/slice.h>

#include <vector>
#include <cstdio>

namespace torch::aot_inductor {
namespace {

// AtenTensorHandle → at::Tensor*（官方 AOTI 自己就这么转）
inline at::Tensor* th2t(AtenTensorHandle h) {
  return reinterpret_cast<at::Tensor*>(h);
}
inline AtenTensorHandle t2th(at::Tensor* t) {
  return reinterpret_cast<AtenTensorHandle>(t);
}

void test_paths(AtenTensorHandle self, AtenTensorHandle w) {
  at::Tensor s = *th2t(self);
  at::Tensor wt = *th2t(w);

  // ---- 1) shape 列表（int[]）—— 成员方法直接吃 IntArrayRef ----
  std::vector<int64_t> shape{1, 8, 128};
  at::Tensor v = s.view(at::IntArrayRef(shape));
  v = v.reshape(at::IntArrayRef(shape));
  v = v.expand(at::IntArrayRef(shape), /*implicit=*/false);

  // ---- 2) 张量列表（Tensor[]）----
  std::vector<at::Tensor> parts;
  parts.push_back(s);
  parts.push_back(wt);
  at::Tensor c = at::cat(at::ITensorListRef(parts), 0);

  // ---- 3) optional 参数 ----
  std::optional<at::Tensor> weight = wt;
  std::optional<double> eps = 1e-6;
  at::Tensor rn = at::rms_norm(v, at::IntArrayRef(shape), weight, eps);

  // ---- 4) optional=None 的参数（attn_mask / scale 没给）----
  at::Tensor attn = at::scaled_dot_product_attention(
      s, wt, wt, /*attn_mask=*/std::nullopt, /*dropout_p=*/0.0,
      /*is_causal=*/false, /*scale=*/std::nullopt, /*enable_gqa=*/false);

  // ---- 5) 其它常见算子 ----
  at::Tensor t1 = s.t();
  at::Tensor t2 = s.transpose(0, 1);
  at::Tensor t3 = s.unsqueeze(0);
  at::Tensor t4 = s.narrow(0, 0, 4);
  at::Tensor t5 = at::matmul(s, wt);
  at::Tensor t6 = s.contiguous();
  at::Tensor t7 = at::embedding(wt, s, -1, false, false);
  at::Tensor t8 = at::arange(0, 10, 1,
      at::TensorOptions().dtype(at::kLong).device(at::kMPS));
  at::Tensor t9 = s.slice(0, 0, 4, 1);
  // to(dtype)
  at::Tensor t10 = s.to(at::kFloat, /*non_blocking=*/false, /*copy=*/false);
  // to(device)
  at::Tensor t11 = s.to(at::kMPS, s.scalar_type(), false, false);

  // ---- 6) 把结果交回 AOTI 句柄世界 ----
  AtenTensorHandle out = t2th(new at::Tensor(std::move(attn)));

  // ---- 7) dispatcher 路径：StableIValue 带 list ----
  //
  // 官方 torch/csrc/stable/ops.h 的 view() 就是这么写的：
  //   torch::stable::detail::from(self) +
  //   torch::stable::detail::from(shape)  // IntHeaderOnlyArrayRef
  // 说明 dispatcher 路径**也能**带 list 参数。
  torch::headeronly::IntHeaderOnlyArrayRef ishape{shape};
  StableIValue stack[] = {
      torch::stable::detail::from(0),
      torch::stable::detail::from(ishape),
  };
  (void)stack;

  // ---- 8) dispatcher 路径：StableIValue 带 Tensor[] ----
  std::vector<torch::stable::Tensor> stables;
  stables.push_back(torch::stable::Tensor(t2th(th2t(self))));
  StableIValue tstack[] = {
      torch::stable::detail::from(stables),
  };
  (void)tstack;

  printf("ok %p %p\n", (void*)out, (void*)t8.data_ptr());
}

}  // namespace
}  // namespace torch::aot_inductor

int main() {
  printf("compiled ok\n");
  return 0;
}
