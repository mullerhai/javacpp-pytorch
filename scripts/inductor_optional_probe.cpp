// 验证「optional 参数」是不是 StableIValue dispatcher 崩溃的根因。
//
// ★ 假设 ★
// aoti_torch_call_dispatcher 的 stack 里，schema 声明为 optional 的位置
// （Tensor? / float? / Device? / int?）要求的是 **optional-boxed** 编码：
// StableIValue 必须是「指向一个 StableIValue 的指针」（见
// torch/csrc/stable/stableivalue_conversions.h 的 FromImpl<std::optional<T>>）。
//
// 而我们生成��代码直接把内层的值（Tensor 句柄 / double 比特 / device 打包位）
// 当成 StableIValue 塞进去 —— 对 optional 位来说这就是「野指针」，
// libtorch 的 to_ivalue(...) 一解引用就 SIGSEGV。
//
// 这个探针对比三种编码：
//   A) 裸值塞进 optional 位（= 我们现在的做法）→ 预期崩
//   B) 用 from(std::optional<T>) 正确装箱 → 预期通过
//   C) 彻底绕开 StableIValue，用 c10::Stack + callBoxed → 预期通过
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/inductor/aoti_torch/generated/c_shim_aten.h>
#include <torch/csrc/stable/tensor_struct.h>
#include <torch/csrc/stable/stableivalue_conversions.h>

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/ivalue.h>
#include <ATen/ops/rms_norm.h>
#include <ATen/ops/scaled_dot_product_attention.h>

#include <cstdio>
#include <vector>

static AtenTensorHandle mk(at::Tensor t) {
  return reinterpret_cast<AtenTensorHandle>(new at::Tensor(std::move(t)));
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const char* mode = argc > 1 ? argv[1] : "B";

  at::Tensor x = at::ones({4, 8}, at::TensorOptions().dtype(at::kFloat));
  AtenTensorHandle hx = mk(x);
  std::vector<int64_t> nshape{8};

  if (std::string(mode) == "A") {
    // A) 裸值塞进 optional 位 —— 我们现在的做法
    printf("=== A) 裸值塞 optional 位（预期崩溃）===\n");
    StableIValue stack[] = {
        torch::stable::detail::from(torch::stable::Tensor(hx)),
        torch::stable::detail::from(
            torch::headeronly::IntHeaderOnlyArrayRef(nshape)),
        torch::stable::detail::from(nullptr),  // weight = None
        torch::stable::detail::from(1e-6),     // eps
    };
    AOTITorchError e =
        aoti_torch_call_dispatcher("aten::rms_norm", "", stack);
    printf("  返回码 %d\n", (int)e);
  } else if (std::string(mode) == "B") {
    // B) 正确装箱 optional
    printf("=== B) from(std::optional<T>) 正确装箱 ===\n");
    StableIValue stack[] = {
        torch::stable::detail::from(torch::stable::Tensor(hx)),
        torch::stable::detail::from(
            torch::headeronly::IntHeaderOnlyArrayRef(nshape)),
        torch::stable::detail::from(std::optional<torch::stable::Tensor>()),
        torch::stable::detail::from(std::optional<double>(1e-6)),
    };
    AOTITorchError e =
        aoti_torch_call_dispatcher("aten::rms_norm", "", stack);
    printf("  返回码 %d\n", (int)e);
    AtenTensorHandle out =
        torch::stable::detail::to<AtenTensorHandle>(stack[0]);
    printf("  结果 numel=%lld\n",
           out ? (long long)reinterpret_cast<at::Tensor*>(out)->numel() : -1);
  } else {
    // C) 彻底绕开 StableIValue：c10::Stack + callBoxed
    printf("=== C) c10::Stack + OperatorHandle::callBoxed ===\n");
    c10::Stack stack;
    stack.push_back(c10::IValue(x));
    stack.push_back(c10::IValue(c10::List<int64_t>(nshape)));
    stack.push_back(c10::IValue());                       // weight = None
    stack.push_back(c10::IValue(1e-6));                   // eps
    c10::Dispatcher::singleton()
        .findSchemaOrThrow("aten::rms_norm", "")
        .callBoxed(&stack);
    printf("  stack.size=%zu\n", stack.size());
    at::Tensor out = stack[0].toTensor();
    printf("  结果 numel=%lld\n", (long long)out.numel());

    // 再试 SDPA（attn_mask=None, scale=有值 —— 最容易崩的组合）
    at::Tensor q = at::ones({1, 2, 4, 8}, at::TensorOptions().dtype(at::kFloat));
    c10::Stack s2;
    s2.push_back(c10::IValue(q));
    s2.push_back(c10::IValue(q));
    s2.push_back(c10::IValue(q));
    s2.push_back(c10::IValue());          // attn_mask = None
    s2.push_back(c10::IValue(0.0));       // dropout_p
    s2.push_back(c10::IValue(false));     // is_causal
    s2.push_back(c10::IValue(0.0883883476)); // scale
    s2.push_back(c10::IValue(false));     // enable_gqa
    c10::Dispatcher::singleton()
        .findSchemaOrThrow("aten::scaled_dot_product_attention", "")
        .callBoxed(&s2);
    printf("  SDPA 结果 numel=%lld\n", (long long)s2[0].toTensor().numel());
  }
  printf("  (没有崩溃)\n");
  return 0;
}
