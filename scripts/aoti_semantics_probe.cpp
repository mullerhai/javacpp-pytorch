// 探针：验证 AOTI dispatcher 路径的两个关键语义
//
//   Q1: aoti_torch_new_tensor_handle 是 move 还是 copy？
//       （如果是 move，源张量会被掏空 → 下游 to_ivalue 解引用空张量 → SIGSEGV）
//
//   Q2: 用 StableIValue 传 int[] 列表给 dispatcher，能不能跑通？
//       （官方 torch/csrc/stable/ops.h 就是这么做的）
//
//   Q3: stable::Tensor → StableIValue 这条链会不会再次掏空句柄？

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/inductor/aoti_torch/generated/c_shim_aten.h>
#include <torch/csrc/inductor/aoti_runtime/utils.h>
#include <torch/csrc/stable/tensor_struct.h>
#include <torch/csrc/stable/stableivalue_conversions.h>
#include <torch/csrc/stable/c/shim.h>

#include <ATen/ATen.h>
#include <cstdio>
#include <vector>

namespace sd = torch::stable::detail;

static void probeQ1() {
  printf("=== Q1: aoti_torch_new_tensor_handle 的语义 ===\n");
  at::Tensor t = at::ones({2, 3}, at::TensorOptions().dtype(at::kFloat));
  printf("  before: defined=%d numel=%lld\n", (int)t.defined(), (long)t.numel());

  AtenTensorHandle h = reinterpret_cast<AtenTensorHandle>(new at::Tensor(t));
  AtenTensorHandle out = nullptr;
  AOTITorchError e = aoti_torch_new_tensor_handle(h, &out);
  printf("  aoti_torch_new_tensor_handle -> err=%d\n", (int)e);

  at::Tensor* src = reinterpret_cast<at::Tensor*>(h);
  printf("  after:  src defined=%d numel=%lld\n",
         (int)src->defined(), (long)src->numel());
  printf("  => %s\n",
         src->defined() && src->numel() == 6 ? "COPY（源完好）" : "MOVE（源被掏空）");
  printf("\n");
}

static void probeQ3() {
  printf("=== Q3: stable::Tensor -> StableIValue 是否掏空句柄 ===\n");
  at::Tensor t = at::ones({2, 3}, at::TensorOptions().dtype(at::kFloat));
  AtenTensorHandle h = reinterpret_cast<AtenTensorHandle>(new at::Tensor(t));

  torch::stable::Tensor st(h);   // 接管所有权
  printf("  stable::Tensor 构造后\n");
  StableIValue iv = sd::from(st);
  printf("  from(stable::Tensor) ok, iv=%llu\n", (unsigned long long)iv);

  at::Tensor* src = reinterpret_cast<at::Tensor*>(h);
  printf("  src defined=%d numel=%lld\n", (int)src->defined(), (long)src->numel());
  printf("  => stable::Tensor 走的是「共享所有权」路线\n\n");
}

static void probeQ2() {
  printf("=== Q2: dispatcher 传 int[] 列表 ===\n");
  at::Tensor t = at::arange(6, at::TensorOptions().dtype(at::kFloat)).reshape({2, 3});
  AtenTensorHandle h = reinterpret_cast<AtenTensorHandle>(new at::Tensor(t));

  std::vector<int64_t> shape{3, 2};
  torch::headeronly::IntHeaderOnlyArrayRef ref{shape};

  StableIValue stack[2] = {
      sd::from(torch::stable::Tensor(h)),
      sd::from(ref),
  };
  printf("  stack[0]=%llu stack[1]=%llu\n",
         (unsigned long long)stack[0], (unsigned long long)stack[1]);

  AOTITorchError e = aoti_torch_call_dispatcher("aten::view", "", stack);
  printf("  aoti_torch_call_dispatcher(\"aten::view\") -> err=%d\n", (int)e);
  if (e == 0) {
    AtenTensorHandle out = sd::to<AtenTensorHandle>(stack[0]);
    at::Tensor* o = reinterpret_cast<at::Tensor*>(out);
    printf("  result: defined=%d sizes=[", (int)o->defined());
    for (int i = 0; i < o->dim(); i++) {
      printf("%lld ", (long)o->size(i));
    }
    printf("]\n");
  }
  printf("\n");
}

static void probeQ2b() {
  printf("=== Q2b: dispatcher 传 Tensor[] 列表（cat）===\n");
  at::Tensor a = at::ones({2, 3}, at::TensorOptions().dtype(at::kFloat));
  at::Tensor b = at::ones({2, 3}, at::TensorOptions().dtype(at::kFloat));
  AtenTensorHandle ha = reinterpret_cast<AtenTensorHandle>(new at::Tensor(a));
  AtenTensorHandle hb = reinterpret_cast<AtenTensorHandle>(new at::Tensor(b));

  std::vector<torch::stable::Tensor> parts;
  parts.push_back(torch::stable::Tensor(ha));
  parts.push_back(torch::stable::Tensor(hb));

  StableIValue stack[2] = {
      sd::from(parts),
      sd::from((int64_t)0),
  };
  AOTITorchError e = aoti_torch_call_dispatcher("aten::cat", "", stack);
  printf("  aoti_torch_call_dispatcher(\"aten::cat\") -> err=%d\n", (int)e);
  if (e == 0) {
    AtenTensorHandle out = sd::to<AtenTensorHandle>(stack[0]);
    at::Tensor* o = reinterpret_cast<at::Tensor*>(out);
    printf("  result: defined=%d dim=%d sizes=[", (int)o->defined(), (int)o->dim());
    for (int i = 0; i < o->dim(); i++) {
      printf("%lld ", (long)o->size(i));
    }
    printf("]\n");
  }
  printf("\n");
}

int main() {
  probeQ1();
  probeQ2();
  probeQ2b();
  probeQ3();
  printf("ALL PROBES DONE\n");
  return 0;
}
