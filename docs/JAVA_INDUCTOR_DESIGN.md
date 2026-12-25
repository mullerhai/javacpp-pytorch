# Java Inductor 复刻 —— 架构设计

## 目标
纯 Java（+ 生成的 C++）实现通用 AOTInductor：从任意 TorchScript/ATen 图生成真实融合 kernel 的 `.so`，
不依赖 Python，未来任意模型（Qwen3 / DeepSeek / Qwen2.5-VL）都可复用。

## 调研结论（torch 2.13, /Users/muller/miniconda3）

### C++ / Python 分界线
| 层次 | 实现 | 位置 |
|---|---|---|
| AOTI 运行期算子 C ABI | **C++**（已导出符号） | `torch/csrc/inductor/aoti_torch/c/shim.h` + `generated/c_shim_{cpu,mps,cuda}.h` |
| AOTI 运行期 ABI（容器/模型/spec） | **C++** | `torch/csrc/inductor/aoti_runtime/{interface.h,model.h,model_base.h}` |
| Inductor wrapper 代码生成 | Python | `_inductor/codegen/cpp_wrapper_{mps,gpu,cpu}.py` |
| Inductor kernel codegen（调度/融合/内存规划） | Python | `_inductor/{scheduler.py,ir.py,lowering.py,config.py}` |
| Inductor 入口 | Python → C++ pybind | `torch._inductor.aot_compile` |

**结论**：算子层 + 运行期 ABI 100% 在 C++，且**符号已导出到 libtorch_cpu.dylib**（实测 467 个
`aoti_torch_*`，其中 145 个是 `aoti_torch_mps_*`）。因此 Java 侧只需复刻 **wrapper codegen**
（把图翻译成调用 `aoti_torch_mps_*` 的 C++ 源码），编译成 `.so` 即可得到**真实 AOTI 级别**的
native kernel 路径 —— 不再走 `m.forward()` 解释器。

### 已确认可用的 MPS AOTI 算子（145 个，含 transformer 全部核心）
```
mm_out, addmm_out, bmm_out, add_, mul_, pow_, cat, permute, reshape,
scaled_dot_product_attention_math_for_mps, _scaled_dot_product_fused_attention_overrideable,
_embedding_bag, cumsum, cummax, mask, ...
```
shim 声明与导出符号一一对应（`c_shim_mps.h` 逐条核对通过）。

### 现有实现的瓶颈（已定位）
`aoti_export_impl.h` 的 `run_impl` 走 `m.forward(iv_ins)` —— TorchScript 解释器，
无融合、无 kernel 优化，~110ms/token ⇒ **9.0 tok/s**，而 eager MPS 是 192.8 tok/s。

## 方案：三层架构

```
┌─ 层 3: Java Inductor 编译器 (org.bytedeco.pytorch.inductor.JavaInductor) ────────────┐
│  1) 图捕获      : TorchScript Graph → 规范化 IR (Node/Op/Value)                      │
│  2) 降级/分解    : aten::linear→addmm, aten::silu→exp/mul, aten::softmax→exp/div …    │
│  3) 内存规划    : 常量内联、buffer 复用、shape 静态化                                │
│  4) 代码生成    : IR → C++ 源码（调用 aoti_torch_mps_* / aoti_torch_cpu_*）           │
│  5) 编译        : clang++ → .so（复用现有 find_compiler / detect_torch_dirs）          │
└──────────────────────────────────────────────────────────────────────────────────────┘
                                    ↓ 生成
┌─ 层 2: 生成的 C++ wrapper（模板化，复用 libtorch 头文件）────────────────────────┐
│  class AOTInductorModel : public AOTInductorModelBase<...> {                        │
│    void run_impl(AtenTensorHandle*, AtenTensorHandle*, ...) override {              │
│      // 每条 IR 节点 → 一行 aoti_torch_mps_xxx(...)                                │
│    }                                                                                │
│  };                                                                                │
│  // 外加 AOTI C ABI: AOTInductorModelContainerCreateWithDevice / Run / …           │
└──────────────────────────────────────────────────────────────────────────────────────┘
                                    ↓ 依赖
┌─ 层 1: libtorch 已导出的 AOTI C ABI（无需重写）───────────────────────────────────┐
│  aoti_torch_mps_mm_out / addmm_out / bmm_out / cat / permute / reshape / SDPA …    │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

## 关键设计决策

### D1. 不复刻 Inductor 的调度器（scheduler.py）—— 用「aten 调用直通」
Inductor 的价值在于 *融合 kernel*。但 AOTI 路径里，libtorch 已提供设备原生算子
（`aoti_torch_mps_mm_out` → MPS `addmm` kernel，非解释器、非 dispatcher overhead）。
把 aten 逐条直通到这些 C ABI，**已经消除了 TorchScript 解释器开销**（这是 9 → 192 tok/s
差距的主因）。第一版先做直通，保证正确性与数量级提升；
第二版再针对 **RoPE / RMSNorm / SwiGLU** 这三类做真融合 kernel codegen（手写 Metal）。

### D2. 用 `aoti_torch_mps_*` 而非 `at::Tensor` API
`at::Tensor` API 有 dispatcher + autograd + 引用计数开销；AOTI C ABI 走的是
`at::Tensor*` 直接指针，零 dispatcher 开销，且是 AOTI 官方 ABI（未来换 libtorch 版本不破）。

### D3. 图捕获用 `torch::jit::Graph` 而非 FX
纯 Java 侧没有 FX（FX 是 Python-only）。但 `torch::jit::Graph` 是 C++ 可用的，
且 `torch::jit::trace` 可在 Java 侧调（JavaCPP 已封装）。TorchScript 图
能表达 transformer 的全部算子。降级（decomposition）用 `torch::jit::run_frozen_graph` 或
直接手工做 pattern rewrite。

### D4. 常量处理
权重（`at::Tensor` 常量）→ 序列化成二进制 blob 内嵌进 `.so`（沿用现有 `ts_model.bin` 机制），
在 `run_impl` 里 `at::from_blob` 构造。避免每次推理重新加载。

## 实施步骤

1. **Java IR 层**：`JavaInductor`（图捕获 + IR + 降级 + 内存规划）
2. **C++ codegen 层**：`JavaInductorCodegen`（IR → C++ 源码字符串）
3. **编译器桥**：`InductorCompiler`（写文件 → clang++ → .so）
4. **AOTI 打包**：`InductorPt2Packer`（.so + 常量 + wrapper_metadata.json → .pt2）
5. **验证**：`InductorKvVerify`（加载 .pt2，跑 KV cache 增量解码）
6. **压测**：`InductorBench`（对比 eager MPS 192.8 tok/s，目标 ≥124 tok/s）

## 文件规划
```
src/main/java/org/bytedeco/pytorch/inductor/
  JavaInductor.java          — 主入口：trace → IR → codegen → compile → pt2
  InductorIr.java            — IR 数据结构（Node/Op/Value/Graph）
  InductorOp.java            — 算子枚举 + AOTI C ABI 名字映射
  InductorDecomposition.java  — aten 降级规则表
  InductorCodegen.java       — IR → C++ 源码
  InductorCompiler.java      — clang++ 调用
  InductorPt2Packer.java     — .pt2 打包
```

## 里程碑
- **M1**: IR 捕获 + C++ codegen 能生成合法 C++ 并编译成 .so（单算子级别验证）
- **M2**: Qwen3-0.6B 全图 codegen → .pt2 → 57 输出 KV 解码跑通（正确性）
- **M3**: 压测对比 eager，验证 ≥124 tok/s
- **M4**: 泛化到 DeepSeek-R1-Distill-1.5B / Qwen2.5-VL-3B
