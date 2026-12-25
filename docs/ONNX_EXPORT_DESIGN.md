# ONNX 导出：纯 C++ / libtorch 方案设计

## 目标
把 Python `torch.onnx.export()` 的能力搬到 Java 胶水层，支持两种模型对象：
- `torch::nn::Module`（含 Java 子类实现的 forward）
- `torch::jit::ScriptModule`（JitModule）

## 关键调研结论（已验证）

### 1. `export_onnx` 在 libtorch_cpu，纯 C++，无 Python 依赖
```
nm -u libtorch_cpu.dylib | grep -c "_Py[A-Z]"   ->  0
```
`torch::jit::export_onnx()` 定义在 `libtorch_cpu.dylib`：
`torch/csrc/jit/serialization/export.h`

它把一个 **已经是 ONNX 节点** 的 Graph 编码成 `onnx_torch::ModelProto`。
即：它只做「Graph(ONNX ops) -> ModelProto(protobuf bytes)」，
**不含 ATen -> ONNX 的转换**。

### 2. ATen -> ONNX 转换 (`ToONNX`/`BlockToONNX`/`NodeToONNX`) 需要 Python
- 实现在 `libtorch_python.dylib`（不在 libtorch_cpu）。
- `NodeToONNX` 里 `py::module::import("torch.onnx._internal.torchscript_exporter.utils")`
  去拿 Python 写的 symbolic 函数。
- PyTorch 2.15 已经删掉了 C++ 版的 `ATen/native/onnx/symbolic_opset*.h`
  （2.x 早期有，2.15 没有）。

**结论**：不能直接复用 libtorch 的 ToONNX。

### 3. `onnx/onnx_pb.h` 不在 libtorch include 里
libtorch 只 `forward declare` 了 `namespace ONNX_NAMESPACE { class ModelProto; }`。
但 **libtorch_cpu 内部完整实现了 `onnx_torch` protobuf 运行时**
（`onnx_torch::ModelProto`、`GraphProto`、`OpSchemaRegistry::Instance`、
`onnx_torch::shape_inference::InferShapes` 全部是 `T` 符号）。
protobuf 版本 3.21.12，headers 在 `include/google/protobuf`。

=> 需要自己提供 `onnx/onnx_pb.h`（namespace `onnx_torch`）。

### 4. protobuf 运行时可用
`nm -gU libtorch_cpu.dylib | grep -c google::protobuf` -> 248 个符号。
所以我们只需要 **头文件**，不需要链接 libprotobuf。

## 设计

### A. 自己写 `onnx/onnx_pb.h`
不能手写整个 ONNX proto（几千行）。方案：
- 只声明我们需要的最小 API surface，用 `onnx_torch` 命名空间，
  声明为「已定义在 libtorch_cpu 里」的外部符号（extern），
  由 libtorch_cpu 提供实现（ModelProto / GraphProto / NodeProto / TensorProto /
  ValueInfoProto / TypeProto / AttributeProto / OperatorSetIdProto / TensorShapeProto /
  Dimension / OpSchemaRegistry / shape_inference::InferShapes）。

问题：这些是 protobuf 生成类，成员函数签名非常具体（protobuf 3.21 生成代码）。
需要精确匹配，否则链接错误。

**更稳的方案**：不碰 protobuf 内部结构，直接用 `export_onnx` 的**返回值**。
`export_onnx` 返回 `std::shared_ptr<ModelProto>`，
而 `serialize_model_proto_to_string(const shared_ptr<ModelProto>&) -> std::string`
把 proto 序列化成 bytes！**这两个函数都在 libtorch_cpu，且不需要 onnx_pb.h**
（export.h 只 forward-declare ModelProto）。

=> **关键洞察：只要能构造出「ONNX 节点」的 Graph，就能拿到 ONNX bytes，
   完全不需要 onnx_pb.h。**

### B. ATen -> ONNX 转换：自己实现（纯 C++）
在 JNI shim header 里写一个 mini 转换器：
- 遍历 Graph 的每个 Node
- ATen op kind -> ONNX op name 的映射表
  (aten::add -> Add, aten::matmul -> MatMul, aten::relu -> Relu, ...)
- 直接改写 node kind 为 `onnx::<OpName>`（`Symbol::onnx("Add")`），
  让 `export_onnx` 的 `EncodeNode` 走 `node->kind().is_onnx()` 分支，
  自动设置正确的 domain/op_type。

这个方案的好处：
- 完全不碰 protobuf
- 复用 libtorch 已经实现好的 GraphEncoder（属性编码、类型编码、initializer 编码、
  TensorProto 序列化 全都在 libtorch_cpu 里）

### C. Module -> Graph
- **JitModule**: `module.get_method("forward").graph()` 直接拿到 Graph。
- **Module (eager)**: 需要 trace。用 `torch::jit::tracer::trace(...)` +
  `setTracingState`。tracer 在 libtorch_cpu，是纯 C++。

### D. Java 胶水层
`org.bytedeco.pytorch.onnx.ONNXExporter`：
- `export(Module, String file, ...)` / `export(JitModule, ...)`
- 参数对齐 Python `torch.onnx.export`:
  input_names, output_names, opset_version, do_constant_folding,
  dynamic_axes, keep_initializers_as_inputs, training, operator_export_type,
  export_params, verbose, custom_opsets, add_node_names

## 待验证
- [ ] `tracer::trace` 能否在纯 C++ 下对 nn::Module 记录出 graph
- [ ] 改写 node kind 为 onnx:: 之后 export_onnx 是否正确输出
- [ ] attribute 编码：aten 节点的 attribute 名与 ONNX 不同（如 aten::conv2d 的
      `weight`/`bias`/`stride` vs onnx::Conv 的 `W`/`B`/`strides`），
      需要在转换时重命名。
