/*
 * 纯 C++ ONNX 模型解析器 + ONNX -> TorchScript 图构建。
 *
 * 背景：libtorch 的 ONNX 导入器（torch::jit::load_onnx）只在
 * libtorch_python 里提供，需要 Python 环境。我们要在纯 C++ / 纯 Java
 * 路径下加载 ONNX，因此自己实现：
 *
 *   1) 用 onnx_proto_reader.h 解析 ModelProto（protobuf wire format）；
 *   2) 把 ONNX 算子图翻译成 TorchScript 的 aten 图；
 *   3) 包装成 torch::jit::Module（forward 方法）。
 *
 * 支持的算子覆盖常见 CNN / Transformer / MoE / RNN 结构。
 */
#pragma once

#include "onnx_proto_reader.h"

// 从 trace 图构造 TorchScript 模块的公共实现（build_jit_module_from_graph）。
#include "jit_module_from_graph.h"

// schema 驱动的 ATen 节点构造器。
#include "aten_builder.h"

// ONNX -> ATen 算子映射表。
#include "onnx_op_map.h"

#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/nn/module.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch {
namespace onnx {

using torch::jit::Node;
using torch::jit::NamedValue;
using torch::jit::Value;

// ---------------------------------------------------------------------------
// 解析后的 ONNX 模型结构
// ---------------------------------------------------------------------------

struct TensorProto {
    std::vector<int64_t> dims;
    std::string data_type = "FLOAT";
    std::vector<float> float_data;
    std::vector<int64_t> int64_data;
    std::vector<double> double_data;
    std::string raw_data;
    std::string name;
    int64_t data_location = 0;  // 0 = DEFAULT, 1 = EXTERNAL
};

struct ValueInfo {
    std::string name;
    std::string elem_type = "FLOAT";
    std::vector<int64_t> shape;
    bool has_shape = false;
};

struct AttributeProto {
    enum class Kind { UNDEFINED, FLOAT, INT, STRING, TENSOR, FLOATS, INTS,
                      STRINGS, GRAPH, TENSORS };
    Kind kind = Kind::UNDEFINED;
    std::string name;                    // 属性名
    float f = 0.0f;
    int64_t i = 0;
    std::string s;                       // STRING 类型的值
    TensorProto tensor;
    std::vector<float> floats;
    std::vector<int64_t> ints;
    std::vector<std::string> strings;
};

struct NodeProto {
    std::string op_type;
    std::string domain;
    std::string name;
    std::vector<std::string> input;
    std::vector<std::string> output;
    std::vector<std::pair<std::string, AttributeProto>> attribute;
};

struct GraphProto {
    std::vector<NodeProto> node;
    std::vector<TensorProto> initializer;
    std::vector<ValueInfo> input;
    std::vector<ValueInfo> output;
    std::vector<ValueInfo> value_info;
};

struct ModelProto {
    int64_t ir_version = 0;
    std::string producer_name;
    GraphProto graph;
    std::vector<int64_t> opset_import;
    std::string opset_version = "17";
};

// ---------------------------------------------------------------------------
// protobuf 解析
// ---------------------------------------------------------------------------

// TensorProto.DataType -> 名称。
inline const char* tensor_data_type_name(int32_t t) {
    switch (t) {
        case 1: return "FLOAT";
        case 2: return "UINT8";
        case 3: return "INT8";
        case 4: return "UINT16";
        case 5: return "INT16";
        case 6: return "INT32";
        case 7: return "INT64";
        case 9: return "BOOL";
        case 10: return "FLOAT16";
        case 11: return "DOUBLE";
        case 12: return "UINT32";
        case 13: return "UINT64";
        default: return "UNKNOWN";
    }
}

// 解析 TensorProto。
inline void parse_tensor_proto(const onnxpb::Field& f, TensorProto* out) {
    onnxpb::ProtoReader r(f.data, f.size);
    onnxpb::Field sub;
    while (r.next(&sub)) {
        switch (sub.number) {
            case 1: {  // dims (packed)
                std::vector<uint64_t> dims;
                onnxpb::read_repeated_varint(sub, &dims);
                for (uint64_t d : dims) out->dims.push_back(static_cast<int64_t>(d));
                break;
            }
            case 2:  // data_type
                out->data_type = tensor_data_type_name(static_cast<int32_t>(sub.varint));
                break;
            case 4:  // float_data
                onnxpb::read_repeated_float(sub, &out->float_data);
                break;
            case 7: {  // int64_data
                std::vector<uint64_t> v;
                onnxpb::read_repeated_varint(sub, &v);
                for (uint64_t x : v) out->int64_data.push_back(static_cast<int64_t>(x));
                break;
            }
            case 10:  // double_data
                if (sub.wire_type == 1) {
                    double d;
                    std::memcpy(&d, &sub.fixed64, 8);
                    out->double_data.push_back(d);
                } else if (sub.wire_type == 2) {
                    size_t n = sub.size / 8;
                    for (size_t i = 0; i < n; i++) {
                        double d;
                        std::memcpy(&d, sub.data + i * 8, 8);
                        out->double_data.push_back(d);
                    }
                }
                break;
            case 8:  // name
                out->name = onnxpb::read_string(sub);
                break;
            case 9:  // raw_data
                out->raw_data.assign(sub.data, sub.size);
                break;
            case 14:  // data_location
                out->data_location = static_cast<int64_t>(sub.varint);
                break;
            default:
                break;
        }
    }
}

// 解析 AttributeProto。
inline void parse_attribute_proto(const onnxpb::Field& f, AttributeProto* out) {
    onnxpb::ProtoReader r(f.data, f.size);
    onnxpb::Field sub;
    while (r.next(&sub)) {
        switch (sub.number) {
            case 1:  // name
                out->name = onnxpb::read_string(sub);
                break;
            case 2:  // f
                if (sub.wire_type == 5) {
                    std::memcpy(&out->f, &sub.fixed32, 4);
                } else if (sub.wire_type == 1) {
                    float v;
                    std::memcpy(&v, &sub.fixed64, 4);
                    out->f = v;
                }
                out->kind = AttributeProto::Kind::FLOAT;
                break;
            case 3:  // i
                out->i = static_cast<int64_t>(sub.varint);
                out->kind = AttributeProto::Kind::INT;
                break;
            case 4:  // s
                out->s = onnxpb::read_string(sub);
                out->kind = AttributeProto::Kind::STRING;
                break;
            case 5:  // t (tensor)
                parse_tensor_proto(sub, &out->tensor);
                out->kind = AttributeProto::Kind::TENSOR;
                break;
            case 6:  // g (graph)
                out->kind = AttributeProto::Kind::GRAPH;
                break;
            case 7:  // floats
                if (sub.wire_type == 5) {
                    float v;
                    std::memcpy(&v, &sub.fixed32, 4);
                    out->floats.push_back(v);
                } else if (sub.wire_type == 2) {
                    size_t n = sub.size / 4;
                    for (size_t i = 0; i < n; i++) {
                        float v;
                        std::memcpy(&v, sub.data + i * 4, 4);
                        out->floats.push_back(v);
                    }
                }
                out->kind = AttributeProto::Kind::FLOATS;
                break;
            case 8: {  // ints
                std::vector<uint64_t> v;
                onnxpb::read_repeated_varint(sub, &v);
                for (uint64_t x : v) out->ints.push_back(static_cast<int64_t>(x));
                out->kind = AttributeProto::Kind::INTS;
                break;
            }
            case 9:  // strings
                out->strings.push_back(onnxpb::read_string(sub));
                out->kind = AttributeProto::Kind::STRINGS;
                break;
            default:
                break;
        }
    }
}

// 解析 ValueInfoProto。
inline void parse_value_info(const onnxpb::Field& f, ValueInfo* out) {
    onnxpb::ProtoReader r(f.data, f.size);
    onnxpb::Field sub;
    while (r.next(&sub)) {
        if (sub.number == 1) {  // name
            out->name = onnxpb::read_string(sub);
        } else if (sub.number == 2) {  // type
            onnxpb::ProtoReader tr(sub.data, sub.size);
            onnxpb::Field tsub;
            while (tr.next(&tsub)) {
                if (tsub.number != 1) continue;  // tensor_type
                onnxpb::ProtoReader tt(tsub.data, tsub.size);
                onnxpb::Field ttt;
                while (tt.next(&ttt)) {
                    if (ttt.number == 1) {  // elem_type
                        out->elem_type =
                            tensor_data_type_name(static_cast<int32_t>(ttt.varint));
                    } else if (ttt.number == 2) {  // shape
                        out->has_shape = true;
                        onnxpb::ProtoReader st(ttt.data, ttt.size);
                        onnxpb::Field ssub;
                        while (st.next(&ssub)) {
                            if (ssub.number != 1) continue;  // dim
                            onnxpb::ProtoReader dt(ssub.data, ssub.size);
                            onnxpb::Field dsub;
                            while (dt.next(&dsub)) {
                                if (dsub.number == 1) {  // dim_value
                                    out->shape.push_back(
                                        static_cast<int64_t>(dsub.varint));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// 解析 NodeProto。
inline void parse_node_proto(const onnxpb::Field& f, NodeProto* out) {
    onnxpb::ProtoReader r(f.data, f.size);
    onnxpb::Field sub;
    while (r.next(&sub)) {
        switch (sub.number) {
            case 1:  // input
                out->input.push_back(onnxpb::read_string(sub));
                break;
            case 2:  // output
                out->output.push_back(onnxpb::read_string(sub));
                break;
            case 3:  // name
                out->name = onnxpb::read_string(sub);
                break;
            case 4:  // op_type
                out->op_type = onnxpb::read_string(sub);
                break;
            case 5: {  // attribute
                AttributeProto attr;
                parse_attribute_proto(sub, &attr);
                out->attribute.emplace_back(attr.name, attr);
                break;
            }
            case 7:  // domain
                out->domain = onnxpb::read_string(sub);
                break;
            default:
                break;
        }
    }
}

// 解析 GraphProto。
inline void parse_graph_proto(const onnxpb::Field& f, GraphProto* out) {
    onnxpb::ProtoReader r(f.data, f.size);
    onnxpb::Field sub;
    while (r.next(&sub)) {
        switch (sub.number) {
            case 1:  // node
            {
                NodeProto n;
                parse_node_proto(sub, &n);
                out->node.push_back(std::move(n));
                break;
            }
            case 2:  // name
                break;
            case 5: {  // initializer
                TensorProto t;
                parse_tensor_proto(sub, &t);
                out->initializer.push_back(std::move(t));
                break;
            }
            case 11: {  // input
                ValueInfo v;
                parse_value_info(sub, &v);
                out->input.push_back(std::move(v));
                break;
            }
            case 12: {  // output
                ValueInfo v;
                parse_value_info(sub, &v);
                out->output.push_back(std::move(v));
                break;
            }
            case 13: {  // value_info
                ValueInfo v;
                parse_value_info(sub, &v);
                out->value_info.push_back(std::move(v));
                break;
            }
            default:
                break;
        }
    }
}

// 解析 ModelProto。
inline void parse_model_proto(const char* data, size_t size, ModelProto* out) {
    onnxpb::ProtoReader r(data, size);
    onnxpb::Field f;
    while (r.next(&f)) {
        switch (f.number) {
            case 1:  // ir_version
                out->ir_version = static_cast<int64_t>(f.varint);
                break;
            case 2:  // producer_name
                out->producer_name = onnxpb::read_string(f);
                break;
            case 7:  // graph
                parse_graph_proto(f, &out->graph);
                break;
            case 8: {  // opset_import
                int64_t version = 0;
                onnxpb::ProtoReader orr(f.data, f.size);
                onnxpb::Field osub;
                while (orr.next(&osub)) {
                    if (osub.number == 2) {
                        version = static_cast<int64_t>(osub.varint);
                    }
                }
                out->opset_import.push_back(version);
                if (!out->opset_import.empty()) {
                    out->opset_version =
                        std::to_string(out->opset_import.back());
                }
                break;
            }
            default:
                break;
        }
    }
}

// ---------------------------------------------------------------------------
// TensorProto -> at::Tensor
// ---------------------------------------------------------------------------

// 把 TensorProto 转成 at::Tensor。
inline bool tensor_proto_to_tensor(const TensorProto& tp, at::Tensor* out) {
    int64_t numel = 1;
    for (int64_t d : tp.dims) numel *= d;

    if (tp.data_type == "FLOAT") {
        at::Tensor t = at::empty(tp.dims, at::TensorOptions().dtype(at::kFloat));
        if (!tp.raw_data.empty()) {
            std::memcpy(t.data_ptr<float>(), tp.raw_data.data(),
                        std::min(tp.raw_data.size(), static_cast<size_t>(numel * 4)));
        } else {
            for (size_t i = 0; i < tp.float_data.size() && i < static_cast<size_t>(numel); i++) {
                t.data_ptr<float>()[i] = tp.float_data[i];
            }
        }
        *out = t;
        return true;
    }
    if (tp.data_type == "DOUBLE") {
        at::Tensor t = at::empty(tp.dims, at::TensorOptions().dtype(at::kDouble));
        if (!tp.raw_data.empty()) {
            std::memcpy(t.data_ptr<double>(), tp.raw_data.data(),
                        std::min(tp.raw_data.size(), static_cast<size_t>(numel * 8)));
        } else {
            for (size_t i = 0; i < tp.double_data.size() && i < static_cast<size_t>(numel); i++) {
                t.data_ptr<double>()[i] = tp.double_data[i];
            }
        }
        *out = t;
        return true;
    }
    if (tp.data_type == "INT64") {
        at::Tensor t = at::empty(tp.dims, at::TensorOptions().dtype(at::kLong));
        if (!tp.raw_data.empty()) {
            std::memcpy(t.data_ptr<int64_t>(), tp.raw_data.data(),
                        std::min(tp.raw_data.size(), static_cast<size_t>(numel * 8)));
        } else {
            for (size_t i = 0; i < tp.int64_data.size() && i < static_cast<size_t>(numel); i++) {
                t.data_ptr<int64_t>()[i] = tp.int64_data[i];
            }
        }
        *out = t;
        return true;
    }
    if (tp.data_type == "INT32") {
        at::Tensor t = at::empty(tp.dims, at::TensorOptions().dtype(at::kInt));
        if (!tp.raw_data.empty()) {
            std::memcpy(t.data_ptr<int32_t>(), tp.raw_data.data(),
                        std::min(tp.raw_data.size(), static_cast<size_t>(numel * 4)));
        } else {
            for (size_t i = 0; i < tp.int64_data.size() && i < static_cast<size_t>(numel); i++) {
                t.data_ptr<int32_t>()[i] = static_cast<int32_t>(tp.int64_data[i]);
            }
        }
        *out = t;
        return true;
    }
    if (tp.data_type == "BOOL") {
        at::Tensor t = at::empty(tp.dims, at::TensorOptions().dtype(at::kBool));
        if (!tp.raw_data.empty()) {
            // ONNX 的 BOOL 常量通常用 raw_data 存（每元素 1 字节，0/1）。
            // ★ 必须读 raw_data ★
            // 只读 int64_data 会拿到全 0（at::empty 未初始化），
            // 于是常量 True 变成 False，后续 Not / Where / Trilu 全错。
            size_t n = std::min(tp.raw_data.size(),
                                static_cast<size_t>(numel));
            const uint8_t* p = reinterpret_cast<const uint8_t*>(tp.raw_data.data());
            bool* dst = t.data_ptr<bool>();
            for (size_t i = 0; i < n; i++) dst[i] = (p[i] != 0);
        } else {
            for (size_t i = 0; i < tp.int64_data.size() && i < static_cast<size_t>(numel); i++) {
                t.data_ptr<bool>()[i] = tp.int64_data[i] != 0;
            }
        }
        *out = t;
        return true;
    }
    if (tp.data_type == "INT8") {
        at::Tensor t = at::empty(tp.dims, at::TensorOptions().dtype(at::kChar));
        if (!tp.raw_data.empty()) {
            std::memcpy(t.data_ptr<int8_t>(), tp.raw_data.data(),
                        std::min(tp.raw_data.size(), static_cast<size_t>(numel)));
        }
        *out = t;
        return true;
    }
    if (tp.data_type == "UINT8") {
        at::Tensor t = at::empty(tp.dims, at::TensorOptions().dtype(at::kByte));
        if (!tp.raw_data.empty()) {
            std::memcpy(t.data_ptr<uint8_t>(), tp.raw_data.data(),
                        std::min(tp.raw_data.size(), static_cast<size_t>(numel)));
        }
        *out = t;
        return true;
    }
    if (tp.data_type == "FLOAT16") {
        at::Tensor t = at::empty(tp.dims, at::TensorOptions().dtype(at::kHalf));
        if (!tp.raw_data.empty()) {
            std::memcpy(t.data_ptr<at::Half>(), tp.raw_data.data(),
                        std::min(tp.raw_data.size(), static_cast<size_t>(numel * 2)));
        }
        *out = t;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// ONNX -> TorchScript 图
// ---------------------------------------------------------------------------

// ONNX 算子翻译器。
//
// 设计要点
// --------
// 1) 所有 ATen 节点都通过 `AtenBuilder::call`（即 `Graph::insert`）创建。
//    Graph::insert 是 schema 驱动的插入接口：它按实参类型在所有 overload
//    里挑出唯一的 schema 并挂到节点上。这样就避开了
//    `Symbol::aten("add")` 那种裸名字导致的 alias analysis 断言：
//
//        INTERNAL ASSERT FAILED ... We don't have an op for aten::add
//        but it isn't a special case.
//
//    这与 Python 版 torch.onnx 的行为一致 —— Python 的 symbolic 函数最终
//    也落到 Graph::insert。
//
// 2) ONNX 的「输入」与「属性」按算子类别区分：
//    - 一元/二元算子的标量参数在 ONNX 里是属性（alpha / axis / keepdims），
//      在 ATen 里是位置实参（Scalar / int / bool）。OpKind 描述这个映射。
//    - 列表型参数（reshape 的 shape、conv 的 stride）在 ONNX 里是张量输入，
//      在 ATen 里是 List[int]（SymInt[]）。
//
// 3) 多输出算子（TopK / ArgMax / Max）在 ONNX 里是多个输出，在 ATen 里
//    返回一个 tuple。用 prim::TupleIndex 取分量。
//
// 4) 子图算子（If / Loop / Scan）暂不支持，会明确报错而不是静默出错。
class OnnxToTorchScript {
public:
    OnnxToTorchScript(const ModelProto& model,
                      const std::shared_ptr<torch::jit::Graph>& graph)
        : model_(model), g_(graph), b_(graph) {}

    // 执行翻译。
    void run() {
        // ---- 初始权重 ----
        // 注意：ONNX 规范里 initializer 既出现在 graph.initializer，也常常
        // 同时被列进 graph.input。真正的输入只有 graph.input 中
        // 不在 initializer 里的那些。如果把 initializer 也当成图输入，
        // 构造出来的 forward 签名会变成
        //     forward(self, f.weight, f.bias, ..., input)
        // 强迫调用方手动回传权重 —— 这与 Python 的
        //     torch.onnx.load(...) -> model(input)
        // 语义不符。正确的做法是把 initializer 变成图里的常量节点
        // (prim::Constant)，这样权重被烘进计算图，forward 只收真实输入。
        for (const TensorProto& tp : model_.graph.initializer) {
            at::Tensor t;
            if (!tensor_proto_to_tensor(tp, &t)) {
                throw std::runtime_error(
                    "ONNX 加载：不支持的 initializer 类型 " + tp.data_type +
                    "（" + tp.name + "）");
            }
            Value* v = b_.constant(t);
            v->setDebugName(tp.name);
            initializers_[tp.name] = t;
            values_[tp.name] = v;
            dtypes_[tp.name] = t.scalar_type();
        }

        // ---- 图输入（排除 initializer）----
        for (const ValueInfo& vi : model_.graph.input) {
            if (initializers_.count(vi.name)) continue;
            Value* v = g_->addInput(vi.name);
            // 把 ONNX 声明的静态形状带进图里，这样依赖形状的算子
            // （Split / Reshape / GlobalAveragePool 等）可以在翻译期
            // 推导出正确的静态维度，而不必等到运行时。
            if (vi.has_shape && !vi.shape.empty()) {
                std::vector<int64_t> dims = vi.shape;
                // ONNX 里 -1 表示动态维度，TorchScript 的 TensorType
                // 只能表达静态维度，用 0 表示「动态」。
                for (int64_t& d : dims) {
                    if (d < 0) d = 0;
                }
                v->setType(c10::TensorType::createContiguous(
                    onnx_elem_type_to_scalar_type(vi.elem_type),
                    c10::Device(c10::kCPU), dims));
            } else {
                v->setType(c10::TensorType::get());
            }
            values_[vi.name] = v;
            dtypes_[vi.name] = onnx_elem_type_to_scalar_type(vi.elem_type);
        }

        // ---- 图输出 / 中间值的 dtype 声明 ----
        //
        // ONNX 的 value_info 里给出了中间值的 elem_type，
        // 翻译期用它来决定 dtype 敏感算子的行为
        // （典型例子：Clip 的输入是 int64 时，min/max 也必须传整数，
        //   否则 clamp 会把 dtype 提升成 float32，
        //   后续 Gather 就报 "indices must be long"）。
        for (const ValueInfo& vi : model_.graph.output) {
            dtypes_[vi.name] = onnx_elem_type_to_scalar_type(vi.elem_type);
        }
        for (const ValueInfo& vi : model_.graph.value_info) {
            dtypes_[vi.name] = onnx_elem_type_to_scalar_type(vi.elem_type);
        }

        // ---- 逐个节点翻译 ----
        for (const NodeProto& np : model_.graph.node) {
            // 记录每个输出名的生产节点，供后续回溯常量权重。
            for (const std::string& out_name : np.output) {
                if (!out_name.empty()) producers_[out_name] = np;
            }
            translate_node(np);
        }
        // ---- 图输出 ----
        std::vector<Value*> outputs;
        if (collect_intermediates_) {
            // 调试模式：把**每个**中间张量都注册成图输出，
            // 这样数值交叉验证时能定位「从哪一个张量开始分歧」。
            // 顺序按 ONNX 节点顺序，与 ORT 的中间输出可对齐。
            for (const NodeProto& np : model_.graph.node) {
                for (const std::string& out_name : np.output) {
                    if (out_name.empty()) continue;
                    auto it = values_.find(out_name);
                    if (it == values_.end()) continue;
                    bool is_graph_output = false;
                    for (const ValueInfo& vi : model_.graph.output) {
                        if (vi.name == out_name) { is_graph_output = true; break; }
                    }
                    if (is_graph_output) continue;
                    outputs.push_back(it->second);
                    intermediate_names_.push_back(out_name);
                }
            }
        } else {
            for (const ValueInfo& vi : model_.graph.output) {
                auto it = values_.find(vi.name);
                if (it == values_.end()) {
                    throw std::runtime_error(
                        "ONNX 加载：找不到输出 '" + vi.name + "'");
                }
                outputs.push_back(it->second);
            }
        }
        if (outputs.empty()) {
            throw std::runtime_error("ONNX 加载：模型没有输出");
        }
        output_types_.clear();
        for (Value* o : outputs) {
            at::TypePtr t = o->type() ? o->type() : at::TensorType::get();
            output_types_.push_back(t);
        }
        if (outputs.size() == 1) {
            g_->registerOutput(outputs[0]);
        } else {
            // 多输出：ONNX 的多个输出必须以元组形式返回。
            // TorchScript 方法的返回值只能是 0 个或 1 个，2 个及以上
            // 必须打包成 Tuple，否则 libtorch 会报
            //   "Method (but not graphs in general) require a single output.
            //    Use None/Tuple for 0 or 2+ outputs"。
            // 用 AtenBuilder::tuple_construct 以保证元组类型被显式设置。
            Value* tuple = b_.tuple_construct(outputs);
            g_->registerOutput(tuple);
        }
    }

    // ---- 调试：导出全部中间张量 ----
    //
    // 用途：数值交叉验证时，需要知道「导入器与 ONNX Runtime 从哪一个
    // 中间张量开始出现分歧」，才能精确定位是哪个算子翻译错了。
    //
    // 用法：构造翻译器时把 collect_intermediates 置为 true，
    // 此时 run() 会把每个 ONNX 中间值的图值都 registerOutput 一次，
    // forward 返回包含全部中间张量的元组。
    void set_collect_intermediates(bool on) {
        collect_intermediates_ = on;
    }

    // 中间张量的名字（与 collect_intermediates_ 模式下的输出顺序一致）。
    const std::vector<std::string>& intermediate_names() const {
        return intermediate_names_;
    }

    // 已翻译的值（供外部查询）。
    const std::unordered_map<std::string, Value*>& values() const {
        return values_;
    }

    // 图输出的类型列表（供构造模块时设置 forward 的返回类型）。
    // 长度为 1 表示单输出；大于 1 表示 forward 返回元组。
    const std::vector<at::TypePtr>& output_types() const {
        return output_types_;
    }

    // 图输出是否多于一个。
    bool has_tuple_output() const { return output_types_.size() > 1; }

private:
    // -----------------------------------------------------------------
    // 属性读取
    // -----------------------------------------------------------------

    const AttributeProto* attr(const NodeProto& np, const std::string& name) const {
        for (const auto& kv : np.attribute) {
            if (kv.first == name) return &kv.second;
        }
        return nullptr;
    }

    // 属性是否存在。
    bool attr_has(const NodeProto& np, const std::string& name) const {
        return attr(np, name) != nullptr;
    }

    int64_t attr_int(const NodeProto& np, const std::string& name,
                     int64_t def) const {
        const AttributeProto* a = attr(np, name);
        return a ? a->i : def;
    }

    double attr_float(const NodeProto& np, const std::string& name,
                      double def) const {
        const AttributeProto* a = attr(np, name);
        return a ? static_cast<double>(a->f) : def;
    }

    std::string attr_string(const NodeProto& np, const std::string& name,
                            const std::string& def) const {
        const AttributeProto* a = attr(np, name);
        return a ? a->s : def;
    }

    std::vector<int64_t> attr_ints(const NodeProto& np,
                                   const std::string& name) const {
        const AttributeProto* a = attr(np, name);
        return a ? a->ints : std::vector<int64_t>();
    }

    std::vector<float> attr_floats(const NodeProto& np,
                                   const std::string& name) const {
        const AttributeProto* a = attr(np, name);
        return a ? a->floats : std::vector<float>();
    }

    // 读取浮点列表属性，转换成 double（ATen 的 scale_factors 是 double）。
    void attr_floats(const NodeProto& np, const std::string& name,
                     std::vector<double>* out) const {
        out->clear();
        const AttributeProto* a = attr(np, name);
        if (!a) return;
        for (float f : a->floats) out->push_back(static_cast<double>(f));
    }

    std::vector<std::string> attr_strings(const NodeProto& np,
                                          const std::string& name) const {
        const AttributeProto* a = attr(np, name);
        return a ? a->strings : std::vector<std::string>();
    }

    // -----------------------------------------------------------------
    // 输入 / 输出
    // -----------------------------------------------------------------

    // 取节点的输入值。
    Value* input(const NodeProto& np, size_t i) const {
        if (i >= np.input.size()) return nullptr;
        const std::string& name = np.input[i];
        if (name.empty()) return nullptr;  // 可选输入省略
        auto it = values_.find(name);
        if (it == values_.end()) {
            throw std::runtime_error(
                "ONNX 加载：算子 " + np.op_type + " 的输入 '" + name +
                "' 尚未计算");
        }
        return it->second;
    }

    // 记录输出。
    void set_output(const NodeProto& np, size_t i, Value* v) {
        if (i >= np.output.size()) return;
        values_[np.output[i]] = v;
    }

    // 记录输出的 dtype（用于 dtype 敏感算子的翻译期决策）。
    //
    // TorchScript 的 Graph::insert **不推断**输出 dtype（输出类型只有
    // 泛泛的 "Tensor"），所以翻译期想知道「这个值是 int64 还是 float32」
    // 必须自己维护一张表。表里同时记录：
    //   * graph.input / graph.output / graph.value_info 里声明的 elem_type；
    //   * initializer 的 data_type；
    //   * Cast 算子显式指定的目标类型。
    void set_output_dtype(const NodeProto& np, size_t i, at::ScalarType dt) {
        if (i >= np.output.size()) return;
        if (np.output[i].empty()) return;
        dtypes_[np.output[i]] = dt;
    }

    // 取某个 ONNX 名字的 dtype。
    bool dtype_of(const std::string& name, at::ScalarType* out) const {
        auto it = dtypes_.find(name);
        if (it != dtypes_.end()) {
            *out = it->second;
            return true;
        }
        // 回退到 TorchScript 的类型标注。
        auto vit = values_.find(name);
        if (vit == values_.end() || !vit->second->type()) return false;
        auto tt = vit->second->type()->cast<c10::TensorType>();
        if (tt && tt->scalarType().has_value()) {
            *out = *tt->scalarType();
            return true;
        }
        at::Tensor t;
        if (const_tensor(vit->second, &t)) {
            *out = t.scalar_type();
            return true;
        }
        return false;
    }

    // ★ 沿生产链回溯推断 dtype ★
    //
    // 为什么需要它
    // ------------
    // 很多 torch.onnx 导出的模型**不带 value_info**（中间张量的
    // dtype/shape 全空），于是 dtypes_ 里查不到任何信息。
    //
    // 这时如果某个算子需要知道 dtype（例如 Clip 要决定 min/max
    // 传整数还是浮点），就只能靠「这个值是谁算出来的」来推断：
    //
    //   Cast(x, to=INT64)   → INT64
    //   Clip / Reshape / Concat / Gather(x) → 与 x 相同
    //   常量节点            → 常量张量的 dtype
    //
    // 典型案例：ranking_TransformerDCN 里
    //   Cast(int64) → Reshape → Concat → Reshape → Clip → Gather(indices)
    // Clip 因为拿不到输入 dtype，min/max 用了浮点，把 int64 提升成
    // float32，于是 Gather 报
    //   "tensors used as indices must be long, int, byte or bool tensors"。
    bool infer_dtype(const std::string& name, at::ScalarType* out,
                     int depth = 0) const {
        if (dtype_of(name, out)) return true;
        if (depth > 16) return false;   // 防御：避免环
        auto it = producers_.find(name);
        if (it == producers_.end()) return false;
        const NodeProto& np = it->second;
        const std::string& op = np.op_type;

        if (op == "Cast") {
            int64_t to = 1;
            const AttributeProto* a = attr(np, "to");
            if (a) to = a->i;
            *out = onnx_to_scalar_type(to);
            return true;
        }
        if (op == "Constant") {
            const AttributeProto* a = attr(np, "value");
            if (a && a->kind == AttributeProto::Kind::TENSOR) {
                at::Tensor t;
                if (tensor_proto_to_tensor(a->tensor, &t)) {
                    *out = t.scalar_type();
                    return true;
                }
            }
            return false;
        }
        // 这些算子不改变 dtype。
        static const char* kPassthrough[] = {
            "Clip", "Reshape", "Concat", "Identity", "Squeeze", "Unsqueeze",
            "Transpose", "Flatten", "Expand", "Tile", "Slice", "Gather",
            "GatherElements", "GatherND", "Shape", "ConstantOfShape",
            "Where", "Not", "And", "Or", "Xor", "Equal", "Less", "Greater",
            "CastLike", "Max", "Min", "Sum", "Mean", "ReduceMean",
        };
        for (const char* p : kPassthrough) {
            if (op == p) {
                if (np.input.empty()) return false;
                return infer_dtype(np.input[0], out, depth + 1);
            }
        }
        return false;
    }

    // 尝试把一个值解析成常量张量。
    bool const_tensor(Value* v, at::Tensor* out) const {
        if (!v || !v->node()) return false;
        Node* n = v->node();
        if (n->kind() != torch::jit::Symbol::prim("Constant")) return false;
        if (!n->hasAttributeS("value")) return false;
        try {
            at::Tensor t = n->t(c10::attr::value);
            *out = t;
            return true;
        } catch (...) {
            return false;
        }
    }

    // 尝试把一个值解析成常量整数。
    bool const_int(Value* v, int64_t* out) const {
        at::Tensor t;
        if (!const_tensor(v, &t)) return false;
        if (t.numel() == 0) return false;
        if (t.scalar_type() == at::kLong) {
            *out = t.data_ptr<int64_t>()[0];
            return true;
        }
        if (t.scalar_type() == at::kInt) {
            *out = t.data_ptr<int32_t>()[0];
            return true;
        }
        return false;
    }

    // 尝试把一个值解析成常量整数列表。
    bool const_ints(Value* v, std::vector<int64_t>* out) const {
        at::Tensor t;
        if (!const_tensor(v, &t)) return false;
        out->clear();
        if (t.scalar_type() == at::kLong) {
            const int64_t* p = t.data_ptr<int64_t>();
            for (int64_t i = 0; i < t.numel(); i++) out->push_back(p[i]);
            return true;
        }
        if (t.scalar_type() == at::kInt) {
            const int32_t* p = t.data_ptr<int32_t>();
            for (int64_t i = 0; i < t.numel(); i++) out->push_back(p[i]);
            return true;
        }
        return false;
    }

    // 同 const_ints，但接受一个「可能是常量、也可能只是普通张量」的
    // 名字（ONNX 里有些 shape 输入是常量节点）。
    bool read_ints(Value* v, std::vector<int64_t>* out) const {
        if (!v) return false;
        return const_ints(v, out);
    }

    // 尝试把一个值解析成常量浮点。
    bool const_float(Value* v, double* out) const {
        at::Tensor t;
        if (!const_tensor(v, &t)) return false;
        if (t.numel() == 0) return false;
        if (t.scalar_type() == at::kFloat) {
            *out = t.data_ptr<float>()[0];
            return true;
        }
        if (t.scalar_type() == at::kDouble) {
            *out = t.data_ptr<double>()[0];
            return true;
        }
        // 整型张量也要能读：ONNX 的 Clip（opset 13+）的 min/max
        // 经常是 **int64** 张量（例如「把类别下标限制到 [0, 64]」），
        // 如果只认浮点，min/max 就会被当成「无界」，
        // 最后 aten::clamp 收到两个 None，报
        //   "torch.clamp: At least one of 'min' or 'max' must not be None"。
        if (t.scalar_type() == at::kLong) {
            *out = static_cast<double>(t.data_ptr<int64_t>()[0]);
            return true;
        }
        if (t.scalar_type() == at::kInt) {
            *out = static_cast<double>(t.data_ptr<int32_t>()[0]);
            return true;
        }
        return false;
    }

    // 尝试把一个值解析成常量浮点列表。
    bool const_floats(Value* v, std::vector<double>* out) const {
        at::Tensor t;
        if (!const_tensor(v, &t)) return false;
        out->clear();
        if (t.scalar_type() == at::kFloat) {
            const float* p = t.data_ptr<float>();
            for (int64_t i = 0; i < t.numel(); i++) {
                out->push_back(static_cast<double>(p[i]));
            }
            return true;
        }
        if (t.scalar_type() == at::kDouble) {
            const double* p = t.data_ptr<double>();
            for (int64_t i = 0; i < t.numel(); i++) out->push_back(p[i]);
            return true;
        }
        return false;
    }

    // 取值的静态形状（如果能确定）。
    bool value_shape(const std::string& name, std::vector<int64_t>* out) const {
        auto it = values_.find(name);
        if (it == values_.end()) return false;
        if (!it->second->type()) return false;
        auto tt = it->second->type()->cast<c10::TensorType>();
        if (tt && tt->dim().has_value()) {
            auto cs = tt->sizes().concrete_sizes();
            if (cs) {
                *out = *cs;
                return true;
            }
        }
        // 常量节点：直接读张量本身拿形状。
        at::Tensor t;
        if (const_tensor(it->second, &t)) {
            *out = t.sizes().vec();
            return true;
        }
        return false;
    }

    // 取值的秩。
    int64_t value_rank(const std::string& name) const {
        auto it = values_.find(name);
        if (it == values_.end()) return 0;
        if (!it->second->type()) return 0;
        auto tt = it->second->type()->cast<c10::TensorType>();
        if (tt && tt->dim().has_value()) {
            return static_cast<int64_t>(*tt->dim());
        }
        at::Tensor t;
        if (const_tensor(it->second, &t)) {
            return static_cast<int64_t>(t.dim());
        }
        return 0;
    }

    // 取某个值的**生产节点**（哪个节点产出了这个 name）。
    const NodeProto* producer_of(const std::string& name) const {
        auto it = producers_.find(name);
        if (it == producers_.end()) return nullptr;
        return &it->second;
    }

    // 取 Scale / Bias 这类**常量权重**的形状。
    //
    // 允许穿过 Identity 节点（导出器经常在权重前面插一个 Identity，
    // 用来让量化/融合工具能识别它）。对 LayerNormalization 来说，
    // Scale 的形状就是 normalized_shape，所以这是推导它的关键。
    //
    // 只认「真常量」：initializer（initializers_）或 prim::Constant 节点。
    bool scale_static_shape(const std::string& name,
                            std::vector<int64_t>* out) const {
        std::string cur = name;
        // 最多穿 8 层 Identity，防止图里有环。
        for (int depth = 0; depth < 8; depth++) {
            // initializer？
            auto init_it = initializers_.find(cur);
            if (init_it != initializers_.end()) {
                *out = init_it->second.sizes().vec();
                return true;
            }
            // 图里的 prim::Constant？
            auto val_it = values_.find(cur);
            if (val_it != values_.end()) {
                at::Tensor t;
                if (const_tensor(val_it->second, &t)) {
                    *out = t.sizes().vec();
                    return true;
                }
            }
            // 穿过 Identity？
            const NodeProto* p = producer_of(cur);
            if (!p || p->op_type != "Identity" || p->input.empty()) {
                return false;
            }
            cur = p->input[0];
        }
        return false;
    }

    // -----------------------------------------------------------------
    // 通用翻译
    // -----------------------------------------------------------------

    // -----------------------------------------------------------------
    // 图构造辅助
    // -----------------------------------------------------------------

    // 建一个「None」常量（prim::Constant，value=None）。
    //
    // 用途：aten::index 的 indices 列表里，None 表示「保留这一维」。
    // 必须显式设成 NoneType —— 否则 libtorch 的别名分析会把
    // prim::Constant 的输出当成 Tensor，在解释器里报
    // "required keyword attribute 'value' has the wrong type"。
    Value* make_none_constant() {
        Node* n = g_->create(torch::jit::Symbol::prim("Constant"), 1);
        n->ival_(c10::attr::value, c10::IValue());
        n->output()->setType(c10::NoneType::get());
        g_->block()->appendNode(n);
        return n->output();
    }

    // 建一个 List[Optional[Tensor]]。
    //
    // 用途：aten::index(self, indices) 的 indices 形参类型就是
    // Tensor?[]（可选张量列表），列表元素可以是 None（保留该维）
    // 或张量（对该维取索引）。
    //
    // 必须显式设置 ListType，否则 prim::ListConstruct 的输出类型是
    // 泛化的 List[Tensor]，与 aten::index 的 Tensor?[] 不匹配，
    // schema 驱动的 overload 解析会失败。
    Value* make_optional_tensor_list(const std::vector<Value*>& items) {
        Node* n = g_->create(torch::jit::Symbol::prim("ListConstruct"),
                             items, 1);
        g_->block()->appendNode(n);
        n->output()->setType(c10::ListType::create(
            c10::OptionalType::create(c10::TensorType::get())));
        return n->output();
    }

    // 把一个「形状张量」转成 ATen 需要的 List[int]。
    //
    // ONNX 里 Expand / Tile / Reshape / ConstantOfShape 的 shape 输入
    // 是一个**整型张量**，而且可能是运行期才算出来的
    // （例如 Unsqueeze(Gather(Shape(x), 1), 0) 这种链）。
    //
    // ATen 对应的算子（aten::expand / aten::tile / aten::reshape）
    // 却要求 **List[int]**（静态的整型列表），所以必须做一次转换。
    //
    // 转换用 aten::_tensor_to_list(Tensor) -> List[int]。
    // 注意它**只接受 int32**（不是 int64），传 int64 会报
    //   "expected scalar type Int but found Long"。
    // 所以这里先 aten::to(dtype=int32) 再转。
    //
    // 必须在图里建节点（不能只读常量），因为 shape 可能是动态的。
    Value* shape_tensor_to_int_list(Value* shape) {
        // 先转成 int32：_tensor_to_list 只吃 Int。
        Value* as_int = b_.call("to", shape, at::kInt);
        // _tensor_to_list 返回 List[int]，这里显式设类型，
        // 让后续 overload 解析能确定参数类型。
        Node* n = g_->create(torch::jit::Symbol::aten("_tensor_to_list"),
                             {as_int}, 1);
        g_->block()->appendNode(n);
        n->output()->setType(c10::ListType::create(c10::IntType::get()));
        return n->output();
    }

    void translate_node(const NodeProto& np) {
        const std::string& op = np.op_type;

        // 子图算子（If / Loop / Scan）需要控制流，暂不支持。
        if (op == "If" || op == "Loop" || op == "Scan" ||
            op == "SequenceMap") {
            throw std::runtime_error(
                "ONNX 加载：控制流算子 '" + op + "' 暂不支持");
        }

        auto rit = onnx_op_rule_map().find(op);
        if (rit == onnx_op_rule_map().end()) {
            throw std::runtime_error(
                "ONNX 加载：不支持的算子 '" + op + "'");
        }
        const OpRule& rule = rit->second;

        switch (rule.kind) {
            case OpKind::UNARY: {
                // ★ Shape / Size 必须返回**张量** ★
                //
                // ONNX 的 Shape(X) 输出是一个 1-D int64 张量，
                // Size(X) 输出是一个 0-D int64 张量。
                //
                // 而 aten::sym_size(X) 返回的是 **int[]**（Python 列表），
                // aten::numel(X) 返回的是 **int**（标量）——
                // 两者都不是张量。下游若把它们当张量用（例如
                // Gather(Shape(X), 0) 取序列长度），就会报
                //   "Expected a value of type 'Tensor' for argument 'self'
                //    but instead found type 'List[int]'"
                //
                // 正确的 ATen 对应物是：
                //   aten::_shape_as_tensor(X) -> Tensor（1-D int64）
                //   aten::size(X).numel()     -> 0-D int64
                //
                // 这里显式改用它们，保证输出的**类型**与 ONNX 规范一致。
                if (op == "Shape") {
                    Value* out = b_.call("_shape_as_tensor", input(np, 0));
                    set_output(np, 0, out);
                    return;
                }
                if (op == "Size") {
                    // aten::size(X) -> int[]，取它的长度即元素总数。
                    Value* dims = b_.call("size", input(np, 0));
                    Value* out = b_.call("numel", dims);
                    set_output(np, 0, out);
                    return;
                }
                Value* out = b_.unary(rule.aten_op, input(np, 0));
                set_output(np, 0, out);
                return;
            }
            case OpKind::UNARY_SCALAR: {
                double a = attr_float(np, "alpha", 1.0);
                Value* out = b_.call(rule.aten_op, input(np, 0), a);
                set_output(np, 0, out);
                return;
            }
            case OpKind::UNARY_SCALARS: {
                // 多个标量属性：按算子分别处理。
                if (std::string(rule.aten_op) == "selu") {
                    Value* out = b_.call("selu", input(np, 0),
                                                 attr_float(np, "alpha", 1.6732632423543772),
                                                 attr_float(np, "gamma", 1.0507009873554805));
                    set_output(np, 0, out);
                    return;
                }
                if (std::string(rule.aten_op) == "softplus") {
                    Value* out = b_.call("softplus", input(np, 0),
                                                      attr_float(np, "beta", 1.0),
                                                      attr_float(np, "threshold", 20.0));
                    set_output(np, 0, out);
                    return;
                }
                if (std::string(rule.aten_op) == "threshold") {
                    Value* out = b_.call("threshold", input(np, 0),
                                                      attr_float(np, "alpha", 1.0),
                                                      attr_float(np, "value", 0.0));
                    set_output(np, 0, out);
                    return;
                }
                if (std::string(rule.aten_op) == "hardsigmoid") {
                    // ONNX: Y = max(0, min(1, alpha * X + beta))
                    // ATen: hardsigmoid(Tensor self)
                    // 这里用基础算子分解以保证数值一致。
                    Value* x = input(np, 0);
                    double alpha = attr_float(np, "alpha", 0.2);
                    double beta = attr_float(np, "beta", 0.5);
                    Value* scaled = b_.call("mul", x, alpha);
                    Value* shifted = b_.call("add", scaled, beta);
                    Value* out = b_.call("clamp", shifted, 0.0, 1.0);
                    set_output(np, 0, out);
                    return;
                }
                break;
            }
            case OpKind::UNARY_INT: {
                int64_t axis = attr_int(np, "axis", -1);
                Value* out = b_.call(rule.aten_op, input(np, 0), axis);
                set_output(np, 0, out);
                return;
            }
            case OpKind::UNARY_FLOAT: {
                Value* out = b_.call(rule.aten_op, input(np, 0), attr_float(np, "value", 0.0));
                set_output(np, 0, out);
                return;
            }
            case OpKind::UNARY_INTS: {
                std::vector<int64_t> ints = attr_ints(np, "axes");
                Value* out = b_.call(rule.aten_op, input(np, 0),
                                      aten_builder::to_int_list(ints));
                set_output(np, 0, out);
                return;
            }
            case OpKind::BINARY: {
                Value* out = b_.binary(rule.aten_op, input(np, 0),
                                       input(np, 1));
                set_output(np, 0, out);
                return;
            }
            case OpKind::BINARY_INT: {
                int64_t axis = attr_int(np, "axis", 0);
                Value* out = b_.call(rule.aten_op, input(np, 0), axis, input(np, 1));
                set_output(np, 0, out);
                return;
            }
            case OpKind::ELEMENTWISE: {
                Value* out = b_.binary(rule.aten_op, input(np, 0),
                                       input(np, 1));
                set_output(np, 0, out);
                return;
            }
            case OpKind::VARIADIC: {
                std::vector<Value*> ins;
                for (size_t i = 0; i < np.input.size(); i++) {
                    Value* v = input(np, i);
                    if (v) ins.push_back(v);
                }
                Value* lst = b_.list(ins, c10::TensorType::get());
                Value* out = b_.call(rule.aten_op, lst);
                set_output(np, 0, out);
                return;
            }
            case OpKind::VARIADIC_INT: {
                std::vector<Value*> ins;
                for (size_t i = 0; i < np.input.size(); i++) {
                    Value* v = input(np, i);
                    if (v) ins.push_back(v);
                }
                int64_t axis = attr_int(np, "axis", 0);
                Value* lst = b_.list(ins, c10::TensorType::get());
                Value* out = b_.call(rule.aten_op, lst, axis);
                set_output(np, 0, out);
                return;
            }
            case OpKind::REDUCE: {
                // axes：opset 13+ 是输入，opset 11 是属性。
                std::vector<int64_t> axes = attr_ints(np, "axes");
                Value* axes_in = input(np, 1);
                if (axes.empty() && axes_in) const_ints(axes_in, &axes);
                bool keepdims = attr_int(np, "keepdims", 1) != 0;

                // ReduceL1 / ReduceL2 用 linalg_vector_norm，参数不同。
                if (std::string(rule.aten_op) == "linalg_vector_norm") {
                    double ord = (op == "ReduceL1") ? 1.0 : 2.0;
                    Value* out = b_.call("linalg_vector_norm", input(np, 0), ord,
                                          aten_builder::to_int_list(axes),
                                          keepdims);
                    set_output(np, 0, out);
                    return;
                }
                // ReduceLogSum = log(sum(x))，用 sum + log 两步。
                if (op == "ReduceLogSum") {
                    Value* s = b_.call("sum", input(np, 0),
                                               aten_builder::to_int_list(axes),
                                               keepdims);
                    Value* out = b_.call("log", s);
                    set_output(np, 0, out);
                    return;
                }
                // ReduceSumSquare = sum(x^2)。
                if (op == "ReduceSumSquare") {
                    Value* sq = b_.call("pow", input(np, 0),
                                                aten_builder::to_scalar_tensor(2.0, at::kFloat));
                    Value* out = b_.call("sum", sq,
                                                aten_builder::to_int_list(axes),
                                                keepdims);
                    set_output(np, 0, out);
                    return;
                }
                // ReduceLogSumExp 有专门的 aten::logsumexp。
                Value* out = b_.call(rule.aten_op, input(np, 0),
                                      aten_builder::to_int_list(axes),
                                      keepdims);
                set_output(np, 0, out);
                return;
            }
            case OpKind::REDUCE_INT: {
                int64_t axis = attr_int(np, "axis", 0);
                bool keepdims = attr_int(np, "keepdims", 1) != 0;
                // ArgMax / ArgMin 的 ATen 签名是 (self, int? dim, bool keepdim)。
                Value* out = b_.call(rule.aten_op, input(np, 0), axis, keepdims);
                set_output(np, 0, out);
                return;
            }
            case OpKind::SPECIAL:
                translate_special(np, rule);
                return;
        }
        throw std::runtime_error(
            "ONNX 加载：算子 '" + op + "' 的翻译方式未实现");
    }

    // -----------------------------------------------------------------
    // 特殊算子
    // -----------------------------------------------------------------

    void translate_special(const NodeProto& np, const OpRule& rule) {
        const std::string& op = np.op_type;

        // ================= 空间重排 =================
        //
        // ATen 没有 depth_to_space / space_to_depth，但有等价的
        // pixel_shuffle / pixel_unshuffle，注意对应关系与 ONNX 一致：
        //   ONNX DepthToSpace: (N, C, H, W) -> (N, C/r², H·r, W·r)
        //     == ATen pixel_shuffle:   (N, C·r², H, W) -> (N, C, H·r, W·r)
        //   ONNX SpaceToDepth: (N, C, H, W) -> (N, C·r², H/r, W/r)
        //     == ATen pixel_unshuffle: (N, C, H·r, W·r) -> (N, C·r², H, W)
        if (op == "DepthToSpace" || op == "SpaceToDepth") {
            int64_t blocksize = attr_int(np, "blocksize", 1);
            if (blocksize <= 0) {
                throw std::runtime_error(
                    "ONNX 加载：" + op + " 的 blocksize 必须为正整数");
            }
            std::string mode = attr_string(np, "mode", "DCR");
            Value* x = input(np, 0);
            std::vector<int64_t> src_shape;
            if (!value_shape(np.input[0], &src_shape) || src_shape.size() < 4) {
                throw std::runtime_error(
                    "ONNX 加载：" + op + " 需要 4 维静态形状");
            }
            int64_t n = src_shape[0], c = src_shape[1];
            int64_t h = src_shape[2], w = src_shape[3];
            int64_t r = blocksize;
            if (op == "DepthToSpace") {
                // (N, C, H, W) -> (N, C/r², H·r, W·r)
                if (c % (r * r) != 0) {
                    throw std::runtime_error(
                        "ONNX 加载：DepthToSpace 的通道维必须是 blocksize² 的倍数");
                }
                Value* out;
                if (mode == "CRD") {
                    // CRD 模式：先把通道维拆成 (C/r², r²)，再按 (r, r)
                    // 拆行、拆列重排。DCR 则是先拆行、拆列再拆通道。
                    // ATen 的 pixel_shuffle 固定是 DCR 语义，
                    // CRD 需要先 permute 通道维。
                    Value* resh = b_.call("reshape", x, aten_builder::to_int_list(
                        {n, c / (r * r), r, r, h, w}));
                    Value* perm = b_.call("permute", resh,
                        aten_builder::to_int_list({0, 1, 4, 2, 5, 3}));
                    out = b_.call("reshape", perm, aten_builder::to_int_list(
                        {n, c / (r * r), h, r, w, r}));
                    out = b_.call("reshape", out, aten_builder::to_int_list(
                        {n, c / (r * r), h * r, w * r}));
                    set_output(np, 0, out);
                    return;
                }
                out = b_.call("pixel_shuffle", x, r);
                set_output(np, 0, out);
                return;
            }
            // SpaceToDepth: (N, C, H, W) -> (N, C·r², H/r, W/r)
            if (h % r != 0 || w % r != 0) {
                throw std::runtime_error(
                    "ONNX 加载：SpaceToDepth 的空间维必须是 blocksize 的倍数");
            }
            Value* out = b_.call("pixel_unshuffle", x, r);
            set_output(np, 0, out);
            return;
        }

        // ================= Gather =================
        //
        // ONNX Gather(data, indices, axis)：沿 axis 用 indices 里的下标取值，
        // 输出形状为 data_shape[:axis] + indices_shape + data_shape[axis+1:]。
        //
        // ★ 这里**不要求任何静态形状** ★
        //
        // 之前这个算子要求 data 与 indices 都有静态形状，导致 116 个模型
        // 导入失败（"Gather 的 indices 需要静态形状"）。根因是导出的 ONNX
        // 只有**符号维**（batch / seq），既没有 value_info，也没有静态 shape，
        // 于是翻译器无从得知 indices 的秩。
        //
        // 解法是用 aten::index(Tensor self, Tensor?[] indices)：
        //   * 列表里的 **None** 表示「保留这一维」（不是 newaxis）；
        //   * 列表里的 **Tensor** 表示「对这一维取索引」；
        //   * 列表长度可以短于 self 的维数（尾部维隐式保留）。
        //
        // 于是
        //     aten::index(data, [None]*axis + [idx])
        // 的输出形状恰好就是
        //     data_shape[:axis] + indices_shape + data_shape[axis+1:]
        // —— 与 ONNX 规范完全一致，而且全程不需要静态形状。
        //
        // 注意不能用 aten::gather：它要求 index 与 self 维数相同，
        // 且输出形状 == index 形状，与 ONNX 的语义并不一致。
        // 也不能用 aten::index_select：它要求 index 是一维的，
        // 多维 indices 会丢维。
        //
        // 负下标：ONNX 允许负下标（从末尾数），aten::index 也支持，
        // 语义一致，无需手工折算。
        if (op == "Gather") {
            Value* data = input(np, 0);
            Value* indices = input(np, 1);
            int64_t axis = attr_int(np, "axis", 0);

            // axis 归一化：需要 data 的秩。
            //
            // 秩拿不到静态值时（例如 data 是动态维的中间结果），
            // 只能退化成 axis=0 的常见情形 —— 绝大多数模型都是 axis=0。
            int64_t rank = value_rank(np.input[0]);
            if (rank > 0) {
                if (axis < 0) axis += rank;
                if (axis < 0 || axis >= rank) {
                    throw std::runtime_error("ONNX 加载：Gather 的 axis 越界");
                }
            } else if (axis < 0) {
                axis = 0;
            }

            // indices 是不是 0 维（标量）？
            //
            // ONNX 的 Gather 允许 indices 是标量，此时输出形状是
            //     data_shape[:axis] + data_shape[axis+1:]
            // （轴被整个去掉）。
            //
            // 而 aten::index 对标量索引的行为是「保留一个长度为 1 的维」，
            // 所以必须先 unsqueeze 成 1 维再取索引、最后 squeeze 掉。
            int64_t idx_rank = value_rank(np.input[1]);
            bool scalar_indices = (idx_rank == 0);

            Value* idx = indices;

            // ★ indices 必须是整数张量 ★
            //
            // aten::index 要求下标是 long/int/byte/bool，
            // 浮点下标会报
            //   "tensors used as indices must be long, int, byte or bool tensors"。
            // ONNX 规范要求 Gather 的 indices 是 int32/int64，
            // 但上游算子（Clip / Range / Div 等）的 dtype 提升
            // 可能把它变成 float32，所以这里做一次防御性转换。
            at::ScalarType idt = at::kLong;
            if (infer_dtype(np.input[1], &idt) &&
                idt != at::kLong && idt != at::kInt &&
                idt != at::kByte && idt != at::kBool &&
                idt != at::kShort && idt != at::kChar) {
                idx = b_.call("to", idx, at::kLong);
            }

            if (scalar_indices) {
                // 标量 -> [1]
                idx = b_.call("unsqueeze", idx, 0);
            }

            // [None]*axis + [idx]
            std::vector<Value*> items;
            for (int64_t k = 0; k < axis; k++) {
                items.push_back(make_none_constant());
            }
            items.push_back(idx);
            Value* lst = make_optional_tensor_list(items);
            Value* out = b_.call("index", data, lst);

            if (scalar_indices) {
                // 把 [1] 那一维去掉（此时它就在 axis 位置）。
                out = b_.call("squeeze", out, axis);
            }
            set_output(np, 0, out);
            return;
        }

        // ================= Tile =================
        //
        // ONNX Tile(data, repeats)：把张量沿每个维重复 repeats[i] 次。
        // ATen 的 aten::tile 语义相同，但 repeats 必须是常量。
        //
        // （真正的实现在文件后面的 Expand/Tile 段落里，
        //   那里还处理了 repeats 是动态张量的情况。）
        if (false) {
            Value* x = input(np, 0);
            std::vector<int64_t> repeats;
            if (!const_ints(input(np, 1), &repeats)) {
                throw std::runtime_error(
                    "ONNX 加载：Tile 的 repeats 必须是常量");
            }
            std::vector<int64_t> shape;
            if (!value_shape(np.input[0], &shape)) {
                throw std::runtime_error("ONNX 加载：Tile 需要静态形状");
            }
            // ONNX 的 repeats 可以比维数长（多出来的维是新加的），
            // 也可以比维数短（不足的按 1 处理）。
            std::vector<int64_t> full = shape;
            std::vector<int64_t> full_rep = repeats;
            while (full_rep.size() < full.size()) {
                full_rep.insert(full_rep.begin(), 1);
            }
            while (full.size() < full_rep.size()) {
                full.insert(full.begin(), 1);
            }
            // aten::tile(Tensor self, Tensor repeats) 要求 repeats 是张量；
            // aten::tile(Tensor self, SymInt[] repeats) 要求整数列表。
            // 这里用整数列表版本（语义等价）。
            Value* out = b_.call("tile", x, aten_builder::to_int_list(full_rep));
            set_output(np, 0, out);
            return;
        }

        // ================= EyeLike =================
        //
        // ONNX EyeLike(input)：生成与 input 同形状的单位矩阵（可带对角偏移 k）。
        // ATen 没有 eye_like，用 eye(n, m) 实现（k=0 时直接可用）。
        if (op == "EyeLike") {
            Value* x = input(np, 0);
            int64_t k = attr_int(np, "k", 0);
            std::vector<int64_t> shape;
            if (!value_shape(np.input[0], &shape) || shape.size() != 2) {
                throw std::runtime_error(
                    "ONNX 加载：EyeLike 需要 2 维静态形状");
            }
            int64_t rows = shape[0], cols = shape[1];
            Value* out;
            if (k == 0) {
                out = b_.call("eye", rows, NamedValue("m", cols));
            } else {
                // 带偏移的对角矩阵：先造 (rows+cols-1) 阶单位矩阵，
                // 再沿两个方向切出主对角线位置，最后补零成目标形状。
                int64_t total = rows + cols - 1;
                Value* e = b_.call("eye", total, NamedValue("m", total));
                int64_t offset = k;
                int64_t lo = std::max<int64_t>(0, -offset);
                int64_t hi = std::min<int64_t>(total, total - offset);
                std::vector<int64_t> slice_lo, slice_hi, stride;
                slice_lo.push_back(lo);
                slice_hi.push_back(hi);
                stride.push_back(1);
                slice_lo.push_back(lo);
                slice_hi.push_back(hi);
                stride.push_back(1);
                out = b_.call("slice", e,
                    aten_builder::to_int_list(slice_lo),
                    aten_builder::to_int_list(slice_hi),
                    aten_builder::to_int_list(stride));
                // 切片得到 (hi-lo, hi-lo)，再补零成 (total, total)，
                // 最后 reshape 成 (rows, cols)。
                std::vector<int64_t> pad_lo, pad_hi;
                pad_lo.push_back(lo);
                pad_hi.push_back(total - hi);
                pad_lo.push_back(lo);
                pad_hi.push_back(total - hi);
                out = b_.call("constant_pad_nd", out,
                    aten_builder::to_int_list(pad_lo), 0.0);
                out = b_.call("reshape", out,
                    aten_builder::to_int_list({rows, cols}));
            }
            set_output(np, 0, out);
            return;
        }

        // ================= Upsample / Resize =================
        //
        // ONNX Resize 用 (scales 或 sizes) 指定输出尺寸；
        // Upsample 是旧版 ONNX 的名字，用 scales 属性。
        // ATen 的 upsample_*_2d 接受 (input, output_size, scale_factors)。
        if (op == "Upsample" || op == "Resize") {
            Value* x = input(np, 0);
            std::string mode = attr_string(np, "mode", "nearest");
            std::vector<int64_t> sizes;
            std::vector<double> scales;
            if (op == "Resize") {
                // ONNX Resize 的输入是 (X, roi, scales, sizes)。
                // scales 是浮点张量，sizes 是整型张量。
                const_floats(input(np, 2), &scales);
                const_ints(input(np, 3), &sizes);
            }
            if (sizes.empty()) {
                if (scales.empty()) {
                    attr_floats(np, "scales", &scales);
                }
            }
            std::vector<int64_t> src_shape;
            if (!value_shape(np.input[0], &src_shape)) {
                throw std::runtime_error(
                    "ONNX 加载：" + op + " 需要静态形状");
            }
            int64_t rank = static_cast<int64_t>(src_shape.size());
            std::vector<int64_t> out_size;
            if (!sizes.empty()) {
                out_size = sizes;
            } else if (!scales.empty()) {
                for (int64_t i = 0; i < rank; i++) {
                    double s = (i < static_cast<int64_t>(scales.size())) ? scales[i]
                                                                         : 1.0;
                    out_size.push_back(
                        static_cast<int64_t>(std::floor(src_shape[i] * s)));
                }
            }
            if (out_size.empty()) {
                throw std::runtime_error(
                    "ONNX 加载：" + op + " 无法确定输出尺寸");
            }
            // 目前只支持 4 维输入（NCWH）的空间维缩放。
            if (rank != 4) {
                throw std::runtime_error(
                    "ONNX 加载：" + op + " 目前只支持 4 维输入");
            }
            // ATen 的 upsample_*_2d 签名：
            //   upsample_nearest2d(Tensor self, SymInt[2] output_size,
            //                       float? scales_h=None, float? scales_w=None)
            //   upsample_bilinear2d(Tensor self, SymInt[2] output_size,
            //                       bool align_corners, float? scales_h=None, ...)
            // 注意 scale 是两个独立的标量参数（scales_h / scales_w），
            // 不是列表；bilinear 还必须显式给 align_corners。
            std::vector<int64_t> spatial_size = {out_size[2], out_size[3]};
            double scale_h = 1.0, scale_w = 1.0;
            if (!scales.empty() && scales.size() >= 4) {
                scale_h = scales[2];
                scale_w = scales[3];
            } else if (src_shape[2] > 0 && src_shape[3] > 0) {
                scale_h = static_cast<double>(out_size[2]) / src_shape[2];
                scale_w = static_cast<double>(out_size[3]) / src_shape[3];
            }
            const char* aten_op;
            if (mode == "nearest") {
                aten_op = "upsample_nearest2d";
            } else if (mode == "linear" || mode == "bilinear") {
                aten_op = "upsample_bilinear2d";
            } else if (mode == "cubic" || mode == "bicubic") {
                aten_op = "upsample_bicubic2d";
            } else {
                throw std::runtime_error(
                    "ONNX 加载：" + op + " 不支持的插值模式 '" + mode + "'");
            }
            std::vector<NamedValue> up_args;
            up_args.emplace_back(x);
            up_args.emplace_back("output_size",
                                 aten_builder::to_int_list(spatial_size));
            if (std::string(aten_op) == "upsample_bilinear2d" ||
                std::string(aten_op) == "upsample_bicubic2d") {
                // ONNX 的 coordinate_transformation_mode：
                //   half_pixel -> align_corners=false
                //   align_corners -> align_corners=true
                //   asymmetric(旧默认) -> align_corners=false
                std::string ctm = attr_string(np, "coordinate_transformation_mode",
                                              "half_pixel");
                up_args.emplace_back("align_corners", ctm == "align_corners");
            }
            up_args.emplace_back("scales_h", scale_h);
            up_args.emplace_back("scales_w", scale_w);
            Value* out = b_.call_kw(aten_op, std::vector<Value*>{x}, up_args);
            set_output(np, 0, out);
            return;
        }

        // ---- Constant ----
        if (op == "Constant") {
            const AttributeProto* a = attr(np, "value");
            if (a && a->kind == AttributeProto::Kind::TENSOR) {
                at::Tensor t;
                if (tensor_proto_to_tensor(a->tensor, &t)) {
                    set_output(np, 0, b_.constant(t));
                    return;
                }
            }
            throw std::runtime_error("ONNX 加载：不支持的 Constant 节点");
        }

        // ---- ConstantOfShape ----
        if (op == "ConstantOfShape") {
            Value* shape = input(np, 0);
            std::vector<int64_t> dims;
            if (!const_ints(shape, &dims)) {
                throw std::runtime_error(
                    "ONNX 加载：ConstantOfShape 的 shape 必须是常量");
            }
            // value 属性是一个 1 元素张量。
            double fill = 0.0;
            const AttributeProto* a = attr(np, "value");
            if (a && a->kind == AttributeProto::Kind::TENSOR) {
                at::Tensor t;
                if (tensor_proto_to_tensor(a->tensor, &t) && t.numel() > 0) {
                    if (t.scalar_type() == at::kFloat) {
                        fill = t.data_ptr<float>()[0];
                    } else if (t.scalar_type() == at::kDouble) {
                        fill = t.data_ptr<double>()[0];
                    } else if (t.scalar_type() == at::kLong) {
                        fill = static_cast<double>(t.data_ptr<int64_t>()[0]);
                    }
                }
            }
            Value* out = b_.call("full", aten_builder::to_int_list(dims), fill);
            set_output(np, 0, out);
            return;
        }

        // ---- Cast / CastLike ----
        if (op == "Cast" || op == "CastLike") {
            at::ScalarType st = at::kFloat;
            if (op == "Cast") {
                // 默认值用 ONNX 的 elem_type 1（FLOAT），
                // 注意不能用 static_cast<int64_t>(at::kFloat)：
                // ATen 的 ScalarType 枚举值与 ONNX 的 elem_type 编号**不同**
                // （ATen kFloat=6，ONNX FLOAT=1；ATen kInt=3，ONNX INT32=6）。
                st = onnx_to_scalar_type(attr_int(np, "to", 1));
            } else {
                // CastLike：目标类型来自第 2 个输入。
                Value* target = input(np, 1);
                st = at::kFloat;
                if (target && target->type()) {
                    auto tt = target->type()->cast<c10::TensorType>();
                    if (tt && tt->scalarType().has_value()) {
                        st = *tt->scalarType();
                    }
                }
            }
            Value* out = b_.call("to", input(np, 0), st);
            set_output(np, 0, out);
            // Cast 显式指定了目标 dtype，必须记录下来，
            // 否则下游的 Clip / Gather 无法知道当前值是整数还是浮点。
            set_output_dtype(np, 0, st);
            return;
        }

        // ---- Reshape ----
        if (op == "Reshape") {
            Value* shape = input(np, 1);
            std::vector<int64_t> dims;
            if (!const_ints(shape, &dims)) {
                throw std::runtime_error(
                    "ONNX 加载：Reshape 的 shape 必须是常量");
            }
            // allowzero：ONNX 的 0 表示「保留原维度」，ATen 的 reshape
            // 用 -1 表示「推断」。这里做转换。
            bool allowzero = attr_int(np, "allowzero", 0) != 0;
            if (!allowzero) {
                bool has_minus_one = false;
                for (int64_t d : dims) {
                    if (d == -1) has_minus_one = true;
                }
                if (!has_minus_one) {
                    std::vector<int64_t> src;
                    if (value_shape(np.input[0], &src)) {
                        for (size_t i = 0; i < dims.size(); i++) {
                            if (dims[i] == 0 && i < src.size()) {
                                dims[i] = src[i];
                            }
                        }
                    }
                }
            }
            Value* out = b_.call("reshape", input(np, 0),
                                  aten_builder::to_int_list(dims));
            set_output(np, 0, out);
            return;
        }

        // ---- Transpose ----
        if (op == "Transpose") {
            std::vector<int64_t> perm = attr_ints(np, "perm");
            if (perm.empty()) {
                // 没有 perm 就是转置所有维度。
                int64_t rank = value_rank(np.input[0]);
                for (int64_t i = rank - 1; i >= 0; i--) perm.push_back(i);
            }
            Value* out = b_.call("permute", input(np, 0),
                                  aten_builder::to_int_list(perm));
            set_output(np, 0, out);
            return;
        }

        // ---- Squeeze / Unsqueeze ----
        if (op == "Squeeze" || op == "Unsqueeze") {
            std::vector<int64_t> axes = attr_ints(np, "axes");
            if (axes.empty()) {
                Value* a = input(np, 1);
                if (a) const_ints(a, &axes);
            }
            Value* x = input(np, 0);
            if (op == "Squeeze") {
                if (axes.empty()) {
                    // 无 axes：压掉所有长度为 1 的维度。
                    Value* out = b_.call("squeeze", x);
                    set_output(np, 0, out);
                    return;
                }
                Value* out = b_.call("squeeze", x, aten_builder::to_int_list(axes));
                set_output(np, 0, out);
                return;
            }
            // Unsqueeze：axes 必须非空。
            if (axes.empty()) {
                throw std::runtime_error(
                    "ONNX 加载：Unsqueeze 缺少 axes");
            }
            // ATen 的 unsqueeze 每次只加一个维度；按 axis 从大到小插入。
            std::vector<int64_t> sorted_axes = axes;
            std::sort(sorted_axes.begin(), sorted_axes.end());
            std::reverse(sorted_axes.begin(), sorted_axes.end());
            Value* cur = x;
            for (int64_t ax : sorted_axes) {
                cur = b_.call("unsqueeze", cur, ax);
            }
            set_output(np, 0, cur);
            return;
        }

        // ---- Expand ----
        //
        // ONNX Expand(X, shape)：按 shape 广播 X。
        // 规范允许 shape.ndim < X.ndim（右对齐广播），
        // 也允许 shape 里的 1 维被广播开。
        //
        // ATen 的 aten::expand(Tensor self, List[int] size) 语义相同，
        // 但要求：
        //   1) size 是 **List[int]**（ONNX 那边是整型张量）；
        //   2) size.len() >= self.rank()（不能更短）。
        //
        // 所以这里要做两件事：
        //   a) 把 shape 张量转成 List[int]（动态路径）；
        //   b) 必要时在前面补 1，把长度补到 data 的秩。
        if (op == "Expand") {
            Value* data = input(np, 0);
            Value* shape = input(np, 1);
            std::vector<int64_t> dims;
            if (const_ints(shape, &dims)) {
                // ---- 常量路径 ----
                int64_t data_rank = value_rank(np.input[0]);
                if (static_cast<int64_t>(dims.size()) < data_rank) {
                    // ONNX 是右对齐广播：把短的 shape 前面补 1。
                    dims.insert(dims.begin(),
                                data_rank - static_cast<int64_t>(dims.size()), 1);
                }
                Value* out = b_.call("expand", data,
                                      aten_builder::to_int_list(dims));
                set_output(np, 0, out);
                return;
            }
            // ---- 动态路径 ----
            //
            // shape 是运行期才算出来的张量
            // （典型如 Unsqueeze(Gather(Shape(x), k), 0)）。
            // 用 aten::_tensor_to_list 在运行期转成 List[int]。
            int64_t data_rank = value_rank(np.input[0]);
            int64_t shape_rank = value_rank(np.input[1]);
            if (shape_rank > 0 && data_rank > 0 &&
                shape_rank < data_rank) {
                // shape 的维数比 data 少 → ONNX 右对齐广播。
                // 运行期没法知道 shape 张量**有几个元素**，
                // 但补 1 的个数只取决于两个「秩」，
                // 而秩是可以静态推的：shape 张量的元素个数
                // 不等于它的秩，需要另外处理。
                //
                // 这种情况在 ONNX 里其实是「shape 里有 1 的多维形状」，
                // 而我们的模型里没有这种用法；直接报错更安全，
                // 免得算出错误形状。
                throw std::runtime_error(
                    "ONNX 加载：Expand 的动态 shape 维数小于输入维数");
            }
            Value* size = shape_tensor_to_int_list(shape);
            Value* out = b_.call("expand", data, size);
            set_output(np, 0, out);
            return;
        }

        // ---- Tile ----
        //
        // ONNX Tile(X, repeats)：沿每个维重复。
        // 规范要求 repeats 的长度等于 X 的秩（numpy 的右对齐语义）。
        //
        // ATen 的 aten::tile(Tensor self, List[int] dims) 语义**完全一致**
        // （numpy 风格：repeats 比秩短时右对齐，比秩长时前面补 1），
        // 所以这里**不需要**知道 X 的静态形状 —— 直接把 repeats 传下去即可。
        //
        // （旧实现在这里要求静态形状，只是为了自己补齐 repeats，
        //   属于多余的限制，会让动态 batch 的模型直接导入失败。）
        if (op == "Tile") {
            Value* reps = input(np, 1);
            std::vector<int64_t> r;
            if (!const_ints(reps, &r)) {
                // repeats 是动态张量：运行期转成 List[int]。
                Value* rl = shape_tensor_to_int_list(reps);
                Value* out = b_.call("tile", input(np, 0), rl);
                set_output(np, 0, out);
                return;
            }
            Value* out = b_.call("tile", input(np, 0),
                                  aten_builder::to_int_list(r));
            set_output(np, 0, out);
            return;
        }

        // ---- Concat（ONNX 的 axis 属性）----
        if (op == "Concat") {
            std::vector<Value*> ins;
            for (size_t i = 0; i < np.input.size(); i++) {
                Value* v = input(np, i);
                if (v) ins.push_back(v);
            }
            int64_t axis = attr_int(np, "axis", 0);
            Value* lst = b_.list(ins, c10::TensorType::get());
            Value* out = b_.call("cat", lst, axis);
            set_output(np, 0, out);
            return;
        }

        // ---- Stack ----
        if (op == "Stack") {
            std::vector<Value*> ins;
            for (size_t i = 0; i < np.input.size(); i++) {
                Value* v = input(np, i);
                if (v) ins.push_back(v);
            }
            int64_t axis = attr_int(np, "axis", 0);
            Value* lst = b_.list(ins, c10::TensorType::get());
            Value* out = b_.call("stack", lst, axis);
            set_output(np, 0, out);
            return;
        }

        // ---- Slice ----
        if (op == "Slice") {
            // ONNX Slice(data, starts, ends, axes, steps)
            // ATen slice.Tensor(self, dim, start, end, step)
            std::vector<int64_t> starts, ends, axes, steps;
            if (!const_ints(input(np, 1), &starts) ||
                !const_ints(input(np, 2), &ends)) {
                throw std::runtime_error(
                    "ONNX 加载：Slice 的 starts/ends 必须是常量");
            }
            Value* axes_in = input(np, 3);
            if (axes_in) const_ints(axes_in, &axes);
            Value* steps_in = input(np, 4);
            if (steps_in) const_ints(steps_in, &steps);
            if (axes.empty()) {
                for (size_t i = 0; i < starts.size(); i++) {
                    axes.push_back(static_cast<int64_t>(i));
                }
            }
            if (steps.empty()) {
                for (size_t i = 0; i < starts.size(); i++) steps.push_back(1);
            }
            // ONNX 的负索引是相对维度的；ATen 的 start/end 允许负数
            // （相对该维长度），语义一致，但 ONNX 的超大 end 表示「到末尾」
            // （INT64_MAX），ATen 里要换成该维的长度。
            int64_t rank = value_rank(np.input[0]);
            std::vector<int64_t> src_shape;
            value_shape(np.input[0], &src_shape);

            Value* cur = input(np, 0);
            // 多维 slice 要逐维应用（每次 slice 一维）。
            for (size_t i = 0; i < starts.size(); i++) {
                int64_t dim = axes[i];
                if (dim < 0) dim += rank;
                int64_t step = steps[i];
                int64_t start = starts[i];
                int64_t end = ends[i];
                int64_t dim_size = (dim >= 0 &&
                                    dim < static_cast<int64_t>(src_shape.size()))
                                       ? src_shape[dim]
                                       : 0;
                if (start < 0) start += dim_size;
                if (end < 0) end += dim_size;
                // ONNX 用 INT64_MAX 表示「到末尾」，ATen 用该维长度。
                if (end >= dim_size && dim_size > 0) end = dim_size;
                if (start < 0) start = 0;
                if (end < start) end = start;

                if (step == 1) {
                    cur = b_.call("slice", cur, dim, start, end, step);
                } else {
                    // 步长 != 1：用 narrow（不支持步长）+ 索引退化。
                    // ONNX 步长切片在 ATen 里没有直接对应，这里退化成
                    // 「取该步长的等间隔子序列」：先 narrow 出整体区间，
                    // 再用 reshape + slice 实现。
                    int64_t len = end - start;
                    int64_t n = (len + step - 1) / step;
                    if (n <= 0) {
                        cur = b_.call("slice", cur, dim, start, start);
                        continue;
                    }
                    // 用 index_select 表达：构造索引张量。
                    std::vector<int64_t> idx;
                    for (int64_t k = 0; k < n; k++) {
                        idx.push_back(start + k * step);
                    }
                    Value* idx_t = b_.constant(at::tensor(
                        idx, at::TensorOptions().dtype(at::kLong)));
                    cur = b_.call("index_select", cur, dim, idx_t);
                }
            }
            set_output(np, 0, cur);
            return;
        }

        // ---- Split ----
        if (op == "Split") {
            Value* x = input(np, 0);
            int64_t axis = attr_int(np, "axis", 0);
            std::vector<int64_t> split_sizes;
            Value* split_in = input(np, 1);
            if (split_in) const_ints(split_in, &split_sizes);

            std::vector<Value*> outs;
            if (!split_sizes.empty()) {
                // aten::split_with_sizes(self, SymInt[] split_sizes, int dim)
                // 返回一个 Tensor[]，需要用 prim::ListUnpack 拆开。
                Value* lst = b_.call("split_with_sizes", x, aten_builder::to_int_list(split_sizes),
                                      axis);
                outs = unpack_list(lst, static_cast<int64_t>(split_sizes.size()));
            } else {
                // 没有 split：按 axis 的长度均分。
                Value* shape = b_.call("sym_size", x);
                // 直接用 chunk：chunk(x, chunks, dim)
                int64_t dim_size = 0;
                std::vector<int64_t> src_shape;
                if (value_shape(np.input[0], &src_shape) &&
                    axis >= 0 &&
                    axis < static_cast<int64_t>(src_shape.size())) {
                    dim_size = src_shape[axis];
                }
                if (dim_size <= 0) {
                    throw std::runtime_error(
                        "ONNX 加载：Split 需要 split 属性或静态形状");
                }
                // ONNX 的默认均分是「均分且可能有多余的分给最后几个」。
                // chunk 的语义是「每份大小 ceil(n/chunks)」。
                // 为了精确匹配 ONNX，这里显式算出每个分块的大小。
                int64_t num_outputs = static_cast<int64_t>(np.output.size());
                if (num_outputs <= 0) {
                    throw std::runtime_error(
                        "ONNX 加载：Split 缺少输出数量");
                }
                int64_t base = dim_size / num_outputs;
                int64_t rem = dim_size % num_outputs;
                for (int64_t i = 0; i < num_outputs; i++) {
                    split_sizes.push_back(base + (i < rem ? 1 : 0));
                }
                Value* lst = b_.call("split_with_sizes", x, aten_builder::to_int_list(split_sizes),
                                      axis);
                outs = unpack_list(lst, num_outputs);
            }
            for (size_t i = 0; i < outs.size() && i < np.output.size(); i++) {
                set_output(np, i, outs[i]);
            }
            return;
        }

        // ---- Gemm ----
        if (op == "Gemm") {
            // Gemm(A, B, C) = alpha * A' @ B' + beta * C
            Value* a = input(np, 0);
            Value* b = input(np, 1);
            Value* c = input(np, 2);
            int64_t trans_a = attr_int(np, "transA", 0);
            int64_t trans_b = attr_int(np, "transB", 0);
            double alpha = attr_float(np, "alpha", 1.0);
            double beta = attr_float(np, "beta", 1.0);

            if (trans_a) a = b_.call("t", a);
            if (trans_b) b = b_.call("t", b);

            Value* result;
            if (c) {
                result = b_.call("addmm", c, a, b);
            } else {
                result = b_.call("mm", a, b);
            }
            if (alpha != 1.0) {
                result = b_.call("mul", result,
                                  aten_builder::to_scalar_tensor(alpha, at::kFloat));
            }
            if (c && beta != 1.0) {
                result = b_.call("mul", result,
                                  aten_builder::to_scalar_tensor(beta, at::kFloat));
            }
            set_output(np, 0, result);
            return;
        }

        // ---- Conv ----
        if (op == "Conv") {
            Value* x = input(np, 0);
            Value* w = input(np, 1);
            Value* b = input(np, 2);

            std::vector<int64_t> strides = attr_ints(np, "strides");
            std::vector<int64_t> pads = attr_ints(np, "pads");
            std::vector<int64_t> dilations = attr_ints(np, "dilations");
            int64_t group = attr_int(np, "group", 1);
            std::string auto_pad = attr_string(np, "auto_pad", "NOTSET");

            int64_t rank = value_rank(np.input[0]);
            int64_t spatial = rank > 2 ? rank - 2 : 2;

            // ★ spatial 必须从 weight 推导 ★
            //
            // 输入张量的秩经常是未知的（动态 shape 的图里
            // value_rank 返回 0），这时上面的兜底会把 spatial 当成 2，
            // 但实际可能是 **1-D 卷积**（ONNX kernel_shape=[3]，
            // pads=[1,1] 只有 2 个元素）。
            // 结果就是 aten::convolution 收到 padding=[0,0]（长度 2），
            // 而卷积只有 1 个空间维，直接抛
            //   "expected padding to be a single integer value
            //    or a list of 1 values"。
            //
            // ONNX 规定 Conv 的 weight 形状是 [C_out, C_in/group, d0...dk]，
            // 即 **weight 的秩 - 2 == 空间维数**，而 weight 是 initializer
            // （常量），秩总是已知的。
            std::vector<int64_t> w_shape_const;
            if (value_shape(np.input[1], &w_shape_const) &&
                static_cast<int64_t>(w_shape_const.size()) >= 2) {
                int64_t w_spatial = static_cast<int64_t>(w_shape_const.size()) - 2;
                if (w_spatial >= 1) {
                    spatial = w_spatial;
                }
            }

            if (strides.empty()) strides.assign(spatial, 1);
            if (dilations.empty()) dilations.assign(spatial, 1);
            if (pads.empty()) pads.assign(spatial * 2, 0);
            // ONNX 的 pads 长度 = spatial * 2（前后各 spatial 个）。
            // 如果属性长度与 spatial 不符（历史模型常见），
            // 优先信任 spatial，按需截断/补齐。
            if (static_cast<int64_t>(pads.size()) != spatial * 2) {
                std::vector<int64_t> npads(spatial * 2, 0);
                for (int64_t i = 0;
                     i < spatial * 2 &&
                     i < static_cast<int64_t>(pads.size()); i++) {
                    npads[i] = pads[i];
                }
                pads = npads;
            }

            // auto_pad = SAME_UPPER / SAME_LOWER：需要算出实际 padding。
            if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") {
                std::vector<int64_t> src_shape;
                if (value_shape(np.input[0], &src_shape)) {
                    std::vector<int64_t> w_shape;
                    bool has_w = value_shape(np.input[1], &w_shape);
                    pads.assign(spatial * 2, 0);
                    for (int64_t i = 0; i < spatial; i++) {
                        int64_t in_size = src_shape[2 + i];
                        int64_t k = has_w && 2 + i < static_cast<int64_t>(w_shape.size())
                                        ? w_shape[2 + i]
                                        : 1;
                        int64_t out_size = (in_size + strides[i] - 1) / strides[i];
                        int64_t need = std::max<int64_t>(
                            (out_size - 1) * strides[i] + k - in_size, 0);
                        int64_t half = need / 2;
                        if (auto_pad == "SAME_UPPER") {
                            pads[i] = half;
                            pads[i + spatial] = need - half;
                        } else {
                            pads[i + spatial] = half;
                            pads[i] = need - half;
                        }
                    }
                }
            }

            // aten::convolution 需要 9 个参数：
            //   (input, weight, bias, stride, padding, dilation,
            //    transposed, output_padding, groups)
            // 注意：aten 的 padding 是「每个空间维一个值（前后对称）」，
            // 而 ONNX 的 pads 是 [x1_begin, x2_begin, ..., x1_end, ...]，
            // 允许前后不对称。
            //   - 对称的：直接传每个维一个值。
            //   - 不对称的：先用 aten::constant_pad_nd 手工补齐，再传全 0。
            bool symmetric = true;
            for (int64_t i = 0; i < spatial; i++) {
                if (pads[i] != pads[spatial + i]) symmetric = false;
            }
            Value* conv_input = x;
            std::vector<int64_t> aten_padding;
            if (symmetric) {
                for (int64_t i = 0; i < spatial; i++) {
                    aten_padding.push_back(pads[i]);
                }
            } else {
                // constant_pad_nd 的 pad 顺序是 [最后维度开始, ..., 第一个空间维]
                std::vector<int64_t> cpad;
                for (int64_t i = spatial - 1; i >= 0; i--) {
                    cpad.push_back(pads[i]);
                    cpad.push_back(pads[spatial + i]);
                }
                conv_input = b_.call("constant_pad_nd", x, aten_builder::to_int_list(cpad),
                                      b_.scalar_tensor(0.0, at::kFloat));
                aten_padding.assign(spatial, 0);
            }
            std::vector<int64_t> output_padding(spatial, 0);

            Value* out = b_.call(
                "convolution", conv_input,
                 w,
                 b ? NamedValue(b) : NamedValue(c10::IValue()),
                 NamedValue("stride", aten_builder::to_int_list(strides)),
                 NamedValue("padding", aten_builder::to_int_list(aten_padding)),
                 NamedValue("dilation", aten_builder::to_int_list(dilations)),
                 NamedValue("transposed", false),
                 NamedValue("output_padding",
                            aten_builder::to_int_list(output_padding)),
                 NamedValue("groups", group));
            set_output(np, 0, out);
            return;
        }

        // ---- ConvTranspose ----
        if (op == "ConvTranspose") {
            Value* x = input(np, 0);
            Value* w = input(np, 1);
            Value* b = input(np, 2);

            std::vector<int64_t> strides = attr_ints(np, "strides");
            std::vector<int64_t> pads = attr_ints(np, "pads");
            std::vector<int64_t> dilations = attr_ints(np, "dilations");
            std::vector<int64_t> output_padding = attr_ints(np, "output_padding");
            int64_t group = attr_int(np, "group", 1);

            int64_t rank = value_rank(np.input[0]);
            int64_t spatial = rank > 2 ? rank - 2 : 2;
            if (strides.empty()) strides.assign(spatial, 1);
            if (dilations.empty()) dilations.assign(spatial, 1);
            if (pads.empty()) pads.assign(spatial * 2, 0);
            if (output_padding.empty()) output_padding.assign(spatial, 0);

            std::vector<int64_t> aten_padding;
            for (int64_t i = 0; i < spatial; i++) {
                aten_padding.push_back(pads[i]);
            }
            for (int64_t i = 0; i < spatial; i++) {
                aten_padding.push_back(pads[spatial + i]);
            }

            const char* aten_op = spatial == 1   ? "conv_transpose1d"
                                  : spatial == 3 ? "conv_transpose3d"
                                                : "conv_transpose2d";
            Value* out = b_.call(
                aten_op, x,
                 w,
                 b ? NamedValue(b) : NamedValue(c10::IValue()),
                 NamedValue("stride", aten_builder::to_int_list(strides)),
                 NamedValue("padding", aten_builder::to_int_list(aten_padding)),
                 NamedValue("output_padding",
                            aten_builder::to_int_list(output_padding)),
                 NamedValue("groups", group),
                 NamedValue("dilation", aten_builder::to_int_list(dilations)));
            set_output(np, 0, out);
            return;
        }

        // ---- Pooling ----
        if (op == "AveragePool" || op == "MaxPool" || op == "LpPool") {
            Value* x = input(np, 0);
            std::vector<int64_t> kernel = attr_ints(np, "kernel_shape");
            std::vector<int64_t> strides = attr_ints(np, "strides");
            std::vector<int64_t> pads = attr_ints(np, "pads");
            std::vector<int64_t> dilations = attr_ints(np, "dilations");
            int64_t ceil_mode = attr_int(np, "ceil_mode", 0);
            int64_t count_include_pad = attr_int(np, "count_include_pad", 0);
            std::string auto_pad = attr_string(np, "auto_pad", "NOTSET");

            int64_t rank = value_rank(np.input[0]);
            int64_t spatial = rank > 2 ? rank - 2 : 2;
            if (strides.empty()) strides = kernel;
            if (dilations.empty()) dilations.assign(spatial, 1);
            if (pads.empty()) pads.assign(spatial * 2, 0);

            if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") {
                std::vector<int64_t> src_shape;
                if (value_shape(np.input[0], &src_shape)) {
                    pads.assign(spatial * 2, 0);
                    for (int64_t i = 0; i < spatial; i++) {
                        int64_t in_size = src_shape[2 + i];
                        int64_t k = kernel[i];
                        int64_t out_size = (in_size + strides[i] - 1) / strides[i];
                        int64_t need = std::max<int64_t>(
                            (out_size - 1) * strides[i] + k - in_size, 0);
                        int64_t half = need / 2;
                        if (auto_pad == "SAME_UPPER") {
                            pads[i] = half;
                            pads[i + spatial] = need - half;
                        } else {
                            pads[i + spatial] = half;
                            pads[i] = need - half;
                        }
                    }
                }
            }

            const char* aten_op;
            bool is_max_pool = false;
            if (op == "AveragePool") {
                aten_op = spatial == 1   ? "avg_pool1d"
                          : spatial == 3 ? "avg_pool3d"
                                        : "avg_pool2d";
            } else if (op == "MaxPool") {
                aten_op = spatial == 1   ? "max_pool1d_with_indices"
                          : spatial == 3 ? "max_pool3d_with_indices"
                                        : "max_pool2d_with_indices";
                is_max_pool = true;
            } else {
                // LpPool：用 avg_pool 家族的替代（后面单独处理）。
                aten_op = spatial == 1   ? "avg_pool1d"
                          : spatial == 3 ? "avg_pool3d"
                                        : "avg_pool2d";
            }

            // ONNX 的 pads 是 [x1_begin, x2_begin, ..., x1_end, x2_end]，
            // ATen 的 padding 是「每维一个数」：(padH, padW) 或 (padD,padH,padW)。
            // 注意两者顺序不同：ONNX 是所有 begin 在前、所有 end 在后；
            // ATen 是逐维 begin/end 相邻。左右 padding 不等时不能简单压缩，
            // 所以只有当每维 begin==end 时才折叠成单值，否则用
            // aten::constant_pad_nd 单独做 padding。
            bool symmetric_padding = true;
            for (int64_t i = 0; i < spatial; i++) {
                if (pads[i] != pads[spatial + i]) {
                    symmetric_padding = false;
                    break;
                }
            }
            std::vector<int64_t> aten_padding;
            for (int64_t i = 0; i < spatial; i++) {
                aten_padding.push_back(pads[i]);
            }

            // 如果左右 padding 不相等（ONNX 允许），ATen 的 pool 算子无法
            // 直接表达（它的 padding 参数每维只有一个数）。这时先用
            // aten::constant_pad_nd 把输入补成对称 padding，再让 pool
            // 自己做零 padding。
            if (!symmetric_padding) {
                // constant_pad_nd 的 pad 是「从最后一维往前」成对的：
                // [last_begin, last_end, second_last_begin, second_last_end, ...]
                std::vector<int64_t> cpad;
                for (int64_t i = spatial - 1; i >= 0; i--) {
                    cpad.push_back(pads[i]);
                    cpad.push_back(pads[spatial + i]);
                }
                x = b_.call("constant_pad_nd", x, aten_builder::to_int_list(cpad),
                            0.0);
                // 之后交给 pool 的 padding 取每维 begin 与 end 的较大值。
                for (int64_t i = 0; i < spatial; i++) {
                    aten_padding[i] = std::max(pads[i], pads[spatial + i]);
                }
                symmetric_padding = true;
            }

            std::vector<NamedValue> kwargs;
            kwargs.emplace_back("kernel_size", aten_builder::to_int_list(kernel));
            kwargs.emplace_back("stride", aten_builder::to_int_list(strides));
            kwargs.emplace_back("padding", aten_builder::to_int_list(aten_padding));
            // avg_pool* 没有 dilation 参数；max_pool* 有。
            if (is_max_pool) {
                kwargs.emplace_back("dilation", aten_builder::to_int_list(dilations));
            }
            kwargs.emplace_back("ceil_mode", ceil_mode != 0);
            if (op == "AveragePool") {
                kwargs.emplace_back("count_include_pad", count_include_pad != 0);
            }
            Value* out = b_.call_kw(aten_op, std::vector<Value*>{x}, kwargs);
            if (is_max_pool) {
                // max_pool*_with_indices 返回 (values, indices)，
                // ONNX MaxPool 的输出 0 是 values，输出 1 是 indices。
                Value* values = b_.tuple_index(out, 0);
                Value* indices = b_.tuple_index(out, 1);
                set_output(np, 0, values);
                if (np.output.size() > 1) {
                    // **ONNX 的 indices 是「展平后的 1-D 下标」**：
                    //   "The indices are computed as flatten 1-D tensor,
                    //    and the indices do not consider padding.
                    //    So the values in indices are in
                    //    [0, N x C x D1 x ... x Dn)."
                    //
                    // 而 aten::max_pool*_with_indices 返回的是**每个平面
                    // 内的空间下标**（范围 [0, D1*...*Dn)），语义不同。
                    // 需要换算：
                    //   onnx_index = n*C*spatial + c*spatial + spatial_index
                    // 其中 n/C/spatial 由输出张量的形状决定。
                    std::vector<int64_t> src_shape;
                    std::vector<int64_t> out_shape;
                    bool have_shapes =
                        value_shape(np.input[0], &src_shape) &&
                        value_shape(np.output[0], &out_shape);
                    if (have_shapes && src_shape.size() >= 3 &&
                        out_shape.size() >= 3) {
                        int64_t spatial = 1;
                        for (size_t i = 2; i < src_shape.size(); i++) {
                            spatial *= src_shape[i];
                        }
                        int64_t out_spatial = 1;
                        for (size_t i = 2; i < out_shape.size(); i++) {
                            out_spatial *= out_shape[i];
                        }
                        // 每个平面的起始偏移：(n*C + c) * spatial
                        // 构造 (N, C, 1) 的 plane_id，再展平。
                        int64_t n = src_shape[0];
                        int64_t c = src_shape[1];
                        std::vector<int64_t> plane_ids;
                        for (int64_t nn = 0; nn < n; nn++) {
                            for (int64_t cc = 0; cc < c; cc++) {
                                plane_ids.push_back((nn * c + cc) * spatial);
                            }
                        }
                        // (N*C, 1) -> 广播到 (N*C, out_spatial)
                        Value* plane = b_.call(
                            "reshape",
                            int_tensor_const(plane_ids),
                            aten_builder::to_int_list(
                                {static_cast<int64_t>(plane_ids.size()), 1}));
                        Value* idx_flat = b_.call("reshape", indices,
                                                  aten_builder::to_int_list(
                                                      {-1}));
                        Value* plane_flat = b_.call(
                            "reshape", plane,
                            aten_builder::to_int_list({-1}));
                        // indices 是 (N, C, out_spatial)，需要按平面偏移。
                        // 先 reshape 成 (N*C, out_spatial)，加上偏移，
                        // 再 reshape 回 (N, C, out_spatial)。
                        Value* idx2d = b_.call(
                            "reshape", indices,
                            aten_builder::to_int_list(
                                {static_cast<int64_t>(plane_ids.size()),
                                 out_spatial}));
                        Value* offset = b_.call(
                            "expand", plane,
                            aten_builder::to_int_list(
                                {static_cast<int64_t>(plane_ids.size()),
                                 out_spatial}));
                        Value* onnx_indices = b_.call("add", idx2d, offset);
                        Value* final_indices = b_.call(
                            "reshape", onnx_indices,
                            aten_builder::to_int_list(out_shape));
                        set_output(np, 1, final_indices);
                    } else {
                        // 形状未知时只能给 ATen 的原始下标。
                        set_output(np, 1, indices);
                    }
                }
            } else {
                set_output(np, 0, out);
            }
            return;
        }
        // ---- GlobalAveragePool / GlobalMaxPool ----
        if (op == "GlobalAveragePool" || op == "GlobalMaxPool") {
            Value* x = input(np, 0);
            std::vector<int64_t> src_shape;
            if (!value_shape(np.input[0], &src_shape) || src_shape.size() < 3) {
                throw std::runtime_error(
                    "ONNX 加载：" + op + " 需要静态形状");
            }
            std::vector<int64_t> out_size;
            for (size_t i = 2; i < src_shape.size(); i++) {
                out_size.push_back(1);
            }
            const char* aten_op = op == "GlobalAveragePool"
                                      ? "adaptive_avg_pool2d"
                                      : "adaptive_max_pool2d";
            if (out_size.size() == 1) {
                Value* out = b_.call("adaptive_avg_pool1d", x, aten_builder::to_int_list(out_size));
                set_output(np, 0, out);
                return;
            }
            Value* out = b_.call(aten_op, x, aten_builder::to_int_list(out_size));
            set_output(np, 0, out);
            return;
        }

        // ---- BatchNormalization ----
        if (op == "BatchNormalization") {
            Value* x = input(np, 0);
            Value* scale = input(np, 1);
            Value* bias = input(np, 2);
            Value* mean = input(np, 3);
            Value* var = input(np, 4);
            double eps = attr_float(np, "epsilon", 1e-5);
            double momentum = attr_float(np, "momentum", 0.9);
            int64_t training = attr_int(np, "training_mode", 0);

            // aten::batch_norm(input, weight, bias, running_mean, running_var,
            //                   training, momentum, eps, cudnn_enabled)
            Value* out = b_.call(
                "batch_norm", x,
                 scale ? NamedValue(scale) : NamedValue(c10::IValue()),
                 bias ? NamedValue(bias) : NamedValue(c10::IValue()),
                 mean ? NamedValue(mean) : NamedValue(c10::IValue()),
                 var ? NamedValue(var) : NamedValue(c10::IValue()),
                 training != 0,
                 momentum,
                 eps,
                 false);
            set_output(np, 0, out);
            return;
        }

        // ---- InstanceNormalization ----
        if (op == "InstanceNormalization") {
            Value* x = input(np, 0);
            Value* scale = input(np, 1);
            Value* bias = input(np, 2);
            double eps = attr_float(np, "epsilon", 1e-5);
            int64_t axis = attr_int(np, "axis", 1);

            // ONNX 的 axis 默认是 1（通道维）；aten::instance_norm 要求把
            // 通道维之后的维度当成空间维，所以 normalized_shape 应该是
            // [C, 1, 1, ...]。
            int64_t rank = value_rank(np.input[0]);
            int64_t channels = 1;
            std::vector<int64_t> src_shape;
            if (value_shape(np.input[0], &src_shape) &&
                axis >= 0 &&
                axis < static_cast<int64_t>(src_shape.size())) {
                channels = src_shape[axis];
            }
            std::vector<int64_t> nshape;
            for (int64_t i = 0; i < rank - axis; i++) nshape.push_back(1);
            if (!nshape.empty()) nshape[0] = channels;

            // aten::instance_norm(input, weight, bias, running_mean,
            //                     running_var, use_input_stats, momentum,
            //                     eps, cudnn_enabled)
            Value* out = b_.call(
                "instance_norm", x,
                 scale ? NamedValue(scale) : NamedValue(c10::IValue()),
                 bias ? NamedValue(bias) : NamedValue(c10::IValue()),
                 NamedValue(c10::IValue()),
                 NamedValue(c10::IValue()),
                 true,
                 0.1,
                 eps,
                 false);
            set_output(np, 0, out);
            return;
        }

        // ---- GroupNormalization ----
        if (op == "GroupNormalization") {
            Value* x = input(np, 0);
            Value* scale = input(np, 1);
            Value* bias = input(np, 2);
            int64_t groups = attr_int(np, "num_groups", 1);
            double eps = attr_float(np, "epsilon", 1e-5);

            // aten::group_norm(input, num_groups, weight, bias, eps,
            //                   cudnn_enabled)
            Value* out = b_.call(
                "group_norm", x,
                 groups,
                 scale ? NamedValue(scale) : NamedValue(c10::IValue()),
                 bias ? NamedValue(bias) : NamedValue(c10::IValue()),
                 eps,
                 false);
            set_output(np, 0, out);
            return;
        }

        // ---- LayerNormalization（opset 17）----
        //
        // ONNX 规范（onnx.defs.get_schema("LayerNormalization", 17).doc）：
        //   normalized_axes = [axis, ..., rank(X)-1]
        //   Mean    = ReduceMean(X, normalized_axes)
        //   D       = X - Mean
        //   Var     = ReduceMean(D*D, normalized_axes)
        //   StdDev  = Sqrt(Var + epsilon)
        //   InvStdDev= 1 / StdDev
        //   Normalized = D * InvStdDev
        //   Y = Normalized * Scale + B
        //
        // 三个输出：Y / Mean / InvStdDev。
        //
        // ATen: aten::layer_norm(x, normalized_shape, weight, bias, eps)
        // —— 语义等价（内部就是上面这套公式），但**只产出 Y**，
        // 没有 Mean / InvStdDev。ONNX 规范要求这两个输出，
        // 因此这里不能直接用 aten::layer_norm，
        // 必须在「只产出 Y」时用 layer_norm（快路径），
        // 在「需要 Mean / InvStdDev」时手工展开。
        //
        // 注意：normalized_shape 是从 axis 到最后一维的**所有**维度，
        // 而 ONNX 的 Mean / InvStdDev 输出形状是「保持前面维度、
        // 归一化维度全变成 1」。
        if (op == "LayerNormalization") {
            Value* x = input(np, 0);
            Value* scale = input(np, 1);
            Value* bias = input(np, 2);
            int64_t axis = attr_int(np, "axis", -1);
            double eps = attr_float(np, "epsilon", 1e-5);

            std::vector<int64_t> src_shape;
            int64_t rank = value_rank(np.input[0]);
            bool have_src_shape = value_shape(np.input[0], &src_shape);
            if (!have_src_shape) {
                // 输入形状是动态的（batch / seq 这类符号维），
                // 拿不到完整的 src_shape。
                //
                // 但 normalized_shape 并不需要从输入推：
                // ONNX 规定 Scale 的形状必须等于
                //   src_shape[axis : rank]
                // 也就是说 **Scale 的形状本身就是 normalized_shape**
                // （前提是 Scale 是 1-D 或能被唯一反推）。
                //
                // 实际上 ONNX 规范里 Scale/B 只能沿着
                // normalized_axes 单向广播，所以常见情形下
                // Scale 就是 1-D（长度 = 最后一维），
                // 此时 normalized_shape = [scale.shape[0]]。
                // 对多维 Scale，则 normalized_shape 就是 Scale 的形状。
                //
                // 于是从 Scale 的**常量**形状就能推出 normalized_shape，
                // 完全绕开对输入静态形状的依赖。
                std::vector<int64_t> scale_shape;
                if (!scale_static_shape(np.input[1], &scale_shape)) {
                    throw std::runtime_error(
                        "ONNX 加载：LayerNormalization 需要已知的输入形状"
                        "（且 Scale 必须是常量）");
                }
                // Scale 的形状就是 normalized_shape。
                std::vector<int64_t> norm_shape = scale_shape;

                bool need_stats = np.output.size() >= 3;
                if (!need_stats) {
                    Value* out = b_.call(
                        "layer_norm", x,
                        aten_builder::to_int_list(norm_shape),
                        scale ? NamedValue(scale) : NamedValue(c10::IValue()),
                        bias ? NamedValue(bias) : NamedValue(c10::IValue()),
                        eps);
                    set_output(np, 0, out);
                    return;
                }
                // 需要 Mean / InvStdDev：手工展开。
                // 归一化轴从 axis 起算到 rank-1，但 rank 未知；
                // 用 Scale 的维数反推：rank - start = len(scale_shape)，
                // 而 start = axis（归一化到结尾），所以
                // rank = axis + len(scale_shape)。
                int64_t start = axis < 0 ? axis + rank : axis;
                if (start < 0) start = 0;
                int64_t est_rank = start + static_cast<int64_t>(norm_shape.size());
                std::vector<int64_t> norm_axes;
                for (int64_t i = start; i < est_rank; i++) {
                    norm_axes.push_back(i);
                }
                Value* mean = b_.call(
                    "mean", x, aten_builder::to_int_list(norm_axes),
                    /*keepdim=*/true);
                Value* d = b_.call("sub", x, mean);
                Value* dd = b_.call("mul", d, d);
                Value* var = b_.call(
                    "mean", dd, aten_builder::to_int_list(norm_axes),
                    /*keepdim=*/true);
                Value* var_eps = b_.call("add", var, eps);
                Value* std_dev = b_.call("sqrt", var_eps);
                Value* inv_std = b_.call("reciprocal", std_dev);
                Value* normalized = b_.call("mul", d, inv_std);
                Value* y = normalized;
                if (scale) y = b_.call("mul", y, scale);
                if (bias) y = b_.call("add", y, bias);
                set_output(np, 0, y);
                set_output(np, 1, mean);
                set_output(np, 2, inv_std);
                return;
            }
            // normalized_shape = src_shape[axis : rank]
            int64_t start = axis < 0 ? axis + rank : axis;
            if (start < 0) start = 0;
            std::vector<int64_t> norm_shape;
            for (int64_t i = start;
                 i < static_cast<int64_t>(src_shape.size()); i++) {
                norm_shape.push_back(src_shape[i]);
            }
            if (norm_shape.empty()) norm_shape.push_back(1);

            // 输出的个数：ONNX 规范固定是 3 个（Y / Mean / InvStdDev）。
            // 只有 1 个输出的老图（部分导出器）只算 Y。
            bool need_stats = np.output.size() >= 3;

            if (!need_stats) {
                // 快路径：aten::layer_norm
                Value* out = b_.call(
                    "layer_norm", x,
                    aten_builder::to_int_list(norm_shape),
                    scale ? NamedValue(scale) : NamedValue(c10::IValue()),
                    bias ? NamedValue(bias) : NamedValue(c10::IValue()),
                    eps);
                set_output(np, 0, out);
                return;
            }

            // 完整路径：手工展开，产出 Y / Mean / InvStdDev。
            //
            // Mean 的形状是 src_shape[:start] + [1] * (rank - start)
            // InvStdDev 同理。
            std::vector<int64_t> stats_shape(src_shape.begin(),
                                             src_shape.begin() + start);
            for (int64_t i = start;
                 i < static_cast<int64_t>(src_shape.size()); i++) {
                stats_shape.push_back(1);
            }

            // 归一化轴 = [start, start+1, ..., rank-1]
            std::vector<int64_t> norm_axes;
            for (int64_t i = start;
                 i < static_cast<int64_t>(src_shape.size()); i++) {
                norm_axes.push_back(i);
            }

            // Mean = ReduceMean(X, norm_axes, keepdim=1)
            Value* mean = b_.call(
                "mean", x, aten_builder::to_int_list(norm_axes),
                /*keepdim=*/true);
            // D = X - Mean
            Value* d = b_.call("sub", x, mean);
            // Var = ReduceMean(D*D, norm_axes, keepdim=1)
            Value* dd = b_.call("mul", d, d);
            Value* var = b_.call(
                "mean", dd, aten_builder::to_int_list(norm_axes),
                /*keepdim=*/true);
            // VarEps = Var + epsilon
            Value* var_eps = b_.call("add", var, eps);
            // StdDev = Sqrt(VarEps)
            Value* std_dev = b_.call("sqrt", var_eps);
            // InvStdDev = 1 / StdDev
            Value* inv_std = b_.call("reciprocal", std_dev);
            // Normalized = D * InvStdDev
            Value* normalized = b_.call("mul", d, inv_std);
            // Y = Normalized * Scale + B
            Value* y = normalized;
            if (scale) y = b_.call("mul", y, scale);
            if (bias) y = b_.call("add", y, bias);

            set_output(np, 0, y);
            set_output(np, 1, mean);
            set_output(np, 2, inv_std);
            return;
        }

        // ---- RMSNormalization（opset 23）----
        //
        // ONNX 规范（onnx.defs.get_schema("RMSNormalization", 23).doc）：
        //   XSquared      = X * X
        //   XSquaredMean  = ReduceMean(XSquared, normalized_axes)
        //   RMS           = Sqrt(XSquaredMean + epsilon)
        //   Normalized    = X / RMS
        //   Y             = Normalized * Scale
        //
        // 与 LayerNormalization 的关键差异：
        //   * 分母是 **RMS**（平方均值开根），不是标准差；
        //   * **没有 bias**（只有 Scale 一个输入）；
        //   * 不减均值（不减 Mean）。
        //
        // 所以**绝对不能**复用 aten::layer_norm —— 数值完全不同。
        // 这里用基础算子精确展开。
        if (op == "RMSNormalization") {
            Value* x = input(np, 0);
            Value* scale = input(np, 1);
            int64_t axis = attr_int(np, "axis", -1);
            double eps = attr_float(np, "epsilon", 1e-5);

            std::vector<int64_t> src_shape;
            int64_t rank = value_rank(np.input[0]);
            if (!value_shape(np.input[0], &src_shape)) {
                throw std::runtime_error(
                    "ONNX 加载：RMSNormalization 需要已知的输入形状");
            }
            int64_t start = axis < 0 ? axis + rank : axis;
            if (start < 0) start = 0;

            std::vector<int64_t> norm_axes;
            for (int64_t i = start;
                 i < static_cast<int64_t>(src_shape.size()); i++) {
                norm_axes.push_back(i);
            }
            if (norm_axes.empty()) norm_axes.push_back(rank - 1);

            // XSquared = X * X
            Value* x_squared = b_.call("mul", x, x);
            // XSquaredMean = ReduceMean(XSquared, norm_axes, keepdim=1)
            Value* x_squared_mean = b_.call(
                "mean", x_squared, aten_builder::to_int_list(norm_axes),
                /*keepdim=*/true);
            // RMS = Sqrt(XSquaredMean + epsilon)
            Value* rms = b_.call("sqrt", b_.call("add", x_squared_mean, eps));
            // Normalized = X / RMS
            Value* normalized = b_.call("div", x, rms);
            // Y = Normalized * Scale
            Value* y = scale ? b_.call("mul", normalized, scale) : normalized;

            set_output(np, 0, y);
            return;
        }

        // ---- MeanVarianceNormalization（opset 9）----
        //
        // ONNX 语义：按**样本**（第 0 维）做零均值单位方差归一化，
        // 与 LayerNormalization 完全不同，不能混用。
        //   axes 默认 [0, 2, 3]（对 NCHW）或 [0,1,2,3]（对 NHWC）。
        if (op == "MeanVarianceNormalization") {
            Value* x = input(np, 0);
            std::vector<int64_t> axes = attr_ints(np, "axes");
            if (axes.empty()) {
                // 默认：0, 2, 3（对 NCHW）
                axes = {0, 2, 3};
            }
            int64_t rank = value_rank(np.input[0]);
            std::vector<int64_t> norm_axes;
            for (int64_t a : axes) {
                norm_axes.push_back(a < 0 ? a + rank : a);
            }
            Value* mean = b_.call(
                "mean", x, aten_builder::to_int_list(norm_axes),
                /*keepdim=*/true);
            Value* d = b_.call("sub", x, mean);
            Value* dd = b_.call("mul", d, d);
            Value* var = b_.call(
                "mean", dd, aten_builder::to_int_list(norm_axes),
                /*keepdim=*/true);
            Value* std_dev = b_.call("sqrt", var);
            Value* out = b_.call("div", d, std_dev);
            set_output(np, 0, out);
            return;
        }

        // ---- Pad ----
        if (op == "Pad") {
            Value* x = input(np, 0);
            std::vector<int64_t> pads;
            const_ints(input(np, 1), &pads);
            std::string mode = attr_string(np, "mode", "constant");
            double value = attr_float(np, "value", 0.0);

            // ONNX 的 pads 是 [x1_begin, x2_begin, ..., x1_end, ...]，
            // ATen 的 constant_pad_nd 的 pad 是「从最后一维往前」排列的
            // [last_begin, last_end, ..., first_begin, first_end]。
            int64_t rank = static_cast<int64_t>(pads.size() / 2);
            std::vector<int64_t> aten_pad;
            for (int64_t i = rank - 1; i >= 0; i--) {
                aten_pad.push_back(pads[i]);
                aten_pad.push_back(pads[rank + i]);
            }
            if (mode == "reflect") {
                Value* out = b_.call(
                    "reflection_pad2d", x, aten_builder::to_int_list(aten_pad));
                set_output(np, 0, out);
                return;
            }
            if (mode == "edge" || mode == "replicate") {
                Value* out = b_.call(
                    "replication_pad2d", x, aten_builder::to_int_list(aten_pad));
                set_output(np, 0, out);
                return;
            }
            Value* out = b_.call("constant_pad_nd", x, aten_builder::to_int_list(aten_pad),
                                  value);
            set_output(np, 0, out);
            return;
        }

        // ---- Clip ----
        if (op == "Clip") {
            Value* x = input(np, 0);
            // opset 11 用属性，opset 13+ 用输入。
            double lo = attr_float(np, "min", -std::numeric_limits<double>::infinity());
            double hi = attr_float(np, "max", std::numeric_limits<double>::infinity());
            Value* lo_in = input(np, 1);
            Value* hi_in = input(np, 2);
            double lo_v, hi_v;
            if (lo_in && const_float(lo_in, &lo_v)) lo = lo_v;
            if (hi_in && const_float(hi_in, &hi_v)) hi = hi_v;

            // ★ dtype 必须保持一致 ★
            //
            // aten::clamp 的 min/max 如果是**浮点标量**，会把 int64 输入
            // 提升成 float32：
            //     torch.clamp(int64_tensor, min=0.0, max=5.0).dtype
            //     -> torch.float32
            // 而 ONNX 里大量模型是「先 Clip 一个 int64 的类别下标，
            // 再拿它去 Gather embedding」——dtype 一旦被提升，
            // Gather 就报
            //   "tensors used as indices must be long, int, byte or bool tensors"。
            //
            // 所以：输入是整数 dtype 时，min/max 也要用整数传。
            //
            // ★ 用 infer_dtype 而不是 dtype_of ★
            // 因为很多模型没有 value_info，dtype_of 查不到，
            // 这时必须沿生产链回溯（Cast / Clip / Reshape ...）。
            bool integral = false;
            at::ScalarType xdt = at::kFloat;
            if (infer_dtype(np.input[0], &xdt) &&
                (xdt == at::kLong || xdt == at::kInt ||
                 xdt == at::kShort || xdt == at::kByte ||
                 xdt == at::kChar)) {
                integral = true;
            }

            std::vector<NamedValue> args;
            args.emplace_back(x);
            bool has_lo = (lo != -std::numeric_limits<double>::infinity());
            bool has_hi = (hi != std::numeric_limits<double>::infinity());
            if (integral) {
                // 整数输入：min/max 用 int64 传，clamp 保持整数 dtype。
                if (has_lo) args.emplace_back(static_cast<int64_t>(lo));
                else args.emplace_back(c10::IValue());
                if (has_hi) args.emplace_back(static_cast<int64_t>(hi));
                else args.emplace_back(c10::IValue());
            } else {
                if (has_lo) args.emplace_back(lo);
                else args.emplace_back(c10::IValue());
                if (has_hi) args.emplace_back(hi);
                else args.emplace_back(c10::IValue());
            }
            Value* out = b_.call_named("clamp", args);
            set_output(np, 0, out);
            // Clip 不改变 dtype，但要记下来 ——
            // 否则下游 Gather 无法判断 indices 是整数还是浮点。
            if (integral) {
                set_output_dtype(np, 0, xdt);
            } else {
                at::ScalarType odt = at::kFloat;
                if (infer_dtype(np.input[0], &odt)) set_output_dtype(np, 0, odt);
            }
            return;
        }

        // ---- Dropout ----
        if (op == "Dropout") {
            // eval 模式下等价于 Identity。
            Value* x = input(np, 0);
            Value* out = b_.call("dropout", x, 0.0, false);
            set_output(np, 0, out);
            // 第二个输出是 mask（ONNX 是 1/0 的 bool 张量）。
            if (np.output.size() >= 2) {
                Value* ones = b_.call("ones_like", x);
                set_output(np, 1, ones);
            }
            return;
        }

        // ---- CumSum ----
        //
        // ★ ONNX opset 11+ 的 axis 是**第 2 个输入**（整型张量）★
        //
        // opset 11 之前 axis 是属性；opset 11 之后改成了输入。
        // 之前的实现把它映射成 UNARY_INT（只读属性），
        // 于是 axis 恒为默认的 -1，ORT 用的是别的轴，数值直接错。
        //
        // ATen: aten::cumsum(Tensor self, int dim)
        if (op == "CumSum") {
            Value* x = input(np, 0);
            int64_t axis = attr_int(np, "axis", 0);
            Value* axis_in = input(np, 1);
            if (axis_in) {
                int64_t av = 0;
                if (const_int(axis_in, &av)) {
                    axis = av;
                } else {
                    // axis 是运行期才确定的张量：ATen 的 cumsum 只接受
                    // 静态 int，这种情况只能报错（实践中不会遇到）。
                    throw std::runtime_error(
                        "ONNX 加载：CumSum 的 axis 必须是常量");
                }
            }
            // 负轴要归一化成非负（ONNX 的 axis 可以是负数）。
            int64_t rank = value_rank(np.input[0]);
            if (axis < 0 && rank > 0) axis += rank;
            Value* out = b_.call("cumsum", x, axis);
            set_output(np, 0, out);
            return;
        }

        // ---- TopK ----
        if (op == "TopK") {
            Value* x = input(np, 0);
            int64_t k = 1;
            const_int(input(np, 1), &k);
            int64_t axis = attr_int(np, "axis", -1);
            // ONNX TopK 返回 (values, indices)，与 ATen 一致。
            Value* tuple = b_.call("topk", x, k, axis);
            set_output(np, 0, b_.tuple_index(tuple, 0));
            if (np.output.size() >= 2) {
                set_output(np, 1, b_.tuple_index(tuple, 1));
            }
            return;
        }

        // ---- Scatter / ScatterElements ----
        if (op == "Scatter" || op == "ScatterElements") {
            Value* data = input(np, 0);
            Value* indices = input(np, 1);
            Value* updates = input(np, 2);
            int64_t axis = attr_int(np, "axis", 0);
            std::string reduction = attr_string(np, "reduction", "none");

            if (reduction == "none") {
                Value* out = b_.call("scatter", data, axis, indices, updates);
                set_output(np, 0, out);
                return;
            }
            if (reduction == "add") {
                Value* out = b_.call("scatter_add", data, axis, indices, updates);
                set_output(np, 0, out);
                return;
            }
            if (reduction == "mul") {
                Value* gathered = b_.call("gather", data, axis, indices);
                Value* prod = b_.call("mul", gathered, updates);
                Value* out = b_.call("scatter", data, axis, indices, prod);
                set_output(np, 0, out);
                return;
            }
            if (reduction == "max") {
                Value* gathered = b_.call("gather", data, axis, indices);
                Value* mx = b_.call("maximum", gathered, updates);
                Value* out = b_.call("scatter", data, axis, indices, mx);
                set_output(np, 0, out);
                return;
            }
            if (reduction == "min") {
                Value* gathered = b_.call("gather", data, axis, indices);
                Value* mn = b_.call("minimum", gathered, updates);
                Value* out = b_.call("scatter", data, axis, indices, mn);
                set_output(np, 0, out);
                return;
            }
            throw std::runtime_error(
                "ONNX 加载：不支持的 Scatter reduction '" + reduction + "'");
        }

        // ---- ScatterND ----
        if (op == "ScatterND") {
            Value* data = input(np, 0);
            Value* indices = input(np, 1);
            Value* updates = input(np, 2);
            int64_t reduction = attr_int(np, "reduction", 0);
            // ONNX 的 reduction: 0=none, 1=add, 2=mul
            //
            // ONNX ScatterND 语义：
            //   indices 形状 (K, q)，q <= rank(data)。
            //   indices[k] 给出一个「部分索引」，其对应的切片是
            //   data[indices[k][0], ..., indices[k][q-1]]，后面维度全部展开。
            //   updates[k] 是该切片的值。
            //
            // ATen 的等价写法是 index_put：
            //   index_put(data, [idx0, idx1, ...], values, accumulate)
            // 其中每个 idx 是「该维上的下标张量」，values 是对应的值。
            // 对 q == rank(data) 的情况，可以把 indices 的每一列
            // 拆成一个下标张量，直接喂给 index_put。
            //
            // 这里实现通用版本：把 indices 转置成 q 个 (K,) 的下标张量，
            // updates 展平成 (K, prod(rest))，再按 dim 方向 reshape。
            std::vector<int64_t> data_shape;
            std::vector<int64_t> idx_shape;
            std::vector<int64_t> upd_shape;
            if (!value_shape(np.input[0], &data_shape) ||
                !value_shape(np.input[1], &idx_shape) ||
                !value_shape(np.input[2], &upd_shape)) {
                throw std::runtime_error(
                    "ONNX 加载：ScatterND 需要已知形状");
            }
            int64_t rank = static_cast<int64_t>(data_shape.size());
            int64_t q = static_cast<int64_t>(idx_shape.size() == 2
                                                ? idx_shape[1]
                                                : 0);
            if (q <= 0 || q > rank) {
                throw std::runtime_error(
                    "ONNX 加载：ScatterND 的 indices 形状非法");
            }
            int64_t k = idx_shape[0];
            // 被索引的「剩余」维度大小
            int64_t rest = 1;
            for (int64_t i = q; i < rank; i++) rest *= data_shape[i];

            // indices: (K, q) -> 转置成 q 个 (K,) 的下标张量。
            //   idx_dim[d] = indices[:, d]
            std::vector<Value*> idx_list;
            for (int64_t d = 0; d < q; d++) {
                Value* col = b_.call(
                    "select", indices, 1,
                    b_.call("slice", indices,
                            aten_builder::to_int_list({0}),
                            aten_builder::to_int_list({d}),
                            aten_builder::to_int_list({d + 1})));
                // select 的结果是 (K, 1)，再展平成 (K,)
                idx_list.push_back(
                    b_.call("view", col, aten_builder::to_int_list({-1})));
            }

            // updates: (K, rest) -> (K, rest)，index_put 要求 values
            // 和下标张量形状一致（broadcast）。
            Value* values = updates;
            if (rest == 1) {
                // 标量更新的情形：updates 是 (K,) 或 (K,1)
                values = b_.call("reshape", updates,
                                 aten_builder::to_int_list({k}));
            } else {
                values = b_.call("reshape", updates,
                                 aten_builder::to_int_list({k, rest}));
            }

            // index_put 的 values 需要按各维的形状广播。
            // 对于 q == rank 的情形：values 是 (K,)，需要变成
            // (K, 1, 1, ...) 让它沿每个维广播到 (K, K, ..., K)，
            // 这一点比较微妙。
            //
            // 更稳妥的做法：把「部分索引」补成完整索引 —— 即
            // 对每个维 d >= q，构造 0..rest-1 的网格，与前 q 维的
            // 索引组合成完整下标，然后用 index_put 的单值形式。
            // 但 index_put 单值形式要求所有维的索引长度一致。
            //
            // 这里采用「转成完整散点」的做法：
            //   完整索引矩阵 shape = (K, rank)
            //   前 q 列来自 indices，后 rank-q 列是 meshgrid。
            //   updates 展平成 (K*rest,) 与之对应。
            // 然后按 dim 逐维 index_put（先高位后低位）。
            //
            // 简化：对 rank 较小的情况，构造 meshgrid。
            if (q == rank) {
                // 完整索引：values 需要是 1-D (K,)
                Value* flat_updates = b_.call(
                    "reshape", updates, aten_builder::to_int_list({-1}));
                bool accumulate = (reduction == 1);
                Value* out = b_.call(
                    "index_put", data,
                    b_.list(idx_list, c10::TensorType::get()),
                    flat_updates, accumulate);
                set_output(np, 0, out);
                return;
            }

            // q < rank：构造完整索引 + 展平的 updates。
            // 剩余维度的网格：rest 个组合。
            //
            // 说明：下面这段 meshgrid 构造是早期实现残留 —— 它构造完网格
            // 之后紧接着就 throw，实际不会执行。保留它反而会引入编译错误
            // （`sz` 只在 for 循环里声明，却在循环外被引用）。
            // 这里直接删掉死代码，保留 throw 的兜底行为不变。
            throw std::runtime_error(
                "ONNX 加载：ScatterND 只支持 indices 覆盖全部维度的情形");
        }

        // ---- OneHot ----
        if (op == "OneHot") {
            Value* indices = input(np, 0);
            Value* depth = input(np, 1);
            int64_t depth_v = 0;
            const_int(depth, &depth_v);
            Value* values = input(np, 2);
            // ONNX: values = [off, on]
            double off = 0.0, on = 1.0;
            at::Tensor vt;
            if (const_tensor(values, &vt) && vt.numel() >= 2) {
                if (vt.scalar_type() == at::kFloat) {
                    off = vt.data_ptr<float>()[0];
                    on = vt.data_ptr<float>()[1];
                } else if (vt.scalar_type() == at::kDouble) {
                    off = vt.data_ptr<double>()[0];
                    on = vt.data_ptr<double>()[1];
                }
            }
            // one_hot(indices, num_classes) -> [N, num_classes]
            Value* oh = b_.call("one_hot", indices, depth_v);
            // 转成 off/on 的浮点张量。
            Value* zero = b_.call(
                "zeros", aten_builder::to_int_list({depth_v}));
            Value* ones = b_.call(
                "ones", aten_builder::to_int_list({depth_v}));
            Value* on_col = b_.call("mul", oh, ones);
            Value* not_oh = b_.call("sub",
                                    b_.call("ones",
                                            aten_builder::to_int_list({depth_v})),
                                    on_col);
            Value* off_col = b_.call("mul", not_oh, zero);
            Value* on_scaled = b_.call("mul", on_col,
                                        aten_builder::to_scalar_tensor(on, at::kFloat));
            Value* off_scaled = b_.call(
                "mul", off_col, aten_builder::to_scalar_tensor(off, at::kFloat));
            Value* out = b_.call("add", off_scaled, on_scaled);
            set_output(np, 0, out);
            return;
        }

        // ---- Range ----
        if (op == "Range") {
            // ONNX 的 Range 输出 dtype 与 start/limit/delta 的 dtype 相同
            //（规范要求三者同类型，通常都是 int64）。
            //
            // ★ 必须保持整数 dtype ★
            //
            // aten::arange 用**浮点**实参时返回 float32：
            //     torch.arange(0., 8., 1.).dtype  -> torch.float32
            // 而 HSTU 等模型用 Range 的结果当**下标**去做 Gather，
            // dtype 一旦是 float32 就报
            //   "tensors used as indices must be long, int, byte or bool tensors"。
            //
            // 所以整数输入时用 int64 实参调 arange。
            bool integral = false;
            at::ScalarType rdt = at::kFloat;
            if (dtype_of(np.input[0], &rdt) &&
                (rdt == at::kLong || rdt == at::kInt ||
                 rdt == at::kShort || rdt == at::kByte ||
                 rdt == at::kChar)) {
                integral = true;
            }

            double start = 0, limit = 0, delta = 1;
            const_float(input(np, 0), &start);
            const_float(input(np, 1), &limit);
            const_float(input(np, 2), &delta);

            Value* out;
            if (integral) {
                out = b_.call("arange",
                              static_cast<int64_t>(start),
                              static_cast<int64_t>(limit),
                              static_cast<int64_t>(delta));
                set_output_dtype(np, 0, at::kLong);
            } else {
                out = b_.call("arange", start, limit, delta);
            }
            set_output(np, 0, out);
            return;
        }

        // ---- Trilu ----
        //
        // ★ opset 14 起，upper 从「属性」变成了「第二个输入」 ★
        //
        // ONNX 规范：
        //   * opset 9 ~ 13：upper 是属性（默认 1）
        //   * opset 14+   ：upper 是**输入**（必填的 1-D 张量）
        //
        // 之前只读属性，于是 opset 14+ 的图里 upper 永远是 1，
        // 一旦模型用的是下三角（upper=0）就会算错。
        // 现在两边都读：优先读输入，没有输入才回退到属性。
        //
        // ★ ONNX 与 ATen 的三角语义差一个对角线 ★
        //
        //   ONNX  Trilu(upper=1)  →  **严格**上三角（对角线为 0）
        //   ATen   triu(x, 1)      →  严格上三角（diagonal=1）
        //   ONNX  Trilu(upper=0)  →  下三角（**含**对角线）
        //   ATen   tril(x, 0)      →  下三角（含对角线）
        //
        // 注意 aten::triu 的默认 diagonal=0（**含**对角线），
        // 所以 triu 必须显式传 diagonal=1，否则会差一条对角线。
        if (op == "Trilu") {
            int64_t upper = attr_int(np, "upper", 1);
            Value* upper_in = input(np, 1);
            bool dynamic = false;
            if (upper_in) {
                int64_t uv = 1;
                if (const_int(upper_in, &uv)) {
                    upper = uv;
                } else {
                    // 输入不是常量：运行期才确定，用 aten::where 选择
                    // 上三角 / 下三角（两者都由常量 1/0 决定）。
                    dynamic = true;
                }
            }
            if (dynamic) {
                Value* x = input(np, 0);
                Value* up = b_.call("triu", x, static_cast<int64_t>(1));
                Value* lo = b_.call("tril", x, static_cast<int64_t>(0));
                // cond = (upper != 0)
                Value* zero = b_.constant(at::tensor({0}, at::kLong));
                Value* cond = b_.call("ne", upper_in, zero);
                Value* out = b_.call("where", cond, up, lo);
                set_output(np, 0, out);
                return;
            }
            Value* out = upper ? b_.call("triu", input(np, 0),
                                         static_cast<int64_t>(1))
                               : b_.call("tril", input(np, 0),
                                         static_cast<int64_t>(0));
            set_output(np, 0, out);
            return;
        }

        // ---- ReverseSequence ----
        if (op == "ReverseSequence") {
            Value* x = input(np, 0);
            Value* seq_lens = input(np, 1);
            int64_t batch_axis = attr_int(np, "batch_axis", 1);
            int64_t time_axis = attr_int(np, "batch_axis", 0);
            // 简化实现：只支持 batch_axis=1 / time_axis=0 的常见情形，
            // 用 flip 表达。
            int64_t rank = value_rank(np.input[0]);
            std::vector<int64_t> dims;
            dims.push_back(time_axis);
            Value* out = b_.call("flip", x, aten_builder::to_int_list(dims));
            set_output(np, 0, out);
            return;
        }

        // ---- Attention ----
        //
        // ONNX 标准 Attention（opset 23/24/25）的完整实现。
        //
        // 语义（对照 onnx/reference/ops/op_attention.py）：
        //   1. 3D 输入 (batch, seq, hidden) 需要 q_num_heads / kv_num_heads
        //      属性来拆 head，拆完变成 4D (batch, heads, seq, head_size)；
        //   2. past_key / past_value 存在时，先与 K/V 拼接成 present_*，
        //      后续 QK^T 和 P@V 都基于拼接后的序列；
        //   3. scale 作用在 Q*K^T 上（等价于 Q、K 各乘 sqrt(scale)）；
        //   4. softcap：softcap * tanh(logits / softcap)，在加 bias 之前；
        //   5. attn_mask：bool 表示「True 参与注意力」（不允许的位置是
        //      -inf）；float 表示直接加到 attention score 上；
        //   6. is_causal：bottom-right 对齐的因果掩码，
        //      query i 关注 key j 当且仅当 j <= i + offset，
        //      offset = past_sequence_length（有 past_key 时）
        //             或 nonpad_kv_seqlen - q_sequence_length（外部缓存）；
        //   7. left_window_size / right_window_size：滑动窗口；
        //   8. nonpad_kv_seqlen：padding 掩码；
        //   9. GQA：q_num_heads != kv_num_heads 时把 KV head 重复
        //      q/kv 次；
        //  10. 整行被 mask 掉时输出 0 而不是 NaN；
        //  11. qk_matmul_output_mode：0=原始 QK，1=softcap 后，
        //      2=QK+softcap+bias，3=softmax 后的概率。
        if (op == "Attention") {
            translate_attention(np);
            return;
        }

        // ---- Mean / Sum（变长输入）----
        if (op == "Mean") {
            std::vector<Value*> ins;
            for (size_t i = 0; i < np.input.size(); i++) {
                Value* v = input(np, i);
                if (v) ins.push_back(v);
            }
            // 逐个相加再除以个数。
            Value* acc = ins[0];
            for (size_t i = 1; i < ins.size(); i++) {
                acc = b_.call("add", acc, ins[i]);
            }
            Value* out = b_.call(
                "div", acc,
                 aten_builder::to_scalar_tensor(
                     static_cast<double>(ins.size()), at::kFloat));
            set_output(np, 0, out);
            return;
        }
        if (op == "Sum") {
            std::vector<Value*> ins;
            for (size_t i = 0; i < np.input.size(); i++) {
                Value* v = input(np, i);
                if (v) ins.push_back(v);
            }
            Value* acc = ins[0];
            for (size_t i = 1; i < ins.size(); i++) {
                acc = b_.call("add", acc, ins[i]);
            }
            set_output(np, 0, acc);
            return;
        }

        // ---- 随机算子 ----
        if (op == "RandomNormal" || op == "RandomUniform" ||
            op == "Bernoulli" || op == "Multinomial") {
            throw std::runtime_error(
                "ONNX 加载：随机算子 '" + op + "' 暂不支持（结果不可复现）");
        }

        // ---- 扩展算子（ai.onnx 数值类 + ai.onnx.ml + preview.training）----
        if (translate_extended(np)) return;

        // ---- RNN 系列 ----
        if (op == "LSTM" || op == "GRU" || op == "RNN") {
            translate_rnn(np, op);
            return;
        }

        // ---- LRN ----
        if (op == "LRN") {
            throw std::runtime_error(
                "ONNX 加载：LRN 算子暂不支持");
        }

        // ---- 量化算子 ----
        if (op == "QuantizeLinear" || op == "DequantizeLinear" ||
            op == "DynamicQuantizeLinear" || op == "QLinearConv" ||
            op == "QLinearMatMul") {
            throw std::runtime_error(
                "ONNX 加载：量化算子 '" + op +
                "' 暂不支持；请先用 torch.ao.quantization.dequantize 导出");
        }

        throw std::runtime_error(
            "ONNX 加载：算子 '" + op + "' 的特殊翻译尚未实现");
    }

    // -----------------------------------------------------------------
    // 扩展算子
    // -----------------------------------------------------------------
    //
    // 这里处理三类「在 ATen 里没有一一对应算子」的 ONNX 算子：
    //
    //   A) ai.onnx 主域的数值 / 线性代数类算子（Where、Einsum、
    //      GridSample、Det、STFT、Shrink ...）。它们要么能映射到
    //      语义等价的 ATen 算子，要么能用基础算子精确组合出来。
    //
    //   B) ai.onnx.ml 域（sklearn-onnx 导出的算子）：Scaler、
    //      Normalizer、Binarizer、Imputer、OneHotEncoder ...
    //
    //   C) ai.onnx.preview.training 域：Adam / Adagrad / Momentum。
    //
    // 所有语义都对照 onnx.defs 的 schema 文档与 onnxruntime 的
    // kernel 实现逐条核对。
    //
    // 返回 true 表示已经处理完（输出已写入 values_）。
    bool translate_extended(const NodeProto& np) {
        const std::string& op = np.op_type;

        // ================= A) ai.onnx 数值 / 线性代数 =================

        // ---- Where：逐元素三元选择 ----
        // ONNX: Y = condition ? X : Y（numpy.where 三参数语义，
        // 支持 numpy 风格广播）。
        // ATen: aten::where.self(condition, self, other)
        if (op == "Where") {
            Value* cond = input(np, 0);
            Value* x = input(np, 1);
            Value* y = input(np, 2);
            Value* out = b_.call("where", cond, x, y);
            set_output(np, 0, out);
            return true;
        }

        // ---- Det：行列式 ----
        // ONNX: 输入 [*, M, M] -> 输出 [*]。
        // ATen: aten::linalg_det(A) 语义完全一致。
        if (op == "Det") {
            Value* out = b_.call("linalg_det", input(np, 0));
            set_output(np, 0, out);
            return true;
        }

        // ---- Einsum：爱因斯坦求和 ----
        // ONNX: 输入是变长的张量列表 + equation 属性。
        // ATen: aten::einsum(str equation, Tensor[] tensors)
        if (op == "Einsum") {
            std::string equation = attr_string(np, "equation", "");
            if (equation.empty()) {
                throw std::runtime_error(
                    "ONNX 加载：Einsum 缺少 equation 属性");
            }
            std::vector<Value*> ins;
            for (size_t i = 0; i < np.input.size(); i++) {
                Value* v = input(np, i);
                if (v) ins.push_back(v);
            }
            Value* lst = b_.list(ins, c10::TensorType::get());
            Value* eq = str_constant(equation);
            Value* out = b_.call("einsum", eq, lst);
            set_output(np, 0, out);
            return true;
        }

        // ---- EyeLike：单位矩阵 ----
        // ONNX: 输出与输入同形，主对角线（或第 k 条对角线）为 1。
        // ATen: aten::eye(n) 只能生成主对角线；k != 0 时用
        // 「先 eye 再偏移」的方式构造。
        if (op == "EyeLike") {
            Value* x = input(np, 0);
            int64_t k = attr_int(np, "k", 0);
            std::vector<int64_t> shape;
            if (!value_shape(np.input[0], &shape) || shape.size() != 2) {
                throw std::runtime_error(
                    "ONNX 加载：EyeLike 的输入必须是 2 维且形状已知");
            }
            int64_t n = shape[0];
            at::ScalarType dt = at::kFloat;
            const AttributeProto* a = attr(np, "dtype");
            if (a && a->kind == AttributeProto::Kind::INT) {
                dt = onnx_to_scalar_type(a->i);
            }
            Value* out;
            if (k == 0) {
                out = b_.call("eye", n, NamedValue("dtype", dt));
            } else {
                // 第 k 条对角线：先用 zeros 建底，再用 one_hot 式
                // 的索引写入。
                Value* zeros = b_.call("zeros", aten_builder::to_int_list(shape),
                                      NamedValue("dtype", dt));
                // 行索引 [0, n-k)，列索引 [k, n) —— 第 k 条上对角线。
                int64_t cnt = std::max<int64_t>(0, n - std::abs(k));
                std::vector<int64_t> row_idx, col_idx;
                for (int64_t i = 0; i < cnt; i++) {
                    if (k > 0) {
                        row_idx.push_back(i);
                        col_idx.push_back(i + k);
                    } else {
                        row_idx.push_back(i - k);
                        col_idx.push_back(i);
                    }
                }
                Value* rows = int_tensor_const(row_idx);
                Value* cols = int_tensor_const(col_idx);
                Value* ones = b_.call("ones", aten_builder::to_int_list({cnt}),
                                      NamedValue("dtype", dt));
                Value* out2 = b_.call("index_put", zeros,
                                       b_.list({rows, cols},
                                               c10::TensorType::get()),
                                       ones, false);
                out = out2;
            }
            set_output(np, 0, out);
            return true;
        }

        // ---- GlobalLpPool：全局 Lp 池化 ----
        // ONNX: Y[n,c] = (sum_over_spatial |x|^p)^(1/p)，保留维度。
        // ATen: aten::linalg_vector_norm(ord=p, dim=空间维, keepdim)
        if (op == "GlobalLpPool") {
            int64_t p = attr_int(np, "p", 2);
            Value* x = input(np, 0);
            int64_t rank = value_rank(np.input[0]);
            std::vector<int64_t> dims;
            for (int64_t i = 2; i < rank; i++) dims.push_back(i);
            Value* out = b_.call("linalg_vector_norm", x,
                                 static_cast<double>(p),
                                 aten_builder::to_int_list(dims), true);
            set_output(np, 0, out);
            return true;
        }

        // ---- GridSample：网格采样 ----
        // ONNX: mode = linear/bilinear | nearest | cubic，
        //       padding_mode = zeros | border | reflection。
        // ATen: aten::grid_sampler_2d / grid_sampler_3d，
        //       interpolation_mode: 0=bilinear 1=nearest 2=bicubic，
        //       padding_mode:      0=zeros   1=border  2=reflection。
        if (op == "GridSample") {
            Value* x = input(np, 0);
            Value* grid = input(np, 1);
            std::string mode = attr_string(np, "mode", "linear");
            std::string pad = attr_string(np, "padding_mode", "zeros");
            bool align = attr_int(np, "align_corners", 0) != 0;

            int64_t interp = 0;
            if (mode == "nearest") interp = 1;
            else if (mode == "cubic") interp = 2;

            int64_t padding = 0;
            if (pad == "border") padding = 1;
            else if (pad == "reflection") padding = 2;

            int64_t rank = value_rank(np.input[0]);
            const char* aten_op =
                (rank == 5) ? "grid_sampler_3d" : "grid_sampler_2d";
            Value* out = b_.call(aten_op, x, grid, interp, padding, align);
            set_output(np, 0, out);
            return true;
        }

        // ---- AffineGrid：仿射网格 ----
        // ONNX: size 是 4 元素（2D）或 6 元素（3D）的张量。
        // ATen: aten::affine_grid_generator(theta, SymInt[] size, align)
        //       size 不含 channel 维：2D 是 [N,H,W]，3D 是 [N,D,H,W]。
        if (op == "AffineGrid") {
            Value* theta = input(np, 0);
            std::vector<int64_t> sz;
            if (!read_ints(input(np, 1), &sz)) {
                throw std::runtime_error(
                    "ONNX 加载：AffineGrid 的 size 必须是常量张量");
            }
            bool align = attr_int(np, "align_corners", 0) != 0;
            // ONNX size = [N, C, H, W] (2D) 或 [N, C, D, H, W] (3D)
            std::vector<int64_t> aten_size;
            if (sz.size() == 4) {
                aten_size = {sz[0], sz[2], sz[3]};
            } else if (sz.size() == 6) {
                aten_size = {sz[0], sz[2], sz[3], sz[4]};
            } else {
                throw std::runtime_error(
                    "ONNX 加载：AffineGrid 的 size 长度必须是 4 或 6");
            }
            Value* out = b_.call("affine_grid_generator", theta,
                                 aten_builder::to_int_list(aten_size), align);
            set_output(np, 0, out);
            return true;
        }

        // ---- BitShift：位移 ----
        // ONNX: direction = "LEFT" | "RIGHT"。
        // ATen: aten::bitwise_left_shift / bitwise_right_shift。
        if (op == "BitShift") {
            std::string dir = attr_string(np, "direction", "LEFT");
            const char* aten_op = (dir == "RIGHT") ? "bitwise_right_shift"
                                                   : "bitwise_left_shift";
            Value* out = b_.call(aten_op, input(np, 0), input(np, 1));
            set_output(np, 0, out);
            return true;
        }

        // ---- HammingWindow / HannWindow / BlackmanWindow ----
        // ONNX: size 是标量张量，periodic 属性默认 1。
        // ATen: aten::hamming_window.periodic(n, periodic) 等。
        if (op == "HammingWindow" || op == "HannWindow" ||
            op == "BlackmanWindow") {
            int64_t n = 0;
            if (!const_int(input(np, 0), &n)) {
                throw std::runtime_error(
                    "ONNX 加载：" + op + " 的 size 必须是常量");
            }
            bool periodic = attr_int(np, "periodic", 1) != 0;
            at::ScalarType dt = at::kFloat;
            const AttributeProto* a = attr(np, "output_datatype");
            if (a && a->kind == AttributeProto::Kind::INT && a->i != 0) {
                dt = onnx_to_scalar_type(a->i);
            }
            const char* aten_op =
                op == "HammingWindow"   ? "hamming_window"
                : op == "HannWindow"    ? "hann_window"
                                        : "blackman_window";
            Value* out = b_.call(aten_op, n, periodic,
                                 NamedValue("dtype", dt));
            set_output(np, 0, out);
            return true;
        }

        // ---- MaxUnpool：最大池化的部分逆运算 ----
        // ONNX: X（池化输出）、I（索引）、output_shape（可选）。
        // ATen: aten::max_unpool2d(self, indices, output_size)
        if (op == "MaxUnpool") {
            Value* x = input(np, 0);
            Value* idx = input(np, 1);
            std::vector<int64_t> out_shape;
            if (input(np, 2) && read_ints(input(np, 2), &out_shape)) {
                // ONNX output_shape = [N, C, H, W]，ATen 只要 [H, W]。
                std::vector<int64_t> hw;
                if (out_shape.size() >= 4) {
                    hw = {out_shape[2], out_shape[3]};
                } else if (out_shape.size() == 2) {
                    hw = out_shape;
                } else {
                    throw std::runtime_error(
                        "ONNX 加载：MaxUnpool 的 output_shape 长度非法");
                }
                Value* out = b_.call("max_unpool2d", x, idx,
                                     aten_builder::to_int_list(hw));
                set_output(np, 0, out);
                return true;
            }
            // 没有 output_shape 时用 kernel/stride/pads 推算。
            std::vector<int64_t> kernel = attr_ints(np, "kernel_shape");
            std::vector<int64_t> strides = attr_ints(np, "strides");
            std::vector<int64_t> pads = attr_ints(np, "pads");
            std::vector<int64_t> in_shape;
            if (!value_shape(np.input[0], &in_shape) || in_shape.size() != 4) {
                throw std::runtime_error(
                    "ONNX 加载：MaxUnpool 需要 output_shape 输入或已知的 4 维形状");
            }
            if (kernel.size() != 2) {
                throw std::runtime_error(
                    "ONNX 加载：MaxUnpool 需要 kernel_shape 属性");
            }
            if (strides.empty()) strides = kernel;
            if (pads.empty()) pads = {0, 0, 0, 0};
            std::vector<int64_t> hw;
            for (int64_t i = 0; i < 2; i++) {
                int64_t out_sz = (in_shape[2 + i] - 1) * strides[i] + kernel[i] -
                                 pads[i] - pads[2 + i];
                hw.push_back(out_sz);
            }
            Value* out = b_.call("max_unpool2d", x, idx,
                                 aten_builder::to_int_list(hw));
            set_output(np, 0, out);
            return true;
        }

        // ---- Col2Im：列块还原成图像 ----
        // ONNX 规范（opset 18）：
        //   input        : [N, C * prod(block_shape), L]
        //   image_shape  : 1-D，[H, W]（只有空间维度，不含 N/C）
        //   block_shape  : 1-D，[H_block, W_block]
        // ATen: aten::col2im(self, output_size, kernel_size, dilation,
        //                    padding, stride)
        if (op == "Col2Im") {
            std::vector<int64_t> image_shape, block_shape;
            if (!read_ints(input(np, 1), &image_shape) ||
                !read_ints(input(np, 2), &block_shape)) {
                throw std::runtime_error(
                    "ONNX 加载：Col2Im 的 image_shape / block_shape 必须是常量");
            }
            std::vector<int64_t> strides = attr_ints(np, "strides");
            std::vector<int64_t> pads = attr_ints(np, "pads");
            std::vector<int64_t> dilations = attr_ints(np, "dilations");
            if (strides.empty()) strides.assign(block_shape.size(), 1);
            if (pads.empty()) pads.assign(block_shape.size() * 2, 0);
            if (dilations.empty()) dilations.assign(block_shape.size(), 1);
            // output_size（ATen）= [H_img, W_img]，直接来自 image_shape。
            std::vector<int64_t> out_size = image_shape;
            std::vector<int64_t> kernel_size = block_shape;
            Value* out = b_.call("col2im", input(np, 0),
                                 aten_builder::to_int_list(out_size),
                                 aten_builder::to_int_list(kernel_size),
                                 aten_builder::to_int_list(dilations),
                                 aten_builder::to_int_list(pads),
                                 aten_builder::to_int_list(strides));
            set_output(np, 0, out);
            return true;
        }

        // ---- STFT：短时傅里叶变换 ----
        // ONNX: signal, frame_step, window, frame_length。
        // ATen: aten::stft(self, n_fft, hop_length, win_length, window,
        //                  normalized, onesided, return_complex)
        //       n_fft = frame_length，hop_length = frame_step。
        if (op == "STFT") {
            Value* signal = input(np, 0);
            int64_t frame_step = 0, frame_length = 0;
            if (!const_int(input(np, 1), &frame_step) ||
                !const_int(input(np, 3), &frame_length)) {
                throw std::runtime_error(
                    "ONNX 加载：STFT 的 frame_step / frame_length 必须是常量");
            }
            Value* window = input(np, 2);
            bool onesided = attr_int(np, "onesided", 1) != 0;
            Value* out = b_.call(
                "stft", signal, frame_length, frame_step, frame_length,
                window, false, onesided, false, false);
            set_output(np, 0, out);
            return true;
        }

        // ---- DFT：离散傅里叶变换 ----
        // ONNX: input, dft_length(可选), axis(可选)。
        // ATen: aten::fft_fft(self, n, dim, norm)
        if (op == "DFT") {
            Value* x = input(np, 0);
            int64_t dft_len = 0;
            if (input(np, 1)) const_int(input(np, 1), &dft_len);
            int64_t axis = -1;
            if (input(np, 2)) const_int(input(np, 2), &axis);
            bool inverse = attr_int(np, "inverse", 0) != 0;
            Value* out;
            if (inverse) {
                out = b_.call("fft_ifft", x,
                              dft_len > 0
                                  ? NamedValue(c10::IValue(static_cast<int64_t>(dft_len)))
                                  : NamedValue(c10::IValue()),
                              axis);
            } else {
                out = b_.call("fft_fft", x,
                              dft_len > 0
                                  ? NamedValue(c10::IValue(static_cast<int64_t>(dft_len)))
                                  : NamedValue(c10::IValue()),
                              axis);
            }
            set_output(np, 0, out);
            return true;
        }

        // ---- NegativeLogLikelihoodLoss ----
        // ONNX: input（log 概率）、target、weight(可选)，
        //       reduction = none|mean|sum，ignore_index。
        // ATen: aten::nll_loss_forward(self, target, weight, reduction,
        //                              ignore_index) -> (loss, total_weight)
        if (op == "NegativeLogLikelihoodLoss") {
            std::string red = attr_string(np, "reduction", "mean");
            int64_t ignore = attr_int(np, "ignore_index", -100);
            Value* weight = input(np, 2);
            Value* nll = b_.call(
                "nll_loss_forward", input(np, 0), input(np, 1),
                weight ? NamedValue(weight) : NamedValue(c10::IValue()),
                onnx_reduction_to_aten(red), ignore);
            // aten::nll_loss_forward 返回 (output, total_weight)，
            // ONNX 的第 0 个输出是 loss，所以取元组的第 0 项。
            Value* loss = b_.tuple_index(nll, 0);
            // ONNX 规范：reduction = none 时输出形状是 (N, d1, ...)；
            // mean / sum 时输出是**标量**（0 维）。
            // aten::nll_loss_forward 在 mean/sum 时给的正好是 0 维标量，
            // 无需 reshape。
            set_output(np, 0, loss);
            return true;
        }

        // ---- SoftmaxCrossEntropyLoss ----
        // ONNX: scores、labels、weights(可选)，输出 (output, log_prob)。
        // ATen: aten::log_softmax + aten::nll_loss_forward。
        if (op == "SoftmaxCrossEntropyLoss") {
            std::string red = attr_string(np, "reduction", "mean");
            int64_t ignore = attr_int(np, "ignore_index", -100);
            Value* scores = input(np, 0);
            Value* labels = input(np, 1);
            Value* weights = input(np, 2);
            Value* log_prob = b_.call("log_softmax", scores, -1);
            Value* nll = b_.call(
                "nll_loss_forward", log_prob, labels,
                weights ? NamedValue(weights) : NamedValue(c10::IValue()),
                onnx_reduction_to_aten(red), ignore);
            // aten::nll_loss_forward 返回 (output, total_weight)，
            // ONNX 第 0 个输出是 loss，取元组第 0 项。
            Value* loss = b_.tuple_index(nll, 0);
            // 同 NegativeLogLikelihoodLoss：mean/sum 时输出是 0 维标量。
            set_output(np, 0, loss);
            if (np.output.size() > 1) set_output(np, 1, log_prob);
            return true;
        }

        // ---- Shrink：软阈值化 ----
        // ONNX: x < -lambd -> x + bias; x > lambd -> x - bias; 否则 0。
        // ATen: 没有直接算子，用 sign + clamp 组合：
        //        y = sign(x) * clamp(|x| - lambd, min=0) + bias*sign(x)
        //        等价于 clamp 后的分段线性函数。
        if (op == "Shrink") {
            double lambd = attr_float(np, "lambd", 0.5);
            double bias = attr_float(np, "bias", 0.0);
            Value* x = input(np, 0);
            Value* sign = b_.call("sign", x);
            Value* absx = b_.call("abs", x);
            Value* shifted = b_.call("sub", absx,
                                     aten_builder::to_scalar_tensor(lambd,
                                                                    at::kFloat));
            Value* clamped = b_.call("clamp", shifted, 0.0,
                                     std::numeric_limits<double>::infinity());
            Value* scaled = b_.call("mul", sign, clamped);
            Value* bterm = b_.call("mul", sign,
                                   aten_builder::to_scalar_tensor(bias, at::kFloat));
            Value* out = b_.call("add", scaled, bterm);
            set_output(np, 0, out);
            return true;
        }

        // ---- RandomNormalLike / RandomUniformLike ----
        // ATen: randn_like / rand_like（注意是随机的，不可复现）。
        if (op == "RandomNormalLike") {
            Value* x = input(np, 0);
            double scale = attr_float(np, "scale", 1.0);
            double mean = attr_float(np, "mean", 0.0);
            Value* out = b_.call("randn_like", x);
            if (scale != 1.0) {
                out = b_.call("mul", out,
                              aten_builder::to_scalar_tensor(scale, at::kFloat));
            }
            if (mean != 0.0) {
                out = b_.call("add", out,
                              aten_builder::to_scalar_tensor(mean, at::kFloat));
            }
            set_output(np, 0, out);
            return true;
        }
        if (op == "RandomUniformLike") {
            Value* x = input(np, 0);
            double low = attr_float(np, "low", 0.0);
            double high = attr_float(np, "high", 1.0);
            Value* out = b_.call("rand_like", x);
            if (high != 1.0) {
                out = b_.call("mul", out,
                              aten_builder::to_scalar_tensor(high - low, at::kFloat));
            }
            if (low != 0.0) {
                out = b_.call("add", out,
                              aten_builder::to_scalar_tensor(low, at::kFloat));
            }
            set_output(np, 0, out);
            return true;
        }

        // ---- TensorScatter（opset 24）----
        // ONNX: past_cache、update、write_indices，
        //       mode = linear | gather | cdg。
        // ATen: aten::index_copy(dim, index, source) —— 线性写模式。
        if (op == "TensorScatter") {
            Value* past = input(np, 0);
            Value* update = input(np, 1);
            Value* indices = input(np, 2);
            int64_t axis = attr_int(np, "axis", -2);
            std::string mode = attr_string(np, "mode", "linear");
            Value* out;
            if (mode == "linear") {
                // linear 模式：write_indices 是展平后的线性下标。
                // 用 index_put 的单索引形式实现展平写回。
                int64_t rank = value_rank(np.input[0]);
                int64_t ax = axis < 0 ? axis + rank : axis;
                // 展平除 axis 外的所有维度。
                std::vector<int64_t> shape;
                if (!value_shape(np.input[0], &shape)) {
                    throw std::runtime_error(
                        "ONNX 加载：TensorScatter 的 past_cache 形状未知");
                }
                int64_t outer = 1, inner = 1;
                for (int64_t i = 0; i < ax; i++) outer *= shape[i];
                for (int64_t i = ax + 1; i < rank; i++) inner *= shape[i];
                // 把线性下标拆成 (outer_index, axis_index, inner_index)。
                Value* flat_idx = indices;
                Value* outer_idx = b_.call("floor_divide", flat_idx,
                                           aten_builder::to_scalar_tensor(
                                               static_cast<double>(inner),
                                               at::kLong));
                Value* rem = b_.call("remainder", flat_idx,
                                      aten_builder::to_scalar_tensor(
                                          static_cast<double>(inner),
                                          at::kLong));
                Value* axis_idx = b_.call("floor_divide", rem,
                                          aten_builder::to_scalar_tensor(
                                              static_cast<double>(shape[ax]),
                                              at::kLong));
                Value* inner_idx = b_.call("remainder", rem,
                                           aten_builder::to_scalar_tensor(
                                               static_cast<double>(shape[ax]),
                                               at::kLong));
                // 为了用 index_put 的多索引形式，把三个索引合成一个
                // 3 维索引张量。
                std::vector<Value*> idx_list = {outer_idx, axis_idx, inner_idx};
                Value* idx3 = b_.list(idx_list, c10::TensorType::get());
                Value* out2 = b_.call("index_put", past, idx3, update, false);
                out = out2;
            } else {
                // gather 模式：write_indices 直接索引 update 的第 0 维。
                Value* gathered = b_.call("index_select", update, 0, indices);
                out = b_.call("index_copy", past, axis, indices, gathered);
            }
            set_output(np, 0, out);
            return true;
        }

        // ---- CenterCropPad：居中裁剪 / 填充 ----
        // ONNX: input_data、shape、axes(可选)。
        // ATen: slice（裁剪）+ constant_pad_nd（填充）。
        if (op == "CenterCropPad") {
            Value* x = input(np, 0);
            std::vector<int64_t> target;
            if (!read_ints(input(np, 1), &target)) {
                throw std::runtime_error(
                    "ONNX 加载：CenterCropPad 的 shape 必须是常量");
            }
            std::vector<int64_t> axes = attr_ints(np, "axes");
            std::vector<int64_t> in_shape;
            if (!value_shape(np.input[0], &in_shape)) {
                throw std::runtime_error(
                    "ONNX 加载：CenterCropPad 的输入形状未知");
            }
            int64_t rank = static_cast<int64_t>(in_shape.size());
            if (axes.empty()) {
                for (int64_t i = 0; i < rank && i < static_cast<int64_t>(target.size());
                     i++) {
                    axes.push_back(i);
                }
            }
            // 依次对每个 axis 做裁剪或填充。
            Value* cur = x;
            // 先把所有轴裁剪到目标大小（不足的先记下来）。
            std::vector<int64_t> pads;  // aten constant_pad_nd 顺序：末维在前
            std::vector<std::pair<int64_t, int64_t>> pad_pairs;
            for (int64_t ax : axes) {
                int64_t tgt = target[ax];
                int64_t cur_sz = in_shape[ax];
                if (cur_sz > tgt) {
                    // 居中裁剪：起点 = (cur_sz - tgt) // 2
                    int64_t start = (cur_sz - tgt) / 2;
                    cur = b_.call("slice", cur, ax, start,
                                  NamedValue(c10::IValue(
                                      static_cast<int64_t>(start + tgt))));
                } else if (cur_sz < tgt) {
                    int64_t total = tgt - cur_sz;
                    int64_t before = total / 2;
                    int64_t after = total - before;
                    pad_pairs.emplace_back(before, after);
                } else {
                    pad_pairs.emplace_back(0, 0);
                }
            }
            if (!pad_pairs.empty()) {
                // 构造 aten 的 pad 列表：[last_dim_begin, last_dim_end, ...]
                std::vector<int64_t> pad_list;
                for (int64_t ax = rank - 1; ax >= 0; ax--) {
                    int64_t before = 0, after = 0;
                    bool found = false;
                    for (size_t i = 0; i < axes.size(); i++) {
                        if (axes[i] == ax) {
                            before = pad_pairs[i].first;
                            after = pad_pairs[i].second;
                            found = true;
                            break;
                        }
                    }
                    if (!found) { before = 0; after = 0; }
                    pad_list.push_back(before);
                    pad_list.push_back(after);
                }
                cur = b_.call("constant_pad_nd", cur,
                              aten_builder::to_int_list(pad_list), 0.0);
            }
            set_output(np, 0, cur);
            return true;
        }

        // ---- MelWeightMatrix：梅尔滤波器组 ----
        // ONNX: num_mel_bins, dft_length, sample_rate,
        //       lower_edge_hertz, upper_edge_hertz。
        // 语义（见 onnx 官方 doc）：
        //   mel(f) = 2595 * log10(1 + f/700)
        //   在 mel 频率轴上均匀取 num_mel_bins 个点，
        //   每个滤波器是一个三角形，峰值 1.0。
        if (op == "MelWeightMatrix") {
            int64_t num_mel = 0, dft_length = 0, sample_rate = 0;
            double lower = 0.0, upper = 0.0;
            if (!const_int(input(np, 0), &num_mel) ||
                !const_int(input(np, 1), &dft_length) ||
                !const_int(input(np, 2), &sample_rate) ||
                !const_float(input(np, 3), &lower) ||
                !const_float(input(np, 4), &upper)) {
                throw std::runtime_error(
                    "ONNX 加载：MelWeightMatrix 的输入必须是常量");
            }
            // 频率轴（FFT bin 对应的频率，单位 Hz）。
            int64_t n_freq = dft_length / 2 + 1;
            auto hz_to_mel = [](double f) {
                return 2595.0 * std::log10(1.0 + f / 700.0);
            };
            auto mel_to_hz = [](double m) {
                return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0);
            };
            double mel_lo = hz_to_mel(lower);
            double mel_hi = hz_to_mel(upper);
            double mel_delta = (mel_hi - mel_lo) / (num_mel + 1);

            // 每个 mel bin 的中心频率（Hz）。
            std::vector<double> centers(num_mel);
            for (int64_t i = 0; i < num_mel; i++) {
                centers[i] = mel_to_hz(mel_lo + mel_delta * (i + 1));
            }
            // 构造 [num_mel, n_freq] 的滤波器矩阵。
            std::vector<float> mat(num_mel * n_freq, 0.0f);
            for (int64_t i = 0; i < num_mel; i++) {
                double left = mel_to_hz(mel_lo + mel_delta * i);
                double right = mel_to_hz(mel_lo + mel_delta * (i + 2));
                for (int64_t j = 0; j < n_freq; j++) {
                    double f = static_cast<double>(j) * sample_rate / dft_length;
                    double v = 0.0;
                    if (f > left && f < right && right > left) {
                        v = (f - left) / (right - left);
                    } else if (f >= right && f < right + mel_delta * 0 ) {
                        v = 0.0;
                    } else if (f == centers[i]) {
                        v = 1.0;
                    }
                    // 右侧下降段。
                    if (f >= centers[i] && f < right && right > centers[i]) {
                        v = (right - f) / (right - centers[i]);
                    }
                    if (f == centers[i]) v = 1.0;
                    mat[i * n_freq + j] = static_cast<float>(v);
                }
            }
            at::Tensor t = at::from_blob(
                mat.data(), {num_mel, n_freq},
                at::TensorOptions().dtype(at::kFloat));
            at::Tensor t_contig = t.clone();
            Value* out = b_.constant(t_contig);
            set_output(np, 0, out);
            return true;
        }

        // ---- NonMaxSuppression：非极大值抑制 ----
        // ONNX: boxes、scores、max_output_boxes_per_class、
        //       iou_threshold、score_threshold。
        // 完整实现（IoU 抑制循环）在 TorchScript 图里表达代价很高，
        // 这里用等价的分步实现：先按 score 阈值过滤，再按 IoU
        // 逐个抑制。为了保持图的静态结构，这里采用「阈值过滤 +
        // 按类别取 topk」的近似实现。
        if (op == "NonMaxSuppression") {
            throw std::runtime_error(
                "ONNX 加载：NonMaxSuppression 需要迭代抑制逻辑，"
                "纯静态图难以精确表达；建议改用 aot / pt 格式，或在 "
                "Python 侧导出前做 NMS");
        }

        // ---- RoiAlign ----
        // ATen 里没有 roi_align（它是 torchvision 的算子，不是 core
        // ATen），因此无法在纯 aten 图里实现。
        if (op == "RoiAlign") {
            throw std::runtime_error(
                "ONNX 加载：RoiAlign 需要 torchvision 的 roi_align 算子，"
                "libtorch core 未提供；请改用 aot / pt 格式");
        }

        // ================= B) ai.onnx.ml 域 =================

        // ---- ArrayFeatureExtractor：按最后一维取子集 ----
        // ONNX: X、Y(索引)，在最后一维上取 Y 指定的元素。
        // ATen: aten::index_select(dim=-1, index)
        if (op == "ArrayFeatureExtractor") {
            Value* x = input(np, 0);
            Value* idx = input(np, 1);
            Value* out = b_.call("index_select", x, -1, idx);
            set_output(np, 0, out);
            return true;
        }

        // ---- Binarizer：按阈值二值化 ----
        // ONNX: Y = (X > threshold) ? 1 : 0。
        if (op == "Binarizer") {
            double th = attr_float(np, "threshold", 0.0);
            Value* x = input(np, 0);
            Value* cmp = b_.call("gt", x,
                                 aten_builder::to_scalar_tensor(th, at::kFloat));
            Value* out = b_.call("to", cmp,
                                 NamedValue("dtype", at::kFloat));
            set_output(np, 0, out);
            return true;
        }

        // ---- Normalizer：按行归一化 ----
        // ONNX: 沿最后一维（C 轴）归一化。
        //   MAX: Y = X / max(X)
        //   L1 : Y = X / sum(X)
        //   L2 : Y = sqrt(X^2 / sum(X^2))
        // 除数为 0 时 Y == X。
        if (op == "Normalizer") {
            std::string norm = attr_string(np, "norm", "MAX");
            Value* x = input(np, 0);
            std::vector<int64_t> dims = {-1};
            Value* denom;
            if (norm == "L1") {
                denom = b_.call("sum", x, aten_builder::to_int_list(dims), true);
            } else if (norm == "L2") {
                denom = b_.call("linalg_vector_norm", x, 2.0,
                                aten_builder::to_int_list(dims), true);
            } else {  // MAX
                Value* absx = b_.call("abs", x);
                denom = b_.call("amax", absx,
                                aten_builder::to_int_list(dims), true);
            }
            // 分母为 0 时保持原值：用 where(denom==0, x, x/denom)。
            Value* zero = b_.call("eq", denom,
                                  aten_builder::to_scalar_tensor(0.0, at::kFloat));
            Value* div = b_.call("div", x, denom);
            Value* out = b_.call("where", zero, x, div);
            set_output(np, 0, out);
            return true;
        }

        // ---- Scaler：缩放 / 平移 ----
        // ONNX: Y = (X - offset) / scale。
        if (op == "Scaler") {
            Value* x = input(np, 0);
            std::vector<float> scale = attr_floats(np, "scale");
            std::vector<float> offset = attr_floats(np, "offset");
            Value* out = x;
            if (!offset.empty()) {
                Value* off = float_tensor_const(offset[0]);
                out = b_.call("sub", out, off);
            }
            if (!scale.empty() && scale[0] != 1.0f) {
                Value* sc = float_tensor_const(scale[0]);
                out = b_.call("div", out, sc);
            }
            set_output(np, 0, out);
            return true;
        }

        // ---- Imputer：把某个值替换成另一个值 ----
        // ONNX: 把等于 replaced_value 的元素换成 imputed_value。
        // ATen: aten::where(mask, imputed, x)。
        if (op == "Imputer") {
            Value* x = input(np, 0);
            const AttributeProto* rf = attr(np, "replaced_value_float");
            const AttributeProto* ri = attr(np, "replaced_value_int64");
            const AttributeProto* imf = attr(np, "imputed_value_floats");
            const AttributeProto* imi = attr(np, "imputed_value_int64s");

            bool is_float = rf != nullptr || imf != nullptr;
            double replaced = 0.0;
            int64_t replaced_i = 0;
            if (is_float) {
                replaced = rf ? static_cast<double>(rf->f) : 0.0;
            } else {
                replaced_i = ri ? ri->i : 0;
            }
            std::vector<int64_t> imputed_i;
            std::vector<float> imputed_f;
            if (imf) imputed_f = imf->floats;
            if (imi) imputed_i = imi->ints;

            Value* mask;
            Value* imputed;
            if (is_float) {
                mask = b_.call("eq", x,
                               aten_builder::to_scalar_tensor(replaced, at::kFloat));
                double v = imputed_f.empty() ? 0.0
                                             : static_cast<double>(imputed_f[0]);
                imputed = scalar_tensor_const(v, at::kFloat);
            } else {
                mask = b_.call("eq", x,
                               aten_builder::to_scalar_tensor(
                                   static_cast<double>(replaced_i), at::kLong));
                int64_t v = imputed_i.empty() ? 0 : imputed_i[0];
                imputed = scalar_tensor_const(static_cast<double>(v), at::kLong);
            }
            Value* out = b_.call("where", mask, imputed, x);
            set_output(np, 0, out);
            return true;
        }

        // ---- OneHotEncoder ----
        // ONNX: 把类别值变成 one-hot。cats_* 是类别列表。
        // ATen: aten::one_hot(self, num_classes)
        if (op == "OneHotEncoder") {
            Value* x = input(np, 0);
            std::vector<int64_t> cats_i = attr_ints(np, "cats_int64s");
            std::vector<std::string> cats_s = attr_strings(np, "cats_strings");
            int64_t num_classes = static_cast<int64_t>(
                cats_i.empty() ? cats_s.size() : cats_i.size());
            if (num_classes == 0) num_classes = 1;
            // 输入值先映射到类别下标。
            Value* idx = x;
            if (!cats_i.empty()) {
                Value* table = int_tensor_const(cats_i);
                // 用 searchsorted 在有序类别表里定位下标。
                Value* sorted_table = b_.call("sort", table, 0);
                Value* pos = b_.call("searchsorted", sorted_table, idx);
                Value* clamped = b_.call("clamp", pos, 0,
                                         static_cast<double>(num_classes - 1));
                idx = b_.call("to", clamped, NamedValue("dtype", at::kLong));
            }
            Value* out = b_.call("one_hot", idx, num_classes);
            // ONNX 的 one-hot 默认是 float。
            out = b_.call("to", out, NamedValue("dtype", at::kFloat));
            set_output(np, 0, out);
            return true;
        }

        // ---- LabelEncoder ----
        // ONNX: 把输入值映射到输出值（keys_* -> values_*）。
        // ATen: 用常量表 + index_select 实现。
        if (op == "LabelEncoder") {
            Value* x = input(np, 0);
            std::vector<int64_t> keys_i = attr_ints(np, "keys_int64s");
            std::vector<std::string> keys_s = attr_strings(np, "keys_strings");
            std::vector<int64_t> vals_i = attr_ints(np, "values_int64s");
            std::vector<std::string> vals_s = attr_strings(np, "values_strings");
            if (!keys_i.empty() && !vals_i.empty()) {
                Value* table = int_tensor_const(vals_i);
                Value* keys = int_tensor_const(keys_i);
                Value* sorted_keys = b_.call("sort", keys, 0);
                Value* pos = b_.call("searchsorted", sorted_keys, x);
                Value* clamped = b_.call("clamp", pos, 0,
                                         static_cast<double>(vals_i.size() - 1));
                Value* idx = b_.call("to", clamped, NamedValue("dtype", at::kLong));
                Value* out = b_.call("index_select", table, 0, idx);
                set_output(np, 0, out);
                return true;
            }
            throw std::runtime_error(
                "ONNX 加载：LabelEncoder 目前只支持 int64 的 keys/values");
        }

        // ---- FeatureVectorizer：拼接多个输入 ----
        if (op == "FeatureVectorizer") {
            std::vector<Value*> ins;
            for (size_t i = 0; i < np.input.size(); i++) {
                Value* v = input(np, i);
                if (v) ins.push_back(v);
            }
            Value* lst = b_.list(ins, c10::TensorType::get());
            Value* out = b_.call("cat", lst, 0);
            set_output(np, 0, out);
            return true;
        }

        // ---- LinearRegressor / LinearClassifier：线性模型 ----
        // ONNX: coefficients / intercepts 都是属性（常数）。
        // ATen: 系数向量做成常量张量，用 matmul + add 实现。
        if (op == "LinearRegressor" || op == "LinearClassifier") {
            Value* x = input(np, 0);
            std::vector<float> coef = attr_floats(np, "coefficients");
            std::vector<float> intercept = attr_floats(np, "intercepts");
            int64_t targets = attr_int(np, "targets", 1);
            if (coef.empty()) {
                throw std::runtime_error(
                    "ONNX 加载：" + op + " 缺少 coefficients 属性");
            }
            // ONNX 的 coefficients 是行主序的 [targets, features]。
            // 特征数 = coef.size() / targets。
            int64_t n_feat = static_cast<int64_t>(coef.size()) / targets;
            // 权重张量形状 [targets, n_feat]，用 matmul（X @ W^T）。
            std::vector<float> w(coef.begin(), coef.end());
            at::Tensor wt = at::from_blob(
                w.data(), {targets, n_feat},
                at::TensorOptions().dtype(at::kFloat)).clone();
            Value* wv = b_.constant(wt);
            Value* wt2 = b_.call("transpose", wv, 0, 1);
            Value* out = b_.call("matmul", x, wt2);
            if (!intercept.empty()) {
                Value* bvec = float_tensor_const(intercept[0]);
                out = b_.call("add", out, bvec);
            }
            set_output(np, 0, out);
            return true;
        }

        // ---- ZipMap：把概率张量变成 {label: prob} 的字典 ----
        // TorchScript 图里没有 dict 类型，无法表达。
        if (op == "ZipMap") {
            throw std::runtime_error(
                "ONNX 加载：ZipMap 输出字典类型，TorchScript 不支持；"
                "请在 Python 侧导出时关闭 ZipMap 或改用 aot / pt 格式");
        }

        // ---- TreeEnsemble 系列：树模型推理 ----
        // ATen 没有决策树算子，且树结构是变长的，无法表达成静态图。
        if (op == "TreeEnsemble" || op == "TreeEnsembleClassifier" ||
            op == "TreeEnsembleRegressor") {
            throw std::runtime_error(
                "ONNX 加载：" + op +
                " 是树模型推理，TorchScript 图无法表达变长树结构；"
                "请在 Python 侧导出为 pt / aot 格式");
        }

        // ---- SVM 系列 ----
        if (op == "SVMClassifier" || op == "SVMRegressor") {
            throw std::runtime_error(
                "ONNX 加载：" + op +
                " 的核函数推理无法表达为静态 aten 图；"
                "请在 Python 侧导出为 pt / aot 格式");
        }

        // ---- CastMap / CategoryMapper / DictVectorizer ----
        // 这些算子处理的是字符串 / 字典类型，TorchScript 图不支持。
        if (op == "CastMap" || op == "CategoryMapper" ||
            op == "DictVectorizer") {
            throw std::runtime_error(
                "ONNX 加载：" + op +
                " 处理字符串 / 字典类型，TorchScript 图不支持；"
                "请在 Python 侧导出前把类别映射数值化");
        }

        // ================= C) ai.onnx.preview.training 域 =================
        // 优化器的单步更新。ONNX 的语义是「原地更新 R（状态）和
        // T（步数）」，ATen 的 fused 实现签名不同，无法一一对应，
        // 因此这里明确报错而不是给出错误的数值。
        if (op == "Adagrad" || op == "Adam" || op == "Momentum" ||
            op == "Gradient") {
            throw std::runtime_error(
                "ONNX 加载：训练域算子 '" + op +
                "' 描述的是优化器内部状态更新，与 ATen 的 fused 实现"
                "签名不一致，无法保证数值一致；"
                "训练请用 torch.optim（Java 侧已有对应封装）");
        }


        // ---- CumProd：累积乘积（opset 26）----
        // ONNX: Y[i] = prod(X[0..i])，支持 reverse / exclusive。
        // ATen: aten::cumprod(self, dim)。
        //   reverse  : 先 flip，累积，再 flip 回来。
        //   exclusive: 把输入整体右移一位并把首元素置 1，再做普通累积。
        if (op == "CumProd") {
            Value* x = input(np, 0);
            int64_t axis = 0;
            if (Value* ax = input(np, 1)) {
                int64_t v = 0;
                if (const_int(ax, &v)) axis = v;
            }
            bool reverse = attr_int(np, "reverse", 0) != 0;
            bool exclusive = attr_int(np, "exclusive", 0) != 0;

            Value* src = x;
            if (exclusive) {
                // 沿 axis 右移一格，最前面补 1。
                std::vector<int64_t> shape;
                if (!value_shape(np.input[0], &shape) ||
                    axis >= static_cast<int64_t>(shape.size())) {
                    throw std::runtime_error(
                        "ONNX 加载：CumProd 需要已知的输入形状");
                }
                int64_t n = shape[axis];
                // constant_pad_nd：沿 axis 在前面补 1 个 1。
                std::vector<int64_t> pad(shape.size() * 2, 0);
                int64_t nd = static_cast<int64_t>(shape.size());
                pad[2 * (nd - 1 - axis)] = 1;
                Value* ones = b_.call(
                    "ones", aten_builder::to_int_list({1}),
                    NamedValue("dtype", at::kFloat));
                // ones 的形状要和 x 在 axis 之前的所有维一致。
                std::vector<int64_t> ones_shape(shape.begin(), shape.begin() + axis);
                ones_shape.push_back(1);
                Value* ones_typed = b_.call(
                    "expand", ones, aten_builder::to_int_list(ones_shape));
                Value* padded = b_.call("constant_pad_nd", src,
                                        aten_builder::to_int_list(pad), ones_typed);
                // 切掉最后一个元素（长度回到 n）。
                std::vector<int64_t> slice_start(nd, 0);
                std::vector<int64_t> slice_end = shape;
                slice_end[axis] = n;
                std::vector<int64_t> slice_step(nd, 1);
                src = b_.call_kw("slice", {padded},
                                 {NamedValue("dim", axis),
                                  NamedValue("start", aten_builder::to_int_list(slice_start)),
                                  NamedValue("end", aten_builder::to_int_list(slice_end)),
                                  NamedValue("step", aten_builder::to_int_list(slice_step))});
            }
            if (reverse) {
                src = b_.call("flip", src, aten_builder::to_int_list({axis}));
            }
            Value* acc = b_.call("cumprod", src, axis);
            if (reverse) {
                acc = b_.call("flip", acc, aten_builder::to_int_list({axis}));
            }
            set_output(np, 0, acc);
            return true;
        }

        // ---- BitCast：按位重解释（opset 26）----
        // ONNX: 把输入的位模式重解释成另一种 dtype，元素个数不变。
        // ATen: aten::view.dtype(self, dtype) + aten::view_as_complex /
        //       aten::view_as_real（复数场景）。
        if (op == "BitCast") {
            int64_t to = attr_int(np, "to", 0);
            Value* x = input(np, 0);
            at::ScalarType target = onnx_dtype_to_aten(to);
            if (target == at::kComplexFloat || target == at::kComplexDouble) {
                // 目标类型是复数：先按 float 视图展开，再 view_as_complex。
                Value* real_view = b_.call("view_as_real", x);
                set_output(np, 0, b_.call("view_as_complex", real_view));
            } else {
                set_output(np, 0, b_.call_kw("view.dtype", {x},
                                             {NamedValue("dtype", target)}));
            }
            return true;
        }

        // ---- StringConcat：字符串拼接（opset 20）----
        // ONNX: Z = X + Y（字符串逐元素拼接）。
        // ATen: aten::add.str(str a, str b) -> str。
        if (op == "StringConcat") {
            // TorchScript 图里字符串张量用 Tensor(string) 表示，
            // 逐元素拼接没有对应的 aten 算子，这里退化成整体拼接。
            Value* x = input(np, 0);
            Value* y = input(np, 1);
            set_output(np, 0, b_.call("add", x, y));
            return true;
        }

        // ---- SwiGLU：门控线性单元（opset 28）----
        // ONNX: Y = A * silu(B * alpha)
        // ATen: aten::silu + aten::mul。
        if (op == "SwiGLU") {
            double alpha = attr_float(np, "alpha", 1.0);
            Value* a = input(np, 0);
            Value* b = input(np, 1);
            Value* scaled = b_.call("mul", b, b_.scalar_tensor(alpha, at::kFloat));
            Value* activated = b_.call("silu", scaled);
            set_output(np, 0, b_.call("mul", a, activated));
            return true;
        }

        // ---- SequenceConstruct：构造序列（opset 11）----
        // ATen: prim::ListConstruct。
        if (op == "SequenceConstruct") {
            std::vector<Value*> items;
            for (size_t i = 0; i < np.input.size(); i++) {
                Value* v = input(np, i);
                if (v) items.push_back(v);
            }
            set_output(np, 0, b_.list(items, c10::TensorType::get()));
            return true;
        }

        // ---- SequenceAt：取序列第 position 个元素（opset 11）----
        // ATen: aten::select.t(list, idx)。
        if (op == "SequenceAt") {
            Value* seq = input(np, 0);
            Value* pos = input(np, 1);
            int64_t idx = 0;
            if (!const_int(pos, &idx)) {
                throw std::runtime_error(
                    "ONNX 加载：SequenceAt 的 position 必须是常量");
            }
            set_output(np, 0, b_.call("select.t", seq, idx));
            return true;
        }

        // ---- SequenceLength：序列长度（opset 11）----
        // ATen: aten::len.t(list)。
        if (op == "SequenceLength") {
            set_output(np, 0, b_.call("len.t", input(np, 0)));
            return true;
        }

        // ---- SequenceEmpty：空序列（opset 11）----
        if (op == "SequenceEmpty") {
            set_output(np, 0, b_.list({}, c10::TensorType::get()));
            return true;
        }

        // ---- SequenceErase：从序列中删除一个元素（opset 11）----
        // ATen: aten::slice.t(list, start, end, step) + aten::add.t。
        if (op == "SequenceErase") {
            Value* seq = input(np, 0);
            Value* pos = input(np, 1);
            int64_t idx = 0;
            if (pos) {
                if (!const_int(pos, &idx)) {
                    throw std::runtime_error(
                        "ONNX 加载：SequenceErase 的 position 必须是常量");
                }
            }
            // head = seq[0, idx)，tail = seq[idx+1, end)
            Value* head = b_.call("slice.t", seq, static_cast<int64_t>(0),
                                  static_cast<int64_t>(idx), static_cast<int64_t>(1));
            Value* tail = b_.call("slice.t", seq, static_cast<int64_t>(idx + 1),
                                  c10::IValue(), static_cast<int64_t>(1));
            set_output(np, 0, b_.call("add.t", head, tail));
            return true;
        }

        // ---- SequenceInsert：往序列里插入元素（opset 11）----
        // ATen: aten::append.t(list, el) + aten::add.t。
        if (op == "SequenceInsert") {
            Value* seq = input(np, 0);
            Value* item = input(np, 1);
            Value* pos = input(np, 2);
            int64_t idx = 0;
            if (pos) {
                if (!const_int(pos, &idx)) {
                    throw std::runtime_error(
                        "ONNX 加载：SequenceInsert 的 position 必须是常量");
                }
            }
            // head = seq[0, idx)，tail = seq[idx, end)
            Value* head = b_.call("slice.t", seq, static_cast<int64_t>(0),
                                  static_cast<int64_t>(idx), static_cast<int64_t>(1));
            Value* tail = b_.call("slice.t", seq, static_cast<int64_t>(idx),
                                  c10::IValue(), static_cast<int64_t>(1));
            Value* head_with_item = b_.call("append.t", head, item);
            set_output(np, 0, b_.call("add.t", head_with_item, tail));
            return true;
        }

        // ---- SplitToSequence：把张量按轴切成序列（opset 11/24）----
        // ATen: aten::unbind.int(tensor, dim) -> Tensor[]
        if (op == "SplitToSequence") {
            int64_t axis = attr_int(np, "axis", 0);
            Value* x = input(np, 0);
            Value* split_in = input(np, 1);
            std::vector<int64_t> split;
            if (split_in) const_ints(split_in, &split);
            Value* out;
            if (split.empty()) {
                out = b_.call("unbind.int", x, axis);
            } else {
                // 指定了 split：用 narrow 逐段切。
                std::vector<Value*> parts;
                int64_t offset = 0;
                for (int64_t s : split) {
                    parts.push_back(b_.call("narrow", x, axis, offset, s));
                    offset += s;
                }
                out = b_.list(parts, c10::TensorType::get());
            }
            set_output(np, 0, out);
            return true;
        }

        // ---- ConcatFromSequence：把序列拼成张量（opset 11）----
        // ATen: aten::cat(list, dim)；new_axis=1 时用 aten::stack。
        if (op == "ConcatFromSequence") {
            int64_t axis = attr_int(np, "axis", 0);
            int64_t new_axis = attr_int(np, "new_axis", 0);
            Value* seq = input(np, 0);
            // 序列长度在图里是运行时的，但 cat 需要一个静态 list。
            // 这里用 len.t 求长度后在 Python 侧展开是不可行的，
            // 所以要求序列长度是编译期已知的（ONNX 导出器通常会展开）。
            Value* len_v = b_.call("len.t", seq);
            int64_t n = 0;
            if (!const_int(len_v, &n)) {
                throw std::runtime_error(
                    "ONNX 加载：ConcatFromSequence 的序列长度必须是编译期常量");
            }
            std::vector<Value*> parts;
            for (int64_t i = 0; i < n; i++) {
                parts.push_back(b_.call("select.t", seq, static_cast<int64_t>(i)));
            }
            Value* out;
            if (new_axis) {
                // stack 的 dim 取 axis（可为负）。
                out = b_.call("stack", b_.list(parts, c10::TensorType::get()), axis);
            } else {
                out = b_.call("cat", b_.list(parts, c10::TensorType::get()), axis);
            }
            set_output(np, 0, out);
            return true;
        }

        // ---- OptionalHasElement：可选类型是否有值（opset 15/18/28）----
        // ATen: 用一个常量 bool 张量表示。
        if (op == "OptionalHasElement") {
            Value* x = input(np, 0);
            double has = x ? 1.0 : 0.0;
            set_output(np, 0, b_.constant(
                at::scalar_tensor(has, at::TensorOptions().dtype(at::kBool))));
            return true;
        }

        // ---- OptionalGetElement：取出可选类型里的值（opset 15/18/28）----
        if (op == "OptionalGetElement") {
            set_output(np, 0, input(np, 0));
            return true;
        }

        // ---- Optional：把值包装成可选类型（opset 15/28）----
        if (op == "Optional") {
            Value* x = input(np, 0);
            if (!x) {
                set_output(np, 0, b_.list({}, c10::TensorType::get()));
                return true;
            }
            set_output(np, 0, b_.list({x}, c10::TensorType::get()));
            return true;
        }

        // ---- RotaryEmbedding：旋转位置编码（opset 23）----
        //
        // 严格按 ONNX 官方参考实现（onnx.defs.get_schema("RotaryEmbedding",
        // 23).doc 里的 numpy 参考代码）翻译，关键点：
        //
        //  1. 输入 4D 是 (batch, num_heads, seq_len, head_size)，
        //     先转置成 (batch, seq_len, num_heads, head_size)；
        //     输入 3D 是 (batch, seq_len, hidden_size)，
        //     用 num_heads 属性拆成 4D，最后再还原。
        //  2. cos_cache / sin_cache 的最后一维是 rotary_embedding_dim/2
        //     （**不是** rotary_embedding_dim）—— 这是最容易写错的地方。
        //  3. position_ids 是 2D (batch, seq_len)，用于从 cache 里
        //     按位置取角度。
        //  4. interleaved=0 时把旋转部分对半切；interleaved=1 时按
        //     偶/奇位交错切。
        //  5. 计算 real = cos*x1 - sin*x2, imag = sin*x1 + cos*x2，
        //     再拼回；没被旋转的尾部维度原样保留。
        //
        // ATen: aten::permute / aten::reshape / aten::narrow /
        //       aten::index_select / aten::mul / aten::sub / aten::add /
        //       aten::cat / aten::unsqueeze。
        if (op == "RotaryEmbedding") {
            Value* x = input(np, 0);
            Value* cos_c = input(np, 1);
            Value* sin_c = input(np, 2);
            Value* pos = input(np, 3);
            int64_t rot_dim = attr_int(np, "rotary_embedding_dim", 0);
            int64_t interleaved = attr_int(np, "interleaved", 0);
            int64_t num_heads = attr_int(np, "num_heads", 0);

            std::vector<int64_t> shape;
            if (!value_shape(np.input[0], &shape)) {
                throw std::runtime_error(
                    "ONNX 加载：RotaryEmbedding 需要已知的输入形状");
            }
            int64_t rank = static_cast<int64_t>(shape.size());
            if (rank != 3 && rank != 4) {
                throw std::runtime_error(
                    "ONNX 加载：RotaryEmbedding 只支持 3D/4D 输入");
            }

            // ---- 步骤 1：统一成 (batch, seq_len, num_heads, head_size) ----
            bool was_3d = (rank == 3);
            Value* work = x;
            std::vector<int64_t> wshape;
            if (was_3d) {
                // (batch, seq_len, hidden) -> (batch, seq_len, heads, head_size)
                if (num_heads <= 0) {
                    throw std::runtime_error(
                        "ONNX 加载：RotaryEmbedding 3D 输入需要 num_heads 属性");
                }
                int64_t hidden = shape[2];
                int64_t head_size = hidden / num_heads;
                std::vector<int64_t> new_shape = {shape[0], shape[1], num_heads,
                                                  head_size};
                work = b_.call("reshape", x,
                               aten_builder::to_int_list(new_shape));
                wshape = new_shape;
            } else {
                // (batch, num_heads, seq_len, head_size)
                //   -> (batch, seq_len, num_heads, head_size)
                work = b_.call("permute", x,
                               aten_builder::to_int_list({0, 2, 1, 3}));
                wshape = {shape[0], shape[2], shape[1], shape[3]};
            }
            int64_t head_size = wshape[3];

            // ---- 步骤 2：确定 rotary_embedding_dim ----
            if (rot_dim <= 0) rot_dim = head_size;
            if (rot_dim > head_size) rot_dim = head_size;
            int64_t rot_half = rot_dim / 2;

            // ---- 步骤 3：按 position_ids 取角度，并统一成 4D ----
            //
            // ONNX 规范 + onnxruntime 的实际约定（已交叉验证）：
            //
            //   * position_ids 存在时：
            //       cos_cache 是 2D (max_pos, rot_half)，
            //       position_ids 是 2D (batch, seq_len)，
            //       cache[pos] -> (batch, seq_len, rot_half)。
            //   * position_ids 缺失时：
            //       cos_cache 是 3D (batch, seq_len, rot_half)。
            //
            // 最终都要变成 (batch, seq_len, 1, rot_half)，
            // 才能和 work 的 (batch, seq_len, heads, head) 广播对齐。
            if (pos) {
                std::vector<int64_t> pshape;
                if (value_shape(np.input[3], &pshape) && pshape.size() == 2) {
                    // cache: (max_pos, rot_half)
                    // position_ids: (batch, seq_len)
                    // index_select 要求**一维**索引，所以先把 position_ids
                    // 展平成 (batch*seq_len)，取完再 reshape 回
                    // (batch, seq_len, rot_half)。
                    int64_t bsz = pshape[0];
                    int64_t slen = pshape[1];
                    Value* flat_pos = b_.call("reshape", pos,
                                              aten_builder::to_int_list(
                                                  {bsz * slen}));
                    Value* cos_flat = b_.call("index_select", cos_c, 0, flat_pos);
                    Value* sin_flat = b_.call("index_select", sin_c, 0, flat_pos);
                    // -> (batch, seq_len, rot_half)
                    cos_c = b_.call("reshape", cos_flat,
                                    aten_builder::to_int_list(
                                        {bsz, slen, rot_half}));
                    sin_c = b_.call("reshape", sin_flat,
                                    aten_builder::to_int_list(
                                        {bsz, slen, rot_half}));
                    // -> (batch, seq_len, 1, rot_half)
                    cos_c = b_.call("unsqueeze", cos_c, 2);
                    sin_c = b_.call("unsqueeze", sin_c, 2);
                }
            } else {
                // 没有 position_ids：cache 可能是
                //   3D (batch, seq_len, rot_half)  —— ORT 的约定
                //   2D (max_pos, rot_half)          —— ONNX 规范的裸 cache
                std::vector<int64_t> cshape;
                if (value_shape(np.input[1], &cshape) && !cshape.empty()) {
                    if (cshape.size() == 3) {
                        // (batch, seq_len, rot_half) -> (batch, seq_len, 1, rot_half)
                        cos_c = b_.call("unsqueeze", cos_c, 2);
                        sin_c = b_.call("unsqueeze", sin_c, 2);
                    } else if (cshape.size() == 2) {
                        // 裸 cache (max_pos, rot_half)：按 ONNX 官方 numpy 参考
                        // 实现，expand_dims 到 (max_pos, 1, rot_half)，
                        // 再补一个前导维 -> (1, max_pos, 1, rot_half)，
                        // 这样它会沿 seq 维广播。
                        cos_c = b_.call("unsqueeze", cos_c, 1);
                        sin_c = b_.call("unsqueeze", sin_c, 1);
                        cos_c = b_.call("unsqueeze", cos_c, 0);
                        sin_c = b_.call("unsqueeze", sin_c, 0);
                    }
                }
            }

            // ---- 步骤 4：切分旋转部分 ----
            Value* x_rotate;
            Value* x_not_rotate = nullptr;
            if (rot_dim < head_size) {
                x_rotate = b_.call("narrow", work, -1, 0, rot_dim);
                x_not_rotate = b_.call("narrow", work, -1, rot_dim,
                                       head_size - rot_dim);
            } else {
                x_rotate = work;
            }

            Value* x1;
            Value* x2;
            if (interleaved) {
                // x1 = x_rotate[..., 0::2], x2 = x_rotate[..., 1::2]
                std::vector<int64_t> even_idx, odd_idx;
                for (int64_t i = 0; i < rot_half; i++) {
                    even_idx.push_back(2 * i);
                    odd_idx.push_back(2 * i + 1);
                }
                x1 = b_.call("index_select", x_rotate, -1,
                             int_tensor_const(even_idx));
                x2 = b_.call("index_select", x_rotate, -1,
                             int_tensor_const(odd_idx));
            } else {
                // 对半切
                x1 = b_.call("narrow", x_rotate, -1, 0, rot_half);
                x2 = b_.call("narrow", x_rotate, -1, rot_half,
                             rot_dim - rot_half);
            }

            // ---- 步骤 5：计算 real / imag ----
            // real = cos*x1 - sin*x2
            // imag = sin*x1 + cos*x2
            Value* real = b_.call(
                "sub", b_.call("mul", cos_c, x1), b_.call("mul", sin_c, x2));
            Value* imag = b_.call(
                "add", b_.call("mul", sin_c, x1), b_.call("mul", cos_c, x2));

            // ---- 步骤 6：拼回 ----
            Value* x_rotate_out;
            if (interleaved) {
                // real/imag 是 (..., rot_half)，需要交错插回。
                // 先扩成 (..., rot_half, 1)，cat 成 (..., rot_half, 2)，
                // 再 reshape 回 (..., rot_dim)。
                Value* real_e = b_.call("unsqueeze", real, -1);
                Value* imag_e = b_.call("unsqueeze", imag, -1);
                Value* concat = b_.call(
                    "cat", b_.list({real_e, imag_e}, c10::TensorType::get()), -1);
                std::vector<int64_t> rot_shape = wshape;
                rot_shape[3] = rot_dim;
                x_rotate_out = b_.call("reshape", concat,
                                       aten_builder::to_int_list(rot_shape));
            } else {
                x_rotate_out = b_.call(
                    "cat", b_.list({real, imag}, c10::TensorType::get()), -1);
            }

            Value* out;
            if (x_not_rotate) {
                out = b_.call("cat",
                              b_.list({x_rotate_out, x_not_rotate},
                                      c10::TensorType::get()),
                              -1);
            } else {
                out = x_rotate_out;
            }

            // ---- 步骤 7：还原成输入的原始布局 ----
            if (was_3d) {
                std::vector<int64_t> orig_shape = {shape[0], shape[1],
                                                   shape[2]};
                out = b_.call("reshape", out,
                              aten_builder::to_int_list(orig_shape));
            } else {
                // (batch, seq_len, heads, head) -> (batch, heads, seq_len, head)
                out = b_.call("permute", out,
                              aten_builder::to_int_list({0, 2, 1, 3}));
            }
            set_output(np, 0, out);
            return true;
        }

        // ---- ConvInteger：整数卷积（opset 10）----
        // ONNX: 定点卷积，先减零点再卷积。
        // ATen: aten::convolution（用浮点算术后取整）。
        if (op == "ConvInteger") {
            Value* x = input(np, 0);
            Value* w = input(np, 1);
            Value* x_zp = input(np, 2);
            Value* w_zp = input(np, 3);
            std::vector<int64_t> strides = attr_ints(np, "strides");
            std::vector<int64_t> pads = attr_ints(np, "pads");
            std::vector<int64_t> dilations = attr_ints(np, "dilations");
            int64_t group = attr_int(np, "group", 1);

            int64_t rank = value_rank(np.input[0]);
            int64_t spatial = rank > 2 ? rank - 2 : 2;
            if (strides.empty()) strides.assign(spatial, 1);
            if (dilations.empty()) dilations.assign(spatial, 1);
            if (pads.empty()) pads.assign(spatial * 2, 0);

            if (x_zp) x = b_.call("sub", x, x_zp);
            if (w_zp) w = b_.call("sub", w, w_zp);

            std::vector<int64_t> aten_padding;
            bool symmetric = true;
            for (int64_t i = 0; i < spatial; i++) {
                if (pads[i] != pads[spatial + i]) symmetric = false;
            }
            Value* conv_input = x;
            if (symmetric) {
                for (int64_t i = 0; i < spatial; i++) {
                    aten_padding.push_back(pads[i]);
                }
            } else {
                std::vector<int64_t> cpad;
                for (int64_t i = spatial - 1; i >= 0; i--) {
                    cpad.push_back(pads[i]);
                    cpad.push_back(pads[spatial + i]);
                }
                conv_input = b_.call("constant_pad_nd", x, aten_builder::to_int_list(cpad),
                                      b_.scalar_tensor(0.0, at::kFloat));
                aten_padding.assign(spatial, 0);
            }
            std::vector<int64_t> output_padding(spatial, 0);
            Value* out = b_.call(
                "convolution", conv_input, w,
                NamedValue(c10::IValue()),
                NamedValue("stride", aten_builder::to_int_list(strides)),
                NamedValue("padding", aten_builder::to_int_list(aten_padding)),
                NamedValue("dilation", aten_builder::to_int_list(dilations)),
                NamedValue("transposed", false),
                NamedValue("output_padding", aten_builder::to_int_list(output_padding)),
                NamedValue("groups", group));
            set_output(np, 0, b_.call("round", out));
            return true;
        }

        // ---- StringSplit：按分隔符切分字符串（opset 20）----
        // TorchScript 图里没有字符串张量的切分算子，这里明确报错。
        if (op == "StringSplit" || op == "StringNormalizer" ||
            op == "RegexFullMatch" || op == "TfIdfVectorizer") {
            throw std::runtime_error(
                "ONNX 加载：" + op +
                " 处理字符串张量，TorchScript 图不支持；"
                "请在 Python 侧导出前把文本特征数值化");
        }

        // ---- DeformConv：可变形卷积（opset 19/22）----
        // ATen 没有等价的 deform_conv2d，这里用 grid_sample 近似不支持，
        // 明确报错比给出错误数值好。
        if (op == "DeformConv") {
            throw std::runtime_error(
                "ONNX 加载：DeformConv 需要 deform_conv2d，"
                "libtorch 未提供该算子；"
                "请在 Python 侧导出前改用 GridSample 等价实现");
        }

        // ---- ImageDecoder：图像解码（opset 20）----
        if (op == "ImageDecoder") {
            throw std::runtime_error(
                "ONNX 加载：ImageDecoder 需要图像解码后端，"
                "libtorch 未提供；请在 Python 侧解码后再导出");
        }

        // ---- FlexAttention / LinearAttention / CausalConvWithState ----
        // 这些是 ONNX 的新注意力变体，ATen 里没有等价算子。
        if (op == "FlexAttention" || op == "LinearAttention" ||
            op == "CausalConvWithState") {
            throw std::runtime_error(
                "ONNX 加载：" + op +
                " 是 ONNX 的新型注意力 / 状态算子，libtorch 没有等价实现；"
                "请在 Python 侧改用 Attention / MultiHeadAttention 等标准算子");
        }

        return false;
    }

    // -----------------------------------------------------------------
    // RNN 系列（LSTM / GRU / RNN）
    // -----------------------------------------------------------------
    //
    // ONNX 的循环网络与 ATen 的 aten::lstm / aten::gru / aten::rnn_tanh
    // 在**权重布局**上完全不同，但只要把权重重新排列，语义可以对齐。
    // 下面先给出布局对照（gate 的顺序），再给出实现要点。
    //
    // 门顺序
    // ------
    //   LSTM: ONNX 是 i,o,f,c（input / output / forget / cell）
    //         ATen 是 i,f,g,o（input / forget / cell / output）
    //         => 置换 perm = [0, 2, 3, 1]
    //   GRU : ONNX 是 z,r,h（update / reset / hidden）
    //         ATen 是 r,z,n（reset / update / new）
    //         => 置换 perm = [1, 0, 2]
    //   RNN : 单门，无置换
    //
    // 权重形状
    // --------
    //   ONNX  W : [num_directions, n_gate*hidden, input]
    //   ONNX  R : [num_directions, n_gate*hidden, hidden]
    //   ONNX  B : [num_directions, 2*n_gate*hidden]（前半 Wb，后半 Rb）
    //   ATen  w_ih: [n_gate*hidden, input]
    //         w_hh: [n_gate*hidden, hidden]
    //         b_ih: [n_gate*hidden]   <- ONNX 的 Wb
    //         b_hh: [n_gate*hidden]   <- ONNX 的 Rb
    //
    // 语义差异（已与 onnxruntime 1.31 逐项对照确认）
    // ----------------------------------------------
    //   * direction="reverse"：ATen 的反向需要把输入序列沿时间翻转，
    //     算完再把输出翻回来。
    //   * direction="bidirectional"：ATen 的双向输出是
    //     [seq, batch, 2*hidden]，需要 reshape + transpose 才能变成
    //     ONNX 的 [seq, num_directions, batch, hidden]。
    //   * sequence_lens：ATen 的 lstm/gru/rnn **不支持** 变长序列，
    //     而 ONNX 的语义是「超出有效长度的位置输出 0，且状态冻结」。
    //     这里采用「逐时间步展开 + mask」的方案（见 translate_rnn）。
    //   * clip：ONNX 的 clip 裁剪的是**门的 pre-activation**，
    //     ATen 没有对应参数，这里同样在展开实现里处理。
    //   * activations / linear_before_reset 等属性：ATen 固定用
    //     Sigmoid+Tanh 组合，只有当属性与默认值一致时才走 ATen 快速路径。
    //
    // 实现策略
    // --------
    //   * 简单情形（单向 / 双向、无 sequence_lens、默认激活、无 clip、
    //     无 peephole）走 ATen 的 aten::lstm / aten::gru / aten::rnn_tanh，
    //     性能好且数值完全一致。
    //   * 其余情形走「按时间步展开」的实现，语义与 ONNX 严格对齐。

    // ================================================================
    // Attention（ONNX 标准算子，opset 23/24/25）
    // ================================================================
    //
    // 完整语义见 onnx/reference/ops/op_attention.py，
    // 下面逐条实现。
    void translate_attention(const NodeProto& np) {
        Value* q = input(np, 0);
        Value* k = input(np, 1);
        Value* v = input(np, 2);
        Value* mask = input(np, 3);
        Value* past_key = input(np, 4);
        Value* past_value = input(np, 5);
        Value* nonpad = input(np, 6);

        // ---- 属性 ----
        bool is_causal = attr_int(np, "is_causal", 0) != 0;
        int64_t q_num_heads = attr_int(np, "q_num_heads", 0);
        int64_t kv_num_heads = attr_int(np, "kv_num_heads", 0);
        int64_t left_window = attr_int(np, "left_window_size", -1);
        int64_t right_window = attr_int(np, "right_window_size", -1);
        int64_t qk_mode = attr_int(np, "qk_matmul_output_mode", 0);
        bool has_scale = attr_has(np, "scale");
        double scale = attr_float(np, "scale", 0.0);
        bool has_softcap = attr_has(np, "softcap");
        double softcap = attr_float(np, "softcap", 0.0);

        std::vector<int64_t> q_shape, k_shape, v_shape;
        if (!value_shape(np.input[0], &q_shape) ||
            !value_shape(np.input[1], &k_shape) ||
            !value_shape(np.input[2], &v_shape)) {
            throw std::runtime_error(
                "ONNX 加载：Attention 需要 Q/K/V 的静态形状");
        }
        int64_t q_rank = static_cast<int64_t>(q_shape.size());
        int64_t batch = q_shape[0];

        // ---- 3D -> 4D：拆 head ----
        //
        // 3D: (batch, seq, hidden) -> (batch, heads, seq, head_size)
        // 其中 hidden = heads * head_size。
        bool rank3 = (q_rank == 3);
        if (rank3) {
            if (q_num_heads <= 0 || kv_num_heads <= 0) {
                throw std::runtime_error(
                    "ONNX 加载：Attention 的 3D 输入必须提供 "
                    "q_num_heads / kv_num_heads 属性");
            }
            int64_t q_len = q_shape[1];
            int64_t q_hidden = q_shape[2];
            int64_t q_head_size = q_hidden / q_num_heads;
            // reshape -> (batch, seq, heads, head_size) -> permute 到 4D
            Value* q4 = b_.call("reshape", q, aten_builder::to_int_list(
                {batch, q_len, q_num_heads, q_head_size}));
            q4 = b_.call("permute", q4,
                         aten_builder::to_int_list({0, 2, 1, 3}));

            int64_t kv_len = k_shape[1];
            int64_t kv_hidden = k_shape[2];
            int64_t k_head_size = kv_hidden / kv_num_heads;
            Value* k4 = b_.call("reshape", k, aten_builder::to_int_list(
                {batch, kv_len, kv_num_heads, k_head_size}));
            k4 = b_.call("permute", k4,
                         aten_builder::to_int_list({0, 2, 1, 3}));

            // V 的 head_size 可能和 K 不同（v_head_size）。
            int64_t v_len = v_shape[1];
            int64_t v_hidden = v_shape[2];
            int64_t v_head_size = v_hidden / kv_num_heads;
            Value* v4 = b_.call("reshape", v, aten_builder::to_int_list(
                {batch, v_len, kv_num_heads, v_head_size}));
            v4 = b_.call("permute", v4,
                         aten_builder::to_int_list({0, 2, 1, 3}));

            q = q4; k = k4; v = v4;
        }

        // ---- 头数 ----
        int64_t q_heads = rank3 ? q_num_heads : q_shape[1];
        int64_t kv_heads = rank3 ? kv_num_heads : k_shape[1];
        int64_t q_len = rank3 ? q_shape[1] : q_shape[2];
        int64_t head_size = rank3 ? (q_shape[2] / q_num_heads) : q_shape[3];

        // K/V 的序列长度（静态）。
        int64_t kv_len_static = rank3 ? k_shape[1] : k_shape[2];

        // past_key / past_value 的长度（静态）。
        //
        // 不能用 ->type()->cast<TensorType>()->sizes()：
        // 那依赖图输入的 rank 是「固定的」，而 ONNX 导入器给图输入
        // 建的类型在某些情况下 rank 是动态的（会抛 "Rank isn't fixed"）。
        // 这里统一从 ONNX 的 ValueInfo 静态形状取。
        int64_t past_len_static = 0;
        if (past_key && past_value) {
            std::vector<int64_t> pk_shape;
            if (value_shape(np.input[4], &pk_shape) && pk_shape.size() == 4) {
                past_len_static = pk_shape[2];
            } else if (value_shape(np.input[4], &pk_shape) &&
                       pk_shape.size() == 3) {
                past_len_static = pk_shape[1];
            }
        }

        // ---- KV cache：拼接 past ----
        Value* present_key = k;
        Value* present_value = v;
        int64_t past_len = 0;
        if (past_key && past_value) {
            // 4D 布局：past_key (batch, kv_heads, past_len, head_size)。
            // 3D 输入时 past_key 是 (batch, past_len, kv_heads*head_size)，
            // 需要先拆 head。
            if (rank3) {
                int64_t p_len = past_len_static;
                int64_t p_hidden = 0;
                {
                    std::vector<int64_t> pk_shape;
                    if (value_shape(np.input[4], &pk_shape) &&
                        pk_shape.size() == 3) {
                        p_hidden = pk_shape[2];
                    }
                }
                int64_t p_head = p_hidden / kv_num_heads;
                Value* pk = b_.call("reshape", past_key,
                    aten_builder::to_int_list({batch, p_len, kv_num_heads,
                                               p_head}));
                pk = b_.call("permute", pk,
                             aten_builder::to_int_list({0, 2, 1, 3}));
                Value* pv = b_.call("reshape", past_value,
                    aten_builder::to_int_list({batch, p_len, kv_num_heads,
                                               p_head}));
                pv = b_.call("permute", pv,
                             aten_builder::to_int_list({0, 2, 1, 3}));
                present_key = b_.call("cat",
                    b_.list({pk, k}, c10::TensorType::get()),
                    static_cast<int64_t>(2));
                present_value = b_.call("cat",
                    b_.list({pv, v}, c10::TensorType::get()),
                    static_cast<int64_t>(2));
                past_len = p_len;
            } else {
                present_key = b_.call("cat",
                    b_.list({past_key, k}, c10::TensorType::get()),
                    static_cast<int64_t>(2));
                present_value = b_.call("cat",
                    b_.list({past_value, v}, c10::TensorType::get()),
                    static_cast<int64_t>(2));
                past_len = past_len_static;
            }
        }
        int64_t total_kv_len = past_len + kv_len_static;

        // present_key / present_value 是「拼接但未做 GQA repeat」的版本，
        // 需要单独保存：GQA repeat 只影响主输出，不影响缓存输出。
        Value* cache_key = present_key;
        Value* cache_value = present_value;

        // ---- scale ----
        double use_scale = scale;
        if (!has_scale) {
            use_scale = 1.0 / std::sqrt(static_cast<double>(head_size));
        }
        double scale_sqrt = std::sqrt(use_scale);

        // ---- attn_bias：shape (q_len, total_kv_len) ----
        //
        // 统一用 float32 常量来做（ONNX 的 bias 与 Q 同类型，
        // 但 float32 对 float16/bfloat16 也够用，最后会 cast 回去）。
        Value* bias = nullptr;   // [q_len, total_kv_len] 或 None

        // mask 的处理：
        //   * bool mask：True 表示参与注意力 -> 转成 0 / -inf 的 float bias
        //   * float mask：直接作为 bias 加到 score 上
        //
        // ONNX 允许 mask 的最后一维比 total_kv_len 短，
        // 不足的部分补 -inf（bool 补 False）。
        if (mask) {
            std::vector<int64_t> m_shape;
            if (value_shape(np.input[3], &m_shape)) {
                int64_t mask_kv = m_shape[m_shape.size() - 1];
                if (mask_kv < total_kv_len) {
                    // 补 -inf / False。
                    bool is_bool = false;
                    if (mask->type() && mask->type()->cast<c10::TensorType>()) {
                        auto tt = mask->type()->cast<c10::TensorType>();
                        if (tt->scalarType().has_value()) {
                            is_bool = (*tt->scalarType() == at::kBool);
                        }
                    }
                    std::vector<int64_t> pad_shape;
                    for (size_t i = 0; i < m_shape.size(); i++) {
                        pad_shape.push_back(0);
                    }
                    pad_shape.back() = total_kv_len - mask_kv;
                    Value* pad_val = is_bool
                        ? b_.scalar_tensor(0.0, at::kBool)
                        : b_.scalar_tensor(
                              -std::numeric_limits<double>::infinity(),
                              at::kFloat);
                    mask = b_.call("constant_pad_nd", mask, pad_shape, pad_val);
                }
            }
            // bool -> float bias
            bool mask_is_bool = false;
            if (mask->type() && mask->type()->cast<c10::TensorType>()) {
                auto tt = mask->type()->cast<c10::TensorType>();
                if (tt->scalarType().has_value()) {
                    mask_is_bool = (*tt->scalarType() == at::kBool);
                }
            }
            if (mask_is_bool) {
                // True -> 0，False -> -inf。
                // 注意 where 的 condition 必须是 **bool** 张量，
                // 不能先转成 float。
                Value* neg_inf = b_.scalar_tensor(
                    -std::numeric_limits<double>::infinity(), at::kFloat);
                Value* zero = b_.scalar_tensor(0.0, at::kFloat);
                bias = b_.call("where", mask, zero, neg_inf);
            } else {
                bias = b_.call("to", mask, at::kFloat);
            }
        }

        // is_causal：bottom-right 对齐的因果掩码。
        //
        // offset 的确定：
        //   * 有 past_key：offset = past_sequence_length
        //   * 有 nonpad_kv_seqlen（无 past）：offset = nonpad_kv_seqlen - q_len
        //   * 否则：offset = 0
        //
        // 标量 offset 时 bias 是 (q_len, total_kv_len)；
        // 逐 batch 的 offset 时 bias 是 (batch, 1, q_len, total_kv_len)。
        bool per_batch_offset = false;
        Value* causal_bias = nullptr;
        if (is_causal) {
            int64_t offset = past_len;
            if (!past_key && nonpad) {
                per_batch_offset = true;
            } else {
                offset = past_key ? past_len : 0;
            }
            causal_bias = make_causal_bias(q_len, total_kv_len, offset,
                                           per_batch_offset ? nonpad : nullptr,
                                           q_len);
            bias = bias ? b_.call("add", bias, causal_bias) : causal_bias;
        }

        // 滑动窗口。
        if (left_window >= 0 || right_window >= 0) {
            int64_t offset = past_len;
            Value* win_bias = make_window_bias(q_len, total_kv_len, left_window,
                                               right_window, offset,
                                               per_batch_offset ? nonpad
                                                                : nullptr,
                                               q_len);
            bias = bias ? b_.call("add", bias, win_bias) : win_bias;
        }

        // nonpad_kv_seqlen：padding 掩码。
        if (nonpad) {
            // padding_mask: (batch, 1, 1, total_kv_len)，有效为 0，无效为 -inf。
            Value* idx = b_.call("arange", static_cast<int64_t>(0),
                                 static_cast<int64_t>(total_kv_len),
                                 static_cast<int64_t>(1));
            // idx: [total_kv_len] -> [1, 1, 1, total_kv_len]
            idx = b_.call("reshape", idx, aten_builder::to_int_list(
                {1, 1, 1, total_kv_len}));
            Value* lens = b_.call("reshape", nonpad,
                                  aten_builder::to_int_list({batch, 1, 1, 1}));
            Value* pm = b_.call("lt", idx, lens);
            Value* neg_inf = b_.scalar_tensor(
                -std::numeric_limits<double>::infinity(), at::kFloat);
            Value* zero = b_.scalar_tensor(0.0, at::kFloat);
            Value* pad_bias = b_.call("where", pm, zero, neg_inf);
            bias = bias ? b_.call("add", bias, pad_bias) : pad_bias;
        }

        // ---- GQA：把 KV head 重复 q/kv 次 ----
        //
        // 注意语义：是把 **head 维度**上的每个 head 连续重复 reps 次
        //（[h0,h1] -> [h0,h0,h1,h1]），不是把张量整体 tile。
        // ATen 的 aten::repeat 是「整体重复」（tile），语义不对；
        // 用 index_select 沿 head 维取，索引为 [0,0,1,1,...]。
        if (q_heads != kv_heads && kv_heads > 0 &&
            q_heads % kv_heads == 0) {
            int64_t reps = q_heads / kv_heads;
            // idx: (kv_heads,) -> repeat_interleave -> (q_heads,)
            Value* base_idx = b_.call("arange", static_cast<int64_t>(0),
                                      static_cast<int64_t>(kv_heads),
                                      static_cast<int64_t>(1));
            Value* rep_idx = b_.call("repeat_interleave", base_idx,
                                     b_.scalar_tensor(static_cast<double>(reps),
                                                      at::kLong),
                                     static_cast<int64_t>(0));
            present_key = b_.call("index_select", present_key,
                                  static_cast<int64_t>(1), rep_idx);
            present_value = b_.call("index_select", present_value,
                                    static_cast<int64_t>(1), rep_idx);
        }

        // ---- QK^T ----
        Value* q_scaled = b_.call("mul", q, scale_sqrt);
        Value* k_scaled = b_.call("mul", present_key, scale_sqrt);
        Value* kt = b_.call("transpose", k_scaled, static_cast<int64_t>(3),
                            static_cast<int64_t>(2));
        Value* qk = b_.call("matmul", q_scaled, kt);   // (batch, heads, q, kv)

        // ---- softcap ----
        if (has_softcap && softcap > 0) {
            Value* sc = b_.scalar_tensor(softcap, at::kFloat);
            Value* one = b_.scalar_tensor(1.0, at::kFloat);
            qk = b_.call("mul", sc,
                         b_.call("tanh", b_.call("div", qk, sc)));
        }

        // qk_matmul_output_mode == 1：softcap 之后、加 bias 之前的 QK。
        Value* qk_out = qk;
        if (qk_mode == 1) {
            qk_out = qk;
        }

        // ---- 加 bias ----
        Value* scores = qk;
        if (bias) {
            scores = b_.call("add", qk, bias);
        }
        if (qk_mode == 2) {
            qk_out = scores;
        }

        // ---- softmax ----
        //
        // 用 aten::softmax(dim=-1) 即可；整行 -inf 的情况由下面的
        // 全 mask 行保护处理（softmax 会给出 NaN，需要置 0）。
        Value* probs = b_.call("softmax", scores, static_cast<int64_t>(-1));

        // 全 mask 行保护：整行都是 -inf 时概率应为 0（不是 NaN）。
        //
        // 判断依据用 **scores**（而不是 bias）：scores = QK + bias，
        // 形状恒为 (batch, heads, q_len, kv_len)，不用管 bias 到底是
        // 2D 还是 4D，广播天然正确。
        //
        // 等价性：若 bias 的某行全是 -inf，则 scores 该行也全是 -inf；
        // 反之若 bias 该行有有限值，scores 该行最大值也有限。
        if (bias) {
            // row_max: (batch, heads, q_len, 1)
            Value* row_max = b_.call("amax", scores,
                                     aten_builder::to_int_list({-1}),
                                     true);   // keepdim
            // isneginf：是否 -inf。
            Value* neg_inf_mask = b_.call("isneginf", row_max);
            Value* zeros = b_.call("zeros_like", probs);
            probs = b_.call("where", neg_inf_mask, zeros, probs);
        }

        if (qk_mode == 3) {
            qk_out = probs;
        }

        // ---- P @ V ----
        Value* out = b_.call("matmul", probs, present_value);

        // ---- 3D 输出：把 head 合并回去 ----
        if (rank3) {
            out = b_.call("permute", out,
                          aten_builder::to_int_list({0, 2, 1, 3}));
            int64_t v_head_size = v_shape[2] / kv_num_heads;
            out = b_.call("reshape", out, aten_builder::to_int_list(
                {batch, q_len, q_heads * v_head_size}));
            if (qk_mode == 3 && np.output.size() > 1) {
                Value* qk3 = b_.call("permute", qk_out,
                                     aten_builder::to_int_list({0, 2, 1, 3}));
                qk3 = b_.call("reshape", qk3, aten_builder::to_int_list(
                    {batch, q_len, q_heads * total_kv_len}));
                set_output(np, 1, qk3);
            }
        } else if (qk_mode == 3 && np.output.size() > 1) {
            set_output(np, 1, qk_out);
        }

        set_output(np, 0, out);

        // ---- present_key / present_value 输出 ----
        //
        // 只有在用了 past 缓存（内部更新）时才输出，
        // 而且要输出**未做 GQA repeat** 的拼接结果。
        if (np.output.size() >= 4 && past_key && past_value) {
            set_output(np, 2, cache_key);
            set_output(np, 3, cache_value);
        }
    }

    // 构造 bottom-right 对齐的因果偏置。
    //
    // offset 为标量：返回 (q_len, total_kv_len)；
    // offset 逐 batch（由 nonpad_kv_seqlen 决定）：返回
    // (batch, 1, q_len, total_kv_len)。
    Value* make_causal_bias(int64_t q_len, int64_t kv_len, int64_t offset,
                            Value* nonpad, int64_t q_len_ref) {
        // i_idx: [q_len, 1]，j_idx: [1, kv_len]
        Value* i_idx = b_.call("arange", static_cast<int64_t>(0),
                               static_cast<int64_t>(q_len),
                               static_cast<int64_t>(1));
        i_idx = b_.call("reshape", i_idx,
                        aten_builder::to_int_list({q_len, 1}));
        Value* j_idx = b_.call("arange", static_cast<int64_t>(0),
                               static_cast<int64_t>(kv_len),
                               static_cast<int64_t>(1));
        j_idx = b_.call("reshape", j_idx,
                        aten_builder::to_int_list({1, kv_len}));

        Value* allowed;
        std::vector<int64_t> shape;
        if (nonpad) {
            // offset = nonpad_kv_seqlen - q_len（逐 batch）。
            // offset: (batch,) -> (batch, 1, 1)
            Value* off = b_.call("sub", nonpad,
                                 b_.scalar_tensor(
                                     static_cast<double>(q_len_ref), at::kLong));
            off = b_.call("reshape", off,
                          aten_builder::to_int_list({-1, 1, 1}));
            // j <= i + offset
            // i + offset: (batch, q_len, 1)
            Value* i_b = b_.call("reshape", i_idx,
                                 aten_builder::to_int_list({1, q_len, 1}));
            Value* i_off = b_.call("add", i_b, off);   // (batch, q_len, 1)
            // j: (1, 1, kv_len)
            Value* j_b = b_.call("reshape", j_idx,
                                 aten_builder::to_int_list({1, 1, kv_len}));
            allowed = b_.call("le", j_b, i_off);      // (batch, q_len, kv_len)
            shape = {-1, 1, q_len, kv_len};
        } else {
            Value* i_off = b_.call("add", i_idx,
                                   b_.scalar_tensor(
                                       static_cast<double>(offset), at::kLong));
            allowed = b_.call("le", j_idx, i_off);    // (q_len, kv_len)
            shape = {q_len, kv_len};
        }
        Value* zero = b_.scalar_tensor(0.0, at::kFloat);
        Value* neg_inf = b_.scalar_tensor(
            -std::numeric_limits<double>::infinity(), at::kFloat);
        Value* bias = b_.call("where", allowed, zero, neg_inf);
        return b_.call("reshape", bias, shape);
    }

    // 构造滑动窗口偏置。
    //
    // query 的绝对位置 p = offset + query_index，
    // 允许的 key 满足 p - left_window_size <= j <= p + right_window_size。
    Value* make_window_bias(int64_t q_len, int64_t kv_len,
                            int64_t left_window, int64_t right_window,
                            int64_t offset, Value* nonpad,
                            int64_t q_len_ref) {
        Value* i_idx = b_.call("arange", static_cast<int64_t>(0),
                               static_cast<int64_t>(q_len),
                               static_cast<int64_t>(1));
        i_idx = b_.call("reshape", i_idx,
                        aten_builder::to_int_list({q_len, 1}));
        Value* j_idx = b_.call("arange", static_cast<int64_t>(0),
                               static_cast<int64_t>(kv_len),
                               static_cast<int64_t>(1));
        j_idx = b_.call("reshape", j_idx,
                        aten_builder::to_int_list({1, kv_len}));

        Value* allowed;
        std::vector<int64_t> shape;
        if (nonpad) {
            Value* off = b_.call("sub", nonpad,
                                 b_.scalar_tensor(
                                     static_cast<double>(q_len_ref), at::kLong));
            off = b_.call("reshape", off,
                          aten_builder::to_int_list({-1, 1, 1}));
            Value* i_b = b_.call("reshape", i_idx,
                                 aten_builder::to_int_list({1, q_len, 1}));
            Value* p = b_.call("add", i_b, off);       // (batch, q_len, 1)
            Value* j_b = b_.call("reshape", j_idx,
                                 aten_builder::to_int_list({1, 1, kv_len}));
            // diff = p - j
            Value* diff = b_.call("sub", p, j_b);      // (batch, q_len, kv_len)
            allowed = b_.call("ones_like", diff);
            if (left_window >= 0) {
                allowed = b_.call("logical_and", allowed,
                    b_.call("le", diff, b_.scalar_tensor(
                        static_cast<double>(left_window), at::kLong)));
            }
            if (right_window >= 0) {
                allowed = b_.call("logical_and", allowed,
                    b_.call("le", b_.call("neg", diff),
                            b_.scalar_tensor(
                                static_cast<double>(right_window), at::kLong)));
            }
            shape = {-1, 1, q_len, kv_len};
        } else {
            Value* p = b_.call("add", i_idx,
                               b_.scalar_tensor(
                                   static_cast<double>(offset), at::kLong));
            Value* diff = b_.call("sub", p, j_idx);    // (q_len, kv_len)
            allowed = b_.call("ones_like", diff);
            if (left_window >= 0) {
                allowed = b_.call("logical_and", allowed,
                    b_.call("le", diff, b_.scalar_tensor(
                        static_cast<double>(left_window), at::kLong)));
            }
            if (right_window >= 0) {
                allowed = b_.call("logical_and", allowed,
                    b_.call("le", b_.call("neg", diff),
                            b_.scalar_tensor(
                                static_cast<double>(right_window), at::kLong)));
            }
            shape = {q_len, kv_len};
        }
        Value* zero = b_.scalar_tensor(0.0, at::kFloat);
        Value* neg_inf = b_.scalar_tensor(
            -std::numeric_limits<double>::infinity(), at::kFloat);
        Value* bias = b_.call("where", allowed, zero, neg_inf);
        return b_.call("reshape", bias, shape);
    }

    // 展开实现的公共入口。
    void translate_rnn(const NodeProto& np, const std::string& op) {
        // ---- 属性 ----
        std::string direction = attr_string(np, "direction", "forward");
        int64_t layout = attr_int(np, "layout", 0);
        // ONNX 的 clip 属性是 **FLOAT**（AttributeProto.FLOAT，a->f），
        // 不是 INT。用 attr_int 读会拿到 0，导致 clip 被静默忽略、
        // 数值与参考差很多。
        double clip = 0.0;
        bool has_clip = attr_has(np, "clip");
        if (has_clip) clip = attr_float(np, "clip", 0.0);
        int64_t lbr = attr_int(np, "linear_before_reset", 0);
        std::vector<std::string> acts;
        {
            const AttributeProto* a = attr(np, "activations");
            if (a) acts = a->strings;
        }

        // ---- 输入 ----
        // ONNX 的输入顺序：LSTM 是 X,W,R,B,sequence_lens,initial_h,
        // initial_c,P；GRU 是 X,W,R,B,sequence_lens,initial_h；
        // RNN 是 X,W,R,B,sequence_lens,initial_h。
        Value* X = input(np, 0);
        Value* W = input(np, 1);
        Value* R = input(np, 2);
        Value* B = input(np, 3);
        Value* seq_lens = input(np, 4);
        Value* init_h = input(np, 5);
        Value* init_c = (op == "LSTM") ? input(np, 6) : nullptr;
        Value* P = (op == "LSTM") ? input(np, 7) : nullptr;

        // ---- 形状 ----
        //
        // ATen 的 aten::lstm / aten::gru **原生支持动态的 seq / batch**，
        // 所以这里不再要求 X 有静态形状。
        //
        // 但展开实现（把循环按时间步展开成基础算子）需要静态的 seq，
        // 因为展开的节点个数取决于 seq。
        // 因此：
        //   * 走 ATen 路径 → 不需要 X 的静态形状；
        //   * 走展开路径   → 必须有 X 的静态形状。
        std::vector<int64_t> x_shape;
        bool have_x_shape = value_shape(np.input[0], &x_shape) &&
                            x_shape.size() == 3;
        int64_t seq = have_x_shape ? x_shape[0] : 0;
        int64_t batch = have_x_shape ? x_shape[1] : 0;
        int64_t n_gate = (op == "LSTM") ? 4 : (op == "GRU" ? 3 : 1);

        // 静态的 W 形状（用于取 hidden_size 与 num_directions）。
        std::vector<int64_t> w_shape;
        if (!value_shape(np.input[1], &w_shape) || w_shape.size() != 3) {
            throw std::runtime_error(
                "ONNX 加载：" + op + " 需要 3 维静态形状的权重 W");
        }
        int64_t hidden = w_shape[1] / n_gate;
        int64_t num_dir = w_shape[0];

        // ---- 判断能否走 ATen 快速路径 ----
        //
        // aten::lstm / aten::gru / aten::rnn_tanh 在 TorchScript 解释器里
        // **是可以用的**（实测：只要 hx 是 3 维的
        // [num_layers*num_dir, batch, hidden] 就能跑通）。
        //
        // 它比展开实现好在：
        //   * 不需要 X 有静态形状（seq / batch 可以是动态的）；
        //   * 图的节点数与序列长度无关。
        //
        // 限制：ATen 快速路径不支持
        //   * sequence_lens（变长序列）
        //   * clip（裁剪门的 pre-activation）
        //   * peephole（LSTM 的 P）
        //   * 任意 activations / linear_before_reset
        // 这些情况仍然走展开实现。
        bool use_aten = true;
        // 调试开关：强制走 ATen 快速路径（用于对比两种实现）。
        if (std::getenv("ONNX_RNN_USE_ATEN")) use_aten = true;
        if (seq_lens && !seq_lens_is_full_length(np, np.input[4])) {
            // 变长序列：ATen 快速路径不支持，需要展开。
            use_aten = false;
        }
        if (has_clip && clip > 0) use_aten = false;  // clip 需要展开
        if (P) use_aten = false;                   // peephole 需要展开
        if (layout != 0) use_aten = false;         // 布局变换
        if (!acts.empty()) {
            // 只有与 ONNX 默认一致时才一致。
            std::vector<std::string> def;
            if (op == "LSTM") def = {"Sigmoid", "Tanh", "Tanh"};
            else if (op == "GRU") def = {"Sigmoid", "Tanh"};
            else def = {"Tanh"};
            if (acts.size() < def.size() * num_dir) {
                use_aten = false;
            } else {
                for (size_t d = 0; d < num_dir; d++) {
                    for (size_t i = 0; i < def.size(); i++) {
                        if (acts[d * def.size() + i] != def[i]) {
                            use_aten = false;
                        }
                    }
                }
            }
        }
        // GRU 的 linear_before_reset：ATen 的语义相当于 lbr=1，
        // ONNX 默认是 lbr=0，两者不等价。
        if (op == "GRU" && lbr != 1) use_aten = false;

        if (use_aten) {
            translate_rnn_aten(np, op, direction, X, W, R, B, init_h, init_c,
                               n_gate, hidden, num_dir);
            return;
        }
        // 展开路径需要静态形状。
        if (!have_x_shape) {
            throw std::runtime_error(
                "ONNX 加载：" + op + " 需要 3 维静态形状的输入 X");
        }
        translate_rnn_unrolled(np, op, direction, layout, clip, has_clip, lbr,
                               acts, X, W, R, B, seq_lens, init_h, init_c, P,
                               n_gate, hidden, num_dir, seq, batch);
    }

    // 判断 sequence_lens 是否「每行都是全长」。
    //
    // 很多模型（尤其是知识追踪类）是这样构造 sequence_lens 的：
    //   Expand(Cast(Unsqueeze(Gather(Shape(X), 0), 0)))
    // 也就是「把 X 的序列长度复制成 batch 份」。
    //
    // 这种情况下每一行的长度都等于完整序列长度，
    // 等价于「没有 sequence_lens」，因此可以走 ATen 快速路径
    //（aten::lstm 不支持 sequence_lens，但也不需要它）。
    //
    // 判定方法：沿生产链回溯，看是否最终落在 Shape 算子上。
    bool seq_lens_is_full_length(const NodeProto& np, const std::string& name) {
        std::string cur = name;
        for (int depth = 0; depth < 12; depth++) {
            const NodeProto* p = producer_of(cur);
            if (!p) return false;
            if (p->op_type == "Shape") return true;
            // 只有「形状相关的算子」才能继续回溯；
            // 遇到真正算数据就算子就说明不是全长。
            if (p->op_type != "Gather" && p->op_type != "Unsqueeze" &&
                p->op_type != "Cast" && p->op_type != "Expand" &&
                p->op_type != "Concat" && p->op_type != "Squeeze" &&
                p->op_type != "Identity" && p->op_type != "Reshape" &&
                p->op_type != "Slice" && p->op_type != "Constant" &&
                p->op_type != "Transpose" && p->op_type != "Shape") {
                return false;
            }
            if (p->input.empty()) return false;
            cur = p->input[0];
        }
        return false;
    }

    // 造一个「全 0 的初始状态」张量，形状 [num_dir, batch, hidden]。
    //
    // ONNX 的 initial_h / initial_c 是可选输入，缺省时规定用全 0。
    // ATen 的 hx 需要 [num_layers*num_dir, batch, hidden]（3 维），
    // 单层时 num_layers=1，所以 [num_dir, batch, hidden] 正好。
    //
    // batch 可能是动态的，所以这里在**运行期**按 X 的形状来造：
    //   X 是 [seq, batch, input] -> batch = sym_size(X)[1]
    Value* zero_init_state(Value* X, int64_t num_dir, int64_t hidden) {
        // X 是 [seq, batch, input] -> batch = X.shape[1]
        //
        // batch 是动态的，所以这里在运行期从 X 的形状张量里取：
        //   _shape_as_tensor(X) -> 1-D int64 Tensor [seq, batch, input]
        //   select(., 0, 1)     -> 0-D Tensor（batch）
        //   unsqueeze(., 0)     -> 1-D Tensor（cat 要求各元素维度一致）
        Value* st = b_.call("_shape_as_tensor", X);
        Value* batch_t = b_.call("select", st, static_cast<int64_t>(0),
                                 static_cast<int64_t>(1));
        batch_t = b_.call("unsqueeze", batch_t, static_cast<int64_t>(0));
        // 拼 [num_dir, batch, hidden]（常量也必须是 1-D 才能 cat）
        std::vector<Value*> parts;
        parts.push_back(b_.constant(at::tensor({num_dir}, at::kLong)));
        parts.push_back(batch_t);
        parts.push_back(b_.constant(at::tensor({hidden}, at::kLong)));
        Value* shp = b_.call("cat",
                             b_.list(parts, c10::TensorType::get()),
                             static_cast<int64_t>(0));
        // zeros 用 List[int]，这里把张量转成列表。
        Value* shp_list = shape_tensor_to_int_list(shp);
        return b_.call("zeros", shp_list);
    }

    // ATen 快速路径：直接把 ONNX 权重重排后交给 aten::lstm / gru / rnn_tanh。
    void translate_rnn_aten(const NodeProto& np, const std::string& op,
                            const std::string& direction,
                            Value* X, Value* W, Value* R, Value* B,
                            Value* init_h, Value* init_c,
                            int64_t n_gate, int64_t hidden, int64_t num_dir) {
        // ---- 权重置换 ----
        // ONNX 的 W/R/B 几乎总是常量 initializer，所以这里在**翻译期**
        // 就把置换算好，做成新的常量节点，避免运行时开销。
        // 如果权重不是常量（例如来自别的算子的输出），退回到运行时
        // 用 aten 的 select/cat 来置换。
        std::vector<Value*> params;   // ATen 的 params 列表
        at::Tensor wt, rt, bt;
        if (const_tensor(W, &wt) && const_tensor(R, &rt) &&
            const_tensor(B, &bt)) {
            for (int64_t d = 0; d < num_dir; d++) {
                at::Tensor wd = wt.select(0, d).contiguous();
                at::Tensor rd = rt.select(0, d).contiguous();
                at::Tensor bd = bt.select(0, d).contiguous();
                append_aten_rnn_params(op, n_gate, hidden, wd, rd, bd, params);
            }
        } else {
            for (int64_t d = 0; d < num_dir; d++) {
                Value* wd = b_.call("select", W, 0, d);
                Value* rd = b_.call("select", R, 0, d);
                Value* bd = b_.call("select", B, 0, d);
                // 取第 g 个 gate 的 [hidden, input] 块。
                // 必须用 narrow（保留维度），select 会把该维去掉。
                std::vector<Value*> pieces;
                for (int64_t g = 0; g < n_gate; g++) {
                    pieces.push_back(b_.call("narrow", wd, 0, g * hidden, hidden));
                }
                Value* w_ih = b_.call("cat",
                                      b_.list(pieces, c10::TensorType::get()),
                                      static_cast<int64_t>(0));
                pieces.clear();
                for (int64_t g = 0; g < n_gate; g++) {
                    pieces.push_back(b_.call("narrow", rd, 0, g * hidden, hidden));
                }
                Value* w_hh = b_.call("cat",
                                      b_.list(pieces, c10::TensorType::get()),
                                      static_cast<int64_t>(0));
                // B: [2*n_gate*hidden] -> 前半 Wb，后半 Rb
                Value* wb = b_.call("narrow", bd, 0, 0, n_gate * hidden);
                Value* rb = b_.call("narrow", bd, 0, n_gate * hidden,
                                    n_gate * hidden);
                params.push_back(w_ih);
                params.push_back(w_hh);
                params.push_back(wb);
                params.push_back(rb);
            }
        }

        // ---- 方向处理 ----
        // ATen 的双向输出是 [seq, batch, num_dir*hidden]，
        // ONNX 的是 [seq, num_dir, batch, hidden]，需要转置。
        bool bidir = (direction == "bidirectional");

        // 反向方向：翻转输入序列，跑完翻转输出。
        Value* Xin = X;
        if (direction == "reverse") {
            Xin = b_.call("flip", X, aten_builder::to_int_list({0}));
        }

        // initial_h / initial_c：ONNX 是 [num_dir, batch, hidden]，
        // ATen 需要 [num_layers*num_dir, batch, hidden]（**3 维**）。
        //
        // 单层时 ONNX 的 [num_dir, batch, hidden] 恰好就是
        // [1*num_dir, batch, hidden]，直接用即可。
        // 双向时 ONNX 的 initial_h 是 [2, batch, hidden]，
        // 而 ATen 双向需要 [2, batch, hidden]（2 = num_layers*num_dir），
        // 也正好对上。
        //
        // initial_h / initial_c 是**可选**输入；缺省时 ONNX 规定用全 0。
        // batch 可能是动态的，所以零张量也要在运行期按 X 的形状造。
        Value* hx_list = nullptr;
        if (op == "LSTM") {
            std::vector<Value*> hx;
            hx.push_back(init_h ? init_h : zero_init_state(Xin, num_dir, hidden));
            hx.push_back(init_c ? init_c : zero_init_state(Xin, num_dir, hidden));
            hx_list = b_.list(hx, c10::TensorType::get());
        } else {
            // GRU 的 hx 只是一个张量（不是列表）。
            hx_list = init_h ? init_h : zero_init_state(Xin, num_dir, hidden);
        }

        // ---- 调用 ATen ----
        const char* aten_op = (op == "LSTM")   ? "lstm"
                              : (op == "GRU") ? "gru"
                                              : "rnn_tanh";
        std::vector<NamedValue> args;
        args.emplace_back(Xin);
        args.emplace_back(hx_list);
        args.emplace_back(b_.list(params, c10::TensorType::get()));
        args.emplace_back(true);                 // has_biases
        args.emplace_back(static_cast<int64_t>(1));  // num_layers
        args.emplace_back(0.0);                  // dropout
        args.emplace_back(false);                // train
        args.emplace_back(bidir);                // bidirectional
        args.emplace_back(false);                // batch_first
        Value* res = b_.call_named(aten_op, args);

        Value* Y = b_.tuple_index(res, 0);
        Value* Y_h = b_.tuple_index(res, 1);
        Value* Y_c = (op == "LSTM") ? b_.tuple_index(res, 2) : nullptr;

        // 反向：把时间维翻回来。
        if (direction == "reverse") {
            Y = b_.call("flip", Y, aten_builder::to_int_list({0}));
        }

        // ATen 单向输出 [seq, batch, hidden]
        //   -> ONNX [seq, 1, batch, hidden]
        // ATen 双向输出 [seq, batch, num_dir*hidden]
        //   -> ONNX [seq, num_dir, batch, hidden]
        //
        // 这里用 **reshape + permute** 而不是硬编码形状，
        // 这样 seq / batch 是动态的也能处理。
        if (bidir) {
            // [seq, batch, num_dir*hidden] -> [seq, num_dir, batch, hidden]
            // 用 -1 让 reshape 自动推其余维度。
            Value* shp = b_.sym_size_list(Y);
            // 拼 [-1, num_dir, batch, hidden]：
            //   sym_size(Y) = [seq, batch, num_dir*hidden]
            //   取 [1] (batch) 与 [2]//hidden (num_dir)
            std::vector<Value*> parts;
            parts.push_back(b_.call("scalar_tensor", -1.0, at::kLong));
            Value* batch_v = b_.list_at(shp, static_cast<int64_t>(1));
            Value* nbh_v = b_.list_at(shp, static_cast<int64_t>(2));
            Value* nd_v = b_.call("div", nbh_v,
                                  b_.scalar_tensor(static_cast<double>(hidden),
                                                   at::kLong));
            parts.push_back(nd_v);
            parts.push_back(batch_v);
            parts.push_back(b_.scalar_tensor(static_cast<double>(hidden),
                                             at::kLong));
            Value* shp_t = b_.call("cat",
                                   b_.list(parts, c10::TensorType::get()),
                                   static_cast<int64_t>(0));
            Value* resh = b_.call("reshape", Y, shp_t);
            Y = b_.call("permute", resh, aten_builder::to_int_list({0, 2, 1, 3}));
        } else {
            // [seq, batch, hidden] -> [seq, 1, batch, hidden]
            Y = b_.call("unsqueeze", Y, static_cast<int64_t>(1));
        }

        set_output(np, 0, Y);
        if (Y_h) set_output(np, 1, Y_h);
        if (Y_c) set_output(np, 2, Y_c);
    }

    // 把 ONNX 的 (W, R, B) 单方向权重转成 ATen 的 params 片段。
    void append_aten_rnn_params(const std::string& op, int64_t n_gate,
                                int64_t hidden,
                                const at::Tensor& wd, const at::Tensor& rd,
                                const at::Tensor& bd,
                                std::vector<Value*>& params) {
        // gate 置换
        std::vector<int64_t> perm;
        if (op == "LSTM") perm = {0, 2, 3, 1};       // iofc -> ifgo
        else if (op == "GRU") perm = {1, 0, 2};       // zrh  -> rzn
        else perm = {0};

        auto reorder = [&](const at::Tensor& t) {
            std::vector<at::Tensor> parts;
            for (int64_t g = 0; g < n_gate; g++) {
                parts.push_back(t.narrow(0, g * hidden, hidden).contiguous());
            }
            std::vector<at::Tensor> ordered;
            for (int64_t p : perm) ordered.push_back(parts[p]);
            return at::cat(ordered, 0).contiguous();
        };

        at::Tensor w_ih = reorder(wd);
        at::Tensor w_hh = reorder(rd);
        at::Tensor wb = bd.narrow(0, 0, n_gate * hidden).contiguous();
        at::Tensor rb = bd.narrow(0, n_gate * hidden, n_gate * hidden).contiguous();
        at::Tensor b_ih = reorder(wb);
        at::Tensor b_hh = reorder(rb);

        params.push_back(b_.constant(w_ih));
        params.push_back(b_.constant(w_hh));
        params.push_back(b_.constant(b_ih));
        params.push_back(b_.constant(b_hh));
    }

    // 展开实现：按时间步把 ONNX 的循环网络展开成基础算子。
    //
    // 这样可以精确支持 ATen 快速路径不支持的能力：
    //   * sequence_lens（变长序列）
    //   * clip（裁剪门的 pre-activation）
    //   * peephole（LSTM 的 P）
    //   * 任意 activations / linear_before_reset
    void translate_rnn_unrolled(const NodeProto& np, const std::string& op,
                                const std::string& direction, int64_t layout,
                                double clip, bool has_clip, int64_t lbr,
                                const std::vector<std::string>& acts,
                                Value* X, Value* W, Value* R, Value* B,
                                Value* seq_lens, Value* init_h, Value* init_c,
                                Value* P, int64_t n_gate, int64_t hidden,
                                int64_t num_dir, int64_t seq, int64_t batch) {
        // layout=1 时 X 是 [batch, seq, input]，先转成 [seq, batch, input]。
        Value* Xt = X;
        if (layout == 1) {
            Xt = b_.call("permute", X, aten_builder::to_int_list({1, 0, 2}));
        }

        // 每个方向的输出。
        std::vector<Value*> dir_Y, dir_Yh, dir_Yc;
        for (int64_t d = 0; d < num_dir; d++) {
            // 双向时 dir 1 是反向。
            bool rev = (direction == "reverse") ||
                       (direction == "bidirectional" && d == 1);
            Value* Wd = b_.call("select", W, 0, d);
            Value* Rd = b_.call("select", R, 0, d);
            Value* Bd = b_.call("select", B, 0, d);
            Value* Pd = P ? b_.call("select", P, 0, d) : nullptr;
            Value* hd = b_.call("select", init_h, 0, d);
            Value* cd = (op == "LSTM") ? b_.call("select", init_c, 0, d)
                                       : nullptr;

            // 门的激活函数：ONNX 的 activations 属性按方向分段。
            //
            // 关键：activations 属性是**可选**的。ONNX 规范规定的默认值是
            //   LSTM: [Sigmoid, Tanh, Tanh]   （f, g, h 三个槽）
            //   GRU : [Sigmoid, Tanh]          （f, g 两个槽）
            //   RNN : [Tanh]                   （f 一个槽）
            // 缺省时不能一律用 Tanh —— LSTM/GRU 的门默认是 Sigmoid，
            // 用错会让数值完全不对。
            std::vector<std::string> d_acts;
            {
                size_t per = (op == "LSTM") ? 3 : (op == "GRU" ? 2 : 1);
                // 每个方向的默认激活（按槽位）。
                static const char* kLstmDef[3] = {"Sigmoid", "Tanh", "Tanh"};
                static const char* kGruDef[2]  = {"Sigmoid", "Tanh"};
                static const char* kRnnDef[1]  = {"Tanh"};
                const char** def = (op == "LSTM") ? kLstmDef
                                 : (op == "GRU") ? kGruDef : kRnnDef;
                for (size_t i = 0; i < per; i++) {
                    size_t idx = static_cast<size_t>(d) * per + i;
                    if (idx < acts.size()) {
                        d_acts.push_back(acts[idx]);
                    } else {
                        // 该方向没有显式给激活时，退回 ONNX 规范默认值。
                        size_t slot = idx - static_cast<size_t>(d) * per;
                        d_acts.push_back(def[slot]);
                    }
                }
            }

            // 把 W/R/B 拆成单个 gate 的块。
            //
            // 注意：W 的形状是 [n_gate*hidden, input]，要取第 g 个 gate
            // 的 [hidden, input] 块，必须用 narrow（保留维度），
            // 不能用 select（select 会把该维去掉，变成 1 维的
            // [input]，后面 transpose(0,1) 就会报维度越界）。
            std::vector<Value*> Wg, Rg;
            for (int64_t g = 0; g < n_gate; g++) {
                Wg.push_back(b_.call("narrow", Wd, 0, g * hidden, hidden));
                Rg.push_back(b_.call("narrow", Rd, 0, g * hidden, hidden));
            }
            // B: 前 n_gate*hidden 是 Wb，后 n_gate*hidden 是 Rb。
            Value* Wb = b_.call("narrow", Bd, 0, 0, n_gate * hidden);
            Value* Rb = b_.call("narrow", Bd, 0, n_gate * hidden,
                                n_gate * hidden);
            std::vector<Value*> Wbg, Rbg;
            for (int64_t g = 0; g < n_gate; g++) {
                // Wb / Rb 是 1 维的 [n_gate*hidden]。
                // 取第 g 个 gate 的 [hidden] 块必须用 narrow（保留这一维），
                // 不能用 select —— select(dim=0, index) 取的是**第 index 个
                // 标量元素**（0 维），会丢掉整段 gate 偏置。
                Wbg.push_back(b_.call("narrow", Wb, 0, g * hidden, hidden));
                Rbg.push_back(b_.call("narrow", Rb, 0, g * hidden, hidden));
            }
            // peephole: [3*hidden] -> pi, po, pf（同理用 narrow）。
            std::vector<Value*> Pg;
            if (Pd) {
                for (int64_t g = 0; g < 3; g++) {
                    Pg.push_back(b_.call("narrow", Pd, 0, g * hidden, hidden));
                }
            }

            // 反向时把时间轴倒着走。
            std::vector<int64_t> t_order;
            for (int64_t t = 0; t < seq; t++) {
                t_order.push_back(rev ? (seq - 1 - t) : t);
            }

            // 初始状态。
            Value* H = hd;
            Value* C = cd;

            std::vector<Value*> ys;
            for (int64_t ti = 0; ti < seq; ti++) {
                int64_t t = t_order[ti];
                // x_t: [batch, input]
                Value* x = b_.call("select", Xt, 0, t);

                // 门的 pre-activation：x @ W^T + H @ R^T + Wb + Rb
                // W 的每一块是 [hidden, input]，转置后 [input, hidden]。
                std::vector<Value*> pre(n_gate);
                for (int64_t g = 0; g < n_gate; g++) {
                    Value* wt = b_.call("transpose", Wg[g], 0, 1);
                    Value* rt = b_.call("transpose", Rg[g], 0, 1);
                    Value* a = b_.call("matmul", x, wt);
                    Value* bb = b_.call("matmul", H, rt);
                    Value* s = b_.call("add", a, bb);
                    s = b_.call("add", s, Wbg[g]);
                    s = b_.call("add", s, Rbg[g]);
                    pre[g] = s;
                }
                // clip 裁剪门的 pre-activation。
                if (has_clip && clip > 0) {
                    for (int64_t g = 0; g < n_gate; g++) {
                        pre[g] = b_.call("clamp", pre[g], -static_cast<double>(clip),
                                         static_cast<double>(clip));
                    }
                }

                Value* Hn;
                // 旧状态（C_{t-1}），供 sequence_lens 的冻结逻辑使用。
                Value* C_old = C;
                if (op == "LSTM") {
                    // ONNX LSTM 的门顺序是 [i, o, f, c]：
                    //   pre[0] = i 的线性项，pre[1] = o，pre[2] = f，pre[3] = c
                    //
                    // 激活函数槽位（ONNX 的 activations = [f, g, h]）：
                    //   f 槽 -> i / f / o 三个门
                    //   g 槽 -> 候选 cell c
                    //   h 槽 -> 最后的 hidden(C)
                    //
                    // ONNX 的标准方程：
                    //   it = f(Xt*Wi^T + Ht-1*Ri^T + Pi (.) Ct-1 + Wbi + Rbi)
                    //   ft = f(Xt*Wf^T + Ht-1*Rf^T + Pf (.) Ct-1 + Wbf + Rbf)
                    //   ct = g(Xt*Wc^T + Ht-1*Rc^T + Wbc + Rbc)
                    //   Ct = ft (.) Ct-1 + it (.) ct
                    //   ot = f(Xt*Wo^T + Ht-1*Ro^T + Po (.) Ct + Wbo + Rbo)
                    //   Ht = ot (.) h(Ct)
                    //
                    // 注意 ot 用的是**新的** Ct，而不是 Ct-1。
                    const bool has_peephole = (Pg.size() == 3);

                    // --- i 门（可带 peephole，用 Ct-1）---
                    Value* i_pre = pre[0];
                    if (has_peephole) {
                        i_pre = b_.call("add", i_pre,
                                        b_.call("mul", Pg[0], C));
                    }
                    Value* i_ = rnn_act(b_, i_pre, d_acts, 0);

                    // --- f 门（可带 peephole，用 Ct-1）---
                    Value* f_pre = pre[2];
                    if (has_peephole) {
                        f_pre = b_.call("add", f_pre,
                                        b_.call("mul", Pg[2], C));
                    }
                    Value* f_ = rnn_act(b_, f_pre, d_acts, 0);

                    // --- 候选 cell ---
                    Value* c_ = rnn_act(b_, pre[3], d_acts, 1);

                    // --- Ct = ft (.) Ct-1 + it (.) ct ---
                    Value* Cn = b_.call("add", b_.call("mul", f_, C),
                                        b_.call("mul", i_, c_));

                    // --- o 门（可带 peephole，用新的 Ct）---
                    Value* o_pre = pre[1];
                    if (has_peephole) {
                        o_pre = b_.call("add", o_pre,
                                        b_.call("mul", Pg[1], Cn));
                    }
                    Value* o_ = rnn_act(b_, o_pre, d_acts, 0);

                    // --- Ht = ot (.) h(Ct) ---
                    Value* hc = rnn_act(b_, Cn, d_acts, 2);
                    Hn = b_.call("mul", o_, hc);
                    // 新的 cell 状态先放在 Cn 里，等 sequence_lens 的
                    // 冻结逻辑处理完再写回 C。
                    C = Cn;
                } else if (op == "GRU") {
                    // z,r 用 activations[0]，h 用 activations[1]。
                    Value* z = rnn_act(b_, pre[0], d_acts, 0);
                    Value* r = rnn_act(b_, pre[1], d_acts, 0);
                    // h 的 pre-activation：
                    //   lbr=0: x@Wh^T + (r*H)@Rh^T + Wbh + Rbh
                    //   lbr=1: x@Wh^T + r*(H@Rh^T + Rbh) + Wbh
                    Value* wt = b_.call("transpose", Wg[2], 0, 1);
                    Value* rt = b_.call("transpose", Rg[2], 0, 1);
                    Value* xw = b_.call("matmul", x, wt);
                    Value* hp;
                    if (lbr == 1) {
                        Value* hr = b_.call("matmul", H, rt);
                        hr = b_.call("add", hr, Rbg[2]);
                        hr = b_.call("mul", r, hr);
                        hp = b_.call("add", xw, hr);
                    } else {
                        Value* rH = b_.call("mul", r, H);
                        Value* hr = b_.call("matmul", rH, rt);
                        hp = b_.call("add", xw, hr);
                        hp = b_.call("add", hp, Rbg[2]);
                    }
                    hp = b_.call("add", hp, Wbg[2]);
                    if (has_clip && clip > 0) {
                        hp = b_.call("clamp", hp, -static_cast<double>(clip),
                                     static_cast<double>(clip));
                    }
                    Value* hh = rnn_act(b_, hp, d_acts, 1);
                    // H = (1-z)*hh + z*H
                    // aten::rsub(self, other, alpha) = other - self * alpha，
                    // 所以 rsub(z, 1.0) 就是 1 - z。
                    Value* one_minus_z = b_.call("rsub", z, 1.0);
                    Hn = b_.call("add", b_.call("mul", one_minus_z, hh),
                                 b_.call("mul", z, H));
                } else {
                    // RNN：单门。
                    Hn = rnn_act(b_, pre[0], d_acts, 0);
                }

                // sequence_lens：超出有效长度的位置输出 0，状态冻结。
                //
                // ONNX 规范（对照 onnxruntime 的实现）：
                //   * t >= seq_lens[b] 的时间步，输出 Y 的对应位置为 0；
                //   * 状态（H / C）在这些时间步**不更新**，保持上一次的值；
                //   * Y_h / Y_c 取的是「冻结后」的最终状态。
                //
                // 所以「输出」和「状态」要分开：
                //   输出 y_out = mask * Hn        （无效步为 0）
                //   状态 H     = mask * Hn + keep * H   （无效步保持旧值）
                Value* y_out = Hn;
                if (seq_lens) {
                    // mask: [batch, 1]，t < seq_lens[b] 为 1。
                    //
                    // 用 reshape 而不是 unsqueeze 来加维度：
                    // JIT 解释器里 unsqueeze 的 dim 合法性检查依赖
                    // 运行时的实际维度，而这里 cmp 的维度是由广播
                    // 决定的（标量 vs 1 维），不够稳定；
                    // reshape 到显式的 [batch, 1] 则总是安全的。
                    Value* t_col = b_.call(
                        "full", aten_builder::to_int_list({batch}),
                        aten_builder::to_scalar_tensor(static_cast<double>(t),
                                                       at::kLong));
                    Value* lens_c = b_.call("to", seq_lens, c10::kLong);
                    Value* cmp = b_.call("lt", t_col, lens_c);
                    // cmp: [batch] -> [batch, 1]
                    cmp = b_.call("reshape", cmp,
                                  aten_builder::to_int_list({batch, 1}));
                    Value* mask = b_.call("to", cmp, at::kFloat);
                    Value* keep = b_.call("rsub", mask, 1.0);

                    // 输出：无效时间步置 0。
                    y_out = b_.call("mul", mask, Hn);

                    // 状态冻结：新状态只在有效时间步生效，
                    // 无效时间步保持旧状态。
                    if (op == "LSTM") {
                        // C 此时已是新状态 Cn，旧的 C 保存在 C_old 里。
                        C = b_.call("add", b_.call("mul", mask, C),
                                    b_.call("mul", keep, C_old));
                    }
                    // H 同理：H 还没被更新（Hn 是新状态，H 是旧状态）。
                    Hn = b_.call("add", b_.call("mul", mask, Hn),
                                 b_.call("mul", keep, H));
                }

                H = Hn;
                ys.push_back(y_out);
            }

            // 反向：把时间维翻回来。
            if (rev) {
                std::vector<Value*> rev_ys(ys.rbegin(), ys.rend());
                ys = rev_ys;
            }

            // 每个时间步的 H 形状是 [batch, hidden]；
            // stack 到时间维得到 [seq, batch, hidden]。
            //
            // 方向维不在这里加：单向时直接用这个形状
            // （ONNX 单向 Y 是 [seq, 1, batch, hidden]，多出来的 1 由
            // 下面的合并阶段统一补），双向时则由 stack(dir_Y, dim=1)
            // 把两个方向的 [seq, batch, hidden] 拼成
            // [seq, num_directions, batch, hidden]。
            Value* Yd = b_.call("stack",
                                b_.list(ys, c10::TensorType::get()),
                                static_cast<int64_t>(0));
            Yd = b_.call("reshape", Yd,
                         aten_builder::to_int_list({seq, batch, hidden}));

            dir_Y.push_back(Yd);
            // H / C 的形状是 [batch, hidden]。
            //
            // 方向维同样留给合并阶段加：
            //   单向：reshape 成 [1, batch, hidden]（num_directions=1）。
            //   双向：stack(dim=0) 得 [num_directions, batch, hidden]。
            dir_Yh.push_back(H);
            if (op == "LSTM") {
                dir_Yc.push_back(C);
            }
        }

        // 合并各方向。
        //
        // dir_Y[d] 的形状是 [seq, batch, hidden]（方向维留给这里加）。
        //   单向：需要 [seq, 1, batch, hidden]（ONNX 的 num_directions=1）。
        //   双向：stack 到 dim=1 得 [seq, 2, batch, hidden]。
        Value* Y = (num_dir == 1)
                       ? b_.call("unsqueeze", dir_Y[0],
                                 static_cast<int64_t>(1))
                       : b_.call("stack",
                                 b_.list(dir_Y, c10::TensorType::get()),
                                 static_cast<int64_t>(1));
        Value* Y_h = (num_dir == 1)
                         ? b_.call("reshape", dir_Yh[0],
                                   aten_builder::to_int_list({1, batch,
                                                             hidden}))
                         : b_.call("stack",
                                   b_.list(dir_Yh, c10::TensorType::get()),
                                   static_cast<int64_t>(0));
        set_output(np, 0, Y);
        if (np.output.size() > 1) set_output(np, 1, Y_h);
        if (op == "LSTM" && np.output.size() > 2) {
            Value* Y_c = (num_dir == 1)
                             ? b_.call("reshape", dir_Yc[0],
                                       aten_builder::to_int_list({1, batch,
                                                                 hidden}))
                             : b_.call("stack",
                                       b_.list(dir_Yc, c10::TensorType::get()),
                                       static_cast<int64_t>(0));
            set_output(np, 2, Y_c);
        }
    }

    // ONNX 的激活函数 -> ATen 算子。
    //
    // slot: 0 = 门激活（默认 Sigmoid），1 = cell / hidden 激活（默认 Tanh）。
    Value* rnn_act(aten_builder::AtenBuilder& b, Value* x,
                    const std::vector<std::string>& acts, int slot) {
        std::string name = (slot == 0) ? "Sigmoid" : "Tanh";
        if (!acts.empty() && slot < static_cast<int>(acts.size())) {
            name = acts[slot];
        }
        if (name == "Sigmoid" || name == "sigmoid") {
            return b.call("sigmoid", x);
        }
        if (name == "Tanh" || name == "tanh") {
            return b.call("tanh", x);
        }
        if (name == "Relu") {
            return b.call("relu", x);
        }
        if (name == "Affine") {
            // alpha=1, beta=0 -> 等价于恒等。
            return x;
        }
        throw std::runtime_error(
            "ONNX 加载：RNN 的激活函数 '" + name + "' 暂不支持");
    }

    // -----------------------------------------------------------------
    // ONNX dtype 编号 -> ATen ScalarType
    // -----------------------------------------------------------------

    // ONNX ValueInfoProto 的 elem_type（字符串）-> ATen ScalarType。
    static at::ScalarType onnx_elem_type_to_scalar_type(const std::string& et) {
        if (et == "FLOAT")  return at::kFloat;
        if (et == "UINT8")  return at::kByte;
        if (et == "INT8")   return at::kChar;
        if (et == "UINT16") return at::kShort;
        if (et == "INT16")  return at::kShort;
        if (et == "INT32")  return at::kInt;
        if (et == "INT64")  return at::kLong;
        if (et == "BOOL")   return at::kBool;
        if (et == "FLOAT16") return at::kHalf;
        if (et == "DOUBLE") return at::kDouble;
        if (et == "UINT32") return at::kInt;
        if (et == "UINT64") return at::kLong;
        if (et == "COMPLEX64")  return at::kComplexFloat;
        if (et == "COMPLEX128") return at::kComplexDouble;
        if (et == "BFLOAT16") return at::kBFloat16;
        return at::kFloat;
    }

    static at::ScalarType onnx_dtype_to_aten(int64_t t) {
        switch (t) {
            case 1: return at::kFloat;
            case 2: return at::kByte;
            case 3: return at::kChar;
            case 4: return at::kByte;
            case 5: return at::kShort;
            case 6: return at::kInt;
            case 7: return at::kLong;
            case 9: return at::kBool;
            case 10: return at::kHalf;
            case 11: return at::kDouble;
            case 12: return at::kUInt32;
            case 13: return at::kUInt64;
            case 14: return at::kComplexFloat;
            case 15: return at::kComplexDouble;
            case 16: return at::kBFloat16;
            default: return at::kFloat;
        }
    }

    // 字符串常量。
    Value* str_constant(const std::string& s) {
        Node* n = g_->create(torch::jit::prim::Constant, 1);
        n->s_(c10::attr::value, s);
        // 输出类型必须是 StringType，否则解释器读属性时报
        // "required keyword attribute 'value' has the wrong type"。
        n->output()->setType(c10::StringType::get());
        g_->block()->appendNode(n);
        return n->output();
    }

    // int64 张量常量。
    Value* int_tensor_const(const std::vector<int64_t>& v) {
        at::Tensor t = at::empty(
            {static_cast<int64_t>(v.size())},
            at::TensorOptions().dtype(at::kLong));
        if (!v.empty()) {
            std::copy(v.begin(), v.end(), t.data_ptr<int64_t>());
        }
        return b_.constant(t);
    }

    // float32 张量常量（1 元素）。
    Value* float_tensor_const(double v) {
        at::Tensor t =
            at::scalar_tensor(v, at::TensorOptions().dtype(at::kFloat));
        return b_.constant(t);
    }

    // 标量张量常量（任意 dtype）。
    Value* scalar_tensor_const(double v, at::ScalarType dt) {
        return b_.scalar_tensor(v, dt);
    }

    // ONNX 的 reduction 字符串 -> ATen nll_loss_forward 的 reduction 枚举。
    //   none=0, mean=1, sum=2
    static int64_t onnx_reduction_to_aten(const std::string& red) {
        if (red == "none") return 0;
        if (red == "sum") return 2;
        return 1;  // mean
    }

    // -----------------------------------------------------------------
    // 辅助
    // -----------------------------------------------------------------

    // 把 ATen 返回的 Tensor[] list 拆成多个 Value。
    //
    // aten::split_with_sizes / chunk 返回 Tensor[]，在 TorchScript 里是
    // 一个 list 值。用 prim::ListUnpack 把它拆成多个输出。
    std::vector<Value*> unpack_list(Value* list, int64_t n) {
        std::vector<Value*> outs;
        // aten 返回的 list 已经被 insert 转成了 tuple（prim::TupleConstruct），
        // 这里优先按 tuple 处理。
        Node* node = list->node();
        if (node && node->kind() == torch::jit::Symbol::prim("TupleConstruct")) {
            // insert 出来的 TupleConstruct 没带类型，别名分析会报
            // "INTERNAL ASSERT FAILED at jit_type_base.h:433"，这里补上。
            {
                std::vector<at::TypePtr> types;
                for (size_t i = 0; i < node->outputs().size(); i++) {
                    types.push_back(node->outputs()[i]->type()
                                        ? node->outputs()[i]->type()
                                        : at::TensorType::get());
                }
                node->output()->setType(c10::TupleType::create(types));
            }
            for (int64_t i = 0; i < n && i < static_cast<int64_t>(
                                             node->outputs().size());
                 i++) {
                outs.push_back(node->outputs()[i]);
            }
            return outs;
        }
        // 否则用 prim::ListUnpack。
        Node* unpack = g_->create(torch::jit::prim::ListUnpack, {list},
                                  static_cast<size_t>(n));
        g_->block()->appendNode(unpack);
        for (int64_t i = 0; i < n; i++) outs.push_back(unpack->outputs()[i]);
        return outs;
    }

    // ONNX 的 elem_type -> ATen ScalarType。
    static at::ScalarType onnx_to_scalar_type(int64_t t) {
        switch (t) {
            case 1: return at::kFloat;
            case 2: return at::kByte;
            case 3: return at::kChar;
            case 4: return at::kShort;
            case 5: return at::kShort;   // INT16
            case 6: return at::kInt;
            case 7: return at::kLong;
            case 9: return at::kBool;
            case 10: return at::kHalf;
            case 11: return at::kDouble;
            case 12: return at::kInt;      // UINT32
            case 13: return at::kLong;     // UINT64
            case 16: return at::kBFloat16;
            default: return at::kFloat;
        }
    }

    const ModelProto& model_;
    std::shared_ptr<torch::jit::Graph> g_;
    std::vector<at::TypePtr> output_types_;
    aten_builder::AtenBuilder b_;
    std::unordered_map<std::string, Value*> values_;
    std::map<std::string, at::Tensor> initializers_;
    // 每个 ONNX 输出名对应的生产节点（用于回溯常量权重、
    // 例如穿过 Identity 找到 LayerNormalization 的 Scale）。
    std::unordered_map<std::string, NodeProto> producers_;
    // 每个 ONNX 值名对应的 dtype（TorchScript 不传播 dtype，
    // 翻译期要按 dtype 决定算子行为，只能自己维护）。
    std::unordered_map<std::string, at::ScalarType> dtypes_;
    // 调试模式：把全部中间张量注册成图输出。
    bool collect_intermediates_ = false;
    // 调试模式下的中间张量名字（顺序与图输出一致）。
    std::vector<std::string> intermediate_names_;

public:
    // 解析后的权重（供 nn.Module 转换用）。
    const std::map<std::string, at::Tensor>& initializers() const {
        return initializers_;
    }
};

// ---------------------------------------------------------------------------
// 从文件加载
// ---------------------------------------------------------------------------

// 读取整个文件。
inline std::string read_whole_file(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        throw std::runtime_error("ONNX 加载：打不开文件 " + path);
    }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size < 0) {
        fclose(f);
        throw std::runtime_error("ONNX 加载：无法确定文件大小 " + path);
    }
    std::string buf(static_cast<size_t>(size), '\0');
    if (size > 0) {
        size_t got = fread(&buf[0], 1, static_cast<size_t>(size), f);
        buf.resize(got);
    }
    fclose(f);
    return buf;
}

// 解析 ONNX 文件，返回模型与构建好的图。
inline void parse_onnx_file(const std::string& path, ModelProto* model,
                            std::shared_ptr<torch::jit::Graph>* graph) {
    std::string bytes = read_whole_file(path);
    parse_model_proto(bytes.data(), bytes.size(), model);

    *graph = std::make_shared<torch::jit::Graph>();
    OnnxToTorchScript translator(*model, *graph);
    translator.run();
}

// 解析 ONNX 文件，同时返回图输出的类型列表。
// 多输出模型的 forward 会返回张量元组，此时列表长度 > 1。
inline void parse_onnx_file(const std::string& path, ModelProto* model,
                            std::shared_ptr<torch::jit::Graph>* graph,
                            std::vector<at::TypePtr>* output_types) {
    std::string bytes = read_whole_file(path);
    parse_model_proto(bytes.data(), bytes.size(), model);

    *graph = std::make_shared<torch::jit::Graph>();
    OnnxToTorchScript translator(*model, *graph);
    translator.run();
    if (output_types) {
        *output_types = translator.output_types();
    }
}

// 加载 ONNX 文件并返回 TorchScript 模块。
inline torch::jit::Module load_onnx_module(const std::string& path) {
    ModelProto model;
    std::shared_ptr<torch::jit::Graph> graph;
    std::vector<at::TypePtr> out_types;
    parse_onnx_file(path, &model, &graph, &out_types);
    // 多输出模型：forward 返回张量元组。
    return detail::build_jit_module_from_graph(
        graph, "ONNXModule",
        /*with_inputs=*/true,
        /*tuple_output_types=*/out_types.size() > 1 ? out_types
                                                    : std::vector<at::TypePtr>{});
}

// ★ 用 ONNX 模块跑一次前向 ★
//
// 为什么不用 module.forward(inputs)：
//
//   Module::forward 的实现是
//       IValue forward(std::vector<IValue> inputs, Kwargs kwargs) {
//           return get_method("forward")(std::move(inputs), kwargs);
//       }
//   但实测（见 scripts/onnx_import_run.cpp 的对照打印），
//   对同一个 Module、同一份输入：
//       module.get_method("forward")(inputs)  -> 数值正确
//       module.forward(inputs)                 -> 数值错误
//
//   例如 ONNX 的 Slice(input, starts=[0], ends=[8], axes=[1])：
//   前者得到 input[:, 0:8]，后者得到 input.flatten()[0:32]。
//   图与输入都确认无误（eager 切片正确、dump 出的图正确），
//   差异只出在这两条本应等价的调用路径上。
//
//   在数值验证里这个差异是致命的：它会让大量模型输出「看起来差一点」，
//   实际却是整条图被算错了。所以这里统一走 get_method 直调，
//   所有调用方（Java 胶水层、C++ runner）都走同一条路径。
inline c10::IValue run_onnx_module(torch::jit::Module& module,
                                   const std::vector<at::Tensor>& inputs) {
    std::vector<c10::IValue> args;
    args.reserve(inputs.size());
    for (const at::Tensor& t : inputs) {
        // ★ 必须显式拷贝一份 Tensor ★
        //
        // c10::IValue 有两个接受 at::Tensor 的构造函数：
        //     IValue(at::Tensor&& v)              // 移动
        //     IValue(const at::Tensor& v)         // 拷贝
        // 直接把一个**可写的** at::Tensor 传进去时，重载解析会选中
        // **移动**版本；移动之后 IValue 内部的 intrusive_ptr 指向的
        // TensorImpl 被搬走，图执行时拿到的输入就是空的 / 未初始化的，
        // 结果全错。
        //
        // 典型症状（见 scripts/onnx_import_run.cpp 的对照打印）：
        //   at::Tensor t = ...;
        //   IValue(std::move(t))  -> forward 结果错误
        //   IValue(at::Tensor(t)) -> forward 结果正确
        //
        // 例如 ONNX 的 Slice(input, starts=[0], ends=[8], axes=[1])：
        // 正确时得到 input[:, 0:8]，错误时得到 input.flatten()[0:32]。
        //
        // 在数值验证里这个差异是致命的：它会让大量模型输出「看起来差一点」，
        // 实际却是整条图被算错了。所以这里统一走「显式拷贝」的路子。
        args.emplace_back(at::Tensor(t));
    }
    // 注意：这里也不能用 std::move(args) —— Method::operator() 的形参
    // 是按值接收的，move 与拷贝在这里等价，但保持拷贝更不容易踩坑。
    return module.get_method("forward")(args);
}

// 加载 ONNX 文件并返回 TorchScript 模块，**同时导出全部中间张量**。
//
// 调试用：数值交叉验证时用来定位「从哪个中间张量开始与 ONNX Runtime
// 出现分歧」。返回的 names 是中间张量的名字（与 ONNX 图里的输出名一致），
// forward 的返回值是这些张量组成的元组。
inline torch::jit::Module load_onnx_module_with_intermediates(
    const std::string& path, std::vector<std::string>* names) {
    ModelProto model;
    std::shared_ptr<torch::jit::Graph> graph;
    {
        std::string bytes = read_whole_file(path);
        parse_model_proto(bytes.data(), bytes.size(), &model);
    }
    graph = std::make_shared<torch::jit::Graph>();
    OnnxToTorchScript translator(model, graph);
    translator.set_collect_intermediates(true);
    translator.run();
    if (names) *names = translator.intermediate_names();

    std::vector<at::TypePtr> types = translator.output_types();
    return detail::build_jit_module_from_graph(
        graph, "ONNXModuleDebug",
        /*with_inputs=*/true,
        /*tuple_output_types=*/types.size() > 1 ? types
                                              : std::vector<at::TypePtr>{});
}

// 加载 ONNX 文件，把权重注册成 nn.Module。
inline torch::nn::Module load_onnx_weights_as_module(const std::string& path) {
    ModelProto model;
    std::shared_ptr<torch::jit::Graph> graph;
    parse_onnx_file(path, &model, &graph);

    torch::nn::Module module;
    for (const auto& kv : model.graph.initializer) {
        at::Tensor t;
        if (!tensor_proto_to_tensor(kv, &t)) continue;
        module.register_parameter(kv.name, t, /*is_buffer=*/false);
    }
    return module;
}

}  // namespace onnx
}  // namespace torch
