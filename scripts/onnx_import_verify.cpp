// ONNX 导入器数值一致性校验程序。
//
// 用法: onnx_import_verify <model.onnx> <ref.bin>
//
// 1) 用纯 C++ 的 ONNX 导入器把 model.onnx 转成 TorchScript 图；
// 2) 用 Python onnxruntime 生成的参考输入（ref.bin）跑一遍；
// 3) 与 onnxruntime 的参考输出逐元素比较，打印最大绝对误差。
#include "onnx_import_impl.h"

#include <torch/csrc/jit/api/module.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct RefTensor {
    std::string name;
    int dtype = 0;  // 见 onnx_op_testgen.py 的 DTYPES 表
    std::vector<int64_t> dims;
    std::vector<uint8_t> raw;
};

class RefReader {
public:
    explicit RefReader(const std::string& path) : f_(path, std::ios::binary) {
        if (!f_) throw std::runtime_error("无法打开参考文件: " + path);
        char magic[8];
        f_.read(magic, 8);
        if (std::memcmp(magic, "ONNXREF\0", 8) != 0) {
            throw std::runtime_error("参考文件魔数不匹配: " + path);
        }
        uint32_t n_in = 0, n_out = 0;
        read_pod(&n_in);
        read_pod(&n_out);
        for (uint32_t i = 0; i < n_in; i++) inputs_.push_back(read_tensor());
        for (uint32_t i = 0; i < n_out; i++) outputs_.push_back(read_tensor());
    }

    const std::vector<RefTensor>& inputs() const { return inputs_; }
    const std::vector<RefTensor>& outputs() const { return outputs_; }

private:
    template <typename T>
    void read_pod(T* v) {
        f_.read(reinterpret_cast<char*>(v), sizeof(T));
        if (!f_) throw std::runtime_error("参考文件读取失败");
    }

    RefTensor read_tensor() {
        RefTensor t;
        uint32_t name_len = 0;
        read_pod(&name_len);
        t.name.resize(name_len);
        f_.read(&t.name[0], name_len);
        read_pod(&t.dtype);
        uint32_t ndim = 0;
        read_pod(&ndim);
        t.dims.resize(ndim);
        for (uint32_t i = 0; i < ndim; i++) read_pod(&t.dims[i]);
        size_t esize = elem_size(t.dtype);
        size_t n = 1;
        for (auto d : t.dims) n *= static_cast<size_t>(d < 0 ? 0 : d);
        t.raw.resize(n * esize);
        f_.read(reinterpret_cast<char*>(t.raw.data()),
                static_cast<std::streamsize>(t.raw.size()));
        return t;
    }

    static size_t elem_size(int dtype) {
        switch (dtype) {
            case 1: return 4;   // float32
            case 2: return 8;   // float64
            case 3: return 8;   // int64
            case 4: return 4;   // int32
            case 5: return 1;   // bool
            case 6: return 2;   // float16
            case 7: return 1;   // uint8
            case 8: return 1;   // int8
            case 9: return 2;   // uint16
            case 10: return 2;  // int16
            case 11: return 4;  // uint32
            case 12: return 8;  // uint64
            default: return 4;
        }
    }

    std::ifstream f_;
    std::vector<RefTensor> inputs_;
    std::vector<RefTensor> outputs_;
};

at::Tensor to_tensor(const RefTensor& t) {
    std::vector<int64_t> shape = t.dims;
    auto opts = at::TensorOptions().dtype(at::kFloat);
    switch (t.dtype) {
        case 1: opts = at::TensorOptions().dtype(at::kFloat); break;
        case 2: opts = at::TensorOptions().dtype(at::kDouble); break;
        case 3: opts = at::TensorOptions().dtype(at::kLong); break;
        case 4: opts = at::TensorOptions().dtype(at::kInt); break;
        case 5: opts = at::TensorOptions().dtype(at::kBool); break;
        case 6: opts = at::TensorOptions().dtype(at::kHalf); break;
        case 7: opts = at::TensorOptions().dtype(at::kByte); break;
        case 8: opts = at::TensorOptions().dtype(at::kChar); break;
        case 9: opts = at::TensorOptions().dtype(at::kShort); break;
        case 10: opts = at::TensorOptions().dtype(at::kShort); break;
        case 11: opts = at::TensorOptions().dtype(at::kInt); break;
        case 12: opts = at::TensorOptions().dtype(at::kLong); break;
        default: break;
    }
    at::Tensor out = at::empty(shape, opts);
    std::memcpy(out.data_ptr(), t.raw.data(), t.raw.size());
    return out;
}

double max_abs_diff(const at::Tensor& a, const at::Tensor& b) {
    if (a.sizes() != b.sizes()) return -1.0;
    if (a.numel() == 0) return 0.0;
    auto af = a.to(at::kDouble).contiguous();
    auto bf = b.to(at::kDouble).contiguous();
    double worst = 0.0;
    auto ap = af.data_ptr<double>();
    auto bp = bf.data_ptr<double>();
    for (int64_t i = 0; i < af.numel(); i++) {
        double d = std::fabs(ap[i] - bp[i]);
        if (std::isnan(ap[i]) != std::isnan(bp[i])) return std::numeric_limits<double>::infinity();
        if (d > worst) worst = d;
    }
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "用法: " << argv[0] << " <model.onnx> <ref.bin>" << std::endl;
        return 2;
    }
    const std::string onnx_path = argv[1];
    const std::string ref_path = argv[2];
    // 第三个参数为 --dump-graph 时打印 TorchScript 图，便于调试翻译结果。
    const bool dump_graph = (argc > 3 && std::string(argv[3]) == "--dump-graph");
    try {
        RefReader ref(ref_path);
        auto module = torch::onnx::load_onnx_module(onnx_path);
        auto fn = module.get_method("forward");

        if (dump_graph) {
            std::cout << "======== TorchScript 图 ========\n";
            std::cout << fn.graph()->toString() << std::endl;
            std::cout << "================================\n";
        }

        // 实参必须按 **模块 forward 的 schema 顺序** 传，而不是按参考文件里
        // 的存储顺序。参考文件是按 Python dict 的插入顺序写的，而 ONNX
        // 模型里的 graph.input 顺序可能不同（例如 sequence_lens 在
        // LSTM 里排在 initial_h 前面）。顺序错了会报
        // "Expected a value of type 'Tensor' ... but instead found type ..."。
        std::vector<at::IValue> args;
        args.reserve(ref.inputs().size() + 1);
        {
            // 按名字建索引。
            std::map<std::string, const RefTensor*> by_name;
            for (const auto& in : ref.inputs()) by_name[in.name] = &in;

            // 用图的输入顺序（ONNX graph.input 的顺序）来排实参。
            // forward 的 schema 第一个参数是 self，所以跳过它。
            const auto& ginputs = fn.graph()->inputs();
            for (size_t i = 1; i < ginputs.size(); i++) {
                const std::string nm = ginputs[i]->debugName();
                auto it = by_name.find(nm);
                if (it == by_name.end()) {
                    throw std::runtime_error(
                        "参考文件里缺少输入 '" + nm + "'");
                }
                args.push_back(to_tensor(*it->second));
            }
            // 参考文件里有、但图里没有的输入（不应该出现）。
            if (args.size() != ref.inputs().size()) {
                std::cout << "警告：参考文件有 " << ref.inputs().size()
                          << " 个输入，图里要 " << args.size() << " 个"
                          << std::endl;
            }
        }
        auto result = fn(std::vector<at::IValue>(args.begin(), args.end()));

        std::vector<at::Tensor> outs;
        if (result.isTuple()) {
            auto tuple = result.toTuple();
            for (size_t i = 0; i < tuple->elements().size(); i++) {
                const at::IValue& v = tuple->elements()[i];
                if (v.isTensor()) outs.push_back(v.toTensor());
            }
        } else if (result.isTensor()) {
            outs.push_back(result.toTensor());
        }

        if (outs.size() != ref.outputs().size()) {
            std::cout << "FAIL 输出数量不匹配: got=" << outs.size()
                      << " want=" << ref.outputs().size() << std::endl;
            return 1;
        }

        double worst = 0.0;
        for (size_t i = 0; i < outs.size(); i++) {
            auto want = to_tensor(ref.outputs()[i]);
            double d = max_abs_diff(outs[i], want);
            std::cout << "  out[" << i << "] " << ref.outputs()[i].name
                      << " shape=" << outs[i].sizes()
                      << " ref=" << want.sizes()
                      << " maxdiff=" << std::setprecision(6) << d << std::endl;
            if (d < 0.0) return 1;
            if (d > worst) worst = d;
        }
        std::cout << (worst <= 1e-4 ? "PASS" : "FAIL") << " worst=" << worst
                  << std::endl;
        return worst <= 1e-4 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cout << "FAIL 异常: " << e.what() << std::endl;
        return 1;
    }
}
