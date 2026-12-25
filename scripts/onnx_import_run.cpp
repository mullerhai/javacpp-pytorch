// 探针：跑 ONNX 模型并输出结果，供 Python 侧与 onnxruntime 对比。
//
// 用法：
//   build_proto.sh scripts/onnx_import_run.cpp /tmp/onnx_import_run
//   /tmp/onnx_import_run <model.onnx> <in1.npy> [in2.npy ...] --out <out1.npy> [out2.npy ...]
//
// 输入是 int64/int32/float32 的 .npy（简单格式：magic + header + 连续数据）。
#include "onnx_import_impl.h"

#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

// ---- 极简 .npy 读写（只支持 C 连续、单 dtype）----
static std::string read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void write_npy(const std::string& path, const at::Tensor& t) {
    // ★ 必须 contiguous ★
    // aten::slice 等算子产出的张量是非连续的（stride 与 shape 不匹配，
    // 但与原张量共享 storage）。直接按内存连续写会写出 storage 的前 N 个
    // 元素而非张量的逻辑顺序，导致写出的 npy 与实际内容不一致。
    at::Tensor c = t.contiguous();
    // header: \x93NUMPY\x01\x00 + hlen(2) + "{'descr': '<f4'|'<i8', 'fortran_order': False, 'shape': (...), }"
    std::string shape_str;
    for (int64_t i = 0; i < c.dim(); i++) {
        shape_str += (i ? ", " : "") + std::to_string(c.size(i));
    }
    // numpy 的 header 要求 1 维形状写成 (4,)，否则解析报错。
    if (c.dim() == 1) shape_str += ",";
    else if (c.dim() == 0) shape_str = "";
    std::string descr;
    switch (c.scalar_type()) {
        case at::kLong: descr = "<i8"; break;
        case at::kInt:  descr = "<i4"; break;
        case at::kShort: descr = "<i2"; break;
        case at::kChar: descr = "<i1"; break;
        case at::kByte: descr = "<u1"; break;
        case at::kBool: descr = "|b1"; break;
        case at::kDouble: descr = "<f8"; break;
        case at::kHalf: descr = "<f2"; break;
        default: descr = "<f4"; break;
    }
    std::string dict = "{'descr': '" + descr +
                       "', 'fortran_order': False, 'shape': (" + shape_str +
                       "), }";
    // 补齐到 64 字节对齐
    size_t total = 10 + dict.size() + 1;
    size_t pad = (64 - (total % 64)) % 64;
    std::string padded = dict + std::string(pad, ' ') + "\n";

    std::ofstream f(path, std::ios::binary);
    f.write("\x93NUMPY", 6);
    char ver[2] = {1, 0};
    f.write(ver, 2);
    uint16_t hlen = static_cast<uint16_t>(padded.size());
    f.write(reinterpret_cast<char*>(&hlen), 2);
    f.write(padded.data(), padded.size());
    f.write(reinterpret_cast<const char*>(c.data_ptr()),
            c.numel() * c.element_size());
}

// 解析 npy：返回 dtype 字符与数据指针
struct NpyData {
    bool is_float = false;
    bool is_int32 = false;
    std::vector<int64_t> shape;
    std::vector<char> raw;
};

static NpyData read_npy(const std::string& path) {
    NpyData out;
    std::string buf = read_file(path);
    if (buf.size() < 10) throw std::runtime_error("npy 太短");
    // 跳过 magic(6) + ver(2)
    uint16_t hlen;
    std::memcpy(&hlen, buf.data() + 8, 2);
    size_t hstart = 10;
    std::string header = buf.substr(hstart, hlen);
    out.is_float = header.find("'<f4'") != std::string::npos ||
                   header.find("\"<f4\"") != std::string::npos;
    out.is_int32 = header.find("'<i4'") != std::string::npos ||
                   header.find("\"<i4\"") != std::string::npos;
    // 找 shape
    size_t sp = header.find("'shape':");
    if (sp == std::string::npos) sp = header.find("\"shape\":");
    if (sp != std::string::npos) {
        size_t lb = header.find('(', sp);
        size_t rb = header.find(')', lb);
        std::string nums = header.substr(lb + 1, rb - lb - 1);
        std::string cur;
        for (char c : nums) {
            if (isdigit(c)) {
                cur += c;
            } else if (!cur.empty()) {
                out.shape.push_back(std::stoll(cur));
                cur.clear();
            }
        }
        if (!cur.empty()) out.shape.push_back(std::stoll(cur));
    }
    out.raw.assign(buf.begin() + hstart + hlen, buf.end());
    return out;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "用法: onnx_import_run <model.onnx> <in.npy> [in.npy ...] "
                     "--out <out.npy> [out.npy ...]\n";
        return 2;
    }
    try {
        bool debug_inter = (std::getenv("ONNX_DEBUG_INTERMEDIATES") != nullptr);
        std::vector<std::string> inter_names;

        // 收集输入：argv[2] 是模型，其后到 "--out" 之间都是输入 npy。
        std::vector<at::Tensor> inputs;
        std::vector<std::string> out_paths;
        int i = 2;
        for (; i < argc; i++) {
            if (std::string(argv[i]) == "--out") { i++; break; }
            NpyData in = read_npy(argv[i]);
            std::vector<int64_t> dims = in.shape;
            if (dims.empty()) dims.push_back(1);
            at::ScalarType dt = in.is_float ? at::kFloat
                             : in.is_int32 ? at::kInt
                                           : at::kLong;
            at::Tensor t = at::empty(dims, dt);
            std::memcpy(t.data_ptr(), in.raw.data(), in.raw.size());
            inputs.push_back(t);
        }
        for (; i < argc; i++) out_paths.push_back(argv[i]);

        // ★ 必须在读完输入之后再建图 ★
        //
        // 原因：libtorch 的 JIT 执行器会把「图的输入类型」和「实际传入的
        // 张量」做一次形状核对；如果建图时还没有输入，形状信息缺失，
        // aten::slice 之类的算子会按错误的维度解释输入。
        torch::jit::Module m = torch::onnx::load_onnx_module(argv[1]);
        if (debug_inter) {
            torch::jit::Module m2 = torch::onnx::load_onnx_module_with_intermediates(
                argv[1], &inter_names);
            m = std::move(m2);
            // 把中间张量的名字写到 stderr，Python 侧据此对齐。
            for (const std::string& n : inter_names) {
                std::cerr << "INTER\t" << n << std::endl;
            }
        }

        auto out = torch::onnx::run_onnx_module(m, inputs);
        {
            std::vector<c10::IValue> a1;
            for (auto& tt : inputs) a1.push_back(c10::IValue(tt));
            std::vector<c10::IValue> a2;
            for (auto& tt : inputs) a2.emplace_back(tt);
            std::cerr << "[run_onnx_module]\n" << out.toTensor() << std::endl;
            std::cerr << "[A push_back(IValue(tt))]\n"
                      << m.get_method("forward")(a1).toTensor() << std::endl;
            std::cerr << "[B emplace_back(tt)]\n"
                      << m.get_method("forward")(a2).toTensor() << std::endl;
        }

        // 可能是单个张量，也可能是 tuple（多输出模型）。
        std::vector<at::Tensor> outs;
        if (out.isTensor()) {
            outs.push_back(out.toTensor());
        } else if (out.isTuple()) {
            for (auto& e : out.toTuple()->elements()) {
                outs.push_back(e.toTensor());
            }
        } else {
            throw std::runtime_error("输出既不是张量也不是 tuple");
        }
        for (size_t k = 0; k < outs.size(); k++) {
            const std::string& p =
                (k < out_paths.size()) ? out_paths[k]
                                       : (out_paths.empty()
                                              ? std::string("/tmp/onnx_out.npy")
                                              : out_paths.back());
            write_npy(p, outs[k]);
            std::cout << "[OK] 输出[" << k << "] 形状 " << outs[k].sizes()
                      << std::endl;
        }
    } catch (const std::exception& e) {
        std::cout << "[失败] " << e.what() << std::endl;
        // 调试：把图 dump 出来，方便定位是哪个节点出错。
        if (std::getenv("ONNX_DUMP_GRAPH")) {
            try {
                auto m = torch::onnx::load_onnx_module(argv[1]);
                std::cout << m.get_method("forward").graph() << std::endl;
            } catch (...) {
            }
        }
        return 1;
    }
    return 0;
}
