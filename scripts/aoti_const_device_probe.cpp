// 图常量设备迁移的诊断程序。
//
// 目的：验证 AOTI 导出器里的「把图里的 prim::Constant 搬到目标设备」
// 这一步到底有没有生效 —— 打印每个图常量节点的原始设备 / 迁移后设备。
//
// 用法: aoti_const_device_probe <cpu|mps|cuda|xpu>
#include "aoti_export_impl.h"
#include "jit_module_from_graph.h"

#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/ir/ir.h>

#include <sys/stat.h>

#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace {

const char* dev_name(at::DeviceType t) {
    switch (t) {
        case at::kCPU: return "cpu";
        case at::kMPS: return "mps";
        case at::kCUDA: return "cuda";
        case at::kXPU: return "xpu";
        default: return "other";
    }
}

// 造一个带权重的模型：forward(x) = relu(x @ W^T)
torch::jit::Module build_model(int64_t in_dim, int64_t out_dim,
                               at::DeviceType device) {
    auto opts = at::TensorOptions().dtype(at::kFloat).device(device);
    at::Tensor weight = at::ones({out_dim, in_dim}, opts);
    at::Tensor example = at::zeros({1, in_dim}, opts);

    torch::jit::Stack stack({example});
    auto traced = torch::jit::tracer::trace(
        stack,
        [weight](torch::jit::Stack in) -> torch::jit::Stack {
            auto x = in[0].toTensor();
            auto y = torch::relu(
                torch::matmul(torch::add(torch::mul(x, 2.0), 1.0),
                              torch::t(weight)));
            return torch::jit::Stack({y});
        },
        [](const at::Tensor& v) { return std::string("v"); });
    auto g = traced.first->graph;
    return torch::onnx::detail::build_jit_module_from_graph(
        g, "ProbeModel", /*with_inputs=*/true);
}

void dump_graph_constants(const torch::jit::Module& m, const char* tag) {
    auto g = m.get_method("forward").graph();
    std::printf("[%s] 图里的 prim::Constant 节点:\n", tag);
    size_t n = 0;
    for (auto* node : g->nodes()) {
        if (node->kind() != torch::jit::prim::Constant) continue;
        if (node->outputs().size() != 1) continue;
        auto* val = node->output(0);
        if (val->type()->kind() != c10::TypeKind::TensorType) continue;
        n++;
        // 读法：t()（Tensor 属性）。注意 ival() 对张量常量会抛
        // "required keyword attribute 'value' has the wrong type" ——
        // 张量常量存的是 TensorAttr，不是 IValueAttr。
        std::string viaT = "<读取失败>";
        try {
            at::Tensor t = node->t(c10::Symbol::attr("value"));
            viaT = t.defined()
                ? std::string("tensor on ") + dev_name(t.device().type())
                : "undefined";
        } catch (const std::exception& e) {
            viaT = std::string("异常: ") + e.what();
        }
        std::printf("  #%zu  t(): %s\n", n, viaT.c_str());
    }
    if (n == 0) std::printf("  <没有张量常量节点>\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string dev = argc > 1 ? argv[1] : "cpu";
    at::DeviceType dt = at::kCPU;
    if (dev == "mps") dt = at::kMPS;
    else if (dev == "cuda") dt = at::kCUDA;
    else if (dev == "xpu") dt = at::kXPU;

    std::printf("目标设备: %s\n", dev.c_str());
    std::printf("at::hasMPS=%d at::hasCUDA=%d at::hasXPU=%d\n",
                (int)at::hasMPS(), (int)at::hasCUDA(), (int)at::hasXPU());

    auto m = build_model(4, 2, dt);
    dump_graph_constants(m, "trace 后");

    // 模拟导出器里做的事：module.to()
    torch::aot::detail::move_to_device(m, torch::aot::parse_aot_device(dev));
    dump_graph_constants(m, "module.to() 后");

    // 走一遍真实的导出流程，看生成的 wrapper.cpp 里图常量最终是什么设备。
    //
    // 这是最关键的一步：图常量在 trace 时是 CPU 张量，只有在
    // build_jit_module_from_graph 之后 module.to() 才搬得动。
    {
        aoti_export::Options o;
        o.output_dir = "/tmp/aoti_probe";
        o.model_name = "Probe";
        o.device = dev;
        o.make_pt2 = false;
        o.verbose = true;
        std::string dir = o.output_dir;
        ::mkdir(dir.c_str(), 0755);

        std::vector<uint8_t> ts_bytes, blob;
        std::vector<std::vector<uint8_t>> cdata;
        size_t nout = 0;
        std::string asmSrc;
        std::string cpp = aoti_export::detail::generate_wrapper_cpp(
            m, {at::zeros({1, 4}, at::TensorOptions().dtype(at::kFloat).device(dt))},
            o, ts_bytes, blob, cdata, nout, asmSrc);

        // 在生成的 cpp 里找 CONSTANTS 段，看常量是怎么被引用 / 搬运的。
        size_t pos = cpp.find("aoti_consts[]");
        if (pos != std::string::npos) {
            std::printf("\n[wrapper.cpp] 常量表片段:\n%s\n",
                        cpp.substr(pos, 400).c_str());
        }
    }

    // ---- 关键验证：MPS 张量能不能原样经过 TorchScript 序列化 ----
    //
    // wrapper.so 里跑的是「内嵌的 TorchScript 模块」，它的常量表
    // （CONSTANTS.c0）在运行期直接参与运算。如果序列化把 MPS 张量
    // 降级成 CPU，运行期就会报 "Passed CPU tensor to MPS op"。
    {
        std::printf("\n=== 序列化往返验证 ===\n");
        // (a) module.save() + torch::jit::load()
        std::string path = "/tmp/aoti_probe/roundtrip.pt";
        torch::jit::Module saved = m;
        saved.save(path);
        torch::jit::Module reloaded = torch::jit::load(path);
        dump_graph_constants(reloaded, "save/load 后");

        // (b) 导出器实际用的路径：save_jit_module_to_write_func
        std::string blob;
        torch::jit::save_jit_module_to_write_func(
            m, torch::jit::ExtraFilesMap(),
            /*save_mobile_debug_info=*/false,
            [&blob](const void* data, size_t size) -> size_t {
                blob.append(static_cast<const char*>(data), size);
                return size;
            });
        std::printf("save_jit_module_to_write_func: %zu 字节\n", blob.size());

        std::istringstream ss(blob, std::ios::in | std::ios::out | std::ios::binary);
        torch::jit::Module fromBlob = torch::jit::load(ss);
        dump_graph_constants(fromBlob, "write_func → load 后");
    }

    return 0;
}
