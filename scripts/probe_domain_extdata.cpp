/*
 * 探针 2：验证两件事
 *   Q-A) libtorch 的 export_onnx() 能不能发出 **com.microsoft 域**的节点
 *        （MatMulNBits 是 contrib 算子，不在默认域；还要看有没有
 *         opset_import(com.microsoft, 1)）
 *   Q-B) use_external_data_format=true 时，落盘的文件叫什么、
 *        proto 里 external_data 的 location 长什么样、有没有 offset/length
 */
#include "onnx_export_impl.h"

#include <cstdio>
#include <iostream>
#include <string>
#include <sys/stat.h>

using namespace torch::onnx;

static bool exists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0;
}

int main(int argc, char** argv) {
    std::string base = argc > 1 ? argv[1] : "/tmp/extdata/probe2";
    ::mkdir("/tmp/extdata", 0755);

    const int64_t K = 64, N = 8;
    const int64_t k_blocks = K / 32;

    // 直接手搭一个「com.microsoft::MatMulNBits」图：
    //   x[M,K] -- MatMulNBits(com.microsoft) --> y[M,N]
    auto g = std::make_shared<torch::jit::Graph>();
    torch::jit::Value* xv = g->addInput("x");
    xv->setType(c10::TensorType::create(
        at::kFloat, at::Device(at::kCPU), /*rank=*/2, /*requires_grad=*/false));

    auto add_const = [&](const std::string& name, const at::Tensor& t) -> torch::jit::Value* {
        auto* c = g->create(torch::jit::prim::Constant);
        c->t_(c10::attr::value, t);
        g->block()->appendNode(c);
        return c->output();
    };
    torch::jit::Value* qv = add_const("w_q4", at::zeros({N, k_blocks, 16}, at::kByte));
    torch::jit::Value* sv = add_const("w_scales", at::ones({N * k_blocks}, at::kFloat));

    auto* nb = g->create(
        c10::Symbol::fromQualString("com.microsoft::MatMulNBits"),
        {xv, qv, sv}, 1);
    nb->i_(torch::onnx::detail::onnx_attr("K"), (int64_t)K);
    nb->i_(torch::onnx::detail::onnx_attr("N"), (int64_t)N);
    nb->i_(torch::onnx::detail::onnx_attr("bits"), (int64_t)4);
    nb->i_(torch::onnx::detail::onnx_attr("block_size"), (int64_t)32);
    g->block()->appendNode(nb);
    g->registerOutput(nb->output());
    nb->output()->setDebugName("y");

    std::map<std::string, at::Tensor> inits;
    inits["w_q4"] = at::zeros({N, k_blocks, 16}, at::kByte);
    inits["w_scales"] = at::ones({N * k_blocks}, at::kFloat);

    std::map<std::string, int> custom_opsets;
    custom_opsets["com.microsoft"] = 1;

    auto result = torch::jit::export_onnx(
        g, inits, 17, {},
        /*defer_weight_export=*/false,
        torch::onnx::OperatorExportTypes::ONNX,
        /*strip_doc_string=*/true,
        /*keep_initializers_as_inputs=*/false,
        custom_opsets,
        /*add_node_names=*/true,
        /*use_external_data_format=*/true,
        /*onnx_file_path=*/base + ".onnx",
        {});
    auto proto = std::get<0>(result);
    std::string bytes = proto->SerializeAsString();
    std::cout << "proto bytes=" << bytes.size() << std::endl;

    {
        FILE* f = ::fopen((base + ".proto").c_str(), "wb");
        ::fwrite(bytes.data(), 1, bytes.size(), f);
        ::fclose(f);
    }
    std::cout << "exists " << base << ".onnx = " << exists(base + ".onnx") << std::endl;
    return 0;
}
