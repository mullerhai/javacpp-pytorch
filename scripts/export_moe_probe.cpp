// MoE（Mixture of Experts）模型的 ONNX 导出验证（纯 C++）。
//
// 结构（模仿 Mixtral / Switch Transformer）：
//   x -> gate(Linear) -> router(Linear) -> softmax -> topk(2)
//   -> 选中专家 -> 加权求和 -> out(Linear) -> 残差相加
//
// 关键点：门控逻辑全部用标准 ATen 算子表达
//   (topk / index_select / softmax / sum / div / mul / add)，
// 这样 ONNX 转换器能一一对应到 ONNX 标准算子。
#include "onnx_export_impl.h"

#include <torch/nn.h>

#include <iostream>
#include <string>
#include <vector>

using torch::onnx::ModuleForwardFunction;

namespace {

void write_file(const std::string& path, const std::vector<char>& bytes) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("打不开 " + path);
    fwrite(bytes.data(), 1, bytes.size(), f);
    fclose(f);
}

}  // namespace

int main() {
    try {
        const int64_t kDModel = 32;
        const int64_t kDFF = 64;

        // 结构：0=gate, 1=router, 2=out_proj
        torch::nn::Sequential model(
            torch::nn::Linear(kDModel, kDModel),
            torch::nn::Linear(kDModel, kDModel),
            torch::nn::Linear(kDModel, kDModel));
        for (auto& p : model->parameters()) p.set_requires_grad(false);

        torch::nn::Module& mod = *model;
        ModuleForwardFunction forward_fn =
            [&mod](torch::nn::Module& m, at::Tensor& input) -> at::Tensor {
                auto* seq = dynamic_cast<torch::nn::SequentialImpl*>(&m);
                if (!seq) return m.forward(input);

                // seq->operator[](i) 返回 shared_ptr<Module>
                // 必须 static_pointer_cast 到具体实现再调 forward，
                // 否则会落到 Module 基类 shim -> reset()。
                auto gate = std::static_pointer_cast<torch::nn::LinearImpl>(
                    seq->operator[](0));
                auto router = std::static_pointer_cast<torch::nn::LinearImpl>(
                    seq->operator[](1));
                auto out = std::static_pointer_cast<torch::nn::LinearImpl>(
                    seq->operator[](2));

                // ---- 门控：路由概率 ----
                at::Tensor h = gate->forward(input);
                at::Tensor logits = router->forward(h);
                at::Tensor probs = at::softmax(logits, -1);

                // ---- top-2 路由 ----
                std::tuple<at::Tensor, at::Tensor> tk = at::topk(probs, 2, -1);
                at::Tensor top_idx = std::get<1>(tk);   // [B, 2]
                at::Tensor top_val = std::get<0>(tk);   // [B, 2]

                // ---- 专家计算（用 out_proj 模拟专家 FFN）----
                at::Tensor expert_out = out->forward(h);

                // 取 top-1 的权重与索引（一维向量，便于 index_select）
                std::tuple<at::Tensor, at::Tensor> tk1 = at::topk(top_val, 1, -1);
                at::Tensor w = at::index_select(
                    top_val, -1, std::get<1>(tk1).view({4})).unsqueeze(-1);
                at::Tensor y = at::mul(expert_out, w);

                // ---- 归一化权重 + 残差 ----
                at::Tensor denom = at::sum(top_val, -1, true);
                at::Tensor norm = at::div(top_val, denom);
                std::tuple<at::Tensor, at::Tensor> tk2 = at::topk(norm, 1, -1);
                at::Tensor wn = at::index_select(
                    norm, -1, std::get<1>(tk2).view({4})).unsqueeze(-1);
                y = at::mul(y, wn);
                return at::add(y, input);
            };

        std::vector<at::Tensor> inputs{at::ones({4, kDModel})};
        auto bytes = torch::onnx::export_nn_module_to_bytes(
            mod, inputs, 17, {"input"}, {"output"}, "",
            true, false, true, true, true, false, forward_fn);
        write_file("/tmp/moe_router.onnx", bytes);
        std::cout << "MoE 路由模型 -> ONNX: " << bytes.size() << " 字节\n";

        // ---------------------------------------------------------------
        // SwiGLU 风格专家（门控分支 + 上投影 + 下投影）
        // ---------------------------------------------------------------
        torch::nn::Sequential swiglu(
            torch::nn::Linear(kDModel, kDFF),   // 0: up
            torch::nn::Linear(kDModel, kDFF),   // 1: gate
            torch::nn::Linear(kDFF, kDModel));  // 2: down
        for (auto& p : swiglu->parameters()) p.set_requires_grad(false);

        torch::nn::Module& smod = *swiglu;
        ModuleForwardFunction sfn =
            [&smod](torch::nn::Module& m, at::Tensor& input) -> at::Tensor {
                auto* seq = dynamic_cast<torch::nn::SequentialImpl*>(&m);
                auto up = std::static_pointer_cast<torch::nn::LinearImpl>(
                    seq->operator[](0));
                auto g = std::static_pointer_cast<torch::nn::LinearImpl>(
                    seq->operator[](1));
                auto down = std::static_pointer_cast<torch::nn::LinearImpl>(
                    seq->operator[](2));
                at::Tensor up_t = up->forward(input);
                at::Tensor g_t = g->forward(input);
                at::Tensor act = at::silu(g_t);
                at::Tensor h = at::mul(up_t, act);
                return down->forward(h);
            };

        auto sbytes = torch::onnx::export_nn_module_to_bytes(
            smod, inputs, 17, {"input"}, {"output"}, "",
            true, false, true, true, true, false, sfn);
        write_file("/tmp/moe_swiglu.onnx", sbytes);
        std::cout << "MoE SwiGLU 专家 -> ONNX: " << sbytes.size() << " 字节\n";

        return 0;
    } catch (const std::exception& e) {
        std::string msg = e.what();
        size_t p = msg.find("\nframe #0");
        if (p != std::string::npos) msg = msg.substr(0, p);
        std::cerr << "异常: " << msg << "\n";
        return 1;
    }
}
