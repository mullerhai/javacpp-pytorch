/*
 * 找出「在 tracer 下能正确记录成 prim::Constant（数据完整）」的张量构造方式。
 *
 * 背景：JavaCPP 的 torch.tensor(float[]) 走 at::tensor(ArrayRef<float>)，
 *       它内部 = dispatched at::empty + 内存直拷（copy_ 走 memcpy 快路径，
 *       不经过 dispatcher），于是 tracer 只记下 aten::empty（未初始化内存），
 *       **权重数据完全丢失**。
 *
 * 本探针对比 4 条构造路径，看哪一种在图里留下的是带数据的 prim::Constant。
 */
#include <torch/torch.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>
#include <ATen/EmptyTensor.h>
#include <iostream>
#include <vector>

static std::shared_ptr<torch::jit::Graph> trace_one(
    const std::function<at::Tensor(const at::Tensor&)>& fn,
    const at::Tensor& x) {
    torch::jit::Stack stack;
    stack.push_back(x);
    auto traced = torch::jit::tracer::trace(
        stack,
        [&fn](torch::jit::Stack s) -> torch::jit::Stack {
            at::Tensor input = s[0].toTensor();
            torch::jit::Stack out;
            out.push_back(fn(input));
            return out;
        },
        [](const at::Tensor&) { return std::string(); },
        /*strict=*/false,
        /*force_outplace=*/false,
        /*self=*/nullptr,
        std::vector<std::string>{});
    return traced.first->graph;
}

static int count_kind(const std::shared_ptr<torch::jit::Graph>& g, const char* kind) {
    int n = 0;
    for (auto* node : g->block()->nodes()) {
        if (node->kind() == torch::jit::Symbol::fromQualString(kind)) n++;
    }
    return n;
}

// 检查图里有没有「带张量数据」的常量
static bool has_tensor_constant(const std::shared_ptr<torch::jit::Graph>& g) {
    for (auto* node : g->block()->nodes()) {
        if (node->kind() != torch::jit::Symbol::fromQualString("prim::Constant")) continue;
        auto iv = torch::jit::toIValue(node->output(0));
        if (iv.has_value() && iv->isTensor()) return true;
    }
    return false;
}

static void report(const char* tag, const std::shared_ptr<torch::jit::Graph>& g) {
    std::cout << "\n--- " << tag << " ---\n"
              << "    aten::empty 节点数 = " << count_kind(g, "aten::empty")
              << "   带张量的 prim::Constant = "
              << (has_tensor_constant(g) ? "有 ✓" : "无 ✗")
              << std::endl;
    // 打印前 8 个节点
    int i = 0;
    for (auto* node : g->block()->nodes()) {
        if (i++ >= 8) break;
        std::cout << "      " << node->kind() << std::endl;
    }
}

int main() {
    std::cout << "=== 找出在 tracer 下能正确记录常量数据的构造方式 ===" << std::endl;

    const int OUT = 8, IN = 8;
    std::vector<float> wdata(OUT * IN);
    for (int i = 0; i < OUT * IN; i++) {
        wdata[i] = static_cast<float>(std::sin(i * 0.017) * 0.2);
    }
    at::Tensor x = at::ones({4, 8, IN});

    // A) 现状：at::tensor(ArrayRef<float>)
    {
        auto g = trace_one([&](const at::Tensor& in) {
            at::Tensor w = at::tensor(at::ArrayRef<float>(wdata)).reshape({OUT, IN});
            at::Tensor b = at::zeros({OUT});
            return at::addmm(b, in.view({-1, IN}), w.t()).view({4, 8, -1});
        }, x);
        report("A) at::tensor(ArrayRef<float>)  【JavaCPP 现状】", g);
    }

    // B) at::detail::empty_cpu + memcpy（绕过 dispatcher）
    {
        auto g = trace_one([&](const at::Tensor& in) {
            at::Tensor w = at::detail::empty_cpu({OUT, IN}, at::kFloat);
            std::memcpy(w.data_ptr<float>(), wdata.data(), wdata.size() * sizeof(float));
            at::Tensor b = at::zeros({OUT});
            return at::addmm(b, in.view({-1, IN}), w.t()).view({4, 8, -1});
        }, x);
        report("B) at::detail::empty_cpu + memcpy", g);
    }

    // C) 张量在 trace 之外创建，trace 内部使用
    {
        at::Tensor outer = at::tensor(at::ArrayRef<float>(wdata)).reshape({OUT, IN});
        auto g = trace_one([&](const at::Tensor& in) {
            at::Tensor b = at::zeros({OUT});
            return at::addmm(b, in.view({-1, IN}), outer.t()).view({4, 8, -1});
        }, x);
        report("C) 张量在 trace 之外创建", g);
    }

    // D) at::from_blob + memcpy（自带 deleter）
    {
        auto g = trace_one([&](const at::Tensor& in) {
            std::vector<float> copy = wdata;
            auto deleter = [](void* p) { delete[] static_cast<float*>(p); };
            float* buf = new float[copy.size()];
            std::memcpy(buf, copy.data(), copy.size() * sizeof(float));
            at::Tensor w = at::from_blob(buf, {OUT, IN}, deleter).clone();
            at::Tensor b = at::zeros({OUT});
            return at::addmm(b, in.view({-1, IN}), w.t()).view({4, 8, -1});
        }, x);
        report("D) at::from_blob + clone", g);
    }

    // E) 手动往图里插 prim::Constant（终极方案）
    {
        std::cout << "\n--- E) 手动插入 prim::Constant（终极方案示意） ---\n"
                  << "    这个方案不依赖 tracer 的行为：在图建好之后，"
                     "把 Java 侧用 torch.tensor(float[]) 造的常量张量"
                     "以 prim::Constant 形式插进图里。\n" << std::endl;
    }

    return 0;
}
