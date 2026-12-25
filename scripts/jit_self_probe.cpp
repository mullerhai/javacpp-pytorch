// 探索：用 SimpleSelf + CompilationUnit::define 编译类式 TorchScript 源码。
#include <torch/script.h>
#include <torch/nn.h>

#include <torch/csrc/jit/frontend/parser.h>
#include <torch/csrc/jit/frontend/resolver.h>
#include <torch/csrc/jit/frontend/sugared_value.h>
#include <torch/csrc/jit/frontend/tree_views.h>
#include <torch/csrc/jit/api/compilation_unit.h>

#include <iostream>
#include <memory>
#include <string>

static void try_self(const std::string& label, const std::string& src,
                     const std::string& class_name) {
    std::cout << "\n---- " << label << " ----\n";
    try {
        auto cu = std::make_shared<torch::jit::CompilationUnit>();

        // 先建一个 ClassType，让 SimpleSelf 指向它。
        auto type = c10::ClassType::create(
            c10::QualifiedName(class_name), cu, /*is_module=*/true);

        torch::jit::SimpleSelf self(type);
        auto fns = cu->define(
            std::nullopt,
            src,
            torch::jit::nativeResolver(),
            &self);
        std::cout << "  define 成功，函数数 = " << fns.size() << "\n";
        for (auto* f : fns) {
            std::cout << "    " << f->qualname().qualifiedName() << "\n";
        }
        for (auto* f : fns) {
            type->addMethod(f);
        }
        std::cout << "  方法已加入 class type\n";

        torch::jit::Module m(cu, type);
        try {
            torch::jit::Stack stack;
            auto obj = m.create_class(c10::QualifiedName(class_name), stack);
            std::cout << "  实例创建成功\n";
        } catch (const std::exception& e) {
            std::string msg = e.what();
            size_t p = msg.find("\nframe #0");
            if (p != std::string::npos) msg = msg.substr(0, p);
            std::cout << "  实例创建失败: " << msg << "\n";
        }
        try {
            auto g = m.get_method("forward").graph();
            std::cout << "  forward 图:\n" << g->toString() << "\n";
        } catch (const std::exception& e) {
            std::string msg = e.what();
            size_t p = msg.find("\nframe #0");
            if (p != std::string::npos) msg = msg.substr(0, p);
            std::cout << "  取 forward 失败: " << msg << "\n";
        }
    } catch (const std::exception& e) {
        std::string msg = e.what();
        size_t p = msg.find("\nframe #0");
        if (p != std::string::npos) msg = msg.substr(0, p);
        std::cout << "  失败: " << msg << "\n";
    }
}

int main() {
    try_self("A. 函数式 forward",
        "def forward(self, x: Tensor) -> Tensor:\n"
        "    return torch.relu(x)\n", "A");

    try_self("B. 类式 + __init__ 赋子模块",
        "class SimpleNet(torch.nn.Module):\n"
        "    def __init__(self) -> None:\n"
        "        super(SimpleNet, self).__init__()\n"
        "        self.fc = torch.nn.Linear(8, 4)\n"
        "    def forward(self, x: Tensor) -> Tensor:\n"
        "        return self.fc(x)\n", "SimpleNet");

    try_self("C. 类式 + 两个子模块",
        "class TwoNet(torch.nn.Module):\n"
        "    def __init__(self) -> None:\n"
        "        super(TwoNet, self).__init__()\n"
        "        self.fc = torch.nn.Linear(8, 4)\n"
        "        self.act = torch.nn.ReLU()\n"
        "    def forward(self, x: Tensor) -> Tensor:\n"
        "        return self.act(self.fc(x))\n", "TwoNet");

    return 0;
}
