// 探索：用 CompilationUnit::define(prefix, source, resolver, self) 编译类式源码。
#include <torch/script.h>
#include <torch/nn.h>

#include <torch/csrc/jit/frontend/parser.h>
#include <torch/csrc/jit/frontend/resolver.h>
#include <torch/csrc/jit/frontend/tree_views.h>
#include <torch/csrc/jit/api/compilation_unit.h>

#include <iostream>
#include <memory>
#include <string>

static void try_define(const std::string& label, const std::string& src) {
    std::cout << "\n---- " << label << " ----\n";
    try {
        auto cu = std::make_shared<torch::jit::CompilationUnit>();
        // define(prefix, source, resolver, self)
        auto fns = cu->define(
            std::nullopt,
            src,
            torch::jit::nativeResolver(),
            nullptr);
        std::cout << "  define 成功，函数数 = " << fns.size() << "\n";
        for (auto* f : fns) {
            std::cout << "    " << f->qualname().qualifiedName() << "\n";
        }
    } catch (const std::exception& e) {
        std::string msg = e.what();
        size_t p = msg.find("\nframe #0");
        if (p != std::string::npos) msg = msg.substr(0, p);
        std::cout << "  失败: " << msg << "\n";
    }
}

int main() {
    try_define("A. 函数式",
        "def forward(self, x: Tensor) -> Tensor:\n"
        "    return torch.relu(x)\n");

    try_define("B. 类式",
        "class SimpleNet(torch.nn.Module):\n"
        "    def __init__(self) -> None:\n"
        "        super(SimpleNet, self).__init__()\n"
        "        self.fc = torch.nn.Linear(8, 4)\n"
        "    def forward(self, x: Tensor) -> Tensor:\n"
        "        return self.fc(x)\n");

    try_define("C. 类式 + ClassDef create",
        "class SimpleNet(torch.nn.Module):\n"
        "    def forward(self, x: Tensor) -> Tensor:\n"
        "        return torch.relu(x)\n");

    return 0;
}
