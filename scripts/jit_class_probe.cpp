// 探索 libtorch C++ 前端（Parser::parseClass）对类式 TorchScript 源码的接受度。
#include <torch/script.h>
#include <torch/nn.h>

#include <torch/csrc/jit/frontend/parser.h>
#include <torch/csrc/jit/frontend/resolver.h>
#include <torch/csrc/jit/frontend/tree_views.h>
#include <torch/csrc/jit/api/compilation_unit.h>

#include <iostream>
#include <memory>
#include <string>
#include <vector>

static void try_class(const std::string& label, const std::string& src,
                      const std::string& class_name) {
    std::cout << "\n---- " << label << " ----\n";
    try {
        auto source = std::make_shared<torch::jit::Source>(src, "test.py");
        torch::jit::Parser parser(source);
        torch::jit::ClassDef classDef(parser.parseClass());

        auto cu = std::make_shared<torch::jit::CompilationUnit>();
        cu->define_interface(
            c10::QualifiedName(class_name), classDef,
            torch::jit::nativeResolver(), /*is_module=*/true);

        auto type = cu->get_class(c10::QualifiedName(class_name));
        if (!type) { std::cout << "  失败: get_class 返回 null\n"; return; }
        torch::jit::Module m(cu, type);
        std::cout << "  解析成功\n";

        try {
            torch::jit::Stack stack;
            auto obj = m.create_class(c10::QualifiedName(class_name), stack);
            std::cout << "  实例创建成功\n";
        } catch (const std::exception& e) {
            std::cout << "  实例创建失败: " << e.what() << "\n";
        }
        try {
            auto g = m.get_method("forward").graph();
            std::cout << "  forward 图:\n" << g->toString() << "\n";
        } catch (const std::exception& e) {
            std::cout << "  取 forward 失败: " << e.what() << "\n";
        }
    } catch (const std::exception& e) {
        std::string msg = e.what();
        // 只取第一段错误信息
        size_t p = msg.find("\nframe #0");
        if (p != std::string::npos) msg = msg.substr(0, p);
        std::cout << "  失败: " << msg << "\n";
    }
}

int main() {
    try_class("A. 只有 forward（无属性）",
        "class A(torch.nn.Module):\n"
        "    def forward(self, x: Tensor) -> Tensor:\n"
        "        return torch.relu(x)\n", "A");

    try_class("B. 有 __init__ 但无属性赋值",
        "class B(torch.nn.Module):\n"
        "    def __init__(self) -> None:\n"
        "        super(B, self).__init__()\n"
        "    def forward(self, x: Tensor) -> Tensor:\n"
        "        return torch.relu(x)\n", "B");

    try_class("C. __init__ 里赋一个子模块",
        "class C(torch.nn.Module):\n"
        "    def __init__(self) -> None:\n"
        "        super(C, self).__init__()\n"
        "        self.fc = torch.nn.Linear(8, 4)\n"
        "    def forward(self, x: Tensor) -> Tensor:\n"
        "        return self.fc(x)\n", "C");

    try_class("D. 属性用注解声明类型",
        "class D(torch.nn.Module):\n"
        "    fc: torch.nn.Linear\n"
        "    def __init__(self) -> None:\n"
        "        super(D, self).__init__()\n"
        "        self.fc = torch.nn.Linear(8, 4)\n"
        "    def forward(self, x: Tensor) -> Tensor:\n"
        "        return self.fc(x)\n", "D");

    try_class("E. forward 无返回注解",
        "class E(torch.nn.Module):\n"
        "    def forward(self, x: Tensor):\n"
        "        return torch.relu(x)\n", "E");

    return 0;
}
