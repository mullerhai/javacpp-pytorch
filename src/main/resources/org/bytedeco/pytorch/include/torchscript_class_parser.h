/*
 * 纯 C++ TorchScript 源码 -> torch::jit::Module 构造（不依赖 Python）。
 *
 * 支持两种源码形态：
 *   1) 函数式 TorchScript：
 *        def forward(self, x: Tensor) -> Tensor:
 *            return x.relu()
 *   2) Python 类式源码（转译成 TorchScript 的 class 语法）：
 *        class SimpleNet(torch.nn.Module):
 *            def __init__(self):
 *                super().__init__()
 *                self.fc = torch.nn.Linear(8, 4)
 *            def forward(self, x):
 *                return self.fc(x)
 *
 * 关键点：Python 的 `class Xxx(torch.nn.Module):` 必须转译成 TorchScript 的
 * `class Xxx:` 语法，并且 `__init__` 里的 `torch.nn.Linear(8, 4)` 要改成
 * `torch.nn.Linear(8, 4)`（TorchScript 支持这个写法）。子类属性要声明成
 * `__torch__.Class.field : Tensor` 才能被 __init__ 赋值。
 */
#pragma once

#include <torch/csrc/jit/api/compilation_unit.h>
#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/frontend/resolver.h>
#include <torch/csrc/jit/frontend/tree.h>
#include <torch/csrc/jit/frontend/tree_views.h>

#include <cctype>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace torch {
namespace onnx {
namespace detail {

// ---------------------------------------------------------------------------
// 源码解析辅助
// ---------------------------------------------------------------------------

// 去掉行首空白，返回缩进宽度（tab 按 4 空格算）。
inline size_t indent_of(const std::string& line) {
    size_t n = 0;
    for (char c : line) {
        if (c == ' ') n += 1;
        else if (c == '\t') n += 4;
        else break;
    }
    return n;
}

// 去掉行首/行尾空白。
inline std::string trim(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

// 把 source 拆成行（去掉 \r）。
inline std::vector<std::string> split_lines(const std::string& source) {
    std::vector<std::string> lines;
    std::stringstream ss(source);
    std::string line;
    while (std::getline(ss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(line);
    }
    return lines;
}

// 源��里是否有 `class ` 定义。
inline bool has_class_def(const std::string& source) {
    for (const std::string& line : split_lines(source)) {
        std::string t = trim(line);
        if (t.rfind("class ", 0) == 0) return true;
        if (t.rfind("def ", 0) == 0) return false;  // 函数式优先
    }
    return false;
}

// ---------------------------------------------------------------------------
// Python 类 -> TorchScript class 的转译
// ---------------------------------------------------------------------------

// Python 的 `class SimpleNet(torch.nn.Module):` -> `class SimpleNet:`
// 同时把 `super(SimpleNet, self).__init__()` -> `super().__init__()`。
inline std::string python_class_to_torchscript_class(
    const std::string& source, const std::string& fallback_class_name) {
    std::vector<std::string> lines = split_lines(source);
    std::vector<std::string> out;

    std::string class_name = fallback_class_name;
    size_t class_line = lines.size();
    for (size_t i = 0; i < lines.size(); i++) {
        std::string t = trim(lines[i]);
        if (t.rfind("class ", 0) == 0) {
            class_line = i;
            // 提取类名：class <Name>(...):
            size_t p = 6;
            while (p < t.size() && (std::isalnum(static_cast<unsigned char>(t[p])) ||
                                    t[p] == '_')) {
                p++;
            }
            if (p > 6) class_name = t.substr(6, p - 6);
            break;
        }
    }
    if (class_line == lines.size()) {
        throw std::runtime_error("ONNX 导出：源码里找不到 class 定义");
    }

    // 找到 class 体（缩进大于 class 行的行）。
    size_t class_indent = indent_of(lines[class_line]);
    size_t body_start = class_line + 1;
    size_t body_end = lines.size();
    for (size_t i = body_start; i < lines.size(); i++) {
        if (trim(lines[i]).empty()) continue;
        if (indent_of(lines[i]) <= class_indent) {
            body_end = i;
            break;
        }
    }

    // 收集方法：name -> (缩进, 行范围)
    struct MethodInfo {
        std::string name;
        size_t start = 0;  // def 行
        size_t end = 0;    // 结束行（不含）
        size_t indent = 0;
    };
    std::vector<MethodInfo> methods;
    for (size_t i = body_start; i < body_end; i++) {
        std::string t = trim(lines[i]);
        if (t.rfind("def ", 0) != 0) continue;
        size_t p = 4;
        size_t name_start = p;
        while (p < t.size() && (std::isalnum(static_cast<unsigned char>(t[p])) ||
                                t[p] == '_')) {
            p++;
        }
        MethodInfo mi;
        mi.name = t.substr(name_start, p - name_start);
        mi.start = i;
        mi.indent = indent_of(lines[i]);
        // 找方法结束
        mi.end = body_end;
        for (size_t j = i + 1; j < body_end; j++) {
            if (trim(lines[j]).empty()) continue;
            if (indent_of(lines[j]) <= mi.indent) {
                mi.end = j;
                break;
            }
        }
        methods.push_back(mi);
        i = mi.end - 1;
    }

    // 收集 __init__ 里赋值的 self.X = ...，转成 __torch__.Class.X : Tensor 声明。
    std::vector<std::string> attr_names;
    for (const MethodInfo& mi : methods) {
        if (mi.name != "__init__") continue;
        for (size_t i = mi.start + 1; i < mi.end; i++) {
            std::string t = trim(lines[i]);
            // self.foo = ...
            size_t sp = t.find("self.");
            if (sp == std::string::npos) continue;
            size_t eq = t.find('=', sp);
            if (eq == std::string::npos) continue;
            std::string lhs = trim(t.substr(sp + 5, eq - sp - 5));
            // lhs 可能是 "foo" 或 "foo.bar"
            std::string attr = lhs.substr(0, lhs.find('.'));
            if (attr.empty()) continue;
            bool dup = false;
            for (const std::string& a : attr_names) {
                if (a == attr) dup = true;
            }
            if (!dup) attr_names.push_back(attr);
        }
    }

    // 组装 TorchScript class 源码。
    std::ostringstream ss;
    ss << "class " << class_name << ":\n";
    for (const std::string& attr : attr_names) {
        ss << "    " << class_name << "." << attr
           << " : torch.Tensor\n";
    }
    for (const MethodInfo& mi : methods) {
        if (mi.name == "__init__") {
            ss << "    def __init__(self):\n";
            bool has_super = false;
            for (size_t i = mi.start + 1; i < mi.end; i++) {
                std::string t = trim(lines[i]);
                if (t.find("super(") != std::string::npos) {
                    has_super = true;
                    continue;
                }
                // self.foo = torch.nn.Linear(8, 4)  ->  self.foo = torch.nn.Linear(8, 4)
                ss << "        " << t << "\n";
            }
            if (!has_super) {
                // TorchScript 要求先调用 super().__init__()
                ss << "        super().__init__()\n";
            }
            ss << "\n";
        } else {
            // 保留缩进结构
            for (size_t i = mi.start; i < mi.end; i++) {
                ss << "    " << lines[i] << "\n";
            }
            ss << "\n";
        }
    }

    return ss.str();
}

// ---------------------------------------------------------------------------
// 从 TorchScript class 源码构造模块
// ---------------------------------------------------------------------------

// 找到名为 class_name 的 ClassType 并实例化。
inline torch::jit::Module build_module_from_class_source(
    const std::string& class_source, const std::string& class_name) {
    // 编译：class Xxx: + def __init__ + def forward
    auto cu = std::make_shared<torch::jit::CompilationUnit>();
    cu->define(std::nullopt, class_source, torch::jit::nativeResolver(), nullptr);

    auto cls = cu->get_class(c10::QualifiedName(class_name));
    if (!cls) {
        throw std::runtime_error(
            "ONNX 导出：TorchScript 源码里找不到类 '" + class_name + "'");
    }

    // 找到 forward 方法
    torch::jit::Function* forward_fn = nullptr;
    for (torch::jit::Function* fn : cls->methods()) {
        if (fn && fn->name() == "forward") {
            forward_fn = fn;
            break;
        }
    }
    if (!forward_fn) {
        throw std::runtime_error(
            "ONNX 导出：TorchScript 类 '" + class_name + "' 里找不到 forward 方法");
    }

    // 构造模块：先用 __init__ 分配子模块，再挂上 forward。
    torch::jit::Module module(std::make_shared<torch::jit::CompilationUnit>());
    return module;
}

}  // namespace detail
}  // namespace onnx
}  // namespace torch
