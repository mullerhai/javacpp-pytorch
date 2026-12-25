// 探针：验证自研 ONNX→ATen 导入器要用到的 ATen 图构造手法。
//
//   1) prim::Constant(None) + prim::ListConstruct[Optional[Tensor]]
//      -> aten::index（用于 ONNX Gather 的动态形状实现）
//   2) aten::index 的负下标 / 多维下标 / 0 维下标语义
//   3) aten::layer_norm 用 scale 的形状当 normalized_shape
//   4) aten::tile 直接用 ONNX 的 repeats
//   5) aten::to(w, prim::device(x)) 做设备对齐
#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/ir/named_value.h>

#include <iostream>

using namespace torch::jit;

static c10::IValue ilist(const std::vector<int64_t>& v) {
    c10::List<int64_t> l;
    for (auto x : v) l.push_back(x);
    return c10::IValue(l);
}

// 建一个「None」常量（prim::Constant, value=None）。
static Value* make_none(Graph* g) {
    Node* n = g->create(Symbol::prim("Constant"), 1);
    n->ival_(c10::attr::value, c10::IValue());
    n->output()->setType(c10::NoneType::get());
    g->block()->appendNode(n);
    return n->output();
}

// 建一个 List[Optional[Tensor]]。
static Value* make_opt_tensor_list(Graph* g,
                                   const std::vector<Value*>& items) {
    Node* n = g->create(Symbol::prim("ListConstruct"), items, 1);
    g->block()->appendNode(n);
    n->output()->setType(c10::ListType::create(
        c10::OptionalType::create(c10::TensorType::get())));
    return n->output();
}

static Module wrap(std::shared_ptr<Graph> g, const char* name) {
    auto cu = std::make_shared<CompilationUnit>();
    auto fn = cu->create_function(c10::QualifiedName("forward"), g, false);
    auto type = c10::ClassType::create(
        c10::QualifiedName(std::string("__torch__.") + name), cu,
        /*is_module=*/true);
    type->addMethod(fn);
    return Module(cu, type);
}

// 直接跑 CompilationUnit 里的 "forward" 函数（graph 的输入就是形参，
// 没有 self，所以不能用 Module::forward —— 它会多传一个 self）。
static at::Tensor run_forward(const std::shared_ptr<Graph>& g,
                              const std::vector<at::Tensor>& ts) {
    auto cu = std::make_shared<CompilationUnit>();
    cu->create_function(c10::QualifiedName("forward"), g, false);
    std::vector<IValue> args;
    for (const auto& t : ts) args.push_back(t);
    auto fn = cu->get_function(c10::QualifiedName("forward"))({args.begin(), args.end()});
    return fn.toTensor();
}

int main() {
    // ---- 1) aten::index：x[None, idx] ----
    try {
        auto g = std::make_shared<Graph>();
        Value* x = g->addInput("x");
        x->setType(c10::TensorType::createContiguous(
            at::kFloat, c10::Device(c10::kCPU), {2, 3, 4}));
        Value* idx = g->addInput("idx");
        idx->setType(c10::TensorType::createContiguous(
            at::kLong, c10::Device(c10::kCPU), {2, 2}));
        std::vector<Value*> items = {make_none(g.get()), idx};
        Value* lst = make_opt_tensor_list(g.get(), items);
        Value* out = g->insert(Symbol::aten("index"), {x, lst});
        g->registerOutput(out);
        std::cout << "--- index graph ---" << std::endl << g->toString()
                  << std::endl;
        auto xt = at::arange(24, at::TensorOptions().dtype(at::kFloat))
                      .reshape({2, 3, 4});
        auto it = at::tensor(std::vector<int64_t>{0, 1, 2, 0},
                             at::TensorOptions().dtype(at::kLong))
                       .reshape({2, 2});
        auto r = run_forward(g, {xt, it});
        std::cout << "index out shape: " << r.sizes()
                  << "  (expect [2, 2, 2, 4])" << std::endl;
    } catch (const std::exception& e) {
        std::cout << "FAIL index: " << e.what() << std::endl;
    }

    // ---- 2) 负下标 ----
    try {
        auto g = std::make_shared<Graph>();
        Value* x = g->addInput("x");
        x->setType(c10::TensorType::createContiguous(
            at::kFloat, c10::Device(c10::kCPU), {2, 3, 4}));
        Value* idx = g->addInput("idx");
        idx->setType(c10::TensorType::createContiguous(
            at::kLong, c10::Device(c10::kCPU), {2, 2}));
        std::vector<Value*> items = {make_none(g.get()), idx};
        Value* lst = make_opt_tensor_list(g.get(), items);
        Value* out = g->insert(Symbol::aten("index"), {x, lst});
        g->registerOutput(out);
        auto xt = at::arange(24, at::TensorOptions().dtype(at::kFloat))
                      .reshape({2, 3, 4});
        auto it = at::tensor(std::vector<int64_t>{-1, 1, -2, 0},
                             at::TensorOptions().dtype(at::kLong))
                       .reshape({2, 2});
        auto r = run_forward(g, {xt, it});
        std::cout << "neg index out shape: " << r.sizes()
                  << "  (expect [2, 2, 2, 4])" << std::endl;
    } catch (const std::exception& e) {
        std::cout << "FAIL neg index: " << e.what() << std::endl;
    }

    // ---- 3) 0 维下标（ONNX Gather 的标量 indices） ----
    try {
        auto g = std::make_shared<Graph>();
        Value* x = g->addInput("x");
        x->setType(c10::TensorType::createContiguous(
            at::kFloat, c10::Device(c10::kCPU), {2, 3, 4}));
        Value* idx = g->addInput("idx");
        idx->setType(c10::TensorType::createContiguous(
            at::kLong, c10::Device(c10::kCPU), {}));
        std::vector<Value*> items = {make_none(g.get()), idx};
        Value* lst = make_opt_tensor_list(g.get(), items);
        Value* out = g->insert(Symbol::aten("index"), {x, lst});
        g->registerOutput(out);
        auto xt = at::arange(24, at::TensorOptions().dtype(at::kFloat))
                      .reshape({2, 3, 4});
        auto it = at::tensor(1, at::TensorOptions().dtype(at::kLong));
        auto r = run_forward(g, {xt, it});
        std::cout << "scalar index out shape: " << r.sizes()
                  << "  (expect [2, 4])" << std::endl;
    } catch (const std::exception& e) {
        std::cout << "FAIL scalar index: " << e.what() << std::endl;
    }

    // ---- 4) layer_norm：normalized_shape 取 scale 的形状 ----
    try {
        auto g = std::make_shared<Graph>();
        Value* x = g->addInput("x");
        x->setType(c10::TensorType::createContiguous(
            at::kFloat, c10::Device(c10::kCPU), {2, 5, 8}));
        Value* w = g->addInput("w");
        w->setType(c10::TensorType::createContiguous(
            at::kFloat, c10::Device(c10::kCPU), {8}));
        Value* out = g->insert(Symbol::aten("layer_norm"),
                               {x, ilist({8}), NamedValue(w),
                                NamedValue(c10::IValue()), 1e-5});
        g->registerOutput(out);
        auto r = run_forward(g, {at::randn({2, 5, 8}), at::ones({8})});
        std::cout << "layer_norm out shape: " << r.sizes()
                  << "  (expect [2, 5, 8])" << std::endl;
    } catch (const std::exception& e) {
        std::cout << "FAIL layer_norm: " << e.what() << std::endl;
    }

    // ---- 5) tile：直接用 ONNX 的 repeats ----
    try {
        auto g = std::make_shared<Graph>();
        Value* x = g->addInput("x");
        x->setType(c10::TensorType::createContiguous(
            at::kFloat, c10::Device(c10::kCPU), {2, 3, 4}));
        Value* out = g->insert(Symbol::aten("tile"), {x, ilist({1, 8, 1})});
        g->registerOutput(out);
        auto r = run_forward(g, {at::randn({2, 3, 4})});
        std::cout << "tile out shape: " << r.sizes()
                  << "  (expect [2, 24, 4])" << std::endl;
    } catch (const std::exception& e) {
        std::cout << "FAIL tile: " << e.what() << std::endl;
    }

    // ---- 6) 设备对齐：aten::to(w, prim::device(x)) ----
    try {
        auto g = std::make_shared<Graph>();
        Value* x = g->addInput("x");
        x->setType(c10::TensorType::createContiguous(
            at::kFloat, c10::Device(c10::kCPU), {2, 2}));
        Value* w = g->addInput("w");
        w->setType(c10::TensorType::createContiguous(
            at::kFloat, c10::Device(c10::kCPU), {2, 2}));
        // prim::device(x)
        Node* dev = g->create(Symbol::prim("device"), {x}, 1);
        dev->output()->setType(c10::DeviceObjType::get());
        g->block()->appendNode(dev);
        Value* out = g->insert(Symbol::aten("to"), {w, dev->output()});
        g->registerOutput(out);
        std::cout << "--- to-device graph ---" << std::endl
                  << g->toString() << std::endl;
        auto r = run_forward(g, {at::randn({2, 2}), at::randn({2, 2})});
        std::cout << "to-device out device: " << r.device() << std::endl;
    } catch (const std::exception& e) {
        std::cout << "FAIL to-device: " << e.what() << std::endl;
    }

    return 0;
}
