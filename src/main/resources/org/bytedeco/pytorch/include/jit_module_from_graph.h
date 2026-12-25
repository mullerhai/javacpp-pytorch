/*
 * 从 trace 出来的 ATen 图构造一个「可被 Python torch.jit.load 读取」的
 * torch::jit::Module（纯 C++，不依赖 Python / libtorch_python）。
 *
 * 为什么需要这个公共实现：
 *   tracer::trace 录出来的图，其第一个输入是真正的张量输入；
 *   但一旦把它挂成 Module 的 forward「方法」，libtorch 调用方法时会
 *   隐式压入 self（模块自身）。如果图 / schema 里没有 self，
 *   Python 端就会报：
 *     "Expected at most 1 argument(s) for operator 'forward',
 *      but received 2 argument(s)"
 *   或者
 *     "Expected a value of type 'Tensor' for argument 'mat1'
 *      but instead found type '__torch__.AOTModule'"
 *
 * 另外 TorchScript 的类名必须是「带包名的限定名」（如 __torch__.Net），
 * 否则 Python 端 torch.jit.load 会报
 *   "Type Net is not supported in the parser"。
 */
#pragma once

#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/ir/constants.h>
#include <torch/csrc/jit/api/module.h>

#include <cctype>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <vector>
#include <optional>
#include <string>
#include <vector>

namespace torch {
namespace onnx {

namespace detail {

/**
 * 把 trace 图里的 {@code aten::t(常量)} / {@code aten::transpose(常量, d0, d1)}
 * 常量折叠掉。
 *
 * <p><b>为什么必须做这件事</b>：torch 的 tracer 在 trace {@code nn.Module} 时
 * 会把权重<b>内联</b>成 {@code prim::Constant} 节点。于是
 * {@code F.linear(x, W, b)} 变成
 * {@code aten::addmm(b_const, x, aten::t(W_const))}。
 *
 * <p>问题出在 TorchScript 的形状传播上：当 {@code aten::t} 的输入是
 * {@code prim::Constant}（而不是模块属性 {@code prim::GetAttr}）时，
 * libtorch 的 shape propagation 会把转置后的形状算错，导致运行期报
 * <pre>
 *   The size of tensor a (8) must match the size of tensor b (16)
 *   at non-singleton dimension 0
 *   The above operation failed shape propagation in this context:
 *     _11 = torch.addmm(CONSTANTS.c9, _3, torch.t(CONSTANTS.c8))
 *     _12 = torch.addmm(CONSTANTS.c11, _1, torch.t(CONSTANTS.c10))
 *     _13 = torch.add(_11, _12)
 * </pre>
 * 同样的图若权重走 {@code prim::GetAttr}（即 {@code torch.jit.script} 的
 * 产物）则完全正常 —— 也就是说这是 libtorch 对「常量上的 t」这一条路径的
 * 形状传播缺陷，与模型本身无关。
 *
 * <p>修法：把 {@code aten::t(constant_tensor)} 折叠成一个新的
 * {@code prim::Constant}（值 = 转置后的张量）。这是纯常量折叠，
 * 数值完全等价，不引入任何新算子；{@code aten::transpose} 走的是
 * 另一条正确的形状传播路径，也可以在同一个位置一起处理。
 */
inline size_t fold_constant_transposes(std::shared_ptr<torch::jit::Graph> graph) {
    if (!graph) return 0;
    size_t folded = 0;

    const torch::jit::Symbol kT = torch::jit::Symbol::fromQualString("aten::t");
    const torch::jit::Symbol kTranspose =
        torch::jit::Symbol::fromQualString("aten::transpose");
    const torch::jit::Symbol kConstant =
        torch::jit::Symbol::fromQualString("prim::Constant");

    // 收集待折叠的节点（遍历期间会 destroy，所以先收集）。
    // Graph 本身没有 blocks() 访问器：顶层块用 graph->nodes()，
    // 子块通过 node->blocks() 递归。
    std::vector<torch::jit::Node*> targets;
    std::function<void(torch::jit::Block*)> scan =
        [&](torch::jit::Block* block) {
            if (block == nullptr) return;
            for (auto* node : block->nodes()) {
                if (node->kind() == kT || node->kind() == kTranspose) {
                    if (!node->inputs().empty()) {
                        torch::jit::Node* src = node->input(0)->node();
                        if (src != nullptr && src->kind() == kConstant) {
                            targets.push_back(node);
                        }
                    }
                }
                for (auto* sub : node->blocks()) scan(sub);
            }
        };
    scan(graph->block());

    for (auto* node : targets) {
        // prim::Constant 的值挂在它的 **output** 上（output 是 IValue 类型），
        // 不是 input。用 torch::jit::toIValue 取出来。
        std::optional<c10::IValue> maybe_iv = torch::jit::toIValue(node->input(0));
        if (!maybe_iv.has_value()) continue;
        c10::IValue iv = *maybe_iv;
        if (!iv.isTensor()) continue;
        at::Tensor t = iv.toTensor();
        if (t.dim() < 2) continue;

        at::Tensor folded_tensor;
        if (node->kind() == kT) {
            folded_tensor = t.t().contiguous();
        } else {
            // aten::transpose(self, dim0, dim1)
            if (node->inputs().size() < 3) continue;
            std::optional<c10::IValue> od0 = torch::jit::toIValue(node->input(1));
            std::optional<c10::IValue> od1 = torch::jit::toIValue(node->input(2));
            if (!od0.has_value() || !od1.has_value()) continue;
            if (!od0->isInt() || !od1->isInt()) continue;
            folded_tensor = t.transpose(od0->toInt(), od1->toInt()).contiguous();
        }

        // 用新的 prim::Constant 替换掉整个 aten::t / aten::transpose 节点。
        // 常量插到被替换节点之前，保证块内的执行顺序正确。
        torch::jit::Value* new_value = nullptr;
        {
            torch::jit::WithInsertPoint guard(node);
            new_value = graph->insertConstant(c10::IValue(folded_tensor));
        }
        if (new_value == nullptr) continue;
        // 关键：**不要**拷贝原 aten::t 节点的输出类型。
        //
        // aten::t 的输出类型标注里存的是「没有转置过的形状」
        // （这正是 libtorch 形状传播算错的地方：t(W[16,8]) 被标成 [16,8]
        //  而不是 [8,16]）。把这个类型抄给新常量，等于把 bug 一起抄走。
        //
        // insertConstant 会根据张量自身的 sizes/dtype 生成正确的类型，
        // 所以这里什么都不用做。
        node->output(0)->replaceAllUsesWith(new_value);
        node->destroy();
        folded++;
    }
    return folded;
}

/**
 * 把图里的 {@code aten::addmm(bias, x, aten::t(W))} 规范化成
 * {@code aten::linear(x, W, bias)}。
 *
 * <p><b>为什么必须做这件事</b>（这是 TorchScript AOT / PT 导出失败的根因）：
 *
 * <p>torch 的 C++ tracer（{@code tracer::trace}）在 trace {@code nn.Module} 时，
 * 由于拿不到「Python 模块的 self 上下文」，会把权重<b>内联</b>成
 * {@code prim::Constant} 节点。于是 {@code F.linear(x, W, b)} 变成
 * {@code aten::addmm(b_const, x, aten::t(W_const))}。
 *
 * <p>而 <b>libtorch 对「权重与偏置都是常量」的 addmm 这一条路径的形状传播
 * 有缺陷</b>：当图里出现两个及以上形状不同的 {@code addmm}
 * （例如 {@code W_in: [16, 8]} 与 {@code W_hid: [16, 16]}）并被逐元素算子合并时，
 * 形状传播会把转置后的形状算错，运行期报：
 * <pre>
 *   The size of tensor a (8) must match the size of tensor b (16)
 *   at non-singleton dimension 0
 *   The above operation failed shape propagation in this context:
 *     _11 = torch.addmm(CONSTANTS.c8, _3, CONSTANTS.c9)
 *     _12 = torch.addmm(CONSTANTS.c10, _1, CONSTANTS.c11)
 *     _13 = torch.add(_11, _12)
 * </pre>
 *
 * <p>精确触发条件（已在 Python 侧逐一验证）：
 * <ul>
 *   <li>weight 与 bias <b>都是</b> {@code prim::Constant} → <b>失败</b>；</li>
 *   <li>只要 weight 或 bias <b>任意一个</b>是 {@code prim::GetAttr}
 *       （即模块属性）→ <b>正常</b>。</li>
 * </ul>
 *
 * <p>这<b>不是</b>模型本身的 bug —— 数值完全正确（关掉形状校验后与 eager
 * 逐位一致），只是 libtorch 的静态形状检查误判。
 *
 * <p>修法：把 {@code addmm(bias, x, t(W))} 规范化成
 * {@code linear(x, W, bias)} —— 也就是 PyTorch 自己 {@code F.linear} 的
 * 原始形态。这条路径的形状传播<b>完全正确</b>（无论权重是常量还是属性），
 * 而且 {@code torch.jit.freeze} 之后依然正确（freeze 不会把它退化回
 * {@code addmm + t(常量)} 的坏形态）。
 *
 * <p>数值上完全等价：
 * {@code linear(x, W, b) == addmm(b, x, W.t())}，且
 * {@code aten::linear} 是标准 ATen 算子，不引入任何自定义算子。
 */
inline size_t canonicalize_linear_pattern(
    std::shared_ptr<torch::jit::Graph> graph) {
    if (!graph) return 0;
    size_t converted = 0;

    const torch::jit::Symbol kAddmm =
        torch::jit::Symbol::fromQualString("aten::addmm");
    const torch::jit::Symbol kT = torch::jit::Symbol::fromQualString("aten::t");
    const torch::jit::Symbol kLinear =
        torch::jit::Symbol::fromQualString("aten::linear");

    // 收集待规范化的 addmm 节点。
    std::vector<torch::jit::Node*> targets;
    for (auto* node : graph->block()->nodes()) {
        if (node->kind() != kAddmm) continue;
        if (node->inputs().size() < 3) continue;
        torch::jit::Node* mat2 = node->input(2)->node();
        if (mat2 == nullptr || mat2->kind() != kT) continue;
        targets.push_back(node);
    }

    for (auto* node : targets) {
        torch::jit::Value* bias = node->input(0);
        torch::jit::Value* mat1 = node->input(1);
        torch::jit::Value* mat2 = node->input(2);
        torch::jit::Node* t_node = mat2->node();
        if (t_node == nullptr || t_node->kind() != kT) continue;
        if (t_node->inputs().empty()) continue;

        // t 的输入就是原始权重 W。
        torch::jit::Value* weight = t_node->input(0);

        // 只有在 bias 也存在（addmm 至少 3 个输入）时才转换。
        // aten::linear(input, weight, bias) 的 bias 可以省略，
        // 但 addmm 必须有 bias，所以这里总是带上。
        torch::jit::Node* lin = nullptr;
        {
            torch::jit::WithInsertPoint guard(node);
            lin = graph->create(kLinear, {mat1, weight, bias});
            // create() 只是建节点，必须 insertNode() 才会挂进图里，
            // 否则节点没有归属，图在 copy / serialize 时会报
            //   "Graph::copy() encountered a use of a value X not in scope"。
            if (lin != nullptr) {
                graph->insertNode(lin);
            }
        }
        if (lin == nullptr) continue;

        node->output(0)->replaceAllUsesWith(lin->output(0));
        node->destroy();

        // t 节点如果已经没有使用者就一并销毁。
        if (!t_node->output(0)->hasUses()) {
            t_node->destroy();
        }
        converted++;
    }
    return converted;
}

// 给类名补上限定名前缀（Python 的 torch.jit.load 需要）。
inline std::string qualify_class_name(const std::string& class_name) {
    if (class_name.find('.') != std::string::npos) return class_name;
    return std::string("__torch__.") + class_name;
}

/**
 * 清理图里<b>已经没有使用者</b>的 {@code prim::Constant} 节点。
 *
 * <p><b>为什么必须有这一步</b>：常量折叠（{@code fold_constant_transposes}）
 * 会把 {@code aten::t(W_const)} 换成一个新的常量（转置后的完整拷贝），
 * 而 {@code canonicalize_linear_pattern} 会把
 * {@code addmm(b, x, t(W))} 换成 {@code linear(x, W, b)}。
 *
 * <p>这两步都会让<b>原来的</b> {@code W_const} 失去使用者，但它<b>不会</b>
 * 自动从图里消失 —— libtorch 的 {@code Graph} 不会自动回收死节点。
 * 结果是同一个权重在图里存了<b>两份</b>：
 * <ol>
 *   <li>原始常量（死节点，但仍在图里）；</li>
 *   <li>折叠后新插入的转置副本（活的）。</li>
 * </ol>
 *
 * <p>对 Qwen2.5-0.5B 这种 tie_word_embeddings 的模型，embed_tokens 会被
 * 存 <b>三</b>份（embedding 查表一份 + lm_head 一份 + 它们各自的转置副本）。
 * 实测图常量 461 个 / 11.24 亿元素，而 checkpoint 只有 290 个张量 /
 * 4.94 亿元素 —— <b>权重被复制了 2.28 倍</b>。
 *
 * <p>后果：
 * <ul>
 *   <li>{@code constants.bin} 变成 2.09 GB（而不是 0.92 GB）；</li>
 *   <li>连同内嵌的 TorchScript 归档一共 4.5 GB，<b>超过 Mach-O 的 4 GB
 *       上限</b>，链接器直接报
 *       {@code ld: section __DATA,__data file end (...) goes past the
 *       segment end (...)}；</li>
 *   <li>导出耗时成倍增加。</li>
 * </ul>
 *
 * <p>修法：把没有使用者的 {@code prim::Constant} 节点销毁掉。
 * 这只影响<b>死代码</b>，不改变图的语义，也不改变任何数值。
 *
 * @return 被清理掉的常量节点数
 */
inline size_t eliminate_dead_constants(std::shared_ptr<torch::jit::Graph> graph) {
    if (!graph) return 0;
    const torch::jit::Symbol kConstant =
        torch::jit::Symbol::fromQualString("prim::Constant");

    // 先收集，再统一销毁 —— 遍历时销毁节点会破坏迭代器。
    std::vector<torch::jit::Node*> dead;
    std::function<void(torch::jit::Block*)> scan =
        [&](torch::jit::Block* block) {
            if (block == nullptr) return;
            for (auto* node : block->nodes()) {
                if (node->kind() == kConstant) {
                    // 常量节点恰好一个输出；没有任何使用者 = 死节点。
                    if (node->outputs().size() == 1 &&
                        !node->output(0)->hasUses()) {
                        dead.push_back(node);
                    }
                }
                for (auto* sub : node->blocks()) scan(sub);
            }
        };
    scan(graph->block());

    size_t removed = 0;
    std::set<torch::jit::Node*> seen;
    for (auto* node : dead) {
        // 去重：同一个节点可能被扫描到多次（嵌套 block）。
        if (!seen.insert(node).second) continue;
        node->destroy();
        removed++;
    }
    return removed;
}

// TorchScript 的图输入名必须是合法标识符。
// tracer 给的是 "0" / "1"，序列化回 TorchScript 源码时会解析失败，
// 这里统一改成 "argument_0" / "argument_1"。
//
// 注意：不能只检查首字符。tracer 的变量名查找函数常给出 "v.1"、
// "v.2" 这种带点的名字（"v" + 序号），点号不是合法标识符字符，
// 序列化出来的 forward schema 会变成
//     def forward(self: __torch__.DemoModel, v.1: Tensor) -> Tensor:
// 而 TorchScript 的 parser 直接报
//     expected ) but found 'number' here
// 从而导致 torch::jit::load 在运行期失败。
// 所以这里逐字符校验：首字符必须是字母或下划线，其余字符必须是
// 字母、数字或下划线。
inline std::string sanitize_argument_name(const std::string& name,
                                           size_t index) {
    auto is_alpha = [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    };
    auto is_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
    auto valid = [&](const std::string& s) {
        if (s.empty()) return false;
        if (!is_alpha(static_cast<unsigned char>(s[0])) && s[0] != '_') {
            return false;
        }
        for (size_t i = 1; i < s.size(); i++) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (!is_alpha(c) && !is_digit(c) && c != '_') return false;
        }
        return true;
    };
    if (valid(name)) return name;
    return "argument_" + std::to_string(index);
}

/**
 * 把 trace 出来的图包装成一个 torch::jit::Module。
 *
 * @param graph        tracer 录出的图（会被修改：插入 self 输入）
 * @param class_name   类名（自动补 __torch__. 前缀）
 * @param with_inputs  true 时把图里的张量输入当作 forward 的参数；
 *                     false 时图只有一个 self 输入（无参数方法）。
 */
inline torch::jit::Module build_jit_module_from_graph(
    std::shared_ptr<torch::jit::Graph> graph,
    const std::string& class_name,
    bool with_inputs = true,
    std::vector<at::TypePtr> tuple_output_types = {}) {
    if (!graph) {
        throw std::runtime_error("构造 TorchScript 模块：图为空");
    }
    if (graph->inputs().empty()) {
        throw std::runtime_error(
            "构造 TorchScript 模块：图没有输入，无法构造 forward 方法");
    }

    // 在构造 forward 方法**之前**做两件事：
    //
    // 1) 把 addmm(bias, x, t(W)) 规范化成 linear(x, W, bias)；
    // 2) 折叠常量上的 aten::t / aten::transpose。
    //
    // 两者都是为了让 libtorch 的形状传播算对：
    //   - libtorch 对「weight 与 bias 都是常量」的 addmm 路径，
    //     在有多个不同形状的线性层时会算错形状，运行期报
    //       "The size of tensor a (8) must match the size of tensor b (16)"；
    //   - 常量上的 aten::t 同理。
    //
    // 详见 canonicalize_linear_pattern() 与 fold_constant_transposes() 的注释。
    canonicalize_linear_pattern(graph);
    fold_constant_transposes(graph);

    // 上面两步会让原来的权重常量失去使用者（成为死节点），但 libtorch
    // 不会自动回收它们。必须显式清理，否则同一个权重会在图里存两份，
    // 导致 constants.bin 体积翻倍甚至超过 Mach-O 的 4GB 上限。
    // 详见 eliminate_dead_constants() 的注释。
    eliminate_dead_constants(graph);

    auto cu = std::make_shared<torch::jit::CompilationUnit>();
    auto type = c10::ClassType::create(
        c10::QualifiedName(qualify_class_name(class_name)),
        cu,
        /*is_module=*/true);

    // self 必须是图的第一个输入，类型是 ClassType 本身。
    torch::jit::Value* self_value = graph->insertInput(0, "self");
    self_value->setType(type);

    // forward 方法的参数列表：self + 图里原有的张量输入。
    std::vector<at::Argument> args;
    args.emplace_back(
        /*name=*/"self",
        /*type=*/type,
        /*N=*/std::nullopt,
        /*default_value=*/std::nullopt,
        /*kwarg_only=*/false);
    for (size_t i = 1; i < graph->inputs().size(); i++) {
        torch::jit::Value* in = graph->inputs()[i];
        at::TypePtr t = in->type() ? in->type() : at::TensorType::get();
        std::string name = sanitize_argument_name(in->debugName(), i - 1);
        in->setDebugName(name);
        args.emplace_back(
            /*name=*/name,
            /*type=*/t,
            /*N=*/std::nullopt,
            /*default_value=*/std::nullopt,
            /*kwarg_only=*/false);
    }

    auto fn = cu->create_function(c10::QualifiedName("forward"), graph, false);
    // forward 的返回类型：单个张量，或张量组成的元组。
    // TorchScript 要求方法的返回值个数与图里 registerOutput 的个数一致，
    // 多输出时必须返回 Tuple，否则会报
    //   "Method (but not graphs in general) require a single output.
    //    Use None/Tuple for 0 or 2+ outputs"。
    std::vector<at::Argument> returns;
    if (tuple_output_types.empty()) {
        returns.push_back(at::Argument("result", at::TensorType::get()));
    } else {
        std::vector<at::TypePtr> elems;
        for (auto& t : tuple_output_types) {
            elems.push_back(t ? t : at::TensorType::get());
        }
        returns.push_back(at::Argument("result", c10::TupleType::create(elems)));
    }
    fn->setSchema(c10::FunctionSchema(
        /*name=*/"forward",
        /*overload_name=*/"",
        /*arguments=*/args,
        /*returns=*/returns));
    type->addMethod(fn);

    return torch::jit::Module(cu, type);
}

}  // namespace detail
}  // namespace onnx
}  // namespace torch
