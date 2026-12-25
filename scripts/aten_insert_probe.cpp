// 探针 2：验证 Graph::insert 的参数传递方式。
//
// 目标：
//   1) 用 NamedValue / IValue 传 int / bool / double / int-list / None；
//   2) 用命名参数（kwargs）跳过可选位置参数（aten::convolution 的 bias）；
//   3) 确认 insert 出来的节点 schema 已正确设置。
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/ir/named_value.h>
#include <torch/csrc/jit/api/module.h>

#include <iostream>

using namespace torch::jit;

static void probe(const char* title, std::function<void()> fn) {
    std::cout << "--- " << title << " ---" << std::endl;
    try {
        fn();
    } catch (const std::exception& e) {
        std::cout << "  FAIL: " << e.what() << std::endl;
    }
}

static std::shared_ptr<Graph> new_graph() {
    auto g = std::make_shared<Graph>();
    Value* x = g->addInput("x");
    x->setType(c10::TensorType::get());
    Value* w = g->addInput("w");
    w->setType(c10::TensorType::get());
    return g;
}

int main() {
    // ---- 1) int 参数（softmax 的 dim）----
    probe("insert softmax with int dim", []() {
        auto g = new_graph();
        Value* out = g->insert(Symbol::aten("softmax"), {g->inputs()[0], 1});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 2) bool 参数 ----
    probe("insert with bool arg", []() {
        auto g = new_graph();
        // aten::ne? 用一个接受 bool 的算子: aten::logical_and 是两个 bool。
        Value* out = g->insert(Symbol::aten("bitwise_and"),
                               {g->inputs()[0], g->inputs()[1]});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 3) double 参数 ----
    probe("insert leaky_relu with double alpha", []() {
        auto g = new_graph();
        Value* out = g->insert(Symbol::aten("leaky_relu"),
                               {g->inputs()[0], 0.01});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 4) int list 参数（reshape 的 shape）----
    probe("insert reshape with int list", []() {
        auto g = new_graph();
        c10::List<int64_t> shape;
        shape.push_back(-1);
        shape.push_back(4);
        Value* out = g->insert(Symbol::aten("reshape"),
                               {g->inputs()[0], c10::IValue(shape)});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 5) 命名参数跳过可选参数（convolution 的 bias）----
    probe("insert convolution with kwargs", []() {
        auto g = new_graph();
        std::vector<int64_t> strides{1, 1}, pads{0, 0}, dil{1, 1}, opad{0, 0};
        // 位置参数只给到 weight，后面用命名参数。
        Value* out = g->insert(
            Symbol::aten("convolution"),
            {g->inputs()[0], g->inputs()[1],
             NamedValue("stride", c10::IValue(c10::List<int64_t>(strides))),
             NamedValue("padding", c10::IValue(c10::List<int64_t>(pads))),
             NamedValue("dilation", c10::IValue(c10::List<int64_t>(dil))),
             NamedValue("transposed", false),
             NamedValue("output_padding",
                        c10::IValue(c10::List<int64_t>(opad))),
             NamedValue("groups", 1)});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
        std::cout << "  num inputs = " << out->node()->inputs().size() << std::endl;
    });

    // ---- 6) None 参数（softmax 的 dtype=None）----
    probe("insert softmax with dtype=None", []() {
        auto g = new_graph();
        Value* out = g->insert(Symbol::aten("softmax"),
                               {g->inputs()[0], 1, c10::IValue()});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 7) 多输出算子（topk）----
    probe("insert topk (multi output)", []() {
        auto g = new_graph();
        Value* out = g->insert(Symbol::aten("topk"),
                               {g->inputs()[0], 2, 0});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
        std::cout << "  outputs = " << out->node()->outputs().size() << std::endl;
    });

    // ---- 8) 常用算子的真实 schema 汇总 ----
    probe("schema dump for needed ops", []() {
        const char* ops[] = {
            "add", "sub", "mul", "div", "pow", "matmul", "mm", "bmm",
            "t", "transpose", "permute", "reshape", "view", "flatten",
            "squeeze", "unsqueeze", "expand", "cat", "stack", "split",
            "slice", "narrow", "select", "index_select", "gather",
            "embedding", "mean", "sum", "prod", "amax", "amin",
            "softmax", "log_softmax", "relu", "leaky_relu", "elu", "selu",
            "sigmoid", "tanh", "silu", "gelu", "mish", "hardsigmoid",
            "hardswish", "softplus", "dropout", "clamp", "constant_pad_nd",
            "max_pool2d", "avg_pool2d", "convolution", "batch_norm",
            "layer_norm", "instance_norm", "group_norm", "where", "eq",
            "gt", "lt", "ge", "le", "not", "neg", "abs", "sign", "remainder",
            "fmod", "cumsum", "nonzero", "size", "shape", "item", "copy",
            "to", "detach", "contiguous", "view_as", "flatten",
            "scaled_dot_product_attention", "topk", "argsort", "sort",
            "index", "masked_fill", "tile", "repeat", "expand_as",
            "logsumexp", "log", "exp", "sqrt", "erf", "floor", "ceil",
            "round", "trunc", "sin", "cos", "tan", "asin", "acos", "atan",
            "sinh", "cosh", "reciprocal", "rsqrt", "expm1", "log1p",
            "softsign", "threshold", "hardtanh", "prelu", "glu", "celu",
            "lstm", "gru", "rnn", "_thnn_fused_lstm_cell",
            "conv_transpose2d", "adaptive_avg_pool2d", "max_pool1d",
            "avg_pool1d", "max_pool3d", "avg_pool3d", "upsample_nearest2d",
            "interpolate", "pixel_shuffle", "einsum", "outer", "diagonal",
            "tril", "triu", "bitwise_and", "bitwise_or", "bitwise_xor",
            "bitwise_not", "logical_and", "logical_or", "logical_not",
            "minimum", "maximum", "addcmul", "addcdiv", "dot",
        };
        for (const char* op : ops) {
            auto v = getAllOperatorsFor(Symbol::aten(op));
            std::cout << "  [" << op << "] ";
            if (v.empty()) {
                std::cout << "NOT FOUND" << std::endl;
                continue;
            }
            for (auto& o : v) {
                if (o->schema().overload_name().empty() ||
                    o->schema().overload_name().rfind("out", 0) != 0) {
                    std::cout << o->schema() << " | ";
                }
            }
            std::cout << std::endl;
        }
    });

    return 0;
}
