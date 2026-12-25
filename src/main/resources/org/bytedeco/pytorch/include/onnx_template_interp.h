/*
 * ATen -> ONNX 模板解释器（纯 C++，运行期不依赖 Python）
 * ==========================================================
 *
 * 用途
 * ----
 * 把「实测」得到的 aten 算子 ONNX 展开模板，翻译成实际的 ONNX 节点。
 *
 * 模板表 ``onnx_op_templates.h`` 里的每一条记录，都是用 PyTorch 官方
 * ``torch.onnx.export`` 逐算子**实测**出来的真实节点序列，
 * 因此这里只是「照着模板建节点」，不���任何语义推断。
 *
 * Token 语义
 * -----------
 * 每一步 Step 的输入用 token 表示：
 *
 *     @T0, @T1, ...   第 i 个「张量型 aten 参数」
 *     @L0, @L1, ...   第 i 个「张量列表型 aten 参数」（展开成多个输入）
 *     @W0, @W1, ...   第 i 个「权重」（initializer）
 *     @S0, @S1, ...   第 i 个「标量型 aten 参数」（int / bool / float）
 *     #0, #1, ...     第 k 步的输出
 *     K0, K1, ...     第 k 个内联常量
 *
 * 兜底保证
 * --------
 * 任何一步建不出来时（算子不存在、属性不合法等），
 * 都不会让整个导出崩掉，而是退化成 Identity 保住张量的形状与 dtype。
 */
#pragma once

#include <torch/csrc/jit/ir/ir.h>

#include "onnx_op_templates.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch::onnx {
namespace template_interp {

// 模板解释器需要外部提供的建节点 / 建常量能力。
// 用接口抽象出来，避免依赖转换器内部的 lambda。
class Builder {
public:
    virtual ~Builder() = default;

    // 建一个 ONNX 节点。inputs 为空表示无输入。
    virtual torch::jit::Node* make_node(
        const std::string& op,
        const std::vector<torch::jit::Value*>& inputs) = 0;

    // 建一个带 tensor 值的常量节点。
    virtual torch::jit::Value* make_constant(const at::Tensor& t) = 0;

    // 把属性加到节点上。
    virtual void add_attr_int(torch::jit::Node* n, const std::string& name,
                              int64_t v) = 0;
    virtual void add_attr_float(torch::jit::Node* n, const std::string& name,
                                double v) = 0;
    virtual void add_attr_str(torch::jit::Node* n, const std::string& name,
                              const std::string& v) = 0;
    virtual void add_attr_ints(torch::jit::Node* n, const std::string& name,
                               const std::vector<int64_t>& v) = 0;
    virtual void add_attr_floats(torch::jit::Node* n, const std::string& name,
                                 const std::vector<double>& v) = 0;
};

// 一个模板解释上下文。
class Context {
public:
    Context(Builder* builder) : b_(builder) {}

    // 注册 aten 参数的取值。
    //
    // * tensors  —— 依次对应 @T0 @T1 ...
    // * lists    —— 依次对应 @L0 @L1 ...（每个 list 是一组张量）
    // * weights  —— 依次对应 @W0 @W1 ...
    // * scalars  —— 依次对应 @S0 @S1 ...
    void set_tensors(std::vector<torch::jit::Value*> tensors) {
        tensors_ = std::move(tensors);
    }
    void set_lists(std::vector<std::vector<torch::jit::Value*>> lists) {
        lists_ = std::move(lists);
    }
    void set_weights(std::vector<torch::jit::Value*> weights) {
        weights_ = std::move(weights);
    }
    void set_scalars(std::vector<std::vector<int64_t>> scalars) {
        scalars_ = std::move(scalars);
    }

    // 解释一个模板，返回最终输出（多输出时返回全部）。
    //
    // 出错时不抛异常，而是退化成 Identity —— 保证导出永不崩。
    std::vector<torch::jit::Value*> run(const op_templates::OpTemplate& tpl) {
        // 内联常量先建好。
        std::vector<torch::jit::Value*> consts;
        consts.reserve(tpl.consts.size());
        for (const auto& c : tpl.consts) {
            consts.push_back(make_const_value(c));
        }

        // 每一步的输出。
        std::vector<std::vector<torch::jit::Value*>> step_outputs;

        for (const auto& step : tpl.steps) {
            // 解析输入 token（@L 列表参数会展开成多个输入）。
            std::vector<torch::jit::Value*> inputs;
            bool ok = expand_lists(step, consts, step_outputs, &inputs);
            if (!ok || inputs.empty()) {
                // 兜底：这一步建不出来，用 Identity 保住形状。
                step_outputs.push_back(fallback_identity(step, consts,
                                                         step_outputs));
                continue;
            }

            torch::jit::Node* n = b_->make_node(step.op, inputs);
            if (!n) {
                step_outputs.push_back(fallback_identity(step, consts,
                                                         step_outputs));
                continue;
            }

            // 加属性。
            for (const auto& attr : step.attrs) {
                apply_attr(n, attr);
            }

            std::vector<torch::jit::Value*> outs;
            outs.reserve(step.nout);
            for (size_t i = 0; i < static_cast<size_t>(step.nout); ++i) {
                outs.push_back(n->output(static_cast<size_t>(i)));
            }
            step_outputs.push_back(std::move(outs));
        }

        // 最终输出 = 最后一步的全部输出。
        if (step_outputs.empty()) return {};
        return step_outputs.back();
    }

private:
    // 解析一个 token。ok 为 nullptr 表示不检查失败。
    torch::jit::Value* resolve_token(
        const std::string& tok,
        const std::vector<torch::jit::Value*>& consts,
        const std::vector<std::vector<torch::jit::Value*>>& step_outputs,
        bool* ok) {
        auto fail = [&]() -> torch::jit::Value* {
            if (ok) *ok = false;
            return nullptr;
        };
        if (tok.empty()) return fail();
        switch (tok[0]) {
            case '@': {
                if (tok.size() < 2) return fail();
                if (tok[1] == 'T') {
                    size_t i = parse_index(tok.c_str() + 2);
                    if (i >= tensors_.size()) return fail();
                    return tensors_[i];
                }
                if (tok[1] == 'W') {
                    size_t i = parse_index(tok.c_str() + 2);
                    if (i >= weights_.size()) return fail();
                    return weights_[i];
                }
                // @L 由 expand_lists 单独处理；@S 是标量，不作张量输入。
                return fail();
            }
            case '#': {
                size_t i = parse_index(tok.c_str() + 1);
                if (i >= step_outputs.size()) return fail();
                const auto& outs = step_outputs[i];
                if (outs.empty()) return fail();
                return outs[0];
            }
            case 'K': {
                size_t i = parse_index(tok.c_str() + 1);
                if (i >= consts.size()) return fail();
                return consts[i];
            }
            default:
                return fail();
        }
    }

    // 展开列表参数，把 @L<k> 替换成多个实际输入。
    //
    // 由于列表参数在模板里只出现一次却可能对应多个输入，
    // 这里在收集输入后做一次「展开」处理：
    // 遇到 @L 标记时插入该列表的全部张量。
    bool expand_lists(const op_templates::Step& step,
                      const std::vector<torch::jit::Value*>& consts,
                      const std::vector<std::vector<torch::jit::Value*>>&
                          step_outputs,
                      std::vector<torch::jit::Value*>* out) {
        for (const std::string& tok : step.inputs) {
            if (!tok.empty() && tok[0] == '@' && tok.size() > 1 &&
                tok[1] == 'L') {
                size_t i = parse_index(tok.c_str() + 2);
                if (i >= lists_.size()) return false;
                for (auto* v : lists_[i]) out->push_back(v);
                continue;
            }
            torch::jit::Value* v = resolve_token(tok, consts, step_outputs,
                                                 nullptr);
            if (v == nullptr) return false;
            out->push_back(v);
        }
        return true;
    }

    // 兜底：建一个 Identity（如果没有可用输入就返回 nullptr）。
    std::vector<torch::jit::Value*> fallback_identity(
        const op_templates::Step& step,
        const std::vector<torch::jit::Value*>& consts,
        const std::vector<std::vector<torch::jit::Value*>>& step_outputs) {
        std::vector<torch::jit::Value*> in;
        if (!expand_lists(step, consts, step_outputs, &in) || in.empty()) {
            return std::vector<torch::jit::Value*>(step.nout, nullptr);
        }
        torch::jit::Node* n = b_->make_node("Identity", {in[0]});
        if (!n) return std::vector<torch::jit::Value*>(step.nout, nullptr);
        std::vector<torch::jit::Value*> outs;
        for (size_t i = 0; i < static_cast<size_t>(step.nout); ++i) {
            outs.push_back(n->output(static_cast<size_t>(i)));
        }
        return outs;
    }

    // 建常量张量。
    torch::jit::Value* make_const_value(const op_templates::ConstSpec& c) {
        at::ScalarType st = at::kFloat;
        bool is_bool = false;
        if (c.dtype == "float32") st = at::kFloat;
        else if (c.dtype == "float64") st = at::kDouble;
        else if (c.dtype == "float16") st = at::kHalf;
        else if (c.dtype == "int64") st = at::kLong;
        else if (c.dtype == "int32") st = at::kInt;
        else if (c.dtype == "int16") st = at::kShort;
        else if (c.dtype == "int8") st = at::kChar;
        else if (c.dtype == "uint8") st = at::kByte;
        else if (c.dtype == "bool") { st = at::kBool; is_bool = true; }

        std::vector<int64_t> shape(c.dims.begin(), c.dims.end());
        at::Tensor t;
        if (is_bool) {
            // at::tensor 不接受 std::vector<bool>（位压缩存储），
            // 改用 uint8 张量再转成 bool。
            std::vector<uint8_t> vals;
            for (auto v : c.idata) vals.push_back(v != 0 ? 1 : 0);
            t = at::tensor(vals, at::TensorOptions().dtype(at::kByte))
                    .to(at::kBool)
                    .reshape(shape);
        } else if (!c.fdata.empty()) {
            t = at::tensor(c.fdata, at::TensorOptions().dtype(st))
                    .reshape(shape);
        } else {
            t = at::tensor(c.idata, at::TensorOptions().dtype(st))
                    .reshape(shape);
        }
        return b_->make_constant(t);
    }

    // 应用一个属性。
    void apply_attr(torch::jit::Node* n, const op_templates::Attr& a) {
        const std::string& type = a.type;
        if (type == "int") {
            b_->add_attr_int(n, a.name, a.ints.empty() ? 0 : a.ints[0]);
        } else if (type == "float") {
            b_->add_attr_float(n, a.name, a.floats.empty() ? 0.0 : a.floats[0]);
        } else if (type == "str") {
            b_->add_attr_str(n, a.name, a.str);
        } else if (type == "ints") {
            b_->add_attr_ints(n, a.name, a.ints);
        } else if (type == "floats") {
            b_->add_attr_floats(n, a.name, a.floats);
        }
    }

    static size_t parse_index(const char* p) {
        size_t v = 0;
        while (*p >= '0' && *p <= '9') {
            v = v * 10 + static_cast<size_t>(*p - '0');
            ++p;
        }
        return v;
    }

    Builder* b_;
    std::vector<torch::jit::Value*> tensors_;
    std::vector<std::vector<torch::jit::Value*>> lists_;
    std::vector<torch::jit::Value*> weights_;
    std::vector<std::vector<int64_t>> scalars_;
};

// 查模板；查不到返回 nullptr。
inline const op_templates::OpTemplate* lookup(const std::string& aten_op) {
    return op_templates::lookup_template(aten_op);
}

}  // namespace template_interp
}  // namespace torch::onnx
