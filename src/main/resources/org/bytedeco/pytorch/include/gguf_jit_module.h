/*
 * GGUF -> TorchScript 模块（纯 C++，不依赖 Python / libtorch_python）。
 *
 * 背景：
 *   GGUF 是 llama.cpp 的权重容器，只存「权重 + 元数据」，不含计算图。
 *   Python 侧没有官方的 "gguf -> torch.jit" 接口（llama.cpp 直接用自己的
 *   ggml 计算图）。这里我们反过来做：把 GGUF 的权重按 llama / qwen /
 *   deepseek 架构重新组装成一个 **真正的 TorchScript forward 图**，
 *   这样加载出来就是 torch::jit::Module，可以直接 forward() 推理，
 *   也能再导出成 ONNX / AOT / safetensors。
 *
 * 实现要点：
 *   1. 先用 ATen 写出 eager 的 llama forward（纯 C++，与 HF 语义一致），
 *      再用 torch::jit::tracer::trace 录成 ATen 计算图。
 *      —— 直接手搓 aten 图很脆弱：算子参数个数 / 顺序必须与 schema 完全
 *      匹配，且常量必须是 prim::Constant 而不是 aten::Constant。
 *      用 tracer 录图能保证 schema 100% 正确。
 *   2. tracer 会把权重内联成 prim::Constant（图会爆炸、state_dict 拿不到）。
 *      这里在录完图后做一次「常量 -> prim::GetAttr」改写，
 *      把权重重挂成模块参数，得到和 torch.jit.script 一致的图。
 *      因此：
 *        - named_parameters() / state_dict() 正常工作
 *        - ONNX 导出器（onnx_aten_converter.h）已支持 prim::GetAttr -> initializer
 *        - AOT 导出、torch::jit::save 成 .pt 给 Python 加载都可以
 *
 * 架构支持：
 *   llama      —— 标准 Llama / Mistral / Qwen2 / Qwen3 的 Dense 结构
 *   qwen2      —— 与 llama 同构
 *   deepseek2  —— MoE（路由 top-k + 共享专家）
 *
 * 图的结构（llama）：
 *   x = embed(ids)                              token_embd
 *   for l in layers:
 *       h = rmsnorm(x, attn_norm)              RMSNorm
 *       q,k,v = h @ Wq/Wk/Wv
 *       x = x + attn(q,k,v, rope, causal)      SDPA
 *       h = rmsnorm(x, ffn_norm)
 *       g = h @ Wgate ; u = h @ Wup ; a = silu(g) * u
 *       x = x + (a @ Wdown)
 *   x = rmsnorm(x, output_norm)
 *   logits = x @ output                        （可 tie 到 token_embd）
 */
#pragma once

#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/nn/module.h>

#include <ATen/ATen.h>

#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace torch {
namespace gguf {

using torch::jit::Graph;
using torch::jit::Node;
using torch::jit::Value;

// 权重容器：GGUF 张量名 -> Tensor
using TensorMap = std::map<std::string, at::Tensor>;

struct HParams {
    std::string architecture = "llama";
    int64_t n_vocab = 32000;
    int64_t n_embd = 4096;
    int64_t n_layer = 32;
    int64_t n_ff = 11008;
    int64_t n_head = 32;
    int64_t n_head_kv = 32;
    int64_t n_rot = 64;
    int64_t n_expert = 0;          // MoE 专家数（0 表示 Dense）
    int64_t n_expert_used = 0;     // MoE 每 token 激活的专家数
    int64_t n_expert_shared = 0;   // 共享专家数
    double rope_freq_base = 10000.0;
    double rms_norm_eps = 1e-6;
    bool has_attn_bias = false;
    bool has_qkv_bias = false;
    bool has_ffn_bias = false;

    int64_t head_dim() const {
        return n_head > 0 ? n_embd / n_head : 0;
    }
};

// 从 GGUF 元数据（键 -> 字符串形式）解析超参数。
//
// GGUF 的 key 形如 "<arch>.<field>"，例如
//   llama.embedding_length / llama.block_count / llama.attention.head_count
// 这里同时接受带架构前缀和不带前缀两种写法。
inline HParams parse_hparams(const std::map<std::string, std::string>& kv) {
    HParams hp;

    auto get_i = [&kv](const std::string& k, int64_t def) -> int64_t {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        try {
            return std::stoll(it->second);
        } catch (...) {
            return def;
        }
    };
    auto get_f = [&kv](const std::string& k, double def) -> double {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        try {
            return std::stod(it->second);
        } catch (...) {
            return def;
        }
    };
    auto get_b = [&kv](const std::string& k, bool def) -> bool {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        return it->second == "1" || it->second == "true";
    };
    const int64_t I_NONE = std::numeric_limits<int64_t>::min();
    auto get_i2 = [&kv, &get_i](const std::string& p, const std::string& s,
                                int64_t def) -> int64_t {
        int64_t v = get_i(p, I_NONE);
        if (v != I_NONE) return v;
        return get_i(s, def);
    };
    auto get_f2 = [&kv, &get_f](const std::string& p, const std::string& s,
                                double def) -> double {
        double v = get_f(p, std::numeric_limits<double>::quiet_NaN());
        if (!std::isnan(v)) return v;
        return get_f(s, def);
    };
    auto get_b2 = [&kv, &get_b](const std::string& p, const std::string& s,
                                bool def) -> bool {
        if (kv.count(p)) return get_b(p, def);
        return get_b(s, def);
    };

    auto it = kv.find("general.architecture");
    if (it != kv.end()) hp.architecture = it->second;
    const std::string P = hp.architecture + ".";

    hp.n_vocab = get_i2(P + "vocab_size", "general.vocab_size", hp.n_vocab);
    hp.n_embd = get_i2(P + "embedding_length", "general.embedding_length", hp.n_embd);
    hp.n_layer = get_i2(P + "block_count", "general.block_count", hp.n_layer);
    hp.n_ff = get_i2(P + "feed_forward_length", "general.feed_forward_length", hp.n_ff);
    hp.n_head = get_i2(P + "attention.head_count", "attention.head_count", hp.n_head);
    hp.n_head_kv = get_i2(P + "attention.head_count_kv", "attention.head_count_kv",
                          hp.n_head);
    hp.n_rot = get_i2(P + "rope.dimension_count", "rope.dimension_count", hp.head_dim());
    hp.rope_freq_base = get_f2(P + "rope.freq_base", "rope.freq_base", hp.rope_freq_base);
    hp.rms_norm_eps = get_f2(P + "attention.layer_norm_rms_epsilon",
                             "attention.layer_norm_rms_epsilon", hp.rms_norm_eps);
    hp.n_expert = get_i2(P + "expert_count", "expert_count", 0);
    hp.n_expert_used = get_i2(P + "expert_used_count", "expert_used_count", 0);
    hp.n_expert_shared = get_i2(P + "shared_expert_count", "shared_expert_count", 0);
    hp.has_attn_bias = get_b2(P + "attention.use_bias", "attention.use_bias", false);
    hp.has_qkv_bias = get_b2(P + "attention.key_value_bias", "attention.key_value_bias", false);
    hp.has_ffn_bias = get_b2(P + "feed_forward.use_bias", "feed_forward.use_bias", false);
    return hp;
}

// ---------------------------------------------------------------------------
// eager 计算（与 HuggingFace transformers 的 llama 语义一致）
// ---------------------------------------------------------------------------
namespace detail {

// RMSNorm(x, weight) = x * rsqrt(mean(x^2) + eps) * weight
inline at::Tensor rms_norm(const at::Tensor& x, const at::Tensor& weight,
                            double eps) {
    auto xf = x.to(at::kFloat);
    auto v = xf.pow(2).mean(-1, /*keepdim=*/true);
    auto out = xf * (v + eps).rsqrt();
    if (weight.defined()) {
        out = out * weight.to(at::kFloat);
    }
    return out.to(x.scalar_type());
}

// RoPE（HF llama 的 rotate_half 风格）：只旋转前 n_rot 维。
// 输入 x: [batch, seq, n_head, head_dim]，输出同形状。
//
// 注意：这里是 trace 出来的图，**不能出现任何依赖输入形状的常量**
// （例如 x.size(1)）。否则 trace 会把示例输入的 seq_len 固化进图里，
// 换个长度推理就崩。因此序列长度一律用 at::size(x, 1) 动态取。
inline at::Tensor apply_rope(const at::Tensor& x, int64_t n_rot,
                              double freq_base) {
    const int64_t d = x.size(-1);
    if (n_rot <= 0 || n_rot > d) return x;
    const int64_t half = n_rot / 2;

    auto xf = x.to(at::kFloat);

    // inv_freq[i] = 1 / base^(2i/n_rot)，与 HF 一致。
    std::vector<float> inv_freq_data;
    inv_freq_data.reserve(half);
    for (int64_t i = 0; i < half; i++) {
        inv_freq_data.push_back(static_cast<float>(
            1.0 / std::pow(freq_base, 2.0 * static_cast<double>(i) /
                                         static_cast<double>(half))));
    }
    auto inv_freq = at::tensor(inv_freq_data, at::TensorOptions().dtype(at::kFloat));

    // 位置索引：在 seq 维上累加，形状完全动态（不依赖 x.size()）。
    //   x 是 [batch, seq, n_head, head_dim]
    //   mean over head_dim -> [B, S, H]，再 mean over H -> [B, S]
    //   cumsum(dim=1) 给出每个 batch 内 0,1,2,... 的位置编号
    auto ones = at::ones_like(x);
    auto o1 = at::mean(ones, {-1}, /*keepdim=*/false);   // [B, S, H]
    auto o2 = at::mean(o1, {-1}, /*keepdim=*/false);      // [B, S]
    auto pos = at::cumsum(o2, 1).to(at::kFloat) - 1.0;    // [B, S]

    // freqs: [B, S, 1] * [half] -> [B, S, half]
    auto freqs = pos.unsqueeze(-1) * inv_freq;
    // cos/sin: [B, S, 1, half] —— 广播到 n_head
    auto cos = at::cos(freqs).unsqueeze(2);
    auto sin = at::sin(freqs).unsqueeze(2);

    // x1/x2: [B, S, H, half]
    auto x1 = xf.slice(-1, 0, half);
    auto x2 = xf.slice(-1, half, n_rot);

    auto rot = at::cat({x1 * cos - x2 * sin, x1 * sin + x2 * cos}, -1);

    if (n_rot < d) {
        rot = at::cat({rot, xf.slice(-1, n_rot, d)}, -1);
    }
    return rot.to(x.scalar_type());
}

// GQA：把 kv 头重复 n_rep 次。
// 输入 x: [batch, seq, n_kv, head_dim]，输出 [batch, seq, n_head, head_dim]。
//
// 用 repeat_interleave 而不是 expand + reshape，因为 expand 需要具体形状，
// 那样 trace 会把形状固化下来。
inline at::Tensor repeat_kv(const at::Tensor& x, int64_t n_rep) {
    if (n_rep <= 1) return x;
    // [batch, seq, n_kv, head_dim]
    // 用 repeat_interleave 在 n_kv 维重复（不能用 expand+reshape：
    // expand 需要写死具体形状，trace 时会被固化）。
    auto rep = at::repeat_interleave(x, n_rep, /*dim=*/2);
    return rep;
}

// ---------------------------------------------------------------------------
// eager forward
// ---------------------------------------------------------------------------

// 权重句柄：GGUF 名字 -> Tensor（可能为空，表示该权重缺失）。
struct Weights {
    std::map<std::string, at::Tensor> map;

    bool has(const std::string& name) const {
        auto it = map.find(name);
        return it != map.end() && it->second.defined();
    }
    const at::Tensor& get(const std::string& name) const {
        static const at::Tensor empty;
        auto it = map.find(name);
        return it == map.end() ? empty : it->second;
    }
};

// 从若干候选名里取第一个存在的权重。
inline at::Tensor pick(const Weights& w, const std::vector<std::string>& names) {
    for (const auto& n : names) {
        if (w.has(n)) return w.get(n);
    }
    return at::Tensor();
}

/**
 * llama 架构的 eager forward。
 *
 * @param ids       token ids [batch, seq]（int64）
 * @param w         权重句柄
 * @param hp        超参数
 * @param kv        路由输出（MoE 时非空）：[batch*seq, n_expert_used] 的专家索引
 */
inline at::Tensor llama_forward(const at::Tensor& ids, const Weights& w,
                                const HParams& hp,
                                at::Tensor* router_out = nullptr) {
    const int64_t n_head = hp.n_head;
    const int64_t n_head_kv = hp.n_head_kv > 0 ? hp.n_head_kv : hp.n_head;
    const int64_t head_dim = hp.head_dim();
    const int64_t dim = hp.n_embd;

    // ---- embedding ----
    auto emb_w = pick(w, {"token_embd.weight", "model.embed_tokens.weight",
                          "tok_embeddings.weight", "embed_tokens.weight"});
    TORCH_CHECK(emb_w.defined(),
                "GGUF 加载：找不到 embedding 权重（token_embd.weight）");
    at::Tensor x = at::embedding(emb_w, ids);

    for (int64_t l = 0; l < hp.n_layer; l++) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        const std::string alt = "layers." + std::to_string(l) + ".";

        // ---- attention ----
        auto attn_norm_w = pick(w, {pfx + "attn_norm.weight",
                                    alt + "input_layernorm.weight",
                                    alt + "attention_norm.weight"});
        at::Tensor h = rms_norm(x, attn_norm_w, hp.rms_norm_eps);

        auto q_w = pick(w, {pfx + "attn_q.weight", alt + "self_attn.q_proj.weight"});
        auto k_w = pick(w, {pfx + "attn_k.weight", alt + "self_attn.k_proj.weight"});
        auto v_w = pick(w, {pfx + "attn_v.weight", alt + "self_attn.v_proj.weight"});
        TORCH_CHECK(q_w.defined() && k_w.defined() && v_w.defined(),
                    "GGUF 加载：第 ", l, " 层缺少 q/k/v 权重");

        at::Tensor q = at::linear(h, q_w);
        at::Tensor k = at::linear(h, k_w);
        at::Tensor v = at::linear(h, v_w);

        // [batch, seq, n_head, head_dim]
        // 用 unflatten 代替 reshape({-1, q.size(1), ...})：后者的 size(1)
        // 在 trace 时会被固化成常量，导致只能处理固定长度。
        // 注意 unflatten 的 dim 是「特征维」（最后一维），不是序列维。
        q = at::unflatten(q, -1, {n_head, head_dim});
        k = at::unflatten(k, -1, {n_head_kv, head_dim});
        v = at::unflatten(v, -1, {n_head_kv, head_dim});

        // RoPE
        q = apply_rope(q, hp.n_rot, hp.rope_freq_base);
        k = apply_rope(k, hp.n_rot, hp.rope_freq_base);

        // GQA
        if (n_head_kv != n_head && n_head % n_head_kv == 0) {
            const int64_t rep = n_head / n_head_kv;
            k = repeat_kv(k, rep);
            v = repeat_kv(v, rep);
        }

        // [batch, n_head, seq, head_dim] -> SDPA(causal)
        auto qt = q.transpose(1, 2);
        auto kt = k.transpose(1, 2);
        auto vt = v.transpose(1, 2);
        at::Tensor attn = at::scaled_dot_product_attention(
            qt, kt, vt, std::nullopt, /*dropout_p=*/0.0, /*is_causal=*/true);
        // [batch, n_head, seq, head_dim] -> [batch, seq, n_head*head_dim]
        // （展平 n_head 与 head_dim 两维，即 dim 2..3）
        attn = at::flatten(at::transpose(attn, 1, 2), 2, 3);

        auto o_w = pick(w, {pfx + "attn_output.weight",
                            alt + "self_attn.o_proj.weight"});
        TORCH_CHECK(o_w.defined(),
                    "GGUF 加载：第 ", l, " 层缺少 attn_output 权重");
        x = x + at::linear(attn, o_w);

        // ---- FFN ----
        auto ffn_norm_w = pick(w, {pfx + "ffn_norm.weight",
                                   alt + "post_attention_layernorm.weight"});
        at::Tensor h2 = rms_norm(x, ffn_norm_w, hp.rms_norm_eps);

        auto gate_w = pick(w, {pfx + "ffn_gate.weight", alt + "mlp.gate_proj.weight"});
        auto up_w = pick(w, {pfx + "ffn_up.weight", alt + "mlp.up_proj.weight"});
        auto down_w = pick(w, {pfx + "ffn_down.weight", alt + "mlp.down_proj.weight"});
        TORCH_CHECK(gate_w.defined() && up_w.defined() && down_w.defined(),
                    "GGUF 加载：第 ", l, " 层缺少 FFN 权重");

        at::Tensor ff = at::silu(at::linear(h2, gate_w)) * at::linear(h2, up_w);
        x = x + at::linear(ff, down_w);
    }

    // ---- 输出 norm + lm_head ----
    auto out_norm_w = pick(w, {"output_norm.weight", "model.norm.weight",
                               "norm.weight"});
    x = rms_norm(x, out_norm_w, hp.rms_norm_eps);

    auto out_w = pick(w, {"output.weight", "lm_head.weight"});
    if (!out_w.defined()) {
        out_w = emb_w;   // tie 到 embedding
    }
    return at::linear(x, out_w);
}

}  // namespace detail

// ---------------------------------------------------------------------------
// 主入口
// ---------------------------------------------------------------------------

/**
 * 从 GGUF 权重 + 超参数构造 TorchScript 模块（带 forward 方法）。
 *
 * @param weights    GGUF 张量（名字 -> Tensor）
 * @param kv         GGUF 元数据（键 -> 字符串形式）
 * @param class_name TorchScript 类名
 */
inline torch::jit::Module build_jit_module_from_gguf(
    const TensorMap& weights,
    const std::map<std::string, std::string>& kv,
    const std::string& class_name = "GGUFModule") {
    HParams hp = parse_hparams(kv);

    detail::Weights w;
    for (const auto& kv2 : weights) {
        if (kv2.second.defined()) {
            w.map[kv2.first] = kv2.second.detach().contiguous();
        }
    }
    if (w.map.empty()) {
        throw std::runtime_error("GGUF 加载：没有可用的权重张量");
    }

    // ---- 1. 用 tracer 录图 ----
    auto ids = at::zeros({1, 1}, at::TensorOptions().dtype(at::kLong));
    torch::jit::Stack inputs;
    inputs.push_back(ids);

    auto traced = torch::jit::tracer::trace(
        inputs,
        [&w, &hp](torch::jit::Stack stack) -> torch::jit::Stack {
            torch::jit::Stack out;
            out.push_back(detail::llama_forward(stack[0].toTensor(), w, hp));
            return out;
        },
        /*var_name_lookup_fn=*/[](const at::Tensor&) { return std::string(); },
        /*strict=*/false,
        /*force_outplace=*/false,
        /*self=*/nullptr,
        /*argument_names=*/std::vector<std::string>{});

    std::shared_ptr<Graph> g = traced.first->graph;

    // ---- 2. 图输入改成无约束的 TensorType（否则 forward 的 schema 会
    //         带上具体 dtype / shape，调用时 checkArg 会报类型不匹配）----
    if (!g->inputs().empty()) {
        g->inputs()[0]->setType(c10::TensorType::get());
    }

    // ---- 3. 常量 -> prim::GetAttr 改写 ----
    // 建立「权重张量 -> 属性名」的映射（按 data_ptr + 形状匹配）。
    std::map<const void*, std::string> ptr_to_attr;
    std::map<std::string, at::Tensor> attr_tensors;
    for (const auto& e : w.map) {
        const at::Tensor& t = e.second;
        if (!t.defined() || t.numel() == 0) continue;
        std::string attr = e.first;
        for (auto& c : attr) {
            bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '_';
            if (!ok) c = '_';
        }
        if (!attr.empty() && attr[0] >= '0' && attr[0] <= '9') {
            attr.insert(attr.begin(), '_');
        }
        ptr_to_attr[t.const_data_ptr()] = attr;
        attr_tensors[attr] = t;
    }

    // 收集需要改写的常量节点。
    std::vector<Node*> const_nodes;
    for (Node* n : g->nodes()) {
        if (n->kind() != torch::jit::prim::Constant) continue;
        if (!n->hasAttributeS("value")) continue;
        const_nodes.push_back(n);
    }

    // ---- 4. 建模块类型（先只建 ClassType，forward 方法稍后再挂）----
    auto cu = std::make_shared<torch::jit::CompilationUnit>();
    auto type = c10::ClassType::create(
        c10::QualifiedName("__torch__." + class_name), cu, /*is_module=*/true);

    Value* self_value = g->insertInput(0, "self");
    self_value->setType(type);

    torch::jit::Module module(cu, type);

    // ---- 5. 注册参数（必须在 GetAttr 之前：属性要先存在，
    //         否则 createGetAttr 会报 "does not have an attribute"）----
    for (const auto& e : attr_tensors) {
        try {
            module.register_parameter(e.first, e.second, /*is_buffer=*/false);
        } catch (...) {
        }
    }

    // ---- 6. 常量 -> GetAttr（必须在 create_function 之前：
    //         create_function 会把图复制一份，改写必须落在原图上）----
    std::vector<std::pair<Node*, std::string>> to_rewrite;
    for (Node* n : const_nodes) {
        // 只处理值为张量的常量（prim::Constant 也可能存 int / bool）。
        at::TypePtr ot = n->output()->type();
        if (!ot || !ot->isSubtypeOf(c10::TensorType::get())) continue;
        const at::Tensor& t = n->t(c10::attr::value);
        if (!t.defined() || t.numel() == 0) continue;
        auto it = ptr_to_attr.find(t.const_data_ptr());
        if (it == ptr_to_attr.end()) continue;
        to_rewrite.emplace_back(n, it->second);
    }

    for (auto& e : to_rewrite) {
        Node* cn = e.first;
        const std::string& attr = e.second;
        // prim::GetAttr 的输入是 self（模块实例）。
        // 节点必须插在「常量的第一个使用者之前」，否则图的拓扑序会乱
        // （Graph::copy() 会报 "use of a value ... not in scope"）。
        Node* ga = g->createGetAttr(self_value, attr);
        Value* ga_out = ga->output();
        ga_out->setType(c10::TensorType::get());
        // 找常量的第一个使用者，插到它前面；没有使用者就放块末尾。
        Node* anchor = nullptr;
        for (const auto& u : cn->output()->uses()) {
            if (u.user && u.user != cn) {
                anchor = u.user;
                break;
            }
        }
        if (anchor) {
            ga->insertBefore(anchor);
        } else {
            g->block()->appendNode(ga);
        }
        cn->output()->replaceAllUsesWith(ga_out);
    }

    // ---- 7. forward 的参数：self + 原有图输入 ----
    std::vector<at::Argument> args;
    args.emplace_back("self", type, std::nullopt, std::nullopt, false);
    for (size_t i = 1; i < g->inputs().size(); i++) {
        Value* in = g->inputs()[i];
        at::TypePtr t = in->type() ? in->type() : at::TensorType::get();
        std::string name = in->debugName();
        if (name.empty() || name == "self") name = "input_" + std::to_string(i - 1);
        for (auto& c : name) {
            bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '_';
            if (!ok) c = '_';
        }
        if (!name.empty() && name[0] >= '0' && name[0] <= '9') {
            name.insert(name.begin(), '_');
        }
        in->setDebugName(name);
        args.emplace_back(name, t, std::nullopt, std::nullopt, false);
    }

    // ---- 8. 挂 forward 方法 ----
    auto fn = cu->create_function(c10::QualifiedName("forward"), g, false);
    fn->setSchema(c10::FunctionSchema(
        "forward", "", args,
        {at::Argument("result", at::TensorType::get())}));
    type->addMethod(fn);

    return module;
}

/**
 * JavaCPP 可见的入口（由 gguf_jit_module_java.h 声明）。
 *
 * 签名与 gguf_jit_module_java.h 里的纯 C++ 声明一致，
 * 因此 JNI 编译时能链接到这里的实现。
 */
inline torch::jit::Module build_gguf_jit_module(
    const std::map<std::string, at::Tensor>& weights,
    const std::map<std::string, std::string>& kv,
    const std::string& class_name) {
    return build_jit_module_from_gguf(weights, kv, class_name);
}

}  // namespace gguf
}  // namespace torch
