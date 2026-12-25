/*
 * ONNX 导出选项 —— 对齐 Python 版 torch.onnx.export() 的关键字参数。
 *
 * 单独成文件，避免 JavaCPP 解析层看到大量 C++ 模板。
 */
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "onnx_extra_options.h"

namespace torch::onnx {

struct ExportOptions {
    // 目标 ONNX opset 版本。Python 版 torch>=2.0 默认 17。
    int64_t opset_version = 17;
    // 图输入的名字。留空则自动生成。
    std::vector<std::string> input_names;
    // 图输出的名字。留空则自动生成。
    std::vector<std::string> output_names;
    // dynamic_axes[名字][维度下标] = 符号维度名。
    std::unordered_map<std::string, std::unordered_map<int64_t, std::string>>
        dynamic_axes;
    // 权重是否写成图初始化器（true）或保留成图输入（false）。
    bool export_params = true;
    // 初始化器是否同时出现在图输入列表里。
    bool keep_initializers_as_inputs = true;
    // 是否折叠常量子表达式。
    bool do_constant_folding = true;
    // 是否给节点生成名字。
    bool add_node_names = true;
    // 是否去掉 C++ 源码位置说明。
    bool strip_doc_string = false;
    // 额外的 opset 域，例如 {{"custom.domain", 1}}。
    std::map<std::string, int> custom_opsets;
    // 大张量是否使用 external data 格式。
    bool use_external_data_format = false;
    // external data 的写入路径（仅当 use_external_data_format 为 true）。
    std::string onnx_file_path;
    // 是否打印调试信息。
    bool verbose = false;

    // -------------------------------------------------------------------
    // 强制 dtype（对齐 Python 的 torch.onnx.export(..., dtype=...)）
    // -------------------------------------------------------------------
    //
    // 为什么 ONNX 必须显式指定 dtype：
    //   ONNX 官方 opset 里 Add/Mul/MatMul 等算子的 type constraint
    //   只覆盖 tensor(float) / tensor(double) / tensor(float16)，
    //   **没有 bfloat16**。ONNX Runtime 的 CPU EP 因此报
    //     "Could not find an implementation for Mul(14) node"
    //   （14 = bfloat16 的 elem_type）。
    //
    // 空字符串 = 不强制（保持模型当前 dtype）。
    std::string force_dtype;

    // -------------------------------------------------------------------
    // 动态序列长度（dynamic sequence length）
    // -------------------------------------------------------------------
    //
    // 背景：Java / C++ 侧的 eager 代码里，形状是用 `x.size(0)` 拿的。
    // `Tensor::size()` 是 **eager 快捷方式**，在 tracer 下会被立即求值成
    // 具体数字，于是 trace 时的序列长度（例如 7）被**烘焙**进图里：
    //
    //     Reshape_4399  shape = [1, 7, 2, 64]      <- 7 是 trace 时的 seq
    //
    // 运行期换一个长度的 prompt（例如 31）就直接崩：
    //     "input_shape_size == requested_shape_size was false.
    //      Input shape:{1,31,128}, requested shape:{1,7,2,64}"
    //
    // Python 版 torch.onnx.export 没有这个问题，因为 `x.shape[0]` 走
    // Python 层拦截，在 ATen 图里留下 `aten::size` 节点，官方导出器再
    // 把它转成 Shape + Gather + Unsqueeze + Concat 链（7B 模型图里
    // 有 429 个 Shape / 372 个 Gather 就是这么来的）。
    //
    // C++ 侧没有 Python 层那层拦截，`at::sym_size` / `aten::size`
    // 在 tracer 下同样被求值（已实测三种写法产生的 ATen 图完全一样），
    // 所以只能在**转换器层面**补：把烘焙了 trace-time seq 的那一维，
    // 换成运行时从输入张量算出来的 Shape + Gather。
    //
    // dynamic_seq_dim：哪一维是序列长度（通常是 1）。
    int64_t dynamic_seq_dim = -1;
    // dynamic_seq_value：trace 时的序列长度（用来识别哪些常量是烘焙的 seq）。
    int64_t dynamic_seq_value = -1;
    // dynamic_seq_input：序列长度的来源张量名（通常是 "input_ids"）。
    std::string dynamic_seq_input;
    // 探针 trace 的序列长度（用于「双 trace 差分」消歧，见下）。
    //
    // 为什么需要它：
    //
    // 单次 trace **无法**区分「模型常量」与「碰巧等于 seq 倍数的常量」。
    // Qwen2.5-0.5B 的 n_heads = 14，而 kv_heads(2) × n_rep(7) = 14 ——
    // 在 trace 时的 seq = 7 下，两者数值完全相同。若按
    // 「凡是能被 seq 整除就当作 k × seq」的启发式处理，n_heads=14 会被
    // 错误地改写成 2 × runtime_seq，于是换长度的 prompt 就崩：
    //   "Reshape_40 ... Input shape:{1,3,896}, requested shape:{1,3,6,64}"
    //
    // 通用解法：**做两次 trace**（seq = L 和 seq = L'，L' != L），
    // 逐个比对每个形状常量：
    //   * 两次都相同  -> 它是**模型常量**（如 n_heads=14），保持不变；
    //   * 两次不同    -> 它真的随 seq 变化，改写成 k × runtime_seq。
    //
    // 这个判据对**任意**模型都成立（不依赖具体架构），因此不是单模型 hack。
    //
    // 取值：<= 0 表示不启用探针（退回旧启发式）。
    int64_t dynamic_seq_probe_len = 0;

    // -------------------------------------------------------------------
    // INT4 / INT8 权重量化（MatMulNBits）
    // -------------------------------------------------------------------
    //
    // ONNX Runtime 官方的权重量化算子 MatMulNBits（opset 21+）：
    // 权重被压成 UINT8 的 [行数, block 数, 每 block 字节]，
    // 配套一个 fp16/fp32 的 scales 张量。
    // 反量化在 kernel 内部完成，中间结果不落地，所以比
    // 「手动 dequant + GEMM」快。
    //
    // 量化只在「MatMul 的第二个输入是常量 initializer」时才有意义
    // （weight-only 量化），动态激活不量化。
    //
    // 量化位宽：4 或 8；0 表示不量化。
    int64_t quant_bits = 0;
    // 分块大小（每多少个权重共享一个 scale）。ORT 推荐 32 / 64 / 128。
    int64_t quant_block_size = 32;
    // 是否对称量化。
    bool quant_symmetric = true;
    // accuracy_level：0=fp32 … 4=int8，指反量化的计算精度（不是量化精度）。
    int64_t quant_accuracy_level = 4;

    // -------------------------------------------------------------------
    // 动态 batch 维（batch = -1）
    // -------------------------------------------------------------------
    //
    // 现象：只用 dynamic_axes（Python 语义）把输入的第 0 维标成符号维，
    // 导出的 .onnx 里**输入**的形状确实变成了 ['batch', 131]，
    // 但 ONNX Runtime 的 shape inference 会把**输出**的形状重新推回静态：
    //
    //   "tensor 'logits': for the model to support batching the shape
    //    should have at least 1 dimension and the first dimension must be
    //    -1; but shape expected by the model is [32,1]"
    //
    // 原因：traced 图里有大量把 batch 烘焙进去的 Reshape 常量，例如
    //   Reshape(..., [32, 65, 256])   // DCN 的 cross 特征展开
    //   Reshape(..., [32, 1, 64, 64]) // attention
    //   Reshape(..., [32, 8192])       // flatten
    // ORT 从这些常量推导出 batch=32，然后一路传播到图输出。
    // dynamic_axes 只影响**图输入/输出的 value_info**，管不到中间节点，
    // 所以输出维最终被 ORT 的推理结果覆盖。
    //
    // 解法（dynamic_batch_dim > 0 时启用）：把 trace 时 batch 维等于
    // 该值、且第 0 维确实是 batch 的 Reshape 形状常量，第 0 维改写成 -1
    // （ONNX 的「由其余元素推断」语义）。这样 ORT 就能把 batch 维传播成
    // 符号维，输入输出都是动态的。
    //
    // 取值：<= 0 表示不启用（保持旧的静态 batch 行为）。
    int64_t dynamic_batch_dim = 0;

    // -------------------------------------------------------------------
    // 通用扩展选项
    // -------------------------------------------------------------------
    //
    // 解析后的 key → value 表（见 onnx_extra_options.h）。
    // 这里只放**无法用现有参数表达**的选项；能直接加字段的优先加字段。
    std::map<std::string, std::string> extra_options;

    // 便捷读取。
    int64_t extraInt(const std::string& key, int64_t def) const;
    bool extraBool(const std::string& key, bool def) const;
    std::string extraStr(const std::string& key,
                         const std::string& def = "") const;
};

inline int64_t ExportOptions::extraInt(const std::string& key, int64_t def) const {
    return extra_get_int(extra_options, key, def);
}

inline bool ExportOptions::extraBool(const std::string& key, bool def) const {
    return extra_get_bool(extra_options, key, def);
}

inline std::string ExportOptions::extraStr(const std::string& key,
                                           const std::string& def) const {
    return extra_get_str(extra_options, key, def);
}

}  // namespace torch::onnx
