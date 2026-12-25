/*
 * 纯 C++ AOTInductor（AOTI）导出 —— 对齐 Python 版
 * torch._inductor.aoti_compile_and_package() 的能力。
 *
 * ------------------------------------------------------------------
 * 与其它导出机制的区别（本文件是「AOTI .pt2 包」的专属入口）
 * ------------------------------------------------------------------
 *   机制              产物      加载方式                        本项目入口
 *   ----------------  --------  ------------------------------  ----------------
 *   AOTI .pt2 包     .pt2      AOTIModelPackageLoader           export_jit_module_to_pt2
 *                                            （ZIP 归档）      export_nn_module_to_pt2
 *   老式 AOT .pt     .pt       torch.jit.load                   torch::aot::export_jit_module_to_aot
 *                    （TorchScript 归档）
 *   TorchScript       .pt       torch.jit.load                   torch::aot::export_jit_module_to_aot
 *   pickle           .pkl      torch.load                        （见 PickleWriter.java）
 *
 * 三者的关键差别：
 *   1. **.pt2 包**是 ZIP 归档，内含 data/aotinductor/<model>/ 目录下的
 *      wrapper.so / wrapper.cpp / wrapper_metadata.json，运行时通过
 *      dlopen + dlsym 调用 AOTInductorModelContainer* 这套 C ABI。
 *   2. **老式 AOT .pt / TorchScript .pt** 是 TorchScript 归档（zip + pickle），
 *      运行时由 libtorch 的 ScriptModule 解释执行，没有独立的 .so。
 *   3. **pickle** 只是 Python 对象的序列化，不是可执行模型。
 *
 * 换句话说：.pt2 需要「编译」这一步（生成 .so），老 AOT / TorchScript
 * 不需要；.pt2 加载时需要 AOTIModelPackageLoader，老 AOT 用 JitModule。
 *
 * ------------------------------------------------------------------
 * 包结构（与 Python 100% 对齐）
 * ------------------------------------------------------------------
 *   <root>/archive_format                        -> "pt2"
 *   <root>/archive_version                       -> "0"
 *   <root>/.data/version                         -> "6\n"
 *   <root>/byteorder                              -> "little"
 *   <root>/.data/serialization_id                 -> 40 位十六进制串
 *   <root>/data/aotinductor/<model>/<name>.wrapper.so
 *   <root>/data/aotinductor/<model>/<name>.wrapper.cpp
 *   <root>/data/aotinductor/<model>/<name>.wrapper_metadata.json
 *
 * 详见 aoti_package_format.h。
 *
 * 本文件是「JavaCPP 可解析」的声明头：JavaCPP Parser 只会看到下面这些
 * 简单声明，真正的实现放在 aoti_export_impl.h 里（只参与 JNI 编译）。
 */
#pragma once

// ModuleForwardFunction typedef（见 module_forward_function.h）。
#include "module_forward_function.h"

#include <torch/csrc/jit/api/module.h>
#include <torch/nn/module.h>

#include <cstdint>
#include <string>
#include <vector>

namespace torch {
namespace aoti {

// ---------------------------------------------------------------------------
// 导出选项（Java 侧对应 org.bytedeco.pytorch.aoti.AOTIExportOptions）
// ---------------------------------------------------------------------------

/**
 * AOTI 导出选项。
 *
 * 为了让 JavaCPP 能映射成 Java 对象，这里用「扁平的 POD + 简单类型」，
 * 由 C++ 侧的工厂函数从 Java 传入的原始参数组装。
 */
struct ExportOptions {
    /** 输出目录（生成 model.so / model.pt2 / 中间产物）。 */
    std::string output_dir;
    /** 模型名（写进元数据，也是 pt2 内 data/aotinductor/ 下的目录名）。 */
    std::string model_name = "model";
    /** 目标设备："cpu" / "cuda" / "mps"。 */
    std::string device = "cpu";
    /** 是否输出详细日志。 */
    bool verbose = false;
    /** 是否同时产出 .pt2 包。 */
    bool make_pt2 = true;
    /** libtorch 的 include 目录（用于编译 .so）。为空时自动探测。 */
    std::string torch_include_dir;
    /** libtorch 的库目录（用于链接 .so）。为空时自动探测。 */
    std::string torch_lib_dir;
    /** 编译器（clang++ / c++）。为空时自动探测。 */
    std::string compiler;
};

// ---------------------------------------------------------------------------
// 导出结果（Java 侧对应 org.bytedeco.pytorch.aoti.AOTIExportResult）
// ---------------------------------------------------------------------------

/**
 * 导出结果。
 *
 * JavaCPP 对返回结构体 / 返回 std::string 的支持有限，为了让 Java 侧
 * 简单好用，这里用「输出参数」形式：把结果写进几个 std::string& 形参。
 * Java 侧对应 org.bytedeco.pytorch.aoti.AOTIExportResult 的静态工厂。
 */
struct ExportResult {
    /** model.so 路径（若编译成功）。 */
    std::string so_path;
    /** model.pt2 路径（若打包成功）。 */
    std::string pt2_path;
    /** 生成的 wrapper.cpp 路径。 */
    std::string wrapper_cpp_path;
    /** 输入个数。 */
    int64_t num_inputs = 0;
    /** 输出个数。 */
    int64_t num_outputs = 0;
};

// ---------------------------------------------------------------------------
// 主导出接口
// ---------------------------------------------------------------------------

/**
 * 把 TorchScript 模块导出成 AOTI .pt2 包。
 *
 * 这是 Python 里
 *     torch._inductor.aoti_compile_and_package(ep, package_path="x.pt2")
 * 的纯 C++ 等价物（不含 kernel 融合优化，语义等价、加载路径完全一致）。
 *
 * @param module          TorchScript 模块
 * @param example_inputs  示例输入（决定输入元信息与形状）
 * @param options         导出选项
 * @return 导出结果
 */
ExportResult export_jit_module_to_pt2(const torch::jit::Module& module,
                                      const std::vector<at::Tensor>& example_inputs,
                                      const ExportOptions& options);

/**
 * 把 eager C++ 模块导出成 AOTI .pt2 包。
 *
 * forward_fn 的说明见 torch::onnx::export_nn_module_to_bytes。
 */
ExportResult export_nn_module_to_pt2(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const ExportOptions& options,
    const ModuleForwardFunction& forward_fn);

// ---------------------------------------------------------------------------
// 扁平化的 Java 友好入口
// ---------------------------------------------------------------------------
//
// JavaCPP 对 "返回结构体 + 结构体参数" 的支持需要 @Namespace/@Opaque 等
// 额外标注，而且结构体里含 std::string 时映射比较脆弱；用
// "std::string& 输出参数" 也需要 Java 侧的数组技巧。
// 这里改用最朴素但最稳的形式：返回值是 std::string，内容用 \n 分隔。

/**
 * Java 友好入口：导出 TorchScript 模块到 .pt2。
 *
 * @param module          TorchScript 模块
 * @param example_inputs  示例输入
 * @param output_dir      输出目录
 * @param model_name      模型名
 * @param device          设备名
 * @param make_pt2        是否打包 .pt2
 * @param verbose         是否打印详细日志
 * @param torch_include_dir libtorch include 目录（可为空）
 * @param torch_lib_dir     libtorch 库目录（可为空）
 * @param compiler          编译器（可为空）
 * @return "so_path\npt2_path\nwrapper_cpp_path\nnum_inputs\nnum_outputs"；
 *         失败时返回空字符串（错误信息见 stderr）。
 */
std::string export_jit_module_to_pt2_flat(
    const torch::jit::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& output_dir,
    const std::string& model_name,
    const std::string& device,
    bool make_pt2,
    bool verbose,
    const std::string& torch_include_dir,
    const std::string& torch_lib_dir,
    const std::string& compiler);

/**
 * Java 友好入口：导出 eager 模块到 .pt2。
 *
 * @return 同 export_jit_module_to_pt2_flat；失败时返回空字符串。
 */
std::string export_nn_module_to_pt2_flat(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& output_dir,
    const std::string& model_name,
    const std::string& device,
    bool make_pt2,
    bool verbose,
    const std::string& torch_include_dir,
    const std::string& torch_lib_dir,
    const std::string& compiler,
    const ModuleForwardFunction& forward_fn);

/**
 * Java 友好入口：导出「多输入（Map 型）」eager 模块到 .pt2。
 *
 * 推荐系统模型大多形如
 *     forward(Map<String, Tensor> sparse, Map<String, Tensor> dense)
 * 单张量回调表达不了这种结构化输入。这里的 forward 回调一次拿到
 * 全部输入张量（摊平的列表），Java 侧负责按固定顺序还原成 Map。
 *
 * @return 同 export_jit_module_to_pt2_flat；失败时返回空字符串。
 */
std::string export_nn_module_multi_to_pt2_flat(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& output_dir,
    const std::string& model_name,
    const std::string& device,
    bool make_pt2,
    bool verbose,
    const std::string& torch_include_dir,
    const std::string& torch_lib_dir,
    const std::string& compiler,
    const ModuleMultiForwardFunction& forward_fn);

/**
 * 从「Java 侧已 trace 好、并把 present K/V 提升成图输出」的图导出 AOTI .pt2。
 *
 * <p><b>为什么需要</b>：{@code export_nn_module_multi_to_pt2_flat} 在 C++
 * 内部完成 trace，Java 侧拿不到图，也就无法把 present K/V
 * {@code g.registerOutput(v)} 提升成图输出 —— 结果导出的 .pt2
 * 只有 1 个输出（logits），KV cache 形同虚设。</p>
 *
 * <p>本函数让 Java 侧自己 trace（{@code trace_nn_module_multi_for_java}）
 * + 提升输出，再把图交给 AOTI 打包。产物有 57 个输出
 * （logits + 28×2 个 present K/V），可以真正做增量解码。</p>
 *
 * @param graph           已 trace 的图（Java 侧持有 shared_ptr）
 * @param example_inputs  示例输入（ids + 每层 past K/V）
 * @return 与 export_nn_module_multi_to_pt2_flat 相同的格式串；失败返回空串。
 */
std::string export_graph_to_pt2_flat(
    std::shared_ptr<torch::jit::Graph> graph,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& output_dir,
    const std::string& model_name,
    const std::string& device,
    bool make_pt2,
    bool verbose,
    const std::string& torch_include_dir,
    const std::string& torch_lib_dir,
    const std::string& compiler);

// ---------------------------------------------------------------------------
// 包结构查询工具（用于测试与校验）
// ---------------------------------------------------------------------------

/**
 * 列出 .pt2 包内的全部条目路径（按写入顺序，根目录前缀已去掉）。
 *
 * 用于 Java 侧断言「包结构与 Python 一致」。
 */
std::vector<std::string> list_pt2_entries(const std::string& pt2_path);

/**
 * 读取 .pt2 包内某个文本条目的内容。
 *
 * @param pt2_path 包路径
 * @param entry    条目路径（相对包根，例如 "data/aotinductor/model/x.wrapper_metadata.json"）
 * @return 条目内容；条目不存在时返回空字符串。
 */
std::string read_pt2_text_entry(const std::string& pt2_path,
                                const std::string& entry);

// ---------------------------------------------------------------------------
// 产物类型判定（明确区分 .pt2 / 老 AOT .pt / TorchScript / pickle）
// ---------------------------------------------------------------------------

/** 产物类型枚举。 */
enum class ArtifactKind : int32_t {
    /** 无法识别。 */
    UNKNOWN = 0,
    /** AOTI .pt2 包（ZIP 归档，含 data/aotinductor/）。 */
    AOTI_PT2 = 1,
    /** 老式 AOT / TorchScript .pt（ZIP 归档，含 code/ 与 data.pkl）。 */
    TORCHSCRIPT_PT = 2,
    /** pickle 文件。 */
    PICKLE = 3,
};

/**
 * 判定产物类型。
 *
 * 判定规则（不依赖文件名扩展名，看内容）：
 *   * 是 ZIP 且含 "archive_format" 记录且内容为 "pt2" -> AOTI_PT2
 *   * 是 ZIP 且含 "code/" 前缀的条目 -> TORCHSCRIPT_PT
 *   * 以 "PK" 开头但结构不符 -> UNKNOWN
 *   * 否则按 pickle 魔数判定 -> PICKLE
 */
ArtifactKind detect_artifact_kind(const std::string& path);

}  // namespace aoti
}  // namespace torch

// 关键：必须在所有声明之后包含实现头。JavaCPP 生成的 jnitorch.cpp
// 只会展开本文件，若不包含 aoti_export_impl.h，export_jit_module_to_pt2 /
// export_nn_module_to_pt2 / list_pt2_entries 等 inline 定义就进不了
// JNI 编译单元，链接期符号缺失，运行期跳转到 pc=0x0 直接 SIGSEGV。
//
// 注意：实现头不能反向 include 本文件（否则 ExportOptions 枚举还没声明
// 就被使用），所以声明在前、实现头在文件末尾引入。
//
// 重要：这个 #include 必须位于所有 namespace 之外！如果放在
// `namespace torch { namespace aoti {` 内部，实现文件里的 `namespace torch {`
// 会变成嵌套的 `torch::aoti::torch`，从而让 `torch::jit::Module` /
// `torch::nn::Module` 全部解析失败。
#include "aoti_export_impl.h"
