package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;
import org.bytedeco.pytorch.autograd.*;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Inductor IR → C++ 源码生成器（生成 AOTI {@code model.so}）。
 *
 * <p>产出的 C++ 是一个完整、可被标准 AOTI 宿主加载的 {@code model.so}：
 * 它定义了 libtorch 的 {@code AOTInductorModel} 类（而不是自定义类 ——
 * 容器 {@code AOTInductorModelContainer} 内部就是按这个类型创建模型的），
 * 并导出 AOTI C ABI 符号。
 *
 * <p><b>直线代码</b>：{@code run_impl} 里每个 IR 节点一条 C++ 调用，
 * 没有解释器 / dispatcher 的间接跳转：
 *
 * <pre>
 *   // aten::mm
 *   {
 *     int64_t osz[] = {1, 1024};
 *     int32_t odt = aoti_torch_dtype_bfloat16();
 *     int32_t olay = aoti_torch_layout_strided();
 *     int32_t odev = aoti_torch_device_type_mps();
 *     int32_t oidx = 0; int32_t opin = 0;
 *     AtenTensorHandle out_ = nullptr;
 *     inductor_check(aoti_torch_aten_new_empty(
 *         nullptr, osz, 2, &odt, &olay, &odev, oidx, &opin, &out_), "new_empty");
 *     inductor_check(aoti_torch_mps_mm_out(out_, t12, t13), "aten::mm");
 *     t14 = out_;
 *   }
 * </pre>
 *
 * <p><b>两条算子路径</b>（与 Python 官方 AOTI 一致）：
 * <ol>
 *   <li><b>设备原生</b>：{@code aoti_torch_{device}_{op}(...)}。
 *       libtorch 已导出 467 个这样的符号（MPS 有 145 个），
 *       直接进 device kernel，零 dispatcher 开销。</li>
 *   <li><b>dispatcher 兜底</b>：{@code aoti_torch_call_dispatcher("aten::x", "", stack)}。
 *       覆盖所有 aten 算子；libtorch 内部按张量设备分派，
 *       所以 MPS 张量也能正确跑（只是多一层 dispatch）。</li>
 * </ol>
 *
 * <p><b>句柄所有权</b>（关键，容易 double free）：
 * <ul>
 *   <li>{@code run_impl} 约定：<b>输入句柄被偷走</b>（必须置 nullptr），
 *       <b>输出句柄所有权转交调用方</b>。</li>
 *   <li>原生算子返回的新句柄直接赋给 IR value，最终交给输出槽位。</li>
 *   <li>dispatcher 路径要把 {@code AtenTensorHandle} 包成
 *       {@code torch::stable::Tensor} 才能进 StableIValue stack ——
 *       而 {@code stable::Tensor} 会<b>接管</b>句柄所有权并在析构时释放，
 *       所以必须先「窃取」原始句柄（置 nullptr）再包装。</li>
 * </ul>
 */
public final class InductorCodegen {

    private final String device;
    private final InductorIr.Graph graph;
    /** value 名 → C++ 变量名。 */
    private final Map<String, String> varNames = new HashMap<>();
    /** 走 dispatcher 兜底的算子（去重）。 */
    public final Set<String> fallbackOps = new LinkedHashSet<>();
    /** 用了原生 AOTI 算子的种类（去重）。 */
    public final Set<String> nativeOps = new LinkedHashSet<>();
    /** 未能生成代码的节点。 */
    public final List<String> skipped = new ArrayList<>();
    /** 已经声明过 C++ 变量的 value 名（避免重复声明）。 */
    private final Set<String> declaredValues = new LinkedHashSet<>();
    /** 常量 blob 的文件名（运行期 mmap 用）。 */
    private final String constantsBinName;
    /**
     * 编译目标设备的 DeviceType 序号。
     *
     * <p>★ 为什么必须有这个 ★
     *
     * <p>图里 {@code aten::arange} 的 {@code device:Device?} 参数来自一个
     * {@code prim::Constant} 节点，它的属性在 TorchScript 里存成
     * <b>字符串</b>（{@code "mps:0"}）。但 JavaCPP 读
     * {@code JitNode.s(Symbol)} 拿到的是 {@code @ByRef std::string} 的
     * <b>悬垂引用</b> —— 返回值是空的（raw bytes 全 0）。
     *
     * <p>后果：捕获到的 Device 常量 ordinal = 0（CPU），于是
     * {@code arange} 在 CPU 上造出 position 表，再喂给 MPS 上的算子 →
     * 运行期 "Passed CPU tensor to MPS op" 报错。
     *
     * <p>解法：Device 常量<b>不依赖图里的字符串</b>，直接用编译时的
     * 目标设备（{@code InductorCompiler.Options.device}）。这与官方
     * AOTI 的行为一致 —— 导出时就知道目标平台，图里的 device 只是
     * 一个冗余标注。
     */
    private final int targetDeviceOrdinal;

    /** 编译目标设备的 DeviceType 序号（CPU=0 CUDA=1 XPU=12 MPS=13 Meta=14）。 */
    static int deviceOrdinal(String deviceKey) {
        if (deviceKey == null) {
            return 0;
        }
        switch (deviceKey.toLowerCase(Locale.ROOT)) {
            case "cpu":   return 0;
            case "cuda":  return 1;
            case "xpu":   return 12;
            case "mps":   return 13;
            case "meta":  return 14;
            default:      return 0;
        }
    }

    public InductorCodegen(String device, InductorIr.Graph graph) {
        this(device, graph, "model.constants.bin");
    }

    public InductorCodegen(String device, InductorIr.Graph graph,
                           String constantsBinName) {
        this.device = device;
        this.graph = graph;
        this.constantsBinName = constantsBinName;
        this.targetDeviceOrdinal = deviceOrdinal(device);
    }

    // ==================================================================
    // 入口
    // ==================================================================

    /** 生成完整的 wrapper.cpp 源码。 */
    public String generate() {
        for (InductorIr.Buffer b : graph.inputs) {
            varNames.put(b.value.name, sanitize(b.value.name));
        }
        for (InductorIr.Buffer b : graph.outputs) {
            varNames.put(b.value.name, sanitize(b.value.name));
        }

        StringBuilder code = new StringBuilder();
        code.append("// ============================================================\n");
        code.append("// 由 org.bytedeco.pytorch Java Inductor 生成（零 Python）\n");
        code.append("// 设备: ").append(device).append("\n");
        code.append("// 节点数: ").append(graph.nodes.size()).append("\n");
        code.append("// 常量数: ").append(graph.constants.size()).append("\n");
        code.append("// ============================================================\n\n");
        // 常量文件名（运行期 mmap 用）
        code.append("#define AOTI_CONSTANTS_BIN_NAME \"")
                .append(constantsBinName).append("\"\n\n");
        code.append(headers());
        code.append(helpers());
        code.append(metaTables());
        code.append(modelImpl());
        code.append(sharedAbiInclude());
        return code.toString();
    }

    // ==================================================================
    // 头部
    // ==================================================================

    private String headers() {
        StringBuilder h = new StringBuilder();
        h.append("#include <torch/csrc/inductor/aoti_torch/c/shim.h>\n");
        h.append("#include <torch/csrc/inductor/aoti_torch/generated/c_shim_aten.h>\n");
        h.append("#include <torch/csrc/inductor/aoti_torch/generated/c_shim_")
                .append(device).append(".h>\n");
        h.append("#include <torch/csrc/stable/tensor_struct.h>\n");
        h.append("#include <torch/csrc/stable/stableivalue_conversions.h>\n");
        h.append("#include <torch/csrc/inductor/aoti_runtime/interface.h>\n");
        h.append("#include <torch/csrc/inductor/aoti_runtime/model.h>\n");
        h.append("#include <torch/csrc/inductor/aoti_runtime/model_base.h>\n");
        h.append("#include <torch/csrc/inductor/aoti_runtime/model_container.h>\n");
        h.append("#include <torch/csrc/inductor/aoti_runtime/utils.h>\n");
        // ATen 直调路径（带 list / optional 参数的算子）。
        //
        // ★ at::Tensor 的**成员方法**直接吃 IntArrayRef ★
        //   at::Tensor v = s.view(at::IntArrayRef(shape));
        //   at::Tensor r = at::rms_norm(v, at::IntArrayRef(shape), w, eps);
        // 而自由函数 at::view / at::expand / at::contiguous 在
        // ATen/ops/*.h 里只暴露在 `namespace symint` 模板里
        // （要用 at::_ops::xxx::call + SymIntArrayRef），所以走成员方法。
        h.append("#include <ATen/ATen.h>\n");
        h.append("#include <ATen/core/dispatch/Dispatcher.h>\n");
        h.append("#include <ATen/core/ivalue.h>\n");
        h.append("#include <ATen/core/List.h>\n");
        h.append("#include <ATen/ops/cat.h>\n");
        h.append("#include <ATen/ops/rms_norm.h>\n");
        h.append("#include <ATen/ops/scaled_dot_product_attention.h>\n");
        h.append("#include <ATen/ops/embedding.h>\n");
        h.append("#include <ATen/ops/arange.h>\n");
        h.append("#include <ATen/ops/transpose.h>\n");
        h.append("#include <ATen/ops/unsqueeze.h>\n");
        h.append("#include <ATen/ops/narrow.h>\n");
        h.append("#include <ATen/ops/matmul.h>\n");
        h.append("#include <ATen/ops/t.h>\n");
        h.append("#include <ATen/ops/slice.h>\n");
        h.append("#include <ATen/ops/expand.h>\n");
        h.append("#include <ATen/ops/contiguous.h>\n");
        h.append("#include <ATen/ops/view.h>\n");
        h.append("#include <ATen/ops/reshape.h>\n");
        h.append("#include <ATen/ops/permute.h>\n");
        h.append("#include <ATen/ops/where.h>\n");
        h.append("#include <ATen/ops/index_select.h>\n");
        h.append("#include <ATen/ops/softmax.h>\n");
        h.append("#include <ATen/ops/log_softmax.h>\n");
        h.append("#include <ATen/ops/add.h>\n");
        h.append("#include <ATen/ops/sub.h>\n");
        h.append("#include <ATen/ops/mul.h>\n");
        h.append("#include <ATen/ops/div.h>\n");
        h.append("#include <ATen/ops/pow.h>\n");
        h.append("#include <ATen/ops/neg.h>\n");
        h.append("#include <ATen/ops/exp.h>\n");
        h.append("#include <ATen/ops/sin.h>\n");
        h.append("#include <ATen/ops/cos.h>\n");
        h.append("#include <ATen/ops/silu.h>\n");
        h.append("#include <ATen/ops/sigmoid.h>\n");
        h.append("#include <ATen/ops/tanh.h>\n");
        h.append("#include <ATen/ops/log.h>\n");
        h.append("#include <ATen/ops/sqrt.h>\n");
        h.append("#include <ATen/ops/abs.h>\n");
        h.append("#include <ATen/ops/clone.h>\n");
        h.append("#include <ATen/ops/squeeze.h>\n");
        h.append("#include <ATen/ops/index.h>\n");
        h.append("#include <cstdio>\n");
        h.append("#include <cstring>\n");
        h.append("#include <exception>\n");
        h.append("#include <string>\n");
        h.append("#include <unordered_map>\n");
        h.append("#include <utility>\n");
        h.append("#include <vector>\n");
        // 外部常量 blob：运行期从 .so 同目录的文件 mmap 进来。
        //
        // ★ 为什么不用 .incbin 把常量嵌进 .so ★
        // 0.6B 模型的权重约 1.5GB。链接期 ld64 要把它整个映射进内存，
        // 峰值轻松 3GB+，加上 JVM 堆 + 模型权重，内核直接 SIGKILL
        // （实测进程被静默杀掉，磁盘也不够）。
        //
        // 所以改成：常量写成独立的 .bin 文件，.so 里只记路径，
        // 运行期用 mmap 读进来（AOTI 的 update_constants_from_blob 语义）。
        // 这与 ONNX 的 external data 语义一致。
        h.append("#include <fcntl.h>\n");
        h.append("#include <sys/mman.h>\n");
        h.append("#include <sys/stat.h>\n");
        h.append("#include <unistd.h>\n");
        h.append("#include <dlfcn.h>\n");
        h.append("\n");
        return h.toString();
    }

    /** 运行时辅助函数（StableIValue 打包）。 */
    private String helpers() {
        StringBuilder b = new StringBuilder();
        b.append("namespace torch::aot_inductor {\n\n");
        b.append("namespace {\n");
        b.append("using namespace torch::aot_inductor;\n\n");
        b.append("static thread_local std::string g_inductor_last_error;\n\n");
        b.append("// 运行期错误记录：把 AOTITorchError 变成可读的诊断信息。\n");
        b.append("//\n");
        b.append("// ★ 失败即抛异常 ★\n");
        b.append("// 早期版本只返回 false（调用方直接 return），\n");
        b.append("// 结果 run_impl 中途退出、输出槽位保持 nullptr，\n");
        b.append("// Java 侧拿到 undefined tensor 却**看不到任何错误**。\n");
        b.append("// 现在抛出 c10::Error，信息会进 stderr 和 AOTInductorGetLastError。\n");
        b.append("static inline bool inductor_check(AOTITorchError err,\n");
        b.append("                                 const char* what) {\n");
        b.append("  if (err != AOTI_TORCH_SUCCESS) {\n");
        b.append("    g_inductor_last_error =\n");
        b.append("        std::string(what) + \" failed, code=\" + std::to_string((int)err);\n");
        b.append("    throw c10::Error(g_inductor_last_error);\n");
        b.append("  }\n");
        b.append("  return true;\n");
        b.append("}\n\n");
        // 抛异常 / 类型错误时的错误记录。
        //
        // c10::IValue 直连路径用的是 callBoxed —— 里面的 aten 算子
        // 出错时抛的是 C++ 异常（c10::Error），不是 AOTITorchError。
        // 所以要有个单独的记录函数，把异常信息存进
        // g_inductor_last_error，让 Java 侧能读出来。
        //
        // ★ 为什么是 throw 而不是只记录 ★
        //
        // 早期版本这里只记录不抛，于是 run_impl 中途 return，
        // output_handles[0] 保持 nullptr —— Java 侧拿到的是
        // 一个 **undefined tensor**（dtype=Undefined, numel=0），
        // 完全没有错误信息，排查起来极其痛苦（会误以为是数值问题）。
        //
        // 抛 c10::Error 之后，异常会一路传到 AOTI_RUNTIME_TRY
        // （在 aoti_shared_abi.h 里），那里会：
        //   1) 把错误信息打到 stderr；
        //   2) 通过 AOTInductorGetLastError 暴露给 Java 侧。
        b.append("// 记录并抛出运行期错误。\n");
        b.append("//\n");
        b.append("// 抛出的是 c10::Error（std::exception 子类），\n");
        b.append("// 会被 AOTI 运行期的 AOTI_RUNTIME_TRY 捕获，\n");
        b.append("// 错误信息既进 stderr，也进 AOTInductorGetLastError。\n");
        b.append("static inline void inductor_fail(const std::string& msg) {\n");
        b.append("  g_inductor_last_error = msg;\n");
        b.append("  throw c10::Error(msg);\n");
        b.append("}\n\n");
        b.append("// 把 AtenTensorHandle 打包成 StableIValue（张量参数）。\n");
        b.append("//\n");
        b.append("// 所有权：stable::Tensor 会接管句柄并在析构时释放，\n");
        b.append("// 所以这里必须先把调用方的句柄置空（窃取），避免 double free。\n");
        b.append("static inline StableIValue stable_from_tensor(AtenTensorHandle* handle) {\n");
        b.append("  torch::stable::Tensor t(*handle);\n");
        b.append("  *handle = nullptr;\n");
        b.append("  return torch::stable::detail::from(t);\n");
        b.append("}\n\n");
        // ---- AOTI 常量 → at:: 的类型转换 ---------------------------
        //
        // aoti_torch_dtype_*() 返回的是 AOTI 自己编号的 ScalarType，
        // 跟 at::ScalarType 的数值**不一定一致**
        // （AOTI 把它们藏起来就是为了不让外部依赖具体数值）。
        // 所以必须**跟函数返回值比对**，不能硬编码数字
        // （实测 aoti_torch_dtype_float32() == 6，
        //   而 at::kFloat == 6 也是巧合 —— 不能依赖这种巧合）。
        b.append("static inline at::ScalarType inductor_dtype(int32_t dt) {\n");
        b.append("  if (dt == aoti_torch_dtype_float32()) return at::kFloat;\n");
        b.append("  if (dt == aoti_torch_dtype_float16()) return at::kHalf;\n");
        b.append("  if (dt == aoti_torch_dtype_bfloat16()) return at::kBFloat16;\n");
        b.append("  if (dt == aoti_torch_dtype_float64()) return at::kDouble;\n");
        b.append("  if (dt == aoti_torch_dtype_int64()) return at::kLong;\n");
        b.append("  if (dt == aoti_torch_dtype_int32()) return at::kInt;\n");
        b.append("  if (dt == aoti_torch_dtype_int16()) return at::kShort;\n");
        b.append("  if (dt == aoti_torch_dtype_int8()) return at::kChar;\n");
        b.append("  if (dt == aoti_torch_dtype_uint8()) return at::kByte;\n");
        b.append("  if (dt == aoti_torch_dtype_bool()) return at::kBool;\n");
        b.append("  return at::kFloat;\n");
        b.append("}\n\n");
        b.append("static inline at::Layout inductor_layout(int32_t lay) {\n");
        b.append("  return lay == aoti_torch_layout_sparse_coo() ? at::kSparse : at::kStrided;\n");
        b.append("}\n\n");
        b.append("static inline at::Device inductor_device(int32_t dev, int32_t idx) {\n");
        b.append("  if (dev == aoti_torch_device_type_cpu()) return at::Device(at::kCPU);\n");
        b.append("  if (dev == aoti_torch_device_type_cuda()) return at::Device(at::kCUDA, idx);\n");
        b.append("  if (dev == aoti_torch_device_type_meta()) return at::Device(at::kMeta);\n");
        b.append("  if (dev == aoti_torch_device_type_xpu()) return at::Device(at::kXPU, idx);\n");
        b.append("  if (dev == aoti_torch_device_type_mps()) return at::Device(at::kMPS, idx);\n");
        b.append("  return at::Device(at::kCPU);\n");
        b.append("}\n\n");
        // DeviceType 序号 → at::Device（给 stable_from_device 用）
        b.append("static inline at::Device inductor_device_by_ordinal(\n");
        b.append("    int32_t dev_type, int32_t dev_index) {\n");
        b.append("  switch (dev_type) {\n");
        b.append("    case 0:  return at::Device(at::kCPU);\n");
        b.append("    case 1:  return at::Device(at::kCUDA, dev_index);\n");
        b.append("    case 12: return at::Device(at::kXPU, dev_index);\n");
        b.append("    case 13: return at::Device(at::kMPS, dev_index);\n");
        b.append("    case 14: return at::Device(at::kMeta);\n");
        b.append("    default: return at::Device(at::kCPU);\n");
        b.append("  }\n");
        b.append("}\n\n");

        // ---- 句柄拷贝（引用计数 +1，源张量不变）--------------------
        //
        // ★ 为什么不能用 aoti_torch_new_tensor_handle ★
        //
        // aoti_torch/utils.h 里：
        //   inline AtenTensorHandle new_tensor_handle(at::Tensor&& tensor) {
        //     at::Tensor* new_tensor = new at::Tensor(std::move(tensor));
        //     ...
        //   }
        // 它把张量**搬走** —— 源张量随即变成 moved-from（空张量）。
        // 用它做「复制」会把源 SSA 值掏空，
        // 下游 to_ivalue 解引用空张量 → SIGSEGV。
        //
        // 正确做法：用 at::Tensor 的**拷贝构造**（共享存储、引用计数 +1）：
        //   new at::Tensor(*src)   ← 源张量完好
        b.append("static inline AtenTensorHandle inductor_copy_handle(\n");
        b.append("    AtenTensorHandle src) {\n");
        b.append("  if (src == nullptr) {\n");
        b.append("    return nullptr;\n");
        b.append("  }\n");
        b.append("  at::Tensor* t = reinterpret_cast<at::Tensor*>(src);\n");
        b.append("  // 拷贝构造：共享存储，引用计数 +1，源张量保持不变。\n");
        b.append("  return reinterpret_cast<AtenTensorHandle>(new at::Tensor(*t));\n");
        b.append("}\n\n");

        // ★ 常量专用：复制一份句柄再打包 ★
        //
        // 常量句柄归模型所有（constants_ 里存着），不能被 dispatcher
        // 拿走释放 —— 否则跑完一次 run_impl，常量就没了，
        // 第二次跑就崩在 aoti_torch_new_tensor_handle。
        //
        // 拷贝一份句柄（引用计数 +1），每次使用都拿一份新的引用，
        // 常量本体一直有效。
        b.append("static inline StableIValue stable_from_const_tensor(AtenTensorHandle src) {\n");
        b.append("  AtenTensorHandle copy = inductor_copy_handle(src);\n");
        b.append("  if (copy == nullptr) {\n");
        b.append("    return torch::stable::detail::from(torch::stable::Tensor(nullptr));\n");
        b.append("  }\n");
        b.append("  torch::stable::Tensor t(copy);\n");
        b.append("  return torch::stable::detail::from(t);\n");
        b.append("}\n\n");

        // ---- 非破坏性的句柄 → stable::Tensor --------------------------
        //
        // ★ 为什么需要这个 ★
        //
        // stable::Tensor 会**接管** AtenTensorHandle 的所有权
        // （析构时释放）。如果直接把模型持有的句柄包进去：
        //   - 该句柄的引用计数被消耗掉
        //   - 下游算子再用到同一个 SSA 值时就拿到已失效的对象
        //
        // 早期版本对**中间值**用 stable_from_tensor（窃取），
        // 结果同一个 SSA 值被多个下游消费时（比如 t9684 被用 3 次），
        // 第二次之后拿到 nullptr → aoti_torch_new_tensor_handle 段错误。
        //
        // ★★ 关键：aoti_torch_new_tensor_handle 是 move 语义 ★★
        //
        // aoti_torch/utils.h 里：
        //   inline AtenTensorHandle new_tensor_handle(at::Tensor&& tensor) {
        //     at::Tensor* new_tensor = new at::Tensor(std::move(tensor));
        //     ...
        //   }
        // 它把张量**搬走** —— 源张量随即变成 moved-from（空张量）。
        // 用它做「复制」会把源 SSA 值掏空，
        // 下游 to_ivalue 解引用空张量 → SIGSEGV。
        //
        // 正确做法：用 at::Tensor 的**拷贝构造**（共享存储、引用计数 +1）：
        //   new at::Tensor(*src)   ← 源张量完好
        b.append("static inline torch::stable::Tensor inductor_stable_tensor(\n");
        b.append("    AtenTensorHandle src) {\n");
        b.append("  AtenTensorHandle copy = inductor_copy_handle(src);\n");
        b.append("  if (copy == nullptr) {\n");
        b.append("    return torch::stable::Tensor(nullptr);\n");
        b.append("  }\n");
        b.append("  return torch::stable::Tensor(copy);\n");
        b.append("}\n\n");
        b.append("static inline StableIValue stable_from_tensor_borrow(\n");
        b.append("    AtenTensorHandle* handle) {\n");
        b.append("  // 不夺取所有权：拷贝一份句柄再包装。\n");
        b.append("  // 这样同一个 SSA 值可以被多个下游算子消费。\n");
        b.append("  return torch::stable::detail::from(\n");
        b.append("      inductor_stable_tensor(*handle));\n");
        b.append("}\n\n");
        // ---- None（optional 参数没给值）--------------------------
        //
        // 官方 torch/csrc/stable/ops.h 里 optional 参数的「没给」就是
        // from(std::nullopt) / from(nullptr)。StableIValue 支持 None。
        b.append("static inline StableIValue stable_from_none() {\n");
        b.append("  return torch::stable::detail::from(nullptr);\n");
        b.append("}\n\n");

        // ---- Device 参数 ------------------------------------------
        //
        // arange 的 device:Device? 参数。
        //
        // ★ DeviceType 的枚举值 ★
        //   CPU=0 CUDA=1 ... XPU=12 MPS=13 Meta=14 ...
        // （torch/headeronly/core/DeviceType.h）
        // 所以不能按「CPU/CUDA/Meta/XPU/MPS」顺序硬编码 ——
        // MPS 是 13，不是 4；Meta 是 14，不是 2。
        b.append("static inline StableIValue stable_from_device(\n");
        b.append("    int32_t dev_type, int32_t dev_index) {\n");
        b.append("  torch::headeronly::DeviceType dt;\n");
        b.append("  switch (dev_type) {\n");
        b.append("    case 0:  dt = torch::headeronly::DeviceType::CPU; break;\n");
        b.append("    case 1:  dt = torch::headeronly::DeviceType::CUDA; break;\n");
        b.append("    case 12: dt = torch::headeronly::DeviceType::XPU; break;\n");
        b.append("    case 13: dt = torch::headeronly::DeviceType::MPS; break;\n");
        b.append("    case 14: dt = torch::headeronly::DeviceType::Meta; break;\n");
        b.append("    default: dt = torch::headeronly::DeviceType::CPU; break;\n");
        b.append("  }\n");
        b.append("  return torch::stable::detail::from(dt);\n");
        b.append("}\n\n");

        b.append("static inline StableIValue stable_from_int(int64_t v) {\n");
        b.append("  return torch::stable::detail::from(v);\n");
        b.append("}\n\n");
        b.append("static inline StableIValue stable_from_double(double v) {\n");
        b.append("  return torch::stable::detail::from(v);\n");
        b.append("}\n\n");
        b.append("static inline StableIValue stable_from_bool(bool v) {\n");
        b.append("  return torch::stable::detail::from(v);\n");
        b.append("}\n\n");

        // ============================================================
        // ★★★ c10::IValue 直连路径 ★★★
        // ============================================================
        //
        // ★ 为什么不用 StableIValue + aoti_torch_call_dispatcher ★
        //
        // StableIValue 在 C ABI 里就是 uint64_t（见 aoti_torch/c/shim.h:
        //   using StableIValue = uint64_t;）。
        // 对**普通**参数（Tensor / int / double / bool）没问题，
        // 但对 schema 里声明为 optional 的参数（Tensor? / float? / Device?）
        // 就不行：optional 位的 StableIValue 必须是
        // 「指向一个 StableIValue 的指针」（见 stableivalue_conversions.h 的
        //   FromImpl<std::optional<T>>：堆分配 StableIValue*）。
        //
        // 我们之前把内层的值（Tensor 句柄 / double 的比特 / device 打包位）
        // **裸着**塞进 optional 位 —— 那在 libtorch 眼里就是一个野指针。
        // libtorch 的 to_ivalue(...) 一解引用就 SIGSEGV：
        //   SIGSEGV at libtorch_cpu.dylib+0x45fc9e4
        //     to_ivalue(c10::Type::SingletonOrSharedTypePtr<c10::Type> const&,
        //               unsigned long long, unsigned long long)+0x1bc
        //   ↑ aoti_torch_call_dispatcher+0x118
        //     torch::aot_inductor::AOTInductorModel::run_impl(...)+0x788
        //
        // ★ 验证过的三种编码（scripts/inductor_optional_probe.cpp）★
        //   A) 裸值塞 optional 位（= 旧做法） → 段错误
        //   B) from(std::optional<T>) 正确装箱 → 通过
        //   C) c10::Stack + OperatorHandle::callBoxed → 通过
        //
        // ★ 选 C 的理由 ★
        // B 只修好了「optional 的编码」，但 StableIValue 这一层本身
        // 还有很多易错点（list 句柄的生命周期、Device 的位打包、
        // ABI 版本匹配）。而 C 直接用 libtorch **内部**的 IValue 栈 ——
        // 也就是 TorchScript 解释器自己用的那套 —— 语义完全一致，
        // 没有手工编码、没有 ABI 位打包，任意 aten 算子都能走。
        //
        // 代价：需要引 ATen/core/dispatch/Dispatcher.h（libtorch 内部头）。
        // 这不是问题 —— 我们本来就 link 了 libtorch_cpu。
        b.append("// ---- c10::IValue 直连：把 AOTI 句柄变成 IValue ----\n");
        b.append("//\n");
        b.append("// AtenTensorHandle 就是 at::Tensor* 的别名（官方 AOTI 自己就这么转），\n");
        b.append("// 所以可以直接 reinterpret_cast。\n");
        b.append("//\n");
        b.append("// ★ 注意所有权 ★\n");
        b.append("// IValue(at::Tensor) 是**拷贝**张量的 TensorImpl 引用（引用计数 +1），\n");
        b.append("// 不接管 AtenTensorHandle 的所有权 —— 所以原句柄依然有效，\n");
        b.append("// 同一个 SSA 值可以被多个下游算子反复使用。\n");
        b.append("static inline c10::IValue inductor_ivalue(AtenTensorHandle h) {\n");
        b.append("  if (h == nullptr) {\n");
        b.append("    return c10::IValue();\n");
        b.append("  }\n");
        b.append("  return c10::IValue(*reinterpret_cast<at::Tensor*>(h));\n");
        b.append("}\n\n");
        b.append("// int[] → IValue（c10::List<int64_t>）。\n");
        b.append("// TorchScript 的 int[] 就是一个 int list，boxed kernel 会把它\n");
        b.append("// 反序列化成 IntArrayRef。\n");
        b.append("static inline c10::IValue inductor_ivalue_int_list(\n");
        b.append("    const std::vector<int64_t>& v) {\n");
        b.append("  return c10::IValue(c10::List<int64_t>(v));\n");
        b.append("}\n\n");
        b.append("// Tensor[] → IValue（c10::List<at::Tensor>）。\n");
        b.append("static inline c10::IValue inductor_ivalue_tensor_list(\n");
        b.append("    const std::vector<at::Tensor>& v) {\n");
        b.append("  return c10::IValue(c10::List<at::Tensor>(v));\n");
        b.append("}\n\n");
        b.append("// Device → IValue（arange 的 device:Device? 参数）。\n");
        b.append("//\n");
        b.append("// ★ DeviceType 的枚举值 ★\n");
        b.append("//   CPU=0 CUDA=1 ... XPU=12 MPS=13 Meta=14 ...\n");
        b.append("// （torch/headeronly/core/DeviceType.h）\n");
        b.append("// MPS 是 13 不是 4；Meta 是 14 不是 2。\n");
        b.append("static inline c10::IValue inductor_ivalue_device(\n");
        b.append("    int32_t dev_type, int32_t dev_index) {\n");
        b.append("  torch::headeronly::DeviceType dt;\n");
        b.append("  switch (dev_type) {\n");
        b.append("    case 0:  dt = torch::headeronly::DeviceType::CPU; break;\n");
        b.append("    case 1:  dt = torch::headeronly::DeviceType::CUDA; break;\n");
        b.append("    case 12: dt = torch::headeronly::DeviceType::XPU; break;\n");
        b.append("    case 13: dt = torch::headeronly::DeviceType::MPS; break;\n");
        b.append("    case 14: dt = torch::headeronly::DeviceType::Meta; break;\n");
        b.append("    default: dt = torch::headeronly::DeviceType::CPU; break;\n");
        b.append("  }\n");
        b.append("  return c10::IValue(c10::Device(dt, dev_index));\n");
        b.append("}\n\n");
        // ---- dispatcher 句柄缓存 --------------------------------------
        //
        // c10::Dispatcher::findSchemaOrThrow 每次调用都要查一次
        // operatorLookupTable_（哈希查找 + 字符串比较）。
        // 一张图有 2006 个节点、每次推理都跑一遍 —— 缓存下来能省不少。
        //
        // 缓存放在 **函数局部 static** 里：
        //   - 每个算子只查一次（进程级缓存）
        //   - 不需要考虑线程安全（static 局部变量的初始化是线程安全的）
        // ★★ 必须真正缓存（不能每次 findSchemaOrThrow）★★
        //
        // 原来这里直接调 findSchemaOrThrow —— 每次都要做
        // 「字符串 → schema」的查找 + 抛异常检查。
        // 实测这一步一步要查 **400+ 次**（112 narrow + 112 cat +
        // 112 slice + 56 sub + 56 contiguous + 28 silu + 28 sdpa + ...），
        // 纯 CPU 开销就有好几毫秒/token。
        //
        // 改成 static 局部变量缓存：每个算子一辈子只查一次。
        // （C++11 起 static 局部变量的初始化是线程安全的。）
        b.append("// ---- dispatcher 句柄缓存（进程级，每算子只查一次）----\n");
        b.append("static inline c10::OperatorHandle inductor_lookup_op(\n");
        b.append("    const char* name, const char* overload) {\n");
        b.append("  // 用 name+overload 做 key 缓存。\n");
        b.append("  // 查一次之后直接复用，避免每步 400+ 次 schema 查找。\n");
        b.append("  static std::unordered_map<std::string, c10::OperatorHandle> cache;\n");
        b.append("  std::string key(name);\n");
        b.append("  key += '|';\n");
        b.append("  key += overload;\n");
        b.append("  auto it = cache.find(key);\n");
        b.append("  if (it != cache.end()) {\n");
        b.append("    return it->second;\n");
        b.append("  }\n");
        b.append("  auto h = c10::Dispatcher::singleton().findSchemaOrThrow(\n");
        b.append("      name, overload);\n");
        b.append("  cache.emplace(std::move(key), h);\n");
        b.append("  return h;\n");
        b.append("}\n\n");

        // ---- int[] 列表（shape / size / dims）------------------------
        //
        // ★ 官方参考实现 ★
        // torch/csrc/stable/ops.h 的 view() 就是这么写的：
        //   torch::headeronly::IntHeaderOnlyArrayRef shape{...};
        //   torch::stable::detail::from(shape)
        // 说明 dispatcher 路径**能**带 list 参数 ——
        // FromImpl<HeaderOnlyArrayRef<int64_t>> 会建一个 StableListHandle，
        // 逐元素 push_back（每个元素是 StableIValue）。
        b.append("static inline StableIValue stable_from_int_list(\n");
        b.append("    const std::vector<int64_t>& v) {\n");
        b.append("  torch::headeronly::IntHeaderOnlyArrayRef ref(v);\n");
        b.append("  return torch::stable::detail::from(ref);\n");
        b.append("}\n\n");

        // ---- Tensor[] 列表（cat 的输入）------------------------------
        //
        // 从 Impl<std::vector<torch::stable::Tensor>> 走：
        // 每个元素是 stable::Tensor（接管句柄所有权）。
        b.append("static inline StableIValue stable_from_tensor_list(\n");
        b.append("    const std::vector<torch::stable::Tensor>& v) {\n");
        b.append("  return torch::stable::detail::from(v);\n");
        b.append("}\n\n");
        // ---- ATen 直调路径的句柄互转 --------------------------------
        //
        // AtenTensorHandle 就是 at::Tensor* 的别名（官方 AOTI 自己就这么转，
        // 见 torch/csrc/inductor/aoti_torch/utils.h）：
        //   inline at::Tensor* tensor_handle_to_tensor_pointer(AtenTensorHandle h)
        //     { return reinterpret_cast<at::Tensor*>(h); }
        //
        // ★ 为什么需要「直调」这条路 ★
        //
        // 有些 aten 算子的参数不是标量也不是单个张量，而是列表或
        // optional。走 dispatcher 需要把它们打包成 StableIValue，
        // 而 optional 张量 / optional double 在 StableIValue 里
        // 表达起来很啰嗦（要堆分配 StableIValue*）。
        //
        // 而 at:: 的**成员方法**直接吃 IntArrayRef / optional：
        //   at::Tensor v = s.view(at::IntArrayRef(shape));
        //   at::Tensor r = at::rms_norm(v, at::IntArrayRef(shape), weight, eps);
        // 一行就够，没有所有权歧义（at::Tensor 是值语义，拷贝引用计数）。
        b.append("static inline at::Tensor* inductor_th2t(AtenTensorHandle h) {\n");
        b.append("  return reinterpret_cast<at::Tensor*>(h);\n");
        b.append("}\n\n");
        // ★ 解引用版 ★
        //
        // at:: 的自由函数（at::matmul / at::rms_norm / at::silu ...）
        // 要的是 `const at::Tensor&`，而 inductor_th2t 返回的是指针。
        // 所以再包一层 `*`，得到引用。
        //
        // 成员方法（->unsqueeze / ->view / ->t()）用指针版即可，
        // 不用这层。
        b.append("static inline const at::Tensor& inductor_th2tr(AtenTensorHandle h) {\n");
        b.append("  return *reinterpret_cast<at::Tensor*>(h);\n");
        b.append("}\n\n");
        b.append("static inline AtenTensorHandle inductor_t2th(at::Tensor* t) {\n");
        b.append("  return reinterpret_cast<AtenTensorHandle>(t);\n");
        b.append("}\n\n");
        // 把 at::Tensor 结果交回 AOTI 句柄世界（新建一个堆上的 at::Tensor）。
        b.append("static inline AtenTensorHandle inductor_new_handle(at::Tensor&& t) {\n");
        b.append("  return inductor_t2th(new at::Tensor(std::move(t)));\n");
        b.append("}\n\n");
        // ★ 左值重载 ★
        //
        // c10::IValue::toTensor() 返回的是 **const at::Tensor&**，
        // 是个左值 —— 传给上面那个 (at::Tensor&&) 重载编译不过
        // （"candidate function not viable: expects an rvalue"）。
        //
        // 这里用**拷贝构造**（引用计数 +1，源张量不变）而不是 move，
        // 所以源 IValue 依然有效。
        b.append("static inline AtenTensorHandle inductor_new_handle(const at::Tensor& t) {\n");
        b.append("  return inductor_t2th(new at::Tensor(t));\n");
        b.append("}\n\n");
        b.append("// ---- 外部常量 blob 的加载 ----\n");
        b.append("//\n");
        b.append("// 常量本体不在 .so 里（1.5GB 权重嵌进去会把链接器 OOM 掉），\n");
        b.append("// 而是在 .so 同目录的 <model>.constants.bin。\n");
        b.append("// 这里 mmap 它，然后交给 AOTI 的 update_constants_from_blob：\n");
        b.append("// 运行期会把字节拷到设备（MPS/CUDA 的常量 buffer），\n");
        b.append("// 并建出 constants_ 里的 ConstantHandle。\n");
        b.append("//\n");
        b.append("// 定位策略（与官方 AOTI 的 external data 语义一致）：\n");
        b.append("//   1) 环境变量 INDUCTOR_CONSTANTS_BIN 指定的绝对路径；\n");
        b.append("//   2) .so 自身所在目录（dladdr 定位）下的同名文件；\n");
        b.append("//   3) 当前工作目录。\n");
        b.append("static inline std::string inductor_so_dir() {\n");
        b.append("  Dl_info info;\n");
        b.append("  if (dladdr(reinterpret_cast<void*>(&inductor_so_dir), &info)\n");
        b.append("      && info.dli_fname) {\n");
        b.append("    std::string p(info.dli_fname);\n");
        b.append("    size_t slash = p.find_last_of('/');\n");
        b.append("    if (slash != std::string::npos) {\n");
        b.append("      return p.substr(0, slash);\n");
        b.append("    }\n");
        b.append("  }\n");
        b.append("  return std::string(\".\");\n");
        b.append("}\n\n");
        b.append("static inline void inductor_load_external_constants(\n");
        b.append("    torch::aot_inductor::AOTInductorModel* model,\n");
        b.append("    size_t num_consts) {\n");
        b.append("  if (num_consts == 0) {\n");
        b.append("    return;\n");
        b.append("  }\n");
        b.append("  std::vector<std::string> candidates;\n");
        b.append("  const char* env = getenv(\"INDUCTOR_CONSTANTS_BIN\");\n");
        b.append("  if (env && env[0]) {\n");
        b.append("    candidates.push_back(std::string(env));\n");
        b.append("  }\n");
        b.append("  candidates.push_back(inductor_so_dir() + \"/\" + AOTI_CONSTANTS_BIN_NAME);\n");
        b.append("  candidates.push_back(std::string(\"./\") + AOTI_CONSTANTS_BIN_NAME);\n");
        b.append("  for (const std::string& path : candidates) {\n");
        b.append("    int fd = open(path.c_str(), O_RDONLY);\n");
        b.append("    if (fd < 0) {\n");
        b.append("      continue;\n");
        b.append("    }\n");
        b.append("    struct stat st;\n");
        b.append("    if (fstat(fd, &st) != 0 || st.st_size <= 0) {\n");
        b.append("      close(fd);\n");
        b.append("      continue;\n");
        b.append("    }\n");
        b.append("    void* addr = mmap(nullptr, st.st_size, PROT_READ,\n");
        b.append("                       MAP_PRIVATE, fd, 0);\n");
        b.append("    close(fd);\n");
        b.append("    if (addr == MAP_FAILED) {\n");
        b.append("      continue;\n");
        b.append("    }\n");
        b.append("    model->update_constants_from_blob(\n");
        b.append("        static_cast<const uint8_t*>(addr));\n");
        b.append("    return;\n");
        b.append("  }\n");
        b.append("  throw std::runtime_error(\n");
        b.append("      \"Java Inductor: 找不到常量文件 \" + std::string(AOTI_CONSTANTS_BIN_NAME) +\n");
        b.append("      \"（已在 .so 同目录 / 当前目录 / $INDUCTOR_CONSTANTS_BIN 中查找）\");\n");
        b.append("}\n\n");
        b.append("}  // namespace\n\n");
        b.append("}  // namespace torch::aot_inductor\n\n");
        return b.toString();
    }

    // ==================================================================
    // 元信息表（输入 / 输出 / 常量）
    // ==================================================================

    /** 输入 / 输出 / 常量的元信息表。 */
    private String metaTables() {
        StringBuilder b = new StringBuilder();
        System.err.println("[InductorCodegen] metaTables: constants="
                + graph.constants.size() + ", inputs=" + graph.inputs.size());
        b.append("namespace torch::aot_inductor {\n\n");
        b.append("namespace {\n\n");

        b.append("struct AotiInputInfo {\n");
        b.append("  const char* name;\n");
        b.append("  int64_t ndim;\n");
        b.append("  const int64_t* sizes;\n");
        b.append("  const int64_t* strides;\n");
        b.append("  int32_t dtype;\n");
        b.append("};\n\n");

        for (int i = 0; i < graph.inputs.size(); i++) {
            InductorIr.Value v = graph.inputs.get(i).value;
            b.append("static const int64_t aoti_in_sizes_").append(i)
                    .append("[] = {").append(intArray(v.shape)).append("};\n");
            b.append("static const int64_t aoti_in_strides_").append(i)
                    .append("[] = {").append(intArray(strides(v.shape))).append("};\n");
        }
        b.append("static const AotiInputInfo aoti_inputs[] = {\n");
        for (int i = 0; i < graph.inputs.size(); i++) {
            InductorIr.Value v = graph.inputs.get(i).value;
            b.append("  {\"").append(escape(v.name)).append("\", ")
                    .append(v.shape.length).append(", aoti_in_sizes_").append(i)
                    .append(", aoti_in_strides_").append(i).append(", ")
                    .append(dtypeCode(v.dtype)).append("},\n");
        }
        if (graph.inputs.isEmpty()) {
            b.append("  {nullptr, 0, nullptr, nullptr, 0},\n");
        }
        b.append("};\n");
        b.append("static const size_t aoti_num_inputs = ")
                .append(graph.inputs.size()).append(";\n\n");

        b.append("static const char* const aoti_output_names[] = {\n");
        for (int i = 0; i < graph.outputs.size(); i++) {
            b.append("  \"").append(escape(graph.outputs.get(i).name)).append("\",\n");
        }
        if (graph.outputs.isEmpty()) {
            b.append("  \"output0\",\n");
        }
        b.append("};\n");
        b.append("#define AOTI_NUM_OUTPUTS ").append(graph.outputs.size())
                .append("\n\n");

        // ---- 常量表 ----
        b.append("struct AotiConstInfo {\n");
        b.append("  const char* name;\n");
        b.append("  const char* original_fqn;\n");
        b.append("  int64_t ndim;\n");
        b.append("  const int64_t* sizes;\n");
        b.append("  const int64_t* strides;\n");
        b.append("  int32_t dtype;\n");
        b.append("  int64_t offset;\n");
        b.append("  size_t data_size;\n");
        b.append("  int32_t constant_type;\n");
        b.append("};\n\n");

        int ci = 0;
        long offset = 0;
        for (InductorIr.Buffer buf : graph.constants.values()) {
            int[] shape = buf.constantShape != null
                    ? buf.constantShape : buf.value.shape;
            b.append("static const int64_t aoti_c_sizes_").append(ci)
                    .append("[] = {").append(intArray(shape)).append("};\n");
            b.append("static const int64_t aoti_c_strides_").append(ci)
                    .append("[] = {").append(intArray(strides(shape))).append("};\n");
            ci++;
        }
        b.append("static const AotiConstInfo aoti_consts[] = {\n");
        ci = 0;
        for (InductorIr.Buffer buf : graph.constants.values()) {
            int[] shape = buf.constantShape != null
                    ? buf.constantShape : buf.value.shape;
            long dataSize = buf.constantByteSize();
            // data_size 按 64 字节（AOTI_CONST_ALIGNMENT）对齐，与 Python 官方一致
            long padded = ((dataSize + 63) / 64) * 64;
            // ★ offset 语义 ★
            // AotiConstInfo::offset 是**元素的 storage_offset**（不是 blob 里的字节偏移）。
            // 官方导出器写的是 `ci.offset = t.storage_offset()`。
            // 运行期 model_base.h 用它算：
            //   offset = constant_offset(i)                    // 非 MPS
            //   offset = constant_offset(i) + internal_off/elem // MPS
            // 然后作为 aoti_torch_create_tensor_from_blob_v2 的 storage_offset 传下去。
            // 所以这里必须写元素的 storage_offset（一般是 0），
            // **绝不能**写 blob 里的累计字节偏移 —— 那样张量会指向错误位置。
            long storageOffset = buf.constantStorageOffset;
            b.append("  {\"").append(escape(buf.name)).append("\", \"")
                    .append(escape(buf.name)).append("\", ")
                    .append(shape.length).append(", aoti_c_sizes_").append(ci)
                    .append(", aoti_c_strides_").append(ci).append(", ")
                    .append(dtypeCode(buf.constantDtype != null
                            ? buf.constantDtype : buf.value.dtype)).append(", ")
                    .append(storageOffset).append(", ").append(padded).append("UL, 3},\n");
            offset += padded;
            ci++;
        }
        if (graph.constants.isEmpty()) {
            b.append("  {nullptr, nullptr, 0, nullptr, nullptr, 0, 0, 0UL, 0},\n");
        }
        b.append("};\n");
        b.append("static const size_t aoti_num_consts = ")
                .append(graph.constants.size()).append(";\n\n");
        b.append("}  // namespace\n\n");
        b.append("}  // namespace torch::aot_inductor\n\n");
        return b.toString();
    }

    // ==================================================================
    // 模型实现（必须定义 AOTInductorModel 的方法）
    // ==================================================================

    private String modelImpl() {
        StringBuilder b = new StringBuilder();
        b.append("namespace torch::aot_inductor {\n\n");
        b.append("// ---- Java Inductor 生成的模型实现 ----\n");
        b.append("//\n");
        b.append("// 容器 AOTInductorModelContainer 内部就是按 AOTInductorModel\n");
        b.append("// 这个具体类型创建模型的，所以这里必须实现它的方法，\n");
        b.append("// 不能自定义一个类。\n\n");

        b.append("AOTInductorModel::AOTInductorModel(\n");
        b.append("    std::shared_ptr<ConstantMap> constants_map,\n");
        b.append("    std::shared_ptr<std::vector<ConstantHandle>> constants_array,\n");
        b.append("    const std::string& device_str,\n");
        b.append("    std::optional<std::string> cubin_dir)\n");
        b.append("    : AOTInductorModelBase(\n");
        b.append("          /*num_inputs=*/aoti_num_inputs,\n");
        b.append("          /*num_outputs=*/AOTI_NUM_OUTPUTS,\n");
        b.append("          /*num_constants=*/aoti_num_consts,\n");
        b.append("          device_str,\n");
        b.append("          std::move(cubin_dir),\n");
        b.append("          // ★ include_weights = false ★\n");
        b.append("          // 常量本体在外部 .bin 文件里，由运行期 mmap 载入，\n");
        b.append("          // 所以这里不能让基类自己去 .so 的 blob 里读（那里是空的）。\n");
        b.append("          /*include_weights=*/false) {\n");
        b.append("  for (size_t i = 0; i < aoti_num_inputs; ++i) {\n");
        b.append("    inputs_info_[i].name = aoti_inputs[i].name;\n");
        b.append("  }\n");
        b.append("  for (size_t i = 0; i < aoti_num_consts; ++i) {\n");
        b.append("    constants_info_[i].name = aoti_consts[i].name;\n");
        b.append("    constants_info_[i].dtype = aoti_consts[i].dtype;\n");
        b.append("    constants_info_[i].device_type = ").append(deviceConst()).append(";\n");
        b.append("    constants_info_[i].offset = aoti_consts[i].offset;\n");
        b.append("    constants_info_[i].data_size = aoti_consts[i].data_size;\n");
        b.append("    constants_info_[i].from_folded = false;\n");
        b.append("    constants_info_[i].type = aoti_consts[i].constant_type;\n");
        b.append("    constants_info_[i].shape.assign(aoti_consts[i].sizes,\n");
        b.append("        aoti_consts[i].sizes + aoti_consts[i].ndim);\n");
        b.append("    constants_info_[i].stride.assign(aoti_consts[i].strides,\n");
        b.append("        aoti_consts[i].strides + aoti_consts[i].ndim);\n");
        b.append("    constants_info_[i].layout = static_cast<int32_t>(aoti_torch_layout_strided());\n");
        b.append("    constants_info_[i].original_fqn = aoti_consts[i].original_fqn;\n");
        b.append("  }\n");
        b.append("  update_constants_map(std::move(constants_map));\n");
        b.append("  update_constants_array(std::move(constants_array));\n");
        b.append("  // ★ 外部常量 blob ★\n");
        b.append("  // 常量本体在 .so 同目录的 .bin 文件里（不嵌进 .so，避免链接期 OOM）。\n");
        b.append("  // 这里 mmap 进来，交给 AOTI 的 update_constants_from_blob，\n");
        b.append("  // 由运行期把字节拷到设备并建出 constants_ 的句柄。\n");
        b.append("  inductor_load_external_constants(this, aoti_num_consts);\n");
        b.append("  {\n");
        b.append("    size_t nmap = constants_map_ ? constants_map_->size() : 0;\n");
        b.append("    size_t narr = constants_ ? constants_->size() : 0;\n");
        b.append("    size_t nnull = 0;\n");
        b.append("    if (constants_) {\n");
        b.append("      for (auto& h : *constants_) { if (!h.get()) nnull++; }\n");
        b.append("    }\n");
        b.append("    std::cerr << \"[Inductor] constants: map=\" << nmap\n");
        b.append("              << \" array=\" << narr << \" null=\" << nnull\n");
        b.append("              << \" (expect \" << aoti_num_consts << \")\\n\";\n");
        b.append("  }\n");
        b.append("  // in_spec / out_spec 是 pytree 的 treespec，供 boxed_run 还原结构。\n");
        b.append("  in_spec_ = R\"([1, {\"type\": \"builtins.tuple\", \"context\": \"null\", \"children_spec\": [{\"type\": \"builtins.tuple\", \"context\": \"null\", \"children_spec\": [{\"type\": null, \"context\": null, \"children_spec\": []}]}, {\"type\": \"builtins.dict\", \"context\": \"[]\", \"children_spec\": []}]}])\";\n");
        b.append("  out_spec_ = R\"([1, {\"type\": null, \"context\": null, \"children_spec\": []}])\";\n");
        b.append("  for (size_t i = 0; i < AOTI_NUM_OUTPUTS; ++i) {\n");
        b.append("    outputs_info_[i].name = aoti_output_names[i];\n");
        b.append("  }\n");
        b.append("}\n\n");

        b.append("std::unordered_map<std::string, AtenTensorHandle>\n");
        b.append("AOTInductorModel::const_run_impl(\n");
        b.append("    DeviceStreamType stream,\n");
        b.append("    AOTIProxyExecutorHandle proxy_executor,\n");
        b.append("    bool initialization) {\n");
        b.append("  // 常量已在 .so 的 blob 里，运行期不再折叠。\n");
        b.append("  return {};\n");
        b.append("}\n\n");

        b.append("void AOTInductorModel::_const_run_impl(\n");
        b.append("    std::vector<AtenTensorHandle>& output_handles,\n");
        b.append("    DeviceStreamType stream,\n");
        b.append("    AOTIProxyExecutorHandle proxy_executor) {}\n\n");

        b.append("void AOTInductorModel::run_impl(\n");
        b.append("    AtenTensorHandle* input_handles,\n");
        b.append("    AtenTensorHandle* output_handles,\n");
        b.append("    DeviceStreamType stream,\n");
        b.append("    AOTIProxyExecutorHandle proxy_executor) {\n");
        b.append(generateBody());
        b.append("}\n\n");

        // ---- 运行期错误查询（C ABI）----
        //
        // run_impl 里任何一步失败都会把原因写进 g_inductor_last_error，
        // 然后提前 return（output_handles 保持 nullptr）。
        //
        // ★ 必须有这个导出函数 ★
        //
        // 否则 Java 侧只能看到一个"空 Tensor"（size = [0]），
        // 完全不知道是哪个算子失败了 —— 这正是之前
        // 「压测跑出 318 tok/s，其实是失败路径」的根因：
        // 失败被静默吞掉了，看起来像跑通了。
        //
        // Java 侧通过 dlsym("inductor_last_error") 取这个符号。
        b.append("// ---- 运行期错误查询 ----\n");
        b.append("extern \"C\" const char* inductor_last_error() {\n");
        b.append("  return g_inductor_last_error.c_str();\n");
        b.append("}\n\n");
        b.append("extern \"C\" void inductor_clear_error() {\n");
        b.append("  g_inductor_last_error.clear();\n");
        b.append("}\n\n");

        b.append("}  // namespace torch::aot_inductor\n\n");
        return b.toString();
    }

    // ==================================================================
    // run_impl 主体
    // ==================================================================

    private String generateBody() {
        StringBuilder b = new StringBuilder();

        b.append("  // ---- 输入句柄（约定：run 会偷走输入句柄）----\n");
        for (int i = 0; i < graph.inputs.size(); i++) {
            InductorIr.Buffer in = graph.inputs.get(i);
            String v = var(in.value);
            b.append("  AtenTensorHandle ").append(v)
                    .append(" = input_handles[").append(i).append("];\n");
            b.append("  input_handles[").append(i).append("] = nullptr;\n");
        }
        b.append("\n");

        // ---- 运行期整型值绑定 ----
        //
        // ★ 为什么需要这一步 ★
        //
        // KV cache 解码图里，RoPE 表的行选择起点
        //   aten::narrow(rope_cos, 0, positionOffset, 1)
        // 的 positionOffset 必须随解码步数变化。
        // trace 时它是常量（= tracePastLen），烘焙进图的话编译产物
        // 就只能用于「固定历史长度」的推理。
        //
        // 这里在运行期从 past KV 张量的长度维取出真实值：
        //   runtime_past_len = past_key_0.size(2)
        //
        // ★ 注意必须在「偷走输入句柄」之后取 ★
        // run_impl 的约定是「输入句柄被偷走」（必须置 nullptr），
        // 但句柄本身仍然指向有效的 at::Tensor —— 通过
        // reinterpret_cast<at::Tensor*> 取 size 是安全的
        // （AOTI 自己的 input_handles 用法也是这样）。
        if (!graph.runtimeInts.isEmpty()) {
            b.append("  // ---- 运行期整型值（历史长度 / 位置偏移）----\n");
            for (InductorIr.Value rt : graph.runtimeInts) {
                String rv = rt.runtimeIntVar != null ? rt.runtimeIntVar
                        : sanitize(rt.name);
                b.append("  int64_t ").append(rv).append(" = 0;\n");
                int src = rt.runtimeIntSourceInput;
                if (src >= 0 && src < graph.inputs.size()) {
                    // 从图输入的第 runtimeIntSourceDim 维取长度。
                    //
                    // ★ 用上面已声明的局部句柄，不用 input_handles[src] ★
                    // 因为 run_impl 的约定是「偷走输入句柄」，
                    // 上面已经把 input_handles[i] 置成 nullptr 了。
                    // 但局部变量仍持有那个句柄，且句柄指向的 at::Tensor
                    // 由调用方持有、生命周期覆盖整个 run_impl —— 所以
                    // 读它的 size 是安全的。
                    String srcVar = var(graph.inputs.get(src).value);
                    b.append("  {\n");
                    b.append("    AtenTensorHandle inductor_src_h = ")
                            .append(srcVar).append(";\n");
                    b.append("    if (inductor_src_h != nullptr) {\n");
                    // inductor_th2t(h) 返回 at::Tensor*，用 -> 访问成员。
                    b.append("      ").append(rv)
                            .append(" = inductor_th2t(inductor_src_h)->size(")
                            .append(rt.runtimeIntSourceDim).append(");\n");
                    b.append("    }\n");
                    b.append("  }\n");
                }
            }
            b.append("\n");
        }

        //
        // ★ 为什么必须在这里统一声明 ★
        // 每个 aten 节点的输出是一个新的 SSA 值，codegen 时会写出
        //   t65 = out_;      // 赋值
        // 但 C++ 里没声明过 t65 就是 "use of undeclared identifier"。
        // 所以要先把所有中间张量变量声明出来（初始化为 nullptr），
        // 后面节点再赋值。
        //
        // 常量张量也要声明（它们是 .so blob 里的权重，运行期由
        // AOTI 的 constants_map 提供句柄）。
        b.append("  // ---- 中间张量句柄声明 ----\n");
        for (InductorIr.Node n : graph.nodes) {
            for (InductorIr.Value ov : n.outputs) {
                if (!ov.isTensor()) {
                    continue;
                }
                if (declaredValues.contains(ov.name)) {
                    continue;
                }
                declaredValues.add(ov.name);
                b.append("  AtenTensorHandle ").append(var(ov))
                        .append(" = nullptr;\n");
            }
        }
        b.append("\n");

        // ---- 常量句柄绑定 ----
        //
        // ★ 官方 AOTI 的做法 ★
        // 权重常量被 AOTI 运行期放在 constants_ （std::vector<ConstantHandle>）
        // 里，顺序与 constants_info_ 一致。
        //
        // ★★ 但**不能**在这里把句柄缓存成局部变量 ★★
        //
        // 原因：dispatcher 路径要把句柄包成 stable::Tensor 传给
        // aoti_torch_call_dispatcher，而 stable::Tensor 会**接管所有权**、
        // 析构时释放句柄。所以「缓存到局部变量再取地址传进去」的做法，
        // 第一次跑完就把局部变量置成 nullptr 了：
        //
        //   static inline StableIValue stable_from_tensor(AtenTensorHandle* h) {
        //     torch::stable::Tensor t(*h);
        //     *h = nullptr;                 // ← 窃取
        //     return torch::stable::detail::from(t);
        //   }
        //
        // run_impl 会被调用很多次（预热 + 压测），第二次就拿到空句柄，
        // 于是 aoti_torch_new_tensor_handle 段错误。
        //
        // 正确做法：**每次使用点现取现用**，让 stable::Tensor 直接接管
        // constants_ 里的句柄（它本来就是给调用方所有权的），
        // 不经过中间局部变量。
        if (!graph.constants.isEmpty()) {
            b.append("  // ---- 常量句柄（每次使用点现取，见下方注释）----\n");
            int ci = 0;
            for (InductorIr.Buffer buf : graph.constants.values()) {
                constVar(buf);
                constIndex.put(buf.value.name, ci);
                ci++;
            }
            b.append("\n");
        }

        // ---- 节点（IR 已按拓扑序）----
        //
        // ★ 两遍生成 ★
        //
        // 第一遍生成节点代码（过程中会登记需要声明的 int[] / Tensor[] 数组），
        // 第二遍才把数组声明写出来 —— 因为数组是原生算子的参数，
        // 签名形如：
        //   aoti_torch_mps_reshape(self, const int64_t* shape,
        //       int64_t shape_len_, AtenTensorHandle* ret0)
        // 需要一个具名的 int64_t[] 数组。
        StringBuilder nodeCode = new StringBuilder();
        for (InductorIr.Node n : graph.nodes) {
            String code = genNode(n);
            if (code != null) {
                nodeCode.append(code);
            }
        }

        // ---- 列表参数数组声明 ----
        if (!ilistArrays.isEmpty() || !tlistArrays.isEmpty()) {
            b.append("  // ---- 列表参数数组（原生算子的 int64_t[] / AtenTensorHandle[] 参数）----\n");
            for (Map.Entry<String, int[]> e : ilistArrays.entrySet()) {
                b.append("  const int64_t ").append(e.getKey()).append("[] = {")
                        .append(intArray(e.getValue())).append("};\n");
            }
            for (Map.Entry<String, List<String>> e : tlistArrays.entrySet()) {
                // ★ 只声明，不在初始化式里填元素 ★
                //
                // 元素是 SSA 变量（t248 等），在声明那一刻还是 nullptr，
                // 之后才被各自的节点赋值。初始化式会把 nullptr 拷死，
                // 导致 aoti_torch_mps_cat 收到 [nullptr, nullptr] → SIGSEGV。
                // 真正的填充在调用点前一行（见 fillTensorListArray）。
                //
                // ★ 数组长度必须等于元素个数 ★
                // 写成 `{nullptr}` 会把长度定成 1，后面填 index 1 就是越界写。
                List<String> names = e.getValue();
                b.append("  AtenTensorHandle ").append(e.getKey())
                        .append("[").append(Math.max(1, names.size())).append("];\n");
            }
            b.append("\n");
        }

        b.append(nodeCode);

        b.append("\n  // ---- 输出（所有权转交调用方）----\n");
        //
        // ★ 失败必须让调用方知道 ★
        //
        // 早期版本：任何一步失败都只是 `return`，output_handles 保持
        // 未初始化（nullptr）。Java 侧拿到的 Tensor 是个空壳
        // （size = [0]），**看起来跑通了**，实际上根本没算出结果 ——
        // 这就是之前「压测 318 tok/s」的真相：那是在测失败路径的耗时。
        //
        // 现在：失败时把 output_handles[0] 显式置 nullptr，
        // 并让 run_impl 抛异常（通过 g_inductor_last_error 报告原因）。
        for (int i = 0; i < graph.outputs.size(); i++) {
            InductorIr.Buffer out = graph.outputs.get(i);
            b.append("  if (").append(var(out.value)).append(" == nullptr) {\n");
            b.append("    output_handles[").append(i).append("] = nullptr;\n");
            b.append("    return;\n");
            b.append("  }\n");
            b.append("  output_handles[").append(i).append("] = ")
                    .append(var(out.value)).append(";\n");
        }

        // ---- 中间张量释放（防显存泄漏）--------------------------------
        //
        // ★ 为什么必须这一步 ★
        //
        // 每个中间张量都是 `new at::Tensor(...)` 堆分配的（见
        // inductor_new_handle），带自己的 Metal buffer。
        // run_impl 结束时它们**没有**被释放 ——
        // 而一张 2006 节点的图，每步会创建约 2000 个中间张量。
        //
        // 实测（InductorBench，64 步）：
        //   不释放：第 32 步开始显存吃紧，耗时从 15ms 飙到 628ms
        //           （平均 171 ms/step → 5.8 tok/s）
        //
        // → 必须把「不是图输出」的中间张量全部 delete。
        //
        // ★ 释放时机 ★
        //   必须在**所有**输出都交出去之后 ——
        //   因为输出可能引用中间张量的 storage（view 语义）。
        //   at::Tensor 是引用计数语义，delete 只是减引用计数，
        //   如果输出还持有引用，storage 不会被真正释放 → 安全。
        //
        // ★ 输入句柄不能释放 ★
        // 输入是调用方（Java 侧）的 Tensor，run_impl 只「偷走句柄」
        // （置 nullptr），所有权仍在调用方手里 → 绝不能 delete。
        b.append("\n  // ---- 中间张量释放（防显存泄漏）----\n");
        b.append("  // 只释放「不是图输出、也不是图输入」的中间张量。\n");
        b.append("  {\n");
        for (InductorIr.Node n : graph.nodes) {
            for (InductorIr.Value ov : n.outputs) {
                if (!ov.isTensor()) {
                    continue;
                }
                if (ov.isGraphOutput) {
                    continue;      // 输出交给调用方了，不能释放
                }
                String vn = var(ov);
                b.append("    if (").append(vn).append(" != nullptr) {\n");
                b.append("      delete reinterpret_cast<at::Tensor*>(").append(vn)
                        .append(");\n");
                b.append("      ").append(vn).append(" = nullptr;\n");
                b.append("    }\n");
            }
        }
        b.append("  }\n");
        return b.toString();
    }

    // ==================================================================
    // 单节点代码生成
    // ==================================================================

    private String genNode(InductorIr.Node n) {
        // ★ 每次节点开始时清空待填充列表 ★
        // 避免上一次 nativeArgs 失败留下的脏填充串到别的节点上。
        pendingListFills.clear();
        if (n.outputs.isEmpty()) {
            return null;
        }
        InductorIr.Value out = n.outputs.get(0);
        String outVar = var(out);
        String kind = InductorOpTable.normalizeKind(n.kind);
        InductorOpTable.Template t = InductorOpTable.template(kind);

        if (t == null) {
            // 没有模板：走通用 dispatcher 兜底
            return genDispatch(n, "aten::" + shortName(n.kind), outVar);
        }

        switch (t.form) {
            case NATIVE_RET:
                return genNativeRet(n, t, outVar);
            case NATIVE_OUT:
                return genNativeOut(n, t, outVar);
            case InductorOpTable.Form.ATEN_DIRECT:
                return genAtenDirect(n, t, outVar);
            case DISPATCH:
            default:
                return genDispatch(n, t.dispatcherName, outVar);
        }
    }
    /**
     * ATen 直调路径（<b>不装箱</b>）。
     *
     * <p>★ 为什么需要这条路径 ★</p>
     *
     * <p>libtorch 的 MPS shim 里**没有** {@code unsqueeze} / {@code t} /
     * {@code view} / {@code transpose} / {@code expand} / {@code matmul} /
     * {@code rms_norm} 这些符号，所以它们默认落到 dispatcher 路径。</p>
     *
     * <p>而 dispatcher 路径每次调用都要：</p>
     * <ul>
     *   <li>把每个参数装箱成 {@code c10::IValue}（堆分配）；</li>
     *   <li>查 schema（虽然缓存了句柄，但还要解包 IValue）；</li>
     *   <li>解包回 at::Tensor（又一次引用计数操作）。</li>
     * </ul>
     *
     * <p>实测 Qwen3-0.6B 解码图（2006 节点）：</p>
     * <pre>
     *   dispatcher 路径 : 1360 次   ← unsqueeze 282 / t 197 / matmul 197
     *                                   rms_norm 113 / view 112 / transpose 112 ...
     *   原生 MPS 路径  :  647 次
     * </pre>
     *
     * <p>也就是说 <b>2/3 的算子调用</b>走了慢路径，而这些大多是
     * 「纯 view」操作（只改 metadata，不动数据）。</p>
     *
     * <p>改成 ATen 直调后：</p>
     * <pre>
     *   at::Tensor r = inductor_th2t(h)-&gt;unsqueeze(1);   // 不装箱
     *   at::Tensor r = at::matmul(a, b);                   // 不装箱
     * </pre>
     * 参数直接以 {@code at::Tensor*} / {@code int64_t} /
     * {@code at::IntArrayRef} 传递，省掉全部装箱/查表/解包。</p>
     *
     * <p>★ 表达式模板里的 {0}/{1} 是参数下标 ★</p>
     */
    private String genAtenDirect(InductorIr.Node n, InductorOpTable.Template t,
                                 String outVar) {
        List<String> args = atenDirectArgs(n, t);
        if (args == null) {
            // 参数形态不认识 → 退回 dispatcher（保证正确性）
            return genDispatch(n, "aten::" + shortName(n.kind), outVar);
        }
        String expr = t.dispatcherName;   // ATEN_DIRECT 复用这个字段存表达式
        // 把 {0} / {1} 替换成实际参数
        StringBuilder call = new StringBuilder();
        int argIdx = 0;
        for (int i = 0; i < expr.length(); i++) {
            char c = expr.charAt(i);
            if (c == '{' && i + 2 < expr.length() && expr.charAt(i + 1) == '{') {
                call.append('{');
                i++;
                continue;
            }
            if (c == '{') {
                int end = expr.indexOf('}', i);
                if (end < 0) {
                    call.append(c);
                    continue;
                }
                int idx = Integer.parseInt(expr.substring(i + 1, end));
                if (idx >= 0 && idx < args.size()) {
                    call.append(args.get(idx));
                }
                i = end;
                continue;
            }
            call.append(c);
        }

        atenDirectOps.add(n.kind);
        StringBuilder b = new StringBuilder();
        b.append("  // ").append(n.kind).append(" (ATen 直调)\n");
        b.append("  {\n");
        b.append("    at::Tensor inductor_out = ").append(call).append(";\n");
        b.append("    ").append(outVar)
                .append(" = inductor_new_handle(inductor_out);\n");
        b.append("  }\n");
        n.generated = true;
        return b.toString();
    }

    /**
     * 构造 ATen 直调路径的参数串。
     *
     * @return 参数串；无法构造时返回 null
     */
    private List<String> atenDirectArgs(InductorIr.Node n,
                                         InductorOpTable.Template t) {
        List<String> parts = new ArrayList<>();
        String[] specs = t.argSpecs;
        for (int i = 0; i < specs.length && i < n.inputs.size(); i++) {
            InductorIr.Value iv = n.inputs.get(i);
            String spec = specs[i];
            if ("t".equals(spec)) {
                if (!iv.isTensor()) {
                    return null;
                }
                // ★ 传**原始句柄**，不是 at::Tensor* ★
                //
                // 表达式模板里写的是 inductor_th2t({0})，
                // 而 inductor_th2t 的签名是 (AtenTensorHandle) -> at::Tensor*。
                // 如果这里再包一层 inductor_th2t()，
                // 就变成 inductor_th2t(at::Tensor*) → 签名不匹配。
                //
                // 所以这里传 var(iv)（句柄变量名），
                // 让模板里的 inductor_th2t({0}) 完成句柄 → at::Tensor* 的转换。
                parts.add(var(iv));
            } else if ("i".equals(spec)) {
                if (iv.kind == InductorIr.Value.Kind.RUNTIME_INT) {
                    parts.add(iv.runtimeIntVar);
                } else if (iv.kind == InductorIr.Value.Kind.INT) {
                    parts.add(iv.intConst + "LL");
                } else {
                    return null;
                }
            } else if ("d".equals(spec)) {
                if (iv.kind == InductorIr.Value.Kind.FLOAT) {
                    parts.add(Double.toString(iv.doubleConst));
                } else if (iv.kind == InductorIr.Value.Kind.INT) {
                    parts.add(iv.intConst + ".0");
                } else {
                    return null;
                }
            } else if ("b".equals(spec)) {
                if (iv.kind == InductorIr.Value.Kind.BOOL) {
                    parts.add(iv.intConst != 0 ? "true" : "false");
                } else if (iv.kind == InductorIr.Value.Kind.INT) {
                    parts.add(iv.intConst != 0 ? "true" : "false");
                } else {
                    return null;
                }
            } else if ("shape".equals(spec)) {
                // int 列表 → at::IntArrayRef
                if (iv.kind != InductorIr.Value.Kind.INT_LIST) {
                    return null;
                }
                String arrName = intListArray(iv);
                parts.add("at::IntArrayRef(" + arrName + ", "
                        + iv.intList.length + ")");
            } else {
                return null;
            }
        }
        if (parts.size() != specs.length) {
            return null;
        }
        return parts;
    }

    /** 用过 ATen 直调路径的算子（诊断用）。 */
    private final Set<String> atenDirectOps = new LinkedHashSet<>();

    /** 设备原生，返回新张量。 */
    private String genNativeRet(InductorIr.Node n, InductorOpTable.Template t,
                                String outVar) {
        // ★ 重载选择 ★
        // aten::mul 可能是 (Tensor, Tensor) 也可能是 (Tensor, Scalar)，
        // AOTI 把它们拆成 mul_Tensor / mul_Scalar 两个 C 函数。
        // 必须按实际操作数类型选，否则 clang 报参数个数不匹配。
        String suffix = AotiOverload.resolve(
                InductorOpTable.normalizeKind(n.kind), t, n.inputs);
        if (suffix == null) {
            return genDispatch(n, "aten::" + shortName(n.kind), outVar);
        }
        if (!InductorOpTable.hasNative(device, suffix)) {
            return genDispatch(n, "aten::" + shortName(n.kind), outVar);
        }
        String args = nativeArgs(n, t, suffix);
        if (args == null) {
            skipped.add(n.kind);
            return null;
        }
        nativeOps.add(suffix);
        StringBuilder b = new StringBuilder();
        b.append("  // ").append(n.kind).append("\n");
        b.append("  {\n");
        b.append("    AtenTensorHandle out_ = nullptr;\n");
        // ★ 填充 Tensor[] 列表数组 ★
        // 元素是 SSA 变量，必须在调用前一刻赋值（声明时是 nullptr）。
        appendListFills(b);
        b.append("    if (!inductor_check(aoti_torch_").append(device).append("_")
                .append(suffix).append("(").append(args).append(", &out_), \"")
                .append(n.kind).append("\")) { return; }\n");
        b.append("    ").append(outVar).append(" = out_;\n");
        b.append("  }\n");
        n.generated = true;
        return b.toString();
    }

    /** 设备原生，写入预分配的 out（{@code *_out} 变体）。 */
    private String genNativeOut(InductorIr.Node n, InductorOpTable.Template t,
                                String outVar) {
        if (!InductorOpTable.hasNative(device, t.aotiSuffix)) {
            return genDispatch(n, "aten::" + shortName(n.kind), outVar);
        }
        // out 变体的 aten 参数：self / mat1 / mat2 / beta / alpha
        // （out 由 AOTI 单独传，作为第一个参数）
        String suffix = AotiOverload.resolve(
                InductorOpTable.normalizeKind(n.kind), t, n.inputs);
        if (suffix == null) {
            suffix = t.aotiSuffix;
        }
        if (!InductorOpTable.hasNative(device, suffix)) {
            return genDispatch(n, "aten::" + shortName(n.kind), outVar);
        }
        String args = nativeArgs(n, t, suffix);
        if (args == null) {
            skipped.add(n.kind);
            return null;
        }
        InductorIr.Value out = n.outputs.get(0);
        int[] oshape = out.shape;
        nativeOps.add(suffix);

        StringBuilder b = new StringBuilder();
        b.append("  // ").append(n.kind).append("\n");
        b.append("  {\n");
        b.append("    int64_t osz[] = {").append(intArray(oshape)).append("};\n");
        b.append("    int32_t odt = ").append(dtypeConst(out.dtype)).append(";\n");
        b.append("    int32_t olay = aoti_torch_layout_strided();\n");
        b.append("    int32_t odev = ").append(deviceConst()).append(";\n");
        b.append("    int32_t oidx = 0;\n");
        b.append("    int32_t opin = 0;\n");
        b.append("    AtenTensorHandle out_ = nullptr;\n");
        // ★ 不能用 aoti_torch_aten_new_empty(nullptr, ...) ★
        //
        // 该 shim 内部会调 resolve_tensor_dispatch_flags(self)，
        // 而 self 为 nullptr 时直接解引用空指针 → SIGSEGV。
        // （实测：aoti_torch_aten_new_empty+60 处 `ldr x0, [x0]`）
        //
        // 正确做法：用 at::empty 造输出张量（at:: 是值语义，
        // 没有句柄所有权歧义），再把 at::Tensor* 包成 AOTI 句柄。
        b.append("    out_ = inductor_new_handle(at::empty(");
        b.append("at::IntArrayRef(osz), at::TensorOptions()");
        b.append(".dtype(inductor_dtype(odt))");
        b.append(".layout(inductor_layout(olay))");
        b.append(".device(inductor_device(odev, oidx))));\n");
        b.append("    if (out_ == nullptr) { return; }\n");
        // ★ 填充 Tensor[] 列表数组 ★
        //
        // 元素是 SSA 变量，必须在调用前一刻赋值。
        // （声明时它们还是 nullptr，见 tensorListArray 的注释）
        appendListFills(b);
        b.append("    if (!inductor_check(aoti_torch_").append(device).append("_")
                .append(suffix).append("(out_, ").append(args).append("), \"")
                .append(n.kind).append("\")) { return; }\n");
        b.append("    ").append(outVar).append(" = out_;\n");
        b.append("  }\n");
        n.generated = true;
        return b.toString();
    }

    /**
     * dispatcher 兜底路径（<b>c10::IValue 直连</b>）。
     *
     * <p>★ 为什么不用 {@code aoti_torch_call_dispatcher} ★
     *
     * <p>{@code StableIValue} 在 C ABI 里是 {@code uint64_t}。对普通参数
     * （Tensor / int / double / bool）没问题，但对 schema 里声明为
     * <b>optional</b> 的参数（{@code Tensor?} / {@code float?} /
     * {@code Device?}）必须是「指向 StableIValue 的指针」——
     * 见 {@code torch/csrc/stable/stableivalue_conversions.h} 的
     * {@code FromImpl<std::optional<T>>}。
     *
     * <p>我们之前把内层的值裸着塞进 optional 位，libtorch 的
     * {@code to_ivalue(...)} 一解引用就是野指针 →
     * {@code SIGSEGV at libtorch_cpu+0x45fc9e4}。
     *
     * <p>现在改用 libtorch <b>内部</b>的 {@code c10::IValue} 栈
     * （TorchScript 解释器自己用的那套）+ {@code callBoxed}：
     * <ul>
     *   <li>optional 位直接塞 {@code c10::IValue()}（None）或有值的 IValue，
     *       语义与 schema 完全一致；</li>
     *   <li>list 参数用 {@code c10::List<int64_t>} / {@code c10::List<at::Tensor>}；</li>
     *   <li>没有手工位打包、没有 ABI 版本匹配问题。</li>
     * </ul>
     *
     * <p>已用 {@code scripts/inductor_optional_probe.cpp} 验证：
     * 旧编码崩、新编码（含 SDPA 的 attn_mask=None + scale=有值）通过。
     */
    private String genDispatch(InductorIr.Node n, String dispatcherName,
                               String outVar) {
        List<String> stackItems = ivalueStack(n);
        if (stackItems == null || stackItems.isEmpty()) {
            // 诊断：打印每个输入的 kind，方便定位「为什么跳过」。
            StringBuilder sb = new StringBuilder();
            sb.append(n.kind).append(" inputs: ");
            for (InductorIr.Value v : n.inputs) {
                sb.append(v.kind).append("(").append(v.name).append(") ");
            }
            System.out.println("[InductorCodegen] skip " + sb);
            skipped.add(n.kind);
            return null;
        }
        fallbackOps.add(n.kind);
        StringBuilder b = new StringBuilder();
        b.append("  // ").append(n.kind).append(" (dispatcher / c10::IValue)\n");
        b.append("  {\n");
        b.append("    c10::Stack ind_stack;\n");
        for (String item : stackItems) {
            b.append("    ind_stack.push_back(").append(item).append(");\n");
        }
        b.append("    try {\n");
        b.append("      inductor_lookup_op(\"").append(dispatcherName)
                .append("\", \"").append(n.overload).append("\")")
                .append(".callBoxed(&ind_stack);\n");
        b.append("    } catch (const std::exception& e) {\n");
        b.append("      inductor_fail(std::string(\"")
                .append(n.kind).append(" failed: \") + e.what());\n");
        b.append("      return;\n");
        b.append("    }\n");
        b.append("    if (ind_stack.empty() || !ind_stack[0].isTensor()) {\n");
        b.append("      inductor_fail(\"").append(n.kind)
                .append(" did not return a tensor\");\n");
        b.append("      return;\n");
        b.append("    }\n");
        // IValue → AtenTensorHandle：新建一个堆上的 at::Tensor，
        // 所有权转交给句柄（下游按 AOTI 约定负责释放）。
        b.append("    ").append(outVar)
                .append(" = inductor_new_handle(ind_stack[0].toTensor());\n");
        b.append("  }\n");
        n.generated = true;
        return b.toString();
    }

    // ==================================================================
    // 参数构造
    // ==================================================================

    /**
     * 构造设备原生调用的参数串。
     *
     * <p>{@code suffix} 是重载选择后的 AOTI 后缀名。标量变体
     * （{@code mul_Scalar}）与张量变体（{@code mul_Tensor}）的参数布局不同，
     * 所以这里按后缀决定怎么填。
     *
     * @return 参数串；无法构造时返回 null
     */
    private String nativeArgs(InductorIr.Node n, InductorOpTable.Template t,
                              String suffix) {
        // 标量变体：Tensor ∘ Scalar
        //   aoti_torch_{dev}_mul_Scalar(AtenTensorHandle self, double other, ret0)
        // 张量变体：Tensor ∘ Tensor
        //   aoti_torch_{dev}_mul_Tensor(AtenTensorHandle self, AtenTensorHandle other, ret0)
        boolean scalarVariant = suffix != null && suffix.endsWith("_Scalar")
                && !suffix.endsWith("_Tensor_Scalar");
        if (scalarVariant) {
            return nativeArgsScalar(n);
        }
        List<String> parts = new ArrayList<>();
        int specIdx = 0;
        for (InductorIr.Value iv : n.inputs) {
            if (specIdx >= t.argSpecs.length) {
                break;
            }
            String spec = t.argSpecs[specIdx];
            if ("t".equals(spec)) {
                if (!iv.isTensor()) {
                    continue;   // 标量落在张量位：跳过（模板后续位会重新对齐）
                }
                String v = var(iv);
                if (v == null) {
                    return null;
                }
                parts.add(v);
                specIdx++;
            } else if ("d".equals(spec)) {
                parts.add(fmtDouble(iv.doubleConst));
                specIdx++;
            } else if ("i".equals(spec)) {
                // ★ int 参数：可能是编译期常量，也可能是运行期值 ★
                if (iv.kind == InductorIr.Value.Kind.RUNTIME_INT) {
                    String rv = iv.runtimeIntVar;
                    if (rv == null) {
                        return null;
                    }
                    parts.add(rv);
                } else {
                    parts.add(iv.intConst + "LL");
                }
                specIdx++;
            } else if ("b".equals(spec)) {
                parts.add(iv.intConst != 0 ? "1" : "0");
                specIdx++;
            } else if ("shape".equals(spec)) {
                // ★ int[] 参数 ★
                //
                // 原生 MPS 算子的签名是：
                //   aoti_torch_mps_reshape(AtenTensorHandle self,
                //       const int64_t* shape, int64_t shape_len_, AtenTensorHandle* ret0)
                // 所以要传「数组指针 + 长度」两个参数。
                if (iv.kind != InductorIr.Value.Kind.INT_LIST) {
                    return null;
                }
                parts.add(intListArray(iv));
                parts.add((long) iv.intList.length + "LL");
                specIdx++;
            } else if ("list".equals(spec)) {
                // ★ Tensor[] 参数 ★
                //
                // 原生 MPS 算子的签名是：
                //   aoti_torch_mps_cat(const AtenTensorHandle* tensors,
                //       int64_t tensors_len_, int64_t dim, AtenTensorHandle* ret0)
                //
                // ★ 数组必须在调用点前填充 ★
                // （不能写成带初始化式的声明 —— 元素在声明时还是 nullptr）
                if (iv.kind != InductorIr.Value.Kind.TENSOR_LIST) {
                    return null;
                }
                String arrName = tensorListArray(iv);
                pendingListFills.add(new String[]{
                        arrName, String.join(",", iv.tensorListNames)});
                parts.add(arrName);
                parts.add((long) iv.tensorListNames.size() + "LL");
                specIdx++;
            } else {
                // 未知形态 → 交 dispatcher 兜底
                return null;
            }
        }
        return String.join(", ", parts);
    }

    /**
     * 构造「Tensor ∘ Scalar」变体的参数串。
     *
     * <p>签名按算子族分两种：
     * <ul>
     *   <li>{@code mul_Scalar(self, double other, ret0)} /
     *       {@code div_Scalar(self, double other, ret0)}
     *       —— 只有 self + other 两个参数。</li>
     *   <li>{@code add_Scalar(self, double other, double alpha, ret0)} /
     *       {@code sub_Scalar(self, double other, double alpha, ret0)}
     *       —— 多了 alpha。</li>
     * </ul>
     *
     * @return 参数串；无法构造时返回 null
     */
    private String nativeArgsScalar(InductorIr.Node n) {
        List<String> parts = new ArrayList<>();
        InductorIr.Value self = null;
        InductorIr.Value other = null;
        double alpha = 1.0;
        boolean haveAlpha = false;

        for (InductorIr.Value iv : n.inputs) {
            if (self == null) {
                self = iv;
                continue;
            }
            if (other == null) {
                other = iv;
                continue;
            }
            // 第三个参数是 alpha
            alpha = iv.doubleConst;
            haveAlpha = true;
        }
        if (self == null || other == null || !self.isTensor()) {
            return null;
        }
        String sv = var(self);
        if (sv == null) {
            return null;
        }
        parts.add(sv);
        parts.add(fmtDouble(other.doubleConst));

        // add / sub 需要 alpha
        String kind = InductorOpTable.normalizeKind(n.kind);
        boolean needsAlpha = kind.startsWith("aten::add") || kind.startsWith("aten::sub");
        if (needsAlpha) {
            parts.add(fmtDouble(haveAlpha ? alpha : 1.0));
        }
        return String.join(", ", parts);
    }

    /**
     * 构造 dispatcher 调用的 stack。
     *
     * <p>★ 现在支持 list 参数 ★
     *
     * <p>早期版本这里遇到 list / tuple 参数就 {@code return null}，
     * 于是整个节点被跳过（实测 2006 节点里跳过 481 个），
     * 下游拿到 nullptr 句柄，运行期段错误。
     *
     * <p>现在按官方 {@code torch/csrc/stable/ops.h} 的做法：
     * <ul>
     *   <li>{@code int[]} → {@code stable_from_int_list(v)}</li>
     *   <li>{@code Tensor[]} → {@code stable_from_tensor_list(v)}</li>
     * </ul>
     */
    private List<String> dispatchStack(InductorIr.Node n) {
        List<String> out = new ArrayList<>();
        for (InductorIr.Value iv : n.inputs) {
            switch (iv.kind) {
                case TENSOR: {
                    String v = var(iv);
                    if (v == null) {
                        return null;
                    }
                    if (isConst(iv)) {
                        // 常量：复制一份句柄再打包（不夺取模型持有的句柄）。
                        // var(iv) 返回的已经是 "constants_->at(N).get()"。
                        out.add("stable_from_const_tensor(" + v + ")");
                    } else {
                        // ★ 借用而非窃取 ★
                        //
                        // 早期版本这里用 stable_from_tensor（会窃取：
                        // *handle = nullptr），导致同一个 SSA 值
                        // 被多个下游算子消费时，第二次之后拿到 nullptr
                        // → aoti_torch_new_tensor_handle 段错误。
                        //
                        // 现在复制一份句柄（引用计数 +1），原句柄不动。
                        out.add("stable_from_tensor_borrow(&" + v + ")");
                    }
                    break;
                }
                case INT:
                    out.add("stable_from_int(" + iv.intConst + "LL)");
                    break;
                case RUNTIME_INT:
                    // 运行期 int（位置偏移等）→ 打包成 IValue
                    String rv = iv.runtimeIntVar;
                    if (rv == null) {
                        return null;
                    }
                    out.add("stable_from_int(" + rv + ")");
                    break;
                case FLOAT:
                    out.add("stable_from_double(" + fmtDouble(iv.doubleConst) + ")");
                    break;
                case BOOL:
                    out.add("stable_from_bool(" + (iv.intConst != 0) + ")");
                    break;
                case INT_LIST:
                    // int[] 列表（shape / size / dims）
                    out.add("stable_from_int_list(" + intListVar(iv) + ")");
                    break;
                case TENSOR_LIST:
                    // Tensor[] 列表（cat 的输入）
                    out.add("stable_from_tensor_list(" + tensorListVar(iv) + ")");
                    break;
                case NONE:
                    // optional 参数没给值 → 编码成 None
                    out.add("stable_from_none()");
                    break;
                case DEVICE:
                    // Device 参数（arange 的 device:Device?）
                    //
                    // ★ 同 ivalueStack：用编译目标设备 ★
                    // （图里捕获的 Device 恒为空 → CPU，会导致
                    //  "Passed CPU tensor to MPS op"）
                    out.add("stable_from_device(" + targetDeviceOrdinal
                            + ", -1)");
                    break;
                default:
                    // 未知类型 → 交专用实现
                    return null;
            }
        }
        if (out.isEmpty()) {
            return null;
        }
        return out;
    }

    /**
     * 构造 {@code c10::IValue} 栈的各个元素表达式。
     *
     * <p>★ 这取代了旧的 {@code dispatchStack}（StableIValue 版）★
     *
     * <p>映射规则：
     * <ul>
     *   <li>{@code TENSOR} → {@code inductor_ivalue(handle)}
     *       —— IValue 持有张量的 TensorImpl 引用（引用计数 +1），
     *       <b>不</b>接管句柄所有权，所以同一个 SSA 值能被多个下游复用。</li>
     *   <li>{@code INT} → {@code c10::IValue(int64_t)}</li>
     *   <li>{@code FLOAT} → {@code c10::IValue(double)}</li>
     *   <li>{@code BOOL} → {@code c10::IValue(bool)}</li>
     *   <li>{@code INT_LIST} → {@code c10::IValue(c10::List<int64_t>)}</li>
     *   <li>{@code TENSOR_LIST} → {@code c10::IValue(c10::List<at::Tensor>)}</li>
     *   <li>{@code NONE} → {@code c10::IValue()}（None）
     *       —— optional 位没给值时的正确表示。</li>
     *   <li>{@code DEVICE} → {@code c10::IValue(c10::Device)}</li>
     * </ul>
     */
    private List<String> ivalueStack(InductorIr.Node n) {
        List<String> out = new ArrayList<>();
        for (InductorIr.Value iv : n.inputs) {
            switch (iv.kind) {
                case TENSOR: {
                    String v = var(iv);
                    if (v == null) {
                        return null;
                    }
                    // ★ 不区分常量 / 中间值 ★
                    //
                    // IValue(at::Tensor) 是拷贝引用（引用计数 +1），
                    // 不会像 stable::Tensor 那样「接管句柄所有权」，
                    // 所以常量句柄（constants_->at(N).get()）和中间句柄
                    // 用同一套写法就行 —— 跑完一次 run_impl 源句柄依然有效。
                    out.add("inductor_ivalue(" + v + ")");
                    break;
                }
                case INT:
                    out.add("c10::IValue(" + iv.intConst + "LL)");
                    break;
                case RUNTIME_INT:
                    // ★ 运行期 int（位置偏移 / 缓存长度）★
                    //
                    // 这是「历史长度与位置偏移动态化」的关键：
                    // 图里 narrow(rope_cos, 0, positionOffset, 1) 的
                    // positionOffset 在 trace 时是常量，编译后必须变成
                    // 运行期从 KV cache 长度算出来的值。
                    String rv = iv.runtimeIntVar;
                    if (rv == null) {
                        return null;
                    }
                    out.add("c10::IValue(" + rv + ")");
                    break;
                case FLOAT:
                    out.add("c10::IValue(" + fmtDouble(iv.doubleConst) + ")");
                    break;
                case BOOL:
                    out.add("c10::IValue(" + (iv.intConst != 0) + ")");
                    break;
                case INT_LIST:
                    // int[] 列表（shape / size / dims）
                    out.add("inductor_ivalue_int_list(" + intListVar(iv) + ")");
                    break;
                case TENSOR_LIST:
                    // Tensor[] 列表（cat 的输入）
                    out.add("inductor_ivalue_tensor_list("
                            + atenTensorListVar(iv) + ")");
                    break;
                case NONE:
                    // optional 参数没给值 → None
                    out.add("c10::IValue()");
                    break;
                case DEVICE:
                    // Device 参数（arange 的 device:Device?）
                    //
                    // ★ 用编译目标设备，不用图里捕获的值 ★
                    //
                    // 图里的 Device 常量是通过 JitNode.s() 读的
                    // `@ByRef std::string` —— JavaCPP 拿到的是悬垂引用，
                    // 值恒为空 → ordinal 退化成 0（CPU）。
                    // 结果就是 arange 在 CPU 上造表，再喂给 MPS 算子 →
                    // "Passed CPU tensor to MPS op"。
                    //
                    // 所以这里直接用 targetDeviceOrdinal —— 与官方 AOTI
                    // 一致：导出时就知道目标平台。
                    out.add("inductor_ivalue_device(" + targetDeviceOrdinal
                            + ", -1)");
                    break;
                default:
                    // 未知类型 → 交专用实现
                    return null;
            }
        }
        if (out.isEmpty()) {
            return null;
        }
        return out;
    }

    /**
     * Tensor[] 列表 → {@code std::vector<at::Tensor>} 的 C++ 表达式。
     *
     * <p>与 StableIValue 版不同，这里直接放 {@code at::Tensor} 的拷贝
     * （引用计数 +1），不涉及任何句柄所有权转移 ——
     * 所以常量元素和中间元素可以一视同仁。
     */
    private String atenTensorListVar(InductorIr.Value v) {
        if (v.tensorListNames == null || v.tensorListNames.isEmpty()) {
            return "std::vector<at::Tensor>{}";
        }
        StringBuilder sb = new StringBuilder("std::vector<at::Tensor>{");
        for (int i = 0; i < v.tensorListNames.size(); i++) {
            if (i > 0) {
                sb.append(", ");
            }
            String name = v.tensorListNames.get(i);
            sb.append("(*reinterpret_cast<at::Tensor*>(")
                    .append(varOf(name)).append("))");
        }
        return sb.append("}").toString();
    }

    /**
     * int[] 列表的 C++ 表达式。
     *
     * <p>列表元素在 trace 图里是编译期常量，所以直接生成一个
     * {@code std::vector<int64_t> 的字面量}，运行期零成本。
     */
    private String intListVar(InductorIr.Value v) {
        if (v.intList == null || v.intList.length == 0) {
            return "std::vector<int64_t>{}";
        }
        StringBuilder sb = new StringBuilder("std::vector<int64_t>{");
        for (int i = 0; i < v.intList.length; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(v.intList[i]);
        }
        return sb.append("}").toString();
    }

    /**
     * Tensor[] 列表的 C++ 表达式。
     *
     * <p>需要先把每个元素包成 {@code torch::stable::Tensor}。
     * 但 stable::Tensor 会<b>接管</b>句柄所有权 —— 所以这里
     * 必须用「复制一份句柄」的版本（{@code stable_from_const_tensor}
     * 那套逻辑的反向），否则元素句柄被置空，
     * 下游算子再用到就崩了。
     *
     * <p>所以这里生成的是一个临时的 {@code std::vector<torch::stable::Tensor>}，
     * 元素用 {@code aoti_torch_new_tensor_handle} 复制（引用计数 +1）。
     */
    private String tensorListVar(InductorIr.Value v) {
        if (v.tensorListNames == null || v.tensorListNames.isEmpty()) {
            return "std::vector<torch::stable::Tensor>{}";
        }
        StringBuilder sb = new StringBuilder("std::vector<torch::stable::Tensor>{");
        for (int i = 0; i < v.tensorListNames.size(); i++) {
            if (i > 0) {
                sb.append(", ");
            }
            String name = v.tensorListNames.get(i);
            sb.append("inductor_stable_tensor(").append(varOf(name)).append(")");
        }
        return sb.append("}").toString();
    }

    /** 按 value 名取 C++ 表达式（tensor list 元素用）。 */
    private String varOf(String name) {
        Integer ci = constIndex.get(name);
        if (ci != null) {
            return "constants_->at(" + ci + ").get()";
        }
        String n = varNames.get(name);
        if (n == null) {
            n = sanitize(name);
            varNames.put(name, n);
        }
        return n;
    }

    /**
     * int[] 列表 → 原生算子要的 {@code const int64_t*}。
     *
     * <p>原生 AOTI 算子的签名形如：
     * <pre>
     *   aoti_torch_mps_reshape(AtenTensorHandle self,
     *       const int64_t* shape, int64_t shape_len_, AtenTensorHandle* ret0)
     * </pre>
     * 所以需要一个 {@code int64_t[]} 数组 —— 这里生成一个
     * 命名的静态数组（避免临时数组的生命周期问题）。
     */
    private String intListArray(InductorIr.Value v) {
        String name = "aoti_ilist_" + (ilistCounter++);
        ilistArrays.put(name, v.intList);
        return name;
    }

    /**
     * Tensor[] 列表 → 原生算子要的 {@code const AtenTensorHandle*}。
     *
     * <p>★ 必须「先声明、后填充」★
     *
     * <p>原生算子要的是 {@code const AtenTensorHandle*} 指针，所以需要一个
     * 命名的数组。但这个数组的元素是 <b>SSA 变量</b>（{@code t248} 等），
     * 而那些变量在声明时全是 {@code nullptr}（中间张量句柄声明在函数开头），
     * 直到各自的节点被执行才被赋值。
     *
     * <p>如果写成 {@code AtenTensorHandle aoti_tlist_0[] = {t248, t256};}
     * 这样的**初始化式**，数组会在声明那一刻就把 {@code nullptr} 拷进去，
     * 之后 t248/t256 被赋值也不会更新数组内容 ——
     * 于是 {@code aoti_torch_mps_cat} 拿到的是 {@code [nullptr, nullptr]}，
     * 在 {@code resolve_tensor_list_dispatch_flags} 里解引用空指针 →
     * <b>SIGSEGV</b>。
     *
     * <p>正确做法：先声明空数组，在<b>调用点前一行</b>逐个赋值。
     */
    private String tensorListArray(InductorIr.Value v) {
        String name = "aoti_tlist_" + (tlistCounter++);
        tlistArrays.put(name, v.tensorListNames);
        return name;
    }

    /** 待声明的 int[] 数组（名字 → 元素）。 */
    private final Map<String, int[]> ilistArrays = new HashMap<>();
    /** 待声明的 Tensor[] 数组（名字 → 元素 value 名）。 */
    private final Map<String, List<String>> tlistArrays = new HashMap<>();
    /**
     * 当前节点待填充的 Tensor[] 列表数组。
     *
     * <p>每项是 {@code [数组名, "值名1,值名2,..."]}。
     * 在调用原生算子之前逐个赋值 —— 见 {@link #tensorListArray}。
     */
    private final List<String[]> pendingListFills = new ArrayList<>();
    private int ilistCounter;
    private int tlistCounter;

    /**
     * 把待填充的 Tensor[] 列表数组写到调用点前。
     *
     * <p>★ 必须在原生算子调用前一刻调用 ★
     *
     * <p>这些数组的元素是 SSA 变量（{@code t248} 等）。在函数开头声明时
     * 它们全是 {@code nullptr}，只有等各自的节点跑完才被赋值。
     * 所以填充必须紧挨着调用点（{@code aoti_torch_mps_cat(aoti_tlist_0, 2, ...)}），
     * 否则数组里还是 {@code nullptr} → {@code resolve_tensor_list_dispatch_flags}
     * 解引用空指针 → SIGSEGV。
     */
    private void appendListFills(StringBuilder b) {
        for (String[] fill : pendingListFills) {
            String[] names = fill[1].split(",");
            for (int i = 0; i < names.length; i++) {
                b.append("    ").append(fill[0]).append("[").append(i)
                        .append("] = ").append(varOf(names[i])).append(";\n");
            }
        }
        pendingListFills.clear();
    }

    // ==================================================================
    // 辅助
    // ==================================================================

    /** value 的 C++ 变量名。 */
    private String var(InductorIr.Value v) {
        if (v == null) {
            return null;
        }
        // 常量：返回「现取」的表达式（不缓存局部变量）。
        //
        // 为什么不能缓存成局部变量：
        //   AtenTensorHandle c = constants_->at(0).get();
        // dispatcher 路径会把句柄包成 stable::Tensor（接管所有权），
        // 跑完一次 run_impl 局部变量就成 nullptr 了，第二次跑就崩。
        Integer ci = constIndex.get(v.name);
        if (ci != null) {
            return "constants_->at(" + ci + ").get()";
        }
        String n = varNames.get(v.name);
        if (n == null) {
            n = sanitize(v.name);
            varNames.put(v.name, n);
        }
        return n;
    }

    /**
     * 常量 buffer 的 C++ 变量名。
     *
     * <p>常量在 IR 里的 value 名是 {@code tensor_constant_N}，但这个名字
     * 和「中间张量」的命名规则会撞车（都在同一作用域）。所以常量统一用
     * 前缀 {@code aoti_const_} 区分。
     *
     * <p><b>返回的是「现取」的表达式</b>：{@code constants_->at(N).get()}。
     * 不能缓存成局部变量 —— dispatcher 路径的 stable::Tensor 会接管
     * 所有权并把句柄置空，跑完一次 run_impl 常量就失效了。
     */
    private String constVar(InductorIr.Buffer buf) {
        String n = "aoti_const_" + sanitize(buf.name);
        varNames.put(buf.value.name, n);
        return n;
    }

    /** 常量在 AOTI 常量表里的下标（-1 表示不是常量）。 */
    private final Map<String, Integer> constIndex = new HashMap<>();

    /** value 是不是常量。 */
    private boolean isConst(InductorIr.Value v) {
        return v != null && constIndex.containsKey(v.name);
    }

    /** TorchScript kind 的短名。 */
    static String shortName(String kind) {
        if (kind == null) {
            return "";
        }
        int i = kind.lastIndexOf("::");
        String s = i < 0 ? kind : kind.substring(i + 2);
        int j = s.lastIndexOf('.');
        return j < 0 ? s : s.substring(0, j);
    }

    /** 变量名消毒：只保留字母数字与下划线。 */
    static String sanitize(String s) {
        if (s == null || s.isEmpty()) {
            return "v_tmp";
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            sb.append(Character.isLetterOrDigit(c) || c == '_' ? c : '_');
        }
        return sb.toString();
    }

    /** int[] → "{1, 2, 3}"。 */
    static String intArray(int[] a) {
        if (a == null || a.length == 0) {
            return "";
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < a.length; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(a[i]);
        }
        return sb.toString();
    }

    /** 连续（row-major）形状的 stride。 */
    static int[] strides(int[] shape) {
        int[] st = new int[shape.length];
        int acc = 1;
        for (int k = shape.length - 1; k >= 0; k--) {
            st[k] = acc;
            acc *= shape[k];
        }
        return st;
    }

    /** double → C++ 字面量。 */
    static String fmtDouble(double d) {
        if (d == Math.rint(d) && !Double.isInfinite(d) && Math.abs(d) < 1e15) {
            return String.format("%.1f", d);
        }
        return String.format("%.17g", d);
    }

    /** DType → AOTI dtype 常量调用。 */
    static String dtypeConst(InductorIr.DType d) {
        switch (d) {
            case FLOAT16:  return "aoti_torch_dtype_float16()";
            case FLOAT64:  return "aoti_torch_dtype_float64()";
            case BFLOAT16: return "aoti_torch_dtype_bfloat16()";
            case INT64:    return "aoti_torch_dtype_int64()";
            case INT32:    return "aoti_torch_dtype_int32()";
            case INT16:    return "aoti_torch_dtype_int16()";
            case BOOL:     return "aoti_torch_dtype_bool()";
            case UINT8:    return "aoti_torch_dtype_uint8()";
            case INT8:     return "aoti_torch_dtype_int8()";
            default:       return "aoti_torch_dtype_float32()";
        }
    }

    /** DType → at::ScalarType 的整数码（元信息表用）。 */
    static int dtypeCode(InductorIr.DType d) {
        switch (d) {
            case FLOAT16:  return 5;    // at::kHalf
            case FLOAT64:  return 7;    // at::kDouble
            case BFLOAT16: return 15;   // at::kBFloat16
            case INT64:    return 4;    // at::kLong
            case INT32:    return 3;    // at::kInt
            case INT16:    return 2;    // at::kShort
            case BOOL:     return 11;   // at::kBool
            case UINT8:    return 0;    // at::kByte
            case INT8:     return 1;    // at::kChar
            default:       return 6;    // at::kFloat
        }
    }

    /** 设备 → AOTI device type 常量调用。 */
    String deviceConst() {
        switch (device) {
            case "mps":  return "aoti_torch_device_type_mps()";
            case "cuda": return "aoti_torch_device_type_cuda()";
            default:     return "aoti_torch_device_type_cpu()";
        }
    }

    /** C++ 字符串字面量转义。 */
    static String escape(String s) {
        if (s == null) {
            return "";
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '"' || c == '\\') {
                sb.append('\\').append(c);
            } else if (c == '\n') {
                sb.append("\\n");
            } else if (c == '\r') {
                sb.append("\\r");
            } else if (c == '\t') {
                sb.append("\\t");
            } else if (c < 32 || c > 126) {
                sb.append(String.format("\\%03o", (int) c));
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    // ==================================================================
    // AOTI 容器 C ABI
    // ==================================================================

    /**
     * 生成 AOTI 容器 C ABI 导出。
     *
     * <p>这些符号由宿主（{@code AOTIModelPackageLoader} / Python 的
     * {@code AOTIModelContainer}）通过 dlopen + dlsym 按名字查找，
     * 名字必须与 {@code interface.h} 完全一致。
     */
    /**
     * 引入共享的 AOTI C ABI 实现。
     *
     * <p>★ 为什么用共享头文件 ★
     * 宿主（AOTIModelPackageLoader）会 dlsym 一整组 AOTI 符号，
     * 少一个就直接失败：
     * <pre>
     * Error in dlopen or dlsym: dlsym(0x..., AOTInductorModelContainerGetNumOutputs):
     * symbol not found
     * </pre>
     * 传统导出器（aoti_export_impl.h）和本 Java Inductor 是两个独立的
     * AOTI 生产者，但**必须导出完全一致的符号集**。所以 ABI 只有一份
     * 实现，放在 {@code aoti_shared_abi.h} 里，两边都 #include 它。
     */
    private String sharedAbiInclude() {
        return "// ============================================================\n"
             + "// AOTI C ABI（共享实现，见 aoti_shared_abi.h）\n"
             + "// ============================================================\n"
             + "#include \"aoti_shared_abi.h\"\n\n";
    }

    // ==================================================================
    // AOTI C ABI：元信息查询
    //
    // ★ 为什么必须全 ★
    // AOTIModelPackageLoader / AOTIModelContainerRunner 会 dlsym 一整组
    // 符号（load_aoti_symbols），少一个就直接抛
    //   "dlsym(0x..., AOTInductorModelContainerGetNumOutputs): symbol not found"
    // 所以这里的 ABI 必须与 interface.h **一一对应**，缺一不可。
    // ==================================================================


}
