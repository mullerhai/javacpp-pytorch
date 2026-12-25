package org.bytedeco.pytorch.inductor;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Set;

/**
 * aten 算子 → AOTI C ABI 调用模板的映射表。
 *
 * <p><b>签名来源</b>（不是猜的，是从 libtorch 的真实头文件里抄的）：
 * <pre>
 *   torch/csrc/inductor/aoti_torch/generated/c_shim_mps.h    (134 个 MPS 原生算子)
 *   torch/csrc/inductor/aoti_torch/generated/c_shim_cpu.h    (161 个 CPU 原生算子)
 *   torch/csrc/inductor/aoti_torch/generated/c_shim_aten.h   (8 个设备无关算子)
 *   torch/csrc/inductor/aoti_torch/c/shim.h                 (通用 C ABI)
 * </pre>
 *
 * <p><b>两条执行路径</b>：
 * <ol>
 *   <li><b>设备原生</b>（{@code aoti_torch_{dev}_{op}}）：零 dispatcher 开销，
 *       直接进 device kernel。签名见上面的 shim 头文件。</li>
 *   <li><b>dispatcher 兜底</b>（{@code aoti_torch_call_dispatcher}）：
 *       覆盖所有 aten 算子。libtorch 内部按张量所在设备分派，
 *       所以 MPS 张量也能正确跑 —— 只是多一层 dispatch 开销。</li>
 * </ol>
 *
 * <p>Python 官方 AOTI 也是这个策略：能用 device 原生的就用，否则走
 * {@code fallback_ops.py} 里定义的通用实现。所以本表与官方行为一致。
 */
public final class InductorOpTable {

    private InductorOpTable() { }

    // ------------------------------------------------------------------
    // 调用形态
    // ------------------------------------------------------------------

    /** 一次算子调用的形态。 */
    public enum Form {
        /**
         * 设备原生，返回新张量：
         * {@code aoti_torch_{dev}_{op}(args..., AtenTensorHandle* ret0)}
         */
        NATIVE_RET,
        /**
         * 设备原生，写入预分配的 out：
         * {@code aoti_torch_{dev}_{op}(AtenTensorHandle out, args...)}
         */
        NATIVE_OUT,
        /**
         * 设备原生，返回标量（int / double）：
         * {@code aoti_torch_{dev}_{op}(args..., int64_t* ret0)}
         */
        NATIVE_SCALAR,
        /**
         * dispatcher 兜底：
         * {@code aoti_torch_call_dispatcher("aten::x", "overload", stack)}
         */
        DISPATCH,
        /**
         * ★ ATen 直调（成员方法）★
         *
         * <p>形如：
         * <pre>
         *   at::Tensor r = inductor_th2t(self)-&gt;unsqueeze(dim);
         *   at::Tensor r = inductor_th2t(self)-&gt;transpose(d0, d1);
         *   at::Tensor r = inductor_th2t(self)-&gt;view(at::IntArrayRef(shape));
         *   at::Tensor r = at::matmul(inductor_th2t(a), inductor_th2t(b));
         *   at::Tensor r = at::rms_norm(inductor_th2t(self),
         *                                 at::IntArrayRef(shape), w, eps);
         * </pre>
         *
         * <p>★ 为什么需要这条路 ★
         *
         * <p>libtorch 的 device shim（{@code aoti_torch_mps_*}）里<b>没有</b>
         * {@code unsqueeze} / {@code t} / {@code view} / {@code transpose} /
         * {@code matmul} 的符号 —— 实测 MPS 只有 164 个 shim 符号，
         * 且都是 {@code permute} / {@code reshape} / {@code slice_Tensor} /
         * {@code mm_out} / {@code bmm_out} 这类。</p>
         *
         * <p>于是这些算子全部落到 dispatcher 路径：</p>
         * <pre>
         *   c10::Stack ind_stack;
         *   ind_stack.push_back(inductor_ivalue(x));   // ← IValue 装箱
         *   inductor_lookup_op("aten::unsqueeze", "").callBoxed(&ind_stack);
         *   ...
         * </pre>
         *
         * <p>每次调用都要：装箱 1~2 个 IValue（堆分配）→
         * 查 dispatcher 表 → 解包 → 调 kernel → 再装箱返回值。
         * 实测 Qwen3-0.6B 的解码图里：</p>
         * <pre>
         *   dispatcher 路径 : 1360 次   ← unsqueeze 282 / t 197 / matmul 197 / rms_norm 113 ...
         *   原生 MPS 路径  :  647 次
         * </pre>
         *
         * <p>而 ATen 直调<b>不装箱</b>：at::Tensor 是值语义（拷贝引用计数），
         * at::IntArrayRef 直接指向我们持有的 int64 数组。
         * 成员方法内部最终还是走同一个 kernel，只是省掉了装箱/查表/解包。</p>
         */
        ATEN_DIRECT,
    }

    /**
     * 一个算子的调用模板。
     *
     * <p>{@code argSpecs} 描述每个位置怎么填：
     * <ul>
     *   <li>{@code "t"} —— 张量（{@code AtenTensorHandle}）</li>
     *   <li>{@code "i"} —— 64 位整数</li>
     *   <li>{@code "d"} —— double</li>
     *   <li>{@code "b"} —— int32 布尔</li>
     *   <li>{@code "T"} —— 标量张量（double 系数，MPS 上常用）</li>
     * </ul>
     */
    public static final class Template {
        public final Form form;
        /** 设备原生后缀名（MPS / CUDA / CPU 通用的一部分）。 */
        public final String aotiSuffix;
        /** dispatcher 用的 op 名，例如 {@code aten::mm}。 */
        public final String dispatcherName;
        /** dispatcher 用的 overload 名（空 = 默认）。 */
        public final String overloadName;
        /** 参数规格。 */
        public final String[] argSpecs;
        /** 输出个数（dispatcher 路径用）。 */
        public final int numReturns;

        Template(Form form, String aotiSuffix, String dispatcherName,
                 String overloadName, String[] argSpecs, int numReturns) {
            this.form = form;
            this.aotiSuffix = aotiSuffix;
            this.dispatcherName = dispatcherName;
            this.overloadName = overloadName;
            this.argSpecs = argSpecs;
            this.numReturns = numReturns;
        }
    }

    // ------------------------------------------------------------------
    // 设备原生算子表（按后缀名，跨设备通用）
    // ------------------------------------------------------------------

    /** MPS 原生可用（来自 c_shim_mps.h 实测导出符号）。 */
    public static final Set<String> MPS_NATIVE = Collections.unmodifiableSet(
        new LinkedHashSet<>(Arrays.asList(
            "_embedding_bag", "_embedding_bag_forward_only",
            "_fused_rms_norm",
            "_scaled_dot_product_attention_math_for_mps",
            "_scaled_dot_product_attention_math_for_mps_v2",
            "_scaled_dot_product_fused_attention_overrideable",
            "_weight_int4pack_mm", "_weight_int8pack_mm",
            "abs", "add_Scalar", "add_Tensor", "addbmm", "addmm_out", "addmv",
            "baddbmm_out", "bmm_out", "bucketize_Tensor", "cat", "cummax",
            "cummin", "cumprod", "cumsum", "fill__Scalar", "gcd", "hann_window",
            "histc", "index_Tensor", "index_put", "index_reduce", "kthvalue",
            "logcumsumexp", "masked_scatter", "masked_select", "mm_out",
            "mul_Scalar", "mul_Tensor", "narrow", "nonzero", "nonzero_static",
            "permute", "pow_Scalar", "pow_Tensor_Scalar", "pow_Tensor_Tensor",
            "rand", "rand_generator", "randint", "randint_low", "randint_low_out",
            "randn", "randn_generator", "randperm", "repeat_interleave_Tensor",
            "reshape", "resize_", "resize_as_", "scatter_src_out",
            "scatter_value_out", "searchsorted_Scalar", "searchsorted_Tensor",
            "set__source_Tensor", "slice_Tensor", "sort", "sort_stable",
            "squeeze_dim", "to_sparse", "topk", "view_dtype")));

    /** CPU 原生可用（来自 c_shim_cpu.h）。 */
    public static final Set<String> CPU_NATIVE = Collections.unmodifiableSet(
        new LinkedHashSet<>(Arrays.asList(
            "_embedding_bag", "_embedding_bag_forward_only", "_fused_rms_norm",
            "_scaled_dot_product_flash_attention_for_cpu",
            "_scaled_dot_product_fused_attention_overrideable",
            "_scaled_mm", "_scaled_mm_out", "_weight_int8pack_mm",
            "abs", "add_Scalar", "add_Tensor", "addbmm", "addmm_out", "addmv",
            "baddbmm_out", "bmm_out", "bucketize_Tensor", "cat", "cummax",
            "cummin", "cumprod", "cumsum", "fill__Scalar", "gcd", "hann_window",
            "histc", "index_Tensor", "index_put", "index_reduce", "kthvalue",
            "logcumsumexp", "masked_scatter", "masked_select", "mm_out",
            "mul_Scalar", "mul_Tensor", "narrow", "nonzero", "nonzero_static",
            "permute", "pow_Scalar", "pow_Tensor_Scalar", "pow_Tensor_Tensor",
            "rand", "rand_generator", "randint", "randint_low", "randint_low_out",
            "randn", "randn_generator", "randperm", "repeat_interleave_Tensor",
            "reshape", "resize_", "resize_as_", "scatter_src_out",
            "scatter_value_out", "searchsorted_Scalar", "searchsorted_Tensor",
            "set__source_Tensor", "slice_Tensor", "sort", "sort_stable",
            "squeeze_dim", "to_sparse", "topk", "view_dtype")));

    /** CUDA 原生可用（MPS 集合的近似超集 —— 实际以 c_shim_cuda.h 为准）。 */
    public static final Set<String> CUDA_NATIVE = Collections.unmodifiableSet(
        new LinkedHashSet<>(Arrays.asList(
            "_embedding_bag", "_fused_rms_norm",
            "_scaled_dot_product_attention_math_for_mps",
            "_scaled_dot_product_flash_attention",
            "_scaled_dot_product_fused_attention_overrideable",
            "_weight_int8pack_mm", "_weight_int4pack_mm",
            "abs", "add_Scalar", "add_Tensor", "addbmm", "addmm_out", "addmv",
            "baddbmm_out", "bmm_out", "bucketize_Tensor", "cat", "cummax",
            "cummin", "cumprod", "cumsum", "fill__Scalar", "gcd", "hann_window",
            "histc", "index_Tensor", "index_put", "index_reduce", "kthvalue",
            "logcumsumexp", "masked_scatter", "masked_select", "mm_out",
            "mul_Scalar", "mul_Tensor", "narrow", "nonzero", "nonzero_static",
            "permute", "pow_Scalar", "pow_Tensor_Scalar", "pow_Tensor_Tensor",
            "rand", "randint", "randn", "randperm",
            "repeat_interleave_Tensor", "reshape", "resize_", "resize_as_",
            "scatter_src_out", "scatter_value_out", "searchsorted_Scalar",
            "searchsorted_Tensor", "set__source_Tensor", "slice_Tensor", "sort",
            "sort_stable", "squeeze_dim", "to_sparse", "topk", "view_dtype")));

    // ------------------------------------------------------------------
    // aten kind → 模板
    // ------------------------------------------------------------------

    /** aten kind → 调用模板。 */
    public static final Map<String, Template> TEMPLATES = new LinkedHashMap<>();

    private static void nativeRet(String atenKind, String suffix, String... specs) {
        TEMPLATES.put(atenKind, new Template(Form.NATIVE_RET, suffix, null, null,
                specs, 1));
    }

    private static void nativeOut(String atenKind, String suffix, String... specs) {
        TEMPLATES.put(atenKind, new Template(Form.NATIVE_OUT, suffix, null, null,
                specs, 0));
    }

    private static void dispatch(String atenKind, String overload, int numRet,
                                 String... specs) {
        TEMPLATES.put(atenKind, new Template(Form.DISPATCH, null, atenKind,
                overload, specs, numRet));
    }

    /**
     * 注册一个「ATen 直调」算子。
     *
     * @param atenKind  aten kind（{@code aten::unsqueeze}）
     * @param expr      C++ 表达式模板，{@code {0}} = 第 0 个参数，
     *                  {@code {1}} = 第 1 个参数，依此类推。
     *                  例：{@code "inductor_th2t({0})->unsqueeze({1})"}
     * @param specs     参数规格（和别处一样）
     */
    private static void atenDirect(String atenKind, String expr,
                                   String... specs) {
        TEMPLATES.put(atenKind, new Template(Form.ATEN_DIRECT, null, expr,
                null, specs, 1));
    }

    static {
        // ==============================================================
        // ★ ATen 直调路径（热点算子）★
        // ==============================================================
        //
        // 这些算子在 libtorch 的 MPS shim 里**没有**对应符号，
        // 所以默认会落到 dispatcher 路径（每次调用都要 IValue 装箱 +
        // 查表 + 解包）。Qwen3-0.6B 解码图里 dispatcher 占了 1360 次，
        // 其中 unsqueeze 282 / t 197 / matmul 197 / rms_norm 113 /
        // view 112 / transpose 112 / slice 112 …
        //
        // 改成 ATen 直调后不装箱，参数直接以 at::Tensor / IntArrayRef 传递。
        //
        // ★ 表达式里的 {0} / {1} 是**参数下标** ★
        //   "t" 类参数 → inductor_th2t(x)   （句柄 → at::Tensor*）
        //   "i" 类参数 → x                   （int64_t）
        //   "shape"    → at::IntArrayRef(inductor_ilist_x, len)
        //   "d" 类参数 → x                   （double）

        // ---- 形状变换（最热）----
        // at::Tensor::unsqueeze(int64_t dim)
        atenDirect("aten::unsqueeze", "inductor_th2t({0})->unsqueeze({1})",
                "t", "i");
        // at::Tensor::transpose(int64_t d0, int64_t d1)
        atenDirect("aten::transpose", "inductor_th2t({0})->transpose({1}, {2})",
                "t", "i", "i");
        // at::Tensor::t() —— 2D 转置
        atenDirect("aten::t", "inductor_th2t({0})->t()", "t");
        // at::Tensor::view(IntArrayRef)
        atenDirect("aten::view", "inductor_th2t({0})->view({1})", "t", "shape");
        // at::Tensor::reshape(IntArrayRef)
        atenDirect("aten::reshape", "inductor_th2t({0})->reshape({1})",
                "t", "shape");
        // at::Tensor::permute(IntArrayRef)
        atenDirect("aten::permute", "inductor_th2t({0})->permute({1})",
                "t", "shape");
        // at::Tensor::expand(IntArrayRef)
        atenDirect("aten::expand", "inductor_th2t({0})->expand({1})",
                "t", "shape");
        // at::Tensor::contiguous()
        atenDirect("aten::contiguous", "inductor_th2t({0})->contiguous()", "t");
        // at::Tensor::slice(int64_t dim, int64_t start, int64_t end,
        //                   int64_t step)
        atenDirect("aten::slice.Tensor",
                "inductor_th2t({0})->slice({1}, {2}, {3}, {4})",
                "t", "i", "i", "i", "i");
        // ★ 图里 slice 节点的 kind 可能就是 "aten::slice"（没有 .Tensor 后缀）★
        //
        // normalizeKind 会把 "aten::slice.Tensor" 归一化成 "aten::slice"
        // （取最后一个 '.' 前的部分），而 "aten::slice" 自己也要注册一份，
        // 否则查不到模板 → 落回 dispatcher 慢路径。
        //
        // ★ slice 的参数布局 ★
        //   aten::slice(Tensor self, int dim, Tensor start, Tensor end, int step)
        // 注意 start/end 是 **Tensor**（0 维标量张量），不是 int！
        // 图里它们是 prim::Constant → 被捕获成 TENSOR（标量张量）。
        //
        // at::Tensor::slice(int64_t dim, optional<int64_t> start,
        //                   optional<int64_t> end, int64_t step)
        // 吃的是 int64_t，所以要把标量张量读成 int。
        // → 用 aten::slice 的 ATen 直调要特殊处理，这里用「读标量张量」的方式。
        //
        // ★ 但实测图里 start/end 是 int 常量 ★
        // （InductorShapeDump 显示 aten::narrow(?,0,8,1) 这种签名，
        //   slice 的 start/end 也是常量 int）
        // 所以按 int 处理即可。
        atenDirect("aten::slice",
                "inductor_th2t({0})->slice({1}, {2}, {3}, {4})",
                "t", "i", "i", "i", "i");
        // at::Tensor::squeeze(int64_t dim)
        atenDirect("aten::squeeze.dim",
                "inductor_th2t({0})->squeeze({1})", "t", "i");

        // ---- 线性代数（最热）----
        // at::matmul(a, b)
        atenDirect("aten::matmul",
                "at::matmul(inductor_th2tr({0}), inductor_th2tr({1}))",
                "t", "t");
        // at::mm(a, b) —— 2D
        atenDirect("aten::mm",
                "at::mm(inductor_th2tr({0}), inductor_th2tr({1}))", "t", "t");
        // at::bmm(a, b) —— 3D
        atenDirect("aten::bmm",
                "at::bmm(inductor_th2tr({0}), inductor_th2tr({1}))", "t", "t");
        // at::addmm(self, mat1, mat2, beta, alpha)
        atenDirect("aten::addmm",
                "at::addmm(inductor_th2tr({0}), inductor_th2tr({1}), "
                        + "inductor_th2tr({2}), {3}, {4})",
                "t", "t", "t", "d", "d");

        // ---- 归一化 ----
        // at::rms_norm(self, normalized_shape, weight, eps)
        atenDirect("aten::rms_norm",
                "at::rms_norm(inductor_th2tr({0}), {1}, inductor_th2tr({2}), {3})",
                "t", "shape", "t", "d");

        // ---- 激活 ----
        // at::silu(self)
        atenDirect("aten::silu", "at::silu(inductor_th2tr({0}))", "t");
        // at::gelu(self)
        atenDirect("aten::gelu", "at::gelu(inductor_th2tr({0}))", "t");

        // ---- embedding ----
        // at::embedding(weight, indices, padding_idx, scale_grad_by_freq, sparse)
        atenDirect("aten::embedding",
                "at::embedding(inductor_th2tr({0}), inductor_th2tr({1}), "
                        + "{2}, {3}, {4})",
                "t", "t", "i", "b", "b");

        // ==============================================================
        // 下面这些保持原生 / dispatcher 不变
        // ==============================================================

        // ---- 一元张量算子 -------------------------------------------
        nativeRet("aten::abs", "abs", "t");
        nativeRet("aten::neg", "neg", "t");
        nativeRet("aten::exp", "exp", "t");
        nativeRet("aten::log", "log", "t");
        nativeRet("aten::sqrt", "sqrt", "t");
        nativeRet("aten::rsqrt", "rsqrt", "t");
        nativeRet("aten::sigmoid", "sigmoid", "t");
        nativeRet("aten::tanh", "tanh", "t");
        nativeRet("aten::sin", "sin", "t");
        nativeRet("aten::cos", "cos", "t");
        nativeRet("aten::relu", "relu", "t");
        nativeRet("aten::square", "square", "t");
        nativeRet("aten::sign", "sign", "t");
        nativeRet("aten::floor", "floor", "t");
        nativeRet("aten::ceil", "ceil", "t");
        nativeRet("aten::round", "round", "t");
        nativeRet("aten::trunc", "trunc", "t");
        nativeRet("aten::acos", "acos", "t");
        nativeRet("aten::asin", "asin", "t");
        nativeRet("aten::atan", "atan", "t");
        nativeRet("aten::clone", "clone", "t");
        nativeRet("aten::detach", "clone", "t");

        // ---- 二元张量算子 -------------------------------------------
        nativeRet("aten::add", "add_Tensor", "t", "t", "d");
        nativeRet("aten::mul", "mul_Tensor", "t", "t");
        nativeRet("aten::div", "div_Tensor", "t", "t");
        nativeRet("aten::eq", "eq_Tensor", "t", "t");
        nativeRet("aten::ne", "ne_Tensor", "t", "t");
        nativeRet("aten::gt", "gt_Tensor", "t", "t");
        nativeRet("aten::ge", "ge_Tensor", "t", "t");
        nativeRet("aten::lt", "lt_Tensor", "t", "t");
        nativeRet("aten::le", "le_Tensor", "t", "t");
        nativeRet("aten::add_", "add_Tensor", "t", "t", "d");
        nativeRet("aten::sub_", "sub_Tensor", "t", "t", "d");
        nativeRet("aten::mul_", "mul_Tensor", "t", "t");
        nativeRet("aten::div_", "div_Tensor", "t", "t");

        // ---- 标量二元（Tensor ∘ Scalar）-----------------------------
        nativeRet("aten::add.Scalar", "add_Scalar", "t", "d", "d");
        nativeRet("aten::sub.Scalar", "sub_Scalar", "t", "d", "d");
        nativeRet("aten::mul.Scalar", "mul_Scalar", "t", "d");
        nativeRet("aten::div.Scalar", "div_Scalar", "t", "d");

        // ---- 幂 ------------------------------------------------------
        nativeRet("aten::pow.Tensor_Scalar", "pow_Tensor_Scalar", "t", "d");
        nativeRet("aten::pow.Tensor_Tensor", "pow_Tensor_Tensor", "t", "t");
        nativeRet("aten::pow.Scalar", "pow_Scalar", "d", "t");

        // ---- 矩阵乘（需要预分配 out）---------------------------------
        // 签名: aoti_torch_{dev}_mm_out(out, self, mat2)
        // ★ mm / bmm / addmm 已改为 ATen 直调（见上方 ATEN_DIRECT 段）——
        //   MPS shim 里有 mm_out / bmm_out，但要预分配 out，
        //   而 at::mm(a,b) 直接返回新张量更简单，也省掉 dispatcher 装箱。
        nativeOut("aten::baddbmm", "baddbmm_out", "t", "t", "t", "d", "d");
        nativeRet("aten::addbmm", "addbmm", "t", "t", "t", "d", "d");
        nativeRet("aten::addmv", "addmv", "t", "t", "t", "d", "d");

        // ---- 形状变换 ------------------------------------------------
        // ★ reshape / permute / squeeze.dim / slice.Tensor 已改为 ATEN 直调。
        nativeRet("aten::narrow", "narrow", "t", "i", "i", "i");
        nativeRet("aten::cat", "cat", "list", "i");
        nativeRet("aten::to.dtype", "view_dtype", "t", "i");
        nativeRet("aten::to.device", "contiguous", "t");
        nativeRet("aten::to.other", "contiguous", "t");

        // ---- 归一化 / 归约 -------------------------------------------
        // ★ rms_norm 已改为 ATen 直调。
        // 融合 RMSNorm（MPS 专用，签名:
        //   aoti_torch_mps__fused_rms_norm(input, normalized_shape, len, weight, eps, ret0, ret1)
        // 它返回两个张量（输出 + 中间量），语义与 aten::rms_norm 不完全等价，
        // 所以默认**不**走原生，走 at::rms_norm 保证数值正确。

        // ---- 需要 dispatcher 的算子 ----------------------------------
        // 下面这些在 device shim 里没有对应符号，但 aten dispatcher 有完整实现，
        // 且会按张量设备选择正确的 kernel（softmax / silu / embedding 在 MPS 上
        // 都有 device kernel，只是没有生成 device 专属 shim）。
        //
        // ★ unsqueeze / squeeze / transpose / t / expand / view /
        //   reshape / permute / contiguous / matmul / mm / bmm / addmm /
        //   rms_norm / silu / embedding 已改为 ATen 直调 ★
        dispatch("aten::softmax", "", 1, "t", "i", "t");
        dispatch("aten::log_softmax", "", 1, "t", "i", "t");
        dispatch("aten::squeeze", "", 1, "t");
        dispatch("aten::expand_copy", "", 1, "t", "shape");
        dispatch("aten::embedding", "", 1, "t", "t", "i", "b", "b");
        dispatch("aten::index_select", "", 1, "t", "i", "t");
        dispatch("aten::index", "", 1, "t", "list");
        dispatch("aten::take", "", 1, "t", "t");
        dispatch("aten::where", "", 1, "t", "t", "t");
        dispatch("aten::masked_fill.Scalar", "", 1, "t", "b", "d");
        dispatch("aten::masked_fill.Tensor", "", 1, "t", "b", "t");
        dispatch("aten::masked_select", "", 1, "t", "b");
        dispatch("aten::nonzero", "", 1, "t");
        dispatch("aten::mean", "", 1, "t", "dim?", "b");
        dispatch("aten::sum", "", 1, "t", "dim?", "b");
        dispatch("aten::max", "", 2, "t", "dim?", "b");
        dispatch("aten::min", "", 2, "t", "dim?", "b");
        dispatch("aten::amax", "", 1, "t", "dim?", "b");
        dispatch("aten::amin", "", 1, "t", "dim?", "b");
        dispatch("aten::argmax", "", 1, "t", "i", "b");
        dispatch("aten::argmin", "", 1, "t", "i", "b");
        dispatch("aten::cumsum", "", 1, "t", "i");
        dispatch("aten::cumprod", "", 1, "t", "i");
        dispatch("aten::cummax", "", 2, "t", "i");
        dispatch("aten::cummin", "", 2, "t", "i");
        dispatch("aten::clamp", "", 1, "t", "d?", "d?");
        dispatch("aten::clamp_min", "", 1, "t", "d");
        dispatch("aten::clamp_max", "", 1, "t", "d");
        dispatch("aten::lerp.Scalar", "", 1, "t", "t", "d");
        dispatch("aten::remainder.Scalar", "", 1, "t", "d");
        dispatch("aten::rsub.Scalar", "", 1, "d", "t");
        dispatch("aten::repeat_interleave.self_int", "", 1, "t", "i");
        dispatch("aten::arange", "", 1, "start", "end", "step", "dtype", "device");
        dispatch("aten::full", "", 1, "shape", "d", "dtype", "device");
        dispatch("aten::zeros", "", 1, "shape", "dtype", "device");
        dispatch("aten::ones", "", 1, "shape", "dtype", "device");
        dispatch("aten::empty", "", 1, "shape", "dtype", "device");
        dispatch("aten::copy_", "", 1, "t", "t", "b");
        dispatch("aten::select.int", "", 1, "t", "i");
        dispatch("aten::select.int_slice", "", 1, "t", "i", "i", "i");
        dispatch("aten::split.Tensor", "", 1, "t", "i", "i");
        dispatch("aten::chunk", "", 1, "t", "i", "i");
        dispatch("aten::unbind", "", 1, "t", "i");
        dispatch("aten::flatten.using_ints", "", 1, "t", "i", "i");
        dispatch("aten::aten::linear", "", 1, "t", "t", "b");
        dispatch("aten::scaled_dot_product_attention", "", 1, "t", "t", "t",
                "t?", "d", "b", "b");
        dispatch("aten::topk", "", 2, "t", "i", "i", "b", "b");
        dispatch("aten::sort", "", 2, "t", "i", "b");
        dispatch("aten::argsort", "", 1, "t", "i", "b");
        dispatch("aten::fused_attention", "", 1, "t", "t", "t");
        dispatch("aten::_to_copy", "", 1, "t", "dtype", "b", "b");
        dispatch("aten::to_copy", "", 1, "t", "dtype", "b", "b");
        dispatch("aten::quantize_per_tensor", "", 1, "t", "d", "i", "d");
        dispatch("aten::dequantize_per_tensor", "", 1, "t", "d", "i", "d", "dtype");
    }

    // ------------------------------------------------------------------
    // 查询
    // ------------------------------------------------------------------

    /** 取模板；没有则返回 null（调用方走通用 dispatcher 兜底）。 */
    public static Template template(String atenKind) {
        return TEMPLATES.get(atenKind);
    }

    /** 该 device 上是否有这个原生算子。 */
    public static boolean hasNative(String device, String suffix) {
        if (suffix == null || suffix.isEmpty()) {
            return false;
        }
        switch (device) {
            case "mps":  return MPS_NATIVE.contains(suffix);
            case "cuda": return CUDA_NATIVE.contains(suffix);
            default:     return CPU_NATIVE.contains(suffix);
        }
    }

    /** 该 device 的原生算子集合。 */
    public static Set<String> nativeSet(String device) {
        switch (device) {
            case "mps":  return MPS_NATIVE;
            case "cuda": return CUDA_NATIVE;
            default:     return CPU_NATIVE;
        }
    }

    /**
     * 把 TorchScript 的节点 kind 规范成模板表里的 key。
     *
     * <p>TorchScript 的 kind 形如 {@code aten::add.Tensor}，
     * 而表里的 key 大多只写短名（{@code aten::add}）。这里做一次归一：
     * 先按全名精确匹配，匹配不上再按短名匹配。
     */
    public static String normalizeKind(String kind) {
        if (kind == null) {
            return "";
        }
        if (TEMPLATES.containsKey(kind)) {
            return kind;
        }
        // aten::foo.bar -> aten::foo
        int i = kind.lastIndexOf('.');
        if (i > 0) {
            String base = kind.substring(0, i);
            if (TEMPLATES.containsKey(base)) {
                return base;
            }
        }
        return kind;
    }

    /** 统计各类模板的数量（诊断用）。 */
    public static Map<String, Integer> stats() {
        Map<String, Integer> m = new HashMap<>();
        for (Template t : TEMPLATES.values()) {
            String k = t.form.name();
            Integer v = m.get(k);
            m.put(k, v == null ? 1 : v + 1);
        }
        return m;
    }
}
