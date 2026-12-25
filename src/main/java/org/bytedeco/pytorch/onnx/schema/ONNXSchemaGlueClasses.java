package org.bytedeco.pytorch.onnx.schema;

/**
 * ONNX 算子 schema 胶水类的<b>全量编译期清单</b>。
 *
 * <h2>为什么是这个文件</h2>
 *
 * <p>javacpp 的 {@code org.bytedeco:onnx} preset 把官方 ONNX 的每一个
 * 「算子 x opset 版本」形态都编译成了一个独立的 Java 胶水类，形如
 * {@code GRU_Onnx_ver14} / {@code ZipMap_OnnxML_ver1}。这些类是
 * {@code @Opaque} 标记类：<b>没有成员方法</b>，它们的唯一作用是在
 * <b>类加载（静态初始化）时</b>把对应版本的 schema 注册进原生
 * {@code onnx::OpSchemaRegistry}。</p>
 *
 * <p>因此「把全部算子映射进来」的正确做法是：</p>
 * <ol>
 *   <li>把每一个胶水类都以 <b>类字面量</b>（{@code Xxx_Onnx_verN.class}）
 *       的形式写进本文件 —— 而不是写成字符串名字。
 *       这样任何一个类名写错、或者 preset 版本里没有这个类，
 *       <b>编译期就会报错</b>，不会等到运行期才发现映射表缺条目；</li>
 *   <li>在 {@link #loadAll()} 里遍历这些类字面量触发它们的类初始化，
 *       从而把全部版本形态的 schema 注册进原生注册表。</li>
 * </ol>
 *
 * <p>本类采用「{@code Class<?>} 常量 + 遍历触发初始化」的写法：
 * {@link #ALL} 里每一个元素都是 {@code .class} 字面量，
 * 保证 javac 在编译期就逐个核对类是否存在。</p>
 *
 * <h2>规模</h2>
 * <ul>
 *   <li>算子形态（胶水类）总数：634</li>
 *   <li>不同算子数：221</li>
 *   <li>覆盖域：{@code ai.onnx} / {@code ai.onnx.ml} /
 *       {@code ai.onnx.preview.training}</li>
 * </ul>
 *
 * @see ONNXSchemaRegistry
 * @see ONNXAtenOpMap
 */
public final class ONNXSchemaGlueClasses {

    /** 胶水类总数（算子 x opset 版本形态）。 */
    public static final int TOTAL_GLUE_CLASSES = 634;

    /** 不同算子数。 */
    public static final int TOTAL_OPERATORS = 221;

    /** OpSet 聚合类数量。 */
    public static final int TOTAL_OPSET_CLASSES = 33;

    /** preset 内全部胶水类数量（算子形态 + OpSet 聚合类）。 */
    public static final int TOTAL_ALL_CLASSES = 667;


    // ---------------------------------------------------------------
    // 全量胶水类清单（类字面量，编译期校验类是否存在）
    // ---------------------------------------------------------------

    // ---- Abs (ai.onnx) ----
    public static final Class<?> Abs_Onnx_ver1 = org.bytedeco.onnx.Abs_Onnx_ver1.class;
    public static final Class<?> Abs_Onnx_ver6 = org.bytedeco.onnx.Abs_Onnx_ver6.class;
    public static final Class<?> Abs_Onnx_ver13 = org.bytedeco.onnx.Abs_Onnx_ver13.class;
    // ---- Acos (ai.onnx) ----
    public static final Class<?> Acos_Onnx_ver7 = org.bytedeco.onnx.Acos_Onnx_ver7.class;
    public static final Class<?> Acos_Onnx_ver22 = org.bytedeco.onnx.Acos_Onnx_ver22.class;
    // ---- Acosh (ai.onnx) ----
    public static final Class<?> Acosh_Onnx_ver9 = org.bytedeco.onnx.Acosh_Onnx_ver9.class;
    public static final Class<?> Acosh_Onnx_ver22 = org.bytedeco.onnx.Acosh_Onnx_ver22.class;
    // ---- Add (ai.onnx) ----
    public static final Class<?> Add_Onnx_ver1 = org.bytedeco.onnx.Add_Onnx_ver1.class;
    public static final Class<?> Add_Onnx_ver6 = org.bytedeco.onnx.Add_Onnx_ver6.class;
    public static final Class<?> Add_Onnx_ver7 = org.bytedeco.onnx.Add_Onnx_ver7.class;
    public static final Class<?> Add_Onnx_ver13 = org.bytedeco.onnx.Add_Onnx_ver13.class;
    public static final Class<?> Add_Onnx_ver14 = org.bytedeco.onnx.Add_Onnx_ver14.class;
    // ---- AffineGrid (ai.onnx) ----
    public static final Class<?> AffineGrid_Onnx_ver20 = org.bytedeco.onnx.AffineGrid_Onnx_ver20.class;
    // ---- And (ai.onnx) ----
    public static final Class<?> And_Onnx_ver1 = org.bytedeco.onnx.And_Onnx_ver1.class;
    public static final Class<?> And_Onnx_ver7 = org.bytedeco.onnx.And_Onnx_ver7.class;
    // ---- ArgMax (ai.onnx) ----
    public static final Class<?> ArgMax_Onnx_ver1 = org.bytedeco.onnx.ArgMax_Onnx_ver1.class;
    public static final Class<?> ArgMax_Onnx_ver11 = org.bytedeco.onnx.ArgMax_Onnx_ver11.class;
    public static final Class<?> ArgMax_Onnx_ver12 = org.bytedeco.onnx.ArgMax_Onnx_ver12.class;
    public static final Class<?> ArgMax_Onnx_ver13 = org.bytedeco.onnx.ArgMax_Onnx_ver13.class;
    // ---- ArgMin (ai.onnx) ----
    public static final Class<?> ArgMin_Onnx_ver1 = org.bytedeco.onnx.ArgMin_Onnx_ver1.class;
    public static final Class<?> ArgMin_Onnx_ver11 = org.bytedeco.onnx.ArgMin_Onnx_ver11.class;
    public static final Class<?> ArgMin_Onnx_ver12 = org.bytedeco.onnx.ArgMin_Onnx_ver12.class;
    public static final Class<?> ArgMin_Onnx_ver13 = org.bytedeco.onnx.ArgMin_Onnx_ver13.class;
    // ---- ArrayFeatureExtractor (ai.onnx.ml) ----
    public static final Class<?> ArrayFeatureExtractor_OnnxML_ver1 = org.bytedeco.onnx.ArrayFeatureExtractor_OnnxML_ver1.class;
    // ---- Asin (ai.onnx) ----
    public static final Class<?> Asin_Onnx_ver7 = org.bytedeco.onnx.Asin_Onnx_ver7.class;
    public static final Class<?> Asin_Onnx_ver22 = org.bytedeco.onnx.Asin_Onnx_ver22.class;
    // ---- Asinh (ai.onnx) ----
    public static final Class<?> Asinh_Onnx_ver9 = org.bytedeco.onnx.Asinh_Onnx_ver9.class;
    public static final Class<?> Asinh_Onnx_ver22 = org.bytedeco.onnx.Asinh_Onnx_ver22.class;
    // ---- Atan (ai.onnx) ----
    public static final Class<?> Atan_Onnx_ver7 = org.bytedeco.onnx.Atan_Onnx_ver7.class;
    public static final Class<?> Atan_Onnx_ver22 = org.bytedeco.onnx.Atan_Onnx_ver22.class;
    // ---- Atanh (ai.onnx) ----
    public static final Class<?> Atanh_Onnx_ver9 = org.bytedeco.onnx.Atanh_Onnx_ver9.class;
    public static final Class<?> Atanh_Onnx_ver22 = org.bytedeco.onnx.Atanh_Onnx_ver22.class;
    // ---- Attention (ai.onnx) ----
    public static final Class<?> Attention_Onnx_ver23 = org.bytedeco.onnx.Attention_Onnx_ver23.class;
    public static final Class<?> Attention_Onnx_ver24 = org.bytedeco.onnx.Attention_Onnx_ver24.class;
    // ---- AveragePool (ai.onnx) ----
    public static final Class<?> AveragePool_Onnx_ver1 = org.bytedeco.onnx.AveragePool_Onnx_ver1.class;
    public static final Class<?> AveragePool_Onnx_ver7 = org.bytedeco.onnx.AveragePool_Onnx_ver7.class;
    public static final Class<?> AveragePool_Onnx_ver10 = org.bytedeco.onnx.AveragePool_Onnx_ver10.class;
    public static final Class<?> AveragePool_Onnx_ver11 = org.bytedeco.onnx.AveragePool_Onnx_ver11.class;
    public static final Class<?> AveragePool_Onnx_ver19 = org.bytedeco.onnx.AveragePool_Onnx_ver19.class;
    public static final Class<?> AveragePool_Onnx_ver22 = org.bytedeco.onnx.AveragePool_Onnx_ver22.class;
    // ---- BatchNormalization (ai.onnx) ----
    public static final Class<?> BatchNormalization_Onnx_ver1 = org.bytedeco.onnx.BatchNormalization_Onnx_ver1.class;
    public static final Class<?> BatchNormalization_Onnx_ver6 = org.bytedeco.onnx.BatchNormalization_Onnx_ver6.class;
    public static final Class<?> BatchNormalization_Onnx_ver7 = org.bytedeco.onnx.BatchNormalization_Onnx_ver7.class;
    public static final Class<?> BatchNormalization_Onnx_ver9 = org.bytedeco.onnx.BatchNormalization_Onnx_ver9.class;
    public static final Class<?> BatchNormalization_Onnx_ver14 = org.bytedeco.onnx.BatchNormalization_Onnx_ver14.class;
    public static final Class<?> BatchNormalization_Onnx_ver15 = org.bytedeco.onnx.BatchNormalization_Onnx_ver15.class;
    // ---- Bernoulli (ai.onnx) ----
    public static final Class<?> Bernoulli_Onnx_ver15 = org.bytedeco.onnx.Bernoulli_Onnx_ver15.class;
    public static final Class<?> Bernoulli_Onnx_ver22 = org.bytedeco.onnx.Bernoulli_Onnx_ver22.class;
    // ---- Binarizer (ai.onnx.ml) ----
    public static final Class<?> Binarizer_OnnxML_ver1 = org.bytedeco.onnx.Binarizer_OnnxML_ver1.class;
    // ---- BitCast (ai.onnx) ----
    public static final Class<?> BitCast_Onnx_ver26 = org.bytedeco.onnx.BitCast_Onnx_ver26.class;
    // ---- BitShift (ai.onnx) ----
    public static final Class<?> BitShift_Onnx_ver11 = org.bytedeco.onnx.BitShift_Onnx_ver11.class;
    // ---- BitwiseAnd (ai.onnx) ----
    public static final Class<?> BitwiseAnd_Onnx_ver18 = org.bytedeco.onnx.BitwiseAnd_Onnx_ver18.class;
    // ---- BitwiseNot (ai.onnx) ----
    public static final Class<?> BitwiseNot_Onnx_ver18 = org.bytedeco.onnx.BitwiseNot_Onnx_ver18.class;
    // ---- BitwiseOr (ai.onnx) ----
    public static final Class<?> BitwiseOr_Onnx_ver18 = org.bytedeco.onnx.BitwiseOr_Onnx_ver18.class;
    // ---- BitwiseXor (ai.onnx) ----
    public static final Class<?> BitwiseXor_Onnx_ver18 = org.bytedeco.onnx.BitwiseXor_Onnx_ver18.class;
    // ---- BlackmanWindow (ai.onnx) ----
    public static final Class<?> BlackmanWindow_Onnx_ver17 = org.bytedeco.onnx.BlackmanWindow_Onnx_ver17.class;
    // ---- Cast (ai.onnx) ----
    public static final Class<?> Cast_Onnx_ver1 = org.bytedeco.onnx.Cast_Onnx_ver1.class;
    public static final Class<?> Cast_Onnx_ver6 = org.bytedeco.onnx.Cast_Onnx_ver6.class;
    public static final Class<?> Cast_Onnx_ver9 = org.bytedeco.onnx.Cast_Onnx_ver9.class;
    public static final Class<?> Cast_Onnx_ver13 = org.bytedeco.onnx.Cast_Onnx_ver13.class;
    public static final Class<?> Cast_Onnx_ver19 = org.bytedeco.onnx.Cast_Onnx_ver19.class;
    public static final Class<?> Cast_Onnx_ver21 = org.bytedeco.onnx.Cast_Onnx_ver21.class;
    public static final Class<?> Cast_Onnx_ver23 = org.bytedeco.onnx.Cast_Onnx_ver23.class;
    public static final Class<?> Cast_Onnx_ver24 = org.bytedeco.onnx.Cast_Onnx_ver24.class;
    public static final Class<?> Cast_Onnx_ver25 = org.bytedeco.onnx.Cast_Onnx_ver25.class;
    // ---- CastLike (ai.onnx) ----
    public static final Class<?> CastLike_Onnx_ver15 = org.bytedeco.onnx.CastLike_Onnx_ver15.class;
    public static final Class<?> CastLike_Onnx_ver19 = org.bytedeco.onnx.CastLike_Onnx_ver19.class;
    public static final Class<?> CastLike_Onnx_ver21 = org.bytedeco.onnx.CastLike_Onnx_ver21.class;
    public static final Class<?> CastLike_Onnx_ver23 = org.bytedeco.onnx.CastLike_Onnx_ver23.class;
    public static final Class<?> CastLike_Onnx_ver24 = org.bytedeco.onnx.CastLike_Onnx_ver24.class;
    public static final Class<?> CastLike_Onnx_ver25 = org.bytedeco.onnx.CastLike_Onnx_ver25.class;
    // ---- CastMap (ai.onnx.ml) ----
    public static final Class<?> CastMap_OnnxML_ver1 = org.bytedeco.onnx.CastMap_OnnxML_ver1.class;
    // ---- CategoryMapper (ai.onnx.ml) ----
    public static final Class<?> CategoryMapper_OnnxML_ver1 = org.bytedeco.onnx.CategoryMapper_OnnxML_ver1.class;
    // ---- CausalConvWithState (ai.onnx) ----
    public static final Class<?> CausalConvWithState_Onnx_ver27 = org.bytedeco.onnx.CausalConvWithState_Onnx_ver27.class;
    // ---- Ceil (ai.onnx) ----
    public static final Class<?> Ceil_Onnx_ver1 = org.bytedeco.onnx.Ceil_Onnx_ver1.class;
    public static final Class<?> Ceil_Onnx_ver6 = org.bytedeco.onnx.Ceil_Onnx_ver6.class;
    public static final Class<?> Ceil_Onnx_ver13 = org.bytedeco.onnx.Ceil_Onnx_ver13.class;
    // ---- Celu (ai.onnx) ----
    public static final Class<?> Celu_Onnx_ver12 = org.bytedeco.onnx.Celu_Onnx_ver12.class;
    // ---- CenterCropPad (ai.onnx) ----
    public static final Class<?> CenterCropPad_Onnx_ver18 = org.bytedeco.onnx.CenterCropPad_Onnx_ver18.class;
    // ---- Clip (ai.onnx) ----
    public static final Class<?> Clip_Onnx_ver1 = org.bytedeco.onnx.Clip_Onnx_ver1.class;
    public static final Class<?> Clip_Onnx_ver6 = org.bytedeco.onnx.Clip_Onnx_ver6.class;
    public static final Class<?> Clip_Onnx_ver11 = org.bytedeco.onnx.Clip_Onnx_ver11.class;
    public static final Class<?> Clip_Onnx_ver12 = org.bytedeco.onnx.Clip_Onnx_ver12.class;
    public static final Class<?> Clip_Onnx_ver13 = org.bytedeco.onnx.Clip_Onnx_ver13.class;
    // ---- Col2Im (ai.onnx) ----
    public static final Class<?> Col2Im_Onnx_ver18 = org.bytedeco.onnx.Col2Im_Onnx_ver18.class;
    // ---- Compress (ai.onnx) ----
    public static final Class<?> Compress_Onnx_ver9 = org.bytedeco.onnx.Compress_Onnx_ver9.class;
    public static final Class<?> Compress_Onnx_ver11 = org.bytedeco.onnx.Compress_Onnx_ver11.class;
    // ---- Concat (ai.onnx) ----
    public static final Class<?> Concat_Onnx_ver1 = org.bytedeco.onnx.Concat_Onnx_ver1.class;
    public static final Class<?> Concat_Onnx_ver4 = org.bytedeco.onnx.Concat_Onnx_ver4.class;
    public static final Class<?> Concat_Onnx_ver11 = org.bytedeco.onnx.Concat_Onnx_ver11.class;
    public static final Class<?> Concat_Onnx_ver13 = org.bytedeco.onnx.Concat_Onnx_ver13.class;
    // ---- ConcatFromSequence (ai.onnx) ----
    public static final Class<?> ConcatFromSequence_Onnx_ver11 = org.bytedeco.onnx.ConcatFromSequence_Onnx_ver11.class;
    // ---- Constant (ai.onnx) ----
    public static final Class<?> Constant_Onnx_ver1 = org.bytedeco.onnx.Constant_Onnx_ver1.class;
    public static final Class<?> Constant_Onnx_ver9 = org.bytedeco.onnx.Constant_Onnx_ver9.class;
    public static final Class<?> Constant_Onnx_ver11 = org.bytedeco.onnx.Constant_Onnx_ver11.class;
    public static final Class<?> Constant_Onnx_ver12 = org.bytedeco.onnx.Constant_Onnx_ver12.class;
    public static final Class<?> Constant_Onnx_ver13 = org.bytedeco.onnx.Constant_Onnx_ver13.class;
    public static final Class<?> Constant_Onnx_ver19 = org.bytedeco.onnx.Constant_Onnx_ver19.class;
    public static final Class<?> Constant_Onnx_ver21 = org.bytedeco.onnx.Constant_Onnx_ver21.class;
    public static final Class<?> Constant_Onnx_ver23 = org.bytedeco.onnx.Constant_Onnx_ver23.class;
    public static final Class<?> Constant_Onnx_ver24 = org.bytedeco.onnx.Constant_Onnx_ver24.class;
    public static final Class<?> Constant_Onnx_ver25 = org.bytedeco.onnx.Constant_Onnx_ver25.class;
    // ---- ConstantOfShape (ai.onnx) ----
    public static final Class<?> ConstantOfShape_Onnx_ver9 = org.bytedeco.onnx.ConstantOfShape_Onnx_ver9.class;
    public static final Class<?> ConstantOfShape_Onnx_ver20 = org.bytedeco.onnx.ConstantOfShape_Onnx_ver20.class;
    public static final Class<?> ConstantOfShape_Onnx_ver21 = org.bytedeco.onnx.ConstantOfShape_Onnx_ver21.class;
    public static final Class<?> ConstantOfShape_Onnx_ver23 = org.bytedeco.onnx.ConstantOfShape_Onnx_ver23.class;
    public static final Class<?> ConstantOfShape_Onnx_ver24 = org.bytedeco.onnx.ConstantOfShape_Onnx_ver24.class;
    public static final Class<?> ConstantOfShape_Onnx_ver25 = org.bytedeco.onnx.ConstantOfShape_Onnx_ver25.class;
    // ---- Conv (ai.onnx) ----
    public static final Class<?> Conv_Onnx_ver1 = org.bytedeco.onnx.Conv_Onnx_ver1.class;
    public static final Class<?> Conv_Onnx_ver11 = org.bytedeco.onnx.Conv_Onnx_ver11.class;
    public static final Class<?> Conv_Onnx_ver22 = org.bytedeco.onnx.Conv_Onnx_ver22.class;
    // ---- ConvInteger (ai.onnx) ----
    public static final Class<?> ConvInteger_Onnx_ver10 = org.bytedeco.onnx.ConvInteger_Onnx_ver10.class;
    // ---- ConvTranspose (ai.onnx) ----
    public static final Class<?> ConvTranspose_Onnx_ver1 = org.bytedeco.onnx.ConvTranspose_Onnx_ver1.class;
    public static final Class<?> ConvTranspose_Onnx_ver11 = org.bytedeco.onnx.ConvTranspose_Onnx_ver11.class;
    public static final Class<?> ConvTranspose_Onnx_ver22 = org.bytedeco.onnx.ConvTranspose_Onnx_ver22.class;
    // ---- Cos (ai.onnx) ----
    public static final Class<?> Cos_Onnx_ver7 = org.bytedeco.onnx.Cos_Onnx_ver7.class;
    public static final Class<?> Cos_Onnx_ver22 = org.bytedeco.onnx.Cos_Onnx_ver22.class;
    // ---- Cosh (ai.onnx) ----
    public static final Class<?> Cosh_Onnx_ver9 = org.bytedeco.onnx.Cosh_Onnx_ver9.class;
    public static final Class<?> Cosh_Onnx_ver22 = org.bytedeco.onnx.Cosh_Onnx_ver22.class;
    // ---- CumProd (ai.onnx) ----
    public static final Class<?> CumProd_Onnx_ver26 = org.bytedeco.onnx.CumProd_Onnx_ver26.class;
    // ---- CumSum (ai.onnx) ----
    public static final Class<?> CumSum_Onnx_ver11 = org.bytedeco.onnx.CumSum_Onnx_ver11.class;
    public static final Class<?> CumSum_Onnx_ver14 = org.bytedeco.onnx.CumSum_Onnx_ver14.class;
    // ---- DFT (ai.onnx) ----
    public static final Class<?> DFT_Onnx_ver17 = org.bytedeco.onnx.DFT_Onnx_ver17.class;
    public static final Class<?> DFT_Onnx_ver20 = org.bytedeco.onnx.DFT_Onnx_ver20.class;
    // ---- DeformConv (ai.onnx) ----
    public static final Class<?> DeformConv_Onnx_ver19 = org.bytedeco.onnx.DeformConv_Onnx_ver19.class;
    public static final Class<?> DeformConv_Onnx_ver22 = org.bytedeco.onnx.DeformConv_Onnx_ver22.class;
    // ---- DepthToSpace (ai.onnx) ----
    public static final Class<?> DepthToSpace_Onnx_ver1 = org.bytedeco.onnx.DepthToSpace_Onnx_ver1.class;
    public static final Class<?> DepthToSpace_Onnx_ver11 = org.bytedeco.onnx.DepthToSpace_Onnx_ver11.class;
    public static final Class<?> DepthToSpace_Onnx_ver13 = org.bytedeco.onnx.DepthToSpace_Onnx_ver13.class;
    // ---- DequantizeLinear (ai.onnx) ----
    public static final Class<?> DequantizeLinear_Onnx_ver10 = org.bytedeco.onnx.DequantizeLinear_Onnx_ver10.class;
    public static final Class<?> DequantizeLinear_Onnx_ver13 = org.bytedeco.onnx.DequantizeLinear_Onnx_ver13.class;
    public static final Class<?> DequantizeLinear_Onnx_ver19 = org.bytedeco.onnx.DequantizeLinear_Onnx_ver19.class;
    public static final Class<?> DequantizeLinear_Onnx_ver21 = org.bytedeco.onnx.DequantizeLinear_Onnx_ver21.class;
    public static final Class<?> DequantizeLinear_Onnx_ver23 = org.bytedeco.onnx.DequantizeLinear_Onnx_ver23.class;
    public static final Class<?> DequantizeLinear_Onnx_ver24 = org.bytedeco.onnx.DequantizeLinear_Onnx_ver24.class;
    public static final Class<?> DequantizeLinear_Onnx_ver25 = org.bytedeco.onnx.DequantizeLinear_Onnx_ver25.class;
    // ---- Det (ai.onnx) ----
    public static final Class<?> Det_Onnx_ver11 = org.bytedeco.onnx.Det_Onnx_ver11.class;
    public static final Class<?> Det_Onnx_ver22 = org.bytedeco.onnx.Det_Onnx_ver22.class;
    // ---- DictVectorizer (ai.onnx.ml) ----
    public static final Class<?> DictVectorizer_OnnxML_ver1 = org.bytedeco.onnx.DictVectorizer_OnnxML_ver1.class;
    // ---- Div (ai.onnx) ----
    public static final Class<?> Div_Onnx_ver1 = org.bytedeco.onnx.Div_Onnx_ver1.class;
    public static final Class<?> Div_Onnx_ver6 = org.bytedeco.onnx.Div_Onnx_ver6.class;
    public static final Class<?> Div_Onnx_ver7 = org.bytedeco.onnx.Div_Onnx_ver7.class;
    public static final Class<?> Div_Onnx_ver13 = org.bytedeco.onnx.Div_Onnx_ver13.class;
    public static final Class<?> Div_Onnx_ver14 = org.bytedeco.onnx.Div_Onnx_ver14.class;
    // ---- Dropout (ai.onnx) ----
    public static final Class<?> Dropout_Onnx_ver1 = org.bytedeco.onnx.Dropout_Onnx_ver1.class;
    public static final Class<?> Dropout_Onnx_ver6 = org.bytedeco.onnx.Dropout_Onnx_ver6.class;
    public static final Class<?> Dropout_Onnx_ver7 = org.bytedeco.onnx.Dropout_Onnx_ver7.class;
    public static final Class<?> Dropout_Onnx_ver10 = org.bytedeco.onnx.Dropout_Onnx_ver10.class;
    public static final Class<?> Dropout_Onnx_ver12 = org.bytedeco.onnx.Dropout_Onnx_ver12.class;
    public static final Class<?> Dropout_Onnx_ver13 = org.bytedeco.onnx.Dropout_Onnx_ver13.class;
    public static final Class<?> Dropout_Onnx_ver22 = org.bytedeco.onnx.Dropout_Onnx_ver22.class;
    // ---- DynamicQuantizeLinear (ai.onnx) ----
    public static final Class<?> DynamicQuantizeLinear_Onnx_ver11 = org.bytedeco.onnx.DynamicQuantizeLinear_Onnx_ver11.class;
    // ---- Einsum (ai.onnx) ----
    public static final Class<?> Einsum_Onnx_ver12 = org.bytedeco.onnx.Einsum_Onnx_ver12.class;
    // ---- Elu (ai.onnx) ----
    public static final Class<?> Elu_Onnx_ver1 = org.bytedeco.onnx.Elu_Onnx_ver1.class;
    public static final Class<?> Elu_Onnx_ver6 = org.bytedeco.onnx.Elu_Onnx_ver6.class;
    public static final Class<?> Elu_Onnx_ver22 = org.bytedeco.onnx.Elu_Onnx_ver22.class;
    // ---- Equal (ai.onnx) ----
    public static final Class<?> Equal_Onnx_ver1 = org.bytedeco.onnx.Equal_Onnx_ver1.class;
    public static final Class<?> Equal_Onnx_ver7 = org.bytedeco.onnx.Equal_Onnx_ver7.class;
    public static final Class<?> Equal_Onnx_ver11 = org.bytedeco.onnx.Equal_Onnx_ver11.class;
    public static final Class<?> Equal_Onnx_ver13 = org.bytedeco.onnx.Equal_Onnx_ver13.class;
    public static final Class<?> Equal_Onnx_ver19 = org.bytedeco.onnx.Equal_Onnx_ver19.class;
    // ---- Erf (ai.onnx) ----
    public static final Class<?> Erf_Onnx_ver9 = org.bytedeco.onnx.Erf_Onnx_ver9.class;
    public static final Class<?> Erf_Onnx_ver13 = org.bytedeco.onnx.Erf_Onnx_ver13.class;
    // ---- Exp (ai.onnx) ----
    public static final Class<?> Exp_Onnx_ver1 = org.bytedeco.onnx.Exp_Onnx_ver1.class;
    public static final Class<?> Exp_Onnx_ver6 = org.bytedeco.onnx.Exp_Onnx_ver6.class;
    public static final Class<?> Exp_Onnx_ver13 = org.bytedeco.onnx.Exp_Onnx_ver13.class;
    // ---- Expand (ai.onnx) ----
    public static final Class<?> Expand_Onnx_ver8 = org.bytedeco.onnx.Expand_Onnx_ver8.class;
    public static final Class<?> Expand_Onnx_ver13 = org.bytedeco.onnx.Expand_Onnx_ver13.class;
    // ---- EyeLike (ai.onnx) ----
    public static final Class<?> EyeLike_Onnx_ver9 = org.bytedeco.onnx.EyeLike_Onnx_ver9.class;
    public static final Class<?> EyeLike_Onnx_ver22 = org.bytedeco.onnx.EyeLike_Onnx_ver22.class;
    // ---- FeatureVectorizer (ai.onnx.ml) ----
    public static final Class<?> FeatureVectorizer_OnnxML_ver1 = org.bytedeco.onnx.FeatureVectorizer_OnnxML_ver1.class;
    // ---- Flatten (ai.onnx) ----
    public static final Class<?> Flatten_Onnx_ver1 = org.bytedeco.onnx.Flatten_Onnx_ver1.class;
    public static final Class<?> Flatten_Onnx_ver9 = org.bytedeco.onnx.Flatten_Onnx_ver9.class;
    public static final Class<?> Flatten_Onnx_ver11 = org.bytedeco.onnx.Flatten_Onnx_ver11.class;
    public static final Class<?> Flatten_Onnx_ver13 = org.bytedeco.onnx.Flatten_Onnx_ver13.class;
    public static final Class<?> Flatten_Onnx_ver21 = org.bytedeco.onnx.Flatten_Onnx_ver21.class;
    public static final Class<?> Flatten_Onnx_ver23 = org.bytedeco.onnx.Flatten_Onnx_ver23.class;
    public static final Class<?> Flatten_Onnx_ver24 = org.bytedeco.onnx.Flatten_Onnx_ver24.class;
    public static final Class<?> Flatten_Onnx_ver25 = org.bytedeco.onnx.Flatten_Onnx_ver25.class;
    // ---- Floor (ai.onnx) ----
    public static final Class<?> Floor_Onnx_ver1 = org.bytedeco.onnx.Floor_Onnx_ver1.class;
    public static final Class<?> Floor_Onnx_ver6 = org.bytedeco.onnx.Floor_Onnx_ver6.class;
    public static final Class<?> Floor_Onnx_ver13 = org.bytedeco.onnx.Floor_Onnx_ver13.class;
    // ---- GRU (ai.onnx) ----
    public static final Class<?> GRU_Onnx_ver1 = org.bytedeco.onnx.GRU_Onnx_ver1.class;
    public static final Class<?> GRU_Onnx_ver3 = org.bytedeco.onnx.GRU_Onnx_ver3.class;
    public static final Class<?> GRU_Onnx_ver7 = org.bytedeco.onnx.GRU_Onnx_ver7.class;
    public static final Class<?> GRU_Onnx_ver14 = org.bytedeco.onnx.GRU_Onnx_ver14.class;
    public static final Class<?> GRU_Onnx_ver22 = org.bytedeco.onnx.GRU_Onnx_ver22.class;
    // ---- Gather (ai.onnx) ----
    public static final Class<?> Gather_Onnx_ver1 = org.bytedeco.onnx.Gather_Onnx_ver1.class;
    public static final Class<?> Gather_Onnx_ver11 = org.bytedeco.onnx.Gather_Onnx_ver11.class;
    public static final Class<?> Gather_Onnx_ver13 = org.bytedeco.onnx.Gather_Onnx_ver13.class;
    // ---- GatherElements (ai.onnx) ----
    public static final Class<?> GatherElements_Onnx_ver11 = org.bytedeco.onnx.GatherElements_Onnx_ver11.class;
    public static final Class<?> GatherElements_Onnx_ver13 = org.bytedeco.onnx.GatherElements_Onnx_ver13.class;
    // ---- GatherND (ai.onnx) ----
    public static final Class<?> GatherND_Onnx_ver11 = org.bytedeco.onnx.GatherND_Onnx_ver11.class;
    public static final Class<?> GatherND_Onnx_ver12 = org.bytedeco.onnx.GatherND_Onnx_ver12.class;
    public static final Class<?> GatherND_Onnx_ver13 = org.bytedeco.onnx.GatherND_Onnx_ver13.class;
    // ---- Gelu (ai.onnx) ----
    public static final Class<?> Gelu_Onnx_ver20 = org.bytedeco.onnx.Gelu_Onnx_ver20.class;
    // ---- Gemm (ai.onnx) ----
    public static final Class<?> Gemm_Onnx_ver1 = org.bytedeco.onnx.Gemm_Onnx_ver1.class;
    public static final Class<?> Gemm_Onnx_ver6 = org.bytedeco.onnx.Gemm_Onnx_ver6.class;
    public static final Class<?> Gemm_Onnx_ver7 = org.bytedeco.onnx.Gemm_Onnx_ver7.class;
    public static final Class<?> Gemm_Onnx_ver9 = org.bytedeco.onnx.Gemm_Onnx_ver9.class;
    public static final Class<?> Gemm_Onnx_ver11 = org.bytedeco.onnx.Gemm_Onnx_ver11.class;
    public static final Class<?> Gemm_Onnx_ver13 = org.bytedeco.onnx.Gemm_Onnx_ver13.class;
    // ---- GlobalAveragePool (ai.onnx) ----
    public static final Class<?> GlobalAveragePool_Onnx_ver1 = org.bytedeco.onnx.GlobalAveragePool_Onnx_ver1.class;
    public static final Class<?> GlobalAveragePool_Onnx_ver22 = org.bytedeco.onnx.GlobalAveragePool_Onnx_ver22.class;
    // ---- GlobalLpPool (ai.onnx) ----
    public static final Class<?> GlobalLpPool_Onnx_ver1 = org.bytedeco.onnx.GlobalLpPool_Onnx_ver1.class;
    public static final Class<?> GlobalLpPool_Onnx_ver2 = org.bytedeco.onnx.GlobalLpPool_Onnx_ver2.class;
    public static final Class<?> GlobalLpPool_Onnx_ver22 = org.bytedeco.onnx.GlobalLpPool_Onnx_ver22.class;
    // ---- GlobalMaxPool (ai.onnx) ----
    public static final Class<?> GlobalMaxPool_Onnx_ver1 = org.bytedeco.onnx.GlobalMaxPool_Onnx_ver1.class;
    public static final Class<?> GlobalMaxPool_Onnx_ver22 = org.bytedeco.onnx.GlobalMaxPool_Onnx_ver22.class;
    // ---- Greater (ai.onnx) ----
    public static final Class<?> Greater_Onnx_ver1 = org.bytedeco.onnx.Greater_Onnx_ver1.class;
    public static final Class<?> Greater_Onnx_ver7 = org.bytedeco.onnx.Greater_Onnx_ver7.class;
    public static final Class<?> Greater_Onnx_ver9 = org.bytedeco.onnx.Greater_Onnx_ver9.class;
    public static final Class<?> Greater_Onnx_ver13 = org.bytedeco.onnx.Greater_Onnx_ver13.class;
    // ---- GreaterOrEqual (ai.onnx) ----
    public static final Class<?> GreaterOrEqual_Onnx_ver12 = org.bytedeco.onnx.GreaterOrEqual_Onnx_ver12.class;
    public static final Class<?> GreaterOrEqual_Onnx_ver16 = org.bytedeco.onnx.GreaterOrEqual_Onnx_ver16.class;
    // ---- GridSample (ai.onnx) ----
    public static final Class<?> GridSample_Onnx_ver16 = org.bytedeco.onnx.GridSample_Onnx_ver16.class;
    public static final Class<?> GridSample_Onnx_ver20 = org.bytedeco.onnx.GridSample_Onnx_ver20.class;
    public static final Class<?> GridSample_Onnx_ver22 = org.bytedeco.onnx.GridSample_Onnx_ver22.class;
    // ---- GroupNormalization (ai.onnx) ----
    public static final Class<?> GroupNormalization_Onnx_ver18 = org.bytedeco.onnx.GroupNormalization_Onnx_ver18.class;
    public static final Class<?> GroupNormalization_Onnx_ver21 = org.bytedeco.onnx.GroupNormalization_Onnx_ver21.class;
    // ---- HammingWindow (ai.onnx) ----
    public static final Class<?> HammingWindow_Onnx_ver17 = org.bytedeco.onnx.HammingWindow_Onnx_ver17.class;
    // ---- HannWindow (ai.onnx) ----
    public static final Class<?> HannWindow_Onnx_ver17 = org.bytedeco.onnx.HannWindow_Onnx_ver17.class;
    // ---- HardSigmoid (ai.onnx) ----
    public static final Class<?> HardSigmoid_Onnx_ver1 = org.bytedeco.onnx.HardSigmoid_Onnx_ver1.class;
    public static final Class<?> HardSigmoid_Onnx_ver6 = org.bytedeco.onnx.HardSigmoid_Onnx_ver6.class;
    public static final Class<?> HardSigmoid_Onnx_ver22 = org.bytedeco.onnx.HardSigmoid_Onnx_ver22.class;
    // ---- HardSwish (ai.onnx) ----
    public static final Class<?> HardSwish_Onnx_ver14 = org.bytedeco.onnx.HardSwish_Onnx_ver14.class;
    public static final Class<?> HardSwish_Onnx_ver22 = org.bytedeco.onnx.HardSwish_Onnx_ver22.class;
    // ---- Hardmax (ai.onnx) ----
    public static final Class<?> Hardmax_Onnx_ver1 = org.bytedeco.onnx.Hardmax_Onnx_ver1.class;
    public static final Class<?> Hardmax_Onnx_ver11 = org.bytedeco.onnx.Hardmax_Onnx_ver11.class;
    public static final Class<?> Hardmax_Onnx_ver13 = org.bytedeco.onnx.Hardmax_Onnx_ver13.class;
    // ---- Identity (ai.onnx) ----
    public static final Class<?> Identity_Onnx_ver1 = org.bytedeco.onnx.Identity_Onnx_ver1.class;
    public static final Class<?> Identity_Onnx_ver13 = org.bytedeco.onnx.Identity_Onnx_ver13.class;
    public static final Class<?> Identity_Onnx_ver14 = org.bytedeco.onnx.Identity_Onnx_ver14.class;
    public static final Class<?> Identity_Onnx_ver16 = org.bytedeco.onnx.Identity_Onnx_ver16.class;
    public static final Class<?> Identity_Onnx_ver19 = org.bytedeco.onnx.Identity_Onnx_ver19.class;
    public static final Class<?> Identity_Onnx_ver21 = org.bytedeco.onnx.Identity_Onnx_ver21.class;
    public static final Class<?> Identity_Onnx_ver23 = org.bytedeco.onnx.Identity_Onnx_ver23.class;
    public static final Class<?> Identity_Onnx_ver24 = org.bytedeco.onnx.Identity_Onnx_ver24.class;
    public static final Class<?> Identity_Onnx_ver25 = org.bytedeco.onnx.Identity_Onnx_ver25.class;
    // ---- If (ai.onnx) ----
    public static final Class<?> If_Onnx_ver1 = org.bytedeco.onnx.If_Onnx_ver1.class;
    public static final Class<?> If_Onnx_ver11 = org.bytedeco.onnx.If_Onnx_ver11.class;
    public static final Class<?> If_Onnx_ver13 = org.bytedeco.onnx.If_Onnx_ver13.class;
    public static final Class<?> If_Onnx_ver16 = org.bytedeco.onnx.If_Onnx_ver16.class;
    public static final Class<?> If_Onnx_ver19 = org.bytedeco.onnx.If_Onnx_ver19.class;
    public static final Class<?> If_Onnx_ver21 = org.bytedeco.onnx.If_Onnx_ver21.class;
    public static final Class<?> If_Onnx_ver23 = org.bytedeco.onnx.If_Onnx_ver23.class;
    public static final Class<?> If_Onnx_ver24 = org.bytedeco.onnx.If_Onnx_ver24.class;
    public static final Class<?> If_Onnx_ver25 = org.bytedeco.onnx.If_Onnx_ver25.class;
    // ---- ImageDecoder (ai.onnx) ----
    public static final Class<?> ImageDecoder_Onnx_ver20 = org.bytedeco.onnx.ImageDecoder_Onnx_ver20.class;
    // ---- Imputer (ai.onnx.ml) ----
    public static final Class<?> Imputer_OnnxML_ver1 = org.bytedeco.onnx.Imputer_OnnxML_ver1.class;
    // ---- InstanceNormalization (ai.onnx) ----
    public static final Class<?> InstanceNormalization_Onnx_ver1 = org.bytedeco.onnx.InstanceNormalization_Onnx_ver1.class;
    public static final Class<?> InstanceNormalization_Onnx_ver6 = org.bytedeco.onnx.InstanceNormalization_Onnx_ver6.class;
    public static final Class<?> InstanceNormalization_Onnx_ver22 = org.bytedeco.onnx.InstanceNormalization_Onnx_ver22.class;
    // ---- IsInf (ai.onnx) ----
    public static final Class<?> IsInf_Onnx_ver10 = org.bytedeco.onnx.IsInf_Onnx_ver10.class;
    public static final Class<?> IsInf_Onnx_ver20 = org.bytedeco.onnx.IsInf_Onnx_ver20.class;
    // ---- IsNaN (ai.onnx) ----
    public static final Class<?> IsNaN_Onnx_ver9 = org.bytedeco.onnx.IsNaN_Onnx_ver9.class;
    public static final Class<?> IsNaN_Onnx_ver13 = org.bytedeco.onnx.IsNaN_Onnx_ver13.class;
    public static final Class<?> IsNaN_Onnx_ver20 = org.bytedeco.onnx.IsNaN_Onnx_ver20.class;
    // ---- LRN (ai.onnx) ----
    public static final Class<?> LRN_Onnx_ver1 = org.bytedeco.onnx.LRN_Onnx_ver1.class;
    public static final Class<?> LRN_Onnx_ver13 = org.bytedeco.onnx.LRN_Onnx_ver13.class;
    // ---- LSTM (ai.onnx) ----
    public static final Class<?> LSTM_Onnx_ver1 = org.bytedeco.onnx.LSTM_Onnx_ver1.class;
    public static final Class<?> LSTM_Onnx_ver7 = org.bytedeco.onnx.LSTM_Onnx_ver7.class;
    public static final Class<?> LSTM_Onnx_ver14 = org.bytedeco.onnx.LSTM_Onnx_ver14.class;
    public static final Class<?> LSTM_Onnx_ver22 = org.bytedeco.onnx.LSTM_Onnx_ver22.class;
    // ---- LabelEncoder (ai.onnx.ml) ----
    public static final Class<?> LabelEncoder_OnnxML_ver1 = org.bytedeco.onnx.LabelEncoder_OnnxML_ver1.class;
    public static final Class<?> LabelEncoder_OnnxML_ver2 = org.bytedeco.onnx.LabelEncoder_OnnxML_ver2.class;
    public static final Class<?> LabelEncoder_OnnxML_ver4 = org.bytedeco.onnx.LabelEncoder_OnnxML_ver4.class;
    // ---- LayerNormalization (ai.onnx) ----
    public static final Class<?> LayerNormalization_Onnx_ver17 = org.bytedeco.onnx.LayerNormalization_Onnx_ver17.class;
    // ---- LeakyRelu (ai.onnx) ----
    public static final Class<?> LeakyRelu_Onnx_ver1 = org.bytedeco.onnx.LeakyRelu_Onnx_ver1.class;
    public static final Class<?> LeakyRelu_Onnx_ver6 = org.bytedeco.onnx.LeakyRelu_Onnx_ver6.class;
    public static final Class<?> LeakyRelu_Onnx_ver16 = org.bytedeco.onnx.LeakyRelu_Onnx_ver16.class;
    // ---- Less (ai.onnx) ----
    public static final Class<?> Less_Onnx_ver1 = org.bytedeco.onnx.Less_Onnx_ver1.class;
    public static final Class<?> Less_Onnx_ver7 = org.bytedeco.onnx.Less_Onnx_ver7.class;
    public static final Class<?> Less_Onnx_ver9 = org.bytedeco.onnx.Less_Onnx_ver9.class;
    public static final Class<?> Less_Onnx_ver13 = org.bytedeco.onnx.Less_Onnx_ver13.class;
    // ---- LessOrEqual (ai.onnx) ----
    public static final Class<?> LessOrEqual_Onnx_ver12 = org.bytedeco.onnx.LessOrEqual_Onnx_ver12.class;
    public static final Class<?> LessOrEqual_Onnx_ver16 = org.bytedeco.onnx.LessOrEqual_Onnx_ver16.class;
    // ---- LinearAttention (ai.onnx) ----
    public static final Class<?> LinearAttention_Onnx_ver27 = org.bytedeco.onnx.LinearAttention_Onnx_ver27.class;
    // ---- LinearClassifier (ai.onnx.ml) ----
    public static final Class<?> LinearClassifier_OnnxML_ver1 = org.bytedeco.onnx.LinearClassifier_OnnxML_ver1.class;
    // ---- LinearRegressor (ai.onnx.ml) ----
    public static final Class<?> LinearRegressor_OnnxML_ver1 = org.bytedeco.onnx.LinearRegressor_OnnxML_ver1.class;
    // ---- Log (ai.onnx) ----
    public static final Class<?> Log_Onnx_ver1 = org.bytedeco.onnx.Log_Onnx_ver1.class;
    public static final Class<?> Log_Onnx_ver6 = org.bytedeco.onnx.Log_Onnx_ver6.class;
    public static final Class<?> Log_Onnx_ver13 = org.bytedeco.onnx.Log_Onnx_ver13.class;
    // ---- LogSoftmax (ai.onnx) ----
    public static final Class<?> LogSoftmax_Onnx_ver1 = org.bytedeco.onnx.LogSoftmax_Onnx_ver1.class;
    public static final Class<?> LogSoftmax_Onnx_ver11 = org.bytedeco.onnx.LogSoftmax_Onnx_ver11.class;
    public static final Class<?> LogSoftmax_Onnx_ver13 = org.bytedeco.onnx.LogSoftmax_Onnx_ver13.class;
    // ---- Loop (ai.onnx) ----
    public static final Class<?> Loop_Onnx_ver1 = org.bytedeco.onnx.Loop_Onnx_ver1.class;
    public static final Class<?> Loop_Onnx_ver11 = org.bytedeco.onnx.Loop_Onnx_ver11.class;
    public static final Class<?> Loop_Onnx_ver13 = org.bytedeco.onnx.Loop_Onnx_ver13.class;
    public static final Class<?> Loop_Onnx_ver16 = org.bytedeco.onnx.Loop_Onnx_ver16.class;
    public static final Class<?> Loop_Onnx_ver19 = org.bytedeco.onnx.Loop_Onnx_ver19.class;
    public static final Class<?> Loop_Onnx_ver21 = org.bytedeco.onnx.Loop_Onnx_ver21.class;
    public static final Class<?> Loop_Onnx_ver23 = org.bytedeco.onnx.Loop_Onnx_ver23.class;
    public static final Class<?> Loop_Onnx_ver24 = org.bytedeco.onnx.Loop_Onnx_ver24.class;
    public static final Class<?> Loop_Onnx_ver25 = org.bytedeco.onnx.Loop_Onnx_ver25.class;
    // ---- LpNormalization (ai.onnx) ----
    public static final Class<?> LpNormalization_Onnx_ver1 = org.bytedeco.onnx.LpNormalization_Onnx_ver1.class;
    public static final Class<?> LpNormalization_Onnx_ver22 = org.bytedeco.onnx.LpNormalization_Onnx_ver22.class;
    // ---- LpPool (ai.onnx) ----
    public static final Class<?> LpPool_Onnx_ver1 = org.bytedeco.onnx.LpPool_Onnx_ver1.class;
    public static final Class<?> LpPool_Onnx_ver2 = org.bytedeco.onnx.LpPool_Onnx_ver2.class;
    public static final Class<?> LpPool_Onnx_ver11 = org.bytedeco.onnx.LpPool_Onnx_ver11.class;
    public static final Class<?> LpPool_Onnx_ver18 = org.bytedeco.onnx.LpPool_Onnx_ver18.class;
    public static final Class<?> LpPool_Onnx_ver22 = org.bytedeco.onnx.LpPool_Onnx_ver22.class;
    // ---- MatMul (ai.onnx) ----
    public static final Class<?> MatMul_Onnx_ver1 = org.bytedeco.onnx.MatMul_Onnx_ver1.class;
    public static final Class<?> MatMul_Onnx_ver9 = org.bytedeco.onnx.MatMul_Onnx_ver9.class;
    public static final Class<?> MatMul_Onnx_ver13 = org.bytedeco.onnx.MatMul_Onnx_ver13.class;
    // ---- MatMulInteger (ai.onnx) ----
    public static final Class<?> MatMulInteger_Onnx_ver10 = org.bytedeco.onnx.MatMulInteger_Onnx_ver10.class;
    // ---- Max (ai.onnx) ----
    public static final Class<?> Max_Onnx_ver1 = org.bytedeco.onnx.Max_Onnx_ver1.class;
    public static final Class<?> Max_Onnx_ver6 = org.bytedeco.onnx.Max_Onnx_ver6.class;
    public static final Class<?> Max_Onnx_ver8 = org.bytedeco.onnx.Max_Onnx_ver8.class;
    public static final Class<?> Max_Onnx_ver12 = org.bytedeco.onnx.Max_Onnx_ver12.class;
    public static final Class<?> Max_Onnx_ver13 = org.bytedeco.onnx.Max_Onnx_ver13.class;
    // ---- MaxPool (ai.onnx) ----
    public static final Class<?> MaxPool_Onnx_ver1 = org.bytedeco.onnx.MaxPool_Onnx_ver1.class;
    public static final Class<?> MaxPool_Onnx_ver8 = org.bytedeco.onnx.MaxPool_Onnx_ver8.class;
    public static final Class<?> MaxPool_Onnx_ver10 = org.bytedeco.onnx.MaxPool_Onnx_ver10.class;
    public static final Class<?> MaxPool_Onnx_ver11 = org.bytedeco.onnx.MaxPool_Onnx_ver11.class;
    public static final Class<?> MaxPool_Onnx_ver12 = org.bytedeco.onnx.MaxPool_Onnx_ver12.class;
    public static final Class<?> MaxPool_Onnx_ver22 = org.bytedeco.onnx.MaxPool_Onnx_ver22.class;
    // ---- MaxRoiPool (ai.onnx) ----
    public static final Class<?> MaxRoiPool_Onnx_ver1 = org.bytedeco.onnx.MaxRoiPool_Onnx_ver1.class;
    public static final Class<?> MaxRoiPool_Onnx_ver22 = org.bytedeco.onnx.MaxRoiPool_Onnx_ver22.class;
    // ---- MaxUnpool (ai.onnx) ----
    public static final Class<?> MaxUnpool_Onnx_ver9 = org.bytedeco.onnx.MaxUnpool_Onnx_ver9.class;
    public static final Class<?> MaxUnpool_Onnx_ver11 = org.bytedeco.onnx.MaxUnpool_Onnx_ver11.class;
    public static final Class<?> MaxUnpool_Onnx_ver22 = org.bytedeco.onnx.MaxUnpool_Onnx_ver22.class;
    // ---- Mean (ai.onnx) ----
    public static final Class<?> Mean_Onnx_ver1 = org.bytedeco.onnx.Mean_Onnx_ver1.class;
    public static final Class<?> Mean_Onnx_ver6 = org.bytedeco.onnx.Mean_Onnx_ver6.class;
    public static final Class<?> Mean_Onnx_ver8 = org.bytedeco.onnx.Mean_Onnx_ver8.class;
    public static final Class<?> Mean_Onnx_ver13 = org.bytedeco.onnx.Mean_Onnx_ver13.class;
    // ---- MeanVarianceNormalization (ai.onnx) ----
    public static final Class<?> MeanVarianceNormalization_Onnx_ver9 = org.bytedeco.onnx.MeanVarianceNormalization_Onnx_ver9.class;
    public static final Class<?> MeanVarianceNormalization_Onnx_ver13 = org.bytedeco.onnx.MeanVarianceNormalization_Onnx_ver13.class;
    // ---- MelWeightMatrix (ai.onnx) ----
    public static final Class<?> MelWeightMatrix_Onnx_ver17 = org.bytedeco.onnx.MelWeightMatrix_Onnx_ver17.class;
    // ---- Min (ai.onnx) ----
    public static final Class<?> Min_Onnx_ver1 = org.bytedeco.onnx.Min_Onnx_ver1.class;
    public static final Class<?> Min_Onnx_ver6 = org.bytedeco.onnx.Min_Onnx_ver6.class;
    public static final Class<?> Min_Onnx_ver8 = org.bytedeco.onnx.Min_Onnx_ver8.class;
    public static final Class<?> Min_Onnx_ver12 = org.bytedeco.onnx.Min_Onnx_ver12.class;
    public static final Class<?> Min_Onnx_ver13 = org.bytedeco.onnx.Min_Onnx_ver13.class;
    // ---- Mish (ai.onnx) ----
    public static final Class<?> Mish_Onnx_ver18 = org.bytedeco.onnx.Mish_Onnx_ver18.class;
    public static final Class<?> Mish_Onnx_ver22 = org.bytedeco.onnx.Mish_Onnx_ver22.class;
    // ---- Mod (ai.onnx) ----
    public static final Class<?> Mod_Onnx_ver10 = org.bytedeco.onnx.Mod_Onnx_ver10.class;
    public static final Class<?> Mod_Onnx_ver13 = org.bytedeco.onnx.Mod_Onnx_ver13.class;
    // ---- Mul (ai.onnx) ----
    public static final Class<?> Mul_Onnx_ver1 = org.bytedeco.onnx.Mul_Onnx_ver1.class;
    public static final Class<?> Mul_Onnx_ver6 = org.bytedeco.onnx.Mul_Onnx_ver6.class;
    public static final Class<?> Mul_Onnx_ver7 = org.bytedeco.onnx.Mul_Onnx_ver7.class;
    public static final Class<?> Mul_Onnx_ver13 = org.bytedeco.onnx.Mul_Onnx_ver13.class;
    public static final Class<?> Mul_Onnx_ver14 = org.bytedeco.onnx.Mul_Onnx_ver14.class;
    // ---- Multinomial (ai.onnx) ----
    public static final Class<?> Multinomial_Onnx_ver7 = org.bytedeco.onnx.Multinomial_Onnx_ver7.class;
    public static final Class<?> Multinomial_Onnx_ver22 = org.bytedeco.onnx.Multinomial_Onnx_ver22.class;
    // ---- Neg (ai.onnx) ----
    public static final Class<?> Neg_Onnx_ver1 = org.bytedeco.onnx.Neg_Onnx_ver1.class;
    public static final Class<?> Neg_Onnx_ver6 = org.bytedeco.onnx.Neg_Onnx_ver6.class;
    public static final Class<?> Neg_Onnx_ver13 = org.bytedeco.onnx.Neg_Onnx_ver13.class;
    // ---- NegativeLogLikelihoodLoss (ai.onnx) ----
    public static final Class<?> NegativeLogLikelihoodLoss_Onnx_ver12 = org.bytedeco.onnx.NegativeLogLikelihoodLoss_Onnx_ver12.class;
    public static final Class<?> NegativeLogLikelihoodLoss_Onnx_ver13 = org.bytedeco.onnx.NegativeLogLikelihoodLoss_Onnx_ver13.class;
    public static final Class<?> NegativeLogLikelihoodLoss_Onnx_ver22 = org.bytedeco.onnx.NegativeLogLikelihoodLoss_Onnx_ver22.class;
    // ---- NonMaxSuppression (ai.onnx) ----
    public static final Class<?> NonMaxSuppression_Onnx_ver10 = org.bytedeco.onnx.NonMaxSuppression_Onnx_ver10.class;
    public static final Class<?> NonMaxSuppression_Onnx_ver11 = org.bytedeco.onnx.NonMaxSuppression_Onnx_ver11.class;
    // ---- NonZero (ai.onnx) ----
    public static final Class<?> NonZero_Onnx_ver9 = org.bytedeco.onnx.NonZero_Onnx_ver9.class;
    public static final Class<?> NonZero_Onnx_ver13 = org.bytedeco.onnx.NonZero_Onnx_ver13.class;
    // ---- Normalizer (ai.onnx.ml) ----
    public static final Class<?> Normalizer_OnnxML_ver1 = org.bytedeco.onnx.Normalizer_OnnxML_ver1.class;
    // ---- Not (ai.onnx) ----
    public static final Class<?> Not_Onnx_ver1 = org.bytedeco.onnx.Not_Onnx_ver1.class;
    // ---- OneHot (ai.onnx) ----
    public static final Class<?> OneHot_Onnx_ver9 = org.bytedeco.onnx.OneHot_Onnx_ver9.class;
    public static final Class<?> OneHot_Onnx_ver11 = org.bytedeco.onnx.OneHot_Onnx_ver11.class;
    // ---- OneHotEncoder (ai.onnx.ml) ----
    public static final Class<?> OneHotEncoder_OnnxML_ver1 = org.bytedeco.onnx.OneHotEncoder_OnnxML_ver1.class;
    // ---- Optional (ai.onnx) ----
    public static final Class<?> Optional_Onnx_ver15 = org.bytedeco.onnx.Optional_Onnx_ver15.class;
    // ---- OptionalGetElement (ai.onnx) ----
    public static final Class<?> OptionalGetElement_Onnx_ver15 = org.bytedeco.onnx.OptionalGetElement_Onnx_ver15.class;
    public static final Class<?> OptionalGetElement_Onnx_ver18 = org.bytedeco.onnx.OptionalGetElement_Onnx_ver18.class;
    // ---- OptionalHasElement (ai.onnx) ----
    public static final Class<?> OptionalHasElement_Onnx_ver15 = org.bytedeco.onnx.OptionalHasElement_Onnx_ver15.class;
    public static final Class<?> OptionalHasElement_Onnx_ver18 = org.bytedeco.onnx.OptionalHasElement_Onnx_ver18.class;
    // ---- Or (ai.onnx) ----
    public static final Class<?> Or_Onnx_ver1 = org.bytedeco.onnx.Or_Onnx_ver1.class;
    public static final Class<?> Or_Onnx_ver7 = org.bytedeco.onnx.Or_Onnx_ver7.class;
    // ---- PRelu (ai.onnx) ----
    public static final Class<?> PRelu_Onnx_ver1 = org.bytedeco.onnx.PRelu_Onnx_ver1.class;
    public static final Class<?> PRelu_Onnx_ver6 = org.bytedeco.onnx.PRelu_Onnx_ver6.class;
    public static final Class<?> PRelu_Onnx_ver7 = org.bytedeco.onnx.PRelu_Onnx_ver7.class;
    public static final Class<?> PRelu_Onnx_ver9 = org.bytedeco.onnx.PRelu_Onnx_ver9.class;
    public static final Class<?> PRelu_Onnx_ver16 = org.bytedeco.onnx.PRelu_Onnx_ver16.class;
    // ---- Pad (ai.onnx) ----
    public static final Class<?> Pad_Onnx_ver1 = org.bytedeco.onnx.Pad_Onnx_ver1.class;
    public static final Class<?> Pad_Onnx_ver2 = org.bytedeco.onnx.Pad_Onnx_ver2.class;
    public static final Class<?> Pad_Onnx_ver11 = org.bytedeco.onnx.Pad_Onnx_ver11.class;
    public static final Class<?> Pad_Onnx_ver13 = org.bytedeco.onnx.Pad_Onnx_ver13.class;
    public static final Class<?> Pad_Onnx_ver18 = org.bytedeco.onnx.Pad_Onnx_ver18.class;
    public static final Class<?> Pad_Onnx_ver19 = org.bytedeco.onnx.Pad_Onnx_ver19.class;
    public static final Class<?> Pad_Onnx_ver21 = org.bytedeco.onnx.Pad_Onnx_ver21.class;
    public static final Class<?> Pad_Onnx_ver23 = org.bytedeco.onnx.Pad_Onnx_ver23.class;
    public static final Class<?> Pad_Onnx_ver24 = org.bytedeco.onnx.Pad_Onnx_ver24.class;
    public static final Class<?> Pad_Onnx_ver25 = org.bytedeco.onnx.Pad_Onnx_ver25.class;
    // ---- Pow (ai.onnx) ----
    public static final Class<?> Pow_Onnx_ver1 = org.bytedeco.onnx.Pow_Onnx_ver1.class;
    public static final Class<?> Pow_Onnx_ver7 = org.bytedeco.onnx.Pow_Onnx_ver7.class;
    public static final Class<?> Pow_Onnx_ver12 = org.bytedeco.onnx.Pow_Onnx_ver12.class;
    public static final Class<?> Pow_Onnx_ver13 = org.bytedeco.onnx.Pow_Onnx_ver13.class;
    public static final Class<?> Pow_Onnx_ver15 = org.bytedeco.onnx.Pow_Onnx_ver15.class;
    // ---- QLinearConv (ai.onnx) ----
    public static final Class<?> QLinearConv_Onnx_ver10 = org.bytedeco.onnx.QLinearConv_Onnx_ver10.class;
    // ---- QLinearMatMul (ai.onnx) ----
    public static final Class<?> QLinearMatMul_Onnx_ver10 = org.bytedeco.onnx.QLinearMatMul_Onnx_ver10.class;
    public static final Class<?> QLinearMatMul_Onnx_ver21 = org.bytedeco.onnx.QLinearMatMul_Onnx_ver21.class;
    // ---- QuantizeLinear (ai.onnx) ----
    public static final Class<?> QuantizeLinear_Onnx_ver10 = org.bytedeco.onnx.QuantizeLinear_Onnx_ver10.class;
    public static final Class<?> QuantizeLinear_Onnx_ver13 = org.bytedeco.onnx.QuantizeLinear_Onnx_ver13.class;
    public static final Class<?> QuantizeLinear_Onnx_ver19 = org.bytedeco.onnx.QuantizeLinear_Onnx_ver19.class;
    public static final Class<?> QuantizeLinear_Onnx_ver21 = org.bytedeco.onnx.QuantizeLinear_Onnx_ver21.class;
    public static final Class<?> QuantizeLinear_Onnx_ver23 = org.bytedeco.onnx.QuantizeLinear_Onnx_ver23.class;
    public static final Class<?> QuantizeLinear_Onnx_ver24 = org.bytedeco.onnx.QuantizeLinear_Onnx_ver24.class;
    public static final Class<?> QuantizeLinear_Onnx_ver25 = org.bytedeco.onnx.QuantizeLinear_Onnx_ver25.class;
    // ---- RMSNormalization (ai.onnx) ----
    public static final Class<?> RMSNormalization_Onnx_ver23 = org.bytedeco.onnx.RMSNormalization_Onnx_ver23.class;
    // ---- RNN (ai.onnx) ----
    public static final Class<?> RNN_Onnx_ver1 = org.bytedeco.onnx.RNN_Onnx_ver1.class;
    public static final Class<?> RNN_Onnx_ver7 = org.bytedeco.onnx.RNN_Onnx_ver7.class;
    public static final Class<?> RNN_Onnx_ver14 = org.bytedeco.onnx.RNN_Onnx_ver14.class;
    public static final Class<?> RNN_Onnx_ver22 = org.bytedeco.onnx.RNN_Onnx_ver22.class;
    // ---- RandomNormal (ai.onnx) ----
    public static final Class<?> RandomNormal_Onnx_ver1 = org.bytedeco.onnx.RandomNormal_Onnx_ver1.class;
    public static final Class<?> RandomNormal_Onnx_ver22 = org.bytedeco.onnx.RandomNormal_Onnx_ver22.class;
    // ---- RandomNormalLike (ai.onnx) ----
    public static final Class<?> RandomNormalLike_Onnx_ver1 = org.bytedeco.onnx.RandomNormalLike_Onnx_ver1.class;
    public static final Class<?> RandomNormalLike_Onnx_ver22 = org.bytedeco.onnx.RandomNormalLike_Onnx_ver22.class;
    // ---- RandomUniform (ai.onnx) ----
    public static final Class<?> RandomUniform_Onnx_ver1 = org.bytedeco.onnx.RandomUniform_Onnx_ver1.class;
    public static final Class<?> RandomUniform_Onnx_ver22 = org.bytedeco.onnx.RandomUniform_Onnx_ver22.class;
    // ---- RandomUniformLike (ai.onnx) ----
    public static final Class<?> RandomUniformLike_Onnx_ver1 = org.bytedeco.onnx.RandomUniformLike_Onnx_ver1.class;
    public static final Class<?> RandomUniformLike_Onnx_ver22 = org.bytedeco.onnx.RandomUniformLike_Onnx_ver22.class;
    // ---- Range (ai.onnx) ----
    public static final Class<?> Range_Onnx_ver11 = org.bytedeco.onnx.Range_Onnx_ver11.class;
    public static final Class<?> Range_Onnx_ver27 = org.bytedeco.onnx.Range_Onnx_ver27.class;
    // ---- Reciprocal (ai.onnx) ----
    public static final Class<?> Reciprocal_Onnx_ver1 = org.bytedeco.onnx.Reciprocal_Onnx_ver1.class;
    public static final Class<?> Reciprocal_Onnx_ver6 = org.bytedeco.onnx.Reciprocal_Onnx_ver6.class;
    public static final Class<?> Reciprocal_Onnx_ver13 = org.bytedeco.onnx.Reciprocal_Onnx_ver13.class;
    // ---- ReduceL1 (ai.onnx) ----
    public static final Class<?> ReduceL1_Onnx_ver1 = org.bytedeco.onnx.ReduceL1_Onnx_ver1.class;
    public static final Class<?> ReduceL1_Onnx_ver11 = org.bytedeco.onnx.ReduceL1_Onnx_ver11.class;
    public static final Class<?> ReduceL1_Onnx_ver13 = org.bytedeco.onnx.ReduceL1_Onnx_ver13.class;
    public static final Class<?> ReduceL1_Onnx_ver18 = org.bytedeco.onnx.ReduceL1_Onnx_ver18.class;
    // ---- ReduceL2 (ai.onnx) ----
    public static final Class<?> ReduceL2_Onnx_ver1 = org.bytedeco.onnx.ReduceL2_Onnx_ver1.class;
    public static final Class<?> ReduceL2_Onnx_ver11 = org.bytedeco.onnx.ReduceL2_Onnx_ver11.class;
    public static final Class<?> ReduceL2_Onnx_ver13 = org.bytedeco.onnx.ReduceL2_Onnx_ver13.class;
    public static final Class<?> ReduceL2_Onnx_ver18 = org.bytedeco.onnx.ReduceL2_Onnx_ver18.class;
    // ---- ReduceLogSum (ai.onnx) ----
    public static final Class<?> ReduceLogSum_Onnx_ver1 = org.bytedeco.onnx.ReduceLogSum_Onnx_ver1.class;
    public static final Class<?> ReduceLogSum_Onnx_ver11 = org.bytedeco.onnx.ReduceLogSum_Onnx_ver11.class;
    public static final Class<?> ReduceLogSum_Onnx_ver13 = org.bytedeco.onnx.ReduceLogSum_Onnx_ver13.class;
    public static final Class<?> ReduceLogSum_Onnx_ver18 = org.bytedeco.onnx.ReduceLogSum_Onnx_ver18.class;
    // ---- ReduceLogSumExp (ai.onnx) ----
    public static final Class<?> ReduceLogSumExp_Onnx_ver1 = org.bytedeco.onnx.ReduceLogSumExp_Onnx_ver1.class;
    public static final Class<?> ReduceLogSumExp_Onnx_ver11 = org.bytedeco.onnx.ReduceLogSumExp_Onnx_ver11.class;
    public static final Class<?> ReduceLogSumExp_Onnx_ver13 = org.bytedeco.onnx.ReduceLogSumExp_Onnx_ver13.class;
    public static final Class<?> ReduceLogSumExp_Onnx_ver18 = org.bytedeco.onnx.ReduceLogSumExp_Onnx_ver18.class;
    // ---- ReduceMax (ai.onnx) ----
    public static final Class<?> ReduceMax_Onnx_ver1 = org.bytedeco.onnx.ReduceMax_Onnx_ver1.class;
    public static final Class<?> ReduceMax_Onnx_ver11 = org.bytedeco.onnx.ReduceMax_Onnx_ver11.class;
    public static final Class<?> ReduceMax_Onnx_ver12 = org.bytedeco.onnx.ReduceMax_Onnx_ver12.class;
    public static final Class<?> ReduceMax_Onnx_ver13 = org.bytedeco.onnx.ReduceMax_Onnx_ver13.class;
    public static final Class<?> ReduceMax_Onnx_ver18 = org.bytedeco.onnx.ReduceMax_Onnx_ver18.class;
    public static final Class<?> ReduceMax_Onnx_ver20 = org.bytedeco.onnx.ReduceMax_Onnx_ver20.class;
    // ---- ReduceMean (ai.onnx) ----
    public static final Class<?> ReduceMean_Onnx_ver1 = org.bytedeco.onnx.ReduceMean_Onnx_ver1.class;
    public static final Class<?> ReduceMean_Onnx_ver11 = org.bytedeco.onnx.ReduceMean_Onnx_ver11.class;
    public static final Class<?> ReduceMean_Onnx_ver13 = org.bytedeco.onnx.ReduceMean_Onnx_ver13.class;
    public static final Class<?> ReduceMean_Onnx_ver18 = org.bytedeco.onnx.ReduceMean_Onnx_ver18.class;
    // ---- ReduceMin (ai.onnx) ----
    public static final Class<?> ReduceMin_Onnx_ver1 = org.bytedeco.onnx.ReduceMin_Onnx_ver1.class;
    public static final Class<?> ReduceMin_Onnx_ver11 = org.bytedeco.onnx.ReduceMin_Onnx_ver11.class;
    public static final Class<?> ReduceMin_Onnx_ver12 = org.bytedeco.onnx.ReduceMin_Onnx_ver12.class;
    public static final Class<?> ReduceMin_Onnx_ver13 = org.bytedeco.onnx.ReduceMin_Onnx_ver13.class;
    public static final Class<?> ReduceMin_Onnx_ver18 = org.bytedeco.onnx.ReduceMin_Onnx_ver18.class;
    public static final Class<?> ReduceMin_Onnx_ver20 = org.bytedeco.onnx.ReduceMin_Onnx_ver20.class;
    // ---- ReduceProd (ai.onnx) ----
    public static final Class<?> ReduceProd_Onnx_ver1 = org.bytedeco.onnx.ReduceProd_Onnx_ver1.class;
    public static final Class<?> ReduceProd_Onnx_ver11 = org.bytedeco.onnx.ReduceProd_Onnx_ver11.class;
    public static final Class<?> ReduceProd_Onnx_ver13 = org.bytedeco.onnx.ReduceProd_Onnx_ver13.class;
    public static final Class<?> ReduceProd_Onnx_ver18 = org.bytedeco.onnx.ReduceProd_Onnx_ver18.class;
    // ---- ReduceSum (ai.onnx) ----
    public static final Class<?> ReduceSum_Onnx_ver1 = org.bytedeco.onnx.ReduceSum_Onnx_ver1.class;
    public static final Class<?> ReduceSum_Onnx_ver11 = org.bytedeco.onnx.ReduceSum_Onnx_ver11.class;
    public static final Class<?> ReduceSum_Onnx_ver13 = org.bytedeco.onnx.ReduceSum_Onnx_ver13.class;
    // ---- ReduceSumSquare (ai.onnx) ----
    public static final Class<?> ReduceSumSquare_Onnx_ver1 = org.bytedeco.onnx.ReduceSumSquare_Onnx_ver1.class;
    public static final Class<?> ReduceSumSquare_Onnx_ver11 = org.bytedeco.onnx.ReduceSumSquare_Onnx_ver11.class;
    public static final Class<?> ReduceSumSquare_Onnx_ver13 = org.bytedeco.onnx.ReduceSumSquare_Onnx_ver13.class;
    public static final Class<?> ReduceSumSquare_Onnx_ver18 = org.bytedeco.onnx.ReduceSumSquare_Onnx_ver18.class;
    // ---- RegexFullMatch (ai.onnx) ----
    public static final Class<?> RegexFullMatch_Onnx_ver20 = org.bytedeco.onnx.RegexFullMatch_Onnx_ver20.class;
    // ---- Relu (ai.onnx) ----
    public static final Class<?> Relu_Onnx_ver1 = org.bytedeco.onnx.Relu_Onnx_ver1.class;
    public static final Class<?> Relu_Onnx_ver6 = org.bytedeco.onnx.Relu_Onnx_ver6.class;
    public static final Class<?> Relu_Onnx_ver13 = org.bytedeco.onnx.Relu_Onnx_ver13.class;
    public static final Class<?> Relu_Onnx_ver14 = org.bytedeco.onnx.Relu_Onnx_ver14.class;
    // ---- Reshape (ai.onnx) ----
    public static final Class<?> Reshape_Onnx_ver1 = org.bytedeco.onnx.Reshape_Onnx_ver1.class;
    public static final Class<?> Reshape_Onnx_ver5 = org.bytedeco.onnx.Reshape_Onnx_ver5.class;
    public static final Class<?> Reshape_Onnx_ver13 = org.bytedeco.onnx.Reshape_Onnx_ver13.class;
    public static final Class<?> Reshape_Onnx_ver14 = org.bytedeco.onnx.Reshape_Onnx_ver14.class;
    public static final Class<?> Reshape_Onnx_ver19 = org.bytedeco.onnx.Reshape_Onnx_ver19.class;
    public static final Class<?> Reshape_Onnx_ver21 = org.bytedeco.onnx.Reshape_Onnx_ver21.class;
    public static final Class<?> Reshape_Onnx_ver23 = org.bytedeco.onnx.Reshape_Onnx_ver23.class;
    public static final Class<?> Reshape_Onnx_ver24 = org.bytedeco.onnx.Reshape_Onnx_ver24.class;
    public static final Class<?> Reshape_Onnx_ver25 = org.bytedeco.onnx.Reshape_Onnx_ver25.class;
    // ---- Resize (ai.onnx) ----
    public static final Class<?> Resize_Onnx_ver10 = org.bytedeco.onnx.Resize_Onnx_ver10.class;
    public static final Class<?> Resize_Onnx_ver11 = org.bytedeco.onnx.Resize_Onnx_ver11.class;
    public static final Class<?> Resize_Onnx_ver13 = org.bytedeco.onnx.Resize_Onnx_ver13.class;
    public static final Class<?> Resize_Onnx_ver18 = org.bytedeco.onnx.Resize_Onnx_ver18.class;
    public static final Class<?> Resize_Onnx_ver19 = org.bytedeco.onnx.Resize_Onnx_ver19.class;
    // ---- ReverseSequence (ai.onnx) ----
    public static final Class<?> ReverseSequence_Onnx_ver10 = org.bytedeco.onnx.ReverseSequence_Onnx_ver10.class;
    // ---- RoiAlign (ai.onnx) ----
    public static final Class<?> RoiAlign_Onnx_ver10 = org.bytedeco.onnx.RoiAlign_Onnx_ver10.class;
    public static final Class<?> RoiAlign_Onnx_ver16 = org.bytedeco.onnx.RoiAlign_Onnx_ver16.class;
    public static final Class<?> RoiAlign_Onnx_ver22 = org.bytedeco.onnx.RoiAlign_Onnx_ver22.class;
    // ---- RotaryEmbedding (ai.onnx) ----
    public static final Class<?> RotaryEmbedding_Onnx_ver23 = org.bytedeco.onnx.RotaryEmbedding_Onnx_ver23.class;
    // ---- Round (ai.onnx) ----
    public static final Class<?> Round_Onnx_ver11 = org.bytedeco.onnx.Round_Onnx_ver11.class;
    public static final Class<?> Round_Onnx_ver22 = org.bytedeco.onnx.Round_Onnx_ver22.class;
    // ---- STFT (ai.onnx) ----
    public static final Class<?> STFT_Onnx_ver17 = org.bytedeco.onnx.STFT_Onnx_ver17.class;
    // ---- SVMClassifier (ai.onnx.ml) ----
    public static final Class<?> SVMClassifier_OnnxML_ver1 = org.bytedeco.onnx.SVMClassifier_OnnxML_ver1.class;
    // ---- SVMRegressor (ai.onnx.ml) ----
    public static final Class<?> SVMRegressor_OnnxML_ver1 = org.bytedeco.onnx.SVMRegressor_OnnxML_ver1.class;
    // ---- Scaler (ai.onnx.ml) ----
    public static final Class<?> Scaler_OnnxML_ver1 = org.bytedeco.onnx.Scaler_OnnxML_ver1.class;
    // ---- Scan (ai.onnx) ----
    public static final Class<?> Scan_Onnx_ver8 = org.bytedeco.onnx.Scan_Onnx_ver8.class;
    public static final Class<?> Scan_Onnx_ver9 = org.bytedeco.onnx.Scan_Onnx_ver9.class;
    public static final Class<?> Scan_Onnx_ver11 = org.bytedeco.onnx.Scan_Onnx_ver11.class;
    public static final Class<?> Scan_Onnx_ver16 = org.bytedeco.onnx.Scan_Onnx_ver16.class;
    public static final Class<?> Scan_Onnx_ver19 = org.bytedeco.onnx.Scan_Onnx_ver19.class;
    public static final Class<?> Scan_Onnx_ver21 = org.bytedeco.onnx.Scan_Onnx_ver21.class;
    public static final Class<?> Scan_Onnx_ver23 = org.bytedeco.onnx.Scan_Onnx_ver23.class;
    public static final Class<?> Scan_Onnx_ver24 = org.bytedeco.onnx.Scan_Onnx_ver24.class;
    public static final Class<?> Scan_Onnx_ver25 = org.bytedeco.onnx.Scan_Onnx_ver25.class;
    // ---- Scatter (ai.onnx) ----
    public static final Class<?> Scatter_Onnx_ver9 = org.bytedeco.onnx.Scatter_Onnx_ver9.class;
    public static final Class<?> Scatter_Onnx_ver11 = org.bytedeco.onnx.Scatter_Onnx_ver11.class;
    // ---- ScatterElements (ai.onnx) ----
    public static final Class<?> ScatterElements_Onnx_ver11 = org.bytedeco.onnx.ScatterElements_Onnx_ver11.class;
    public static final Class<?> ScatterElements_Onnx_ver13 = org.bytedeco.onnx.ScatterElements_Onnx_ver13.class;
    public static final Class<?> ScatterElements_Onnx_ver16 = org.bytedeco.onnx.ScatterElements_Onnx_ver16.class;
    public static final Class<?> ScatterElements_Onnx_ver18 = org.bytedeco.onnx.ScatterElements_Onnx_ver18.class;
    // ---- ScatterND (ai.onnx) ----
    public static final Class<?> ScatterND_Onnx_ver11 = org.bytedeco.onnx.ScatterND_Onnx_ver11.class;
    public static final Class<?> ScatterND_Onnx_ver13 = org.bytedeco.onnx.ScatterND_Onnx_ver13.class;
    public static final Class<?> ScatterND_Onnx_ver16 = org.bytedeco.onnx.ScatterND_Onnx_ver16.class;
    public static final Class<?> ScatterND_Onnx_ver18 = org.bytedeco.onnx.ScatterND_Onnx_ver18.class;
    // ---- Selu (ai.onnx) ----
    public static final Class<?> Selu_Onnx_ver1 = org.bytedeco.onnx.Selu_Onnx_ver1.class;
    public static final Class<?> Selu_Onnx_ver6 = org.bytedeco.onnx.Selu_Onnx_ver6.class;
    public static final Class<?> Selu_Onnx_ver22 = org.bytedeco.onnx.Selu_Onnx_ver22.class;
    // ---- SequenceAt (ai.onnx) ----
    public static final Class<?> SequenceAt_Onnx_ver11 = org.bytedeco.onnx.SequenceAt_Onnx_ver11.class;
    // ---- SequenceConstruct (ai.onnx) ----
    public static final Class<?> SequenceConstruct_Onnx_ver11 = org.bytedeco.onnx.SequenceConstruct_Onnx_ver11.class;
    // ---- SequenceEmpty (ai.onnx) ----
    public static final Class<?> SequenceEmpty_Onnx_ver11 = org.bytedeco.onnx.SequenceEmpty_Onnx_ver11.class;
    // ---- SequenceErase (ai.onnx) ----
    public static final Class<?> SequenceErase_Onnx_ver11 = org.bytedeco.onnx.SequenceErase_Onnx_ver11.class;
    // ---- SequenceInsert (ai.onnx) ----
    public static final Class<?> SequenceInsert_Onnx_ver11 = org.bytedeco.onnx.SequenceInsert_Onnx_ver11.class;
    // ---- SequenceLength (ai.onnx) ----
    public static final Class<?> SequenceLength_Onnx_ver11 = org.bytedeco.onnx.SequenceLength_Onnx_ver11.class;
    // ---- SequenceMap (ai.onnx) ----
    public static final Class<?> SequenceMap_Onnx_ver17 = org.bytedeco.onnx.SequenceMap_Onnx_ver17.class;
    // ---- Shape (ai.onnx) ----
    public static final Class<?> Shape_Onnx_ver1 = org.bytedeco.onnx.Shape_Onnx_ver1.class;
    public static final Class<?> Shape_Onnx_ver13 = org.bytedeco.onnx.Shape_Onnx_ver13.class;
    public static final Class<?> Shape_Onnx_ver15 = org.bytedeco.onnx.Shape_Onnx_ver15.class;
    public static final Class<?> Shape_Onnx_ver19 = org.bytedeco.onnx.Shape_Onnx_ver19.class;
    public static final Class<?> Shape_Onnx_ver21 = org.bytedeco.onnx.Shape_Onnx_ver21.class;
    public static final Class<?> Shape_Onnx_ver23 = org.bytedeco.onnx.Shape_Onnx_ver23.class;
    public static final Class<?> Shape_Onnx_ver24 = org.bytedeco.onnx.Shape_Onnx_ver24.class;
    public static final Class<?> Shape_Onnx_ver25 = org.bytedeco.onnx.Shape_Onnx_ver25.class;
    // ---- Shrink (ai.onnx) ----
    public static final Class<?> Shrink_Onnx_ver9 = org.bytedeco.onnx.Shrink_Onnx_ver9.class;
    // ---- Sigmoid (ai.onnx) ----
    public static final Class<?> Sigmoid_Onnx_ver1 = org.bytedeco.onnx.Sigmoid_Onnx_ver1.class;
    public static final Class<?> Sigmoid_Onnx_ver6 = org.bytedeco.onnx.Sigmoid_Onnx_ver6.class;
    public static final Class<?> Sigmoid_Onnx_ver13 = org.bytedeco.onnx.Sigmoid_Onnx_ver13.class;
    // ---- Sign (ai.onnx) ----
    public static final Class<?> Sign_Onnx_ver9 = org.bytedeco.onnx.Sign_Onnx_ver9.class;
    public static final Class<?> Sign_Onnx_ver13 = org.bytedeco.onnx.Sign_Onnx_ver13.class;
    // ---- Sin (ai.onnx) ----
    public static final Class<?> Sin_Onnx_ver7 = org.bytedeco.onnx.Sin_Onnx_ver7.class;
    public static final Class<?> Sin_Onnx_ver22 = org.bytedeco.onnx.Sin_Onnx_ver22.class;
    // ---- Sinh (ai.onnx) ----
    public static final Class<?> Sinh_Onnx_ver9 = org.bytedeco.onnx.Sinh_Onnx_ver9.class;
    public static final Class<?> Sinh_Onnx_ver22 = org.bytedeco.onnx.Sinh_Onnx_ver22.class;
    // ---- Size (ai.onnx) ----
    public static final Class<?> Size_Onnx_ver1 = org.bytedeco.onnx.Size_Onnx_ver1.class;
    public static final Class<?> Size_Onnx_ver13 = org.bytedeco.onnx.Size_Onnx_ver13.class;
    public static final Class<?> Size_Onnx_ver19 = org.bytedeco.onnx.Size_Onnx_ver19.class;
    public static final Class<?> Size_Onnx_ver21 = org.bytedeco.onnx.Size_Onnx_ver21.class;
    public static final Class<?> Size_Onnx_ver23 = org.bytedeco.onnx.Size_Onnx_ver23.class;
    public static final Class<?> Size_Onnx_ver24 = org.bytedeco.onnx.Size_Onnx_ver24.class;
    public static final Class<?> Size_Onnx_ver25 = org.bytedeco.onnx.Size_Onnx_ver25.class;
    // ---- Slice (ai.onnx) ----
    public static final Class<?> Slice_Onnx_ver1 = org.bytedeco.onnx.Slice_Onnx_ver1.class;
    public static final Class<?> Slice_Onnx_ver10 = org.bytedeco.onnx.Slice_Onnx_ver10.class;
    public static final Class<?> Slice_Onnx_ver11 = org.bytedeco.onnx.Slice_Onnx_ver11.class;
    public static final Class<?> Slice_Onnx_ver13 = org.bytedeco.onnx.Slice_Onnx_ver13.class;
    // ---- Softmax (ai.onnx) ----
    public static final Class<?> Softmax_Onnx_ver1 = org.bytedeco.onnx.Softmax_Onnx_ver1.class;
    public static final Class<?> Softmax_Onnx_ver11 = org.bytedeco.onnx.Softmax_Onnx_ver11.class;
    public static final Class<?> Softmax_Onnx_ver13 = org.bytedeco.onnx.Softmax_Onnx_ver13.class;
    // ---- SoftmaxCrossEntropyLoss (ai.onnx) ----
    public static final Class<?> SoftmaxCrossEntropyLoss_Onnx_ver12 = org.bytedeco.onnx.SoftmaxCrossEntropyLoss_Onnx_ver12.class;
    public static final Class<?> SoftmaxCrossEntropyLoss_Onnx_ver13 = org.bytedeco.onnx.SoftmaxCrossEntropyLoss_Onnx_ver13.class;
    // ---- Softplus (ai.onnx) ----
    public static final Class<?> Softplus_Onnx_ver1 = org.bytedeco.onnx.Softplus_Onnx_ver1.class;
    public static final Class<?> Softplus_Onnx_ver22 = org.bytedeco.onnx.Softplus_Onnx_ver22.class;
    // ---- Softsign (ai.onnx) ----
    public static final Class<?> Softsign_Onnx_ver1 = org.bytedeco.onnx.Softsign_Onnx_ver1.class;
    public static final Class<?> Softsign_Onnx_ver22 = org.bytedeco.onnx.Softsign_Onnx_ver22.class;
    // ---- SpaceToDepth (ai.onnx) ----
    public static final Class<?> SpaceToDepth_Onnx_ver1 = org.bytedeco.onnx.SpaceToDepth_Onnx_ver1.class;
    public static final Class<?> SpaceToDepth_Onnx_ver13 = org.bytedeco.onnx.SpaceToDepth_Onnx_ver13.class;
    // ---- Split (ai.onnx) ----
    public static final Class<?> Split_Onnx_ver1 = org.bytedeco.onnx.Split_Onnx_ver1.class;
    public static final Class<?> Split_Onnx_ver2 = org.bytedeco.onnx.Split_Onnx_ver2.class;
    public static final Class<?> Split_Onnx_ver11 = org.bytedeco.onnx.Split_Onnx_ver11.class;
    public static final Class<?> Split_Onnx_ver13 = org.bytedeco.onnx.Split_Onnx_ver13.class;
    public static final Class<?> Split_Onnx_ver18 = org.bytedeco.onnx.Split_Onnx_ver18.class;
    // ---- SplitToSequence (ai.onnx) ----
    public static final Class<?> SplitToSequence_Onnx_ver11 = org.bytedeco.onnx.SplitToSequence_Onnx_ver11.class;
    public static final Class<?> SplitToSequence_Onnx_ver24 = org.bytedeco.onnx.SplitToSequence_Onnx_ver24.class;
    // ---- Sqrt (ai.onnx) ----
    public static final Class<?> Sqrt_Onnx_ver1 = org.bytedeco.onnx.Sqrt_Onnx_ver1.class;
    public static final Class<?> Sqrt_Onnx_ver6 = org.bytedeco.onnx.Sqrt_Onnx_ver6.class;
    public static final Class<?> Sqrt_Onnx_ver13 = org.bytedeco.onnx.Sqrt_Onnx_ver13.class;
    // ---- Squeeze (ai.onnx) ----
    public static final Class<?> Squeeze_Onnx_ver1 = org.bytedeco.onnx.Squeeze_Onnx_ver1.class;
    public static final Class<?> Squeeze_Onnx_ver11 = org.bytedeco.onnx.Squeeze_Onnx_ver11.class;
    public static final Class<?> Squeeze_Onnx_ver13 = org.bytedeco.onnx.Squeeze_Onnx_ver13.class;
    public static final Class<?> Squeeze_Onnx_ver21 = org.bytedeco.onnx.Squeeze_Onnx_ver21.class;
    public static final Class<?> Squeeze_Onnx_ver23 = org.bytedeco.onnx.Squeeze_Onnx_ver23.class;
    public static final Class<?> Squeeze_Onnx_ver24 = org.bytedeco.onnx.Squeeze_Onnx_ver24.class;
    public static final Class<?> Squeeze_Onnx_ver25 = org.bytedeco.onnx.Squeeze_Onnx_ver25.class;
    // ---- StringConcat (ai.onnx) ----
    public static final Class<?> StringConcat_Onnx_ver20 = org.bytedeco.onnx.StringConcat_Onnx_ver20.class;
    // ---- StringNormalizer (ai.onnx) ----
    public static final Class<?> StringNormalizer_Onnx_ver10 = org.bytedeco.onnx.StringNormalizer_Onnx_ver10.class;
    // ---- StringSplit (ai.onnx) ----
    public static final Class<?> StringSplit_Onnx_ver20 = org.bytedeco.onnx.StringSplit_Onnx_ver20.class;
    // ---- Sub (ai.onnx) ----
    public static final Class<?> Sub_Onnx_ver1 = org.bytedeco.onnx.Sub_Onnx_ver1.class;
    public static final Class<?> Sub_Onnx_ver6 = org.bytedeco.onnx.Sub_Onnx_ver6.class;
    public static final Class<?> Sub_Onnx_ver7 = org.bytedeco.onnx.Sub_Onnx_ver7.class;
    public static final Class<?> Sub_Onnx_ver13 = org.bytedeco.onnx.Sub_Onnx_ver13.class;
    public static final Class<?> Sub_Onnx_ver14 = org.bytedeco.onnx.Sub_Onnx_ver14.class;
    // ---- Sum (ai.onnx) ----
    public static final Class<?> Sum_Onnx_ver1 = org.bytedeco.onnx.Sum_Onnx_ver1.class;
    public static final Class<?> Sum_Onnx_ver6 = org.bytedeco.onnx.Sum_Onnx_ver6.class;
    public static final Class<?> Sum_Onnx_ver8 = org.bytedeco.onnx.Sum_Onnx_ver8.class;
    public static final Class<?> Sum_Onnx_ver13 = org.bytedeco.onnx.Sum_Onnx_ver13.class;
    // ---- Swish (ai.onnx) ----
    public static final Class<?> Swish_Onnx_ver24 = org.bytedeco.onnx.Swish_Onnx_ver24.class;
    // ---- Tan (ai.onnx) ----
    public static final Class<?> Tan_Onnx_ver7 = org.bytedeco.onnx.Tan_Onnx_ver7.class;
    public static final Class<?> Tan_Onnx_ver22 = org.bytedeco.onnx.Tan_Onnx_ver22.class;
    // ---- Tanh (ai.onnx) ----
    public static final Class<?> Tanh_Onnx_ver1 = org.bytedeco.onnx.Tanh_Onnx_ver1.class;
    public static final Class<?> Tanh_Onnx_ver6 = org.bytedeco.onnx.Tanh_Onnx_ver6.class;
    public static final Class<?> Tanh_Onnx_ver13 = org.bytedeco.onnx.Tanh_Onnx_ver13.class;
    // ---- TensorScatter (ai.onnx) ----
    public static final Class<?> TensorScatter_Onnx_ver24 = org.bytedeco.onnx.TensorScatter_Onnx_ver24.class;
    // ---- TfIdfVectorizer (ai.onnx) ----
    public static final Class<?> TfIdfVectorizer_Onnx_ver9 = org.bytedeco.onnx.TfIdfVectorizer_Onnx_ver9.class;
    // ---- ThresholdedRelu (ai.onnx) ----
    public static final Class<?> ThresholdedRelu_Onnx_ver10 = org.bytedeco.onnx.ThresholdedRelu_Onnx_ver10.class;
    public static final Class<?> ThresholdedRelu_Onnx_ver22 = org.bytedeco.onnx.ThresholdedRelu_Onnx_ver22.class;
    // ---- Tile (ai.onnx) ----
    public static final Class<?> Tile_Onnx_ver1 = org.bytedeco.onnx.Tile_Onnx_ver1.class;
    public static final Class<?> Tile_Onnx_ver6 = org.bytedeco.onnx.Tile_Onnx_ver6.class;
    public static final Class<?> Tile_Onnx_ver13 = org.bytedeco.onnx.Tile_Onnx_ver13.class;
    // ---- TopK (ai.onnx) ----
    public static final Class<?> TopK_Onnx_ver1 = org.bytedeco.onnx.TopK_Onnx_ver1.class;
    public static final Class<?> TopK_Onnx_ver10 = org.bytedeco.onnx.TopK_Onnx_ver10.class;
    public static final Class<?> TopK_Onnx_ver11 = org.bytedeco.onnx.TopK_Onnx_ver11.class;
    public static final Class<?> TopK_Onnx_ver24 = org.bytedeco.onnx.TopK_Onnx_ver24.class;
    // ---- Transpose (ai.onnx) ----
    public static final Class<?> Transpose_Onnx_ver1 = org.bytedeco.onnx.Transpose_Onnx_ver1.class;
    public static final Class<?> Transpose_Onnx_ver13 = org.bytedeco.onnx.Transpose_Onnx_ver13.class;
    public static final Class<?> Transpose_Onnx_ver21 = org.bytedeco.onnx.Transpose_Onnx_ver21.class;
    public static final Class<?> Transpose_Onnx_ver23 = org.bytedeco.onnx.Transpose_Onnx_ver23.class;
    public static final Class<?> Transpose_Onnx_ver24 = org.bytedeco.onnx.Transpose_Onnx_ver24.class;
    public static final Class<?> Transpose_Onnx_ver25 = org.bytedeco.onnx.Transpose_Onnx_ver25.class;
    // ---- TreeEnsemble (ai.onnx.ml) ----
    public static final Class<?> TreeEnsemble_OnnxML_ver5 = org.bytedeco.onnx.TreeEnsemble_OnnxML_ver5.class;
    // ---- TreeEnsembleClassifier (ai.onnx.ml) ----
    public static final Class<?> TreeEnsembleClassifier_OnnxML_ver1 = org.bytedeco.onnx.TreeEnsembleClassifier_OnnxML_ver1.class;
    public static final Class<?> TreeEnsembleClassifier_OnnxML_ver3 = org.bytedeco.onnx.TreeEnsembleClassifier_OnnxML_ver3.class;
    public static final Class<?> TreeEnsembleClassifier_OnnxML_ver5 = org.bytedeco.onnx.TreeEnsembleClassifier_OnnxML_ver5.class;
    // ---- TreeEnsembleRegressor (ai.onnx.ml) ----
    public static final Class<?> TreeEnsembleRegressor_OnnxML_ver1 = org.bytedeco.onnx.TreeEnsembleRegressor_OnnxML_ver1.class;
    public static final Class<?> TreeEnsembleRegressor_OnnxML_ver3 = org.bytedeco.onnx.TreeEnsembleRegressor_OnnxML_ver3.class;
    public static final Class<?> TreeEnsembleRegressor_OnnxML_ver5 = org.bytedeco.onnx.TreeEnsembleRegressor_OnnxML_ver5.class;
    // ---- Trilu (ai.onnx) ----
    public static final Class<?> Trilu_Onnx_ver14 = org.bytedeco.onnx.Trilu_Onnx_ver14.class;
    // ---- Unique (ai.onnx) ----
    public static final Class<?> Unique_Onnx_ver11 = org.bytedeco.onnx.Unique_Onnx_ver11.class;
    // ---- Unsqueeze (ai.onnx) ----
    public static final Class<?> Unsqueeze_Onnx_ver1 = org.bytedeco.onnx.Unsqueeze_Onnx_ver1.class;
    public static final Class<?> Unsqueeze_Onnx_ver11 = org.bytedeco.onnx.Unsqueeze_Onnx_ver11.class;
    public static final Class<?> Unsqueeze_Onnx_ver13 = org.bytedeco.onnx.Unsqueeze_Onnx_ver13.class;
    public static final Class<?> Unsqueeze_Onnx_ver21 = org.bytedeco.onnx.Unsqueeze_Onnx_ver21.class;
    public static final Class<?> Unsqueeze_Onnx_ver23 = org.bytedeco.onnx.Unsqueeze_Onnx_ver23.class;
    public static final Class<?> Unsqueeze_Onnx_ver24 = org.bytedeco.onnx.Unsqueeze_Onnx_ver24.class;
    public static final Class<?> Unsqueeze_Onnx_ver25 = org.bytedeco.onnx.Unsqueeze_Onnx_ver25.class;
    // ---- Upsample (ai.onnx) ----
    public static final Class<?> Upsample_Onnx_ver1 = org.bytedeco.onnx.Upsample_Onnx_ver1.class;
    public static final Class<?> Upsample_Onnx_ver7 = org.bytedeco.onnx.Upsample_Onnx_ver7.class;
    public static final Class<?> Upsample_Onnx_ver9 = org.bytedeco.onnx.Upsample_Onnx_ver9.class;
    public static final Class<?> Upsample_Onnx_ver10 = org.bytedeco.onnx.Upsample_Onnx_ver10.class;
    // ---- Where (ai.onnx) ----
    public static final Class<?> Where_Onnx_ver9 = org.bytedeco.onnx.Where_Onnx_ver9.class;
    public static final Class<?> Where_Onnx_ver16 = org.bytedeco.onnx.Where_Onnx_ver16.class;
    // ---- Xor (ai.onnx) ----
    public static final Class<?> Xor_Onnx_ver1 = org.bytedeco.onnx.Xor_Onnx_ver1.class;
    public static final Class<?> Xor_Onnx_ver7 = org.bytedeco.onnx.Xor_Onnx_ver7.class;
    // ---- ZipMap (ai.onnx.ml) ----
    public static final Class<?> ZipMap_OnnxML_ver1 = org.bytedeco.onnx.ZipMap_OnnxML_ver1.class;

    /** 全部胶水类（按算子分组顺序）。 */
    public static final Class<?>[] ALL = {

        Abs_Onnx_ver1,
        Abs_Onnx_ver6,
        Abs_Onnx_ver13,
        Acos_Onnx_ver7,
        Acos_Onnx_ver22,
        Acosh_Onnx_ver9,
        Acosh_Onnx_ver22,
        Add_Onnx_ver1,
        Add_Onnx_ver6,
        Add_Onnx_ver7,
        Add_Onnx_ver13,
        Add_Onnx_ver14,
        AffineGrid_Onnx_ver20,
        And_Onnx_ver1,
        And_Onnx_ver7,
        ArgMax_Onnx_ver1,
        ArgMax_Onnx_ver11,
        ArgMax_Onnx_ver12,
        ArgMax_Onnx_ver13,
        ArgMin_Onnx_ver1,
        ArgMin_Onnx_ver11,
        ArgMin_Onnx_ver12,
        ArgMin_Onnx_ver13,
        ArrayFeatureExtractor_OnnxML_ver1,
        Asin_Onnx_ver7,
        Asin_Onnx_ver22,
        Asinh_Onnx_ver9,
        Asinh_Onnx_ver22,
        Atan_Onnx_ver7,
        Atan_Onnx_ver22,
        Atanh_Onnx_ver9,
        Atanh_Onnx_ver22,
        Attention_Onnx_ver23,
        Attention_Onnx_ver24,
        AveragePool_Onnx_ver1,
        AveragePool_Onnx_ver7,
        AveragePool_Onnx_ver10,
        AveragePool_Onnx_ver11,
        AveragePool_Onnx_ver19,
        AveragePool_Onnx_ver22,
        BatchNormalization_Onnx_ver1,
        BatchNormalization_Onnx_ver6,
        BatchNormalization_Onnx_ver7,
        BatchNormalization_Onnx_ver9,
        BatchNormalization_Onnx_ver14,
        BatchNormalization_Onnx_ver15,
        Bernoulli_Onnx_ver15,
        Bernoulli_Onnx_ver22,
        Binarizer_OnnxML_ver1,
        BitCast_Onnx_ver26,
        BitShift_Onnx_ver11,
        BitwiseAnd_Onnx_ver18,
        BitwiseNot_Onnx_ver18,
        BitwiseOr_Onnx_ver18,
        BitwiseXor_Onnx_ver18,
        BlackmanWindow_Onnx_ver17,
        Cast_Onnx_ver1,
        Cast_Onnx_ver6,
        Cast_Onnx_ver9,
        Cast_Onnx_ver13,
        Cast_Onnx_ver19,
        Cast_Onnx_ver21,
        Cast_Onnx_ver23,
        Cast_Onnx_ver24,
        Cast_Onnx_ver25,
        CastLike_Onnx_ver15,
        CastLike_Onnx_ver19,
        CastLike_Onnx_ver21,
        CastLike_Onnx_ver23,
        CastLike_Onnx_ver24,
        CastLike_Onnx_ver25,
        CastMap_OnnxML_ver1,
        CategoryMapper_OnnxML_ver1,
        CausalConvWithState_Onnx_ver27,
        Ceil_Onnx_ver1,
        Ceil_Onnx_ver6,
        Ceil_Onnx_ver13,
        Celu_Onnx_ver12,
        CenterCropPad_Onnx_ver18,
        Clip_Onnx_ver1,
        Clip_Onnx_ver6,
        Clip_Onnx_ver11,
        Clip_Onnx_ver12,
        Clip_Onnx_ver13,
        Col2Im_Onnx_ver18,
        Compress_Onnx_ver9,
        Compress_Onnx_ver11,
        Concat_Onnx_ver1,
        Concat_Onnx_ver4,
        Concat_Onnx_ver11,
        Concat_Onnx_ver13,
        ConcatFromSequence_Onnx_ver11,
        Constant_Onnx_ver1,
        Constant_Onnx_ver9,
        Constant_Onnx_ver11,
        Constant_Onnx_ver12,
        Constant_Onnx_ver13,
        Constant_Onnx_ver19,
        Constant_Onnx_ver21,
        Constant_Onnx_ver23,
        Constant_Onnx_ver24,
        Constant_Onnx_ver25,
        ConstantOfShape_Onnx_ver9,
        ConstantOfShape_Onnx_ver20,
        ConstantOfShape_Onnx_ver21,
        ConstantOfShape_Onnx_ver23,
        ConstantOfShape_Onnx_ver24,
        ConstantOfShape_Onnx_ver25,
        Conv_Onnx_ver1,
        Conv_Onnx_ver11,
        Conv_Onnx_ver22,
        ConvInteger_Onnx_ver10,
        ConvTranspose_Onnx_ver1,
        ConvTranspose_Onnx_ver11,
        ConvTranspose_Onnx_ver22,
        Cos_Onnx_ver7,
        Cos_Onnx_ver22,
        Cosh_Onnx_ver9,
        Cosh_Onnx_ver22,
        CumProd_Onnx_ver26,
        CumSum_Onnx_ver11,
        CumSum_Onnx_ver14,
        DFT_Onnx_ver17,
        DFT_Onnx_ver20,
        DeformConv_Onnx_ver19,
        DeformConv_Onnx_ver22,
        DepthToSpace_Onnx_ver1,
        DepthToSpace_Onnx_ver11,
        DepthToSpace_Onnx_ver13,
        DequantizeLinear_Onnx_ver10,
        DequantizeLinear_Onnx_ver13,
        DequantizeLinear_Onnx_ver19,
        DequantizeLinear_Onnx_ver21,
        DequantizeLinear_Onnx_ver23,
        DequantizeLinear_Onnx_ver24,
        DequantizeLinear_Onnx_ver25,
        Det_Onnx_ver11,
        Det_Onnx_ver22,
        DictVectorizer_OnnxML_ver1,
        Div_Onnx_ver1,
        Div_Onnx_ver6,
        Div_Onnx_ver7,
        Div_Onnx_ver13,
        Div_Onnx_ver14,
        Dropout_Onnx_ver1,
        Dropout_Onnx_ver6,
        Dropout_Onnx_ver7,
        Dropout_Onnx_ver10,
        Dropout_Onnx_ver12,
        Dropout_Onnx_ver13,
        Dropout_Onnx_ver22,
        DynamicQuantizeLinear_Onnx_ver11,
        Einsum_Onnx_ver12,
        Elu_Onnx_ver1,
        Elu_Onnx_ver6,
        Elu_Onnx_ver22,
        Equal_Onnx_ver1,
        Equal_Onnx_ver7,
        Equal_Onnx_ver11,
        Equal_Onnx_ver13,
        Equal_Onnx_ver19,
        Erf_Onnx_ver9,
        Erf_Onnx_ver13,
        Exp_Onnx_ver1,
        Exp_Onnx_ver6,
        Exp_Onnx_ver13,
        Expand_Onnx_ver8,
        Expand_Onnx_ver13,
        EyeLike_Onnx_ver9,
        EyeLike_Onnx_ver22,
        FeatureVectorizer_OnnxML_ver1,
        Flatten_Onnx_ver1,
        Flatten_Onnx_ver9,
        Flatten_Onnx_ver11,
        Flatten_Onnx_ver13,
        Flatten_Onnx_ver21,
        Flatten_Onnx_ver23,
        Flatten_Onnx_ver24,
        Flatten_Onnx_ver25,
        Floor_Onnx_ver1,
        Floor_Onnx_ver6,
        Floor_Onnx_ver13,
        GRU_Onnx_ver1,
        GRU_Onnx_ver3,
        GRU_Onnx_ver7,
        GRU_Onnx_ver14,
        GRU_Onnx_ver22,
        Gather_Onnx_ver1,
        Gather_Onnx_ver11,
        Gather_Onnx_ver13,
        GatherElements_Onnx_ver11,
        GatherElements_Onnx_ver13,
        GatherND_Onnx_ver11,
        GatherND_Onnx_ver12,
        GatherND_Onnx_ver13,
        Gelu_Onnx_ver20,
        Gemm_Onnx_ver1,
        Gemm_Onnx_ver6,
        Gemm_Onnx_ver7,
        Gemm_Onnx_ver9,
        Gemm_Onnx_ver11,
        Gemm_Onnx_ver13,
        GlobalAveragePool_Onnx_ver1,
        GlobalAveragePool_Onnx_ver22,
        GlobalLpPool_Onnx_ver1,
        GlobalLpPool_Onnx_ver2,
        GlobalLpPool_Onnx_ver22,
        GlobalMaxPool_Onnx_ver1,
        GlobalMaxPool_Onnx_ver22,
        Greater_Onnx_ver1,
        Greater_Onnx_ver7,
        Greater_Onnx_ver9,
        Greater_Onnx_ver13,
        GreaterOrEqual_Onnx_ver12,
        GreaterOrEqual_Onnx_ver16,
        GridSample_Onnx_ver16,
        GridSample_Onnx_ver20,
        GridSample_Onnx_ver22,
        GroupNormalization_Onnx_ver18,
        GroupNormalization_Onnx_ver21,
        HammingWindow_Onnx_ver17,
        HannWindow_Onnx_ver17,
        HardSigmoid_Onnx_ver1,
        HardSigmoid_Onnx_ver6,
        HardSigmoid_Onnx_ver22,
        HardSwish_Onnx_ver14,
        HardSwish_Onnx_ver22,
        Hardmax_Onnx_ver1,
        Hardmax_Onnx_ver11,
        Hardmax_Onnx_ver13,
        Identity_Onnx_ver1,
        Identity_Onnx_ver13,
        Identity_Onnx_ver14,
        Identity_Onnx_ver16,
        Identity_Onnx_ver19,
        Identity_Onnx_ver21,
        Identity_Onnx_ver23,
        Identity_Onnx_ver24,
        Identity_Onnx_ver25,
        If_Onnx_ver1,
        If_Onnx_ver11,
        If_Onnx_ver13,
        If_Onnx_ver16,
        If_Onnx_ver19,
        If_Onnx_ver21,
        If_Onnx_ver23,
        If_Onnx_ver24,
        If_Onnx_ver25,
        ImageDecoder_Onnx_ver20,
        Imputer_OnnxML_ver1,
        InstanceNormalization_Onnx_ver1,
        InstanceNormalization_Onnx_ver6,
        InstanceNormalization_Onnx_ver22,
        IsInf_Onnx_ver10,
        IsInf_Onnx_ver20,
        IsNaN_Onnx_ver9,
        IsNaN_Onnx_ver13,
        IsNaN_Onnx_ver20,
        LRN_Onnx_ver1,
        LRN_Onnx_ver13,
        LSTM_Onnx_ver1,
        LSTM_Onnx_ver7,
        LSTM_Onnx_ver14,
        LSTM_Onnx_ver22,
        LabelEncoder_OnnxML_ver1,
        LabelEncoder_OnnxML_ver2,
        LabelEncoder_OnnxML_ver4,
        LayerNormalization_Onnx_ver17,
        LeakyRelu_Onnx_ver1,
        LeakyRelu_Onnx_ver6,
        LeakyRelu_Onnx_ver16,
        Less_Onnx_ver1,
        Less_Onnx_ver7,
        Less_Onnx_ver9,
        Less_Onnx_ver13,
        LessOrEqual_Onnx_ver12,
        LessOrEqual_Onnx_ver16,
        LinearAttention_Onnx_ver27,
        LinearClassifier_OnnxML_ver1,
        LinearRegressor_OnnxML_ver1,
        Log_Onnx_ver1,
        Log_Onnx_ver6,
        Log_Onnx_ver13,
        LogSoftmax_Onnx_ver1,
        LogSoftmax_Onnx_ver11,
        LogSoftmax_Onnx_ver13,
        Loop_Onnx_ver1,
        Loop_Onnx_ver11,
        Loop_Onnx_ver13,
        Loop_Onnx_ver16,
        Loop_Onnx_ver19,
        Loop_Onnx_ver21,
        Loop_Onnx_ver23,
        Loop_Onnx_ver24,
        Loop_Onnx_ver25,
        LpNormalization_Onnx_ver1,
        LpNormalization_Onnx_ver22,
        LpPool_Onnx_ver1,
        LpPool_Onnx_ver2,
        LpPool_Onnx_ver11,
        LpPool_Onnx_ver18,
        LpPool_Onnx_ver22,
        MatMul_Onnx_ver1,
        MatMul_Onnx_ver9,
        MatMul_Onnx_ver13,
        MatMulInteger_Onnx_ver10,
        Max_Onnx_ver1,
        Max_Onnx_ver6,
        Max_Onnx_ver8,
        Max_Onnx_ver12,
        Max_Onnx_ver13,
        MaxPool_Onnx_ver1,
        MaxPool_Onnx_ver8,
        MaxPool_Onnx_ver10,
        MaxPool_Onnx_ver11,
        MaxPool_Onnx_ver12,
        MaxPool_Onnx_ver22,
        MaxRoiPool_Onnx_ver1,
        MaxRoiPool_Onnx_ver22,
        MaxUnpool_Onnx_ver9,
        MaxUnpool_Onnx_ver11,
        MaxUnpool_Onnx_ver22,
        Mean_Onnx_ver1,
        Mean_Onnx_ver6,
        Mean_Onnx_ver8,
        Mean_Onnx_ver13,
        MeanVarianceNormalization_Onnx_ver9,
        MeanVarianceNormalization_Onnx_ver13,
        MelWeightMatrix_Onnx_ver17,
        Min_Onnx_ver1,
        Min_Onnx_ver6,
        Min_Onnx_ver8,
        Min_Onnx_ver12,
        Min_Onnx_ver13,
        Mish_Onnx_ver18,
        Mish_Onnx_ver22,
        Mod_Onnx_ver10,
        Mod_Onnx_ver13,
        Mul_Onnx_ver1,
        Mul_Onnx_ver6,
        Mul_Onnx_ver7,
        Mul_Onnx_ver13,
        Mul_Onnx_ver14,
        Multinomial_Onnx_ver7,
        Multinomial_Onnx_ver22,
        Neg_Onnx_ver1,
        Neg_Onnx_ver6,
        Neg_Onnx_ver13,
        NegativeLogLikelihoodLoss_Onnx_ver12,
        NegativeLogLikelihoodLoss_Onnx_ver13,
        NegativeLogLikelihoodLoss_Onnx_ver22,
        NonMaxSuppression_Onnx_ver10,
        NonMaxSuppression_Onnx_ver11,
        NonZero_Onnx_ver9,
        NonZero_Onnx_ver13,
        Normalizer_OnnxML_ver1,
        Not_Onnx_ver1,
        OneHot_Onnx_ver9,
        OneHot_Onnx_ver11,
        OneHotEncoder_OnnxML_ver1,
        Optional_Onnx_ver15,
        OptionalGetElement_Onnx_ver15,
        OptionalGetElement_Onnx_ver18,
        OptionalHasElement_Onnx_ver15,
        OptionalHasElement_Onnx_ver18,
        Or_Onnx_ver1,
        Or_Onnx_ver7,
        PRelu_Onnx_ver1,
        PRelu_Onnx_ver6,
        PRelu_Onnx_ver7,
        PRelu_Onnx_ver9,
        PRelu_Onnx_ver16,
        Pad_Onnx_ver1,
        Pad_Onnx_ver2,
        Pad_Onnx_ver11,
        Pad_Onnx_ver13,
        Pad_Onnx_ver18,
        Pad_Onnx_ver19,
        Pad_Onnx_ver21,
        Pad_Onnx_ver23,
        Pad_Onnx_ver24,
        Pad_Onnx_ver25,
        Pow_Onnx_ver1,
        Pow_Onnx_ver7,
        Pow_Onnx_ver12,
        Pow_Onnx_ver13,
        Pow_Onnx_ver15,
        QLinearConv_Onnx_ver10,
        QLinearMatMul_Onnx_ver10,
        QLinearMatMul_Onnx_ver21,
        QuantizeLinear_Onnx_ver10,
        QuantizeLinear_Onnx_ver13,
        QuantizeLinear_Onnx_ver19,
        QuantizeLinear_Onnx_ver21,
        QuantizeLinear_Onnx_ver23,
        QuantizeLinear_Onnx_ver24,
        QuantizeLinear_Onnx_ver25,
        RMSNormalization_Onnx_ver23,
        RNN_Onnx_ver1,
        RNN_Onnx_ver7,
        RNN_Onnx_ver14,
        RNN_Onnx_ver22,
        RandomNormal_Onnx_ver1,
        RandomNormal_Onnx_ver22,
        RandomNormalLike_Onnx_ver1,
        RandomNormalLike_Onnx_ver22,
        RandomUniform_Onnx_ver1,
        RandomUniform_Onnx_ver22,
        RandomUniformLike_Onnx_ver1,
        RandomUniformLike_Onnx_ver22,
        Range_Onnx_ver11,
        Range_Onnx_ver27,
        Reciprocal_Onnx_ver1,
        Reciprocal_Onnx_ver6,
        Reciprocal_Onnx_ver13,
        ReduceL1_Onnx_ver1,
        ReduceL1_Onnx_ver11,
        ReduceL1_Onnx_ver13,
        ReduceL1_Onnx_ver18,
        ReduceL2_Onnx_ver1,
        ReduceL2_Onnx_ver11,
        ReduceL2_Onnx_ver13,
        ReduceL2_Onnx_ver18,
        ReduceLogSum_Onnx_ver1,
        ReduceLogSum_Onnx_ver11,
        ReduceLogSum_Onnx_ver13,
        ReduceLogSum_Onnx_ver18,
        ReduceLogSumExp_Onnx_ver1,
        ReduceLogSumExp_Onnx_ver11,
        ReduceLogSumExp_Onnx_ver13,
        ReduceLogSumExp_Onnx_ver18,
        ReduceMax_Onnx_ver1,
        ReduceMax_Onnx_ver11,
        ReduceMax_Onnx_ver12,
        ReduceMax_Onnx_ver13,
        ReduceMax_Onnx_ver18,
        ReduceMax_Onnx_ver20,
        ReduceMean_Onnx_ver1,
        ReduceMean_Onnx_ver11,
        ReduceMean_Onnx_ver13,
        ReduceMean_Onnx_ver18,
        ReduceMin_Onnx_ver1,
        ReduceMin_Onnx_ver11,
        ReduceMin_Onnx_ver12,
        ReduceMin_Onnx_ver13,
        ReduceMin_Onnx_ver18,
        ReduceMin_Onnx_ver20,
        ReduceProd_Onnx_ver1,
        ReduceProd_Onnx_ver11,
        ReduceProd_Onnx_ver13,
        ReduceProd_Onnx_ver18,
        ReduceSum_Onnx_ver1,
        ReduceSum_Onnx_ver11,
        ReduceSum_Onnx_ver13,
        ReduceSumSquare_Onnx_ver1,
        ReduceSumSquare_Onnx_ver11,
        ReduceSumSquare_Onnx_ver13,
        ReduceSumSquare_Onnx_ver18,
        RegexFullMatch_Onnx_ver20,
        Relu_Onnx_ver1,
        Relu_Onnx_ver6,
        Relu_Onnx_ver13,
        Relu_Onnx_ver14,
        Reshape_Onnx_ver1,
        Reshape_Onnx_ver5,
        Reshape_Onnx_ver13,
        Reshape_Onnx_ver14,
        Reshape_Onnx_ver19,
        Reshape_Onnx_ver21,
        Reshape_Onnx_ver23,
        Reshape_Onnx_ver24,
        Reshape_Onnx_ver25,
        Resize_Onnx_ver10,
        Resize_Onnx_ver11,
        Resize_Onnx_ver13,
        Resize_Onnx_ver18,
        Resize_Onnx_ver19,
        ReverseSequence_Onnx_ver10,
        RoiAlign_Onnx_ver10,
        RoiAlign_Onnx_ver16,
        RoiAlign_Onnx_ver22,
        RotaryEmbedding_Onnx_ver23,
        Round_Onnx_ver11,
        Round_Onnx_ver22,
        STFT_Onnx_ver17,
        SVMClassifier_OnnxML_ver1,
        SVMRegressor_OnnxML_ver1,
        Scaler_OnnxML_ver1,
        Scan_Onnx_ver8,
        Scan_Onnx_ver9,
        Scan_Onnx_ver11,
        Scan_Onnx_ver16,
        Scan_Onnx_ver19,
        Scan_Onnx_ver21,
        Scan_Onnx_ver23,
        Scan_Onnx_ver24,
        Scan_Onnx_ver25,
        Scatter_Onnx_ver9,
        Scatter_Onnx_ver11,
        ScatterElements_Onnx_ver11,
        ScatterElements_Onnx_ver13,
        ScatterElements_Onnx_ver16,
        ScatterElements_Onnx_ver18,
        ScatterND_Onnx_ver11,
        ScatterND_Onnx_ver13,
        ScatterND_Onnx_ver16,
        ScatterND_Onnx_ver18,
        Selu_Onnx_ver1,
        Selu_Onnx_ver6,
        Selu_Onnx_ver22,
        SequenceAt_Onnx_ver11,
        SequenceConstruct_Onnx_ver11,
        SequenceEmpty_Onnx_ver11,
        SequenceErase_Onnx_ver11,
        SequenceInsert_Onnx_ver11,
        SequenceLength_Onnx_ver11,
        SequenceMap_Onnx_ver17,
        Shape_Onnx_ver1,
        Shape_Onnx_ver13,
        Shape_Onnx_ver15,
        Shape_Onnx_ver19,
        Shape_Onnx_ver21,
        Shape_Onnx_ver23,
        Shape_Onnx_ver24,
        Shape_Onnx_ver25,
        Shrink_Onnx_ver9,
        Sigmoid_Onnx_ver1,
        Sigmoid_Onnx_ver6,
        Sigmoid_Onnx_ver13,
        Sign_Onnx_ver9,
        Sign_Onnx_ver13,
        Sin_Onnx_ver7,
        Sin_Onnx_ver22,
        Sinh_Onnx_ver9,
        Sinh_Onnx_ver22,
        Size_Onnx_ver1,
        Size_Onnx_ver13,
        Size_Onnx_ver19,
        Size_Onnx_ver21,
        Size_Onnx_ver23,
        Size_Onnx_ver24,
        Size_Onnx_ver25,
        Slice_Onnx_ver1,
        Slice_Onnx_ver10,
        Slice_Onnx_ver11,
        Slice_Onnx_ver13,
        Softmax_Onnx_ver1,
        Softmax_Onnx_ver11,
        Softmax_Onnx_ver13,
        SoftmaxCrossEntropyLoss_Onnx_ver12,
        SoftmaxCrossEntropyLoss_Onnx_ver13,
        Softplus_Onnx_ver1,
        Softplus_Onnx_ver22,
        Softsign_Onnx_ver1,
        Softsign_Onnx_ver22,
        SpaceToDepth_Onnx_ver1,
        SpaceToDepth_Onnx_ver13,
        Split_Onnx_ver1,
        Split_Onnx_ver2,
        Split_Onnx_ver11,
        Split_Onnx_ver13,
        Split_Onnx_ver18,
        SplitToSequence_Onnx_ver11,
        SplitToSequence_Onnx_ver24,
        Sqrt_Onnx_ver1,
        Sqrt_Onnx_ver6,
        Sqrt_Onnx_ver13,
        Squeeze_Onnx_ver1,
        Squeeze_Onnx_ver11,
        Squeeze_Onnx_ver13,
        Squeeze_Onnx_ver21,
        Squeeze_Onnx_ver23,
        Squeeze_Onnx_ver24,
        Squeeze_Onnx_ver25,
        StringConcat_Onnx_ver20,
        StringNormalizer_Onnx_ver10,
        StringSplit_Onnx_ver20,
        Sub_Onnx_ver1,
        Sub_Onnx_ver6,
        Sub_Onnx_ver7,
        Sub_Onnx_ver13,
        Sub_Onnx_ver14,
        Sum_Onnx_ver1,
        Sum_Onnx_ver6,
        Sum_Onnx_ver8,
        Sum_Onnx_ver13,
        Swish_Onnx_ver24,
        Tan_Onnx_ver7,
        Tan_Onnx_ver22,
        Tanh_Onnx_ver1,
        Tanh_Onnx_ver6,
        Tanh_Onnx_ver13,
        TensorScatter_Onnx_ver24,
        TfIdfVectorizer_Onnx_ver9,
        ThresholdedRelu_Onnx_ver10,
        ThresholdedRelu_Onnx_ver22,
        Tile_Onnx_ver1,
        Tile_Onnx_ver6,
        Tile_Onnx_ver13,
        TopK_Onnx_ver1,
        TopK_Onnx_ver10,
        TopK_Onnx_ver11,
        TopK_Onnx_ver24,
        Transpose_Onnx_ver1,
        Transpose_Onnx_ver13,
        Transpose_Onnx_ver21,
        Transpose_Onnx_ver23,
        Transpose_Onnx_ver24,
        Transpose_Onnx_ver25,
        TreeEnsemble_OnnxML_ver5,
        TreeEnsembleClassifier_OnnxML_ver1,
        TreeEnsembleClassifier_OnnxML_ver3,
        TreeEnsembleClassifier_OnnxML_ver5,
        TreeEnsembleRegressor_OnnxML_ver1,
        TreeEnsembleRegressor_OnnxML_ver3,
        TreeEnsembleRegressor_OnnxML_ver5,
        Trilu_Onnx_ver14,
        Unique_Onnx_ver11,
        Unsqueeze_Onnx_ver1,
        Unsqueeze_Onnx_ver11,
        Unsqueeze_Onnx_ver13,
        Unsqueeze_Onnx_ver21,
        Unsqueeze_Onnx_ver23,
        Unsqueeze_Onnx_ver24,
        Unsqueeze_Onnx_ver25,
        Upsample_Onnx_ver1,
        Upsample_Onnx_ver7,
        Upsample_Onnx_ver9,
        Upsample_Onnx_ver10,
        Where_Onnx_ver9,
        Where_Onnx_ver16,
        Xor_Onnx_ver1,
        Xor_Onnx_ver7,
        ZipMap_OnnxML_ver1,
    };

    /** 全部算子名（去重，按首次出现顺序）。 */
    public static final String[] OPERATORS = {

        "Abs",
        "Acos",
        "Acosh",
        "Add",
        "AffineGrid",
        "And",
        "ArgMax",
        "ArgMin",
        "ArrayFeatureExtractor",
        "Asin",
        "Asinh",
        "Atan",
        "Atanh",
        "Attention",
        "AveragePool",
        "BatchNormalization",
        "Bernoulli",
        "Binarizer",
        "BitCast",
        "BitShift",
        "BitwiseAnd",
        "BitwiseNot",
        "BitwiseOr",
        "BitwiseXor",
        "BlackmanWindow",
        "Cast",
        "CastLike",
        "CastMap",
        "CategoryMapper",
        "CausalConvWithState",
        "Ceil",
        "Celu",
        "CenterCropPad",
        "Clip",
        "Col2Im",
        "Compress",
        "Concat",
        "ConcatFromSequence",
        "Constant",
        "ConstantOfShape",
        "Conv",
        "ConvInteger",
        "ConvTranspose",
        "Cos",
        "Cosh",
        "CumProd",
        "CumSum",
        "DFT",
        "DeformConv",
        "DepthToSpace",
        "DequantizeLinear",
        "Det",
        "DictVectorizer",
        "Div",
        "Dropout",
        "DynamicQuantizeLinear",
        "Einsum",
        "Elu",
        "Equal",
        "Erf",
        "Exp",
        "Expand",
        "EyeLike",
        "FeatureVectorizer",
        "Flatten",
        "Floor",
        "GRU",
        "Gather",
        "GatherElements",
        "GatherND",
        "Gelu",
        "Gemm",
        "GlobalAveragePool",
        "GlobalLpPool",
        "GlobalMaxPool",
        "Greater",
        "GreaterOrEqual",
        "GridSample",
        "GroupNormalization",
        "HammingWindow",
        "HannWindow",
        "HardSigmoid",
        "HardSwish",
        "Hardmax",
        "Identity",
        "If",
        "ImageDecoder",
        "Imputer",
        "InstanceNormalization",
        "IsInf",
        "IsNaN",
        "LRN",
        "LSTM",
        "LabelEncoder",
        "LayerNormalization",
        "LeakyRelu",
        "Less",
        "LessOrEqual",
        "LinearAttention",
        "LinearClassifier",
        "LinearRegressor",
        "Log",
        "LogSoftmax",
        "Loop",
        "LpNormalization",
        "LpPool",
        "MatMul",
        "MatMulInteger",
        "Max",
        "MaxPool",
        "MaxRoiPool",
        "MaxUnpool",
        "Mean",
        "MeanVarianceNormalization",
        "MelWeightMatrix",
        "Min",
        "Mish",
        "Mod",
        "Mul",
        "Multinomial",
        "Neg",
        "NegativeLogLikelihoodLoss",
        "NonMaxSuppression",
        "NonZero",
        "Normalizer",
        "Not",
        "OneHot",
        "OneHotEncoder",
        "Optional",
        "OptionalGetElement",
        "OptionalHasElement",
        "Or",
        "PRelu",
        "Pad",
        "Pow",
        "QLinearConv",
        "QLinearMatMul",
        "QuantizeLinear",
        "RMSNormalization",
        "RNN",
        "RandomNormal",
        "RandomNormalLike",
        "RandomUniform",
        "RandomUniformLike",
        "Range",
        "Reciprocal",
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceMax",
        "ReduceMean",
        "ReduceMin",
        "ReduceProd",
        "ReduceSum",
        "ReduceSumSquare",
        "RegexFullMatch",
        "Relu",
        "Reshape",
        "Resize",
        "ReverseSequence",
        "RoiAlign",
        "RotaryEmbedding",
        "Round",
        "STFT",
        "SVMClassifier",
        "SVMRegressor",
        "Scaler",
        "Scan",
        "Scatter",
        "ScatterElements",
        "ScatterND",
        "Selu",
        "SequenceAt",
        "SequenceConstruct",
        "SequenceEmpty",
        "SequenceErase",
        "SequenceInsert",
        "SequenceLength",
        "SequenceMap",
        "Shape",
        "Shrink",
        "Sigmoid",
        "Sign",
        "Sin",
        "Sinh",
        "Size",
        "Slice",
        "Softmax",
        "SoftmaxCrossEntropyLoss",
        "Softplus",
        "Softsign",
        "SpaceToDepth",
        "Split",
        "SplitToSequence",
        "Sqrt",
        "Squeeze",
        "StringConcat",
        "StringNormalizer",
        "StringSplit",
        "Sub",
        "Sum",
        "Swish",
        "Tan",
        "Tanh",
        "TensorScatter",
        "TfIdfVectorizer",
        "ThresholdedRelu",
        "Tile",
        "TopK",
        "Transpose",
        "TreeEnsemble",
        "TreeEnsembleClassifier",
        "TreeEnsembleRegressor",
        "Trilu",
        "Unique",
        "Unsqueeze",
        "Upsample",
        "Where",
        "Xor",
        "ZipMap",
    };

    // ---------------------------------------------------------------
    // OpSet 聚合类（opset 级别的元数据注册入口）
    // ---------------------------------------------------------------

    public static final Class<?> OpSet_OnnxML_ver1 = org.bytedeco.onnx.OpSet_OnnxML_ver1.class;
    public static final Class<?> OpSet_OnnxTraining_ver1 = org.bytedeco.onnx.OpSet_OnnxTraining_ver1.class;
    public static final Class<?> OpSet_Onnx_ver1 = org.bytedeco.onnx.OpSet_Onnx_ver1.class;
    public static final Class<?> OpSet_OnnxML_ver2 = org.bytedeco.onnx.OpSet_OnnxML_ver2.class;
    public static final Class<?> OpSet_Onnx_ver2 = org.bytedeco.onnx.OpSet_Onnx_ver2.class;
    public static final Class<?> OpSet_OnnxML_ver3 = org.bytedeco.onnx.OpSet_OnnxML_ver3.class;
    public static final Class<?> OpSet_Onnx_ver3 = org.bytedeco.onnx.OpSet_Onnx_ver3.class;
    public static final Class<?> OpSet_OnnxML_ver4 = org.bytedeco.onnx.OpSet_OnnxML_ver4.class;
    public static final Class<?> OpSet_Onnx_ver4 = org.bytedeco.onnx.OpSet_Onnx_ver4.class;
    public static final Class<?> OpSet_OnnxML_ver5 = org.bytedeco.onnx.OpSet_OnnxML_ver5.class;
    public static final Class<?> OpSet_Onnx_ver5 = org.bytedeco.onnx.OpSet_Onnx_ver5.class;
    public static final Class<?> OpSet_Onnx_ver6 = org.bytedeco.onnx.OpSet_Onnx_ver6.class;
    public static final Class<?> OpSet_Onnx_ver7 = org.bytedeco.onnx.OpSet_Onnx_ver7.class;
    public static final Class<?> OpSet_Onnx_ver8 = org.bytedeco.onnx.OpSet_Onnx_ver8.class;
    public static final Class<?> OpSet_Onnx_ver9 = org.bytedeco.onnx.OpSet_Onnx_ver9.class;
    public static final Class<?> OpSet_Onnx_ver10 = org.bytedeco.onnx.OpSet_Onnx_ver10.class;
    public static final Class<?> OpSet_Onnx_ver11 = org.bytedeco.onnx.OpSet_Onnx_ver11.class;
    public static final Class<?> OpSet_Onnx_ver12 = org.bytedeco.onnx.OpSet_Onnx_ver12.class;
    public static final Class<?> OpSet_Onnx_ver13 = org.bytedeco.onnx.OpSet_Onnx_ver13.class;
    public static final Class<?> OpSet_Onnx_ver14 = org.bytedeco.onnx.OpSet_Onnx_ver14.class;
    public static final Class<?> OpSet_Onnx_ver15 = org.bytedeco.onnx.OpSet_Onnx_ver15.class;
    public static final Class<?> OpSet_Onnx_ver16 = org.bytedeco.onnx.OpSet_Onnx_ver16.class;
    public static final Class<?> OpSet_Onnx_ver17 = org.bytedeco.onnx.OpSet_Onnx_ver17.class;
    public static final Class<?> OpSet_Onnx_ver18 = org.bytedeco.onnx.OpSet_Onnx_ver18.class;
    public static final Class<?> OpSet_Onnx_ver19 = org.bytedeco.onnx.OpSet_Onnx_ver19.class;
    public static final Class<?> OpSet_Onnx_ver20 = org.bytedeco.onnx.OpSet_Onnx_ver20.class;
    public static final Class<?> OpSet_Onnx_ver21 = org.bytedeco.onnx.OpSet_Onnx_ver21.class;
    public static final Class<?> OpSet_Onnx_ver22 = org.bytedeco.onnx.OpSet_Onnx_ver22.class;
    public static final Class<?> OpSet_Onnx_ver23 = org.bytedeco.onnx.OpSet_Onnx_ver23.class;
    public static final Class<?> OpSet_Onnx_ver24 = org.bytedeco.onnx.OpSet_Onnx_ver24.class;
    public static final Class<?> OpSet_Onnx_ver25 = org.bytedeco.onnx.OpSet_Onnx_ver25.class;
    public static final Class<?> OpSet_Onnx_ver26 = org.bytedeco.onnx.OpSet_Onnx_ver26.class;
    public static final Class<?> OpSet_Onnx_ver27 = org.bytedeco.onnx.OpSet_Onnx_ver27.class;

    /** 全部 OpSet 聚合类。 */
    public static final Class<?>[] ALL_OPSETS = {

        OpSet_OnnxML_ver1,
        OpSet_OnnxTraining_ver1,
        OpSet_Onnx_ver1,
        OpSet_OnnxML_ver2,
        OpSet_Onnx_ver2,
        OpSet_OnnxML_ver3,
        OpSet_Onnx_ver3,
        OpSet_OnnxML_ver4,
        OpSet_Onnx_ver4,
        OpSet_OnnxML_ver5,
        OpSet_Onnx_ver5,
        OpSet_Onnx_ver6,
        OpSet_Onnx_ver7,
        OpSet_Onnx_ver8,
        OpSet_Onnx_ver9,
        OpSet_Onnx_ver10,
        OpSet_Onnx_ver11,
        OpSet_Onnx_ver12,
        OpSet_Onnx_ver13,
        OpSet_Onnx_ver14,
        OpSet_Onnx_ver15,
        OpSet_Onnx_ver16,
        OpSet_Onnx_ver17,
        OpSet_Onnx_ver18,
        OpSet_Onnx_ver19,
        OpSet_Onnx_ver20,
        OpSet_Onnx_ver21,
        OpSet_Onnx_ver22,
        OpSet_Onnx_ver23,
        OpSet_Onnx_ver24,
        OpSet_Onnx_ver25,
        OpSet_Onnx_ver26,
        OpSet_Onnx_ver27,
    };

    private ONNXSchemaGlueClasses() { }

    /**
     * 加载全部算子 schema 到原生注册表。
     *
     * <p>做法：遍历 {@link #ALL} 里的每个类字面量，调用
     * {@link Class#forName(String, boolean, ClassLoader)} 触发其静态初始化。
     * 这些 {@code @Opaque} 胶水类的静态初始化块会在原生侧注册对应版本的
     * {@code onnx::OpSchema}。</p>
     *
     * <p>幂等：重复调用只会重复加载已初始化的类（不产生副作用）。</p>
     *
     * @return 成功加载的类数
     */
    public static int loadAll() {
        int ok = 0;
        for (Class<?> c : ALL) {
            ok += initQuietly(c);
        }
        for (Class<?> c : ALL_OPSETS) {
            ok += initQuietly(c);
        }
        return ok;
    }

    private static int initQuietly(Class<?> c) {
        try {
            Class.forName(c.getName(), true, c.getClassLoader());
            return 1;
        } catch (Throwable t) {
            System.err.println("[ONNX schema 胶水类] 加载 " + c.getName()
                    + " 失败: " + t);
            return 0;
        }
    }

    /**
     * 校验「本清单」与「原生注册表」是否一致。
     *
     * <p>用来确认全部形态确实都注册进去了，且没有算子被漏掉。</p>
     *
     * @return 中文报告
     */
    public static String verifyAgainstRegistry() {
        StringBuilder sb = new StringBuilder();
        int loaded = loadAll();
        sb.append("\n============ ONNX 算子胶水类覆盖校验 ============\n");
        sb.append("清单内胶水类   : ").append(ALL.length).append('\n');
        sb.append("OpSet 聚合类   : ").append(ALL_OPSETS.length).append('\n');
        sb.append("preset 全部类  : ").append(TOTAL_ALL_CLASSES).append('\n');
        sb.append("成功加载       : ").append(loaded).append('\n');
        sb.append("不同算子数     : ").append(OPERATORS.length).append('\n');
        ONNXSchemaRegistry reg = ONNXSchemaRegistry.getInstance();
        java.util.List<ONNXOpSchema> live = reg.listAllOperators();
        sb.append("注册表算子数   : ").append(live.size()).append('\n');
        java.util.Set<String> liveNames = new java.util.LinkedHashSet<>();
        for (ONNXOpSchema s : live) {
            liveNames.add(s.getName());
        }
        java.util.Set<String> listed = new java.util.LinkedHashSet<>();
        for (String s : OPERATORS) {
            listed.add(s);
        }
        java.util.List<String> missing = new java.util.ArrayList<>();
        for (String s : listed) {
            if (!liveNames.contains(s)) {
                missing.add(s);
            }
        }
        sb.append("清单里有但注册表没有 : ").append(missing.size()).append('\n');
        if (!missing.isEmpty()) {
            sb.append("   ").append(missing).append('\n');
        }
        sb.append(missing.isEmpty() ? "结论：全部算子均已注册。\n"
                                    : "结论：存在未注册的算子。\n");
        sb.append("============================================\n");
        return sb.toString();
    }
}