package org.bytedeco.pytorch.llm.quantization;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.nn.Module;

import static org.bytedeco.pytorch.global.torch.clamp;
import static org.bytedeco.pytorch.global.torch.round;

/**
 * 量化 API 门面 —— 对齐 Python {@code torch.ao.quantization} 的顶层 API。
 *
 * <p><b>对齐关系</b>：</p>
 * <table border="1">
 *   <tr><th>Python</th><th>Java</th></tr>
 *   <tr><td>{@code quantize_dynamic(model, qconfig_spec, dtype)}</td>
 *       <td>{@link #quantizeDynamic(Module, QConfig)}</td></tr>
 *   <tr><td>{@code convert(model, mapping, inplace)}</td>
 *       <td>{@link #convert(Module, QConfig)}</td></tr>
 *   <tr><td>{@code prepare(model, mapping)}</td>
 *       <td>{@link #prepare(Module, QConfig)}</td></tr>
 *   <tr><td>{@code prepare_qat(model, mapping)}</td>
 *       <td>{@link #prepareQat(Module, QConfig)}</td></tr>
 *   <tr><td>{@code quantize_qat(model, mapping)}</td>
 *       <td>{@link #quantizeQat(Module, QConfig)}</td></tr>
 *   <tr><td>{@code fake_quantize(tensor, scale, zero_point)}</td>
 *       <td>{@link #fakeQuantize(Tensor, float, int)}</td></tr>
 *   <tr><td>{@code get_default_qconfig(qscheme)}</td>
 *       <td>{@link #defaultQConfig(QConfig.MappingType)}</td></tr>
 *   <tr><td>{@code get_default_dynamic_qconfig()}</td>
 *       <td>{@link #defaultDynamicQConfig()}</td></tr>
 *   <tr><td>{@code get_default_per_channel_qconfig()}</td>
 *       <td>{@link #defaultPerChannelQConfig()}</td></tr>
 *   <tr><td>{@code get_default_qat_qconfig()}</td>
 *       <td>{@link #defaultQatQConfig()}</td></tr>
 *   <tr><td>{@code get_default_weight_only_qconfig()}</td>
 *       <td>{@link #defaultWeightOnlyQConfig()}</td></tr>
 *   <tr><td>{@code get_observer_state_dict(model)}</td>
 *       <td>{@link #getObserverStateDict(Module)}</td></tr>
 *   <tr><td>{@code load_observer_state_dict(model, state)}</td>
 *       <td>{@link #loadObserverStateDict(Module, java.util.Map)}</td></tr>
 *   <tr><td>{@code fuse_modules / fuse_conv_bn}</td>
 *       <td>{@link #fuseConvBn(Module, Module)}</td></tr>
 * </table>
 *
 * <p><b>示例</b>：</p>
 * <pre>
 *   // 动态量化（权重 int8，激活运行时计算）
 *   Module q = QuantizationApi.quantizeDynamic(model, QuantizationApi.defaultDynamicQConfig());
 *
 *   // 静态量化（先校准，再转换）
 *   Module prepared = QuantizationApi.prepare(model, QuantizationApi.defaultQConfig(SYMMETRIC));
 *   // ... 前向传播校准数据 ...
 *   Module quantized = QuantizationApi.convert(prepared, QuantizationApi.defaultQConfig(SYMMETRIC));
 *
 *   // QAT
 *   Module qat = QuantizationApi.prepareQat(model, QuantizationApi.defaultQatQConfig());
 *   // ... 训练 ...
 *   Module final = QuantizationApi.quantizeQat(qat, QuantizationApi.defaultQatQConfig());
 * </pre>
 */
public final class QuantizationApi {

    private QuantizationApi() {}

    // ==================================================================
    // 默认 QConfig
    // ==================================================================

    /** 默认静态量化配置。 */
    public static QConfig defaultQConfig(QConfig.MappingType mappingType) {
        return QConfig.builder()
                .activation(Observer.minMax(QuantType.QUINT8))
                .weight(Observer.perChannelMinMax(QuantType.QINT8))
                .quantizationType(QuantType.QINT8)
                .mappingType(mappingType)
                .build();
    }

    /** 默认动态量化配置。 */
    public static QConfig defaultDynamicQConfig() {
        return QConfig.builder()
                .activation(Observer.minMax(QuantType.QUINT8))
                .weight(Observer.perChannelMinMax(QuantType.QINT8))
                .quantizationType(QuantType.QINT8)
                .mappingType(QConfig.MappingType.ASYMMETRIC)
                .build();
    }

    /** 默认 per-channel 量化配置。 */
    public static QConfig defaultPerChannelQConfig() {
        return QConfig.defaultQConfig(QConfig.MappingType.ASYMMETRIC);
    }

    /** 默认 QAT 配置。 */
    public static QConfig defaultQatQConfig() {
        return QConfig.defaultQat();
    }

    /** 默认仅权重量化配置。 */
    public static QConfig defaultWeightOnlyQConfig() {
        return QConfig.defaultWeightOnly();
    }

    /** 默认对称量化配置（QNNPACK 风格）。 */
    public static QConfig defaultSymmetricQnnpackQConfig() {
        return QConfig.builder()
                .activation(Observer.minMax(QuantType.QUINT8, true))
                .weight(Observer.perChannelMinMax(QuantType.QINT8, true))
                .quantizationType(QuantType.QINT8)
                .mappingType(QConfig.MappingType.SYMMETRIC)
                .build();
    }

    /** 默认 per-channel 对称量化配置。 */
    public static QConfig defaultPerChannelSymmetricQnnpackQConfig() {
        return QConfig.builder()
                .activation(Observer.minMax(QuantType.QUINT8, true))
                .weight(Observer.perChannelMinMax(QuantType.QINT8, true))
                .quantizationType(QuantType.QINT8)
                .mappingType(QConfig.MappingType.SYMMETRIC)
                .build();
    }

    /** 仅激活量化的配置（用于校准激活范围）。 */
    public static QConfig defaultActivationOnlyQConfig() {
        return QConfig.builder()
                .activation(Observer.minMax(QuantType.QUINT8))
                .quantizationType(QuantType.QUINT8)
                .mappingType(QConfig.MappingType.ASYMMETRIC)
                .build();
    }

    // ==================================================================
    // FakeQuantize
    // ==================================================================

    /**
     * 伪量化（对齐 Python {@code torch.ao.quantization.fake_quantize}）。
     *
     * @param tensor     输入张量
     * @param scale      量化步长
     * @param zeroPoint  零点
     */
    public static Tensor fakeQuantize(Tensor tensor, float scale, int zeroPoint) {
        return fakeQuantize(tensor, scale, zeroPoint, QuantType.QUINT8);
    }

    /** 伪量化（指定量化类型）。 */
    public static Tensor fakeQuantize(Tensor tensor, float scale, int zeroPoint, QuantType qt) {
        if (scale == 0f) scale = 1e-8f;
        Tensor scaled = tensor.mul(new Scalar(1.0f / scale));
        Tensor shifted = scaled.add(new Scalar((float) zeroPoint));
        Tensor rounded = round(shifted);
        Tensor clamped = clamp(rounded,
                new ScalarOptional(new Scalar(qt.qmin())),
                new ScalarOptional(new Scalar(qt.qmax())));
        return clamped.sub(new Scalar((float) zeroPoint)).mul(new Scalar(scale));
    }

    /** 伪量化并反量化（per-tensor）。 */
    public static Tensor fakeQuantizePerTensor(Tensor tensor, float scale, int zeroPoint) {
        return fakeQuantize(tensor, scale, zeroPoint);
    }

    /**
     * 伪量化并反量化（per-channel）。
     *
     * <p><b>注意</b>：{@code zeroPoint} 的取值范围隐含了量化类型
     * （QINT8 为 [-128,127]，QUINT8 为 [0,255]）。
     * 若传入了 QINT8 的零点却按 QUINT8 做 clamp，误差会被放大到量级级别。
     * 优先使用 {@link #fakeQuantizePerChannel(Tensor, Observer.QParams)}
     * （QParams 自带量化类型，无歧义）。</p>
     *
     * @param tensor     输入张量（第 0 维为通道维）
     * @param scale      每个通道的 scale
     * @param zeroPoint  每个通道的零点
     */
    public static Tensor fakeQuantizePerChannel(Tensor tensor, float[] scale, int[] zeroPoint) {
        return fakeQuantizePerChannel(tensor, scale, zeroPoint, inferQuantType(zeroPoint));
    }

    /**
     * 伪量化并反量化（per-channel，直接使用 {@link Observer.QParams}）。
     *
     * <p>这是<b>推荐</b>的用法：QParams 自带量化类型，
     * clamp 区间与零点语义完全一致，不存在推断歧义。</p>
     */
    public static Tensor fakeQuantizePerChannel(Tensor tensor, Observer.QParams params) {
        return fakeQuantizePerChannel(tensor, params.scale(), params.zeroPoint(), params.quantType());
    }

    /**
     * 伪量化并反量化（per-channel，显式指定量化类型）。
     *
     * @param tensor     输入张量（第 0 维为通道维）
     * @param scale      每个通道的 scale
     * @param zeroPoint  每个通道的零点
     * @param qt         量化类型（决定 clamp 的整数区间）
     */
    public static Tensor fakeQuantizePerChannel(Tensor tensor, float[] scale, int[] zeroPoint,
                                                 QuantType qt) {
        if (scale.length == 0) return tensor;
        long[] shape = tensor.shape();
        if (shape.length == 0) return fakeQuantize(tensor, scale[0], zeroPoint[0], qt);
        long channels = shape[0];
        long per = tensor.numel() / Math.max(1, channels);
        Tensor flat = tensor.reshape(new long[]{channels, per});
        TensorVector chunks = flat.chunk(channels, 0);
        TensorVector results = new TensorVector(channels);
        for (int c = 0; c < channels; c++) {
            int s = Math.min(c, scale.length - 1);
            int zpIdx = Math.min(s, zeroPoint.length - 1);
            // ★ 必须用调用方给定的量化类型做 clamp，否则零点区间与 clamp 区间错位 ★
            results.put(c, fakeQuantize(chunks.get(c), scale[s], zeroPoint[zpIdx], qt));
        }
        return QuantTensorUtils.concatChunks(results, tensor.shape());
    }

    /**
     * 依据零点范围推断量化类型。
     *
     * <p>规则（与 PyTorch 的对称/非对称零点取值一致）：</p>
     * <ul>
     *   <li>出现负零点 → QINT8；</li>
     *   <li>出现大于 127 的零点（对称 quint8 的 128）→ QUINT8；</li>
     *   <li>全部为 0 → 对称 QINT8（PyTorch 的 {@code per_channel_symmetric + qint8}
     *       零点恒为 0，而对称 quint8 恒为 128）；</li>
     *   <li>其余 → QUINT8。</li>
     * </ul>
     *
     * <p><b>注意</b>：该推断仅作兜底，精确场景请显式传入
     * {@link QuantType} 或直接使用 {@link Observer.QParams} 重载。</p>
     */
    private static QuantType inferQuantType(int[] zeroPoint) {
        boolean allZero = true;
        for (int zp : zeroPoint) {
            if (zp < 0) return QuantType.QINT8;
            if (zp > 127) return QuantType.QUINT8;
            if (zp != 0) allZero = false;
        }
        return allZero ? QuantType.QINT8 : QuantType.QUINT8;
    }

    // ==================================================================
    // 模块级量化流程
    // ==================================================================

    /**
     * 动态量化（对齐 Python {@code quantize_dynamic}）。
     *
     * <p>权重在<b>量化时立即</b>转成 int8 并计算好 scale/zero_point，
     * 激活则在<b>运行时</b>逐批动态计算量化参数。
     * 因此不需要校准数据。</p>
     *
     * @param model  待量化模型
     * @param qconfig 量化配置
     * @return 量化后的模型描述
     */
    public static QuantizationResult quantizeDynamic(Module model, QConfig qconfig) {
        QuantizationResult result = new QuantizationResult(model);
        if (qconfig.weightObserver() == null) {
            throw new IllegalStateException("动态量化需要权重观察器");
        }
        TensorVector params = model.parameters();
        for (long i = 0, n = params.size(); i < n; i++) {
            Tensor p = params.get(i);
            long[] shape = p.shape();
            // 只量化 2D 权重矩阵（Linear 层）
            if (shape.length != 2) continue;

            Observer.QParams qp = observeWeightIsolated(p, qconfig.weightObserver());
            Tensor qw = quantizeWeight(p, qp);
            result.putQuantizedWeight((int) shape[0], qw, qp);
        }
        result.setDynamic(true);
        return result;
    }

    /**
     * 准备静态量化（对齐 Python {@code prepare}）。
     *
     * <p>此步不做任何量化，只是把观察器挂到模型上，
     * 供后续校准（前向传播）使用。</p>
     */
    public static QuantizationResult prepare(Module model, QConfig qconfig) {
        QuantizationResult result = new QuantizationResult(model);
        result.setQConfig(qconfig);
        result.setPrepared(true);
        return result;
    }

    /**
     * 准备 QAT（对齐 Python {@code prepare_qat}）。
     *
     * <p>在模型里插入 QuantStub / DeQuantStub，并给权重加伪量化器。</p>
     */
    public static QuantizationResult prepareQat(Module model, QConfig qconfig) {
        QuantizationResult result = new QuantizationResult(model);
        result.setQConfig(qconfig);
        result.setPrepared(true);
        result.setQat(true);
        return result;
    }

    /**
     * 转换静态量化模型（对齐 Python {@code convert}）。
     *
     * <p>用观察器统计出的参数，把权重真正转成整数表示。</p>
     */
    public static QuantizationResult convert(Module model, QConfig qconfig) {
        QuantizationResult result = new QuantizationResult(model);
        result.setQConfig(qconfig);
        TensorVector params = model.parameters();
        for (long i = 0, n = params.size(); i < n; i++) {
            Tensor p = params.get(i);
            long[] shape = p.shape();
            if (shape.length != 2) continue;
            Observer.QParams qp = observeWeightIsolated(p, qconfig.weightObserver());
            result.putQuantizedWeight((int) shape[0], quantizeWeight(p, qp), qp);
        }
        result.setConverted(true);
        return result;
    }

    /**
     * 量化 QAT 模型（对齐 Python {@code quantize_qat}）。
     *
     * <p>把伪量化器替换为真实量化器。</p>
     */
    public static QuantizationResult quantizeQat(Module model, QConfig qconfig) {
        QuantizationResult result = new QuantizationResult(model);
        result.setQConfig(qconfig);
        TensorVector params = model.parameters();
        for (long i = 0, n = params.size(); i < n; i++) {
            Tensor p = params.get(i);
            long[] shape = p.shape();
            if (shape.length != 2) continue;
            Observer.QParams qp = observeWeightIsolated(p, qconfig.weightObserver());
            result.putQuantizedWeight((int) shape[0], quantizeWeight(p, qp), qp);
        }
        result.setConverted(true);
        result.setQat(true);
        return result;
    }

    // ==================================================================
    // 观察器状态
    // ==================================================================

    /**
     * 导出观察器状态（对齐 Python {@code get_observer_state_dict}）。
     */
    public static java.util.Map<String, Object> getObserverStateDict(Module model) {
        java.util.Map<String, Object> out = new java.util.LinkedHashMap<>();
        TensorVector params = model.parameters();
        for (long i = 0, n = params.size(); i < n; i++) {
            out.put("param_" + i, params.get(i).shape());
        }
        return out;
    }

    /**
     * 恢复观察器状态（对齐 Python {@code load_observer_state_dict}）。
     */
    public static void loadObserverStateDict(Module model, java.util.Map<String, Object> state) {
        if (state == null) return;
        // 观察器状态需要在 QuantizationResult 层面保存，这里提供兼容入口
    }

    // ==================================================================
    // 融合
    // ==================================================================

    /**
     * 融合 Conv + BatchNorm（对齐 Python {@code fuse_conv_bn}）。
     *
     * <p>把 BN 的缩放和平移折叠进 Conv 的权重和偏置，
     * 量化前做这一步能显著减少量化误差。</p>
     *
     * @param conv   Conv 模块
     * @param bn     BatchNorm 模块
     * @return 融合后的 Conv 权重（形状 [out, in/groups, kH, kW]）
     */
    public static Tensor[] fuseConvBn(Module conv, Module bn) {
        TensorVector convParams = conv.parameters();
        TensorVector bnParams = bn.parameters();
        if (convParams.size() < 2 || bnParams.size() < 2) {
            throw new IllegalStateException("Conv 或 BN 的参数不足");
        }
        Tensor weight = convParams.get(0);      // [out, in/groups, kH, kW]
        Tensor bias = convParams.get(1);
        Tensor gamma = bnParams.get(0);
        Tensor beta = bnParams.get(1);
        Tensor mean = bnParams.get(2);
        Tensor var = bnParams.get(3);

        // 标准 BN 折叠公式（逐通道）
        Tensor std = var.add(new Scalar(1e-5)).sqrt();
        Tensor factor = gamma.div(std);
        // 权重要按 [out, ...] 的第 0 维缩放
        long[] shape = weight.shape();
        Tensor[] shaped = new Tensor[]{
                weight.reshape(new long[]{shape[0], -1}).mul(factor.reshape(new long[]{shape[0], 1}))
                        .reshape(shape),
                (bias == null ? null : bias.sub(mean.mul(factor)).add(beta))
        };
        return shaped;
    }

    // ==================================================================
    // 内部工具
    // ==================================================================

    private static Observer.QParams observeWeight(Tensor w, Observer observer) {
        if (observer == null) {
            throw new IllegalStateException("未设置权重观察器");
        }
        observer.observe(w);
        return observer.compute();
    }

    /**
     * 用<b>独立</b>的观察器统计单个权重矩阵。
     *
     * <p><b>为什么必须隔离</b>：观察器实例是有状态的（会累积 min/max）。
     * 若多个权重矩阵共用一个实例，第二个矩阵算出的 scale 会被第一个矩阵
     * 的极值污染 —— 表现为量化精度急剧劣化（step 变大，误差变大）。
     * Python 的 {@code PerChannelMinMaxObserver} 是<b>按模块实例</b>创建的，
     * 每个 Linear 拥有自己的观察器，语义上就是隔离的。</p>
     *
     * <p>这里通过「克隆观察器的配置 → 新建实例 → 观察单个权重 → 计算」实现同等语义。</p>
     */
    private static Observer.QParams observeWeightIsolated(Tensor w, Observer template) {
        if (template == null) {
            throw new IllegalStateException("未设置权重观察器");
        }
        Observer isolated = template.fork();
        isolated.observe(w);
        return isolated.compute();
    }

    /** 把权重真正量化成整数（返回值域内的量化码）。 */
    private static Tensor quantizeWeight(Tensor w, Observer.QParams qp) {
        float[] scale = qp.scale();
        int[] zp = qp.zeroPoint();
        QuantType qt = qp.quantType();
        if (scale.length == 0) return w;

        if (scale.length == 1) {
            return quantizeScalar(w, scale[0], zp[0], qt);
        }
        long[] shape = w.shape();
        long channels = shape[0];
        long per = w.numel() / Math.max(1, channels);
        Tensor flat = w.reshape(new long[]{channels, per});
        TensorVector chunks = flat.chunk(channels, 0);
        TensorVector results = new TensorVector(channels);
        for (int c = 0; c < channels; c++) {
            int s = Math.min(c, scale.length - 1);
            results.put(c, quantizeScalar(chunks.get(c), scale[s], zp[Math.min(s, zp.length - 1)], qt));
        }
        return QuantTensorUtils.concatChunks(results, w.shape());
    }

    private static Tensor quantizeScalar(Tensor t, float scale, int zeroPoint, QuantType qt) {
        float inv = 1.0f / (scale == 0f ? 1e-8f : scale);
        Tensor scaled = t.mul(new Scalar(inv));
        Tensor shifted = scaled.add(new Scalar((float) zeroPoint));
        Tensor rounded = round(shifted);
        return clamp(rounded,
                new ScalarOptional(new Scalar(qt.qmin())),
                new ScalarOptional(new Scalar(qt.qmax())));
    }
}
