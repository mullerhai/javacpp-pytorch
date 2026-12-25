package org.bytedeco.pytorch.llm.quantization;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/**
 * 量化配置（对齐 Python {@code torch.ao.quantization.QConfig}）。
 *
 * <p>Python 侧定义：</p>
 * <pre>
 *   QConfig(activation, weight, quantization_type, mapping_type, observe_dtype)
 *   activation      → 激活的 observer 或 fake_quantize
 *   weight          → 权重的 observer 或 fake_quantize
 *   quantization_type → QuantType.QINT8 / QUINT8
 *   mapping_type    → MappingType.SYMMETRIC / ASYMMETRIC
 *   observe_dtype   → 观察时的数据精度
 * </pre>
 *
 * <p>本 Java 实现用强类型替代 Python 的「一个字段既可以是 observer 又可以是
 * fake_quantize」的鸭子类型做法：</p>
 * <ul>
 *   <li>{@link #activationObserver} / {@link #weightObserver} → 观察器；</li>
 *   <li>{@link #activationFakeQuantize} / {@link #weightFakeQuantize} → 伪量化器。</li>
 * </ul>
 * <p>对应关系由 {@link #hasActivationFakeQuant()} / {@link #hasWeightFakeQuant()} 判定。</p>
 */
public class QConfig {

    /** 映射类型（对齐 Python {@code MappingType}）。 */
    public enum MappingType {
        /** 对称量化：zero_point 固定为 0。 */
        SYMMETRIC("symmetric"),
        /** 非对称量化：zero_point 可变。 */
        ASYMMETRIC("asymmetric");

        private final String key;
        MappingType(String key) { this.key = key; }
        public String key() { return key; }
        @Override public String toString() { return key; }
    }

    private final Observer activationObserver;
    private final Observer weightObserver;
    private final FakeQuantize activationFakeQuantize;
    private final FakeQuantize weightFakeQuantize;
    private final QuantType quantizationType;
    private final MappingType mappingType;

    private QConfig(Builder b) {
        this.activationObserver = b.activationObserver;
        this.weightObserver = b.weightObserver;
        this.activationFakeQuantize = b.activationFakeQuantize;
        this.weightFakeQuantize = b.weightFakeQuantize;
        this.quantizationType = b.quantizationType;
        this.mappingType = b.mappingType;
    }

    // ------------------------------------------------------------------
    // 工厂
    // ------------------------------------------------------------------

    /**
     * 默认量化配置（对齐 Python {@code torch.ao.quantization.default_qconfig}）。
     *
     * @param mappingType 映射类型（对称 / 非对称）
     */
    public static QConfig defaultQConfig(MappingType mappingType) {
        return builder()
                .activation(Observer.minMax(QuantType.QUINT8))
                .weight(Observer.perChannelMinMax(QuantType.QINT8))
                .quantizationType(QuantType.QINT8)
                .mappingType(mappingType)
                .build();
    }

    /** 默认 per-tensor 动态量化配置。 */
    public static QConfig defaultDynamic() {
        return builder()
                .activation(Observer.minMax(QuantType.QUINT8))
                .weight(Observer.perChannelMinMax(QuantType.QINT8))
                .quantizationType(QuantType.QINT8)
                .mappingType(MappingType.ASYMMETRIC)
                .build();
    }

    /** 默认 per-tensor 静态量化配置。 */
    public static QConfig defaultStatic() {
        return builder()
                .activation(Observer.minMax(QuantType.QUINT8))
                .weight(Observer.perChannelMinMax(QuantType.QINT8))
                .quantizationType(QuantType.QINT8)
                .mappingType(MappingType.ASYMMETRIC)
                .build();
    }

    /** 默认 QAT 配置（激活与权重都带 fake_quantize）。 */
    public static QConfig defaultQat() {
        return builder()
                .activationFakeQuantize(new FakeQuantize(Observer.minMax(QuantType.QUINT8)))
                .weightFakeQuantize(new FakeQuantize(Observer.perChannelMinMax(QuantType.QINT8)))
                .quantizationType(QuantType.QINT8)
                .mappingType(MappingType.ASYMMETRIC)
                .build();
    }

    /** 默认 per-channel 配置。 */
    public static QConfig defaultPerChannel() {
        return builder()
                .activation(Observer.minMax(QuantType.QUINT8))
                .weight(Observer.perChannelMinMax(QuantType.QINT8))
                .quantizationType(QuantType.QINT8)
                .mappingType(MappingType.ASYMMETRIC)
                .build();
    }

    /** 仅权重量化（weight-only）的配置。 */
    public static QConfig defaultWeightOnly() {
        return builder()
                .weight(Observer.perChannelMinMax(QuantType.QINT8))
                .quantizationType(QuantType.QINT8)
                .mappingType(MappingType.SYMMETRIC)
                .build();
    }

    /** 构建器。 */
    public static Builder builder() { return new Builder(); }

    // ------------------------------------------------------------------
    // 访问器
    // ------------------------------------------------------------------

    public Observer activationObserver() { return activationObserver; }
    public Observer weightObserver() { return weightObserver; }
    public FakeQuantize activationFakeQuantize() { return activationFakeQuantize; }
    public FakeQuantize weightFakeQuantize() { return weightFakeQuantize; }
    public QuantType quantizationType() { return quantizationType; }
    public MappingType mappingType() { return mappingType; }

    public boolean hasActivationFakeQuant() { return activationFakeQuantize != null; }
    public boolean hasWeightFakeQuant() { return weightFakeQuantize != null; }

    /** 是否为对称量化。 */
    public boolean isSymmetric() { return mappingType == MappingType.SYMMETRIC; }

    /** 导出为可序列化的 map（便于保存 checkpoint）。 */
    public Map<String, Object> toMap() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("quantization_type", quantizationType.key());
        m.put("mapping_type", mappingType.key());
        m.put("activation_observer", activationObserver == null ? null : activationObserver.name());
        m.put("weight_observer", weightObserver == null ? null : weightObserver.name());
        m.put("activation_fake_quant", activationFakeQuantize != null);
        m.put("weight_fake_quant", weightFakeQuantize != null);
        return m;
    }

    @Override public String toString() {
        return "QConfig" + toMap();
    }

    // ------------------------------------------------------------------
    // Builder
    // ------------------------------------------------------------------

    /** QConfig 构建器。 */
    public static class Builder {
        private Observer activationObserver;
        private Observer weightObserver;
        private FakeQuantize activationFakeQuantize;
        private FakeQuantize weightFakeQuantize;
        private QuantType quantizationType = QuantType.QINT8;
        private MappingType mappingType = MappingType.ASYMMETRIC;

        public Builder activation(Observer o) { this.activationObserver = o; return this; }
        public Builder weight(Observer o) { this.weightObserver = o; return this; }
        public Builder activationFakeQuantize(FakeQuantize f) { this.activationFakeQuantize = f; return this; }
        public Builder weightFakeQuantize(FakeQuantize f) { this.weightFakeQuantize = f; return this; }
        public Builder quantizationType(QuantType t) { this.quantizationType = Objects.requireNonNull(t); return this; }
        public Builder mappingType(MappingType t) { this.mappingType = Objects.requireNonNull(t); return this; }

        /** 对称 / 非对称快捷设置。 */
        public Builder symmetric(boolean symmetric) {
            this.mappingType = symmetric ? MappingType.SYMMETRIC : MappingType.ASYMMETRIC;
            return this;
        }

        public QConfig build() {
            if (activationObserver == null && activationFakeQuantize == null
                    && weightObserver == null && weightFakeQuantize == null) {
                throw new IllegalStateException("QConfig 至少需要一个 observer 或 fake_quantize");
            }
            return new QConfig(this);
        }
    }
}
