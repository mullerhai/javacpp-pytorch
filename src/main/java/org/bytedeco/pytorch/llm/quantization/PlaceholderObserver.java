package org.bytedeco.pytorch.llm.quantization;

import org.bytedeco.pytorch.Tensor;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Placeholder 观察器（对齐 Python {@code PlaceholderObserver}）。
 *
 * <p>不做任何统计，量化参数由外部直接设置。适用于：</p>
 * <ul>
 *   <li>量化参数已知的场景（如从 checkpoint 恢复）；</li>
 *   <li>需要在 QAT 训练中「冻结」量化参数。</li>
 * </ul>
 */
public class PlaceholderObserver extends Observer {

    private final QuantType quantType;
    private float scale = 1f;
    private int zeroPoint;

    public PlaceholderObserver(QuantType quantType) {
        this.quantType = quantType;
    }

    /** 直接设置量化参数。 */
    public void setParams(float scale, int zeroPoint) {
        this.scale = scale;
        this.zeroPoint = zeroPoint;
    }

    /** 量化类型。 */
    public QuantType quantType() { return quantType; }

    @Override public void observe(Tensor t) {
        // 不做任何统计
    }

    @Override public QParams compute() {
        return QParams.scalar(scale, zeroPoint, quantType, Granularity.PER_TENSOR);
    }

    @Override public void reset() {
        scale = 1f;
        zeroPoint = 0;
    }

    @Override public Map<String, Object> stateDict() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("scale", scale);
        m.put("zeroPoint", zeroPoint);
        return m;
    }

    @Override public void loadStateDict(Map<String, Object> state) {
        if (state == null) return;
        Object s = state.get("scale");
        if (s instanceof Number) scale = ((Number) s).floatValue();
        Object z = state.get("zeroPoint");
        if (z instanceof Number) zeroPoint = ((Number) z).intValue();
    }

    @Override public String name() {
        return "PlaceholderObserver(quantType=" + quantType + ")";
    }
}
