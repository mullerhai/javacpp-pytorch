package org.bytedeco.pytorch.llm.quantization;

import org.bytedeco.pytorch.Tensor;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Noop 观察器（对齐 Python {@code NoopObserver}）。
 *
 * <p>不做量化，仅用于 QAT 调试 —— 观察「不量化」时模型的输出差异。</p>
 */
public class NoopObserver extends Observer {

    @Override public void observe(Tensor t) { }
    @Override public QParams compute() {
        return QParams.scalar(1f, 0, QuantType.QUINT8, Granularity.PER_TENSOR);
    }
    @Override public void reset() { }
    @Override public Map<String, Object> stateDict() { return new LinkedHashMap<>(); }
    @Override public void loadStateDict(Map<String, Object> state) { }
    @Override public String name() { return "NoopObserver"; }
}
