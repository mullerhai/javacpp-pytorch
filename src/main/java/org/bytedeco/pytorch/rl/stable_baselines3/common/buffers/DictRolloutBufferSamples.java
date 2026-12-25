/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.buffers;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;

/**
 * Rollout buffer samples with dictionary observations.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/type_aliases.py:41-52}
 * （{@code class DictRolloutBufferSamples(NamedTuple)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * class DictRolloutBufferSamples(NamedTuple):
 *     observations: dict[str, th.Tensor]
 *     actions: th.Tensor
 *     old_values: th.Tensor
 *     old_log_prob: th.Tensor
 *     advantages: th.Tensor
 *     returns: th.Tensor
 * }</pre>
 *
 * <p><b>继承链 ★</b>：Java 侧继承 {@link RolloutBufferSamples}。
 * Python 里 {@code DictRolloutBufferSamples} 是一个独立的 NamedTuple，
 * 但 Java 需要它能被 {@code List<RolloutBufferSamples>} 消费
 * （PPO 的训练循环只认一种样本类型）—— 所以做成子类，
 * {@link #observations()} 返回 {@code null}（dict 观测没有单一张量表示），
 * 同时提供 {@link #getObservations()} 拿到 per-key 的 map。</p>
 */
public class DictRolloutBufferSamples extends RolloutBufferSamples {

    private final Map<String, Tensor> observations;

    public DictRolloutBufferSamples(
            Map<String, Tensor> observations,
            Tensor actions,
            Tensor oldValues,
            Tensor oldLogProb,
            Tensor advantages,
            Tensor returns
    ) {
        // The single-tensor observation slot is unused for dict spaces —
        // `observations()` therefore returns null and `getObservations()`
        // exposes the per-key map.
        super(null, actions, oldValues, oldLogProb, advantages, returns);
        this.observations = observations == null
                ? Collections.emptyMap()
                : Collections.unmodifiableMap(new LinkedHashMap<>(observations));
    }

    /** @return the dictionary observations (per key) */
    public Map<String, Tensor> getObservations() {
        return observations;
    }

    /** @return the value estimates (Python: {@code old_values}) */
    public Tensor oldValues() {
        return values();
    }

    /** @return the log probabilities (Python: {@code old_log_prob}) */
    public Tensor oldLogProb() {
        return logProbs();
    }
}
