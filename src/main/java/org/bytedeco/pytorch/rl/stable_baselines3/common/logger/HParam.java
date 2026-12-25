/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Hyperparameter data class storing hyperparameters and metrics in dictionaries.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:73-89}
 * （{@code class HParam}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def __init__(self, hparam_dict, metric_dict):
 *     self.hparam_dict = hparam_dict
 *     if not metric_dict:
 *         raise Exception("`metric_dict` must not be empty to display hyperparameters to the HPARAMS tensorboard tab.")
 *     self.metric_dict = metric_dict
 * }</pre>
 *
 * <p><b>1:1 约束</b>：{@code metric_dict} 为空必须抛异常，否则 TensorBoard 的
 * HPARAMS 标签页无法显示。</p>
 */
public class HParam {

    /** key-value pairs of hyperparameters to log。 */
    public final Map<String, Object> hparam_dict;

    /** key-value pairs of metrics to log。 */
    public final Map<String, Float> metric_dict;

    /**
     * @param hparamDict key-value pairs of hyperparameters to log
     * @param metricDict  key-value pairs of metrics to log；<b>不可为空</b>
     * @throws IllegalArgumentException 当 {@code metricDict} 为空时（对齐 Python 的 Exception）
     */
    public HParam(Map<String, Object> hparamDict, Map<String, Float> metricDict) {
        this.hparam_dict = hparamDict == null
                ? Collections.emptyMap()
                : Collections.unmodifiableMap(new LinkedHashMap<>(hparamDict));
        if (metricDict == null || metricDict.isEmpty()) {
            throw new IllegalArgumentException(
                    "`metric_dict` must not be empty to display hyperparameters to the HPARAMS tensorboard tab.");
        }
        this.metric_dict = Collections.unmodifiableMap(new LinkedHashMap<>(metricDict));
    }

    @Override
    public String toString() {
        return "HParam(hparam_dict=" + hparam_dict + ", metric_dict=" + metric_dict + ")";
    }
}
