/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Filters the keys specified by {@code key_exclude} for the specified format.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:263-280}
 * （{@code def filter_excluded_keys}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def is_excluded(key: str) -> bool:
 *     return key in key_excluded and key_excluded[key] is not None and _format in key_excluded[key]
 * return {key: value for key, value in key_values.items() if not is_excluded(key)}
 * }</pre>
 *
 * <p><b>1:1 约束</b>：排除是 <b>按格式名</b> 精确匹配的，而不是按 key 匹配。
 * 因此 {@code exclude="stdout"} 只影响 stdout 格式，不影响 log/json/csv。</p>
 */
public final class LoggerUtils {

    private LoggerUtils() {
    }

    /**
     * @param keyValues   the log dictionary to be filtered
     * @param keyExcluded keys to be excluded per format
     * @param format      the format for which this filter is run
     * @return dict without the excluded keys
     */
    public static Map<String, Object> filterExcludedKeys(
            Map<String, Object> keyValues,
            Map<String, String[]> keyExcluded,
            String format) {
        Map<String, Object> out = new LinkedHashMap<>();
        if (keyValues == null) {
            return out;
        }
        for (Map.Entry<String, Object> e : keyValues.entrySet()) {
            if (!isExcluded(e.getKey(), keyExcluded, format)) {
                out.put(e.getKey(), e.getValue());
            }
        }
        return out;
    }

    /**
     * @param key         the key to test
     * @param keyExcluded keys to be excluded per format
     * @param format      the format for which this filter is run
     * @return {@code true} if the key must be excluded from this format
     */
    public static boolean isExcluded(String key, Map<String, String[]> keyExcluded, String format) {
        if (keyExcluded == null || key == null) {
            return false;
        }
        String[] excluded = keyExcluded.get(key);
        if (excluded == null) {
            return false;
        }
        for (String f : excluded) {
            if (format.equals(f)) {
                return true;
            }
        }
        return false;
    }
}
