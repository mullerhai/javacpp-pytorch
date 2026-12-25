/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;

/**
 * Dumps key/value pairs into TensorBoard's numeric format.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:391-447}
 * （{@code class TensorBoardOutputFormat(KVWriter)}）。</b></p>
 *
 * <p>关键语义：</p>
 * <ul>
 *   <li>标量 → {@code add_scalar}；字符串 → {@code add_text}；</li>
 *   <li>tensor / 数组 → {@code add_histogram}；</li>
 *   <li>{@link Video} → {@code add_video}；{@link Image} → {@code add_image}；</li>
 *   <li>{@link HParam} → {@code add_hparams}（子 run 目录）。</li>
 *   <li>被 {@code exclude} 标记含 "tensorboard" 的 key 直接跳过。</li>
 * </ul>
 *
 * <p>Java 侧使用项目内自带的 {@link org.bytedeco.pytorch.plot.tensorboard.SummaryWriter}
 * （原生写入 TFRecord，无需 Python 进程）。</p>
 */
public class TensorBoardOutputFormat implements KVWriter {

    /** the underlying TensorBoard writer。 */
    private final org.bytedeco.pytorch.plot.tensorboard.SummaryWriter writer;

    /** whether {@link #close()} has been called。 */
    private boolean isClosed = false;

    /**
     * @param folder the folder to write the log to
     */
    public TensorBoardOutputFormat(String folder) {
        try {
            this.writer = new org.bytedeco.pytorch.plot.tensorboard.SummaryWriter(folder);
        } catch (IOException e) {
            throw new IllegalStateException(
                    "tensorboard is not installed, you can use `pip install tensorboard` to do so", e);
        }
    }

    @Override
    public void write(Map<String, Object> keyValues, Map<String, String[]> keyExcluded, long step) {
        if (isClosed) {
            throw new IllegalStateException("The SummaryWriter was closed, please re-create one.");
        }
        List<String> sortedKeys = new ArrayList<>(keyValues == null ? java.util.Collections.emptySet() : keyValues.keySet());
        java.util.Collections.sort(sortedKeys);
        List<String> exclKeys = new ArrayList<>(keyExcluded == null ? java.util.Collections.emptySet() : keyExcluded.keySet());
        java.util.Collections.sort(exclKeys);

        int n = Math.min(sortedKeys.size(), exclKeys.size());
        for (int i = 0; i < n; i++) {
            String key = sortedKeys.get(i);
            Object value = keyValues.get(key);
            String[] excluded = keyExcluded.get(exclKeys.get(i));

            if (excluded != null && LoggerUtils.isExcluded(key, keyExcluded, "tensorboard")) {
                continue;
            }

            try {
                if (value instanceof String) {
                    // str is considered a np.ScalarType
                    writer.add_text(key, (String) value, step);
                } else if (value instanceof Number) {
                    writer.add_scalar(key, ((Number) value).floatValue(), step);
                }

                if (value instanceof Tensor) {
                    // Convert to Torch so it works with numpy<1.24 and torch<2.0
                    writer.add_histogram(key, (Tensor) value, step);
                }

                if (value instanceof Video) {
                    Video v = (Video) value;
                    writer.add_video(key, v.frames, step, (int) v.fps);
                }

                if (value instanceof Figure) {
                    Figure f = (Figure) value;
                    if (f.figure instanceof Tensor) {
                        writer.add_figure(key, (Tensor) f.figure, step);
                    }
                }

                if (value instanceof Image) {
                    Image img = (Image) value;
                    if (img.image != null) {
                        writer.add_image(key, img.image, step, img.dataformats);
                    }
                }

                if (value instanceof HParam) {
                    HParam hp = (HParam) value;
                    Map<String, Object> hparamDict = new LinkedHashMap<>(hp.hparam_dict);
                    Map<String, Float> metricDict = new LinkedHashMap<>(hp.metric_dict);
                    writer.add_hparams(hparamDict, metricDict, null, null);
                }
            } catch (IOException e) {
                throw new IllegalStateException("Failed to write TensorBoard summary for key '" + key + "'", e);
            }
        }

        // Flush the output to the file
        try {
            writer.flush();
        } catch (IOException e) {
            throw new IllegalStateException("Failed to flush TensorBoard writer", e);
        }
    }

    @Override
    public void close() {
        if (writer != null && !isClosed) {
            try {
                writer.close();
            } catch (IOException ignored) {
                // best effort
            }
            isClosed = true;
        }
    }

    /** @return the underlying writer, for advanced use (e.g. {@code add_graph}) */
    public org.bytedeco.pytorch.plot.tensorboard.SummaryWriter getWriter() {
        return writer;
    }
}
