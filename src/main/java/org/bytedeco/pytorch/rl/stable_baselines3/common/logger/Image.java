/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import org.bytedeco.pytorch.Tensor;

/**
 * Image data class storing an image and data format.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:60-71}
 * （{@code class Image}）。</b></p>
 *
 * <p>Python 签名是 {@code image: th.Tensor | np.ndarray | str}。Java 侧统一用
 * {@link Tensor} 承载；字符串路径（图片文件）在 Java 侧不适用于 TensorBoard，
 * 但为了 1:1 保留语义，{@link #imagePath} 记录原始路径供外部消费。</p>
 *
 * <p>{@code dataformats} 形如 {@code NCHW} / {@code NHWC} / {@code CHW} / {@code HWC} /
 * {@code HW} / {@code WH}。Gym 环境通常使用 {@code HWC}（channel last）。</p>
 */
public class Image {

    /** image to log。 */
    public final Tensor image;

    /** 原始图片路径（当 Python 侧传入的是字符串时）。 */
    public final String imagePath;

    /** Image data format specification of the form NCHW, NHWC, CHW, HWC, HW, WH, etc. */
    public final String dataformats;

    public Image(Tensor image, String dataformats) {
        this.image = image;
        this.imagePath = null;
        this.dataformats = dataformats;
    }

    public Image(String imagePath, String dataformats) {
        this.image = null;
        this.imagePath = imagePath;
        this.dataformats = dataformats;
    }

    @Override
    public String toString() {
        return "Image(dataformats=" + dataformats + ")";
    }
}
