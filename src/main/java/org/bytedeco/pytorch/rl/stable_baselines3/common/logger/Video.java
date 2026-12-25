/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import org.bytedeco.pytorch.Tensor;

/**
 * Video data class storing the video frames and the frame per seconds.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:36-46}
 * （{@code class Video}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * class Video:
 *     def __init__(self, frames: th.Tensor, fps: float):
 *         self.frames = frames
 *         self.fps = fps
 * }</pre>
 *
 * <p>注意：{@code frames} 是 <b>帧序列</b>（通常 shape 为 {@code (T, C, H, W)}），
 * 不是视频字节流。{@link TensorBoardOutputFormat} 会直接把它交给 TensorBoard。</p>
 */
public class Video {

    /** frames to create the video from —— 形状通常为 (T, C, H, W)。 */
    public final Tensor frames;

    /** frames per second。 */
    public final float fps;

    public Video(Tensor frames, float fps) {
        this.frames = frames;
        this.fps = fps;
    }

    @Override
    public String toString() {
        return "Video(fps=" + fps + ")";
    }
}
