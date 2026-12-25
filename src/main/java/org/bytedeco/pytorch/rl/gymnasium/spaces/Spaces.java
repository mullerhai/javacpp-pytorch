/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.gymnasium.spaces;

/**
 * Type-agnostic helpers for working with Gymnasium spaces.
 *
 * <h2>Why this exists</h2>
 *
 * <p>The Gymnasium spaces are generic in the element type: {@link Box} holds
 * {@code float[]}, {@link Discrete} holds {@code Integer}. The
 * Stable-Baselines3 subtree, on the other hand, is hard-wired to tensors — its
 * buffers allocate {@code Tensor} storage and its policies index tensors
 * directly.</p>
 *
 * <p>The bridge is {@link TensorBox} / {@link TensorDiscrete}, which carry the
 * same semantics but expose tensors. Since {@code TensorBox} cannot extend
 * {@code Box} (the generic parameter differs), every {@code instanceof Box}
 * check in the SB3 subtree would silently fail for a tensor-backed space.</p>
 *
 * <p>These helpers make the checks semantic instead of nominal, so both the
 * array-backed and the tensor-backed flavours are handled identically.</p>
 */
public final class Spaces {

    private Spaces() {
    }

    /**
     * Whether the space is box-like (continuous).
     *
     * @param space the space to test
     * @return true for {@link Box} and {@link TensorBox}
     */
    public static boolean isBox(Space<?> space) {
        return space instanceof Box || space instanceof TensorBox;
    }

    /**
     * Whether the space is discrete-like (categorical).
     *
     * @param space the space to test
     * @return true for {@link Discrete} and {@link TensorDiscrete}
     */
    public static boolean isDiscrete(Space<?> space) {
        return space instanceof Discrete || space instanceof TensorDiscrete;
    }

    /**
     * The number of elements of a box-like space.
     *
     * @param space the space
     * @return the flattened dimension
     */
    public static int boxDim(Space<?> space) {
        if (space instanceof Box) {
            return ((Box) space).getDim();
        }
        if (space instanceof TensorBox) {
            return ((TensorBox) space).getDim();
        }
        return 1;
    }

    /**
     * The number of categories of a discrete-like space.
     *
     * @param space the space
     * @return the number of discrete actions
     */
    public static int discreteN(Space<?> space) {
        if (space instanceof Discrete) {
            return ((Discrete) space).getN();
        }
        if (space instanceof TensorDiscrete) {
            return ((TensorDiscrete) space).getN();
        }
        return 1;
    }

    /**
     * The smallest representable value of a discrete-like space.
     *
     * @param space the space
     * @return the start offset (0 for the plain {@link Discrete})
     */
    public static int discreteStart(Space<?> space) {
        if (space instanceof Discrete) {
            return ((Discrete) space).getStart();
        }
        if (space instanceof TensorDiscrete) {
            return ((TensorDiscrete) space).getStart();
        }
        return 0;
    }

    /**
     * The lower bound of a box-like space.
     *
     * @param space the space
     * @return the lower bounds, or null when the space is not box-like
     */
    public static float[] boxLow(Space<?> space) {
        if (space instanceof Box) {
            return ((Box) space).getLow();
        }
        if (space instanceof TensorBox) {
            return ((TensorBox) space).lowArray();
        }
        return null;
    }

    /**
     * The upper bound of a box-like space.
     *
     * @param space the space
     * @return the upper bounds, or null when the space is not box-like
     */
    public static float[] boxHigh(Space<?> space) {
        if (space instanceof Box) {
            return ((Box) space).getHigh();
        }
        if (space instanceof TensorBox) {
            return ((TensorBox) space).highArray();
        }
        return null;
    }

    /**
     * The shape of a space.
     *
     * @param space the space
     * @return the shape
     */
    public static long[] shape(Space<?> space) {
        return space == null ? new long[]{1} : space.getShape();
    }

    /**
     * Whether the space is an image space.
     *
     * <p><b>对应 Python：{@code common/preprocessing.py:26-70}
     * （{@code is_image_space}）。</b></p>
     *
     * <p>Python 语义要点：</p>
     * <pre>{@code
     * def is_image_space(observation_space, check_channels=False, normalized_image=False) -> bool:
     *     check_dtype = check_bounds = not normalized_image
     *     if isinstance(observation_space, spaces.Box) and len(observation_space.shape) == 3:
     *         if check_dtype and observation_space.dtype != np.uint8:
     *             return False
     *         if check_bounds and incorrect_bounds:
     *             return False
     *         if not (3 <= observation_space.shape[0] <= 256):
     *             return False
     *         if check_channels:
     *             n_channels = observation_space.shape[0]
     *             if n_channels not in [1, 3, 4]:
     *                 return False
     *         return True
     *     return False
     * }</pre>
     *
     * <p><b>★ 1:1 修正 ★</b>：之前的实现只检查
     * {@code shape.length == 3 && shape[2] <= 256} —— 这会把
     * {@code (4, 4, 1)} 这种<b>通道在最后</b>的形状也判成图像，
     * 而 Python 判的是<b>通道在最前</b>（channels-first，
     * {@code shape[0] ∈ [3, 256]}）。
     * 后果：{@code CombinedExtractor} 会给一个根本不是图像的
     * 子空间套上 {@code NatureCNN}，前向传播直接因维度不匹配而抛异常。</p>
     *
     * @param space the space
     * @return true for image-like spaces
     */
    public static boolean isImage(Space<?> space) {
        if (!(space instanceof Box)) {
            return false;
        }
        long[] shape = shape(space);
        if (shape.length != 3) {
            return false;
        }
        // Python: `if not (3 <= observation_space.shape[0] <= 256): return False`
        // (channels-first: the channel count is the FIRST dimension).
        return shape[0] >= 3 && shape[0] <= 256;
    }

    /**
     * Whether the space is an image space with the given channel count.
     *
     * <p><b>对应 Python：{@code is_image_space(..., check_channels=True)}。</b></p>
     *
     * @param space the space
     * @return true for image-like spaces with 1, 3 or 4 channels
     */
    public static boolean isImageWithChannels(Space<?> space) {
        if (!isImage(space)) {
            return false;
        }
        long channels = shape(space)[0];
        return channels == 1 || channels == 3 || channels == 4;
    }
}
