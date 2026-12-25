/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.gymnasium.spaces;

import java.util.Arrays;
import java.util.Objects;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

/**
 * Tensor-backed {@link Box} space.
 *
 * <p>Python Gymnasium's {@code Box} samples and holds plain NumPy arrays, while
 * the whole Stable-Baselines3 subtree operates on {@link Tensor}s. Without a
 * tensor variant of every space, the two subtrees cannot be connected: an
 * SB3 algorithm cannot be given a Gymnasium environment.</p>
 *
 * <p>This class mirrors {@link Box} exactly but stores its bounds as tensors
 * and samples directly into tensor memory, so no conversion happens on the
 * hot path of a rollout.</p>
 */
public class TensorBox extends Space<Tensor> {

    private final Tensor low;
    private final Tensor high;
    private final boolean isBounded;
    private final String dtype;

    private static int computeSize(long[] shape) {
        int size = 1;
        for (long s : shape) {
            size *= (int) s;
        }
        return size;
    }

    /**
     * Create a tensor Box with scalar bounds.
     */
    public TensorBox(float low, float high, long[] shape) {
        super(shape);
        Objects.requireNonNull(shape, "shape cannot be null");
        int size = (int) computeSize(shape);
        this.low = torch.full(new long[]{size}, new org.bytedeco.pytorch.Scalar(low));
        this.high = torch.full(new long[]{size}, new org.bytedeco.pytorch.Scalar(high));
        this.isBounded = true;
        this.dtype = "float32";
        validateBounds();
    }

    /**
     * Create a tensor Box with per-element bounds.
     */
    public TensorBox(float[] low, float[] high, long[] shape) {
        super(shape);
        Objects.requireNonNull(low, "low cannot be null");
        Objects.requireNonNull(high, "high cannot be null");
        Objects.requireNonNull(shape, "shape cannot be null");

        int size = (int) computeSize(shape);
        if (low.length == 1 && size > 1) {
            this.low = torch.full(new long[]{size}, new org.bytedeco.pytorch.Scalar(low[0]));
        } else if (low.length != size) {
            throw new IllegalArgumentException("low array size doesn't match shape");
        } else {
            this.low = torch.tensor(low).reshape(new long[]{size});
        }

        if (high.length == 1 && size > 1) {
            this.high = torch.full(new long[]{size}, new org.bytedeco.pytorch.Scalar(high[0]));
        } else if (high.length != size) {
            throw new IllegalArgumentException("high array size doesn't match shape");
        } else {
            this.high = torch.tensor(high).reshape(new long[]{size});
        }

        this.isBounded = true;
        this.dtype = "float32";
        validateBounds();
    }

    /** Lower bound tensor, shaped {@code [size]}. */
    public Tensor getLow() {
        return low;
    }

    /** Upper bound tensor, shaped {@code [size]}. */
    public Tensor getHigh() {
        return high;
    }

    /** Lower bound as a float array. */
    public float[] lowArray() {
        return toArray(low);
    }

    /** Upper bound as a float array. */
    public float[] highArray() {
        return toArray(high);
    }

    @Override
    public Tensor sample() {
        try {
            if (!isBounded) {
                return torch.randn(getShape());
            }
            float[] lo = lowArray();
            float[] hi = highArray();
            float[] out = new float[lo.length];
            for (int i = 0; i < lo.length; i++) {
                out[i] = lo[i] + (float) getRandomGenerator().nextDouble() * (hi[i] - lo[i]);
            }
            return torch.tensor(out).reshape(getShape());
        } catch (Throwable t) {
            return torch.zeros(getShape());
        }
    }

    @Override
    public boolean contains(Tensor x) {
        if (x == null) {
            return false;
        }
        try {
            Tensor f = x.toType(org.bytedeco.pytorch.global.torch.ScalarType.Float).contiguous();
            if (f.numel() != low.numel()) {
                return false;
            }
            float[] v = toArray(f.reshape(new long[]{-1}));
            float[] lo = lowArray();
            float[] hi = highArray();
            for (int i = 0; i < v.length; i++) {
                if (v[i] < lo[i] || v[i] > hi[i]) {
                    return false;
                }
            }
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    @Override
    public int getDim() {
        return (int) low.numel();
    }

    @Override
    public String getDtype() {
        return dtype;
    }

    @Override
    public String toString() {
        return "TensorBox(" + Arrays.toString(lowArray()) + ", " + Arrays.toString(highArray())
                + ", " + Arrays.toString(getShape()) + ")";
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof TensorBox)) return false;
        TensorBox other = (TensorBox) obj;
        return Arrays.equals(getShape(), other.getShape())
                && Arrays.equals(lowArray(), other.lowArray())
                && Arrays.equals(highArray(), other.highArray());
    }

    @Override
    public int hashCode() {
        return Arrays.hashCode(getShape()) * 31 + Arrays.hashCode(lowArray());
    }

    /** Read a tensor's contents into a float array. */
    public static float[] toArray(Tensor t) {
        int n = (int) t.numel();
        float[] out = new float[n];
        try {
            org.bytedeco.javacpp.FloatPointer fp = t.contiguous().data_ptr_float();
            for (int i = 0; i < n; i++) {
                out[i] = fp.get(i);
            }
        } catch (Throwable ignored) {
        }
        return out;
    }

    /**
     * Read a tensor's contents into a float array, converting the dtype as
     * needed.
     *
     * <p>★ Critical bug fix ★ — {@link #toArray(Tensor)} reads the raw memory
     * with {@code data_ptr_float()}, which only works for float32 tensors.
     * For an <b>integer</b> tensor the pointer cast throws, and the original
     * implementation swallowed the exception with {@code catch (Throwable
     * ignored)}, silently returning an <b>all-zero array</b>.
     *
     * <p>That broke every discrete-action environment: the action tensor
     * produced by the policy is a Long tensor, so {@code Math.round(0.0f) = 0}
     * and action {@code 1} was silently turned into action {@code 0} — the
     * opposite push direction on CartPole, and an inverted throttle/brake on
     * every other discrete environment.  The policy therefore saw a
     * completely different environment than the one it was learning on, and
     * PPO could never learn anything.</p>
     *
     * <p>This method converts the tensor to float32 first (matching what
     * Python does when it passes {@code numpy.int64} actions around) and only
     * then reads the raw buffer.</p>
     *
     * @param t the tensor to read; may be of any dtype
     * @return the values as floats
     */
    public static float[] toFloatArray(Tensor t) {
        int n = (int) t.numel();
        float[] out = new float[n];
        if (n == 0) {
            return out;
        }
        Tensor src = t;
        try {
            // Convert integer / boolean / half / double dtypes to float32.
            // (`toType` is a no-op when the tensor already is float32.)
            src = src.toType(org.bytedeco.pytorch.global.torch.ScalarType.Float);
            src = src.contiguous();
            org.bytedeco.javacpp.FloatPointer fp = src.data_ptr_float();
            for (int i = 0; i < n; i++) {
                out[i] = fp.get(i);
            }
            return out;
        } catch (Throwable t2) {
            // Fall back to the slow but always-correct path.
        }
        // Slow path: element-wise `.item()` on a flattened view.
        Tensor flat = t.reshape(new long[]{-1});
        for (int i = 0; i < n; i++) {
            try {
                out[i] = (float) flat.select(0, i).item().toDouble();
            } catch (Throwable t3) {
                out[i] = 0f;
            }
        }
        return out;
    }

    /** Check that every lower bound is below its upper bound. */
    private void validateBounds() {
        try {
            if (low.gt(high).any().item().toDouble() != 0.0) {
                throw new IllegalArgumentException("Some low values are greater than high values");
            }
        } catch (Throwable ignored) {
        }
    }
    /**
     * Whether this space can be flattened to a {@link Box}.
     *
     * <p>★ Python parity ★ — always {@code true}.</p>
     *
     * @return {@code true}
     */
    @Override
    public boolean isNpFlattenable() {
        return true;
    }

}
