/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.gymnasium.spaces;

import java.util.Objects;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

/**
 * Tensor-backed {@link Discrete} space.
 *
 * <p>Companion to {@link TensorBox}: it lets the Stable-Baselines3 subtree use
 * the Gymnasium spaces without converting every sampled action back into a
 * Java {@code int}.</p>
 */
public class TensorDiscrete extends Space<Tensor> {

    private final int n;
    private final int start;

    public TensorDiscrete(int n) {
        this(n, 0);
    }

    public TensorDiscrete(int n, int start) {
        super(new long[]{1});
        if (n <= 0) {
            throw new IllegalArgumentException("n must be positive");
        }
        this.n = n;
        this.start = start;
    }

    /** Number of discrete actions. */
    public int getN() {
        return n;
    }

    /** Smallest representable action value. */
    public int getStart() {
        return start;
    }

    @Override
    public Tensor sample() {
        int v = start + getRandomGenerator().nextInt(n);
        return torch.tensor(new long[]{v});
    }

    @Override
    public boolean contains(Tensor x) {
        if (x == null) {
            return false;
        }
        try {
            float v = TensorBox.toFloatArray(x.reshape(new long[]{-1}))[0];
            int iv = Math.round(v);
            return iv >= start && iv < start + n;
        } catch (Throwable t) {
            return false;
        }
    }

    @Override
    public int getDim() {
        return 1;
    }

    @Override
    public String getDtype() {
        return "int64";
    }

    @Override
    public String toString() {
        return "TensorDiscrete(" + n + (start != 0 ? ", start=" + start : "") + ")";
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof TensorDiscrete)) return false;
        TensorDiscrete other = (TensorDiscrete) obj;
        return n == other.n && start == other.start;
    }

    @Override
    public int hashCode() {
        return Objects.hash(n, start);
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
