/*
 * Copyright (C) 2024-2025 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.mujoco;

/**
 * NumPy-compatible numeric helpers used by the MuJoCo environments.
 *
 * <h2>★ Why this class exists ★</h2>
 *
 * <p>Python's MuJoCo reward functions are written against NumPy scalars, and
 * NumPy's arithmetic has two properties that a naive Java port silently gets
 * wrong:</p>
 *
 * <ol>
 *   <li><b>NEP 50 weak promotion.</b>  Since NumPy 2.0 a Python {@code float}
 *       multiplied by a {@code np.float32} stays {@code float32}:
 *       {@code 1e-3 * np.float32(x)} rounds the constant to float32 <i>first</i>
 *       and then multiplies in float32.  Doing the arithmetic in double and
 *       casting afterwards gives a different result in the last bit.</li>
 *   <li><b>Pairwise summation.</b>  {@code np.sum} uses a pairwise (blocked)
 *       summation algorithm, not a naive left-to-right loop.  For more than
 *       eight elements the two differ regularly — a sequential sum of
 *       {@code [1e16, 1, -1e16, 1]} yields {@code 0.0} while NumPy yields
 *       {@code 1.0}.</li>
 * </ol>
 *
 * <p>Because the Java port drives the <i>same</i> MuJoCo 4.1.0 dylib as the
 * Python reference, the physics is bit-identical — but a reward that differs
 * in the last bit would still break the trajectory comparison, because the
 * reward feeds the learning signal.  These helpers reproduce NumPy's
 * arithmetic exactly.</p>
 */
public final class MuJoCoMath {

    /** NumPy's pairwise-summation block size ({@code PW_BLOCKSIZE}). */
    private static final int PW_BLOCKSIZE = 128;

    private MuJoCoMath() {
    }

    /**
     * The float32 rounding of a double.
     *
     * <p>Python's action space is {@code dtype=np.float32}, so every action
     * that reaches {@code data.ctrl} has been through a float32 conversion.
     * Reproducing that rounding here is what keeps the physics bit-exact.</p>
     *
     * @param x the value
     * @return the float32 value, widened back to double
     */
    public static double f32(double x) {
        return (float) x;
    }

    /**
     * The float32 rounding of every element of an array.
     *
     * @param a the source array
     * @return a new array of float32-rounded values
     */
    public static double[] f32(double[] a) {
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = (float) a[i];
        }
        return out;
    }

    /**
     * NumPy's {@code np.sum} over a float32 array — pairwise summation in
     * float32 precision.
     *
     * <p>Reproduces NumPy's {@code loops_utils.h} {@code pairwise_sum}
     * algorithm:</p>
     * <ul>
     *   <li>{@code n < 8}: a plain left-to-right loop;</li>
     *   <li>{@code n <= 128}: eight accumulators, combined pairwise as
     *       {@code ((r0+r1)+(r2+r3)) + ((r4+r5)+(r6+r7))}, then the remainder
     *       added sequentially;</li>
     *   <li>{@code n > 128}: the same eight-accumulator scheme applied to each
     *       128-element block, with the block results accumulated.</li>
     * </ul>
     *
     * @param a the array
     * @return the sum, in float32 precision
     */
    public static float pairwiseSumF32(float[] a) {
        int n = a.length;
        if (n == 0) {
            return 0f;
        }
        if (n < 8) {
            float s = 0f;
            for (int i = 0; i < n; i++) {
                s += a[i];
            }
            return s;
        }
        if (n <= PW_BLOCKSIZE) {
            float[] r = new float[8];
            System.arraycopy(a, 0, r, 0, 8);
            int i = 8;
            int n8 = n - (n % 8);
            while (i < n8) {
                for (int j = 0; j < 8; j++) {
                    r[j] += a[i + j];
                }
                i += 8;
            }
            float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            while (i < n) {
                res += a[i];
                i++;
            }
            return res;
        }
        int n2 = n - (n % PW_BLOCKSIZE);
        float res = 0f;
        int i = 0;
        while (i < n2) {
            float[] r = new float[8];
            System.arraycopy(a, i, r, 0, 8);
            int j = 8;
            while (j < PW_BLOCKSIZE) {
                for (int k = 0; k < 8; k++) {
                    r[k] += a[i + j + k];
                }
                j += 8;
            }
            res += ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            i += PW_BLOCKSIZE;
        }
        while (i < n) {
            res += a[i];
            i++;
        }
        return res;
    }

    /**
     * NumPy's {@code np.sum} over a float64 array — pairwise summation.
     *
     * @param a the array
     * @return the sum
     */
    public static double pairwiseSum(double[] a) {
        int n = a.length;
        if (n == 0) {
            return 0.0;
        }
        if (n < 8) {
            double s = 0.0;
            for (int i = 0; i < n; i++) {
                s += a[i];
            }
            return s;
        }
        if (n <= PW_BLOCKSIZE) {
            double[] r = new double[8];
            System.arraycopy(a, 0, r, 0, 8);
            int i = 8;
            int n8 = n - (n % 8);
            while (i < n8) {
                for (int j = 0; j < 8; j++) {
                    r[j] += a[i + j];
                }
                i += 8;
            }
            double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            while (i < n) {
                res += a[i];
                i++;
            }
            return res;
        }
        int n2 = n - (n % PW_BLOCKSIZE);
        double res = 0.0;
        int i = 0;
        while (i < n2) {
            double[] r = new double[8];
            System.arraycopy(a, i, r, 0, 8);
            int j = 8;
            while (j < PW_BLOCKSIZE) {
                for (int k = 0; k < 8; k++) {
                    r[k] += a[i + j + k];
                }
                j += 8;
            }
            res += ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            i += PW_BLOCKSIZE;
        }
        while (i < n) {
            res += a[i];
            i++;
        }
        return res;
    }

    /**
     * NumPy's {@code np.sum(np.square(a))} for a float32 array.
     *
     * @param a the array
     * @return the sum of the squares, in float32 precision
     */
    public static float sumSquaresF32(float[] a) {
        float[] sq = new float[a.length];
        for (int i = 0; i < a.length; i++) {
            sq[i] = a[i] * a[i];
        }
        return pairwiseSumF32(sq);
    }

    /**
     * NumPy's {@code np.einsum("b,bj->j", masses, positions)}.
     *
     * <p>★ Python parity ★ — the Humanoid's centre of mass is computed as
     * {@code np.einsum("b,bj->j", model.body_mass, data.xipos)}.  NumPy's
     * einsum kernel evaluates the dot products with <b>fused
     * multiply-add</b> instructions ({@code fma}), in a plain
     * left-to-right order.  Reproducing that — instead of a naive
     * {@code a * b + c} — is what keeps the forward velocity (and therefore
     * the reward) bit-identical to Python's.</p>
     *
     * <p>A naive Java loop rounds the product before the addition, which
     * differs from {@code fma} by up to 1&nbsp;ulp; that difference is
     * enough to make the Humanoid reward differ from the reference in the
     * last bit.</p>
     *
     * @param masses    the per-body masses
     * @param positions the per-body positions (flattened, 3 per body)
     * @return the mass-weighted sum, one value per coordinate
     */
    public static double[] einsumMassTimesPosition(double[] masses, double[] positions) {
        int nbody = masses.length;
        double[] out = new double[3];
        for (int j = 0; j < 3; j++) {
            double sum = 0.0;
            for (int b = 0; b < nbody; b++) {
                // ★ NumPy uses a fused multiply-add here. ★
                sum = Math.fma(masses[b], positions[b * 3 + j], sum);
            }
            out[j] = sum;
        }
        return out;
    }

    /**
     * NumPy's {@code np.sum(np.square(a))} for a float64 array.
     *
     * @param a the array
     * @return the sum of the squares
     */
    public static double sumSquares(double[] a) {
        double[] sq = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            sq[i] = a[i] * a[i];
        }
        return pairwiseSum(sq);
    }

    /**
     * NumPy's {@code -np.square(action).sum() * weight} for a float32 action.
     *
     * <p>★ Python parity ★ — the Reacher and Pusher environments compute
     * their control cost from the raw action, which lives in the float32
     * action space.  Under NumPy's NEP 50 rules the whole expression
     * therefore stays in float32:</p>
     *
     * <pre>{@code
     * reward_ctrl = -np.square(action).sum() * self._reward_control_weight
     * }</pre>
     *
     * <p>{@code np.square} yields a float32 array, {@code .sum()} sums it in
     * float32 with the pairwise algorithm, the unary minus is exact, and
     * the multiplication by the Python float weight is a float32 operation
     * (the weight is first rounded to float32).  The result is finally
     * widened to double when it is added to the float64 reward terms.</p>
     *
     * @param action the action
     * @param weight the reward-control weight
     * @return the control cost
     */
    public static double ctrlCostF32(double[] action, double weight) {
        float[] a = new float[action.length];
        for (int i = 0; i < a.length; i++) {
            a[i] = (float) action[i];
        }
        float sum = sumSquaresF32(a);
        // ★ NEP 50: `float32 * python_float` → float32.
        return -sum * (float) weight;
    }

    /**
     * NumPy's {@code np.linalg.norm(v)} for a short vector.
     *
     * <p>For vectors of two or three elements NumPy computes
     * {@code sqrt(dot(v, v))}, i.e. a plain sequential sum of the squares
     * followed by a square root.</p>
     *
     * @param v the vector
     * @return the 2-norm
     */
    public static double norm(double[] v) {
        double s = 0.0;
        for (double x : v) {
            s += x * x;
        }
        return Math.sqrt(s);
    }

    /**
     * NumPy's {@code np.clip(a, lo, hi)}.
     *
     * @param a  the source array
     * @param lo the lower bound
     * @param hi the upper bound
     * @return a new clipped array
     */
    public static double[] clip(double[] a, double lo, double hi) {
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = Math.max(lo, Math.min(hi, a[i]));
        }
        return out;
    }

    /**
     * NumPy's {@code np.clip(a, -limit, limit)}.
     *
     * @param a     the source array
     * @param limit the symmetric limit
     * @return a new clipped array
     */
    public static double[] clipSymmetric(double[] a, double limit) {
        return clip(a, -limit, limit);
    }

    /**
     * NumPy's {@code np.concatenate}.
     *
     * @param arrays the arrays to join
     * @return the joined array
     */
    public static double[] concat(double[]... arrays) {
        int n = 0;
        for (double[] a : arrays) {
            n += a.length;
        }
        double[] out = new double[n];
        int off = 0;
        for (double[] a : arrays) {
            System.arraycopy(a, 0, out, off, a.length);
            off += a.length;
        }
        return out;
    }

    /**
     * A slice of an array.
     *
     * @param a    the source array
     * @param from the first index (inclusive)
     * @param to   the last index (exclusive)
     * @return the slice
     */
    public static double[] slice(double[] a, int from, int to) {
        int n = Math.max(0, Math.min(to, a.length) - from);
        double[] out = new double[n];
        System.arraycopy(a, from, out, 0, n);
        return out;
    }
}
