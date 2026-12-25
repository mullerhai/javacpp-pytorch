package org.bytedeco.pytorch.data.numpy;

import java.util.Arrays;

/**
 * In-place (mutating) ufunc variants — NumPy's <code>x += y</code> family.
 *
 * <p>NumPy exposes in-place variants for essentially every ufunc
 * ({@code add_}, {@code subtract_}, {@code multiply_}, {@code divide_},
 * {@code maximum_}, {@code clip_}, {@code sort_}, {@code cumsum_}, …). They are
 * indispensable in hot RL / embodied-AI loops where allocating a fresh array for
 * every micro-batch update dominates the runtime.</p>
 *
 * <p>Every method here mutates the receiver and returns it (NumPy semantics),
 * so calls can be chained.</p>
 *
 * <p><b>Broadcasting</b> is supported: the operand is broadcast against the
 * receiver's shape, and NumPy's "output shape is the receiver's shape" rule is
 * enforced (an operand that would widen the receiver is an error).</p>
 */
public final class NPOps {
    private NPOps() {}

    // ==================================================================
    // binary arithmetic, in place
    // ==================================================================

    public static NDArray add_(NDArray a, NDArray b) { return binaryInPlace(a, b, (x, y) -> x + y, "add_"); }
    public static NDArray add_(NDArray a, double s) { return unaryInPlace(a, x -> x + s, "add_"); }
    public static NDArray subtract_(NDArray a, NDArray b) { return binaryInPlace(a, b, (x, y) -> x - y, "subtract_"); }
    public static NDArray subtract_(NDArray a, double s) { return unaryInPlace(a, x -> x - s, "subtract_"); }
    public static NDArray multiply_(NDArray a, NDArray b) { return binaryInPlace(a, b, (x, y) -> x * y, "multiply_"); }
    public static NDArray multiply_(NDArray a, double s) { return unaryInPlace(a, x -> x * s, "multiply_"); }
    public static NDArray divide_(NDArray a, NDArray b) { return binaryInPlace(a, b, (x, y) -> x / y, "divide_"); }
    public static NDArray divide_(NDArray a, double s) { return unaryInPlace(a, x -> x / s, "divide_"); }
    public static NDArray true_divide_(NDArray a, NDArray b) { return divide_(a, b); }
    public static NDArray floor_divide_(NDArray a, NDArray b) { return binaryInPlace(a, b, (x, y) -> Math.floor(x / y), "floor_divide_"); }
    public static NDArray power_(NDArray a, NDArray b) { return binaryInPlace(a, b, Math::pow, "power_"); }
    public static NDArray power_(NDArray a, double e) { return unaryInPlace(a, x -> Math.pow(x, e), "power_"); }
    public static NDArray mod_(NDArray a, NDArray b) {
        return binaryInPlace(a, b, (x, y) -> {
            double r = x % y;
            if (r != 0 && Math.signum(x) != Math.signum(y)) r += y;
            return r;
        }, "mod_");
    }
    public static NDArray remainder_(NDArray a, NDArray b) { return mod_(a, b); }
    public static NDArray fmod_(NDArray a, NDArray b) { return binaryInPlace(a, b, (x, y) -> x % y, "fmod_"); }
    public static NDArray maximum_(NDArray a, NDArray b) { return binaryInPlace(a, b, Math::max, "maximum_"); }
    public static NDArray maximum_(NDArray a, double s) { return unaryInPlace(a, x -> Math.max(x, s), "maximum_"); }
    public static NDArray minimum_(NDArray a, NDArray b) { return binaryInPlace(a, b, Math::min, "minimum_"); }
    public static NDArray minimum_(NDArray a, double s) { return unaryInPlace(a, x -> Math.min(x, s), "minimum_"); }
    public static NDArray fmax_(NDArray a, NDArray b) {
        return binaryInPlace(a, b, (x, y) -> Double.isNaN(x) ? y : (Double.isNaN(y) ? x : Math.max(x, y)), "fmax_");
    }
    public static NDArray fmin_(NDArray a, NDArray b) {
        return binaryInPlace(a, b, (x, y) -> Double.isNaN(x) ? y : (Double.isNaN(y) ? x : Math.min(x, y)), "fmin_");
    }
    public static NDArray hypot_(NDArray a, NDArray b) { return binaryInPlace(a, b, Math::hypot, "hypot_"); }
    public static NDArray copysign_(NDArray a, NDArray b) { return binaryInPlace(a, b, Math::copySign, "copysign_"); }
    public static NDArray gcd_(NDArray a, NDArray b) { return binaryInPlace(a, b, (x, y) -> gcdLong(Math.round(x), Math.round(y)), "gcd_"); }
    public static NDArray lcm_(NDArray a, NDArray b) {
        return binaryInPlace(a, b, (x, y) -> {
            long p = Math.round(x), q = Math.round(y);
            if (p == 0 || q == 0) return 0;
            return Math.abs(p / gcdLong(p, q) * q);
        }, "lcm_");
    }
    public static NDArray atan2_(NDArray a, NDArray b) { return binaryInPlace(a, b, Math::atan2, "atan2_"); }
    public static NDArray arctan2_(NDArray a, NDArray b) { return atan2_(a, b); }
    public static NDArray hypot_(NDArray a, double s) { return unaryInPlace(a, x -> Math.hypot(x, s), "hypot_"); }

    // ==================================================================
    // comparison / logic, in place
    // ==================================================================

    public static NDArray equal_(NDArray a, NDArray b) { return binaryBoolInPlace(a, b, (x, y) -> x == y); }
    public static NDArray not_equal_(NDArray a, NDArray b) { return binaryBoolInPlace(a, b, (x, y) -> x != y); }
    public static NDArray greater_(NDArray a, NDArray b) { return binaryBoolInPlace(a, b, (x, y) -> x > y); }
    public static NDArray greater_(NDArray a, double s) { return unaryBoolInPlace(a, x -> x > s); }
    public static NDArray greater_equal_(NDArray a, NDArray b) { return binaryBoolInPlace(a, b, (x, y) -> x >= y); }
    public static NDArray greater_equal_(NDArray a, double s) { return unaryBoolInPlace(a, x -> x >= s); }
    public static NDArray less_(NDArray a, NDArray b) { return binaryBoolInPlace(a, b, (x, y) -> x < y); }
    public static NDArray less_(NDArray a, double s) { return unaryBoolInPlace(a, x -> x < s); }
    public static NDArray less_equal_(NDArray a, NDArray b) { return binaryBoolInPlace(a, b, (x, y) -> x <= y); }
    public static NDArray less_equal_(NDArray a, double s) { return unaryBoolInPlace(a, x -> x <= s); }
    public static NDArray equal_(NDArray a, double s) { return unaryBoolInPlace(a, x -> x == s); }
    public static NDArray not_equal_(NDArray a, double s) { return unaryBoolInPlace(a, x -> x != s); }
    public static NDArray logical_and_(NDArray a, NDArray b) { return binaryBoolInPlace(a, b, (x, y) -> x != 0 && y != 0); }
    public static NDArray logical_or_(NDArray a, NDArray b) { return binaryBoolInPlace(a, b, (x, y) -> x != 0 || y != 0); }
    public static NDArray logical_xor_(NDArray a, NDArray b) { return binaryBoolInPlace(a, b, (x, y) -> (x != 0) ^ (y != 0)); }
    public static NDArray logical_not_(NDArray a) { return unaryBoolInPlace(a, x -> x == 0); }

    // ==================================================================
    // unary math, in place
    // ==================================================================

    public static NDArray abs_(NDArray a) { return unaryInPlace(a, Math::abs, "abs_"); }
    public static NDArray fabs_(NDArray a) { return abs_(a); }
    public static NDArray sqrt_(NDArray a) { return unaryInPlace(a, Math::sqrt, "sqrt_"); }
    public static NDArray square_(NDArray a) { return unaryInPlace(a, x -> x * x, "square_"); }
    public static NDArray cbrt_(NDArray a) { return unaryInPlace(a, Math::cbrt, "cbrt_"); }
    public static NDArray exp_(NDArray a) { return unaryInPlace(a, Math::exp, "exp_"); }
    public static NDArray exp2_(NDArray a) { return unaryInPlace(a, x -> Math.pow(2, x), "exp2_"); }
    public static NDArray expm1_(NDArray a) { return unaryInPlace(a, Math::expm1, "expm1_"); }
    public static NDArray log_(NDArray a) { return unaryInPlace(a, Math::log, "log_"); }
    public static NDArray log2_(NDArray a) { return unaryInPlace(a, x -> Math.log(x) / Math.log(2), "log2_"); }
    public static NDArray log10_(NDArray a) { return unaryInPlace(a, Math::log10, "log10_"); }
    public static NDArray log1p_(NDArray a) { return unaryInPlace(a, Math::log1p, "log1p_"); }
    public static NDArray sign_(NDArray a) { return unaryInPlace(a, x -> x > 0 ? 1 : (x < 0 ? -1 : 0), "sign_"); }
    public static NDArray ceil_(NDArray a) { return unaryInPlace(a, Math::ceil, "ceil_"); }
    public static NDArray floor_(NDArray a) { return unaryInPlace(a, Math::floor, "floor_"); }
    public static NDArray trunc_(NDArray a) { return unaryInPlace(a, x -> x < 0 ? Math.ceil(x) : Math.floor(x), "trunc_"); }
    public static NDArray rint_(NDArray a) { return unaryInPlace(a, x -> (double) Math.round(x), "rint_"); }
    public static NDArray round_(NDArray a) { return rint_(a); }
    public static NDArray negative_(NDArray a) { return unaryInPlace(a, x -> -x, "negative_"); }
    public static NDArray reciprocal_(NDArray a) { return unaryInPlace(a, x -> 1.0 / x, "reciprocal_"); }
    public static NDArray sin_(NDArray a) { return unaryInPlace(a, Math::sin, "sin_"); }
    public static NDArray cos_(NDArray a) { return unaryInPlace(a, Math::cos, "cos_"); }
    public static NDArray tan_(NDArray a) { return unaryInPlace(a, Math::tan, "tan_"); }
    public static NDArray arcsin_(NDArray a) { return unaryInPlace(a, Math::asin, "arcsin_"); }
    public static NDArray arccos_(NDArray a) { return unaryInPlace(a, Math::acos, "arccos_"); }
    public static NDArray arctan_(NDArray a) { return unaryInPlace(a, Math::atan, "arctan_"); }
    public static NDArray sinh_(NDArray a) { return unaryInPlace(a, Math::sinh, "sinh_"); }
    public static NDArray cosh_(NDArray a) { return unaryInPlace(a, Math::cosh, "cosh_"); }
    public static NDArray tanh_(NDArray a) { return unaryInPlace(a, Math::tanh, "tanh_"); }
    public static NDArray relu_(NDArray a) { return unaryInPlace(a, x -> Math.max(0, x), "relu_"); }
    public static NDArray leaky_relu_(NDArray a, double alpha) {
        return unaryInPlace(a, x -> x >= 0 ? x : alpha * x, "leaky_relu_");
    }
    public static NDArray sigmoid_(NDArray a) { return unaryInPlace(a, x -> 1.0 / (1 + Math.exp(-x)), "sigmoid_"); }
    public static NDArray nan_to_num_(NDArray a) {
        return unaryInPlace(a, x -> {
            if (Double.isNaN(x)) return 0.0;
            if (x == Double.POSITIVE_INFINITY) return Double.MAX_VALUE;
            if (x == Double.NEGATIVE_INFINITY) return -Double.MAX_VALUE;
            return x;
        }, "nan_to_num_");
    }

    // ==================================================================
    // structural in-place ops
    // ==================================================================

    /** NumPy {@code np.clip(a, lo, hi, out=a)} — clamps in place. */
    public static NDArray clip_(NDArray a, double min, double max) {
        if (min > max) throw new IllegalArgumentException("min must be <= max");
        return unaryInPlace(a, x -> Math.max(min, Math.min(max, x)), "clip_");
    }

    /** NumPy {@code np.clip(a, lo, hi, out=a)} with array bounds. */
    public static NDArray clip_(NDArray a, NDArray min, NDArray max) {
        binaryInPlace(a, min, (x, y) -> Math.max(x, y), "clip_");
        binaryInPlace(a, max, (x, y) -> Math.min(x, y), "clip_");
        return a;
    }

    /** NumPy {@code np.sort(a, axis=-1)} in place along the last axis. */
    public static NDArray sort_(NDArray a) { return sort_(a, -1); }

    /** NumPy {@code np.sort(a, axis)} in place. */
    public static NDArray sort_(NDArray a, int axis) {
        int ax = NPArrayUtil.normalizeAxis(axis, a.shape.length);
        if (a.shape.length == 0) return a;
        long n = a.shape[ax];
        if (n <= 1) return a;
        long[] st = NPArrayUtil.stridesOf(a.shape);
        int[] idx = new int[a.shape.length];
        long outer = 1;
        for (int d = 0; d < a.shape.length; d++) if (d != ax) outer *= a.shape[d];
        double[] buf = new double[(int) n];
        long[] bufIdx = new long[(int) n];
        for (long o = 0; o < outer; o++) {
            long rem = o;
            for (int d = a.shape.length - 1; d >= 0; d--) {
                if (d == ax) { idx[d] = 0; continue; }
                idx[d] = (int) (rem % a.shape[d]);
                rem /= a.shape[d];
            }
            for (long i = 0; i < n; i++) {
                idx[ax] = (int) i;
                bufIdx[(int) i] = NPArrayUtil.ravel(idx, st);
                buf[(int) i] = a.getDouble((int) bufIdx[(int) i]);
            }
            Integer[] order = new Integer[(int) n];
            for (int i = 0; i < order.length; i++) order[i] = i;
            Arrays.sort(order, (x, y) -> Double.compare(buf[x], buf[y]));
            for (long i = 0; i < n; i++) {
                a.setDouble((int) bufIdx[(int) i], buf[order[(int) i]]);
            }
        }
        return a;
    }

    /** NumPy {@code np.cumsum(a, axis, out=a)} in place. */
    public static NDArray cumsum_(NDArray a) { return cumsum_(a, -1); }

    /** NumPy {@code np.cumsum(a, axis, out=a)} in place. */
    public static NDArray cumsum_(NDArray a, int axis) {
        NDArray tmp = NPReduce.cumsum(a, axis);
        copyBack(a, tmp);
        return a;
    }

    /** NumPy {@code np.cumprod(a, axis, out=a)} in place. */
    public static NDArray cumprod_(NDArray a) { return cumprod_(a, -1); }

    /** NumPy {@code np.cumprod(a, axis, out=a)} in place. */
    public static NDArray cumprod_(NDArray a, int axis) {
        NDArray tmp = NPReduce.cumprod(a, axis);
        copyBack(a, tmp);
        return a;
    }

    /** NumPy {@code np.fill(a, value)} in place. */
    public static NDArray fill_(NDArray a, double value) {
        for (int i = 0; i < a.size; i++) {
            if (NDArray.isFloatOrComplex(a.dtype)) a.setDouble(i, value);
            else a.setLong(i, (long) value);
        }
        return a;
    }

    /** NumPy {@code np.putmask(a, mask, values)} in place. */
    public static NDArray putmask_(NDArray a, NDArray mask, NDArray values) {
        if (mask.size != a.size) {
            throw new IllegalArgumentException("mask must match a's size");
        }
        if (values.size != 1 && values.size != a.size) {
            throw new IllegalArgumentException("values must be scalar or match a's size");
        }
        for (int i = 0; i < a.size; i++) {
            // NumPy treats any non-zero mask entry as true.
            if (mask.getLong(i) != 0) {
                double v = values.size == 1 ? values.getDouble(0) : values.getDouble(i);
                if (NDArray.isFloatOrComplex(a.dtype)) a.setDouble(i, v);
                else a.setLong(i, (long) v);
            }
        }
        return a;
    }

    /** NumPy {@code np.copyto(dst, src)} in place. */
    public static NDArray copyto_(NDArray dst, NDArray src) {
        if (dst.size != src.size) {
            throw new IllegalArgumentException("copyto: size mismatch " + dst.size + " vs " + src.size);
        }
        for (int i = 0; i < dst.size; i++) {
            if (NDArray.isFloatOrComplex(dst.dtype)) dst.setDouble(i, src.getDouble(i));
            else dst.setLong(i, src.getLong(i));
        }
        return dst;
    }

    /** NumPy {@code np.add(a, b, out=a)} — the general "out" pattern. */
    public static NDArray add(NDArray a, NDArray b, NDArray out) {
        return binaryInto(out, a, b, (x, y) -> x + y, "add(out=)");
    }

    /** NumPy {@code np.multiply(a, b, out=out)}. */
    public static NDArray multiply(NDArray a, NDArray b, NDArray out) {
        return binaryInto(out, a, b, (x, y) -> x * y, "multiply(out=)");
    }

    /** NumPy {@code np.subtract(a, b, out=out)}. */
    public static NDArray subtract(NDArray a, NDArray b, NDArray out) {
        return binaryInto(out, a, b, (x, y) -> x - y, "subtract(out=)");
    }

    // ==================================================================
    // internals
    // ==================================================================

    private static NDArray binaryInPlace(NDArray a, NDArray b, NPArrayUtil.DoubleBinaryOp op, String name) {
        if (a == null || b == null) throw new IllegalArgumentException(name + ": operands must not be null");
        if (!Arrays.equals(a.shape, b.shape)) {
            // Broadcasting into `a` is only allowed if the broadcast result equals a.shape.
            long[] bs = NPArrayUtil.broadcastShapes(a.shape, b.shape);
            if (!Arrays.equals(bs, a.shape)) {
                throw new IllegalArgumentException(
                        name + ": non-broadcastable output operand with shape " + Arrays.toString(bs)
                                + " doesn't match the broadcast shape " + Arrays.toString(a.shape));
            }
            long[] bSt = NPArrayUtil.stridesOf(b.shape);
            long[] oSt = NPArrayUtil.stridesOf(a.shape);
            int[] idx = new int[a.shape.length];
            for (int flat = 0; flat < a.size; flat++) {
                NPArrayUtil.fillMultiIndex(flat, a.shape, oSt, idx);
                double bv = b.getDouble(NPArrayUtil.broadcastIndex(idx, b.shape, bSt));
                a.setDouble(flat, op.apply(a.getDouble(flat), bv));
            }
            return a;
        }
        for (int i = 0; i < a.size; i++) {
            a.setDouble(i, op.apply(a.getDouble(i), b.getDouble(i)));
        }
        return a;
    }

    private static NDArray unaryInPlace(NDArray a, NPArrayUtil.DoubleOp op, String name) {
        if (a == null) throw new IllegalArgumentException(name + ": operand must not be null");
        for (int i = 0; i < a.size; i++) a.setDouble(i, op.apply(a.getDouble(i)));
        return a;
    }

    private static NDArray unaryBoolInPlace(NDArray a, NPArrayUtil.BoolOp op) {
        if (a == null) throw new IllegalArgumentException("operand must not be null");
        for (int i = 0; i < a.size; i++) {
            a.setLong(i, op.apply(a.getDouble(i)) ? 1 : 0);
        }
        return a;
    }

    private static NDArray binaryBoolInPlace(NDArray a, NDArray b, NPArrayUtil.BoolBinaryOp op) {
        if (a == null || b == null) throw new IllegalArgumentException("operands must not be null");
        if (!Arrays.equals(a.shape, b.shape)) {
            long[] bs = NPArrayUtil.broadcastShapes(a.shape, b.shape);
            if (!Arrays.equals(bs, a.shape)) {
                throw new IllegalArgumentException("non-broadcastable output operand");
            }
            long[] bSt = NPArrayUtil.stridesOf(b.shape);
            long[] oSt = NPArrayUtil.stridesOf(a.shape);
            int[] idx = new int[a.shape.length];
            for (int flat = 0; flat < a.size; flat++) {
                NPArrayUtil.fillMultiIndex(flat, a.shape, oSt, idx);
                double av = a.getDouble(flat);
                double bv = b.getDouble(NPArrayUtil.broadcastIndex(idx, b.shape, bSt));
                a.setLong(flat, op.apply(av, bv) ? 1 : 0);
            }
            return a;
        }
        for (int i = 0; i < a.size; i++) {
            a.setLong(i, op.apply(a.getDouble(i), b.getDouble(i)) ? 1 : 0);
        }
        return a;
    }

    private static NDArray binaryInto(NDArray out, NDArray a, NDArray b,
                                      NPArrayUtil.DoubleBinaryOp op, String name) {
        if (out == null || a == null || b == null) {
            throw new IllegalArgumentException(name + ": operands must not be null");
        }
        long[] shape = NPArrayUtil.broadcastShapes(a.shape, b.shape);
        if (!Arrays.equals(shape, out.shape)) {
            throw new IllegalArgumentException(
                    name + ": output shape " + Arrays.toString(out.shape)
                            + " does not match broadcast shape " + Arrays.toString(shape));
        }
        long[] aSt = NPArrayUtil.stridesOf(a.shape);
        long[] bSt = NPArrayUtil.stridesOf(b.shape);
        long[] oSt = NPArrayUtil.stridesOf(shape);
        int[] idx = new int[shape.length];
        for (int flat = 0; flat < out.size; flat++) {
            NPArrayUtil.fillMultiIndex(flat, shape, oSt, idx);
            double av = a.getDouble(NPArrayUtil.broadcastIndex(idx, a.shape, aSt));
            double bv = b.getDouble(NPArrayUtil.broadcastIndex(idx, b.shape, bSt));
            out.setDouble(flat, op.apply(av, bv));
        }
        return out;
    }

    private static void copyBack(NDArray dst, NDArray src) {
        for (int i = 0; i < dst.size; i++) {
            if (NDArray.isFloatOrComplex(dst.dtype)) dst.setDouble(i, src.getDouble(i));
            else dst.setLong(i, src.getLong(i));
        }
    }

    /** Tiny helper enabling fluent chaining without a wrapper class. */
    private static NDArray also(NDArray a) { return a; }

    private static long gcdLong(long a, long b) {
        a = Math.abs(a); b = Math.abs(b);
        while (b != 0) { long t = b; b = a % b; a = t; }
        return a;
    }
}
