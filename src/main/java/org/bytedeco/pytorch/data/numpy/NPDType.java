package org.bytedeco.pytorch.data.numpy;

import java.util.Arrays;

/**
 * NumPy 2.x <em>type promotion</em> (NEP 50) rules.
 *
 * <p>NumPy 2.0 replaced the legacy "value-based casting" with a much stricter
 * <em>same-kind</em> promotion table. This class implements that table so that
 * our pure-Java array layer behaves like NumPy 2.x when mixing dtypes.</p>
 *
 * <p>The promotion lattice, from strongest to weakest:</p>
 * <pre>
 *   bool &lt; int8 &lt; uint8 &lt; int16 &lt; uint16 &lt; int32 &lt; uint32 &lt; int64 &lt; uint64
 *         &lt; float16 &lt; float32 &lt; float64 &lt; complex64 &lt; complex128
 * </pre>
 *
 * <p>Python scalars follow NEP 50 "weak" promotion: a Python {@code int} or
 * {@code float} never upcasts a float32/float16 array (only float64 arrays are
 * affected), while a Python {@code bool} behaves like a 0-d bool array.</p>
 */
public final class NPDType {
    private NPDType() {}

    /** Canonical ordering index of each dtype on the promotion lattice (higher wins). */
    private static int rank(DType d) {
        switch (d) {
            case BOOL: return 0;
            case INT8: return 1;
            case UINT8: return 2;
            case INT16: return 3;
            case INT32: return 4;
            case INT64: return 5;
            case FLOAT16: return 6;
            case FLOAT32: return 7;
            case FLOAT64: return 8;
            case COMPLEX64: return 9;
            case COMPLEX128: return 10;
            default: return 8;
        }
    }

    /** True when {@code from} can be safely cast to {@code to} without losing information. */
    public static boolean canCast(DType from, DType to) {
        if (from == to) return true;
        // complex -> real is never a safe (value preserving) cast
        if (from.isComplex() && !to.isComplex()) return false;
        if (!from.isComplex() && to.isComplex()) return true; // always representable
        if (to == DType.BOOL) return true;
        if (from == DType.BOOL) return true;
        return rank(to) >= rank(from);
    }

    /**
     * NumPy 2.x result type of two arrays (strong promotion).
     *
     * <p>Within the same kind (int/int, float/float, complex/complex) the larger
     * wins. Across kinds, the result is the larger kind — but note NumPy 2.x
     * promotes int64 + float32 to <b>float64</b>, because int64 cannot be exactly
     * represented in float32. This matches {@code np.result_type(np.int64, np.float32)}
     * which yields {@code float64}.</p>
     */
    public static DType resultType(DType a, DType b) {
        if (a == null) return b;
        if (b == null) return a;
        if (a == b) return a;

        boolean aC = a.isComplex(), bC = b.isComplex();
        boolean aF = isFloat(a), bF = isFloat(b);
        boolean aI = isInt(a), bI = isInt(b);

        // complex wins over everything
        if (aC || bC) {
            DType complex = aC ? a : b;
            DType other = aC ? b : a;
            if (complex == DType.COMPLEX128) return DType.COMPLEX128;
            if (complex == DType.COMPLEX64) {
                // complex64 + any 64-bit real -> complex128
                if (other == DType.FLOAT64 || other == DType.COMPLEX64 || other == DType.COMPLEX128) {
                    return DType.COMPLEX128;
                }
                return DType.COMPLEX64;
            }
            return DType.COMPLEX128;
        }

        // float + float -> wider
        if (aF && bF) return rank(a) >= rank(b) ? a : b;

        // float + int -> float64 unless both are narrow enough for float32
        if (aF || bF) {
            DType f = aF ? a : b;
            DType i = aF ? b : a;
            if (f == DType.FLOAT64) return DType.FLOAT64;
            if (f == DType.FLOAT16) {
                // float16 + int64 -> float64 (int64 not representable in float16)
                if (i == DType.INT64) return DType.FLOAT64;
                return DType.FLOAT16;
            }
            // float32
            if (i == DType.INT64) return DType.FLOAT64;
            if (i == DType.INT32 || i == DType.UINT8 || i == DType.INT8 || i == DType.INT16) {
                return DType.FLOAT32;
            }
            return DType.FLOAT32;
        }

        // int + int -> wider int
        return rank(a) >= rank(b) ? a : b;
    }

    /**
     * NEP 50 "weak" scalar promotion: the dtype of {@code arr} combined with a
     * Python-like scalar value.
     *
     * @param arr      the array dtype
     * @param isFloat  whether the scalar is a Python float
     * @param isInt    whether the scalar is a Python int
     * @param isBool   whether the scalar is a Python bool
     */
    public static DType resultTypeScalar(DType arr, boolean isFloat, boolean isInt, boolean isBool) {
        if (isBool) return arr; // Python bool is the weakest → never upcasts
        if (isFloat) {
            // A Python float only affects float64 arrays; float32/float16 stay put.
            return arr == DType.FLOAT64 ? DType.FLOAT64 : arr;
        }
        if (isInt) {
            // A Python int only affects integer arrays of lower precision.
            switch (arr) {
                case BOOL:
                case INT8:
                case UINT8:
                case INT16:
                    return DType.INT16;
                case INT32:
                    return DType.INT32;
                default:
                    return arr;
            }
        }
        return arr;
    }

    static boolean isFloat(DType d) {
        return d == DType.FLOAT16 || d == DType.FLOAT32 || d == DType.FLOAT64;
    }

    static boolean isInt(DType d) {
        return d == DType.INT8 || d == DType.UINT8 || d == DType.INT16
                || d == DType.INT32 || d == DType.INT64;
    }

    /** NumPy-style minimum integer dtype able to hold {@code value}. */
    public static DType intDTypeFor(long value) {
        if (value >= Integer.MIN_VALUE && value <= Integer.MAX_VALUE) return DType.INT32;
        return DType.INT64;
    }

    /** NumPy-style minimum float dtype able to hold {@code value} exactly-ish. */
    public static DType floatDTypeFor(double value) {
        if (value == (long) value) {
            long l = (long) value;
            if (l >= Short.MIN_VALUE && l <= Short.MAX_VALUE) return DType.FLOAT16;
        }
        return DType.FLOAT32;
    }

    /** The NumPy dtype name (e.g. {@code "float32"}, {@code "int64"}). */
    public static String name(DType d) {
        switch (d) {
            case FLOAT64: return "float64";
            case FLOAT32: return "float32";
            case FLOAT16: return "float16";
            case INT64: return "int64";
            case INT32: return "int32";
            case INT16: return "int16";
            case INT8: return "int8";
            case UINT8: return "uint8";
            case BOOL: return "bool";
            case COMPLEX64: return "complex64";
            case COMPLEX128: return "complex128";
            default: return d.name().toLowerCase();
        }
    }

    /** The NumPy dtype byte-order descriptor (e.g. {@code "<f4"}). */
    public static String descriptor(DType d) {
        return d.getDescriptor();
    }

    @Override
    public String toString() {
        return Arrays.toString(values());
    }

    private static DType[] values() {
        return DType.values();
    }
}
