/*
 * Copyright (C) 2024-2025 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
package org.bytedeco.pytorch.rl.gymnasium.utils;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;

/**
 * NumPy-compatible elementary transcendental functions.
 *
 * <h2>★ Why this class exists ★</h2>
 *
 * <p>The MuJoCo observation vectors contain {@code sin} / {@code cos} of the
 * joint angles (InvertedDoublePendulum, Reacher, …).  NumPy evaluates those
 * with the platform's C library, and so does Python's {@code math} module —
 * but Java's {@code Math.cos} / {@code StrictMath.cos} use the bundled
 * fdlibm implementation, which is correctly rounded but <b>not</b> bit
 * identical to glibc/Apple's libm.  The difference is one unit in the last
 * place (1&nbsp;ulp), e.g.:</p>
 *
 * <pre>{@code
 * x                = 0.08541010233200015
 * NumPy / libm cos = 0x1.fe223682e4227p-1
 * Java  Math.cos  = 0x1.fe223682e4228p-1   <-- 1 ulp off
 * }</pre>
 *
 * <p>A 1&nbsp;ulp difference in an observation is enough to break the
 * bit-exactness of a trajectory comparison, so this class routes the
 * trigonometric calls through the <b>platform's own libm</b> via the
 * Foreign Function &amp; Memory API.  That is the very same code NumPy
 * calls, so the results are bit-identical.</p>
 *
 * <p>If the native library cannot be opened (for example on a platform
 * without {@code libm}), the class transparently falls back to
 * {@link Math}, which is still correctly rounded — the parity then holds up
 * to 1&nbsp;ulp instead of exactly.</p>
 */
public final class NumPyMath {

    /** The {@code cos} entry point of the platform's libm. */
    private static final MethodHandle LIBM_COS;

    /** The {@code sin} entry point of the platform's libm. */
    private static final MethodHandle LIBM_SIN;

    /** The {@code pow} entry point of the platform's libm. */
    private static final MethodHandle LIBM_POW;

    /** Whether the native libm could be resolved. */
    private static final boolean NATIVE;

    static {
        MethodHandle cos = null;
        MethodHandle sin = null;
        MethodHandle pow = null;
        boolean nativeOk = false;
        try {
            Linker linker = Linker.nativeLinker();
            SymbolLookup lookup = resolveLibm();
            if (lookup != null) {
                FunctionDescriptor desc = FunctionDescriptor.of(
                        ValueLayout.JAVA_DOUBLE, ValueLayout.JAVA_DOUBLE);
                cos = linker.downcallHandle(lookup.find("cos").orElseThrow(), desc);
                sin = linker.downcallHandle(lookup.find("sin").orElseThrow(), desc);
                FunctionDescriptor powDesc = FunctionDescriptor.of(
                        ValueLayout.JAVA_DOUBLE, ValueLayout.JAVA_DOUBLE,
                        ValueLayout.JAVA_DOUBLE);
                pow = linker.downcallHandle(lookup.find("pow").orElseThrow(), powDesc);
                nativeOk = true;
            }
        } catch (Throwable t) {
            cos = null;
            sin = null;
            pow = null;
            nativeOk = false;
        }
        LIBM_COS = cos;
        LIBM_SIN = sin;
        LIBM_POW = pow;
        NATIVE = nativeOk;
    }

    private NumPyMath() {
    }

    /**
     * Locate the platform's {@code libm}.
     *
     * @return the symbol lookup, or {@code null} when it cannot be found
     */
    private static SymbolLookup resolveLibm() {
        String[] candidates = {
                "/usr/lib/libm.dylib",       // macOS
                "/usr/lib/libm.so.6",        // glibc
                "/lib/x86_64-linux-gnu/libm.so.6",
                "/usr/lib/libm.so",
                "libm.so.6",
                "libm.dylib"
        };
        for (String c : candidates) {
            try {
                return SymbolLookup.libraryLookup(c, Arena.global());
            } catch (Throwable ignored) {
                // try the next candidate
            }
        }
        return null;
    }

    /**
     * Whether the native libm is being used.
     *
     * @return {@code true} when the platform's libm was resolved
     */
    public static boolean isNative() {
        return NATIVE;
    }

    /**
     * NumPy's {@code np.cos} — the platform libm's {@code cos}.
     *
     * @param x the argument
     * @return the cosine
     */
    public static double cos(double x) {
        if (NATIVE) {
            try {
                return (double) LIBM_COS.invokeExact(x);
            } catch (Throwable t) {
                // fall through to the pure-Java implementation
            }
        }
        return Math.cos(x);
    }

    /**
     * NumPy's {@code np.sin} — the platform libm's {@code sin}.
     *
     * @param x the argument
     * @return the sine
     */
    public static double sin(double x) {
        if (NATIVE) {
            try {
                return (double) LIBM_SIN.invokeExact(x);
            } catch (Throwable t) {
                // fall through to the pure-Java implementation
            }
        }
        return Math.sin(x);
    }

    /**
     * NumPy's {@code np.cos} for an array.
     *
     * @param a the source array
     * @return a new array of cosines
     */
    public static double[] cos(double[] a) {
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = cos(a[i]);
        }
        return out;
    }

    /**
     * NumPy's {@code np.sin} for an array.
     *
     * @param a the source array
     * @return a new array of sines
     */
    public static double[] sin(double[] a) {
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = sin(a[i]);
        }
        return out;
    }

    /**
     * NumPy's {@code x ** y} for a Python {@code float} — the platform
     * libm's {@code pow}.
     *
     * <p>★ Why this matters ★ — Python's {@code **} operator on two
     * {@code float}s dispatches to C's {@code pow()}, which is *not* always
     * equal to {@code x * x}.  For example:</p>
     *
     * <pre>{@code
     * x = 1.8308868987041746
     * libm pow(x, 2) = 3.3521468358465905
     * x * x          = 3.3521468358465910    <-- 1 ulp higher
     * }</pre>
     *
     * <p>NumPy follows the same rule for a {@code np.float64} scalar
     * ({@code x ** 2} → {@code pow}), so the Pendulum's
     * {@code angle_normalize(th) ** 2} term needs the libm {@code pow} to
     * stay bit-exact.</p>
     *
     * @param x the base
     * @param y the exponent
     * @return the power
     */
    public static double pow(double x, double y) {
        if (NATIVE) {
            try {
                return (double) LIBM_POW.invokeExact(x, y);
            } catch (Throwable t) {
                // fall through to the pure-Java implementation
            }
        }
        return Math.pow(x, y);
    }

    /**
     * NumPy's {@code x ** 2} for a Python {@code float}.
     *
     * @param x the base
     * @return the square
     */
    public static double square(double x) {
        return pow(x, 2.0);
    }
}
