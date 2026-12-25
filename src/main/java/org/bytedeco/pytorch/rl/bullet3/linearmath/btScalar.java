/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's LinearMath utilities.
 * Reference: bullet3-master/src/LinearMath/btScalar.h and related headers.
 */
package org.bytedeco.pytorch.rl.bullet3.linearmath;

/**
 * btScalar — global scalar type definitions and helper functions.
 *
 * <p>Bullet3 in C++ uses {@code btScalar} as a typedef that can be either
 * {@code float} or {@code double} depending on a compile-time flag. In this
 * Java port we always use {@code double} for maximum numerical fidelity,
 * matching the reference C++ build configuration
 * ({@code BT_USE_DOUBLE_PRECISION = 1}).</p>
 */
public final class btScalar {

    public static final double SIMD_EPSILON = 1.192092896e-07;
    public static final double SIMD_PI = Math.PI;
    public static final double SIMD_2_PI = 2.0 * Math.PI;
    public static final double SIMD_HALF_PI = Math.PI * 0.5;
    public static final double SIMD_RADS_PER_DEG = Math.PI / 180.0;
    public static final double SIMD_DEGS_PER_RAD = 180.0 / Math.PI;

    public static final double BT_LARGE_DOUBLE = 1.0e30;
    public static final double BT_INFINITY = Double.POSITIVE_INFINITY;
    /** Alias matching Bullet3's {@code SIMD_LARGE_FLOAT}. */
    public static final double SIMD_LARGE_FLOAT = BT_LARGE_DOUBLE;

    private btScalar() {
    }

    public static double btFabs(double x) {
        return Math.abs(x);
    }

    public static double btSqrt(double x) {
        return Math.sqrt(x);
    }

    public static double btSin(double x) {
        return Math.sin(x);
    }

    public static double btCos(double x) {
        return Math.cos(x);
    }

    public static double btAtan2(double y, double x) {
        return Math.atan2(y, x);
    }

    public static double btAcos(double x) {
        return Math.acos(x);
    }

    public static double btAsin(double x) {
        return Math.asin(x);
    }

    public static double btTan(double x) {
        return Math.tan(x);
    }

    public static double btFloor(double x) {
        return Math.floor(x);
    }

    public static double btCeil(double x) {
        return Math.ceil(x);
    }

    public static double btFmod(double a, double b) {
        return a % b;
    }

    public static double btLerp(double a, double b, double t) {
        return a + (b - a) * t;
    }

    public static double btClamp(double x, double lo, double hi) {
        return Math.max(lo, Math.min(hi, x));
    }

    public static double btMin(double a, double b) {
        return Math.min(a, b);
    }

    public static double btMax(double a, double b) {
        return Math.max(a, b);
    }

    public static boolean btFuzzyZero(double x) {
        return Math.abs(x) < SIMD_EPSILON;
    }

    public static boolean btEqual(double a, double b) {
        return Math.abs(a - b) < SIMD_EPSILON;
    }

    public static double btPow(double a, double b) {
        return Math.pow(a, b);
    }

    /** Returns true if {@code a <= x <= b}. */
    public static boolean btInRange(double x, double a, double b) {
        return x >= a && x <= b;
    }

    /** Wrap angle to [-PI, PI]. */
    public static double btNormalizeAngle(double x) {
        while (x > SIMD_PI) x -= SIMD_2_PI;
        while (x < -SIMD_PI) x += SIMD_2_PI;
        return x;
    }
}
