/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's btVector3.
 * Reference: bullet3-master/src/LinearMath/btVector3.h.
 */
package org.bytedeco.pytorch.rl.bullet3.linearmath;

import java.io.Serializable;

/**
 * 3D vector class. Mirrors {@code btVector3} from Bullet3.
 *
 * <p>Internally stores (x, y, z, w) in a {@code final double[4]} array, where
 * {@code w} is always zero (Bullet3 allocates 16 bytes per vector for SIMD
 * alignment purposes; Java does not require explicit alignment).</p>
 *
 * <p>Following the C++ convention, all mutating methods return {@code this}
 * so calls can be chained:</p>
 * <pre>{@code
 * btVector3 v = new btVector3();
 * v.setX(1).setY(2).setZ(3);
 * }</pre>
 */
public final class btVector3 implements Serializable {
    private static final long serialVersionUID = 1L;

    /** Packed x/y/z/w storage. w is always zero. */
    public final double[] m_floats = new double[4];

    public btVector3() {
        this(0.0, 0.0, 0.0);
    }

    public btVector3(double x, double y, double z) {
        m_floats[0] = x;
        m_floats[1] = y;
        m_floats[2] = z;
        m_floats[3] = 0.0;
    }

    public btVector3(btVector3 other) {
        System.arraycopy(other.m_floats, 0, m_floats, 0, 4);
    }

    public btVector3 copy() {
        return new btVector3(this);
    }

    // ---- Accessors (Python-compatible naming kept side-by-side) ----
    public double x() { return m_floats[0]; }
    public double y() { return m_floats[1]; }
    public double z() { return m_floats[2]; }

    /** Indexed component access (matches Bullet3's {@code vec[i]}). */
    public double get(int i) { return m_floats[i]; }
    
    /**
     * Get element by index (matches Bullet3 API).
     * @param i index 0-2 for x,y,z
     * @return element value
     */
    public double getElement(int i) { return m_floats[i]; }
    public double w() { return m_floats[3]; }
    public double getX() { return m_floats[0]; }
    public double getY() { return m_floats[1]; }
    public double getZ() { return m_floats[2]; }

    public btVector3 setX(double x) { m_floats[0] = x; return this; }
    public btVector3 setY(double y) { m_floats[1] = y; return this; }
    public btVector3 setZ(double z) { m_floats[2] = z; return this; }

    public btVector3 setValue(double x, double y, double z) {
        m_floats[0] = x;
        m_floats[1] = y;
        m_floats[2] = z;
        return this;
    }

    /** Shortcut for {@link #setValue(double, double, double)}. */
    public btVector3 set(double x, double y, double z) { return setValue(x, y, z); }
    /** Shortcut for {@link #setValue(btVector3)}. */
    public btVector3 set(btVector3 other) { return setValue(other); }

    /** Indexed component setter (matches Bullet3's {@code vec[i] = v} syntax). */
    public btVector3 setValue(int i, double v) {
        m_floats[i] = v;
        return this;
    }

    public btVector3 setValue(btVector3 other) {
        m_floats[0] = other.m_floats[0];
        m_floats[1] = other.m_floats[1];
        m_floats[2] = other.m_floats[2];
        return this;
    }

    /** Return raw packed array (x, y, z, w). Caller must not mutate w. */
    public double[] getFloats() {
        return m_floats;
    }

    // ---- Arithmetic (in-place where Bullet3 does it in-place) ----
    public btVector3 add(btVector3 b) {
        m_floats[0] += b.m_floats[0];
        m_floats[1] += b.m_floats[1];
        m_floats[2] += b.m_floats[2];
        return this;
    }

    /** a + b written into {@code out}; returns out. Does not mutate a or b. */
    public static btVector3 add(btVector3 a, btVector3 b, btVector3 out) {
        out.m_floats[0] = a.m_floats[0] + b.m_floats[0];
        out.m_floats[1] = a.m_floats[1] + b.m_floats[1];
        out.m_floats[2] = a.m_floats[2] + b.m_floats[2];
        return out;
    }

    public btVector3 sub(btVector3 b) {
        m_floats[0] -= b.m_floats[0];
        m_floats[1] -= b.m_floats[1];
        m_floats[2] -= b.m_floats[2];
        return this;
    }

    public btVector3 mul(double s) {
        m_floats[0] *= s;
        m_floats[1] *= s;
        m_floats[2] *= s;
        return this;
    }

    // ---- Operator overloading methods for Bullet3 compatibility ----

    /** Operator * overloading: returns new vector = this * scalar */
    public btVector3 op_mul(double s) {
        return new btVector3(m_floats[0] * s, m_floats[1] * s, m_floats[2] * s);
    }

    /** Operator * overloading: returns new vector = this * scalar (int version) */
    public btVector3 op_mul(int s) {
        return op_mul((double) s);
    }

    /** Operator - overloading: returns new vector = this - v */
    public btVector3 op_sub(btVector3 v) {
        return new btVector3(m_floats[0] - v.m_floats[0], m_floats[1] - v.m_floats[1], m_floats[2] - v.m_floats[2]);
    }

    /** Operator + overloading: returns new vector = this + v */
    public btVector3 op_add(btVector3 v) {
        return new btVector3(m_floats[0] + v.m_floats[0], m_floats[1] + v.m_floats[1], m_floats[2] + v.m_floats[2]);
    }

    public btVector3 mul(btVector3 b) {
        m_floats[0] *= b.m_floats[0];
        m_floats[1] *= b.m_floats[1];
        m_floats[2] *= b.m_floats[2];
        return this;
    }

    public btVector3 div(btVector3 b) {
        m_floats[0] /= b.m_floats[0];
        m_floats[1] /= b.m_floats[1];
        m_floats[2] /= b.m_floats[2];
        return this;
    }

    public btVector3 div(double s) {
        return mul(1.0 / s);
    }

    public btVector3 add(double dx, double dy, double dz) {
        m_floats[0] += dx;
        m_floats[1] += dy;
        m_floats[2] += dz;
        return this;
    }

    public btVector3 sub(double dx, double dy, double dz) {
        m_floats[0] -= dx;
        m_floats[1] -= dy;
        m_floats[2] -= dz;
        return this;
    }

    /** In-place BLAS axpy: this += s * b. */
    public btVector3 weightedAdd(btVector3 b, double s) {
        m_floats[0] += s * b.m_floats[0];
        m_floats[1] += s * b.m_floats[1];
        m_floats[2] += s * b.m_floats[2];
        return this;
    }

    // ---- Products ----
    public double dot(btVector3 b) {
        return m_floats[0] * b.m_floats[0]
             + m_floats[1] * b.m_floats[1]
             + m_floats[2] * b.m_floats[2];
    }

    public double length2() {
        return dot(this);
    }

    public double length() {
        return Math.sqrt(length2());
    }

    public double distance2(btVector3 b) {
        double dx = m_floats[0] - b.m_floats[0];
        double dy = m_floats[1] - b.m_floats[1];
        double dz = m_floats[2] - b.m_floats[2];
        return dx * dx + dy * dy + dz * dz;
    }

    public double distance(btVector3 b) {
        return Math.sqrt(distance2(b));
    }

    public btVector3 cross(btVector3 b) {
        double x = m_floats[1] * b.m_floats[2] - m_floats[2] * b.m_floats[1];
        double y = m_floats[2] * b.m_floats[0] - m_floats[0] * b.m_floats[2];
        double z = m_floats[0] * b.m_floats[1] - m_floats[1] * b.m_floats[0];
        m_floats[0] = x;
        m_floats[1] = y;
        m_floats[2] = z;
        return this;
    }

    // ---- Normalization ----
    public double safeNorm() {
        double l2 = length2();
        if (l2 < btScalar.SIMD_EPSILON * btScalar.SIMD_EPSILON) {
            return 0.0;
        }
        return Math.sqrt(l2);
    }

    public btVector3 normalize() {
        double l = safeNorm();
        if (l > 0.0) {
            mul(1.0 / l);
        }
        return this;
    }

    /**
     * Returns a normalized copy without modifying this vector.
     * @return New normalized vector
     */
    public btVector3 normalized() {
        btVector3 result = new btVector3(this);
        return result.normalize();
    }

    public btVector3 safeNormalize() {
        double l2 = length2();
        if (l2 >= btScalar.SIMD_EPSILON * btScalar.SIMD_EPSILON) {
            double l = Math.sqrt(l2);
            m_floats[0] /= l;
            m_floats[1] /= l;
            m_floats[2] /= l;
        }
        return this;
    }

    // ---- Misc in-place ops ----
    public btVector3 negate() {
        m_floats[0] = -m_floats[0];
        m_floats[1] = -m_floats[1];
        m_floats[2] = -m_floats[2];
        return this;
    }

    public btVector3 absolute() {
        m_floats[0] = Math.abs(m_floats[0]);
        m_floats[1] = Math.abs(m_floats[1]);
        m_floats[2] = Math.abs(m_floats[2]);
        return this;
    }

    public btVector3 clamp(btVector3 lo, btVector3 hi) {
        m_floats[0] = btScalar.btClamp(m_floats[0], lo.m_floats[0], hi.m_floats[0]);
        m_floats[1] = btScalar.btClamp(m_floats[1], lo.m_floats[1], hi.m_floats[1]);
        m_floats[2] = btScalar.btClamp(m_floats[2], lo.m_floats[2], hi.m_floats[2]);
        return this;
    }

    public btVector3 setZero() {
        m_floats[0] = 0.0;
        m_floats[1] = 0.0;
        m_floats[2] = 0.0;
        return this;
    }

    public boolean isZero() {
        return length2() < btScalar.SIMD_EPSILON * btScalar.SIMD_EPSILON;
    }

    public boolean fuzzyZero() {
        return length2() < btScalar.SIMD_EPSILON * btScalar.SIMD_EPSILON;
    }

    /** Return the index of the largest-magnitude component (0=x, 1=y, 2=z). */
    public int maxAxis() {
        if (Math.abs(m_floats[0]) >= Math.abs(m_floats[1])
            && Math.abs(m_floats[0]) >= Math.abs(m_floats[2])) return 0;
        if (Math.abs(m_floats[1]) >= Math.abs(m_floats[2])) return 1;
        return 2;
    }

    public int minAxis() {
        if (Math.abs(m_floats[0]) <= Math.abs(m_floats[1])
            && Math.abs(m_floats[0]) <= Math.abs(m_floats[2])) return 0;
        if (Math.abs(m_floats[1]) <= Math.abs(m_floats[2])) return 1;
        return 2;
    }

    /**
     * Find the index of the vector in {@code points} that maximizes the
     * dot product with {@code this}. Writes the resulting dot value
     * into {@code outDot[0]}. Mirrors Bullet3's {@code vec.maxDot()}.
     */
    public int maxDot(btVector3[] points, int n, double[] outDot) {
        if (n <= 0) { outDot[0] = Double.NEGATIVE_INFINITY; return -1; }
        double best = points[0].dot(this);
        int bestIdx = 0;
        for (int i = 1; i < n; i++) {
            double d = points[i].dot(this);
            if (d > best) { best = d; bestIdx = i; }
        }
        outDot[0] = best;
        return bestIdx;
    }

    // ---- Equality ----
    @Override
    public boolean equals(Object obj) {
        if (!(obj instanceof btVector3)) return false;
        btVector3 v = (btVector3) obj;
        return m_floats[0] == v.m_floats[0]
            && m_floats[1] == v.m_floats[1]
            && m_floats[2] == v.m_floats[2];
    }

    @Override
    public int hashCode() {
        long h = Double.doubleToLongBits(m_floats[0]);
        h = 31 * h + Double.doubleToLongBits(m_floats[1]);
        h = 31 * h + Double.doubleToLongBits(m_floats[2]);
        return (int) (h ^ (h >>> 32));
    }

    @Override
    public String toString() {
        return "btVector3(" + m_floats[0] + ", " + m_floats[1] + ", " + m_floats[2] + ")";
    }

    // ---- Static factories ----
    public static btVector3 add(btVector3 a, btVector3 b) {
        return new btVector3(a).add(b);
    }

    public static btVector3 sub(btVector3 a, btVector3 b) {
        return new btVector3(a).sub(b);
    }

    public static btVector3 mul(btVector3 a, double s) {
        return new btVector3(a).mul(s);
    }

    public static double dot(btVector3 a, btVector3 b) {
        return a.dot(b);
    }

    public static double distance(btVector3 a, btVector3 b) {
        return a.distance(b);
    }

    /** {@code out[i] = a[i] * b[i] + c[i] * d[i] + e[i] * f[i]} per Bullet3 dot3. */
    public static btVector3 dot3(btVector3 a, btVector3 b, btVector3 c,
                                 btVector3 d, btVector3 e, btVector3 f,
                                 btVector3 out) {
        out.set(
            a.x() * b.x() + c.x() * d.x() + e.x() * f.x(),
            a.y() * b.y() + c.y() * d.y() + e.y() * f.y(),
            a.z() * b.z() + c.z() * d.z() + e.z() * f.z());
        return out;
    }

    public static btVector3 lerp(btVector3 a, btVector3 b, double t) {
        return new btVector3(
            a.m_floats[0] + (b.m_floats[0] - a.m_floats[0]) * t,
            a.m_floats[1] + (b.m_floats[1] - a.m_floats[1]) * t,
            a.m_floats[2] + (b.m_floats[2] - a.m_floats[2]) * t);
    }

    public static btVector3 cross(btVector3 a, btVector3 b) {
        return new btVector3(a).cross(b);
    }

    // ---- Constants ----
    public static final btVector3 ZERO = new btVector3(0, 0, 0);
    public static final btVector3 X_AXIS = new btVector3(1, 0, 0);
    public static final btVector3 Y_AXIS = new btVector3(0, 1, 0);
    public static final btVector3 Z_AXIS = new btVector3(0, 0, 1);
}
