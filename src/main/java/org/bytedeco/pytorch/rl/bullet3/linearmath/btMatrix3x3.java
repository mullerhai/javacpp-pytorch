/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's btMatrix3x3.
 * Reference: bullet3-master/src/LinearMath/btMatrix3x3.h.
 */
package org.bytedeco.pytorch.rl.bullet3.linearmath;

import java.io.Serializable;

/**
 * 3x3 rotation matrix.
 *
 * <p><b>Storage convention:</b> column-major in {@link #m_el}. Concretely
 * {@code m_el[c]} is column {@code c}; {@code m_el[c].x()}, {@code .y()},
 * {@code .z()} are rows 0, 1, 2 of that column, equivalently the matrix
 * entry {@code M[r=0..2][c]}. This matches Bullet3's layout exactly.</p>
 *
 * <p><b>setValue convention:</b> arguments are given in row-major form to
 * match the original C++ API {@code setValue(xx, xy, xz, yx, yy, yz, zx,
 * zy, zz)} where {@code M[r][c]} names the entry at row {@code r}, column
 * {@code c}.</p>
 */
public final class btMatrix3x3 implements Serializable {
    private static final long serialVersionUID = 1L;

    public final btVector3[] m_el = new btVector3[] {
        new btVector3(),
        new btVector3(),
        new btVector3()
    };

    public btMatrix3x3() {
        setIdentity();
    }

    public btMatrix3x3(btQuaternion q) {
        setRotation(q);
    }

    public btMatrix3x3(btMatrix3x3 other) {
        setValue(other);
    }

    public btMatrix3x3 copy() {
        return new btMatrix3x3(this);
    }

    /** Row-major constructor matching Bullet3's {@code setValue(xx, xy, xz, ...)}. */
    public btMatrix3x3(double xx, double xy, double xz,
                       double yx, double yy, double yz,
                       double zx, double zy, double zz) {
        setValue(xx, xy, xz, yx, yy, yz, zx, zy, zz);
    }

    public btMatrix3x3 setIdentity() {
        m_el[0].setValue(1, 0, 0);
        m_el[1].setValue(0, 1, 0);
        m_el[2].setValue(0, 0, 1);
        return this;
    }

    public btMatrix3x3 setZero() {
        m_el[0].setValue(0, 0, 0);
        m_el[1].setValue(0, 0, 0);
        m_el[2].setValue(0, 0, 0);
        return this;
    }

    /** Row-major: {@code setValue(xx, xy, xz, yx, yy, yz, zx, zy, zz)}. */
    public btMatrix3x3 setValue(double xx, double xy, double xz,
                                double yx, double yy, double yz,
                                double zx, double zy, double zz) {
        // Column 0 holds row 0,1,2 entries of column 0 = (m[0][0], m[1][0], m[2][0]) = (xx, yx, zx)
        m_el[0].setValue(xx, yx, zx);
        m_el[1].setValue(xy, yy, zy);
        m_el[2].setValue(xz, yz, zz);
        return this;
    }

    public btMatrix3x3 setValue(btMatrix3x3 other) {
        m_el[0].setValue(other.m_el[0]);
        m_el[1].setValue(other.m_el[1]);
        m_el[2].setValue(other.m_el[2]);
        return this;
    }

    /**
     * Bullet3's setRotation. The supplied arguments row-by-row are the
     * entries of the matrix, so we re-pack them into column-major
     * {@code m_el} storage.
     */
    public btMatrix3x3 setRotation(btQuaternion q) {
        double d = q.length2();
        if (d < btScalar.SIMD_EPSILON * btScalar.SIMD_EPSILON) {
            return setIdentity();
        }
        double s = 2.0 / d;
        double xs = q.x() * s;
        double ys = q.y() * s;
        double zs = q.z() * s;
        double wx = q.w() * xs;
        double wy = q.w() * ys;
        double wz = q.w() * zs;
        double xx = q.x() * xs;
        double xy = q.x() * ys;
        double xz = q.x() * zs;
        double yy = q.y() * ys;
        double yz = q.y() * zs;
        double zz = q.z() * zs;
        double r00 = 1.0 - (yy + zz);
        double r01 = xy - wz;
        double r02 = xz + wy;
        double r10 = xy + wz;
        double r11 = 1.0 - (xx + zz);
        double r12 = yz - wx;
        double r20 = xz - wy;
        double r21 = yz + wx;
        double r22 = 1.0 - (xx + yy);
        // column 0 = (r00, r10, r20); column 1 = (r01, r11, r21); column 2 = (r02, r12, r22)
        m_el[0].setValue(r00, r10, r20);
        m_el[1].setValue(r01, r11, r21);
        m_el[2].setValue(r02, r12, r22);
        return this;
    }

    /**
     * Shepperd's method for recovering rotation quaternion from a
     * rotation matrix. The signs here match {@code btMatrix3x3::setRotation}
     * in Bullet3, ensuring a consistent round trip.
     */
    public btQuaternion getRotation(btQuaternion q) {
        double trace = m_el[0].x() + m_el[1].y() + m_el[2].z();
        double qx, qy, qz, qw;
        if (trace > 0.0) {
            double s = Math.sqrt(trace + 1.0);
            qw = 0.5 * s;
            s = 0.5 / s;
            // qx = (m[2][1] - m[1][2]) / (4*qw), etc.
            qx = (m_el[1].z() - m_el[2].y()) * s;
            qy = (m_el[2].x() - m_el[0].z()) * s;
            qz = (m_el[0].y() - m_el[1].x()) * s;
        } else {
            int i, j, k;
            if (m_el[0].x() < m_el[1].y()) {
                if (m_el[1].y() < m_el[2].z()) { i = 2; j = 0; k = 1; }
                else                              { i = 1; j = 2; k = 0; }
            } else {
                if (m_el[0].x() < m_el[2].z()) { i = 2; j = 0; k = 1; }
                else                              { i = 0; j = 1; k = 2; }
            }
            double x = entry(i, i) - entry(j, j) - entry(k, k) + 1.0;
            double s = Math.sqrt(x);
            double ti = 0.5 * s;
            s = 0.5 / s;
            // Standard Shepperd signs (consistent with setRotation).
            double qwTmp = (entry(j, k) - entry(k, j)) * s;
            double qj    = (entry(i, j) + entry(j, i)) * s;
            double qk    = (entry(i, k) + entry(k, i)) * s;
            if (i == 0) { qx = ti; qy = qj; qz = qk; }
            else if (i == 1) { qy = ti; qx = qj; qz = qk; }
            else             { qz = ti; qx = qj; qy = qk; }
            qw = qwTmp;
        }
        q.setValue(qx, qy, qz, qw);
        return q;
    }

    private double entry(int row, int col) {
        switch (col) {
            case 0:
                return row == 0 ? m_el[0].x() : row == 1 ? m_el[0].y() : m_el[0].z();
            case 1:
                return row == 0 ? m_el[1].x() : row == 1 ? m_el[1].y() : m_el[1].z();
            default:
                return row == 0 ? m_el[2].x() : row == 1 ? m_el[2].y() : m_el[2].z();
        }
    }

    public double determinant() {
        return m_el[0].x() * (m_el[1].y() * m_el[2].z() - m_el[1].z() * m_el[2].y())
             + m_el[1].x() * (m_el[1].z() * m_el[2].x() - m_el[1].x() * m_el[2].z())
             + m_el[2].x() * (m_el[1].x() * m_el[2].y() - m_el[1].y() * m_el[2].x());
    }

    public btMatrix3x3 transpose() {
        double t = m_el[0].y(); m_el[0].setY(m_el[1].x()); m_el[1].setX(t);
        t = m_el[0].z(); m_el[0].setZ(m_el[2].x()); m_el[2].setX(t);
        t = m_el[1].z(); m_el[1].setZ(m_el[2].y()); m_el[2].setY(t);
        return this;
    }

    public btMatrix3x3 transposed(btMatrix3x3 out) {
        out.setValue(
            m_el[0].x(), m_el[0].y(), m_el[0].z(),
            m_el[1].x(), m_el[1].y(), m_el[1].z(),
            m_el[2].x(), m_el[2].y(), m_el[2].z());
        return out;
    }

    /** Inverse using the standard adjugate/determinant formula. */
    public btMatrix3x3 inverse() {
        double det = determinant();
        if (Math.abs(det) < btScalar.SIMD_EPSILON) {
            return setIdentity();
        }
        double inv = 1.0 / det;
        double r00 = (m_el[1].y() * m_el[2].z() - m_el[1].z() * m_el[2].y()) * inv;
        double r01 = (m_el[1].z() * m_el[2].x() - m_el[1].x() * m_el[2].z()) * inv;
        double r02 = (m_el[1].x() * m_el[2].y() - m_el[1].y() * m_el[2].x()) * inv;
        double r10 = (m_el[2].z() * m_el[0].y() - m_el[2].y() * m_el[0].z()) * inv;
        double r11 = (m_el[0].x() * m_el[2].z() - m_el[2].x() * m_el[0].z()) * inv;
        double r12 = (m_el[2].x() * m_el[0].y() - m_el[0].x() * m_el[2].y()) * inv;
        double r20 = (m_el[0].y() * m_el[1].z() - m_el[0].z() * m_el[1].y()) * inv;
        double r21 = (m_el[1].x() * m_el[0].z() - m_el[0].x() * m_el[1].z()) * inv;
        double r22 = (m_el[0].x() * m_el[1].y() - m_el[0].y() * m_el[1].x()) * inv;
        setValue(r00, r01, r02, r10, r11, r12, r20, r21, r22);
        return this;
    }

    /** Apply rotation matrix to a vector: {@code out = M * v}. */
    public btVector3 transform(btVector3 v) {
        return new btVector3(
            m_el[0].x() * v.x() + m_el[1].x() * v.y() + m_el[2].x() * v.z(),
            m_el[0].y() * v.x() + m_el[1].y() * v.y() + m_el[2].y() * v.z(),
            m_el[0].z() * v.x() + m_el[1].z() * v.y() + m_el[2].z() * v.z());
    }

    public void transform(btVector3 v, btVector3 out) {
        out.setValue(
            m_el[0].x() * v.x() + m_el[1].x() * v.y() + m_el[2].x() * v.z(),
            m_el[0].y() * v.x() + m_el[1].y() * v.y() + m_el[2].y() * v.z(),
            m_el[0].z() * v.x() + m_el[1].z() * v.y() + m_el[2].z() * v.z());
    }

    /**
     * Bullet3-compatible multiplication: {@code this = m * this}.
     * This matches {@code operator*=(m)} in {@code btMatrix3x3}.
     *
     * <p>{@code result[i][j] = sum_k m[i][k] * this[k][j]} where
     * {@code M[i][k] = m.m_el[k].{i}()} and {@code this[k][j] = m_el[j].{k}()}.</p>
     */
    public btMatrix3x3 mul(btMatrix3x3 m) {
        // M[i][k] for i,k in 0..2:
        double m00 = m.m_el[0].x(), m01 = m.m_el[1].x(), m02 = m.m_el[2].x();
        double m10 = m.m_el[0].y(), m11 = m.m_el[1].y(), m12 = m.m_el[2].y();
        double m20 = m.m_el[0].z(), m21 = m.m_el[1].z(), m22 = m.m_el[2].z();
        // this[k][j] for k,j in 0..2:
        double t00 = m_el[0].x(), t01 = m_el[1].x(), t02 = m_el[2].x();
        double t10 = m_el[0].y(), t11 = m_el[1].y(), t12 = m_el[2].y();
        double t20 = m_el[0].z(), t21 = m_el[1].z(), t22 = m_el[2].z();
        double r00 = m00 * t00 + m01 * t10 + m02 * t20;
        double r01 = m00 * t01 + m01 * t11 + m02 * t21;
        double r02 = m00 * t02 + m01 * t12 + m02 * t22;
        double r10 = m10 * t00 + m11 * t10 + m12 * t20;
        double r11 = m10 * t01 + m11 * t11 + m12 * t21;
        double r12 = m10 * t02 + m11 * t12 + m12 * t22;
        double r20 = m20 * t00 + m21 * t10 + m22 * t20;
        double r21 = m20 * t01 + m21 * t11 + m22 * t21;
        double r22 = m20 * t02 + m21 * t12 + m22 * t22;
        setValue(r00, r01, r02, r10, r11, r12, r20, r21, r22);
        return this;
    }

    /**
     * Standard left-side multiplication: {@code this = this * m}.
     * Useful for composing rotations in the conventional physics order
     * (apply {@code m} first, then {@code this}).
     *
     * <p>{@code result[i][j] = sum_k this[i][k] * m[k][j]}.</p>
     */
    public btMatrix3x3 mulLeft(btMatrix3x3 m) {
        // this[i][k] = m_el[k].{i}()
        double t00 = m_el[0].x(), t01 = m_el[0].y(), t02 = m_el[0].z();
        double t10 = m_el[1].x(), t11 = m_el[1].y(), t12 = m_el[1].z();
        double t20 = m_el[2].x(), t21 = m_el[2].y(), t22 = m_el[2].z();
        // m[k][j] = m.m_el[j].{k}()
        double m00 = m.m_el[0].x(), m01 = m.m_el[0].y(), m02 = m.m_el[0].z();
        double m10 = m.m_el[1].x(), m11 = m.m_el[1].y(), m12 = m.m_el[1].z();
        double m20 = m.m_el[2].x(), m21 = m.m_el[2].y(), m22 = m.m_el[2].z();
        double r00 = t00 * m00 + t01 * m10 + t02 * m20;
        double r01 = t00 * m01 + t01 * m11 + t02 * m21;
        double r02 = t00 * m02 + t01 * m12 + t02 * m22;
        double r10 = t10 * m00 + t11 * m10 + t12 * m20;
        double r11 = t10 * m01 + t11 * m11 + t12 * m21;
        double r12 = t10 * m02 + t11 * m12 + t12 * m22;
        double r20 = t20 * m00 + t21 * m10 + t22 * m20;
        double r21 = t20 * m01 + t21 * m11 + t22 * m21;
        double r22 = t20 * m02 + t21 * m12 + t22 * m22;
        setValue(r00, r01, r02, r10, r11, r12, r20, r21, r22);
        return this;
    }

    @Override
    public boolean equals(Object obj) {
        if (!(obj instanceof btMatrix3x3)) return false;
        btMatrix3x3 m = (btMatrix3x3) obj;
        return m_el[0].equals(m.m_el[0])
            && m_el[1].equals(m.m_el[1])
            && m_el[2].equals(m.m_el[2]);
    }

    @Override
    public int hashCode() {
        return m_el[0].hashCode() ^ m_el[1].hashCode() ^ m_el[2].hashCode();
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("btMatrix3x3(\n  ");
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                if (c > 0) sb.append(", ");
                switch (r) {
                    case 0: sb.append(m_el[c].x()); break;
                    case 1: sb.append(m_el[c].y()); break;
                    default: sb.append(m_el[c].z());
                }
            }
            sb.append(r < 2 ? ",\n  " : ")");
        }
        return sb.toString();
    }

    public static final btMatrix3x3 IDENTITY = new btMatrix3x3();

    /** Element-wise absolute value, used for conservative AABB bounds. */
    public btMatrix3x3 absolute() {
        return new btMatrix3x3(
            Math.abs(m_el[0].x()), Math.abs(m_el[1].x()), Math.abs(m_el[2].x()),
            Math.abs(m_el[0].y()), Math.abs(m_el[1].y()), Math.abs(m_el[2].y()),
            Math.abs(m_el[0].z()), Math.abs(m_el[1].z()), Math.abs(m_el[2].z()));
    }

    /**
     * Column-major 4x4 OpenGL matrix layout:
     * <pre>
     *   [ m_el[0].x  m_el[1].x  m_el[2].x  0 ]
     *   [ m_el[0].y  m_el[1].y  m_el[2].y  0 ]
     *   [ m_el[0].z  m_el[1].z  m_el[2].z  0 ]
     *   [     0          0          0       1 ]
     * </pre>
     */
    public void getOpenGLMatrix(double[] m) {
        m[0]  = m_el[0].x(); m[1]  = m_el[0].y(); m[2]  = m_el[0].z(); m[3]  = 0.0;
        m[4]  = m_el[1].x(); m[5]  = m_el[1].y(); m[6]  = m_el[1].z(); m[7]  = 0.0;
        m[8]  = m_el[2].x(); m[9]  = m_el[2].y(); m[10] = m_el[2].z(); m[11] = 0.0;
        m[12] = 0.0;          m[13] = 0.0;          m[14] = 0.0;          m[15] = 1.0;
    }

    /**
     * Get a column of the matrix as a vector.
     * @param col Column index (0, 1, or 2)
     * @return The column vector
     */
    public btVector3 getColumn(int col) {
        if (col < 0 || col > 2) {
            throw new IllegalArgumentException("Column index must be 0, 1, or 2");
        }
        return m_el[col];
    }

    /**
     * Get matrix element at (row, col).
     * @param row Row index (0, 1, or 2)
     * @param col Column index (0, 1, or 2)
     * @return The element value
     */
    public double getElement(int row, int col) {
        if (row < 0 || row > 2 || col < 0 || col > 2) {
            throw new IllegalArgumentException("Row and column indices must be 0, 1, or 2");
        }
        // m_el[col] is column col; m_el[col].{x,y,z}() gives row 0, 1, 2
        switch (row) {
            case 0: return m_el[col].x();
            case 1: return m_el[col].y();
            default: return m_el[col].z();
        }
    }
}