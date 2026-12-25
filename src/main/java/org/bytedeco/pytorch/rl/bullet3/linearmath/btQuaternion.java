/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's btQuaternion.
 * Reference: bullet3-master/src/LinearMath/btQuaternion.h.
 */
package org.bytedeco.pytorch.rl.bullet3.linearmath;

import java.io.Serializable;

/**
 * Unit quaternion (x, y, z, w) following the Hamilton convention used by
 * Bullet3. The {@code w} component encodes the rotation angle
 * ({@code w = cos(angle/2)}).
 */
public final class btQuaternion implements Serializable {
    private static final long serialVersionUID = 1L;

    public final double[] m_floats = new double[4];

    public btQuaternion() {
        setValue(0, 0, 0, 1);
    }

    public btQuaternion(double x, double y, double z, double w) {
        setValue(x, y, z, w);
    }

    public btQuaternion(btQuaternion q) {
        setValue(q.x(), q.y(), q.z(), q.w());
    }

    public btQuaternion copy() {
        return new btQuaternion(this);
    }

    public btQuaternion(btVector3 axis, double angle) {
        setRotation(axis, angle);
    }

    public double x() { return m_floats[0]; }
    public double y() { return m_floats[1]; }
    public double z() { return m_floats[2]; }
    public double w() { return m_floats[3]; }
    public double getX() { return m_floats[0]; }
    public double getY() { return m_floats[1]; }
    public double getZ() { return m_floats[2]; }
    public double getW() { return m_floats[3]; }

    public btQuaternion setX(double x) { m_floats[0] = x; return this; }
    public btQuaternion setY(double y) { m_floats[1] = y; return this; }
    public btQuaternion setZ(double z) { m_floats[2] = z; return this; }
    public btQuaternion setW(double w) { m_floats[3] = w; return this; }

    public btQuaternion setValue(double x, double y, double z, double w) {
        m_floats[0] = x;
        m_floats[1] = y;
        m_floats[2] = z;
        m_floats[3] = w;
        return this;
    }

    public btQuaternion setValue(btQuaternion other) {
        return setValue(other.x(), other.y(), other.z(), other.w());
    }
    
    /** Alias for setValue to match Bullet3 C++ syntax. */
    public btQuaternion set(btQuaternion other) {
        return setValue(other);
    }

    /** Alias for setValue to match Bullet3 C++ syntax (four doubles). */
    public btQuaternion set(double x, double y, double z, double w) {
        return setValue(x, y, z, w);
    }

    /** Alias for setRotation to match Bullet3 C++ syntax. */
    public btQuaternion set(btVector3 axis, double angle) {
        return setRotation(axis, angle);
    }

    /** Hamilton product - alias for mul to match Bullet3 C++ mult naming */
    public btQuaternion mult(btQuaternion q) {
        return mul(q);
    }

    /** Hamilton product with two quaternions - static version */
    public static btQuaternion mult(btQuaternion a, btQuaternion b) {
        return new btQuaternion(a).mul(b);
    }

    /** Construct from a rotation axis and angle in radians. */
    public btQuaternion setRotation(btVector3 axis, double angle) {
        double s = Math.sin(angle * 0.5);
        double c = Math.cos(angle * 0.5);
        m_floats[0] = axis.x() * s;
        m_floats[1] = axis.y() * s;
        m_floats[2] = axis.z() * s;
        m_floats[3] = c;
        return this;
    }

    public double length2() {
        return m_floats[0] * m_floats[0]
             + m_floats[1] * m_floats[1]
             + m_floats[2] * m_floats[2]
             + m_floats[3] * m_floats[3];
    }

    public double length() {
        return Math.sqrt(length2());
    }

    public btQuaternion normalize() {
        double l = length();
        if (l > btScalar.SIMD_EPSILON) {
            double inv = 1.0 / l;
            m_floats[0] *= inv;
            m_floats[1] *= inv;
            m_floats[2] *= inv;
            m_floats[3] *= inv;
        } else {
            setValue(0, 0, 0, 1);
        }
        return this;
    }

    public btQuaternion normalized() {
        return new btQuaternion(this).normalize();
    }

    public btQuaternion conjugate() {
        m_floats[0] = -m_floats[0];
        m_floats[1] = -m_floats[1];
        m_floats[2] = -m_floats[2];
        return this;
    }

    public btQuaternion inverse() {
        double l2 = length2();
        if (l2 < btScalar.SIMD_EPSILON) {
            setValue(0, 0, 0, 1);
            return this;
        }
        double inv = 1.0 / l2;
        m_floats[0] = -m_floats[0] * inv;
        m_floats[1] = -m_floats[1] * inv;
        m_floats[2] = -m_floats[2] * inv;
        m_floats[3] *= inv;
        return this;
    }

    public double dot(btQuaternion q) {
        return m_floats[0] * q.x() + m_floats[1] * q.y()
             + m_floats[2] * q.z() + m_floats[3] * q.w();
    }

    /** Hamilton product {@code this = q1 * q2}. */
    public btQuaternion mul(btQuaternion q) {
        return setValue(
            m_floats[3] * q.x() + m_floats[0] * q.w() + m_floats[1] * q.z() - m_floats[2] * q.y(),
            m_floats[3] * q.y() + m_floats[1] * q.w() + m_floats[2] * q.x() - m_floats[0] * q.z(),
            m_floats[3] * q.z() + m_floats[2] * q.w() + m_floats[0] * q.y() - m_floats[1] * q.x(),
            m_floats[3] * q.w() - m_floats[0] * q.x() - m_floats[1] * q.y() - m_floats[2] * q.z());
    }

    /**
     * Apply quaternion rotation to vector {@code v}: {@code out = q * v * q^-1}.
     */
    public btVector3 rotate(btVector3 v) {
        btVector3 out = new btVector3();
        rotate(v, out);
        return out;
    }

    public btVector3 rotate(btVector3 v, btVector3 out) {
        double rx = m_floats[0];
        double ry = m_floats[1];
        double rz = m_floats[2];
        double rw = m_floats[3];
        double vx = v.x();
        double vy = v.y();
        double vz = v.z();
        // t = 2 * cross(q.xyz, v)
        double tx = 2.0 * (ry * vz - rz * vy);
        double ty = 2.0 * (rz * vx - rx * vz);
        double tz = 2.0 * (rx * vy - ry * vx);
        // cross(q.xyz, t)
        double cx = ry * tz - rz * ty;
        double cy = rz * tx - rx * tz;
        double cz = rx * ty - ry * tx;
        out.setValue(vx + rw * tx + cx, vy + rw * ty + cy, vz + rw * tz + cz);
        return out;
    }

    /** Spherical linear interpolation. */
    public static btQuaternion slerp(btQuaternion q1, btQuaternion q2, double t) {
        double d = q1.dot(q2);
        btQuaternion q2adj = q2;
        if (d < 0.0) {
            q2adj = new btQuaternion(-q2.x(), -q2.y(), -q2.z(), -q2.w());
            d = -d;
        }
        if (d > 0.9995) {
            return new btQuaternion(
                q1.x() * (1 - t) + q2adj.x() * t,
                q1.y() * (1 - t) + q2adj.y() * t,
                q1.z() * (1 - t) + q2adj.z() * t,
                q1.w() * (1 - t) + q2adj.w() * t
            ).normalize();
        }
        double theta = Math.acos(btScalar.btClamp(d, -1.0, 1.0));
        double sinTheta = Math.sin(theta);
        double w1 = Math.sin((1 - t) * theta) / sinTheta;
        double w2 = Math.sin(t * theta) / sinTheta;
        return new btQuaternion(
            q1.x() * w1 + q2adj.x() * w2,
            q1.y() * w1 + q2adj.y() * w2,
            q1.z() * w1 + q2adj.z() * w2,
            q1.w() * w1 + q2adj.w() * w2);
    }

    /** Rotation angle (radians) for the shortest arc. */
    public double getAngle() {
        double s = Math.sqrt(1.0 - m_floats[3] * m_floats[3]);
        if (s < btScalar.SIMD_EPSILON * btScalar.SIMD_EPSILON) return 0.0;
        return 2.0 * Math.acos(btScalar.btClamp(m_floats[3], -1.0, 1.0));
    }

    /** Rotation axis (unit vector). Returns (1,0,0) for the identity quaternion. */
    public btVector3 getAxis() {
        double s2 = 1.0 - m_floats[3] * m_floats[3];
        if (s2 < btScalar.SIMD_EPSILON * btScalar.SIMD_EPSILON) {
            return new btVector3(1, 0, 0);
        }
        double inv = 1.0 / Math.sqrt(s2);
        return new btVector3(m_floats[0] * inv, m_floats[1] * inv, m_floats[2] * inv);
    }

    /** ZYX Euler angles (yaw=Z, pitch=Y, roll=X) in radians. */
    public btQuaternion setEulerZYX(double yawZ, double pitchY, double rollX) {
        double halfRoll = rollX * 0.5;
        double halfPitch = pitchY * 0.5;
        double halfYaw = yawZ * 0.5;
        double cr = Math.cos(halfRoll);
        double sr = Math.sin(halfRoll);
        double cp = Math.cos(halfPitch);
        double sp = Math.sin(halfPitch);
        double cy = Math.cos(halfYaw);
        double sy = Math.sin(halfYaw);
        m_floats[0] = sr * cp * cy - cr * sp * sy;
        m_floats[1] = cr * sp * cy + sr * cp * sy;
        m_floats[2] = cr * cp * sy - sr * sp * cy;
        m_floats[3] = cr * cp * cy + sr * sp * sy;
        return this;
    }

    public btQuaternion setEuler(double yaw, double pitch, double roll) {
        return setEulerZYX(yaw, pitch, roll);
    }

    @Override
    public boolean equals(Object obj) {
        if (!(obj instanceof btQuaternion)) return false;
        btQuaternion q = (btQuaternion) obj;
        return m_floats[0] == q.m_floats[0]
            && m_floats[1] == q.m_floats[1]
            && m_floats[2] == q.m_floats[2]
            && m_floats[3] == q.m_floats[3];
    }

    @Override
    public int hashCode() {
        long h = Double.doubleToLongBits(m_floats[0]);
        h = 31 * h + Double.doubleToLongBits(m_floats[1]);
        h = 31 * h + Double.doubleToLongBits(m_floats[2]);
        h = 31 * h + Double.doubleToLongBits(m_floats[3]);
        return (int) (h ^ (h >>> 32));
    }

    @Override
    public String toString() {
        return "btQuaternion(" + m_floats[0] + ", " + m_floats[1] + ", " + m_floats[2] + ", " + m_floats[3] + ")";
    }

    public static final btQuaternion IDENTITY = new btQuaternion(0, 0, 0, 1);
}
