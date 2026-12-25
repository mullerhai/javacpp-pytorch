/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's btTransform.
 * Reference: bullet3-master/src/LinearMath/btTransform.h.
 */
package org.bytedeco.pytorch.rl.bullet3.linearmath;

import java.io.Serializable;

/**
 * Rigid transform = rotation + translation (no scale).
 * Composition order: {@code (R*p) + t}.
 */
public final class btTransform implements Serializable {
    private static final long serialVersionUID = 1L;

    public final btMatrix3x3 m_basis = new btMatrix3x3();
    public final btVector3 m_origin = new btVector3();

    public btTransform() {
        setIdentity();
    }

    public btTransform(btQuaternion q, btVector3 t) {
        setRotation(q);
        setOrigin(t);
    }

    public btTransform(btMatrix3x3 m, btVector3 t) {
        m_basis.setValue(m);
        m_origin.setValue(t);
    }

    public btTransform(btTransform other) {
        setValue(other);
    }

    public btTransform copy() {
        return new btTransform(this);
    }

    public btTransform setIdentity() {
        m_basis.setIdentity();
        m_origin.setZero();
        return this;
    }

    public btTransform setValue(btTransform other) {
        m_basis.setValue(other.m_basis);
        m_origin.setValue(other.m_origin);
        return this;
    }
    
    /** Alias for setValue to match Bullet3 C++ syntax (vec.set(trans)). */
    public btTransform set(btTransform other) {
        return setValue(other);
    }
    
    public btTransform setOrigin(btVector3 t) {
        m_origin.setValue(t);
        return this;
    }

    public btTransform setOrigin(double x, double y, double z) {
        m_origin.setValue(x, y, z);
        return this;
    }

    public btTransform setRotation(btQuaternion q) {
        m_basis.setRotation(q);
        return this;
    }

    public btTransform setBasis(btMatrix3x3 m) {
        m_basis.setValue(m);
        return this;
    }

    public btQuaternion getRotation() {
        btQuaternion q = new btQuaternion();
        return m_basis.getRotation(q);
    }

    /** Alias for getRotation - matches Bullet3 getBasis naming */
    public btMatrix3x3 getBasis() {
        return m_basis;
    }

    /** Alias for transform - matches Bullet3 mult naming */
    public btVector3 mult(btVector3 v) {
        return transform(v);
    }

    /** Static transform multiplication - matches Bullet3 mult naming */
    public static btTransform mult(btTransform a, btTransform b) {
        btTransform result = new btTransform(a);
        return result.mul(b);
    }

    public btVector3 getOrigin() {
        return new btVector3(m_origin);
    }

    public btTransform getInverse() {
        btTransform inv = new btTransform();
        return getInverse(inv);
    }

    /** Inverse assuming pure rotation+translation (no shear). */
    public btTransform getInverse(btTransform inv) {
        m_basis.transposed(inv.m_basis);  // inv.m_basis = R^T
        double ox = -inv.m_basis.m_el[0].x() * m_origin.x()
                  - inv.m_basis.m_el[1].x() * m_origin.y()
                  - inv.m_basis.m_el[2].x() * m_origin.z();
        double oy = -inv.m_basis.m_el[0].y() * m_origin.x()
                  - inv.m_basis.m_el[1].y() * m_origin.y()
                  - inv.m_basis.m_el[2].y() * m_origin.z();
        double oz = -inv.m_basis.m_el[0].z() * m_origin.x()
                  - inv.m_basis.m_el[1].z() * m_origin.y()
                  - inv.m_basis.m_el[2].z() * m_origin.z();
        inv.m_origin.setValue(ox, oy, oz);
        return inv;
    }

    /** {@code out = this * v} = (R*v + t). */
    public btVector3 transform(btVector3 v) {
        return new btVector3(
            m_basis.m_el[0].x() * v.x() + m_basis.m_el[1].x() * v.y() + m_basis.m_el[2].x() * v.z() + m_origin.x(),
            m_basis.m_el[0].y() * v.x() + m_basis.m_el[1].y() * v.y() + m_basis.m_el[2].y() * v.z() + m_origin.y(),
            m_basis.m_el[0].z() * v.x() + m_basis.m_el[1].z() * v.y() + m_basis.m_el[2].z() * v.z() + m_origin.z());
    }

    public void transform(btVector3 v, btVector3 out) {
        out.setValue(
            m_basis.m_el[0].x() * v.x() + m_basis.m_el[1].x() * v.y() + m_basis.m_el[2].x() * v.z() + m_origin.x(),
            m_basis.m_el[0].y() * v.x() + m_basis.m_el[1].y() * v.y() + m_basis.m_el[2].y() * v.z() + m_origin.y(),
            m_basis.m_el[0].z() * v.x() + m_basis.m_el[1].z() * v.y() + m_basis.m_el[2].z() * v.z() + m_origin.z());
    }

    /** Inverse-transform: {@code out = this^-1 * v} = (R^T*(v - t)). */
    public btVector3 invXform(btVector3 v) {
        double dx = v.x() - m_origin.x();
        double dy = v.y() - m_origin.y();
        double dz = v.z() - m_origin.z();
        return new btVector3(
            m_basis.m_el[0].x() * dx + m_basis.m_el[0].y() * dy + m_basis.m_el[0].z() * dz,
            m_basis.m_el[1].x() * dx + m_basis.m_el[1].y() * dy + m_basis.m_el[1].z() * dz,
            m_basis.m_el[2].x() * dx + m_basis.m_el[2].y() * dy + m_basis.m_el[2].z() * dz);
    }

    /** Compose: {@code this = this * b} (left-side, standard math convention). */
    public btTransform mul(btTransform b) {
        // result.basis[i][j] = sum_k this[i][k] * b[k][j]
        //   this[i][k] = m_el[k].{i}()  ;  b[k][j] = b.m_el[j].{k}()
        // result.origin[i] = sum_k this[i][k] * b.origin[k] + this.origin[i]
        // this[i][k] = m_basis.m_el[k].{i}()
        double t00 = m_basis.m_el[0].x(), t01 = m_basis.m_el[0].y(), t02 = m_basis.m_el[0].z();
        double t10 = m_basis.m_el[1].x(), t11 = m_basis.m_el[1].y(), t12 = m_basis.m_el[1].z();
        double t20 = m_basis.m_el[2].x(), t21 = m_basis.m_el[2].y(), t22 = m_basis.m_el[2].z();
        // b[k][j] = b.m_basis.m_el[j].{k}()
        double mb00 = b.m_basis.m_el[0].x(), mb01 = b.m_basis.m_el[0].y(), mb02 = b.m_basis.m_el[0].z();
        double mb10 = b.m_basis.m_el[1].x(), mb11 = b.m_basis.m_el[1].y(), mb12 = b.m_basis.m_el[1].z();
        double mb20 = b.m_basis.m_el[2].x(), mb21 = b.m_basis.m_el[2].y(), mb22 = b.m_basis.m_el[2].z();
        double r00 = t00 * mb00 + t01 * mb10 + t02 * mb20;
        double r01 = t00 * mb01 + t01 * mb11 + t02 * mb21;
        double r02 = t00 * mb02 + t01 * mb12 + t02 * mb22;
        double r10 = t10 * mb00 + t11 * mb10 + t12 * mb20;
        double r11 = t10 * mb01 + t11 * mb11 + t12 * mb21;
        double r12 = t10 * mb02 + t11 * mb12 + t12 * mb22;
        double r20 = t20 * mb00 + t21 * mb10 + t22 * mb20;
        double r21 = t20 * mb01 + t21 * mb11 + t22 * mb21;
        double r22 = t20 * mb02 + t21 * mb12 + t22 * mb22;
        m_basis.setValue(r00, r01, r02, r10, r11, r12, r20, r21, r22);
        // origin = this.basis * b.origin + this.origin
        double ox = t00 * b.m_origin.x() + t01 * b.m_origin.y() + t02 * b.m_origin.z() + m_origin.x();
        double oy = t10 * b.m_origin.x() + t11 * b.m_origin.y() + t12 * b.m_origin.z() + m_origin.y();
        double oz = t20 * b.m_origin.x() + t21 * b.m_origin.y() + t22 * b.m_origin.z() + m_origin.z();
        m_origin.setValue(ox, oy, oz);
        return this;
    }

    @Override
    public boolean equals(Object obj) {
        if (!(obj instanceof btTransform)) return false;
        btTransform t = (btTransform) obj;
        return m_basis.equals(t.m_basis) && m_origin.equals(t.m_origin);
    }

    @Override
    public int hashCode() {
        return m_basis.hashCode() ^ m_origin.hashCode();
    }

    @Override
    public String toString() {
        return "btTransform(origin=" + m_origin + ", basis=\n  " + m_basis + ")";
    }

    public static final btTransform IDENTITY = new btTransform();

    /** Column-major 4x4 OpenGL matrix. */
    public void getOpenGLMatrix(double[] m) {
        m_basis.getOpenGLMatrix(m);
        m[12] = m_origin.x();
        m[13] = m_origin.y();
        m[14] = m_origin.z();
        m[15] = 1.0;
    }
}