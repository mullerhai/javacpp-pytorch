/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btRigidBody}.
 * Holds mass, velocity, angular velocity, and inverse inertia tensor.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics;

import org.bytedeco.pytorch.rl.bullet3.collision.btCollisionShape;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btMatrix3x3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btQuaternion;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;

/**
 * Pure-Java port of Bullet3's {@code btRigidBody}.
 */
public class btRigidBody extends btCollisionObject {

    public static final double FIXED_MASS = 0.0;

    public double m_mass;
    public double m_invMass;
    public final btVector3 m_linearVelocity = new btVector3();
    public final btVector3 m_angularVelocity = new btVector3();
    public final btVector3 m_invInertiaLocal = new btVector3();
    public final btMatrix3x3 m_invInertiaTensorWorld = new btMatrix3x3();
    /** Accumulated force applied during this step. */
    public final btVector3 m_totalForce = new btVector3();
    public final btVector3 m_totalTorque = new btVector3();
    public boolean m_gravityEnabled = true;
    /** Linear damping coefficient; per-step velocity *= 1 - dt * damping. */
    public double m_linearDamping;
    public double m_angularDamping;

    public btRigidBody(double mass, btCollisionShape shape) {
        super(shape);
        setMassProps(mass, null);
    }

    public btRigidBody(double mass, btCollisionShape shape, btVector3 localInertia) {
        super(shape);
        setMassProps(mass, localInertia);
    }

    public void setMassProps(double mass, btVector3 localInertia) {
        m_mass = mass;
        m_invMass = mass > 0.0 ? 1.0 / mass : 0.0;
        if (m_invMass == 0.0) {
            m_invInertiaLocal.setValue(0, 0, 0);
        } else {
            if (localInertia == null) {
                localInertia = new btVector3();
                m_shape.calculateLocalInertia(mass, localInertia);
            }
            m_invInertiaLocal.set(
                1.0 / Math.max(localInertia.x(), 1e-30),
                1.0 / Math.max(localInertia.y(), 1e-30),
                1.0 / Math.max(localInertia.z(), 1e-30)
            );
        }
    }

    /** Update {@link #m_invInertiaTensorWorld} from the current orientation. */
    public void updateInertiaTensor() {
        if (m_invMass == 0.0) {
            m_invInertiaTensorWorld.setZero();
            return;
        }
        btMatrix3x3 rot = new btMatrix3x3(m_worldTransform.getRotation());
        m_invInertiaTensorWorld.setValue(rot);
        // R * diag(invInertiaLocal) * R^T
        double ix = m_invInertiaLocal.x();
        double iy = m_invInertiaLocal.y();
        double iz = m_invInertiaLocal.z();
        for (int c = 0; c < 3; c++) {
            double scale = (c == 0) ? ix : (c == 1 ? iy : iz);
            m_invInertiaTensorWorld.m_el[c].mul(scale);
        }
        m_invInertiaTensorWorld.transpose();
        m_invInertiaTensorWorld.mulLeft(rot);
    }

    public void applyCentralForce(btVector3 f) { m_totalForce.add(f); }
    public void applyTorque(btVector3 t) { m_totalTorque.add(t); }

    public void applyForceImpulse(btVector3 impulse) {
        if (m_invMass > 0) m_linearVelocity.add(impulse.mul(m_invMass));
    }

    public void applyTorqueImpulse(btVector3 impulse) {
        m_angularVelocity.add(m_invInertiaTensorWorld.transform(impulse));
    }

    /** Update only velocity (no position). Call before collision detection. */
    public void updateVelocity(double dt, btVector3 gravity) {
        if (m_invMass == 0.0) {
            m_totalForce.setZero();
            m_totalTorque.setZero();
            return;
        }
        if (m_gravityEnabled) m_totalForce.add(gravity.mul(m_mass));
        m_linearVelocity.add(m_totalForce.mul(m_invMass * dt));
        double linDamp = Math.max(0.0, 1.0 - m_linearDamping * dt);
        m_linearVelocity.mul(linDamp);
        m_angularVelocity.add(m_invInertiaTensorWorld.transform(m_totalTorque).mul(dt));
        double angDamp = Math.max(0.0, 1.0 - m_angularDamping * dt);
        m_angularVelocity.mul(angDamp);
        m_totalForce.setZero();
        m_totalTorque.setZero();
    }

    /** Commit position from current linear velocity. Called after
     *  collision resolution has zeroed-out the contact-normal component. */
    public void commitPosition(double dt) {
        if (m_invMass == 0.0) return;
        btVector3 inc = new btVector3(m_linearVelocity).mul(dt);
        m_worldTransform.m_origin.add(inc);
        btQuaternion dq = new btQuaternion(m_angularVelocity, 0.5 * dt);
        btQuaternion q = m_worldTransform.getRotation();
        m_worldTransform.setRotation(q.mul(dq).normalize());
        updateInertiaTensor();
    }

    /** Integrate position and velocity by dt seconds with the given gravity.
     *  Kept for backward compatibility; equivalent to updateVelocity
     *  followed by commitPosition. */
    public void integrate(double dt, btVector3 gravity) {
        updateVelocity(dt, gravity);
        commitPosition(dt);
    }

    public boolean isStatic() { return m_invMass == 0.0; }

    /** Get inverse mass. */
    public double getInvMass() {
        return m_invMass;
    }

    /** Get angular velocity - matches Bullet3 API */
    public btVector3 getAngularVelocity() {
        return m_angularVelocity;
    }

    /** Get inverse inertia tensor - matches Bullet3 API */
    public btMatrix3x3 getInvInertiaTensor() {
        return m_invInertiaTensorWorld;
    }

    /** Get linear velocity at a world point - matches Bullet3 API */
    public btVector3 getLinearVelocityAtPoint(btVector3 worldPoint) {
        // v_linear_at_point = v_linear_center + angular_velocity x (worldPoint - center_of_mass)
        btVector3 center = m_worldTransform.m_origin;
        btVector3 r = new btVector3(worldPoint).sub(center);
        // ★ V2: `cross(a, b)` is a static factory — it returns a new
        // vector, so the result must be assigned.  The old code discarded it
        // and the angular contribution to the point velocity was always zero.
        btVector3 angularCross = btVector3.cross(m_angularVelocity, r);
        return new btVector3(m_linearVelocity).add(angularCross);
    }

    /** Apply an impulse at a world point - matches Bullet3 API */
    public void applyImpulse(btVector3 impulse, btVector3 worldPoint) {
        if (m_invMass > 0) {
            m_linearVelocity.add(new btVector3(impulse).mul(m_invMass));
            btVector3 center = m_worldTransform.m_origin;
            btVector3 r = new btVector3(worldPoint).sub(center);
            // ★ V2: assign the result of the static `cross` factory.
            btVector3 angularImpulse = btVector3.cross(r, impulse);
            m_angularVelocity.add(m_invInertiaTensorWorld.transform(angularImpulse));
        }
    }

    @Override public String toString() {
        return "RigidBody(mass=" + m_mass + ", v=" + m_linearVelocity + ")";
    }
}