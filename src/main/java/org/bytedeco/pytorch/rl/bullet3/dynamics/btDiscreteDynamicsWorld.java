/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btDiscreteDynamicsWorld}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseInterface;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionWorld;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold;

/**
 * Top-level world holding rigid bodies. Runs broadphase + integrate.
 * Constraint resolution is intentionally simplified: penetrations are
 * resolved by positional push (split by inverse mass). This is the
 * minimum viable scaffolding for higher-fidelity solvers
 * (e.g. Sequential Impulse) to be added later.
 */
public final class btDiscreteDynamicsWorld extends btCollisionWorld {

    public final btVector3 m_gravity = new btVector3(0, -9.81, 0);
    private final List<btRigidBody> m_bodies = new ArrayList<>();
    private final List<btTypedConstraint> m_constraints = new ArrayList<>();
    private double m_fixedTimeStep = 1.0 / 60.0;

    public btDiscreteDynamicsWorld(btBroadphaseInterface broadphase) {
        super(broadphase);
    }

    public void addRigidBody(btRigidBody body) {
        body.updateInertiaTensor();
        addCollisionObject(body);
        m_bodies.add(body);
    }

    public void removeRigidBody(btRigidBody body) {
        removeCollisionObject(body);
        m_bodies.remove(body);
    }

    public int getNumRigidBodies() { return m_bodies.size(); }
    public btRigidBody getRigidBody(int i) { return m_bodies.get(i); }

    public void addConstraint(btTypedConstraint c) { m_constraints.add(c); }
    public void removeConstraint(btTypedConstraint c) { m_constraints.remove(c); }
    public int getNumConstraints() { return m_constraints.size(); }

    public void setGravity(btVector3 g) { m_gravity.setValue(g); }
    public btVector3 getGravity() { return m_gravity; }
    public void setFixedTimeStep(double dt) { m_fixedTimeStep = dt; }
    public double getFixedTimeStep() { return m_fixedTimeStep; }

    public void stepSimulation() {
        // 1. Apply constraints (pre-step): iterative Gauss-Seidel position
        //    correction at the constraint pivots. Without this, the
        //    simplified solver cannot keep bodies linked.
        //    Velocity clamping prevents runaway constraint forces.
        for (int it = 0; it < 4; it++) {
            for (btRigidBody body : m_bodies) {
                body.m_linearVelocity.mul(0.7);
                body.m_angularVelocity.mul(0.7);
            }
            for (btTypedConstraint c : m_constraints) c.applyImpulse();
        }
        // 2. Update velocity from forces (gravity, applied impulses).
        for (btRigidBody body : m_bodies) {
            body.updateVelocity(m_fixedTimeStep, m_gravity);
        }
        // 3. Detect collisions.
        List<btPersistentManifold> manifolds = performDiscreteCollisionDetection();
        // 4. Reduce velocity along contact normals (zero out the
        //    component going INTO the contact) and apply positional
        //    Baumgarte correction.
        for (btPersistentManifold m : manifolds) {
            btCollisionObject a = (btCollisionObject) m.m_body0;
            btCollisionObject b = (btCollisionObject) m.m_body1;
            btRigidBody ra = (a instanceof btRigidBody) ? (btRigidBody) a : null;
            btRigidBody rb = (b instanceof btRigidBody) ? (btRigidBody) b : null;
            if (ra == null && rb == null) continue;
            // Resolve penetrations by pushing bodies apart along the
            // contact normal. We prefer the GJK result, falling back to
            // a heuristic along the line between centers.
            btVector3 dir;
            int contactCount = m.getNumContacts();
            double distance = 0.0;
            if (m.getContactPoint(0) != null) {
                distance = m.getContactPoint(0).getDistance();
            }
            if (contactCount > 0 && m.getContactPoint(0) != null) {
                // m_normalWorldOnB points from body B into body A.
                // Positional correction: A moves +push*dir, B moves -push*dir.
                dir = new btVector3(m.getContactPoint(0).m_normalWorldOnB);
            } else {
                dir = new btVector3(
                    a.m_worldTransform.m_origin.x() - b.m_worldTransform.m_origin.x(),
                    a.m_worldTransform.m_origin.y() - b.m_worldTransform.m_origin.y(),
                    a.m_worldTransform.m_origin.z() - b.m_worldTransform.m_origin.z());
                double len = dir.length();
                if (len < 1e-6) continue;
                dir.mul(1.0 / len);
            }
            double wa = (ra == null || ra.isStatic()) ? 0.0 : ra.m_invMass;
            double wb = (rb == null || rb.isStatic()) ? 0.0 : rb.m_invMass;
            double wsum = wa + wb;
            if (wsum == 0.0) continue;
            // Penetration depth along the contact normal.
            double depth = contactCount > 0 ? -distance : 0.0;
            // Baumgarte positional correction with safety cap.
            final double baumgarteBeta = 0.15;
            final double allowedSlop = 0.005;
            final double maxCorrection = 0.2;
            double raw = Math.max(0.0, (depth - allowedSlop) * baumgarteBeta / m_fixedTimeStep);
            double push = Math.min(raw, maxCorrection);
            // Damp velocity along the contact normal for both bodies
            // (only the component going INTO the contact).
            if (ra != null && !ra.isStatic()) {
                double vn = ra.m_linearVelocity.dot(dir);
                if (vn < 0) {
                    ra.m_linearVelocity.sub(new btVector3(dir).mul(vn));
                }
            }
            if (rb != null && !rb.isStatic()) {
                double vn = rb.m_linearVelocity.dot(dir);
                if (vn < 0) {
                    rb.m_linearVelocity.sub(new btVector3(dir).mul(vn));
                }
            }
            // Push bodies APART along the contact normal. The normal
            // points from B into A (Bullet3 convention). To push them
            // apart, A moves +push*dir, B moves -push*dir.
            if (ra != null && !ra.isStatic()) {
                ra.m_worldTransform.m_origin.add(new btVector3(dir).mul(push * (wa / wsum)));
            }
            if (rb != null && !rb.isStatic()) {
                rb.m_worldTransform.m_origin.sub(new btVector3(dir).mul(push * (wb / wsum)));
            }
        }
        // 4. Commit position from final velocities (after contact
        //    velocity reduction has zeroed out the in-contact component).
        for (btRigidBody body : m_bodies) {
            body.commitPosition(m_fixedTimeStep);
        }
        // 5. Apply constraints (post-step impulse cleanup).
        for (btTypedConstraint c : m_constraints) c.applyImpulse();
    }
}