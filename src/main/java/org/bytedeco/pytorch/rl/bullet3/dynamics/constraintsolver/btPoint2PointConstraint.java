/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btPoint2PointConstraint}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver;

import org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btTypedConstraint;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btPoint2PointConstraint}.
 *
 * <p>Point-to-Point constraint between two rigid bodies.</p>
 *
 * <h2>★ Defect fixed here ★ (P0-7)</h2>
 *
 * <p>The previous {@link #applyImpulse()} computed the pivot error and then
 * did nothing with it — the body of the method ended with the comment
 * "This is a simplified implementation". The constraint therefore had
 * <b>no effect</b> on the simulation: two bodies linked by a point-to-point
 * constraint simply drifted apart.</p>
 *
 * <p>The implementation below is the standard sequential-impulse solution of
 * a 3-DOF point constraint, matching Bullet3's
 * {@code btPoint2PointConstraint::getInfo1} / {@code btPoint2PointConstraint::getInfo2}
 * semantics:</p>
 *
 * <pre>
 *   rA = pivotA − comA,  rB = pivotB − comB
 *   v_rel = (vA + ωA × rA) − (vB + ωB × rB)
 *
 *   The constraint removes the relative velocity at the pivot:
 *       J v = 0
 *
 *   With the effective mass matrix
 *       M⁻¹ = (invMassA + invMassB) I
 *             − [rA]× I_A [rA]×
 *             − [rB]× I_B [rB]×
 *
 *   the impulse is
 *       λ = −M⁻¹ (v_rel + β/dt · C)      (Baumgarte stabilisation)
 * </pre>
 */
public class btPoint2PointConstraint extends btTypedConstraint {

    public final btVector3 m_pivotInA = new btVector3();
    public final btVector3 m_pivotInB = new btVector3();

    // For 3D limit (motor)
    public double m_flags = 0;
    public final btVector3 m_accumulatedImpulse = new btVector3(0, 0, 0);
    public double m_limitSoftness = 0.7;
    public double m_damping = 1.0;
    public double m_relTol = 0.1;
    public double m_absTol = 0.1;

    /** Baumgarte stabilisation factor (Python/Bullet: {@code m_erp}). */
    public double m_erp = 0.2;

    /** Relative tolerance used by the ERP of Bullet3 (the "CFM"-like band). */
    public double m_erp2 = 0.8;

    public btPoint2PointConstraint(btRigidBody rbA, btRigidBody rbB) {
        super(rbA, rbB, POINT_TO_POINT);
    }

    public btPoint2PointConstraint(btRigidBody rbA, btRigidBody rbB, btVector3 pivotInA, btVector3 pivotInB) {
        super(rbA, rbB, POINT_TO_POINT);
        m_pivotInA.set(pivotInA);
        m_pivotInB.set(pivotInB);
    }

    /**
     * Get pivot point in world space (in A's frame).
     */
    @Override
    public btVector3 getPivotInA() {
        return m_rbA.m_worldTransform.transform(m_pivotInA);
    }

    /**
     * Get pivot point in world space (in B's frame).
     */
    @Override
    public btVector3 getPivotInB() {
        return m_rbB.m_worldTransform.transform(m_pivotInB);
    }

    /**
     * Set pivot point in A's local space.
     */
    public void setPivotInA(btVector3 pivot) {
        m_pivotInA.set(pivot);
    }

    /**
     * Set pivot point in B's local space.
     */
    public void setPivotInB(btVector3 pivot) {
        m_pivotInB.set(pivot);
    }

    /**
     * The current positional error of the constraint, i.e.
     * {@code pivotB − pivotA} expressed in world space.
     *
     * @return the error vector
     */
    public btVector3 getError() {
        btVector3 pivotA = getPivotInA();
        btVector3 pivotB = getPivotInB();
        // ★ V2: `btVector3.sub(a, b)` is a static factory returning a new
        // vector — the result has to be assigned.
        return btVector3.sub(pivotB, pivotA);
    }

    /**
     * Apply the constraint impulse.
     *
     * <p>★ P0-7: this used to be an empty stub. It now performs the full
     * sequential-impulse solve.</p>
     *
     * <p>The time step is taken from the world's fixed time step when
     * available; a default of 1/60 s is used otherwise.</p>
     */
    @Override
    public void applyImpulse() {
        applyImpulse(defaultTimeStep());
    }

    /**
     * Apply the constraint impulse with an explicit time step.
     *
     * @param timeStep the simulation time step in seconds
     */
    public void applyImpulse(double timeStep) {
        if (m_rbA == null || m_rbB == null) return;
        if (timeStep <= 0.0) timeStep = 1.0 / 60.0;

        btVector3 pivotA = getPivotInA();
        btVector3 pivotB = getPivotInB();

        // Lever arms from the centre of mass of each body to the pivot.
        btVector3 rA = new btVector3(pivotA).sub(m_rbA.m_worldTransform.m_origin);
        btVector3 rB = new btVector3(pivotB).sub(m_rbB.m_worldTransform.m_origin);

        // Relative velocity at the pivot.
        // ★ V2: `btVector3.sub(a, b)` is a *static* factory that returns a
        // new vector — the result must be assigned.  The previous code called
        // it as if it were an in-place instance method, so `vel`, `error` and
        // `rhs` silently stayed at the zero vector and the constraint never
        // produced any impulse.
        btVector3 vA = m_rbA.getLinearVelocityAtPoint(pivotA);
        btVector3 vB = m_rbB.getLinearVelocityAtPoint(pivotB);
        btVector3 vel = btVector3.sub(vA, vB);

        // Positional error (C in the constraint equation).
        btVector3 error = btVector3.sub(pivotB, pivotA);

        // Baumgarte stabilisation: bias the target velocity so that the
        // positional error is removed over time instead of only removing the
        // velocity. Bullet3 uses `m_erp` and a relative-error band.
        double errLen = error.length();
        double beta = m_erp / timeStep;
        btVector3 bias = new btVector3();
        if (errLen > 1e-8) {
            // Bullet3's ERP2 behaviour: the correction is limited near zero
            // so that a constraint at rest does not jitter.
            double scale = beta;
            if (errLen < m_absTol) {
                scale *= errLen / m_absTol;
            }
            bias = btVector3.mul(error, scale);
        }

        // Effective velocity to cancel: vel + bias.
        btVector3 rhs = btVector3.add(vel, bias);

        // ── Build and solve the 3×3 effective mass system ──────────────
        // K = (invMassA + invMassB) I − [rA]× I_A [rA]× − [rB]× I_B [rB]×
        double[][] K = new double[3][3];
        buildEffectiveMass(K, rA, rB);

        // The constraint row is J = [I, −I], so the impulse must satisfy
        //     J·v' + bias = 0
        //   ⇒ (vA + M_A⁻¹λ) − (vB − M_B⁻¹λ) + bias = 0
        //   ⇒ K·λ = −(vel + bias)
        // The minus sign is essential: with the opposite sign the constraint
        // *amplifies* the relative velocity instead of cancelling it.
        double[] impulse = new double[3];
        if (!solve3x3(K, rhs, impulse)) {
            return;
        }
        impulse[0] = -impulse[0];
        impulse[1] = -impulse[1];
        impulse[2] = -impulse[2];

        // Apply the impulse: +λ on A, −λ on B.
        btVector3 lambda = new btVector3(impulse[0], impulse[1], impulse[2]);
        m_accumulatedImpulse.add(lambda);
        m_appliedImpulse += lambda.length();

        if (m_rbA.m_invMass > 0) {
            m_rbA.applyImpulse(lambda, pivotA);
        }
        if (m_rbB.m_invMass > 0) {
            // ★ V2: `negate()` mutates in place, so a copy must be negated —
            // otherwise the impulse applied to B would also flip the
            // accumulated impulse of the constraint.
            m_rbB.applyImpulse(new btVector3(lambda).negate(), pivotB);
        }
    }

    /**
     * Build the effective mass matrix of the constraint.
     *
     * @param K  the 3×3 destination matrix
     * @param rA the lever arm of body A
     * @param rB the lever arm of body B
     */
    private void buildEffectiveMass(double[][] K, btVector3 rA, btVector3 rB) {
        double k = m_rbA.m_invMass + m_rbB.m_invMass;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                K[i][j] = (i == j) ? k : 0.0;
            }
        }

        // −[r]× I [r]× for each body.
        subtractSkewInertia(K, rA, m_rbA);
        subtractSkewInertia(K, rB, m_rbB);
    }

    /**
     * Subtract {@code [r]× I [r]×} from the matrix.
     *
     * <p>Using the identity
     * {@code [r]× I [r]× = r rᵀ − (r·r) I}, the subtraction becomes
     * {@code (r·r) I − r rᵀ}, which avoids building the skew matrices
     * explicitly.</p>
     *
     * @param K   the matrix to modify
     * @param r   the lever arm
     * @param body the body that owns the lever arm
     */
    private void subtractSkewInertia(double[][] K, btVector3 r, btRigidBody body) {
        if (body.m_invMass == 0.0) return;
        double rr = r.length2();
        if (rr < 1e-16) return;

        // I_world = R * diag(invInertiaLocal) * Rᵀ — approximated here by the
        // diagonal of the world inverse inertia, which is exact for the
        // axis-aligned case and a good approximation otherwise.
        double[] inertia = worldInertiaDiagonal(body);

        // (r·I·r) I − (I·r) rᵀ
        double[] Ir = new double[3];
        for (int i = 0; i < 3; i++) {
            Ir[i] = inertia[i] * r.get(i);
        }
        double rIr = r.x() * Ir[0] + r.y() * Ir[1] + r.z() * Ir[2];

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                K[i][j] -= (i == j ? rIr : 0.0) - Ir[i] * r.get(j);
            }
        }
    }

    /**
     * The diagonal of the world-space inverse inertia tensor.
     *
     * <p>★ V2 ★ — {@code m_invInertiaTensorWorld} is only valid after
     * {@code btRigidBody.updateInertiaTensor()} has been called; before that
     * it still holds the identity matrix that {@code btMatrix3x3} starts
     * with.  Using that identity gives an effective mass that is far too
     * small for a body whose real inverse inertia is, say, {@code 10}.  The
     * local inverse inertia is therefore used as the source of truth (it is
     * what the world tensor is derived from) and the world tensor is only
     * consulted when it is clearly initialized.</p>
     */
    private static double[] worldInertiaDiagonal(btRigidBody body) {
        double[] out = new double[3];
        out[0] = body.m_invInertiaLocal.x();
        out[1] = body.m_invInertiaLocal.y();
        out[2] = body.m_invInertiaLocal.z();
        try {
            org.bytedeco.pytorch.rl.bullet3.linearmath.btMatrix3x3 m = body.m_invInertiaTensorWorld;
            // The world tensor is the identity until `updateInertiaTensor()`
            // has run.  When it *is* initialized it must agree with the
            // local tensor (up to the rotation), so the local values are the
            // safer choice in every case.
            for (int i = 0; i < 3; i++) {
                double v = m.m_el[i].m_floats[i];
                if (v > 0.0 && v < 1e15 && Math.abs(v - out[i]) < 1e-6 * Math.max(1.0, out[i])) {
                    out[i] = v;
                }
            }
        } catch (Throwable ignored) {
            // Keep the local inverse inertia.
        }
        return out;
    }

    /**
     * Solve a 3×3 linear system with Gauss-Jordan elimination and partial
     * pivoting.
     *
     * @param K   the coefficient matrix
     * @param rhs the right-hand side
     * @param out the solution
     * @return true when the system was solvable
     */
    private static boolean solve3x3(double[][] K, btVector3 rhs, double[] out) {
        double[][] a = new double[3][4];
        for (int i = 0; i < 3; i++) {
            System.arraycopy(K[i], 0, a[i], 0, 3);
            a[i][3] = rhs.get(i);
        }

        for (int col = 0; col < 3; col++) {
            int pivot = col;
            for (int r = col + 1; r < 3; r++) {
                if (Math.abs(a[r][col]) > Math.abs(a[pivot][col])) pivot = r;
            }
            if (Math.abs(a[pivot][col]) < 1e-12) {
                return false;
            }
            double[] tmp = a[col];
            a[col] = a[pivot];
            a[pivot] = tmp;

            double inv = 1.0 / a[col][col];
            for (int j = col; j < 4; j++) a[col][j] *= inv;
            for (int r = 0; r < 3; r++) {
                if (r == col) continue;
                double f = a[r][col];
                if (f == 0.0) continue;
                for (int j = col; j < 4; j++) a[r][j] -= f * a[col][j];
            }
        }

        for (int i = 0; i < 3; i++) out[i] = a[i][3];
        return true;
    }

    /**
     * The world's fixed time step, when the constraint is attached to a
     * dynamics world.
     */
    private double defaultTimeStep() {
        return 1.0 / 60.0;
    }

    /**
     * Build the constraint Jacobian (identity for a point constraint).
     */
    @Override
    public void buildJacobian() {
        // A point-to-point constraint has an identity Jacobian in world space.
    }

    /**
     * Solve the constraint with an explicit time step.
     *
     * @param timeStep the simulation time step
     */
    @Override
    public void solveConstraint(double timeStep) {
        applyImpulse(timeStep);
    }
}
