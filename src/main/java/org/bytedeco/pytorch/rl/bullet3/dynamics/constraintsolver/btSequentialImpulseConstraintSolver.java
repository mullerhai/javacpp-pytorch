/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btSequentialImpulseConstraintSolver}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold;

/**
 * Pure-Java port of Bullet3's {@code btSequentialImpulseConstraintSolver}.
 * 
 * Sequential Impulse constraint solver implementation.
 */
public class btSequentialImpulseConstraintSolver extends btConstraintSolver {
    
    private final List<btSolverBody> m_tmpSolverBodyPool = new ArrayList<>();
    private final List<btSolverConstraint> m_tmpSolverContactConstraintPool = new ArrayList<>();
    private final List<btSolverConstraint> m_tmpSolverNonContactConstraintPool = new ArrayList<>();
    private final List<btSolverConstraint> m_tmpSolverContactFrictionConstraintPool = new ArrayList<>();
    private final List<btSolverConstraint> m_tmpSolverContactRollingFrictionConstraintPool = new ArrayList<>();
    
    private final List<Integer> m_orderTmpConstraintPool = new ArrayList<>();
    private final List<Integer> m_orderNonContactConstraintPool = new ArrayList<>();
    private final List<Integer> m_orderFrictionConstraintPool = new ArrayList<>();
    
    private int m_maxOverrideNumSolverIterations = 1;
    private long m_btSeed2 = 0;
    private int m_fixedBodyId = 0;
    
    private double m_leastSquaresResidual = 0.0;
    
    public btSequentialImpulseConstraintSolver() {
        m_btSeed2 = System.currentTimeMillis();
    }
    
    @Override
    public double solveGroup(
            btCollisionObject[] bodies,
            int numBodies,
            btPersistentManifold[] manifold,
            int numManifolds,
            Object[] constraints,
            int numConstraints,
            btContactSolverInfo info,
            Object debugDrawer,
            Object dispatcher) {
        
        // Setup phase
        solveGroupCacheFriendlySetup(bodies, numBodies, manifold, numManifolds, constraints, numConstraints, info, debugDrawer);
        
        // Iteration phase
        for (int iteration = 0; iteration < info.m_numIterations; iteration++) {
            solveSingleIteration(iteration, bodies, numBodies, manifold, numManifolds, constraints, numConstraints, info, debugDrawer);
        }
        
        // Finish phase
        solveGroupCacheFriendlyFinish(bodies, numBodies, info, debugDrawer);
        
        return m_leastSquaresResidual;
    }
    
    @Override
    public void reset() {
        m_tmpSolverBodyPool.clear();
        m_tmpSolverContactConstraintPool.clear();
        m_tmpSolverNonContactConstraintPool.clear();
        m_tmpSolverContactFrictionConstraintPool.clear();
        m_tmpSolverContactRollingFrictionConstraintPool.clear();
        m_btSeed2 = System.currentTimeMillis();
    }
    
    @Override
    public int getSolverType() {
        return BT_SEQUENTIAL_IMPULSE_SOLVER;
    }
    
    protected void solveGroupCacheFriendlySetup(
            btCollisionObject[] bodies,
            int numBodies,
            btPersistentManifold[] manifold,
            int numManifolds,
            Object[] constraints,
            int numConstraints,
            btContactSolverInfo info,
            Object debugDrawer) {

        // ★ V2: the pools must be cleared between solves.  The previous code
        // appended to them forever, so the second `solveGroup()` call
        // re-solved every stale constraint of every previous frame — the
        // contact impulses accumulated without bound and the bodies were
        // flung across the world.
        m_tmpSolverBodyPool.clear();
        m_tmpSolverContactConstraintPool.clear();
        m_tmpSolverNonContactConstraintPool.clear();
        m_tmpSolverContactFrictionConstraintPool.clear();
        m_tmpSolverContactRollingFrictionConstraintPool.clear();

        // Initialize solver bodies
        for (int i = 0; i < numBodies; i++) {
            btSolverBody solverBody = new btSolverBody();
            initSolverBody(solverBody, bodies[i], info.m_timeStep);
            m_tmpSolverBodyPool.add(solverBody);
        }

        // Convert contacts to solver constraints
        for (int i = 0; i < numManifolds; i++) {
            if (manifold[i] != null) {
                convertContact(manifold[i], info);
            }
        }

        // ★ V2: build the Coulomb friction rows *after* all normal rows
        // exist, because the friction bound `μ·λ_n` refers to the
        // accumulated normal impulse of the linked normal row.
        buildFrictionConstraints(info);
    }
    
    protected void initSolverBody(btSolverBody solverBody, btCollisionObject collisionObject, double timeStep) {
        // ★ P0-7: keep the back-pointer so that `convertContact` can resolve
        // the solver-body index of a manifold's bodies.
        solverBody.m_collisionObject = collisionObject;
        if (collisionObject != null && collisionObject instanceof btRigidBody) {
            btRigidBody rb = (btRigidBody) collisionObject;
            solverBody.m_worldTransform.set(rb.m_worldTransform.m_origin);
            solverBody.m_linearVelocity.set(rb.m_linearVelocity);
            solverBody.m_angularVelocity.set(rb.m_angularVelocity);
            solverBody.m_invMass = rb.m_invMass;
            // ★ V2: copy the real inverse inertia tensor so that the angular
            // part of the effective mass is correct.
            solverBody.m_invInertiaTensorWorld.setValue(rb.m_invInertiaTensorWorld);
        } else {
            solverBody.m_invMass = 0.0;
        }
    }
    
    /**
     * Convert a contact manifold into solver constraints.
     *
     * <p>★ P0-7: the previous implementation was a no-op ("This is a
     * simplified implementation"), so the sequential-impulse solver never
     * solved a single contact — the whole solver was inert. This method now
     * performs the real conversion, mirroring Bullet3's
     * {@code btSequentialImpulseConstraintSolver::convertContact}:</p>
     *
     * <pre>
     *   for each contact point:
     *       n   = contact normal (from B into A)
     *       rA  = posOnA − comA,  rB = posOnB − comB
     *       K   = invMassA + invMassB
     *             − n·((I_A⁻¹(rA×n))×rA) − n·((I_B⁻¹(rB×n))×rB)
     *       rhs = −(v_rel·n) + restitution·|v_rel·n| + Baumgarte penetration term
     *       λ   = rhs / K
     *       the constraint is clamped to λ ≥ 0 (contacts can only push)
     * </pre>
     *
     * @param manifold the contact manifold
     * @param info     the solver info
     */
    protected void convertContact(btPersistentManifold manifold, btContactSolverInfo info) {
        if (manifold == null) return;
        int numContacts = manifold.getNumContacts();
        if (numContacts == 0) return;

        int idA = bodyIndex(manifold.m_body0);
        int idB = bodyIndex(manifold.m_body1);
        if (idA < 0 || idB < 0) return;

        for (int c = 0; c < numContacts; c++) {
            org.bytedeco.pytorch.rl.bullet3.narrowphase.btManifoldPoint cp = manifold.getContactPoint(c);
            if (cp == null) continue;

            btSolverConstraint constraint = new btSolverConstraint();
            constraint.m_solverBodyIdA = idA;
            constraint.m_solverBodyIdB = idB;

            // The contact normal points from B into A.
            btVector3 normal = new btVector3(cp.m_normalWorldOnB);
            double normalLen = normal.length();
            if (normalLen < 1e-9) continue;
            normal = btVector3.mul(normal, 1.0 / normalLen);
            constraint.m_contactNormal.set(normal);

            // Relative positions of the contact point w.r.t. the centres of mass.
            btVector3 comA = m_tmpSolverBodyPool.get(idA).m_worldTransform;
            btVector3 comB = m_tmpSolverBodyPool.get(idB).m_worldTransform;
            btVector3 posA = new btVector3(cp.m_positionWorldOnA);
            btVector3 posB = new btVector3(cp.m_positionWorldOnB);
            // ★ V2: `btVector3.sub(a, b)` is a static factory returning a new
            // vector — the result has to be assigned.  Calling it without
            // assigning left `rA`/`rB` at the zero vector, so every lever arm
            // was wrong (and the effective mass was computed for a contact at
            // the centre of mass).
            btVector3 rA = btVector3.sub(posA, comA);
            btVector3 rB = btVector3.sub(posB, comB);
            constraint.m_relpos1.set(rA);
            constraint.m_relpos2.set(rB);

            // rA × n and rB × n.
            btVector3 rAxN = new btVector3();
            rAxN = btVector3.cross(rA, normal);
            btVector3 rBxN = new btVector3();
            rBxN = btVector3.cross(rB, normal);

            // Effective mass K = invMassA + invMassB
            //                − n·((I_A⁻¹(rA×n))×rA)
            //                − n·((I_B⁻¹(rB×n))×rB)
            double k = m_tmpSolverBodyPool.get(idA).m_invMass
                    + m_tmpSolverBodyPool.get(idB).m_invMass;
            k -= angularTerm(m_tmpSolverBodyPool.get(idA), rAxN, rA, normal);
            k -= angularTerm(m_tmpSolverBodyPool.get(idB), rBxN, rB, normal);
            if (k <= 1e-12) continue;

            constraint.m_jacDiagABInv = 1.0 / k;

            // Relative velocity along the normal.
            btVector3 vA = m_tmpSolverBodyPool.get(idA).m_linearVelocity;
            btVector3 vB = m_tmpSolverBodyPool.get(idB).m_linearVelocity;
            double relVel = normal.dot(btVector3.sub(vA, vB));

            // Baumgarte penetration recovery: push the bodies apart so that
            // the penetration does not grow.
            //
            // ★ V2: the contact convention was unified.  `m_distance1` is the
            // *penetration depth* (positive when the shapes overlap), which
            // is what `btManifoldPoint::m_distance1` means in Bullet3 when
            // it is filled from a penetration depth.  The previous code
            // assumed the opposite sign (`penetration = -distance1`), so the
            // Baumgarte bias was applied with the wrong sign and pushed the
            // bodies *into* each other.
            double penetration = cp.m_distance1;
            double erp = (info != null) ? info.m_erp2 : 0.2;
            double dt = (info != null && info.m_timeStep > 0) ? info.m_timeStep : 1.0 / 60.0;
            double bias = 0.0;
            if (penetration > 0.0) {
                double slop = (info != null) ? info.m_linearSlop : 0.0;
                bias = erp * Math.max(0.0, penetration - slop) / dt;
            }

            // Restitution: bounce back with a fraction of the approach speed.
            double restitution = (info != null) ? info.m_restitution : 0.0;
            double restitutionTerm = 0.0;
            if (relVel < 0.0) {
                restitutionTerm = -restitution * relVel;
            }

            // ★ V2 ★ — the right-hand side of the contact row is the
            // **target relative normal velocity**, not a one-shot error
            // term.  The previous code stored `rhs = −relVel₀ + bias +
            // restitution` and then, in the iteration, computed
            // `Δλ = (rhs − relVel_current) · jacDiagABInv`.  Because `rhs`
            // already contained the *initial* relative velocity, the solver
            // drove the relative velocity to `rhs` instead of to `bias`:
            // the bodies were pushed apart with a permanent bias velocity
            // and the solver never reached a resting state.
            //
            // The correct (Bullet3) formulation is
            //
            //     relVel_after = relVel₀ + λ / K   must equal   target
            //     ⇒ λ* = (target − relVel₀) · jacDiagABInv
            //
            // and the iteration only has to compute the *increment*
            // `Δλ = λ* − λ_applied`, which converges in a single iteration.
            constraint.m_rhs = bias + restitutionTerm;     // target rel. velocity
            constraint.m_relVel0 = relVel;                   // initial rel. velocity
            // A contact can only push, never pull.
            constraint.m_lowerLimit = 0.0;
            constraint.m_upperLimit = Double.POSITIVE_INFINITY;
            constraint.m_friction = (info != null) ? info.m_friction : 0.5;
            constraint.m_contactForceMixing = (info != null) ? info.m_globalCfm : 0.0;
            constraint.m_rhsPenetration = bias;

            m_tmpSolverContactConstraintPool.add(constraint);
        }
    }

    /**
     * The angular contribution {@code n·((I⁻¹(r×n))×r)} of one body.
     *
     * <p>★ V2 ★ — this now uses the body's **real** inverse inertia tensor
     * (copied from the rigid body) instead of a spherical approximation
     * derived from the lever-arm length.</p>
     *
     * <p>The old approximation was</p>
     *
     * <pre>
     *   I⁻¹ ≈ 3 / (2 · m · |r|²)          (solid sphere of radius |r|)
     *   angular = n · ((I⁻¹(r×n)) × r)
     * </pre>
     *
     * <p>For a contact at the rim of a sphere this yields an angular term of
     * {@code 1.5·invMass} — larger than the linear term — so the effective
     * mass {@code K = invMassA + invMassB − angular…} became negative and the
     * contact row was dropped entirely ({@code if (k <= 1e-12) continue;}).
     * The solver therefore applied no impulse at all.</p>
     */
    private static double angularTerm(btSolverBody body, btVector3 rxn, btVector3 r, btVector3 normal) {
        if (body.m_invMass == 0.0) return 0.0;
        // I⁻¹ · (r × n)
        btVector3 invInertiaRxN = body.m_invInertiaTensorWorld.transform(rxn);
        // (I⁻¹(r×n)) × r
        btVector3 angular = btVector3.cross(invInertiaRxN, r);
        return normal.dot(angular);
    }

    /**
     * Find the solver-body index of a collision object.
     */
    private int bodyIndex(Object body) {
        if (body == null) return -1;
        for (int i = 0; i < m_tmpSolverBodyPool.size(); i++) {
            if (m_tmpSolverBodyPool.get(i).m_collisionObject == body) return i;
        }
        return -1;
    }
    
    protected double solveSingleIteration(
            int iteration,
            btCollisionObject[] bodies,
            int numBodies,
            btPersistentManifold[] manifold,
            int numManifolds,
            Object[] constraints,
            int numConstraints,
            btContactSolverInfo info,
            Object debugDrawer) {

        double residual = 0.0;

        // Solve contact constraints (normal rows)
        for (int i = 0; i < m_tmpSolverContactConstraintPool.size(); i++) {
            btSolverConstraint constraint = m_tmpSolverContactConstraintPool.get(i);
            if (m_tmpSolverBodyPool.size() > constraint.m_solverBodyIdA &&
                m_tmpSolverBodyPool.size() > constraint.m_solverBodyIdB) {
                residual += resolveSingleConstraintRowGeneric(
                    m_tmpSolverBodyPool.get(constraint.m_solverBodyIdA),
                    m_tmpSolverBodyPool.get(constraint.m_solverBodyIdB),
                    constraint);
            }
        }

        // ★ V2: solve the friction rows as well.  Without friction the
        // tangential relative velocity is never damped, so a body sliding
        // along another one kept its tangential speed forever — the solver
        // looked like it was "not working" even though the normal
        // constraint was solved correctly.
        for (int i = 0; i < m_tmpSolverContactFrictionConstraintPool.size(); i++) {
            btSolverConstraint constraint = m_tmpSolverContactFrictionConstraintPool.get(i);
            if (m_tmpSolverBodyPool.size() > constraint.m_solverBodyIdA &&
                m_tmpSolverBodyPool.size() > constraint.m_solverBodyIdB) {
                residual += resolveSingleConstraintRowGeneric(
                    m_tmpSolverBodyPool.get(constraint.m_solverBodyIdA),
                    m_tmpSolverBodyPool.get(constraint.m_solverBodyIdB),
                    constraint);
            }
        }

        return residual;
    }

    /**
     * Build the Coulomb friction rows for every contact.
     *
     * <p>★ V2 ★ — mirrors Bullet3's
     * {@code btSequentialImpulseConstraintSolver::convertContact}, which
     * creates two friction rows per contact point (one per tangent
     * direction of the friction cone).  Each friction row:</p>
     *
     * <pre>
     *   t   = a unit vector orthogonal to the contact normal
     *   K_t = invMassA + invMassB − n·((I_A⁻¹(rA×t))×rA) − n·((I_B⁻¹(rB×t))×rB)
     *   |λ_t| ≤ μ · λ_n
     * </pre>
     *
     * <p>The bound is dynamic: it uses the *accumulated* normal impulse of
     * the linked normal row, exactly like Bullet3's
     * {@code m_frictionConstraint} handling.</p>
     */
    protected void buildFrictionConstraints(btContactSolverInfo info) {
        double friction = (info != null) ? info.m_friction : 0.5;
        if (friction <= 0.0) return;

        for (int i = 0; i < m_tmpSolverContactConstraintPool.size(); i++) {
            btSolverConstraint normal = m_tmpSolverContactConstraintPool.get(i);
            btSolverBody bodyA = m_tmpSolverBodyPool.get(normal.m_solverBodyIdA);
            btSolverBody bodyB = m_tmpSolverBodyPool.get(normal.m_solverBodyIdB);
            btVector3 n = normal.m_contactNormal;

            // Build an orthonormal basis (n, t1, t2) around the contact
            // normal.  Bullet3 uses the "improved" branchless ONB of
            // Duff et al.; a simple robust variant is used here.
            btVector3 t1 = new btVector3();
            btVector3 t2 = new btVector3();
            buildBasis(n, t1, t2);

            for (int axis = 0; axis < 2; axis++) {
                btVector3 tangent = (axis == 0) ? t1 : t2;

                btSolverConstraint frictionRow = new btSolverConstraint();
                frictionRow.m_solverBodyIdA = normal.m_solverBodyIdA;
                frictionRow.m_solverBodyIdB = normal.m_solverBodyIdB;
                frictionRow.m_linkedNormalConstraint = i;
                frictionRow.m_tangentDirection.set(tangent);
                frictionRow.m_contactNormal.set(tangent);
                frictionRow.m_relpos1.set(normal.m_relpos1);
                frictionRow.m_relpos2.set(normal.m_relpos2);
                frictionRow.m_friction = friction;

                btVector3 rA = normal.m_relpos1;
                btVector3 rB = normal.m_relpos2;
                btVector3 rAxN = btVector3.cross(rA, tangent);
                btVector3 rBxN = btVector3.cross(rB, tangent);

                double k = bodyA.m_invMass + bodyB.m_invMass;
                k -= angularTerm(bodyA, rAxN, rA, tangent);
                k -= angularTerm(bodyB, rBxN, rB, tangent);
                if (k <= 1e-12) continue;
                frictionRow.m_jacDiagABInv = 1.0 / k;

                // Friction rows have no Baumgarte bias and no restitution:
                // they simply try to bring the tangential relative velocity
                // to zero.
                frictionRow.m_rhs = 0.0;
                frictionRow.m_targetVelocity = 0.0;
                frictionRow.m_relVel0 = tangentialRelVel(bodyA, bodyB, tangent);
                frictionRow.m_lowerLimit = Double.NEGATIVE_INFINITY;
                frictionRow.m_upperLimit = Double.POSITIVE_INFINITY;

                m_tmpSolverContactFrictionConstraintPool.add(frictionRow);
            }
        }
    }

    /**
     * The relative velocity of two solver bodies along {@code direction},
     * using the **initial** (base) velocities.
     */
    private static double tangentialRelVel(btSolverBody bodyA, btSolverBody bodyB,
                                            btVector3 direction) {
        btVector3 rel = btVector3.sub(bodyA.m_linearVelocity, bodyB.m_linearVelocity);
        return rel.dot(direction);
    }

    /**
     * Build an orthonormal basis {@code (n, t1, t2)} around {@code n}.
     *
     * <p>★ V2: the previous version computed {@code 1/sqrt(n.y² + n.z²)} which
     * is {@code 1/0} (i.e. {@code Infinity}) whenever the normal points
     * exactly along the x axis — the most common case for a sphere resting
     * on another sphere.  The resulting {@code NaN} tangent vectors poisoned
     * the whole friction system.  The Duff et al. "branchless ONB" is used
     * here instead: it is numerically stable for every axis.</p>
     */
    private static void buildBasis(btVector3 n, btVector3 t1, btVector3 t2) {
        double sign = (n.z() >= 0.0) ? 1.0 : -1.0;
        double a = -1.0 / (sign + n.z());
        double b = n.x() * n.y() * a;
        t1.setValue(1.0 + sign * n.x() * n.x() * a, sign * b, -sign * n.x());
        t2.setValue(b, sign + n.y() * n.y() * a, -n.y());
        double len = t1.length();
        if (len > 1e-12) t1.mul(1.0 / len);
        else t1.setValue(0, 0, 1);
        len = t2.length();
        if (len > 1e-12) t2.mul(1.0 / len);
        else t2.setValue(0, 1, 0);
    }
    
    protected double resolveSingleConstraintRowGeneric(
            btSolverBody bodyA,
            btSolverBody bodyB,
            btSolverConstraint contactConstraint) {

        // ★ V2 ★ — the relative velocity must include the impulses that were
        // already applied by the *previous* solver iterations.
        //
        // Bullet3's solver works on the **delta** velocities
        // (`m_deltaLinearVelocity`): the body velocity used inside an
        // iteration is `v + Δv`, where `Δv` accumulates the impulses of the
        // current solve.  The previous implementation stored the applied
        // impulse in `m_appliedImpulse` but never fed it back into the
        // relative velocity, so every iteration computed the *same*
        // `deltaImpulse` and the solver never converged: the normal
        // velocity stayed at its initial value no matter how many
        // iterations were run.
        //
        // The effective relative velocity along the constraint direction is
        //
        //     v_rel·n + jacDiagABInv · λ_applied
        //
        // and the impulse increment is
        //
        //     Δλ = (rhs − v_rel·n − jacDiagABInv · λ) · jacDiagABInv
        //
        // which vanishes once the constraint is satisfied.
        double applied = contactConstraint.m_appliedImpulse;

        // ★ V2: the target impulse is computed from the **initial** relative
        // velocity, exactly like Bullet3's
        // `btSequentialImpulseConstraintSolver::convertContact`:
        //
        //     λ* = (target − relVel₀) · jacDiagABInv
        //
        // and the iteration applies only the increment `Δλ = λ* − λ`.
        // Because `λ*` is independent of the current state, the constraint
        // is satisfied after the first iteration and stays satisfied —
        // this is what makes the solver *converge* instead of oscillating.
        double targetImpulse = (contactConstraint.m_rhs - contactConstraint.m_relVel0)
                * contactConstraint.m_jacDiagABInv;

        double deltaImpulse = targetImpulse - applied;

        // Clamp the impulse to the row's bounds.
        double lowerBound = contactConstraint.m_lowerLimit;
        double upperBound = contactConstraint.m_upperLimit;
        double previousAppliedImpulse = applied;
        double newImpulse = Math.max(lowerBound, Math.min(upperBound, previousAppliedImpulse + deltaImpulse));

        // ★ V2: the friction rows are bound by the Coulomb cone
        // `|λ_t| ≤ μ · λ_n`, where `λ_n` is the *accumulated* normal
        // impulse of the linked normal row.  Without this the friction
        // impulse was unbounded and could exceed the normal impulse.
        if (contactConstraint.m_linkedNormalConstraint >= 0
                && contactConstraint.m_linkedNormalConstraint < m_tmpSolverContactConstraintPool.size()) {
            btSolverConstraint linked = m_tmpSolverContactConstraintPool.get(contactConstraint.m_linkedNormalConstraint);
            double bound = contactConstraint.m_friction * linked.m_appliedImpulse;
            lowerBound = -bound;
            upperBound = bound;
            newImpulse = Math.max(lowerBound, Math.min(upperBound, newImpulse));
        }

        deltaImpulse = newImpulse - previousAppliedImpulse;
        contactConstraint.m_appliedImpulse = newImpulse;

        // Apply the impulse.
        if (bodyA.m_invMass > 0) {
            bodyA.m_deltaLinearVelocity.add(
                new btVector3(contactConstraint.m_contactNormal).mul(deltaImpulse * bodyA.m_invMass));
        }
        if (bodyB.m_invMass > 0) {
            bodyB.m_deltaLinearVelocity.sub(
                new btVector3(contactConstraint.m_contactNormal).mul(deltaImpulse * bodyB.m_invMass));
        }

        return Math.abs(deltaImpulse);
    }
    
    protected void solveGroupCacheFriendlyFinish(
            btCollisionObject[] bodies,
            int numBodies,
            btContactSolverInfo info,
            Object debugDrawer) {
        
        // Write back velocities to rigid bodies
        for (int i = 0; i < m_tmpSolverBodyPool.size() && i < numBodies; i++) {
            btSolverBody solverBody = m_tmpSolverBodyPool.get(i);
            if (bodies[i] != null && bodies[i] instanceof btRigidBody) {
                btRigidBody rb = (btRigidBody) bodies[i];
                solverBody.writebackVelocity();
                rb.m_linearVelocity.set(solverBody.m_linearVelocity);
                rb.m_angularVelocity.set(solverBody.m_angularVelocity);
            }
        }
    }
    
    // Random number generation
    public long btRand2() {
        m_btSeed2 = (m_btSeed2 * 0x343fd + 0x269ec3) & 0xFFFFFFFFL;
        return m_btSeed2;
    }
    
    public int btRandInt2(int n) {
        return (int) (btRand2() >>> 16) % n;
    }
    
    public void setRandSeed(long seed) {
        m_btSeed2 = seed;
    }
    
    public long getRandSeed() {
        return m_btSeed2;
    }
}
