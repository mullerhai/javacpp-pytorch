/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.bullet3.inversekinetics;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btQuaternion;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btScalar;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

import java.io.Serializable;

/**
 * Jacobian-based inverse kinematics solver.
 *
 * <p>This solver uses the Jacobian matrix to iteratively update joint
 * configurations toward the target. It supports both pseudo-inverse
 * and Damped Least Squares (DLS) inversion methods.</p>
 *
 * <h2>Mathematical Framework</h2>
 *
 * <h3>Problem Formulation</h3>
 * <p>Given a kinematic mapping {@code f: ℝⁿ → ℝ³} from joint angles
 * {@code q = [q₀, q₁, ..., qₙ₋₁]ᵀ} to end-effector position {@code x ∈ ℝ³},
 * we want to find {@code q*} such that {@code f(q*) = x_target}.</p>
 *
 * <h3>Velocity-level Solution</h3>
 * <p>At the velocity level, we linearize the kinematics:</p>
 * <pre>{@code
 * Δx = J(q) * Δq
 * }</pre>
 * <p>where {@code J(q) = ∂f/∂q} is the {@code 3×n} Jacobian matrix.</p>
 *
 * <h3>Pseudo-inverse Solution</h3>
 * <p>The minimum-norm joint velocity that achieves the desired end-effector
 * velocity is:</p>
 * <pre>{@code
 * Δq = J⁺ * Δx
 * }</pre>
 * <p>where {@code J⁺ = Jᵀ * (J * Jᵀ)⁻¹} is the Moore-Penrose pseudo-inverse.
 * This solves:</p>
 * <pre>{@code
 * min ||Δq||²  subject to J * Δq = Δx
 * }</pre>
 *
 * <h3>Damped Least Squares (DLS)</h3>
 * <p>Near singular configurations, {@code J * Jᵀ} becomes ill-conditioned.
 * DLS adds regularization:</p>
 * <pre>{@code
 * Δq = Jᵀ * (J * Jᵀ + λ²I)⁻¹ * Δx
 * }</pre>
 * <p>where {@code λ > 0} is the damping factor. This changes the problem to:</p>
 * <pre>{@code
 * min ||J * Δq - Δx||² + λ² * ||Δq||²
 * }</pre>
 * <p>The trade-off parameter {@code λ²} penalizes large joint velocities,
 * providing smooth motion near singularities at the cost of reduced accuracy.</p>
 *
 * <h3>Singular Value Decomposition (SVD)</h3>
 * <p>The pseudo-inverse can be expressed via SVD:</p>
 * <pre>{@code
 * J = U * Σ * Vᵀ
 * J⁺ = V * Σ⁺ * Uᵀ
 * }</pre>
 * <p>where {@code Σ = diag(σ₁, σ₂, σ₃)} are singular values and
 * {@code Σ⁺ = diag(1/σ₁, 1/σ₂, 1/σ₃, 0, ...)}. Near-zero singular values
 * are thresholded to avoid numerical instability.</p>
 *
 * <h2>6-DOF Extension (Position + Orientation)</h2>
 *
 * <p>For tasks requiring both position and orientation control, the
 * 6-DOF Jacobian includes angular velocity terms:</p>
 * <pre>{@code
 * [ v_ee   ]   [ J_linear ]   [ Δq ]
 * [ ω_ee   ] = [ J_angular ] * [ Δq ]
 * }</pre>
 * <p>where {@code ω_ee} is the end-effector angular velocity needed to
 * achieve the desired orientation change.</p>
 *
 * <h2>Configuration Parameters</h2>
 *
 * <h3>Damping Factor</h3>
 * <ul>
 *   <li>{@code λ = 0.0}: Standard pseudo-inverse (fast but unstable near singularities)</li>
 *   <li>{@code λ = 0.01 - 0.1}: Good balance for general manipulation tasks</li>
 *   <li>{@code λ = 0.2 - 0.5}: Very damped, suitable for highly constrained poses</li>
 * </ul>
 *
 * <h3>Max Iterations and Step Size</h3>
 * <p>The iteration update is:</p>
 * <pre>{@code
 * q_{k+1} = q_k + α * Δq_k
 * }</pre>
 * <p>where {@code α ∈ (0, 1]} is the step size. Smaller values give
 * smoother convergence but require more iterations.</p>
 *
 * <h2>Usage Example</h2>
 * <pre>{@code
 * btVector3[] joints = {
 *     new btVector3(0, 0, 0),
 *     new btVector3(1, 0, 0),
 *     new btVector3(2, 0, 0),
 *     new btVector3(3, 0, 0)
 * };
 *
 * btVector3[] axes = {
 *     new btVector3(0, 1, 0),
 *     new btVector3(0, 1, 0),
 *     new btVector3(0, 1, 0),
 *     new btVector3(0, 1, 0)
 * };
 *
 * btJacobianIKSolver solver = new btJacobianIKSolver(joints, axes);
 * solver.setDampingFactor(0.05);
 * solver.setTargetPosition(new btVector3(2, 1, 0.5));
 *
 * boolean converged = solver.solve(100, 1e-4);
 * btVector3[] result = solver.getJointPositions();
 * }</pre>
 *
 * @author torchMuller Project
 * @see <a href="https://en.wikipedia.org/wiki/Jacobian_based_inverse_kinematics">
 *      Jacobian-based IK on Wikipedia</a>
 */
public final class btJacobianIKSolver implements btIKInterface {
    private static final long serialVersionUID = 1L;

    // ---- Chain configuration ----

    /** Number of joints. */
    private final int numJoints;

    /** Joint positions (world coordinates). */
    private final btVector3[] jointPositions;

    /** Joint orientations (quaternions). */
    private final btQuaternion[] jointOrientations;

    /** Rotation axis for each joint. */
    private final btVector3[] rotationAxes;

    /** Joint angle values (scalar). */
    private double[] jointAngles;

    /** Link lengths. */
    private final double[] linkLengths;

    // ---- Target ----

    /** Target position. */
    private btVector3 targetPosition;

    /** Target orientation. */
    private btQuaternion targetOrientation;

    /** Offset from last joint to end-effector. */
    private btVector3 endEffectorOffset;

    // ---- Solver configuration ----

    /** Damping factor for DLS (λ² in the formulation). */
    private double dampingFactor;

    /** Step size for joint updates (α). */
    private double stepSize;

    /** Use 6-DOF Jacobian (position + orientation). */
    private boolean use6DOF;

    /** Use DLS instead of pseudo-inverse. */
    private boolean useDLS;

    /** Maximum joint velocity per iteration (rad). */
    private double maxJointVelocity;

    /** Joint angle limits. */
    private JointLimitConfig[] jointLimits;

    // ---- Statistics ----

    private int iterations;
    private boolean converged;
    private double positionError;
    private double orientationError;

    /**
     * Joint limit configuration.
     */
    public static class JointLimitConfig implements Serializable {
        private static final long serialVersionUID = 1L;

        public final int jointIndex;
        public final double lowerLimit;
        public final double upperLimit;
        public final double maxVelocity; // maximum velocity near limit

        public JointLimitConfig(int jointIndex, double lowerLimit,
                                  double upperLimit, double maxVelocity) {
            this.jointIndex = jointIndex;
            this.lowerLimit = lowerLimit;
            this.upperLimit = upperLimit;
            this.maxVelocity = maxVelocity > 0 ? maxVelocity : 0.1;
        }
    }

    /**
     * Creates a Jacobian IK solver.
     *
     * @param jointPositions initial joint positions
     * @param rotationAxes   rotation axis for each joint
     */
    public btJacobianIKSolver(btVector3[] jointPositions, btVector3[] rotationAxes) {
        if (jointPositions.length < 2) {
            throw new IllegalArgumentException("Jacobian IK requires at least 2 joints");
        }

        this.numJoints = jointPositions.length;
        this.jointPositions = new btVector3[numJoints];
        this.jointOrientations = new btQuaternion[numJoints];
        this.rotationAxes = new btVector3[numJoints];
        for (int i = 0; i < numJoints; i++) {
            this.jointPositions[i] = new btVector3(jointPositions[i]);
            this.jointOrientations[i] = new btQuaternion(0, 0, 0, 1);
            this.rotationAxes[i] = new btVector3(rotationAxes[i]).normalize();
        }

        // Compute link lengths
        this.linkLengths = new double[numJoints - 1];
        for (int i = 0; i < numJoints - 1; i++) {
            this.linkLengths[i] = jointPositions[i].distance(jointPositions[i + 1]);
        }

        // Initialize joint angles from positions
        this.jointAngles = new double[numJoints];
        for (int i = 0; i < numJoints; i++) {
            this.jointAngles[i] = 0.0; // Will be computed during solve
        }

        this.targetPosition = new btVector3();
        this.endEffectorOffset = new btVector3();
        this.dampingFactor = 0.05;
        this.stepSize = 1.0;
        this.use6DOF = false;
        this.useDLS = true;
        this.maxJointVelocity = Math.PI;
        this.jointLimits = new JointLimitConfig[0];
        this.iterations = 0;
        this.converged = false;
        this.positionError = Double.MAX_VALUE;
        this.orientationError = Double.MAX_VALUE;
    }

    // ===================================================================
    // btIKInterface implementation
    // ===================================================================

    @Override
    public void setTargetPosition(btVector3 target) {
        this.targetPosition.setValue(target);
    }

    @Override
    public void setTargetOrientation(btQuaternion target) {
        this.targetOrientation = new btQuaternion(target);
        this.use6DOF = true;
    }

    /**
     * Solves the IK problem using Jacobian-based iterative optimization.
     *
     * <p>The solver repeatedly:</p>
     * <ol>
     *   <li>Computes the end-effector error {@code Δx = target - current}</li>
     *   <li>Computes the Jacobian {@code J} at the current configuration</li>
     *   <li>Inverts the Jacobian (pseudo-inverse or DLS)</li>
     *   <li>Updates joint angles: {@code q += α * J⁺ * Δx}</li>
     *   <li>Recomputes joint positions from angles via forward kinematics</li>
     * </ol>
     *
     * @param maxIterations maximum number of iterations
     * @param tolerance      convergence tolerance
     * @return true if converged
     */
    @Override
    public boolean solve(int maxIterations, double tolerance) {
        iterations = 0;
        converged = false;

        // Initialize joint angles from current positions
        initializeJointAngles();

        for (iterations = 0; iterations < maxIterations; iterations++) {
            // Compute current end-effector state
            btVector3 eePos = computeEndEffectorPosition();
            btQuaternion eeOrient = computeEndEffectorOrientation();

            // Compute errors
            positionError = eePos.distance(targetPosition);

            if (use6DOF && targetOrientation != null) {
                orientationError = btIKUtil.quaternionAngle(eeOrient, targetOrientation);
            } else {
                orientationError = 0.0;
            }

            // Check convergence
            if (positionError <= tolerance && orientationError <= tolerance * 10) {
                converged = true;
                return true;
            }

            // Compute joint angle updates
            double[] deltaAngles = computeJacobianUpdate();

            // Apply updates with step size and clamping
            for (int i = 0; i < numJoints; i++) {
                double delta = deltaAngles[i] * stepSize;

                // Clamp to max velocity
                if (Math.abs(delta) > maxJointVelocity) {
                    delta = Math.signum(delta) * maxJointVelocity;
                }

                jointAngles[i] += delta;
            }

            // Apply joint limits
            applyJointLimits();

            // Update joint positions from angles
            updatePositionsFromAngles();
        }

        // Final error check
        btVector3 eePos = computeEndEffectorPosition();
        positionError = eePos.distance(targetPosition);
        if (use6DOF && targetOrientation != null) {
            orientationError = btIKUtil.quaternionAngle(
                computeEndEffectorOrientation(), targetOrientation);
        }
        converged = positionError <= tolerance;
        return converged;
    }

    @Override
    public btVector3[] getJointPositions() {
        btVector3[] copy = new btVector3[numJoints];
        for (int i = 0; i < numJoints; i++) {
            copy[i] = new btVector3(jointPositions[i]);
        }
        return copy;
    }

    @Override
    public double getError() {
        return positionError;
    }

    @Override
    public int getIterations() {
        return iterations;
    }

    @Override
    public boolean hasConverged() {
        return converged;
    }

    @Override
    public void reset() {
        for (int i = 0; i < numJoints; i++) {
            jointPositions[i].setValue(0, 0, 0);
            jointOrientations[i].setValue(0, 0, 0, 1);
            jointAngles[i] = 0.0;
        }
        iterations = 0;
        converged = false;
        positionError = Double.MAX_VALUE;
        orientationError = Double.MAX_VALUE;
    }

    @Override
    public int getJointCount() {
        return numJoints;
    }

    // ===================================================================
    // Jacobian IK core
    // ===================================================================

    /**
     * Initializes joint angles from current positions using forward kinematics.
     *
     * <p>This computes a consistent set of joint angles that reproduces
     * the current joint positions. The initial angles are computed by
     * projecting each joint's position onto its rotation axis.</p>
     */
    private void initializeJointAngles() {
        // For a chain with Y-axis rotation, the joint angle is the Y-axis
        // rotation needed to align the link direction
        for (int i = 0; i < numJoints - 1; i++) {
            btVector3 link = btVector3.sub(jointPositions[i + 1], jointPositions[i]);
            btVector3 axis = rotationAxes[i];

            // Project link onto plane perpendicular to axis
            double linkLen = link.length();
            if (linkLen < btScalar.SIMD_EPSILON) continue;

            link = new btVector3(link).mul(1.0 / linkLen);
            double dot = link.dot(axis);

            // Simple heuristic for Y-axis rotation
            if (Math.abs(axis.y()) > 0.9) {
                // Rotation around Y: use atan2 of X and Z components
                jointAngles[i] = Math.atan2(link.x(), link.z());
            } else {
                jointAngles[i] = dot * linkLen;
            }
        }
    }

    /**
     * Computes the joint angle update using Jacobian pseudo-inverse or DLS.
     *
     * <p>The update is:</p>
     * <pre>{@code
     * Δq = J⁺ * Δx
     * }</pre>
     * <p>where {@code Δx} is the end-effector position error.</p>
     *
     * @return array of joint angle deltas
     */
    private double[] computeJacobianUpdate() {
        btVector3 eePos = computeEndEffectorPosition();

        // Compute position error
        btVector3 deltaX = btVector3.sub(targetPosition, eePos);

        // Compute Jacobian
        double[][] J = btIKUtil.computeJacobian(jointPositions, rotationAxes, eePos);

        // Compute Jacobian pseudo-inverse
        double[][] Jinv;
        if (useDLS) {
            Jinv = btIKUtil.dampedLeastSquaresInverse(J, dampingFactor);
        } else {
            Jinv = btIKUtil.pseudoInverse(J);
        }

        // Compute joint velocity: Δq = J⁺ * Δx
        return btIKUtil.matrixTimesVector(Jinv,
            new double[] { deltaX.x(), deltaX.y(), deltaX.z() }
        );
    }

    /**
     * Computes the 6-DOF Jacobian update (position + orientation).
     */
    private double[] computeJacobian6DOFUpdate() {
        btVector3 eePos = computeEndEffectorPosition();
        btQuaternion eeOrient = computeEndEffectorOrientation();

        // Compute position error
        btVector3 deltaPos = btVector3.sub(targetPosition, eePos);

        // Compute orientation error as a quaternion difference
        btQuaternion deltaQuat = null;
        if (targetOrientation != null) {
            deltaQuat = btIKUtil.quaternionProduct(
                targetOrientation,
                btIKUtil.quaternionInverse(eeOrient)
            );
        }

        // Build 6-DOF error vector
        double[] deltaX = new double[6];
        deltaX[0] = deltaPos.x();
        deltaX[1] = deltaPos.y();
        deltaX[2] = deltaPos.z();
        if (deltaQuat != null) {
            // Convert quaternion error to axis-angle
            double[] angleOut = new double[1];
            btVector3 axisOut = new btVector3();
            btIKUtil.quaternionToAxisAngle(deltaQuat, axisOut, angleOut);
            deltaX[3] = axisOut.x() * angleOut[0];
            deltaX[4] = axisOut.y() * angleOut[0];
            deltaX[5] = axisOut.z() * angleOut[0];
        }

        // Compute 6-DOF Jacobian
        double[][] J = btIKUtil.computeJacobian6DOF(
            jointPositions, jointOrientations, rotationAxes, eePos);

        // Compute pseudo-inverse
        double[][] Jinv;
        if (useDLS) {
            Jinv = btIKUtil.dampedLeastSquaresInverse(J, dampingFactor);
        } else {
            Jinv = btIKUtil.pseudoInverse(J);
        }

        return btIKUtil.matrixTimesVector(Jinv, deltaX);
    }

    /**
     * Computes end-effector position from joint angles.
     */
    private btVector3 computeEndEffectorPosition() {
        if (numJoints == 0) return new btVector3();
        btVector3 lastJoint = jointPositions[numJoints - 1];
        return btVector3.add(lastJoint, endEffectorOffset);
    }

    /**
     * Computes end-effector orientation from joint angles.
     */
    private btQuaternion computeEndEffectorOrientation() {
        btQuaternion result = new btQuaternion(0, 0, 0, 1);
        for (int i = 0; i < numJoints; i++) {
            btQuaternion jointRot = btIKUtil.axisAngleToQuaternion(
                rotationAxes[i], jointAngles[i]);
            result = btIKUtil.quaternionProduct(result, jointRot);
        }
        return result;
    }

    /**
     * Updates joint positions from current joint angles.
     *
     * <p>Uses a simplified FK model where each joint rotates around
     * its axis by the current angle value. The chain is rebuilt from
     * the base.</p>
     */
    private void updatePositionsFromAngles() {
        if (numJoints == 0) return;

        // First joint is at base
        jointPositions[0].setValue(
            jointPositions[0].x(), jointPositions[0].y(), jointPositions[0].z());

        // Each subsequent joint is linked to the previous one
        for (int i = 0; i < numJoints - 1; i++) {
            btQuaternion rot = btIKUtil.axisAngleToQuaternion(rotationAxes[i], jointAngles[i]);
            btVector3 offset = new btVector3(linkLengths[i], 0, 0);

            // Rotate the offset by the cumulative rotation
            btQuaternion cumulative = new btQuaternion(0, 0, 0, 1);
            for (int j = 0; j <= i; j++) {
                btQuaternion jointRot = btIKUtil.axisAngleToQuaternion(rotationAxes[j], jointAngles[j]);
                cumulative = btIKUtil.quaternionProduct(cumulative, jointRot);
            }

            // Compute new position: accumulate from base
            btVector3 dir = rot.rotate(offset);
            jointPositions[i + 1].setValue(
                jointPositions[i].x() + dir.x(),
                jointPositions[i].y() + dir.y(),
                jointPositions[i].z() + dir.z()
            );
        }

        // Update orientations
        for (int i = 0; i < numJoints; i++) {
            btQuaternion cumulative = new btQuaternion(0, 0, 0, 1);
            for (int j = 0; j <= i; j++) {
                btQuaternion jointRot = btIKUtil.axisAngleToQuaternion(rotationAxes[j], jointAngles[j]);
                cumulative = btIKUtil.quaternionProduct(cumulative, jointRot);
            }
            jointOrientations[i].setValue(cumulative.x(), cumulative.y(), cumulative.z(), cumulative.w());
        }
    }

    /**
     * Applies joint angle limits with velocity clamping.
     */
    private void applyJointLimits() {
        for (JointLimitConfig limit : jointLimits) {
            int idx = limit.jointIndex;
            if (idx < 0 || idx >= numJoints) continue;

            if (jointAngles[idx] < limit.lowerLimit) {
                jointAngles[idx] = limit.lowerLimit;
            } else if (jointAngles[idx] > limit.upperLimit) {
                jointAngles[idx] = limit.upperLimit;
            }
        }
    }

    // ===================================================================
    // Configuration methods
    // ===================================================================

    /**
     * Sets the damping factor for DLS.
     *
     * <p>Higher values provide more stability near singularities but
     * reduce convergence accuracy.</p>
     *
     * @param lambda damping factor (recommended: 0.01 to 0.2)
     */
    public void setDampingFactor(double lambda) {
        this.dampingFactor = Math.max(0.0, lambda);
        this.useDLS = lambda > 0.0;
    }

    /**
     * Sets the step size for joint updates.
     *
     * @param stepSize step size in (0, 1]; default is 1.0
     */
    public void setStepSize(double stepSize) {
        this.stepSize = btIKUtil.clamp(stepSize, 0.01, 1.0);
    }

    /**
     * Sets whether to use DLS or standard pseudo-inverse.
     *
     * @param useDLS true for DLS, false for pseudo-inverse
     */
    public void setUseDLS(boolean useDLS) {
        this.useDLS = useDLS;
    }

    /**
     * Enables 6-DOF control (position + orientation).
     *
     * @param enabled true to enable orientation control
     */
    public void set6DOF(boolean enabled) {
        this.use6DOF = enabled;
    }

    /**
     * Sets the maximum joint velocity per iteration.
     *
     * @param maxVelocity maximum velocity in radians
     */
    public void setMaxJointVelocity(double maxVelocity) {
        this.maxJointVelocity = maxVelocity;
    }

    /**
     * Adds a joint angle limit.
     *
     * @param index      joint index
     * @param lowerLimit minimum angle in radians
     * @param upperLimit maximum angle in radians
     */
    public void addJointLimit(int index, double lowerLimit, double upperLimit) {
        JointLimitConfig[] newLimits = new JointLimitConfig[jointLimits.length + 1];
        System.arraycopy(jointLimits, 0, newLimits, 0, jointLimits.length);
        newLimits[jointLimits.length] = new JointLimitConfig(index, lowerLimit, upperLimit, 0.1);
        this.jointLimits = newLimits;
    }

    /**
     * Sets the end-effector offset from the last joint.
     */
    public void setEndEffectorOffset(btVector3 offset) {
        this.endEffectorOffset.setValue(offset);
    }

    /**
     * Returns the current joint angles.
     */
    public double[] getJointAngles() {
        return jointAngles.clone();
    }

    /**
     * Returns the current end-effector position.
     */
    public btVector3 getEndEffectorPosition() {
        return computeEndEffectorPosition();
    }

    /**
     * Returns the current end-effector orientation.
     */
    public btQuaternion getEndEffectorOrientation() {
        return computeEndEffectorOrientation();
    }

    /**
     * Returns the position error.
     */
    public double getPositionError() {
        return positionError;
    }

    /**
     * Returns the orientation error.
     */
    public double getOrientationError() {
        return orientationError;
    }

    /**
     * Returns the manipulability measure of the current configuration.
     *
     * <p>Higher values indicate better-conditioned configurations.</p>
     */
    public double getManipulability() {
        btVector3 eePos = computeEndEffectorPosition();
        double[][] J = btIKUtil.computeJacobian(jointPositions, rotationAxes, eePos);
        return btIKUtil.computeManipulability(J);
    }

    @Override
    public String toString() {
        return "btJacobianIKSolver(joints=" + numJoints
            + ", iter=" + iterations
            + ", posErr=" + String.format("%.6f", positionError)
            + ", orientErr=" + String.format("%.6f", orientationError)
            + ", converged=" + converged
            + ", damping=" + dampingFactor + ")";
    }
}
