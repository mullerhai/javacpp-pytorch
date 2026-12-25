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
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

import java.io.Serializable;

/**
 * Cyclic Coordinate Descent (CCD) inverse kinematics solver.
 *
 * <p>CCD is an iterative, heuristic IK algorithm that optimizes each joint
 * individually and sequentially to reduce the end-effector error. It was
 * originally developed for skeleton animation and is widely used in robotics,
 * computer graphics, and game development.</p>
 *
 * <h2>Algorithm Overview</h2>
 *
 * <p>CCD operates on the principle of <em>joint-by-joint optimization</em>:
 * in each iteration, it adjusts a single joint's angle to directly minimize
 * the distance between the end-effector and the target. Joints are processed
 * from the end-effector back toward the base, cycling repeatedly until
 * convergence.</p>
 *
 * <h3>Single Joint Update</h3>
 *
 * <p>For a revolute joint at position {@code P_j} with rotation axis {@code a},
 * the optimal rotation is computed to align the end-effector with the target.
 * The update is derived as follows:</p>
 *
 * <p>Let {@code E} be the current end-effector position and {@code T} the target.
 * The error vector is {@code e = T - E}. The joint update rotates {@code E}
 * around {@code a} by angle {@code θ}:</p>
 *
 * <pre>{@code
 * E_new = E + θ * (a × E) + O(θ²)
 * }</pre>
 *
 * <p>The optimal {@code θ} is computed by projecting the error onto the
 * rotation plane perpendicular to {@code a}:</p>
 *
 * <pre>{@code
 * d1 = (E - P_j) × a          // current direction from joint to EE
 * d2 = (T - P_j) × a          // desired direction from joint to EE
 * θ = angle(d1, d2)           // shortest rotation to align
 * }</pre>
 *
 * <p>The angle is computed using the cross product and dot product:</p>
 *
 * <pre>{@code
 * θ = atan2(||d1 × d2||, d1 · d2)
 * }</pre>
 *
 * <h3>CCD Iteration Pseudocode</h3>
 * <pre>{@code
 * for iteration = 1 to maxIterations:
 *     for joint = lastJoint down to firstJoint:
 *         E = forwardKinematics(joint)
 *         T = target
 *         a = rotationAxis[joint]
 *         P = jointPosition[joint]
 *
 *         d1 = cross(E - P, a)
 *         d2 = cross(T - P, a)
 *         θ = atan2(dot(cross(d1, d2), a), dot(d1, d2))
 *
 *         applyRotation(joint, a, θ)
 *         if distance(E, T) < tolerance:
 *             return CONVERGED
 * }</pre>
 *
 * <h2>Key Properties</h2>
 * <ul>
 *   <li><b>Fast convergence</b>: CCD typically converges in fewer iterations
 *       than FABRIK for chains with many joints, especially when starting
 *       near the solution.</li>
 *   <li><b>Joint-oriented</b>: Each joint is optimized independently, making
 *       it easy to handle different joint types (revolute, prismatic).</li>
 *   <li><b>Bias toward base</b>: CCD tends to distribute changes across all
 *       joints, often producing more natural-looking poses than FABRIK for
 *       some applications.</li>
 *   <li><b>No orientation control</b>: Basic CCD only handles position targets.
 *       Orientation control requires extending to 6-DOF CCD.</li>
 *   <li><b>Local minima</b>: CCD can get stuck in local minima, especially
 *       for highly constrained chains or targets near singularities.</li>
 * </ul>
 *
 * <h2>Usage Example</h2>
 * <pre>{@code
 * // Define a 4-joint chain
 * btVector3[] joints = {
 *     new btVector3(0, 0, 0),
 *     new btVector3(1, 0, 0),
 *     new btVector3(2, 0, 0),
 *     new btVector3(3, 0, 0)
 * };
 *
 * // All joints rotate around Y-axis
 * btVector3[] axes = {
 *     new btVector3(0, 1, 0),
 *     new btVector3(0, 1, 0),
 *     new btVector3(0, 1, 0),
 *     new btVector3(0, 1, 0)
 * };
 *
 * btCCDIKSolver solver = new btCCDIKSolver(joints, axes);
 * solver.setTargetPosition(new btVector3(2, 1, 0.5));
 *
 * boolean converged = solver.solve(50, 1e-4);
 * btVector3[] result = solver.getJointPositions();
 * }</pre>
 *
 * @author torchMuller Project
 * @see <a href="https://en.wikipedia.org/wiki/Cyclic_coordinate_descent">
 *      CCD on Wikipedia</a>
 */
public final class btCCDIKSolver implements btIKInterface {
    private static final long serialVersionUID = 1L;

    // ---- Chain configuration ----

    /** Number of joints. */
    private final int numJoints;

    /** Rotation axis for each joint (world coordinates, unit vector). */
    private final btVector3[] rotationAxes;

    /** Local pivot positions of each joint relative to the previous joint.
     *  These define the kinematic structure. */
    private final btVector3[] localPivotOffsets;

    /** Link lengths (distance between consecutive joints). */
    private final double[] linkLengths;

    // ---- Runtime state ----

    /** Current joint positions. */
    private btVector3[] jointPositions;

    /** Current joint orientations (quaternions). */
    private btQuaternion[] jointOrientations;

    /** Target end-effector position. */
    private btVector3 targetPosition;

    /** Target orientation (not used in basic CCD). */
    private btQuaternion targetOrientation;

    /** Offset from last joint to end-effector. */
    private btVector3 endEffectorOffset;

    // ---- Solver configuration ----

    /** Maximum step size per iteration (radians) for stability. */
    private double maxStep;

    /** Whether to use damping for smoother convergence. */
    private boolean useDamping;

    /** Damping factor when useDamping is true. */
    private double dampingFactor;

    /** Joint angle limits. */
    private JointLimit[] jointLimits;

    // ---- Statistics ----

    private int iterations;
    private boolean converged;
    private double error;

    /**
     * Joint angle limit specification.
     */
    public static class JointLimit implements Serializable {
        private static final long serialVersionUID = 1L;

        public final int jointIndex;
        public final double lowerLimit;
        public final double upperLimit;

        public JointLimit(int jointIndex, double lowerLimit, double upperLimit) {
            this.jointIndex = jointIndex;
            this.lowerLimit = lowerLimit;
            this.upperLimit = upperLimit;
        }
    }

    /**
     * Creates a CCD solver for a kinematic chain.
     *
     * <p>The rotation axes should be in world coordinates. For a typical
     * revolute joint, this is a constant unit vector (e.g., {@code [0,1,0]}
     * for Y-axis rotation).</p>
     *
     * @param jointPositions initial joint positions
     * @param rotationAxes   rotation axis for each joint (world coords, unit vectors)
     */
    public btCCDIKSolver(btVector3[] jointPositions, btVector3[] rotationAxes) {
        this(jointPositions, rotationAxes, null);
    }

    /**
     * Creates a CCD solver with explicit link lengths.
     *
     * @param jointPositions initial joint positions
     * @param rotationAxes   rotation axis for each joint
     * @param linkLengths    explicit link lengths (optional, computed from positions if null)
     */
    public btCCDIKSolver(btVector3[] jointPositions, btVector3[] rotationAxes,
                          double[] linkLengths) {
        if (jointPositions.length < 2) {
            throw new IllegalArgumentException("CCD requires at least 2 joints");
        }
        if (rotationAxes.length != jointPositions.length) {
            throw new IllegalArgumentException(
                "rotationAxes must have same length as jointPositions");
        }

        this.numJoints = jointPositions.length;
        this.rotationAxes = new btVector3[numJoints];
        for (int i = 0; i < numJoints; i++) {
            this.rotationAxes[i] = new btVector3(rotationAxes[i]).normalize();
        }

        // Compute local pivot offsets from joint positions
        this.localPivotOffsets = new btVector3[numJoints];
        this.localPivotOffsets[0] = new btVector3(jointPositions[0]);
        for (int i = 1; i < numJoints; i++) {
            this.localPivotOffsets[i] = btVector3.sub(
                jointPositions[i], jointPositions[i - 1]
            );
        }

        // Link lengths
        if (linkLengths != null) {
            this.linkLengths = linkLengths.clone();
        } else {
            this.linkLengths = new double[numJoints - 1];
            for (int i = 0; i < numJoints - 1; i++) {
                this.linkLengths[i] = jointPositions[i].distance(jointPositions[i + 1]);
            }
        }

        // Runtime state
        this.jointPositions = new btVector3[numJoints];
        this.jointOrientations = new btQuaternion[numJoints];
        for (int i = 0; i < numJoints; i++) {
            this.jointPositions[i] = new btVector3(jointPositions[i]);
            this.jointOrientations[i] = new btQuaternion(0, 0, 0, 1);
        }

        this.targetPosition = new btVector3();
        this.endEffectorOffset = new btVector3();
        this.maxStep = Math.PI;
        this.useDamping = false;
        this.dampingFactor = 0.1;
        this.jointLimits = new JointLimit[0];
        this.iterations = 0;
        this.converged = false;
        this.error = Double.MAX_VALUE;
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
    }

    /**
     * Solves the IK problem using the CCD algorithm.
     *
     * <p>Each outer iteration cycles through all joints from end-effector
     * to base, adjusting each one to minimize end-effector error.</p>
     *
     * @param maxIterations maximum number of outer iterations (full joint cycles)
     * @param tolerance     convergence tolerance in world units
     * @return true if converged
     */
    @Override
    public boolean solve(int maxIterations, double tolerance) {
        iterations = 0;
        converged = false;

        // Compute initial end-effector position
        btVector3 eePos = computeEndEffectorPosition();

        for (iterations = 0; iterations < maxIterations; iterations++) {
            error = eePos.distance(targetPosition);

            if (error <= tolerance) {
                converged = true;
                return true;
            }

            // One full CCD cycle: process joints from last to first
            for (int jointIdx = numJoints - 1; jointIdx >= 0; jointIdx--) {
                // Compute current end-effector and error
                eePos = computeEndEffectorPosition();
                btVector3 errorVec = btVector3.sub(targetPosition, eePos);

                if (errorVec.length() < tolerance) {
                    converged = true;
                    return true;
                }

                // Compute optimal rotation for this joint
                double angle = computeOptimalAngle(jointIdx, eePos);

                if (useDamping) {
                    // Damped update: reduce step size near solution
                    angle *= (1.0 - dampingFactor * Math.min(1.0, error));
                }

                // Clamp step size
                if (Math.abs(angle) > maxStep) {
                    angle = Math.signum(angle) * maxStep;
                }

                // Apply rotation
                if (Math.abs(angle) > 1e-8) {
                    applyJointRotation(jointIdx, rotationAxes[jointIdx], angle);
                }

                // Enforce joint limits
                enforceJointLimit(jointIdx);
            }

            // Update end-effector position
            eePos = computeEndEffectorPosition();
        }

        error = eePos.distance(targetPosition);
        converged = error <= tolerance;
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
        return error;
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
        }
        iterations = 0;
        converged = false;
        error = Double.MAX_VALUE;
    }

    @Override
    public int getJointCount() {
        return numJoints;
    }

    // ===================================================================
    // CCD core
    // ===================================================================

    /**
     * Computes the optimal rotation angle for a single joint to reduce
     * the end-effector error.
     *
     * <p>Mathematical derivation:</p>
     * <p>Given joint position {@code P}, rotation axis {@code a}, current
     * end-effector {@code E}, and target {@code T}, we want to find the
     * rotation {@code θ} around {@code a} that minimizes {@code ||E(θ) - T||}.</p>
     *
     * <p>The gradient of the error with respect to {@code θ} is:</p>
     * <pre>{@code
     * dE/dθ = a × (E - P)
     * }</pre>
     *
     * <p>The optimal angle is:</p>
     * <pre>{@code
     * θ* = atan2((T-E) · (a × (E-P)), (T-E) · (E-P))
     * }</pre>
     *
     * <p>Implementation uses the 2D angle between the projected error vectors:</p>
     * <pre>{@code
     * d1 = (E - P) × a     // current direction projected onto rotation plane
     * d2 = (T - P) × a     // desired direction projected onto rotation plane
     * θ* = atan2(||d1 × d2||, d1 · d2)
     * }</pre>
     *
     * @param jointIdx index of the joint to optimize
     * @param eePos    current end-effector position
     * @return optimal rotation angle in radians
     */
    private double computeOptimalAngle(int jointIdx, btVector3 eePos) {
        btVector3 jointPos = jointPositions[jointIdx];
        btVector3 axis = rotationAxes[jointIdx];

        // Vector from joint to end-effector
        btVector3 toEe = btVector3.sub(eePos, jointPos);

        // Vector from joint to target
        btVector3 toTarget = btVector3.sub(targetPosition, jointPos);

        // Project onto plane perpendicular to rotation axis
        btVector3 d1 = cross(toEe, axis);
        btVector3 d2 = cross(toTarget, axis);

        // Compute angle using atan2 for full [-π, π] range
        double crossDot = dot(cross(d1, d2), axis);
        double dotProduct = d1.dot(d2);

        return Math.atan2(crossDot, dotProduct);
    }

    /**
     * Applies a rotation around an axis to a joint and updates the
     * positions of all downstream joints.
     *
     * @param jointIdx index of the joint to rotate
     * @param axis     rotation axis (unit vector)
     * @param angle    rotation angle in radians
     */
    private void applyJointRotation(int jointIdx, btVector3 axis, double angle) {
        // Compute rotation quaternion using Rodrigues' formula
        btQuaternion rotation = new btQuaternion();
        double s = Math.sin(angle * 0.5);
        double c = Math.cos(angle * 0.5);
        rotation.setValue(axis.x() * s, axis.y() * s, axis.z() * s, c);

        // Update orientation
        btQuaternion newOrient = btIKUtil.quaternionProduct(rotation, jointOrientations[jointIdx]);
        jointOrientations[jointIdx].setValue(newOrient.x(), newOrient.y(), newOrient.z(), newOrient.w());

        // Rotate the sub-chain positions around the joint pivot
        btVector3 pivot = jointPositions[jointIdx];
        double ax = axis.x(), ay = axis.y(), az = axis.z();
        double cRot = Math.cos(angle), sRot = Math.sin(angle), t = 1.0 - cRot;

        for (int i = jointIdx + 1; i < numJoints; i++) {
            btVector3 p = jointPositions[i];
            double px = p.x() - pivot.x();
            double py = p.y() - pivot.y();
            double pz = p.z() - pivot.z();

            // Rodrigues' rotation formula
            double rx = (t * ax * ax + cRot) * px
                      + (t * ax * ay - sRot * az) * py
                      + (t * ax * az + sRot * ay) * pz;
            double ry = (t * ax * ay + sRot * az) * px
                      + (t * ay * ay + cRot) * py
                      + (t * ay * az - sRot * ax) * pz;
            double rz = (t * ax * az - sRot * ay) * px
                      + (t * ay * az + sRot * ax) * py
                      + (t * az * az + cRot) * pz;

            p.setValue(rx + pivot.x(), ry + pivot.y(), rz + pivot.z());
        }
    }

    /**
     * Computes the end-effector world position by forward kinematics.
     */
    private btVector3 computeEndEffectorPosition() {
        if (numJoints == 0) return new btVector3();
        btVector3 lastJoint = jointPositions[numJoints - 1];
        return btVector3.add(lastJoint, endEffectorOffset);
    }

    /**
     * Enforces joint angle limits for a specific joint.
     */
    private void enforceJointLimit(int jointIdx) {
        for (JointLimit limit : jointLimits) {
            if (limit.jointIndex != jointIdx) continue;

            // Get current angle around the axis
            btQuaternion q = jointOrientations[jointIdx];
            double angle = btIKUtil.getAngleAroundAxis(q, rotationAxes[jointIdx]);

            // Clamp
            double clamped = btIKUtil.clamp(angle, limit.lowerLimit, limit.upperLimit);

            if (Math.abs(clamped - angle) > 1e-6) {
                // Apply correction rotation
                double delta = clamped - angle;
                btQuaternion correction = btIKUtil.axisAngleToQuaternion(rotationAxes[jointIdx], delta);
                btQuaternion updated = btIKUtil.quaternionProduct(correction, q);
                jointOrientations[jointIdx].setValue(
                    updated.x(), updated.y(), updated.z(), updated.w()
                );
            }
            break;
        }
    }

    // ===================================================================
    // 3D vector operations (primitives)
    // ===================================================================

    private static btVector3 cross(btVector3 a, btVector3 b) {
        return new btVector3(
            a.y() * b.z() - a.z() * b.y(),
            a.z() * b.x() - a.x() * b.z(),
            a.x() * b.y() - a.y() * b.x()
        );
    }

    private static double dot(btVector3 a, btVector3 b) {
        return a.x() * b.x() + a.y() * b.y() + a.z() * b.z();
    }

    // ===================================================================
    // Configuration
    // ===================================================================

    /**
     * Sets the maximum step size per joint update.
     *
     * <p>Smaller values give smoother but slower convergence. Large values
     * may cause oscillation or instability.</p>
     *
     * @param maxStep maximum step in radians
     */
    public void setMaxStep(double maxStep) {
        this.maxStep = maxStep;
    }

    /**
     * Enables damping for more stable convergence near singularities.
     *
     * @param enabled     true to enable damping
     * @param dampingFactor factor in [0, 1); higher = more damping
     */
    public void setDamping(boolean enabled, double dampingFactor) {
        this.useDamping = enabled;
        this.dampingFactor = btIKUtil.clamp(dampingFactor, 0.0, 1.0);
    }

    /**
     * Adds a joint angle limit.
     *
     * @param index      joint index
     * @param lowerLimit minimum angle in radians
     * @param upperLimit maximum angle in radians
     */
    public void addJointLimit(int index, double lowerLimit, double upperLimit) {
        JointLimit[] newLimits = new JointLimit[jointLimits.length + 1];
        System.arraycopy(jointLimits, 0, newLimits, 0, jointLimits.length);
        newLimits[jointLimits.length] = new JointLimit(index, lowerLimit, upperLimit);
        this.jointLimits = newLimits;
    }

    /**
     * Sets the end-effector offset from the last joint.
     */
    public void setEndEffectorOffset(btVector3 offset) {
        this.endEffectorOffset.setValue(offset);
    }

    /**
     * Returns the current end-effector position.
     */
    public btVector3 getEndEffectorPosition() {
        return computeEndEffectorPosition();
    }

    /**
     * Returns the joint orientations.
     */
    public btQuaternion[] getJointOrientations() {
        btQuaternion[] copy = new btQuaternion[numJoints];
        for (int i = 0; i < numJoints; i++) {
            copy[i] = new btQuaternion(jointOrientations[i]);
        }
        return copy;
    }

    /**
     * Returns the rotation axis for a joint.
     */
    public btVector3 getRotationAxis(int jointIndex) {
        return new btVector3(rotationAxes[jointIndex]);
    }

    // ===================================================================
    // String representation
    // ===================================================================

    @Override
    public String toString() {
        return "btCCDIKSolver(joints=" + numJoints
            + ", iter=" + iterations
            + ", error=" + String.format("%.6f", error)
            + ", converged=" + converged + ")";
    }
}
