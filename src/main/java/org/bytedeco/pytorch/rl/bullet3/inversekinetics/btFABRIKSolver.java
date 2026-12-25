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
import java.util.ArrayList;
import java.util.List;

/**
 * Forward And Backward Reaching Inverse Kinematics (FABRIK) solver.
 *
 * <p>FABRIK is an iterative, heuristic IK algorithm that was introduced by
 * Aristidou and Lasenby in 2011. Unlike Jacobian-based methods that compute
 * gradient-based updates, FABRIK works by directly repositioning joints along
 * a kinematic chain using geometric constraints.</p>
 *
 * <h2>Algorithm Overview</h2>
 *
 * <p>FABRIK operates in two alternating phases per iteration:</p>
 *
 * <h3>Forward Reaching Phase</h3>
 * <p>Starting from the end-effector, each joint is moved to be exactly
 * {@code linkLength[i]} away from its successor:</p>
 * <pre>{@code
 * joint_i = endEffector + sum_{j=i}^{n-2} (linkLength[j] * direction_toward_base)
 * }</pre>
 * <p>The end-effector is pinned to the target position.</p>
 *
 * <h3>Backward Reaching Phase</h3>
 * <p>Starting from the base joint (which may be fixed), each joint is
 * repositioned to be exactly {@code linkLength[i]} away from its predecessor:</p>
 * <pre>{@code
 * joint_i = base + sum_{j=0}^{i-1} (linkLength[j] * direction_toward_end)
 * }</pre>
 *
 * <h2>Key Properties</h2>
 * <ul>
 *   <li><b>Natural joint limits handling</b>: Joint limits can be incorporated
 *       by constraining the distance between joints during each phase.</li>
 *   <li><b>Multiple solutions</b>: FABRIK naturally finds different solutions
 *       depending on initial configuration, which can be exploited for
 *       obstacle avoidance.</li>
 *   <li><b>Computational efficiency</b>: Each iteration is O(n), making it
 *       very fast for chains with many joints.</li>
 *   <li><b>No rotation singularities</b>: Unlike Euler angle-based IK, FABRIK
 *       doesn't suffer from gimbal lock.</li>
 * </ul>
 *
 * <h2>Mathematical Derivation</h2>
 *
 * <p>Given a chain of {@code n} joints with positions {@code P_0, P_1, ..., P_{n-1}}
 * and link lengths {@code L_0, L_1, ..., L_{n-2}}, one FABRIK iteration is:</p>
 *
 * <p><b>Step 1</b>: Move end-effector to target:
 * {@code P_{n-1} = target}</p>
 *
 * <p><b>Step 2</b>: Forward reaching (i from n-2 to 0):
 * <pre>{@code
 * r = ||P_{i+1} - P_i||
 * lambda = L_i / r
 * P_i = (1 - lambda) * P_{i+1} + lambda * P_i
 * }</pre></p>
 *
 * <p><b>Step 3</b>: Backward reaching (i from 1 to n-2):
 * <pre>{@code
 * r = ||P_i - P_{i-1}||
 * lambda = L_{i-1} / r
 * P_i = (1 - lambda) * P_{i-1} + lambda * P_i
 * }</pre></p>
 *
 * <p>If the target is outside the reachable workspace (total chain length {@code L_total}),
 * the end-effector is placed at the closest reachable point and the chain
 * stretches maximally toward the target.</p>
 *
 * <h2>Usage Example</h2>
 * <pre>{@code
 * btVector3[] joints = {
 *     new btVector3(0, 0, 0),     // base
 *     new btVector3(1, 0, 0),     // joint 1
 *     new btVector3(2, 0, 0),     // joint 2
 *     new btVector3(3, 0, 0)      // end-effector
 * };
 * double[] linkLengths = {1.0, 1.0, 1.0};
 *
 * btFABRIKSolver solver = new btFABRIKSolver(joints, linkLengths);
 * solver.setTargetPosition(new btVector3(2.5, 1.0, 0.5));
 *
 * boolean converged = solver.solve(100, 1e-4);
 * btVector3[] result = solver.getJointPositions();
 * }</pre>
 *
 * @author torchMuller Project
 * @see <a href="https://doi.org/10.1016/j.autcon.2011.03.004">
 *      Aristidou & Lasenby, "FABRIK: A fast, iterative solver for the
 *      inverse kinematics problem", Advanced Robotics, 2011</a>
 */
public final class btFABRIKSolver implements btIKInterface {
    private static final long serialVersionUID = 1L;

    // ---- Configuration ----

    /** Number of joints in the kinematic chain. */
    private final int numJoints;

    /** Link lengths between consecutive joints. */
    private final double[] linkLengths;

    /** Total chain length (sum of all link lengths). */
    private final double totalChainLength;

    /** Base (root) joint position. */
    private final btVector3 basePosition;

    /** Whether the base joint is fixed or can move. */
    private boolean baseFixed;

    // ---- Runtime state ----

    /** Current joint positions during solving. */
    private btVector3[] jointPositions;

    /** Target end-effector position. */
    private btVector3 targetPosition;

    /** Target end-effector orientation (not used in basic FABRIK). */
    private btQuaternion targetOrientation;

    /** Offset from last joint to end-effector. */
    private btVector3 endEffectorOffset;

    // ---- Solver statistics ----

    /** Current iteration count. */
    private int iterations;

    /** Whether the last solve converged. */
    private boolean converged;

    /** Position error after the last solve. */
    private double error;

    /** Joint angle limits (optional). */
    private final List<JointLimit> jointLimits;

    // ---- Intermediate buffers ----

    private final btVector3 tempVec;

    /**
     * Represents a joint angle limit for a revolute joint.
     */
    public static class JointLimit implements Serializable {
        private static final long serialVersionUID = 1L;

        public final int jointIndex;
        public final double lowerLimit;  // radians
        public final double upperLimit;  // radians
        public final btVector3 axis;     // rotation axis

        public JointLimit(int jointIndex, double lowerLimit,
                          double upperLimit, btVector3 axis) {
            this.jointIndex = jointIndex;
            this.lowerLimit = lowerLimit;
            this.upperLimit = upperLimit;
            this.axis = new btVector3(axis);
        }
    }

    /**
     * Creates a FABRIK solver for a kinematic chain.
     *
     * <p>The initial joint positions are used to determine link lengths
     * (distances between consecutive joints). The solver modifies these
     * positions during solving.</p>
     *
     * @param initialJoints  initial joint positions (from base to end-effector)
     * @param linkLengths    distances between consecutive joints; length must be
     *                       {@code initialJoints.length - 1}
     */
    public btFABRIKSolver(btVector3[] initialJoints, double[] linkLengths) {
        if (initialJoints.length < 2) {
            throw new IllegalArgumentException("FABRIK requires at least 2 joints");
        }
        if (linkLengths.length != initialJoints.length - 1) {
            throw new IllegalArgumentException(
                "linkLengths must have length numJoints-1 = " + (initialJoints.length - 1)
                + ", got " + linkLengths.length);
        }

        this.numJoints = initialJoints.length;
        this.linkLengths = linkLengths.clone();

        // Compute total chain length
        double total = 0.0;
        for (double len : linkLengths) total += len;
        this.totalChainLength = total;

        // Store initial state
        this.basePosition = new btVector3(initialJoints[0]);
        this.jointPositions = new btVector3[numJoints];
        for (int i = 0; i < numJoints; i++) {
            this.jointPositions[i] = new btVector3(initialJoints[i]);
        }

        this.targetPosition = new btVector3();
        this.endEffectorOffset = new btVector3();
        this.baseFixed = true;
        this.iterations = 0;
        this.converged = false;
        this.error = Double.MAX_VALUE;
        this.jointLimits = new ArrayList<>();
        this.tempVec = new btVector3();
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
     * Solves the IK problem using the FABRIK algorithm.
     *
     * <p>The algorithm iterates until either:</p>
     * <ul>
     *   <li>The end-effector position error is below {@code tolerance}, or</li>
     *   <li>{@code maxIterations} iterations have been performed.</li>
     * </ul>
     *
     * @param maxIterations maximum number of FABRIK iterations
     * @param tolerance     convergence tolerance (position error threshold)
     * @return true if the error fell below tolerance
     */
    @Override
    public boolean solve(int maxIterations, double tolerance) {
        // Compute end-effector position (including offset)
        btVector3 eePos = getEndEffectorPosition();

        // Check reachability
        double distToTarget = basePosition.distance(targetPosition);
        boolean reachable = distToTarget <= totalChainLength;

        iterations = 0;
        converged = false;

        for (iterations = 0; iterations < maxIterations; iterations++) {
            // Check convergence
            error = eePos.distance(targetPosition);
            if (error <= tolerance) {
                converged = true;
                return true;
            }

            // One FABRIK iteration
            if (!reachable) {
                // Target unreachable: stretch toward target
                solveUnreachable(targetPosition);
            } else {
                // Normal FABRIK iteration
                solveIteration();
            }

            // Apply joint limits (optional post-processing)
            applyJointLimits();

            // Update end-effector position
            eePos = getEndEffectorPosition();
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
    // FABRIK core algorithm
    // ===================================================================

    /**
     * Performs one FABRIK iteration for a reachable target.
     *
     * <p>Algorithm steps:</p>
     * <ol>
     *   <li><b>Forward Reaching</b>: Move each joint toward the end-effector
     *       to maintain link lengths.</li>
     *   <li><b>Backward Reaching</b>: Move each joint back toward the base
     *       to maintain link lengths.</li>
     *   <li><b>Base constraint</b>: If the base is fixed, restore its position.</li>
     * </ol>
     *
     * <p>Mathematically, each joint repositioning uses linear interpolation
     * along the direction between joints:</p>
     * <pre>{@code
     * P_new = P_child + (L / ||P_new - P_child||) * (P_old - P_child)
     * }</pre>
     * <p>which simplifies to:</p>
     * <pre>{@code
     * P_new = (1 - lambda) * P_child + lambda * P_old
     * where lambda = L / ||P_old - P_child||
     * }</pre>
     */
    private void solveIteration() {
        // --- Forward Reaching Phase ---
        // Move end-effector to target first
        btVector3 eeWorld = btVector3.add(jointPositions[numJoints - 1], endEffectorOffset);
        btVector3 dir = btVector3.sub(eeWorld, targetPosition);
        double dist = dir.length();
        if (dist > btScalar.SIMD_EPSILON) {
            dir.mul(1.0 / dist);
            btVector3 newEe = btVector3.sub(targetPosition, btVector3.mul(dir, linkLengths[numJoints - 2]));
            jointPositions[numJoints - 1].setValue(newEe);
        }

        // Propagate backward through the chain
        for (int i = numJoints - 2; i >= 0; i--) {
            repositionJointForward(i, i + 1);
        }

        // --- Backward Reaching Phase ---
        // Restore base position if fixed
        if (baseFixed) {
            jointPositions[0].setValue(basePosition);
        }

        // Propagate forward through the chain
        for (int i = 1; i < numJoints; i++) {
            repositionJointBackward(i, i - 1);
        }

        // Ensure end-effector is at target (numerical correction)
        jointPositions[numJoints - 1].setValue(targetPosition);
    }

    /**
     * Repositions joint {@code i} during forward reaching, maintaining
     * the link length between joints {@code i} and {@code child}.
     *
     * @param i        index of joint to reposition
     * @param childIdx index of the child joint (closer to end-effector)
     */
    private void repositionJointForward(int i, int childIdx) {
        btVector3 childPos = jointPositions[childIdx];
        btVector3 currentPos = jointPositions[i];
        double linkLen = linkLengths[i];

        // Direction from child back toward current joint
        btVector3 dir = btVector3.sub(currentPos, childPos);
        double dist = dir.length();

        if (dist < btScalar.SIMD_EPSILON) {
            // Degenerate case: joints coincide
            return;
        }

        double scale = linkLen / dist;
        // Interpolate: newPos = childPos + scale * (currentPos - childPos)
        jointPositions[i].setValue(
            childPos.x() + scale * dir.x(),
            childPos.y() + scale * dir.y(),
            childPos.z() + scale * dir.z()
        );
    }

    /**
     * Repositions joint {@code i} during backward reaching, maintaining
     * the link length between joints {@code i} and {@code parent}.
     *
     * @param i         index of joint to reposition
     * @param parentIdx index of the parent joint (closer to base)
     */
    private void repositionJointBackward(int i, int parentIdx) {
        btVector3 parentPos = jointPositions[parentIdx];
        btVector3 currentPos = jointPositions[i];
        double linkLen = linkLengths[i - 1];

        // Direction from parent toward current joint
        btVector3 dir = btVector3.sub(currentPos, parentPos);
        double dist = dir.length();

        if (dist < btScalar.SIMD_EPSILON) {
            return;
        }

        double scale = linkLen / dist;
        jointPositions[i].setValue(
            parentPos.x() + scale * dir.x(),
            parentPos.y() + scale * dir.y(),
            parentPos.z() + scale * dir.z()
        );
    }

    /**
     * Handles the case when the target is outside the reachable workspace.
     *
     * <p>For an unreachable target, the chain stretches maximally toward the
     * target while maintaining link lengths and base position:</p>
     * <pre>{@code
     * direction = normalize(target - base)
     * for i in 1..n-1:
     *     joint_i = base + sum_{j=0}^{i-1} L_j * direction
     * }</pre>
     *
     * @param target the unreachable target position
     */
    private void solveUnreachable(btVector3 target) {
        // Direction from base to target
        btVector3 dir = btVector3.sub(target, basePosition);
        double dist = dir.length();

        if (dist < btScalar.SIMD_EPSILON) {
            // Target coincides with base
            for (int i = 0; i < numJoints; i++) {
                jointPositions[i].setValue(basePosition);
            }
            jointPositions[numJoints - 1].setValue(target);
            return;
        }

        dir.normalize();

        // Place each joint along the line from base to target
        jointPositions[0].setValue(basePosition);
        for (int i = 1; i < numJoints; i++) {
            double accumulated = 0.0;
            for (int j = 0; j < i; j++) {
                accumulated += linkLengths[j];
            }
            jointPositions[i].setValue(
                basePosition.x() + dir.x() * accumulated,
                basePosition.y() + dir.y() * accumulated,
                basePosition.z() + dir.z() * accumulated
            );
        }
    }

    // ===================================================================
    // Joint limit handling
    // ===================================================================

    /**
     * Adds a joint angle limit constraint.
     *
     * <p>The limit constrains the angle of joint {@code index} around
     * the specified axis to be within {@code [lower, upper]}.</p>
     *
     * @param index      joint index
     * @param lowerLimit minimum angle in radians
     * @param upperLimit maximum angle in radians
     * @param axis       rotation axis in world coordinates
     */
    public void addJointLimit(int index, double lowerLimit,
                               double upperLimit, btVector3 axis) {
        if (index < 0 || index >= numJoints) {
            throw new IllegalArgumentException("Invalid joint index: " + index);
        }
        jointLimits.add(new JointLimit(index, lowerLimit, upperLimit, axis));
    }

    /**
     * Applies all registered joint limits as post-processing.
     *
     * <p>This is a simplified limit enforcement that adjusts joint positions
     * after the main FABRIK iteration. For more precise limits, consider
     * using {@link btIKConstraint} with the solver info.</p>
     */
    private void applyJointLimits() {
        for (JointLimit limit : jointLimits) {
            int idx = limit.jointIndex;
            if (idx <= 0 || idx >= numJoints - 1) continue; // Can't constrain base or end-effector this way

            // Compute angle around the limit axis using the two adjacent links
            btVector3 parentToJoint = btVector3.sub(jointPositions[idx], jointPositions[idx - 1]);
            btVector3 jointToChild = btVector3.sub(jointPositions[idx + 1], jointPositions[idx]);

            // Project onto plane perpendicular to axis
            btVector3 axis = new btVector3(limit.axis).normalize();
            parentToJoint = projectOntoPlane(parentToJoint, axis);
            jointToChild = projectOntoPlane(jointToChild, axis);

            // Compute angle between the two link directions
            double angle = computeAngle(parentToJoint, jointToChild, axis);

            // Clamp angle to limits
            double clampedAngle = btIKUtil.clamp(angle, limit.lowerLimit, limit.upperLimit);

            if (Math.abs(clampedAngle - angle) > 1e-6) {
                // Rotate the child sub-chain to satisfy the limit
                double deltaAngle = clampedAngle - angle;
                rotateSubChain(idx + 1, jointPositions[idx], axis, deltaAngle);
            }
        }
    }

    /**
     * Projects a vector onto a plane perpendicular to the given axis.
     */
    private btVector3 projectOntoPlane(btVector3 v, btVector3 normal) {
        double dot = v.dot(normal);
        return new btVector3(
            v.x() - dot * normal.x(),
            v.y() - dot * normal.y(),
            v.z() - dot * normal.z()
        );
    }

    /**
     * Computes the signed angle between two vectors around an axis.
     */
    private double computeAngle(btVector3 v1, btVector3 v2, btVector3 axis) {
        v1 = new btVector3(v1).normalize();
        v2 = new btVector3(v2).normalize();

        double crossX = v1.y() * v2.z() - v1.z() * v2.y();
        double crossY = v1.z() * v2.x() - v1.x() * v2.z();
        double crossZ = v1.x() * v2.y() - v1.y() * v2.x();
        double crossDot = crossX * axis.x() + crossY * axis.y() + crossZ * axis.z();
        double dot = v1.dot(v2);

        return Math.atan2(crossDot, dot);
    }

    /**
     * Rotates a sub-chain of joints around a given axis by a specified angle.
     *
     * @param startIndex first joint in the sub-chain to rotate
     * @param pivot      the pivot point (joint position)
     * @param axis       rotation axis
     * @param angle      rotation angle in radians
     */
    private void rotateSubChain(int startIndex, btVector3 pivot,
                                 btVector3 axis, double angle) {
        double c = Math.cos(angle);
        double s = Math.sin(angle);
        double t = 1.0 - c;
        double ax = axis.x(), ay = axis.y(), az = axis.z();

        for (int i = startIndex; i < numJoints; i++) {
            btVector3 p = jointPositions[i];
            double px = p.x() - pivot.x();
            double py = p.y() - pivot.y();
            double pz = p.z() - pivot.z();

            // Rodrigues' rotation formula
            double rx = (t * ax * ax + c) * px
                     + (t * ax * ay - s * az) * py
                     + (t * ax * az + s * ay) * pz;
            double ry = (t * ax * ay + s * az) * px
                     + (t * ay * ay + c) * py
                     + (t * ay * az - s * ax) * pz;
            double rz = (t * ax * az - s * ay) * px
                     + (t * ay * az + s * ax) * py
                     + (t * az * az + c) * pz;

            p.setValue(rx + pivot.x(), ry + pivot.y(), rz + pivot.z());
        }
    }

    // ===================================================================
    // Configuration methods
    // ===================================================================

    /**
     * Sets whether the base joint is fixed.
     *
     * <p>When {@code fixed = true} (default), the base joint position is
     * preserved during solving. When {@code false}, the entire chain may
     * translate to reach the target.</p>
     *
     * @param fixed true to fix the base, false to allow movement
     */
    public void setBaseFixed(boolean fixed) {
        this.baseFixed = fixed;
    }

    /**
     * Sets the end-effector offset from the last joint.
     *
     * @param offset local offset vector
     */
    public void setEndEffectorOffset(btVector3 offset) {
        this.endEffectorOffset.setValue(offset);
    }

    /**
     * Returns the current end-effector position.
     */
    public btVector3 getEndEffectorPosition() {
        btVector3 lastJoint = jointPositions[numJoints - 1];
        return btVector3.add(lastJoint, endEffectorOffset);
    }

    /**
     * Returns the base position.
     */
    public btVector3 getBasePosition() {
        return new btVector3(basePosition);
    }

    /**
     * Returns the total chain length.
     */
    public double getTotalChainLength() {
        return totalChainLength;
    }

    /**
     * Checks if the current target is reachable.
     */
    public boolean isTargetReachable() {
        return basePosition.distance(targetPosition) <= totalChainLength;
    }

    // ===================================================================
    // String representation
    // ===================================================================

    @Override
    public String toString() {
        return "btFABRIKSolver(joints=" + numJoints
            + ", chainLength=" + String.format("%.4f", totalChainLength)
            + ", iter=" + iterations
            + ", error=" + String.format("%.6f", error)
            + ", converged=" + converged + ")";
    }
}
