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
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

/**
 * Information and state container for the IK solving process.
 *
 * <p>{@code btIKSolverInfo} maintains the complete state of an IK problem:
 * joint transforms, chain topology, targets, constraints, and iteration
 * metadata. It is passed through the solver pipeline and updated at each
 * iteration.</p>
 *
 * <h2>State Contents</h2>
 * <ul>
 *   <li><b>Joint transforms</b>: The current pose of each joint in the chain.</li>
 *   <li><b>Link lengths</b>: Distance between consecutive joints.</li>
 *   <li><b>Target</b>: Desired end-effector position and orientation.</li>
 *   <li><b>Error</b>: Current position and orientation errors.</li>
 *   <li><b>Iteration data</b>: Iteration count, convergence history.</li>
 *   <li><b>Constraints</b>: Active constraints being enforced.</li>
 * </ul>
 *
 * <h2>Usage</h2>
 * <pre>{@code
 * btIKSolverInfo info = new btIKSolverInfo(numJoints);
 * info.setJointPositions(initialPositions);
 * info.setLinkLengths(linkLengths);
 * info.setTargetPosition(target);
 * info.setTargetOrientation(targetOrientation);
 *
 * // During solving
 * while (!info.hasConverged(tolerance) && info.getIterations() < maxIter) {
 *     info.incrementIterations();
 *     solver.step(info);
 * }
 * }</pre>
 *
 * @author torchMuller Project
 */
public final class btIKSolverInfo implements Serializable {
    private static final long serialVersionUID = 1L;

    // ---- Chain topology ----

    /** Number of joints in the kinematic chain. */
    private final int jointCount;

    /** Current positions of each joint. */
    private final btVector3[] jointPositions;

    /** Transforms for each joint (position + orientation). */
    private final btTransform[] jointTransforms;

    /** Length of each link (distance between joint i and i+1). */
    private final double[] linkLengths;

    /** Cumulative chain length from root to end-effector. */
    private double totalChainLength;

    // ---- Target ----

    /** Target end-effector position. */
    private final btVector3 targetPosition;

    /** Target end-effector orientation (null if only position is targeted). */
    private btQuaternion targetOrientation;

    // ---- Current end-effector state ----

    /** Current end-effector position (last joint). */
    private final btVector3 currentEndEffectorPosition;

    /** Current end-effector orientation (last joint). */
    private btQuaternion currentEndEffectorOrientation;

    // ---- Error metrics ----

    /** Position error: Euclidean distance between current and target end-effector. */
    private double positionError;

    /** Orientation error: angular difference in radians. */
    private double orientationError;

    /** Combined error metric. */
    private double totalError;

    // ---- Iteration state ----

    /** Current iteration number. */
    private int iterations;

    /** Iteration at which convergence was achieved (-1 if not converged). */
    private int convergedAtIteration;

    // ---- Constraints ----

    /** Active constraints. */
    private final List<btIKConstraint> constraints;

    // ---- Solver parameters ----

    /** Position tolerance for convergence. */
    private double positionTolerance;

    /** Orientation tolerance (radians) for convergence. */
    private double orientationTolerance;

    /** Maximum step size for Jacobian-based methods. */
    private double maxStepSize;

    /** Damping factor for DLS (damped least squares) Jacobian IK. */
    private double dampingFactor;

    /** Whether the base joint (root) is fixed. */
    private boolean baseFixed;

    /** Local position offset from joint to end-effector. */
    private final btVector3 endEffectorOffset;

    /**
     * Creates a new solver info for a chain with the given number of joints.
     *
     * @param jointCount number of joints in the chain
     */
    public btIKSolverInfo(int jointCount) {
        if (jointCount < 2) {
            throw new IllegalArgumentException("Kinematic chain requires at least 2 joints, got: " + jointCount);
        }
        this.jointCount = jointCount;

        // Initialize arrays
        this.jointPositions = new btVector3[jointCount];
        this.jointTransforms = new btTransform[jointCount];
        this.linkLengths = new double[jointCount - 1];

        for (int i = 0; i < jointCount; i++) {
            this.jointPositions[i] = new btVector3();
            this.jointTransforms[i] = new btTransform();
        }

        this.targetPosition = new btVector3();
        this.currentEndEffectorPosition = new btVector3();
        this.endEffectorOffset = new btVector3();
        this.constraints = new ArrayList<>();
        this.iterations = 0;
        this.convergedAtIteration = -1;
        this.positionTolerance = 1e-4;
        this.orientationTolerance = 1e-3;
        this.maxStepSize = 0.5;
        this.dampingFactor = 0.01;
        this.baseFixed = true;
        this.positionError = Double.MAX_VALUE;
        this.orientationError = Double.MAX_VALUE;
        this.totalError = Double.MAX_VALUE;
    }

    /**
     * Creates a solver info with initial joint positions.
     *
     * @param jointPositions array of initial joint positions (length must match jointCount)
     */
    public btIKSolverInfo(btVector3[] jointPositions) {
        this(jointPositions.length);
        setJointPositions(jointPositions);
    }

    // ---- Chain configuration ----

    /**
     * Sets the joint positions.
     *
     * @param positions array of joint positions; must have exactly {@link #getJointCount()} elements
     * @return this for chaining
     */
    public btIKSolverInfo setJointPositions(btVector3[] positions) {
        if (positions.length != jointCount) {
            throw new IllegalArgumentException("Expected " + jointCount + " positions, got " + positions.length);
        }
        for (int i = 0; i < jointCount; i++) {
            this.jointPositions[i].setValue(positions[i]);
            this.jointTransforms[i].setOrigin(positions[i]);
        }
        updateEndEffector();
        computeLinkLengths();
        return this;
    }

    /**
     * Sets the link lengths between consecutive joints.
     *
     * @param lengths array of link lengths; must have exactly {@code jointCount - 1} elements
     * @return this for chaining
     */
    public btIKSolverInfo setLinkLengths(double[] lengths) {
        if (lengths.length != jointCount - 1) {
            throw new IllegalArgumentException("Expected " + (jointCount - 1) + " lengths, got " + lengths.length);
        }
        System.arraycopy(lengths, 0, this.linkLengths, 0, lengths.length);
        computeTotalChainLength();
        return this;
    }

    /**
     * Sets the joint transforms directly (position + orientation).
     *
     * @param transforms array of transforms; must have exactly {@link #getJointCount()} elements
     * @return this for chaining
     */
    public btIKSolverInfo setJointTransforms(btTransform[] transforms) {
        if (transforms.length != jointCount) {
            throw new IllegalArgumentException("Expected " + jointCount + " transforms, got " + transforms.length);
        }
        for (int i = 0; i < jointCount; i++) {
            this.jointTransforms[i].setValue(transforms[i]);
            this.jointPositions[i].setValue(transforms[i].getOrigin());
        }
        updateEndEffector();
        computeLinkLengths();
        return this;
    }

    // ---- Target configuration ----

    /**
     * Sets the target end-effector position.
     *
     * @param target desired position in world coordinates
     * @return this for chaining
     */
    public btIKSolverInfo setTargetPosition(btVector3 target) {
        this.targetPosition.setValue(target);
        updateError();
        return this;
    }

    /**
     * Sets the target end-effector orientation.
     *
     * @param target desired orientation
     * @return this for chaining
     */
    public btIKSolverInfo setTargetOrientation(btQuaternion target) {
        this.targetOrientation = new btQuaternion(target);
        updateError();
        return this;
    }

    /**
     * Sets the offset from the last joint to the end-effector.
     *
     * <p>For a robot arm, the end-effector (e.g., gripper tip) may not coincide
     * with the last joint. This offset allows accurate IK targeting.</p>
     *
     * @param offset local offset from last joint to end-effector point
     * @return this for chaining
     */
    public btIKSolverInfo setEndEffectorOffset(btVector3 offset) {
        this.endEffectorOffset.setValue(offset);
        return this;
    }

    // ---- Error update ----

    /**
     * Recomputes the end-effector position from the last joint transform.
     */
    public void updateEndEffector() {
        if (jointCount > 0) {
            btTransform last = jointTransforms[jointCount - 1];
            currentEndEffectorPosition.setValue(last.getOrigin()).add(endEffectorOffset);
            currentEndEffectorOrientation = last.getRotation();
            updateError();
        }
    }

    /**
     * Recomputes position and orientation errors.
     */
    public void updateError() {
        // Position error
        this.positionError = currentEndEffectorPosition.distance(targetPosition);

        // Orientation error
        if (targetOrientation != null && currentEndEffectorOrientation != null) {
            // Angular difference between quaternions
            double d = Math.abs(currentEndEffectorOrientation.dot(targetOrientation));
            this.orientationError = 2.0 * Math.acos(Math.min(1.0, d));
        } else {
            this.orientationError = 0.0;
        }

        this.totalError = positionError + orientationError;
    }

    // ---- Link length utilities ----

    private void computeLinkLengths() {
        for (int i = 0; i < jointCount - 1; i++) {
            this.linkLengths[i] = jointPositions[i].distance(jointPositions[i + 1]);
        }
        computeTotalChainLength();
    }

    private void computeTotalChainLength() {
        this.totalChainLength = 0.0;
        for (double len : linkLengths) {
            this.totalChainLength += len;
        }
    }

    // ---- Iteration control ----

    /** Increments the iteration counter. */
    public void incrementIterations() {
        this.iterations++;
    }

    /** Resets iteration counter and convergence state. */
    public void resetIterations() {
        this.iterations = 0;
        this.convergedAtIteration = -1;
    }

    // ---- Convergence checking ----

    /**
     * Checks if the current solution has converged.
     *
     * @param posTolerance position error threshold
     * @return true if position error is below tolerance and base is satisfied
     */
    public boolean hasConverged(double posTolerance) {
        return positionError <= posTolerance && (!baseFixed || jointPositions[0].length2() < 1e20);
    }

    /**
     * Checks if the current solution has converged (using stored tolerances).
     *
     * @return true if position and orientation errors are within tolerance
     */
    public boolean hasConverged() {
        return positionError <= positionTolerance
            && orientationError <= orientationTolerance;
    }

    /** Marks the current iteration as converged. */
    public void markConverged() {
        if (convergedAtIteration < 0) {
            this.convergedAtIteration = iterations;
        }
    }

    // ---- Constraint management ----

    /**
     * Adds a constraint to the solver.
     *
     * @param constraint the constraint to add
     * @return this for chaining
     */
    public btIKSolverInfo addConstraint(btIKConstraint constraint) {
        this.constraints.add(constraint);
        return this;
    }

    /**
     * Removes a constraint from the solver.
     *
     * @param constraint the constraint to remove
     * @return true if the constraint was found and removed
     */
    public boolean removeConstraint(btIKConstraint constraint) {
        return this.constraints.remove(constraint);
    }

    /** Removes all constraints. */
    public void clearConstraints() {
        this.constraints.clear();
    }

    /**
     * Applies all active constraints.
     *
     * @return true if all constraints are satisfied after application
     */
    public boolean applyConstraints() {
        boolean allSatisfied = true;
        for (btIKConstraint constraint : constraints) {
            if (!constraint.isActive()) continue;
            int idx = constraint.getJointIndex();
            if (idx >= 0 && idx < jointCount) {
                boolean satisfied = constraint.apply(idx, jointTransforms[idx], this);
                // Update position from transform
                jointPositions[idx].setValue(jointTransforms[idx].getOrigin());
                if (!satisfied) allSatisfied = false;
            }
        }
        return allSatisfied;
    }

    /**
     * Computes total constraint error.
     *
     * @return sum of weighted constraint errors
     */
    public double getTotalConstraintError() {
        double total = 0.0;
        for (btIKConstraint constraint : constraints) {
            if (!constraint.isActive()) continue;
            int idx = constraint.getJointIndex();
            if (idx >= 0 && idx < jointCount) {
                total += constraint.getError(idx, jointTransforms[idx]) * constraint.getWeight();
            }
        }
        return total;
    }

    // ---- Accessors ----

    public int getJointCount() { return jointCount; }

    public btVector3[] getJointPositions() {
        btVector3[] copy = new btVector3[jointCount];
        for (int i = 0; i < jointCount; i++) {
            copy[i] = new btVector3(jointPositions[i]);
        }
        return copy;
    }

    public btTransform[] getJointTransforms() {
        btTransform[] copy = new btTransform[jointCount];
        for (int i = 0; i < jointCount; i++) {
            copy[i] = new btTransform(jointTransforms[i]);
        }
        return copy;
    }

    public btVector3 getJointPosition(int index) {
        return new btVector3(jointPositions[index]);
    }

    public btTransform getJointTransform(int index) {
        return new btTransform(jointTransforms[index]);
    }

    public void setJointPosition(int index, btVector3 pos) {
        jointPositions[index].setValue(pos);
        jointTransforms[index].setOrigin(pos);
    }

    public void setJointTransform(int index, btTransform transform) {
        jointTransforms[index].setValue(transform);
        jointPositions[index].setValue(transform.getOrigin());
    }

    public double[] getLinkLengths() {
        double[] copy = new double[jointCount - 1];
        System.arraycopy(linkLengths, 0, copy, 0, jointCount - 1);
        return copy;
    }

    public double getTotalChainLength() { return totalChainLength; }

    public btVector3 getTargetPosition() { return new btVector3(targetPosition); }
    public btQuaternion getTargetOrientation() { return targetOrientation != null ? new btQuaternion(targetOrientation) : null; }

    public btVector3 getCurrentEndEffectorPosition() { return new btVector3(currentEndEffectorPosition); }
    public btQuaternion getCurrentEndEffectorOrientation() { return currentEndEffectorOrientation != null ? new btQuaternion(currentEndEffectorOrientation) : null; }

    public double getPositionError() { return positionError; }
    public double getOrientationError() { return orientationError; }
    public double getTotalError() { return totalError; }

    public int getIterations() { return iterations; }
    public int getConvergedAtIteration() { return convergedAtIteration; }

    public List<btIKConstraint> getConstraints() { return new ArrayList<>(constraints); }

    public double getPositionTolerance() { return positionTolerance; }
    public void setPositionTolerance(double t) { this.positionTolerance = t; }

    public double getOrientationTolerance() { return orientationTolerance; }
    public void setOrientationTolerance(double t) { this.orientationTolerance = t; }

    public double getMaxStepSize() { return maxStepSize; }
    public void setMaxStepSize(double s) { this.maxStepSize = s; }

    public double getDampingFactor() { return dampingFactor; }
    public void setDampingFactor(double d) { this.dampingFactor = d; }

    public boolean isBaseFixed() { return baseFixed; }
    public void setBaseFixed(boolean fixed) { this.baseFixed = fixed; }

    public btVector3 getEndEffectorOffset() { return new btVector3(endEffectorOffset); }

    @Override
    public String toString() {
        return "btIKSolverInfo(joints=" + jointCount
            + ", iter=" + iterations
            + ", posErr=" + String.format("%.6f", positionError)
            + ", orientErr=" + String.format("%.6f", orientationError)
            + ", convergedAt=" + convergedAtIteration
            + ", target=" + targetPosition + ")";
    }
}
