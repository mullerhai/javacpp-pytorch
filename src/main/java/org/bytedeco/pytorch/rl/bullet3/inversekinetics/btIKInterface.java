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
 *
 * This is a pure-Java implementation of inverse kinematics (IK) solvers,
 * inspired by Bullet3's IK capabilities. It provides multiple IK algorithms
 * including FABRIK, CCD, and Jacobian-based methods.
 */
package org.bytedeco.pytorch.rl.bullet3.inversekinetics;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btQuaternion;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

import java.io.Serializable;

/**
 * Core interface for all inverse kinematics (IK) solvers.
 *
 * <p>Inverse kinematics is the problem of computing the joint configurations
 * of an articulated body that achieve a desired end-effector pose. This
 * interface abstracts the common solving pattern across different IK algorithms.</p>
 *
 * <h2>Usage Pattern</h2>
 * <pre>{@code
 * btIKInterface solver = new btFABRIKSolver(numJoints, jointPositions, linkLengths);
 * solver.setTargetPosition(targetPos);
 * solver.setJointLimits(lowerLimits, upperLimits);
 * boolean converged = solver.solve(maxIterations, tolerance);
 * btVector3[] result = solver.getJointPositions();
 * }</pre>
 *
 * <h2>Algorithm Overview</h2>
 * <ul>
 *   <li><b>FABRIK</b>: Iteratively adjusts joint positions along the chain
 *       using forward and backward reaching passes. Handles joint limits
 *       naturally and provides smooth convergence.</li>
 *   <li><b>CCD</b>: Cyclic Coordinate Descent optimizes each joint in sequence
 *       to reduce end-effector error. Fast for chains with many joints but
 *       may produce non-natural poses.</li>
 *   <li><b>Jacobian</b>: Uses gradient-based optimization via the Jacobian
 *       matrix. Supports damped least squares (DLS) for numerical stability
 *       and handles orientation constraints.</li>
 * </ul>
 *
 * @author torchMuller Project
 * @see btFABRIKSolver
 * @see btCCDIKSolver
 * @see btJacobianIKSolver
 */
public interface btIKInterface extends Serializable {

    /**
     * Sets the target position for the end-effector.
     *
     * <p>The target position represents the desired 3D location that the
     * end-effector should reach after solving. For IK algorithms that also
     * support orientation (e.g., Jacobian IK), use {@link #setTargetOrientation}
     * in addition.</p>
     *
     * @param target the desired end-effector position in world coordinates
     */
    void setTargetPosition(btVector3 target);

    /**
     * Sets the target orientation for the end-effector (optional).
     *
     * <p>Not all IK solvers support orientation constraints. The Jacobian-based
     * solver fully supports 6-DOF targets (position + orientation), while
     * FABRIK and CCD primarily handle position targets.</p>
     *
     * @param target the desired end-effector orientation as a quaternion
     */
    void setTargetOrientation(btQuaternion target);

    /**
     * Solves the inverse kinematics problem.
     *
     * <p>After calling {@code solve()}, retrieve the computed joint positions
     * using {@link #getJointPositions()}. The solver modifies internal state
     * and may be called repeatedly with updated targets.</p>
     *
     * <p>Convergence is determined by comparing the end-effector error against
     * the configured tolerance. A solver may also converge due to reaching
     * maximum iterations.</p>
     *
     * @param maxIterations maximum number of solver iterations (higher = more
     *                      accurate but slower)
     * @param tolerance      position error threshold for convergence (in world
     *                      units, typically 1e-4 to 1e-2)
     * @return {@code true} if the solver converged within the iteration limit,
     *         {@code false} otherwise
     */
    boolean solve(int maxIterations, double tolerance);

    /**
     * Returns the computed joint positions after solving.
     *
     * <p>The returned array contains the 3D position of each joint in the chain,
     * ordered from the base (root) to the end-effector. The first position is
     * the chain root (fixed or controlled), and the last position should be
     * close to the target position after a successful solve.</p>
     *
     * @return array of joint positions; never null after a solve attempt
     */
    btVector3[] getJointPositions();

    /**
     * Returns the end-effector error after the last solve.
     *
     * <p>The error is the Euclidean distance between the final end-effector
     * position and the target position. A value below the tolerance indicates
     * successful convergence.</p>
     *
     * @return the position error in world units, or {@code Double.MAX_VALUE}
     *         if no solve has been performed
     */
    double getError();

    /**
     * Returns the number of iterations performed in the last solve.
     *
     * @return iteration count, or 0 if no solve has been performed
     */
    int getIterations();

    /**
     * Checks whether the last solve converged successfully.
     *
     * @return {@code true} if the error was below tolerance, {@code false}
     *         otherwise or if no solve was performed
     */
    boolean hasConverged();

    /**
     * Resets the solver to its initial state.
     *
     * <p>After resetting, the solver discards all iteration history and
     * restores the initial joint configuration. Call this before solving
     * with a significantly different target.</p>
     */
    void reset();

    /**
     * Returns the number of joints in the kinematic chain.
     *
     * @return joint count
     */
    int getJointCount();
}
