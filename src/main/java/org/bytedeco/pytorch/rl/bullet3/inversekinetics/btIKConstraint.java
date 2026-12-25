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

/**
 * Represents a constraint on the inverse kinematics solution.
 *
 * <p>IK constraints restrict the solution space to physically meaningful or
 * task-appropriate configurations. Common constraints include joint angle
 * limits, orientation constraints, and collision avoidance.</p>
 *
 * <h2>Constraint Types</h2>
 *
 * <h3>Joint Limits</h3>
 * <p>Restrict each joint's movement within a specified angular range. For a
 * revolute joint with axis {@code [0,1,0]}, the limit is:</p>
 * <pre>{@code
 * lower <= theta <= upper
 * }</pre>
 *
 * <h3>Position Constraints</h3>
 * <p>Confine the end-effector or intermediate joint to a region of space.
 * Useful for obstacle avoidance and workspace boundaries.</p>
 *
 * <h3>Orientation Constraints</h3>
 * <p>Specify acceptable orientations for the end-effector. Represented as
 * acceptable cone (damping cone) or set of acceptable quaternions.</p>
 *
 * <h3>Distance Constraints</h3>
 * <p>Maintain a fixed or bounded distance between two points on the chain.</p>
 *
 * @author torchMuller Project
 */
public interface btIKConstraint extends Serializable {

    /**
     * Enumeration of constraint types.
     */
    enum ConstraintType {
        /** Joint angle limits (revolute or prismatic). */
        JOINT_LIMITS,
        /** End-effector position constraint. */
        POSITION,
        /** End-effector orientation constraint. */
        ORIENTATION,
        /** Minimum or maximum distance between points. */
        DISTANCE,
        /** Full transform constraint (6-DOF). */
        TRANSFORM,
        /** Constraint to keep a joint on a plane. */
        PLANE,
        /** Constraint to align a joint axis with a direction. */
        AXIS_ALIGNMENT,
        /** User-defined custom constraint. */
        CUSTOM
    }

    /**
     * Returns the type of this constraint.
     *
     * @return the constraint type
     */
    ConstraintType getType();

    /**
     * Applies this constraint to the joint at the given index.
     *
     * <p>The solver calls this method to modify joint positions or orientations
     * to satisfy the constraint. The implementation should clamp values,
     * project onto valid regions, or adjust the transform as needed.</p>
     *
     * @param jointIndex    index of the joint in the kinematic chain
     * @param jointTransform current transform of the joint (may be modified in-place)
     * @param info          current solver information state
     * @return {@code true} if the constraint was applied and satisfied, {@code false}
     *         if the constraint is violated even after adjustment
     */
    boolean apply(int jointIndex, btTransform jointTransform, btIKSolverInfo info);

    /**
     * Calculates the error metric for this constraint.
     *
     * <p>Returns a non-negative value representing how much the current
     * configuration violates the constraint. Zero indicates the constraint
     * is satisfied.</p>
     *
     * <h3>Error Formulas by Type</h3>
     * <ul>
     *   <li><b>JOINT_LIMITS</b>: {@code max(lower - theta, theta - upper, 0)}</li>
     *   <li><b>POSITION</b>: Distance from point to constraint region</li>
     *   <li><b>ORIENTATION</b>: Angular difference from acceptable set</li>
     *   <li><b>DISTANCE</b>: {@code |currentDist - desiredDist|}</li>
     * </ul>
     *
     * @param jointIndex    index of the joint in the kinematic chain
     * @param jointTransform current joint transform
     * @return constraint error; zero means satisfied
     */
    double getError(int jointIndex, btTransform jointTransform);

    /**
     * Returns the weight of this constraint in the optimization.
     *
     * <p>Higher weights make the constraint harder to violate. The solver
     * typically normalizes weights across all active constraints.</p>
     *
     * @return constraint weight in [0.0, infinity); default implementations
     *         return 1.0
     */
    default double getWeight() {
        return 1.0;
    }

    /**
     * Returns the joint index this constraint applies to.
     *
     * @return joint index in the kinematic chain
     */
    int getJointIndex();

    /**
     * Checks if this constraint is active (enabled).
     *
     * @return {@code true} if the constraint should be applied, {@code false}
     *         to temporarily disable it
     */
    default boolean isActive() {
        return true;
    }

    // ---- Concrete constraint implementations ----

    /**
     * Joint angle limits constraint for revolute joints.
     *
     * <p>Constrains a joint's rotation angle {@code theta} to lie within
     * {@code [lower, upper]}. For revolute joints, angles are in radians.</p>
     *
     * <p>Example usage:
     * <pre>{@code
     * btJointLimitsConstraint limit = new btJointLimitsConstraint(
     *     jointIndex,           // joint at index 2
     *     -Math.PI / 4,         // lower limit: -45 degrees
     *     Math.PI / 4,          // upper limit: +45 degrees
     *     new btVector3(0,1,0)  // rotation axis
     * );
     * }</pre>
     */
    class btJointLimitsConstraint implements btIKConstraint {
        private static final long serialVersionUID = 1L;

        private final int jointIndex;
        private final double lowerLimit;
        private final double upperLimit;
        private final btVector3 axis;
        private double weight;

        /**
         * Creates a joint limits constraint.
         *
         * @param jointIndex  the joint to constrain
         * @param lowerLimit  minimum angle in radians
         * @param upperLimit  maximum angle in radians
         * @param axis        the rotation axis (used to extract the current angle)
         */
        public btJointLimitsConstraint(int jointIndex, double lowerLimit,
                                       double upperLimit, btVector3 axis) {
            this.jointIndex = jointIndex;
            this.lowerLimit = lowerLimit;
            this.upperLimit = upperLimit;
            this.axis = new btVector3(axis);
            this.weight = 1.0;
        }

        @Override
        public ConstraintType getType() {
            return ConstraintType.JOINT_LIMITS;
        }

        @Override
        public int getJointIndex() {
            return jointIndex;
        }

        @Override
        public double getWeight() {
            return weight;
        }

        public void setWeight(double weight) {
            this.weight = weight;
        }

        @Override
        public boolean apply(int jointIdx, btTransform jointTransform, btIKSolverInfo info) {
            if (jointIdx != jointIndex) return true;

            btQuaternion q = jointTransform.getRotation();
            double angle = btIKUtil.getAngleAroundAxis(q, axis);

            // Clamp to limits
            angle = btIKUtil.clamp(angle, lowerLimit, upperLimit);

            // Rebuild rotation
            btQuaternion correction = new btQuaternion(axis, angle);
            jointTransform.setRotation(correction);

            return angle >= lowerLimit - 1e-6 && angle <= upperLimit + 1e-6;
        }

        @Override
        public double getError(int jointIdx, btTransform jointTransform) {
            if (jointIdx != jointIndex) return 0.0;
            btQuaternion q = jointTransform.getRotation();
            double angle = btIKUtil.getAngleAroundAxis(q, axis);
            if (angle < lowerLimit) return lowerLimit - angle;
            if (angle > upperLimit) return angle - upperLimit;
            return 0.0;
        }

        public double getLowerLimit() { return lowerLimit; }
        public double getUpperLimit() { return upperLimit; }
    }

    /**
     * Position constraint: restricts a point to a region of space.
     *
     * <p>Supports three variants:</p>
     * <ul>
     *   <li><b>Bounded</b>: The point must lie within a sphere of radius
     *       {@code maxDistance} around {@code center}.</li>
     *   <li><b>Plane</b>: The point must lie on one side of a plane defined
     *       by {@code planeNormal} and {@code planeOffset}.</li>
     *   <li><b>Exact</b>: The point must coincide with a target position
     *       (used as a soft constraint).</li>
     * </ul>
     */
    class btPositionConstraint implements btIKConstraint {
        private static final long serialVersionUID = 1L;

        private final int jointIndex;
        private final btVector3 center;
        private final btVector3 normal;      // for plane constraint
        private final double maxDistance;
        private final double planeOffset;
        private final boolean isPlane;
        private double weight;

        /** Creates a spherical bound constraint. */
        public btPositionConstraint(int jointIndex, btVector3 center, double maxDistance) {
            this.jointIndex = jointIndex;
            this.center = new btVector3(center);
            this.normal = btVector3.ZERO;
            this.maxDistance = maxDistance;
            this.planeOffset = 0.0;
            this.isPlane = false;
            this.weight = 1.0;
        }

        @Override
        public ConstraintType getType() {
            return isPlane ? ConstraintType.PLANE : ConstraintType.POSITION;
        }

        @Override
        public int getJointIndex() {
            return jointIndex;
        }

        @Override
        public double getWeight() {
            return weight;
        }

        public void setWeight(double w) { this.weight = w; }

        @Override
        public boolean apply(int jointIdx, btTransform jointTransform, btIKSolverInfo info) {
            if (jointIdx != jointIndex) return true;
            btVector3 pos = jointTransform.getOrigin();
            if (!isPlane) {
                double dist = pos.distance(center);
                if (dist > maxDistance) {
                    // Project back onto sphere
                    btVector3 dir = btVector3.sub(pos, center).normalize();
                    jointTransform.setOrigin(btVector3.add(center, btVector3.mul(dir, maxDistance)));
                }
            } else {
                double d = pos.dot(normal) - planeOffset;
                if (d > 0) {
                    jointTransform.setOrigin(btVector3.sub(pos, btVector3.mul(normal, d)));
                }
            }
            return true;
        }

        @Override
        public double getError(int jointIdx, btTransform jointTransform) {
            if (jointIdx != jointIndex) return 0.0;
            btVector3 pos = jointTransform.getOrigin();
            if (!isPlane) {
                return Math.max(0.0, pos.distance(center) - maxDistance);
            } else {
                return Math.max(0.0, pos.dot(normal) - planeOffset);
            }
        }
    }

    /**
     * Orientation constraint: restricts end-effector rotation.
     *
     * <p>Uses a cone constraint (also called "damping cone") where the
     * acceptable orientations are those within {@code maxAngle} radians
     * of the desired orientation around the specified {@code axis}.</p>
     *
     * <p>The error is computed as:
     * {@code max(0, angleDiff - maxAngle)} where {@code angleDiff} is
     * the angular deviation from the desired orientation.</p>
     */
    class btOrientationConstraint implements btIKConstraint {
        private static final long serialVersionUID = 1L;

        private final int jointIndex;
        private final btQuaternion desiredOrientation;
        private final btVector3 axis;
        private final double maxAngle;
        private double weight;

        public btOrientationConstraint(int jointIndex, btQuaternion desired,
                                       btVector3 axis, double maxAngle) {
            this.jointIndex = jointIndex;
            this.desiredOrientation = new btQuaternion(desired);
            this.axis = new btVector3(axis).normalize();
            this.maxAngle = maxAngle;
            this.weight = 1.0;
        }

        @Override
        public ConstraintType getType() {
            return ConstraintType.ORIENTATION;
        }

        @Override
        public int getJointIndex() {
            return jointIndex;
        }

        @Override
        public double getWeight() {
            return weight;
        }

        @Override
        public boolean apply(int jointIdx, btTransform jointTransform, btIKSolverInfo info) {
            if (jointIdx != jointIndex) return true;
            btQuaternion current = jointTransform.getRotation();
            // Project onto cone: adjust if angle deviation exceeds maxAngle
            double angle = btIKUtil.getAngleAroundAxis(
                btIKUtil.quaternionProduct(current, btIKUtil.quaternionInverse(desiredOrientation)),
                axis
            );
            if (Math.abs(angle) > maxAngle) {
                btQuaternion correction = new btQuaternion(axis, Math.signum(angle) * maxAngle);
                btQuaternion adjusted = btIKUtil.quaternionProduct(correction, desiredOrientation);
                jointTransform.setRotation(adjusted);
            }
            return true;
        }

        @Override
        public double getError(int jointIdx, btTransform jointTransform) {
            if (jointIdx != jointIndex) return 0.0;
            btQuaternion diff = btIKUtil.quaternionProduct(
                jointTransform.getRotation(),
                btIKUtil.quaternionInverse(desiredOrientation)
            );
            double angle = btIKUtil.getAngleAroundAxis(diff, axis);
            return Math.max(0.0, Math.abs(angle) - maxAngle);
        }

        public void setWeight(double w) { this.weight = w; }
    }
}
