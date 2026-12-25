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
 * Utility functions for inverse kinematics computations.
 *
 * <p>This class provides mathematical operations needed by IK solvers:
 * Jacobian computation, quaternion operations, matrix arithmetic,
 * and convergence helpers.</p>
 *
 * <h2>Mathematical Background</h2>
 *
 * <h3>Jacobian Matrix</h3>
 * <p>The Jacobian matrix {@code J} relates joint velocities to end-effector
 * velocities in a kinematic chain:</p>
 * <pre>{@code
 * v_ee = J(q) * q_dot
 * }</pre>
 * <p>For a chain of {@code n} joints in 3D, {@code J} is a {@code 3×n} matrix
 * (for position-only IK). Each column {@code j} of the Jacobian is the
 * partial derivative of end-effector position with respect to joint {@code j}:</p>
 * <pre>{@code
 * J[:,j] = cross(axis_j, ee_pos - joint_j) / ||axis_j||
 * }</pre>
 * <p>where {@code axis_j} is the rotation axis of joint {@code j}.</p>
 *
 * <h3>Pseudo-inverse Jacobian</h3>
 * <p>The pseudo-inverse {@code J⁺ = J^T * (J * J^T)⁻¹} gives the minimum-norm
 * joint velocity solution. For numerically stable inversion when the Jacobian
 * is near-singular, we use Damped Least Squares (DLS):</p>
 * <pre>{@code
 * J_DLS = J^T * (J * J^T + λ²I)⁻¹
 * }</pre>
 * <p>where {@code λ} is the damping factor. Larger {@code λ} provides more
 * stability but slower convergence.</p>
 *
 * <h3>Forward Kinematics</h3>
 * <p>The end-effector position is computed by chaining transforms:</p>
 * <pre>{@code
 * T_ee = T_0 * T_1 * ... * T_{n-1}
 * ee_pos = T_ee * local_offset
 * }</pre>
 *
 * @author torchMuller Project
 */
public final class btIKUtil implements Serializable {
    private static final long serialVersionUID = 1L;

    private btIKUtil() {} // static-only utility class

    // ===================================================================
    // Jacobian computation
    // ===================================================================

    /**
     * Computes the Jacobian matrix for end-effector position.
     *
     * <p>For a serial chain where each joint rotates around an axis,
     * the Jacobian column for joint {@code i} is:</p>
     * <pre>{@code
     * J[:,i] = cross(rotation_axis_i, end_effector_pos - joint_pos_i)
     * }</pre>
     *
     * <p>The Jacobian has shape {@code [3][numJoints]}, where each column
     * corresponds to a joint. This is the geometric Jacobian.</p>
     *
     * @param jointPositions  positions of each joint in world coordinates
     * @param rotationAxes    rotation axis of each joint (unit vector)
     * @param endEffectorPos  current end-effector position
     * @return 3×n Jacobian matrix as a 2D array; row-major access via {@code J[row][col]}
     */
    public static double[][] computeJacobian(btVector3[] jointPositions,
                                              btVector3[] rotationAxes,
                                              btVector3 endEffectorPos) {
        int n = jointPositions.length;
        double[][] J = new double[3][n];

        for (int i = 0; i < n; i++) {
            // Compute the screw axis: cross product of rotation axis and
            // vector from joint to end-effector
            btVector3 r = btVector3.sub(endEffectorPos, jointPositions[i]);
            double[] cross = cross(rotationAxes[i], r);
            J[0][i] = cross[0];
            J[1][i] = cross[1];
            J[2][i] = cross[2];
        }
        return J;
    }

    /**
     * Computes the 6-DOF Jacobian (position + orientation).
     *
     * <p>The returned matrix has 6 rows: linear velocity (rows 0-2) and
     * angular velocity (rows 3-5) contributions.</p>
     *
     * @param jointPositions  positions of each joint
     * @param jointOrientations orientation of each joint (quaternions)
     * @param rotationAxes   rotation axis of each joint
     * @param endEffectorPos current end-effector position
     * @return 6×n Jacobian matrix
     */
    public static double[][] computeJacobian6DOF(btVector3[] jointPositions,
                                                  btQuaternion[] jointOrientations,
                                                  btVector3[] rotationAxes,
                                                  btVector3 endEffectorPos) {
        int n = jointPositions.length;
        double[][] J = new double[6][n];

        for (int i = 0; i < n; i++) {
            // Linear velocity Jacobian: cross(axis, ee_pos - joint_pos)
            btVector3 r = btVector3.sub(endEffectorPos, jointPositions[i]);
            double[] lin = cross(rotationAxes[i], r);
            J[0][i] = lin[0];
            J[1][i] = lin[1];
            J[2][i] = lin[2];

            // Angular velocity Jacobian: just the rotation axis
            J[3][i] = rotationAxes[i].x();
            J[4][i] = rotationAxes[i].y();
            J[5][i] = rotationAxes[i].z();
        }
        return J;
    }

    // ===================================================================
    // Jacobian pseudo-inverse (Moore-Penrose)
    // ===================================================================

    /**
     * Computes the Moore-Penrose pseudo-inverse of the Jacobian matrix.
     *
     * <p>Uses singular value decomposition (SVD) via eigenvalue decomposition
     * of {@code J * J^T}. For a {@code 3×n} Jacobian:</p>
     * <pre>{@code
     * J⁺ = V * Σ⁺ * U^T
     * }</pre>
     * <p>where {@code Σ⁺} contains reciprocal singular values on the diagonal.</p>
     *
     * @param J the Jacobian matrix with shape [3][n]
     * @return the pseudo-inverse matrix with shape [n][3]
     */
    public static double[][] pseudoInverse(double[][] J) {
        int m = J.length;   // rows (3 for position)
        int n = J[0].length; // cols (num joints)

        // J * J^T: 3×3 matrix
        double[][] JJt = new double[m][m];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                double sum = 0.0;
                for (int k = 0; k < n; k++) {
                    sum += J[i][k] * J[j][k];
                }
                JJt[i][j] = sum;
            }
        }

        // Compute eigenvalues/eigenvectors of JJt using Jacobi method
        double[] eigenvalues = new double[m];
        double[][] eigenvectors = new double[m][m];
        jacobiEigenvalue(JJt, eigenvalues, eigenvectors);

        // Compute pseudo-inverse: J⁺ = V * Σ⁺ * U^T
        // For each eigenvalue λ_i, singular value σ_i = sqrt(λ_i)
        // Σ⁺ has 1/σ_i on diagonal (0 if σ_i is near zero)
        double[][] Jpseudo = new double[n][m];
        double eps = 1e-10;

        for (int i = 0; i < m; i++) {
            if (Math.abs(eigenvalues[i]) > eps) {
                double sigma = Math.sqrt(Math.abs(eigenvalues[i]));
                double sigmaInv = 1.0 / sigma;
                for (int row = 0; row < n; row++) {
                    for (int col = 0; col < m; col++) {
                        // V * Σ⁺
                        Jpseudo[row][col] += eigenvectors[i][row] * sigmaInv * eigenvectors[i][col];
                    }
                }
            }
        }

        return Jpseudo;
    }

    /**
     * Computes the damped least squares (DLS) pseudo-inverse of the Jacobian.
     *
     * <p>The DLS inverse is:</p>
     * <pre>{@code
     * J_DLS = J^T * (J * J^T + λ²I)⁻¹
     * }</pre>
     * <p>This method is more numerically stable near singularities than the
     * standard pseudo-inverse. The damping factor {@code lambda} controls the
     * trade-off between accuracy and stability.</p>
     *
     * <p>Common damping values:</p>
     * <ul>
     *   <li>{@code λ = 0.01} to {@code 0.1}: Good for general robotic manipulation</li>
     *   <li>{@code λ = 0.2} to {@code 0.5}: Very constrained / near-singular poses</li>
     *   <li>{@code λ > 0.5}: Use only for severely ill-conditioned problems</li>
     * </ul>
     *
     * @param J      the Jacobian matrix [3][n]
     * @param lambda damping factor; higher values = more stability, less accuracy
     * @return the DLS pseudo-inverse [n][3]
     */
    public static double[][] dampedLeastSquaresInverse(double[][] J, double lambda) {
        int m = J.length;   // rows
        int n = J[0].length; // cols

        // Compute J * J^T + λ²I
        double[][] JJt = new double[m][m];
        double lambdaSq = lambda * lambda;

        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                double sum = 0.0;
                for (int k = 0; k < n; k++) {
                    sum += J[i][k] * J[j][k];
                }
                JJt[i][j] = sum + (i == j ? lambdaSq : 0.0);
            }
        }

        // Compute inverse of JJt using analytic formula for 3×3
        double det = JJt[0][0] * (JJt[1][1] * JJt[2][2] - JJt[1][2] * JJt[2][1])
                   - JJt[0][1] * (JJt[1][0] * JJt[2][2] - JJt[1][2] * JJt[2][0])
                   + JJt[0][2] * (JJt[1][0] * JJt[2][1] - JJt[1][1] * JJt[2][0]);

        if (Math.abs(det) < 1e-12) {
            // Matrix is singular even with damping; fall back to identity
            double[][] result = new double[n][m];
            for (int i = 0; i < Math.min(n, m); i++) result[i][i] = 1.0 / lambda;
            return result;
        }

        double invDet = 1.0 / det;
        double[][] JJtInv = new double[m][m];

        // Compute adjugate matrix for 3×3 inverse
        JJtInv[0][0] = (JJt[1][1] * JJt[2][2] - JJt[1][2] * JJt[2][1]) * invDet;
        JJtInv[0][1] = (JJt[0][2] * JJt[2][1] - JJt[0][1] * JJt[2][2]) * invDet;
        JJtInv[0][2] = (JJt[0][1] * JJt[1][2] - JJt[0][2] * JJt[1][1]) * invDet;
        JJtInv[1][0] = (JJt[1][2] * JJt[2][0] - JJt[1][0] * JJt[2][2]) * invDet;
        JJtInv[1][1] = (JJt[0][0] * JJt[2][2] - JJt[0][2] * JJt[2][0]) * invDet;
        JJtInv[1][2] = (JJt[0][2] * JJt[1][0] - JJt[0][0] * JJt[1][2]) * invDet;
        JJtInv[2][0] = (JJt[1][0] * JJt[2][1] - JJt[1][1] * JJt[2][0]) * invDet;
        JJtInv[2][1] = (JJt[0][1] * JJt[2][0] - JJt[0][0] * JJt[2][1]) * invDet;
        JJtInv[2][2] = (JJt[0][0] * JJt[1][1] - JJt[0][1] * JJt[1][0]) * invDet;

        // J_DLS = J^T * JJtInv
        double[][] Jdls = new double[n][m];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < m; j++) {
                double sum = 0.0;
                for (int k = 0; k < m; k++) {
                    sum += J[k][i] * JJtInv[k][j];
                }
                Jdls[i][j] = sum;
            }
        }

        return Jdls;
    }

    // ===================================================================
    // Jacobian matrix-vector products
    // ===================================================================

    /**
     * Computes {@code delta = J * deltaTheta} for a 3×n Jacobian.
     *
     * @param J         the Jacobian matrix
     * @param deltaTheta joint angle changes
     * @return the resulting end-effector position change
     */
    public static btVector3 jacobianTimesVector(double[][] J, double[] deltaTheta) {
        double dx = 0, dy = 0, dz = 0;
        for (int j = 0; j < deltaTheta.length; j++) {
            dx += J[0][j] * deltaTheta[j];
            dy += J[1][j] * deltaTheta[j];
            dz += J[2][j] * deltaTheta[j];
        }
        return new btVector3(dx, dy, dz);
    }

    /**
     * Computes {@code deltaTheta = J^T * delta} for a 3×n Jacobian.
     *
     * @param J    the Jacobian matrix
     * @param delta the end-effector position change
     * @return the joint angle changes
     */
    public static double[] transposeJacobianTimesVector(double[][] J, btVector3 delta) {
        int n = J[0].length;
        double[] result = new double[n];
        for (int j = 0; j < n; j++) {
            result[j] = J[0][j] * delta.x() + J[1][j] * delta.y() + J[2][j] * delta.z();
        }
        return result;
    }

    // ===================================================================
    // 3D Vector operations (primitives)
    // ===================================================================

    /**
     * Cross product {@code a × b}.
     *
     * @return result[0..2] = a × b
     */
    public static double[] cross(btVector3 a, btVector3 b) {
        return new double[] {
            a.y() * b.z() - a.z() * b.y(),
            a.z() * b.x() - a.x() * b.z(),
            a.x() * b.y() - a.y() * b.x()
        };
    }

    /**
     * Clamps a value to the range [min, max].
     */
    public static double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }

    // ===================================================================
    // Quaternion utilities
    // ===================================================================

    /**
     * Computes the quaternion product {@code a * b} (Hamilton product).
     *
     * <p>Given quaternions {@code a = (qa, wa)} and {@code b = (qb, wb)}:</p>
     * <pre>{@code
     * a * b = (wa*qb + wa*qb + cross(qa,qb), wa*wb - dot(qa,qb))
     * }</pre>
     */
    public static btQuaternion quaternionProduct(btQuaternion a, btQuaternion b) {
        btQuaternion result = new btQuaternion();
        double ax = a.x(), ay = a.y(), az = a.z(), aw = a.w();
        double bx = b.x(), by = b.y(), bz = b.z(), bw = b.w();

        result.setValue(
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz
        );
        return result;
    }

    /**
     * Computes the quaternion inverse.
     */
    public static btQuaternion quaternionInverse(btQuaternion q) {
        double lenSq = q.x() * q.x() + q.y() * q.y() + q.z() * q.z() + q.w() * q.w();
        if (lenSq < btScalar.SIMD_EPSILON) {
            return new btQuaternion(0, 0, 0, 1);
        }
        double inv = 1.0 / lenSq;
        return new btQuaternion(-q.x() * inv, -q.y() * inv, -q.z() * inv, q.w() * inv);
    }

    /**
     * Spherical linear interpolation between two quaternions.
     */
    public static btQuaternion quaternionSlerp(btQuaternion a, btQuaternion b, double t) {
        double d = a.x() * b.x() + a.y() * b.y() + a.z() * b.z() + a.w() * b.w();
        btQuaternion bAdj = b;
        if (d < 0.0) {
            bAdj = new btQuaternion(-b.x(), -b.y(), -b.z(), -b.w());
            d = -d;
        }
        if (d > 0.9995) {
            return new btQuaternion(
                a.x() * (1 - t) + bAdj.x() * t,
                a.y() * (1 - t) + bAdj.y() * t,
                a.z() * (1 - t) + bAdj.z() * t,
                a.w() * (1 - t) + bAdj.w() * t
            );
        }
        double theta = Math.acos(clamp(d, -1.0, 1.0));
        if (Math.abs(theta) < 1e-10) {
            return new btQuaternion(a);
        }
        double sinTheta = Math.sin(theta);
        double w1 = Math.sin((1 - t) * theta) / sinTheta;
        double w2 = Math.sin(t * theta) / sinTheta;
        return new btQuaternion(
            a.x() * w1 + bAdj.x() * w2,
            a.y() * w1 + bAdj.y() * w2,
            a.z() * w1 + bAdj.z() * w2,
            a.w() * w1 + bAdj.w() * w2
        );
    }

    /**
     * Computes the angle of rotation around an arbitrary axis.
     *
     * <p>Given a quaternion {@code q} and a rotation {@code axis}, this returns
     * the signed angle {@code θ} such that rotating by {@code θ} around
     * {@code axis} produces the same orientation as {@code q}.</p>
     *
     * <p>Mathematical derivation:</p>
     * <pre>{@code
     * cos(θ/2) = w
     * sin(θ/2) = ||axis_perp||
     * θ = 2 * atan2(||axis_perp||, w)
     * }</pre>
     * where {@code axis_perp} is the component of {@code axis} perpendicular
     * to the quaternion's rotation axis.
     */
    public static double getAngleAroundAxis(btQuaternion q, btVector3 axis) {
        // Project quaternion onto the axis direction
        double sinHalfAngle = Math.sqrt(
            q.x() * q.x() + q.y() * q.y() + q.z() * q.z()
        );
        if (sinHalfAngle < btScalar.SIMD_EPSILON) {
            return 0.0;
        }

        // Direction of quaternion's rotation axis
        double invSin = 1.0 / sinHalfAngle;
        double qx = q.x() * invSin;
        double qy = q.y() * invSin;
        double qz = q.z() * invSin;

        // Dot product with desired axis
        double dot = qx * axis.x() + qy * axis.y() + qz * axis.z();

        // Angle around the axis
        double halfAngle = Math.atan2(sinHalfAngle, q.w());
        return 2.0 * halfAngle * dot;
    }

    /**
     * Normalizes a quaternion in-place.
     */
    public static btQuaternion quaternionNormalize(btQuaternion q) {
        double len = Math.sqrt(q.x() * q.x() + q.y() * q.y()
                            + q.z() * q.z() + q.w() * q.w());
        if (len > btScalar.SIMD_EPSILON) {
            double inv = 1.0 / len;
            q.setValue(q.x() * inv, q.y() * inv, q.z() * inv, q.w() * inv);
        }
        return q;
    }

    /**
     * Converts an axis-angle rotation to a quaternion.
     *
     * <p>For rotation of angle {@code θ} around unit axis {@code (x, y, z)}:</p>
     * <pre>{@code
     * q = (x*sin(θ/2), y*sin(θ/2), z*sin(θ/2), cos(θ/2))
     * }</pre>
     */
    public static btQuaternion axisAngleToQuaternion(btVector3 axis, double angle) {
        double s = Math.sin(angle * 0.5);
        double c = Math.cos(angle * 0.5);
        btVector3 normAxis = new btVector3(axis).normalize();
        return new btQuaternion(
            normAxis.x() * s, normAxis.y() * s, normAxis.z() * s, c
        );
    }

    /**
     * Converts a quaternion to axis-angle representation.
     */
    public static void quaternionToAxisAngle(btQuaternion q, btVector3 axisOut, double[] angleOut) {
        double s = Math.sqrt(q.x() * q.x() + q.y() * q.y() + q.z() * q.z());
        if (s < btScalar.SIMD_EPSILON) {
            axisOut.setValue(1, 0, 0);
            angleOut[0] = 0.0;
            return;
        }
        double invS = 1.0 / s;
        axisOut.setValue(q.x() * invS, q.y() * invS, q.z() * invS);
        angleOut[0] = 2.0 * Math.atan2(s, q.w());
    }

    /**
     * Computes the angular difference between two quaternions.
     *
     * @return angle in radians [0, PI]
     */
    public static double quaternionAngle(btQuaternion a, btQuaternion b) {
        double d = Math.abs(a.x() * b.x() + a.y() * b.y()
                         + a.z() * b.z() + a.w() * b.w());
        return 2.0 * Math.acos(clamp(d, 0.0, 1.0));
    }

    // ===================================================================
    // Forward kinematics
    // ===================================================================

    /**
     * Computes the end-effector position from joint positions using forward kinematics.
     *
     * <p>For a kinematic chain with links of fixed lengths between consecutive
     * joints, the end-effector position is the last joint's position (potentially
     * offset by an end-effector offset).</p>
     *
     * @param jointPositions array of joint positions
     * @param endEffectorOffset optional offset from last joint to end-effector tip
     * @return end-effector world position
     */
    public static btVector3 forwardKinematics(btVector3[] jointPositions,
                                               btVector3 endEffectorOffset) {
        if (jointPositions.length == 0) {
            return new btVector3(endEffectorOffset);
        }
        btVector3 last = jointPositions[jointPositions.length - 1];
        return btVector3.add(last, endEffectorOffset);
    }

    /**
     * Computes the total reach of a kinematic chain (sum of link lengths).
     *
     * @param jointPositions array of joint positions
     * @return the total chain length
     */
    public static double computeChainLength(btVector3[] jointPositions) {
        double total = 0.0;
        for (int i = 0; i < jointPositions.length - 1; i++) {
            total += jointPositions[i].distance(jointPositions[i + 1]);
        }
        return total;
    }

    // ===================================================================
    // Convergence utilities
    // ===================================================================

    /**
     * Checks if the end-effector is within reach of the target.
     *
     * <p>For a kinematic chain with total length {@code L}, the end-effector
     * can reach any point within distance {@code L} from the base. However,
     * due to joint limits and preferred poses, practical reach may be less.</p>
     *
     * @param basePosition position of the chain base
     * @param totalChainLength total length of the kinematic chain
     * @param targetPosition desired target
     * @return true if the target is theoretically reachable
     */
    public static boolean isTargetReachable(btVector3 basePosition,
                                             double totalChainLength,
                                             btVector3 targetPosition) {
        double dist = basePosition.distance(targetPosition);
        return dist <= totalChainLength;
    }

    /**
     * Returns the closest reachable point on a sphere surface.
     *
     * <p>Given a target point outside the reachable sphere, returns the point
     * on the sphere surface that is closest to the target.</p>
     *
     * @param target   the unreachable target position
     * @param center   center of the reachable sphere (chain base)
     * @param radius   reachable radius (chain total length)
     * @return the closest reachable point
     */
    public static btVector3 closestReachablePoint(btVector3 target,
                                                   btVector3 center,
                                                   double radius) {
        btVector3 dir = btVector3.sub(target, center);
        if (dir.length2() < btScalar.SIMD_EPSILON * btScalar.SIMD_EPSILON) {
            return new btVector3(center).add(new btVector3(radius, 0, 0));
        }
        dir.normalize();
        return btVector3.add(center, btVector3.mul(dir, radius));
    }

    /**
     * Computes the manipulability measure of a kinematic configuration.
     *
     * <p>Manipulability (Yoshikawa, 1985) measures how well-conditioned a
     * configuration is for motion in all directions:</p>
     * <pre>{@code
     * w = sqrt(det(J * J^T))
     * }</pre>
     * <p>Higher values indicate better manipulability. Near-singular
     * configurations have {@code w ≈ 0}.</p>
     *
     * @param J the Jacobian matrix
     * @return the manipulability measure (≥ 0)
     */
    public static double computeManipulability(double[][] J) {
        int m = J.length;
        int n = J[0].length;

        // Compute J * J^T
        double[][] JJt = new double[m][m];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                double sum = 0.0;
                for (int k = 0; k < n; k++) {
                    sum += J[i][k] * J[j][k];
                }
                JJt[i][j] = sum;
            }
        }

        // Compute determinant
        if (m == 3) {
            return Math.sqrt(Math.abs(
                JJt[0][0] * (JJt[1][1] * JJt[2][2] - JJt[1][2] * JJt[2][1])
              - JJt[0][1] * (JJt[1][0] * JJt[2][2] - JJt[1][2] * JJt[2][0])
              + JJt[0][2] * (JJt[1][0] * JJt[2][1] - JJt[1][1] * JJt[2][0])
            ));
        } else if (m == 6) {
            // For 6-DOF, compute a simplified measure
            return Math.sqrt(Math.abs(jacobianDeterminant6DOF(JJt)));
        }

        return 0.0;
    }

    private static double jacobianDeterminant6DOF(double[][] JJt) {
        // Simplified determinant approximation for 6×6 using Laplace expansion
        // This is a simplified version; full determinant is expensive
        double det = 0.0;
        for (int i = 0; i < 3; i++) {
            double subDet = JJt[i][i] * (JJt[i+3][i+3] - JJt[i+3][i] * JJt[i][i+3]);
            det += subDet;
        }
        return det;
    }

    // ===================================================================
    // Jacobi eigenvalue algorithm (for SVD)
    // ===================================================================

    /**
     * Computes eigenvalues and eigenvectors of a symmetric matrix using
     * the Jacobi cyclic method.
     *
     * <p>This iterative algorithm applies successive rotations to diagonalize
     * the matrix. For a symmetric {@code n×n} matrix {@code A}, it computes:</p>
     * <pre>{@code
     * A = V * D * V^T
     * }</pre>
     * <p>where {@code D} is diagonal (eigenvalues) and {@code V} contains
     * eigenvectors as columns.</p>
     *
     * @param A          symmetric matrix to diagonalize (modified in-place for work)
     * @param eigenvalues array to fill with eigenvalues
     * @param eigenvectors array to fill with eigenvectors (columns)
     */
    public static void jacobiEigenvalue(double[][] A, double[] eigenvalues,
                                         double[][] eigenvectors) {
        int n = A.length;
        double eps = 1e-10;
        int maxIter = 50;

        // Initialize eigenvectors to identity
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                eigenvectors[i][j] = (i == j) ? 1.0 : 0.0;
            }
        }

        // Work copy of A
        double[][] a = new double[n][n];
        for (int i = 0; i < n; i++) {
            System.arraycopy(A[i], 0, a[i], 0, n);
        }

        for (int iter = 0; iter < maxIter; iter++) {
            // Check convergence: off-diagonal sum
            double offSum = 0.0;
            for (int i = 0; i < n; i++) {
                for (int j = i + 1; j < n; j++) {
                    offSum += Math.abs(a[i][j]);
                }
            }
            if (offSum < eps) break;

            // Jacobi sweeps
            for (int p = 0; p < n; p++) {
                for (int q = p + 1; q < n; q++) {
                    if (Math.abs(a[p][q]) < eps) continue;

                    // Compute rotation angle
                    double tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                    double t;
                    if (tau >= 0) {
                        t = 1.0 / (tau + Math.sqrt(1.0 + tau * tau));
                    } else {
                        t = 1.0 / (tau - Math.sqrt(1.0 + tau * tau));
                    }
                    double c = 1.0 / Math.sqrt(1.0 + t * t);
                    double s = t * c;

                    // Apply rotation to A
                    double app = a[p][p];
                    double aqq = a[q][q];
                    a[p][p] = c * c * app - 2.0 * c * s * a[p][q] + s * s * aqq;
                    a[q][q] = s * s * app + 2.0 * c * s * a[p][q] + c * c * aqq;
                    a[p][q] = 0.0;
                    a[q][p] = 0.0;

                    for (int r = 0; r < n; r++) {
                        if (r == p || r == q) continue;
                        double arp = a[r][p];
                        double arq = a[r][q];
                        a[r][p] = c * arp - s * arq;
                        a[p][r] = a[r][p];
                        a[r][q] = s * arp + c * arq;
                        a[q][r] = a[r][q];
                    }

                    // Apply rotation to eigenvectors
                    for (int r = 0; r < n; r++) {
                        double vir = eigenvectors[r][p];
                        double viq = eigenvectors[r][q];
                        eigenvectors[r][p] = c * vir - s * viq;
                        eigenvectors[r][q] = s * vir + c * viq;
                    }
                }
            }
        }

        // Extract eigenvalues from diagonal
        for (int i = 0; i < n; i++) {
            eigenvalues[i] = a[i][i];
        }
    }

    // ===================================================================
    // Matrix utilities
    // ===================================================================

    /**
     * Computes the matrix product {@code C = A * B} for compatible matrices.
     */
    public static double[][] matrixMultiply(double[][] A, double[][] B) {
        int m = A.length;
        int k = A[0].length;
        int n = B[0].length;

        double[][] C = new double[m][n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double sum = 0.0;
                for (int p = 0; p < k; p++) {
                    sum += A[i][p] * B[p][j];
                }
                C[i][j] = sum;
            }
        }
        return C;
    }

    /**
     * Scales a matrix in-place.
     */
    public static void matrixScale(double[][] M, double scale) {
        for (int i = 0; i < M.length; i++) {
            for (int j = 0; j < M[i].length; j++) {
                M[i][j] *= scale;
            }
        }
    }

    /**
     * Matrix-vector multiplication: {@code out = M * v}.
     */
    public static double[] matrixTimesVector(double[][] M, double[] v) {
        int m = M.length;
        double[] out = new double[m];
        for (int i = 0; i < m; i++) {
            double sum = 0.0;
            for (int j = 0; j < v.length; j++) {
                sum += M[i][j] * v[j];
            }
            out[i] = sum;
        }
        return out;
    }
}
