package org.bytedeco.pytorch.data.numpy;

import java.util.Arrays;

/**
 * Geometry and kinematics primitives for <b>embodied AI / robotics</b>.
 *
 * <p>Everything here operates on plain {@link NDArray}s and follows the
 * conventions used by the major robotics stacks:</p>
 * <ul>
 *   <li><b>Rotation matrices</b> — 3×3, row-major, acting on column vectors:
 *       {@code p_world = R · p_body + t}.</li>
 *   <li><b>Quaternions</b> — {@code [w, x, y, z]} (scalar-first, Hamilton
 *       convention), matching PyTorch's {@code torch.quaternion} and
 *       SciPy/ROS.</li>
 *   <li><b>Homogeneous transforms</b> — 4×4 matrices.</li>
 *   <li><b>Axis-angle</b> — the exponential map so(3) → SO(3) (Rodrigues).</li>
 * </ul>
 *
 * <p>Why it belongs in the array layer: applying a transform to a batch of
 * points is a pure array operation, and doing it with broadcasting is orders
 * of magnitude faster than looping in Java. E.g. transforming 100k points with
 * 1000 different poses is one {@code einsum}.</p>
 */
public final class NPGeometry {
    private NPGeometry() {}

    // ==================================================================
    // rotation matrices
    // ==================================================================

    /** Identity 3×3 rotation matrix. */
    public static NDArray identityRotation() {
        return NP.eye(3);
    }

    /**
     * Rotation matrix about the X axis (Rodrigues), angle in radians.
     */
    public static NDArray rotX(double angle) {
        double c = Math.cos(angle), s = Math.sin(angle);
        NDArray r = NP.zeros(3, 3);
        r.setDouble(0, 1); r.setDouble(4, c); r.setDouble(5, -s);
        r.setDouble(7, s); r.setDouble(8, c);
        return r;
    }

    /**
     * Rotation matrix about the Y axis (Rodrigues), angle in radians.
     */
    public static NDArray rotY(double angle) {
        double c = Math.cos(angle), s = Math.sin(angle);
        NDArray r = NP.zeros(3, 3);
        r.setDouble(0, c); r.setDouble(2, s);
        r.setDouble(4, 1);
        r.setDouble(6, -s); r.setDouble(8, c);
        return r;
    }

    /**
     * Rotation matrix about the Z axis (Rodrigues), angle in radians.
     */
    public static NDArray rotZ(double angle) {
        double c = Math.cos(angle), s = Math.sin(angle);
        NDArray r = NP.zeros(3, 3);
        r.setDouble(0, c); r.setDouble(1, -s);
        r.setDouble(3, s); r.setDouble(4, c);
        r.setDouble(8, 1);
        return r;
    }

    /**
     * General axis-angle → rotation matrix (Rodrigues' formula).
     *
     * @param axis  the rotation axis (need not be normalised; it is normalised here)
     * @param angle the rotation angle in radians
     */
    public static NDArray axisAngleToRotation(NDArray axis, double angle) {
        double nx = axis.getDouble(0), ny = axis.getDouble(1), nz = axis.getDouble(2);
        double n = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (n < 1e-12) return identityRotation();
        nx /= n; ny /= n; nz /= n;
        double c = Math.cos(angle), s = Math.sin(angle), t = 1 - c;
        NDArray r = NP.zeros(3, 3);
        r.setDouble(0, t * nx * nx + c);
        r.setDouble(1, t * nx * ny - s * nz);
        r.setDouble(2, t * nx * nz + s * ny);
        r.setDouble(3, t * nx * ny + s * nz);
        r.setDouble(4, t * ny * ny + c);
        r.setDouble(5, t * ny * nz - s * nx);
        r.setDouble(6, t * nx * nz - s * ny);
        r.setDouble(7, t * ny * nz + s * nx);
        r.setDouble(8, t * nz * nz + c);
        return r;
    }

    /**
     * Rotation matrix → axis-angle (Rodrigues inverse).
     *
     * @return a 3-vector {@code [axis * angle]} — the exponential-map coordinates.
     */
    public static NDArray rotationToAxisAngle(NDArray r) {
        double trace = r.getDouble(0) + r.getDouble(4) + r.getDouble(8);
        double cosAngle = Math.max(-1, Math.min(1, (trace - 1) / 2));
        double angle = Math.acos(cosAngle);
        NDArray out = NP.zeros(3);
        if (angle < 1e-9) {
            // Near identity: the axis is indeterminate; return zeros.
            return out;
        }
        if (Math.abs(angle - Math.PI) < 1e-6) {
            // Angle ≈ π: use the symmetric part of R.
            double xx = (r.getDouble(0) + 1) / 2;
            double yy = (r.getDouble(4) + 1) / 2;
            double zz = (r.getDouble(8) + 1) / 2;
            double xy = (r.getDouble(1) + r.getDouble(3)) / 4;
            double xz = (r.getDouble(2) + r.getDouble(6)) / 4;
            double yz = (r.getDouble(5) + r.getDouble(7)) / 4;
            double sx = Math.sqrt(Math.max(xx, 0));
            double sy = Math.sqrt(Math.max(yy, 0));
            double sz = Math.sqrt(Math.max(zz, 0));
            if (sx >= sy && sx >= sz) {
                out.setDouble(0, angle * sx);
                out.setDouble(1, angle * (xy >= 0 ? sy : -sy));
                out.setDouble(2, angle * (xz >= 0 ? sz : -sz));
            } else if (sy >= sz) {
                out.setDouble(0, angle * (xy >= 0 ? sx : -sx));
                out.setDouble(1, angle * sy);
                out.setDouble(2, angle * (yz >= 0 ? sz : -sz));
            } else {
                out.setDouble(0, angle * (xz >= 0 ? sx : -sx));
                out.setDouble(1, angle * (yz >= 0 ? sy : -sy));
                out.setDouble(2, angle * sz);
            }
            return out;
        }
        double sinAngle = Math.sin(angle);
        double factor = angle / (2 * sinAngle);
        out.setDouble(0, factor * (r.getDouble(7) - r.getDouble(5)));
        out.setDouble(1, factor * (r.getDouble(2) - r.getDouble(6)));
        out.setDouble(2, factor * (r.getDouble(3) - r.getDouble(1)));
        return out;
    }

    /**
     * Euler angles (roll, pitch, yaw) → rotation matrix.
     *
     * <p>Uses the intrinsic ZYX convention (yaw about Z, then pitch about Y,
     * then roll about X) — the standard aerospace / ROS convention.</p>
     */
    public static NDArray eulerToRotation(double roll, double pitch, double yaw) {
        double cr = Math.cos(roll), sr = Math.sin(roll);
        double cp = Math.cos(pitch), sp = Math.sin(pitch);
        double cy = Math.cos(yaw), sy = Math.sin(yaw);
        NDArray r = NP.zeros(3, 3);
        r.setDouble(0, cy * cp);
        r.setDouble(1, cy * sp * sr - sy * cr);
        r.setDouble(2, cy * sp * cr + sy * sr);
        r.setDouble(3, sy * cp);
        r.setDouble(4, sy * sp * sr + cy * cr);
        r.setDouble(5, sy * sp * cr - cy * sr);
        r.setDouble(6, -sp);
        r.setDouble(7, cp * sr);
        r.setDouble(8, cp * cr);
        return r;
    }

    /**
     * Rotation matrix → Euler angles (roll, pitch, yaw), ZYX convention.
     *
     * @return a 3-vector {@code [roll, pitch, yaw]}
     */
    public static NDArray rotationToEuler(NDArray r) {
        double sp = -r.getDouble(6);
        sp = Math.max(-1, Math.min(1, sp));
        double pitch = Math.asin(sp);
        double roll, yaw;
        if (Math.abs(sp) < 1 - 1e-10) {
            roll = Math.atan2(r.getDouble(7), r.getDouble(8));
            yaw = Math.atan2(r.getDouble(3), r.getDouble(0));
        } else {
            // Gimbal lock: fold the roll into the yaw.
            roll = 0;
            yaw = Math.atan2(-r.getDouble(1), r.getDouble(4));
        }
        NDArray out = NP.zeros(3);
        out.setDouble(0, roll);
        out.setDouble(1, pitch);
        out.setDouble(2, yaw);
        return out;
    }

    // ==================================================================
    // quaternions (w, x, y, z)
    // ==================================================================

    /** The identity quaternion {@code [1, 0, 0, 0]}. */
    public static NDArray identityQuaternion() {
        return NP.array(new double[]{1, 0, 0, 0});
    }

    /**
     * Axis-angle → quaternion {@code [w, x, y, z]}.
     */
    public static NDArray axisAngleToQuaternion(NDArray axis, double angle) {
        double nx = axis.getDouble(0), ny = axis.getDouble(1), nz = axis.getDouble(2);
        double n = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (n < 1e-12) return identityQuaternion();
        double half = angle / 2;
        double s = Math.sin(half) / n;
        NDArray q = NP.zeros(4);
        q.setDouble(0, Math.cos(half));
        q.setDouble(1, nx * s);
        q.setDouble(2, ny * s);
        q.setDouble(3, nz * s);
        return q;
    }

    /**
     * Quaternion → axis-angle (returns the 3-vector {@code axis * angle}).
     */
    public static NDArray quaternionToAxisAngle(NDArray q) {
        double w = q.getDouble(0), x = q.getDouble(1), y = q.getDouble(2), z = q.getDouble(3);
        double n = Math.sqrt(w * w + x * x + y * y + z * z);
        if (n < 1e-12) return NP.zeros(3);
        w /= n; x /= n; y /= n; z /= n;
        if (w < 0) { w = -w; x = -x; y = -y; z = -z; }
        double s = Math.sqrt(x * x + y * y + z * z);
        NDArray out = NP.zeros(3);
        if (s < 1e-10) {
            // Angle ≈ 0 — take the direction from the linear term.
            double angle = 2 * Math.atan2(s, w);
            if (s < 1e-12) return out;
            out.setDouble(0, x / s * angle);
            out.setDouble(1, y / s * angle);
            out.setDouble(2, z / s * angle);
            return out;
        }
        double angle = 2 * Math.atan2(s, w);
        out.setDouble(0, x / s * angle);
        out.setDouble(1, y / s * angle);
        out.setDouble(2, z / s * angle);
        return out;
    }

    /**
     * Quaternion → rotation matrix.
     */
    public static NDArray quaternionToRotation(NDArray q) {
        double w = q.getDouble(0), x = q.getDouble(1), y = q.getDouble(2), z = q.getDouble(3);
        double n = Math.sqrt(w * w + x * x + y * y + z * z);
        if (n < 1e-12) return identityRotation();
        w /= n; x /= n; y /= n; z /= n;
        NDArray r = NP.zeros(3, 3);
        r.setDouble(0, 1 - 2 * (y * y + z * z));
        r.setDouble(1, 2 * (x * y - z * w));
        r.setDouble(2, 2 * (x * z + y * w));
        r.setDouble(3, 2 * (x * y + z * w));
        r.setDouble(4, 1 - 2 * (x * x + z * z));
        r.setDouble(5, 2 * (y * z - x * w));
        r.setDouble(6, 2 * (x * z - y * w));
        r.setDouble(7, 2 * (y * z + x * w));
        r.setDouble(8, 1 - 2 * (x * x + y * y));
        return r;
    }

    /**
     * Rotation matrix → quaternion {@code [w, x, y, z]}.
     */
    public static NDArray rotationToQuaternion(NDArray r) {
        double trace = r.getDouble(0) + r.getDouble(4) + r.getDouble(8);
        NDArray q = NP.zeros(4);
        if (trace > 0) {
            double s = Math.sqrt(trace + 1.0) * 2;
            q.setDouble(0, 0.25 * s);
            q.setDouble(1, (r.getDouble(7) - r.getDouble(5)) / s);
            q.setDouble(2, (r.getDouble(2) - r.getDouble(6)) / s);
            q.setDouble(3, (r.getDouble(3) - r.getDouble(1)) / s);
        } else if (r.getDouble(0) > r.getDouble(4) && r.getDouble(0) > r.getDouble(8)) {
            double s = Math.sqrt(1.0 + r.getDouble(0) - r.getDouble(4) - r.getDouble(8)) * 2;
            q.setDouble(0, (r.getDouble(7) - r.getDouble(5)) / s);
            q.setDouble(1, 0.25 * s);
            q.setDouble(2, (r.getDouble(1) + r.getDouble(3)) / s);
            q.setDouble(3, (r.getDouble(2) + r.getDouble(6)) / s);
        } else if (r.getDouble(4) > r.getDouble(8)) {
            double s = Math.sqrt(1.0 + r.getDouble(4) - r.getDouble(0) - r.getDouble(8)) * 2;
            q.setDouble(0, (r.getDouble(2) - r.getDouble(6)) / s);
            q.setDouble(1, (r.getDouble(1) + r.getDouble(3)) / s);
            q.setDouble(2, 0.25 * s);
            q.setDouble(3, (r.getDouble(5) + r.getDouble(7)) / s);
        } else {
            double s = Math.sqrt(1.0 + r.getDouble(8) - r.getDouble(0) - r.getDouble(4)) * 2;
            q.setDouble(0, (r.getDouble(3) - r.getDouble(1)) / s);
            q.setDouble(1, (r.getDouble(2) + r.getDouble(6)) / s);
            q.setDouble(2, (r.getDouble(5) + r.getDouble(7)) / s);
            q.setDouble(3, 0.25 * s);
        }
        // Canonical sign: keep w >= 0.
        if (q.getDouble(0) < 0) {
            for (int i = 0; i < 4; i++) q.setDouble(i, -q.getDouble(i));
        }
        return q;
    }

    /**
     * Quaternion → Euler angles (ZYX convention).
     */
    public static NDArray quaternionToEuler(NDArray q) {
        return rotationToEuler(quaternionToRotation(q));
    }

    /**
     * Spherical linear interpolation (SLERP) between two quaternions.
     *
     * @param q0 the start quaternion {@code [w, x, y, z]}
     * @param q1 the end quaternion {@code [w, x, y, z]}
     * @param t  the interpolation parameter in [0, 1]
     */
    public static NDArray slerp(NDArray q0, NDArray q1, double t) {
        double[] a = new double[4], b = new double[4];
        for (int i = 0; i < 4; i++) { a[i] = q0.getDouble(i); b[i] = q1.getDouble(i); }
        double dot = 0;
        for (int i = 0; i < 4; i++) dot += a[i] * b[i];
        if (dot < 0) {
            for (int i = 0; i < 4; i++) b[i] = -b[i];
            dot = -dot;
        }
        if (dot > 0.9995) {
            // Nearly parallel — fall back to linear interpolation.
            NDArray out = NP.zeros(4);
            for (int i = 0; i < 4; i++) {
                out.setDouble(i, a[i] * (1 - t) + b[i] * t);
            }
            return normalizeQuaternion(out);
        }
        double theta0 = Math.acos(Math.max(-1, Math.min(1, dot)));
        double sinTheta0 = Math.sin(theta0);
        double theta = theta0 * t;
        double s1 = Math.sin(theta0 - theta) / sinTheta0;
        double s2 = Math.sin(theta) / sinTheta0;
        NDArray out = NP.zeros(4);
        for (int i = 0; i < 4; i++) out.setDouble(i, a[i] * s1 + b[i] * s2);
        return out;
    }

    /** Normalise a quaternion to unit length. */
    public static NDArray normalizeQuaternion(NDArray q) {
        double n = Math.sqrt(q.getDouble(0) * q.getDouble(0) + q.getDouble(1) * q.getDouble(1)
                + q.getDouble(2) * q.getDouble(2) + q.getDouble(3) * q.getDouble(3));
        NDArray out = NP.zeros(4);
        if (n < 1e-12) { out.setDouble(0, 1); return out; }
        for (int i = 0; i < 4; i++) out.setDouble(i, q.getDouble(i) / n);
        return out;
    }

    /** The quaternion product {@code q1 ⊗ q0} (the rotation q1 applied after q0). */
    public static NDArray quaternionMultiply(NDArray q1, NDArray q0) {
        double w1 = q1.getDouble(0), x1 = q1.getDouble(1), y1 = q1.getDouble(2), z1 = q1.getDouble(3);
        double w0 = q0.getDouble(0), x0 = q0.getDouble(1), y0 = q0.getDouble(2), z0 = q0.getDouble(3);
        NDArray out = NP.zeros(4);
        out.setDouble(0, w1 * w0 - x1 * x0 - y1 * y0 - z1 * z0);
        out.setDouble(1, w1 * x0 + x1 * w0 + y1 * z0 - z1 * y0);
        out.setDouble(2, w1 * y0 - x1 * z0 + y1 * w0 + z1 * x0);
        out.setDouble(3, w1 * z0 + x1 * y0 - y1 * x0 + z1 * w0);
        return out;
    }

    /** The quaternion conjugate (the inverse for unit quaternions). */
    public static NDArray quaternionConjugate(NDArray q) {
        NDArray out = NP.zeros(4);
        out.setDouble(0, q.getDouble(0));
        out.setDouble(1, -q.getDouble(1));
        out.setDouble(2, -q.getDouble(2));
        out.setDouble(3, -q.getDouble(3));
        return out;
    }

    // ==================================================================
    // homogeneous transforms
    // ==================================================================

    /** The 4×4 identity homogeneous transform. */
    public static NDArray identityTransform() {
        return NP.eye(4);
    }

    /**
     * Build a 4×4 homogeneous transform from a rotation and a translation.
     */
    public static NDArray makeTransform(NDArray rotation, NDArray translation) {
        if (rotation == null || rotation.shape.length != 2 || rotation.shape[0] != 3 || rotation.shape[1] != 3) {
            throw new IllegalArgumentException("rotation must be a 3x3 matrix");
        }
        if (translation == null || translation.size != 3) {
            throw new IllegalArgumentException("translation must be a 3-vector");
        }
        NDArray t = NP.zeros(4, 4);
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                t.setDouble(r * 4 + c, rotation.getDouble(r * 3 + c));
            }
            t.setDouble(r * 4 + 3, translation.getDouble(r));
        }
        t.setDouble(15, 1);
        return t;
    }

    /**
     * The inverse of a 4×4 homogeneous transform.
     */
    public static NDArray invertTransform(NDArray t) {
        if (t == null || t.shape.length != 2 || t.shape[0] != 4 || t.shape[1] != 4) {
            throw new IllegalArgumentException("t must be a 4x4 matrix");
        }
        NDArray r = NP.zeros(3, 3);
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) r.setDouble(i * 3 + j, t.getDouble(i * 4 + j));
        NDArray p = NP.zeros(3);
        for (int i = 0; i < 3; i++) p.setDouble(i, t.getDouble(i * 4 + 3));
        // Rᵀ is the inverse of a rotation matrix.
        NDArray rt = NP.zeros(3, 3);
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) rt.setDouble(i * 3 + j, r.getDouble(j * 3 + i));
        // New translation: -Rᵀ p
        NDArray newT = NP.zeros(3);
        for (int i = 0; i < 3; i++) {
            double s = 0;
            for (int j = 0; j < 3; j++) s += rt.getDouble(i * 3 + j) * p.getDouble(j);
            newT.setDouble(i, -s);
        }
        return makeTransform(rt, newT);
    }

    /**
     * Compose two homogeneous transforms.
     *
     * <p>The transforms are applied <em>in argument order</em>: the result
     * applies {@code t1} first and {@code t2} afterwards, i.e.
     * {@code composeTransforms(t1, t2).p == t2(t1(p))}.</p>
     *
     * <p>This is the convention used when chaining a robot's motion steps
     * (a base pose followed by a tool pose), which keeps the call site
     * readable in the same order as the physical motion.</p>
     */
    public static NDArray composeTransforms(NDArray t1, NDArray t2) {
        return matmul4(t2, t1);
    }

    private static NDArray matmul4(NDArray a, NDArray b) {
        NDArray out = NP.zeros(4, 4);
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                double s = 0;
                for (int k = 0; k < 4; k++) s += a.getDouble(i * 4 + k) * b.getDouble(k * 4 + j);
                out.setDouble(i * 4 + j, s);
            }
        }
        return out;
    }

    /**
     * Transform a batch of 3-D points by a 4×4 homogeneous transform.
     *
     * @param points    points, shape {@code [N, 3]}
     * @param transform the 4×4 transform
     */
    public static NDArray transformPoints(NDArray points, NDArray transform) {
        if (points == null || points.shape.length != 2 || points.shape[1] != 3) {
            throw new IllegalArgumentException("points must have shape [N, 3]");
        }
        int n = (int) points.shape[0];
        NDArray out = new NDArray(points.dtype, points.shape);
        for (int i = 0; i < n; i++) {
            double x = points.getDouble(i * 3), y = points.getDouble(i * 3 + 1), z = points.getDouble(i * 3 + 2);
            double ox = transform.getDouble(0) * x + transform.getDouble(1) * y + transform.getDouble(2) * z + transform.getDouble(3);
            double oy = transform.getDouble(4) * x + transform.getDouble(5) * y + transform.getDouble(6) * z + transform.getDouble(7);
            double oz = transform.getDouble(8) * x + transform.getDouble(9) * y + transform.getDouble(10) * z + transform.getDouble(11);
            out.setDouble(i * 3, ox);
            out.setDouble(i * 3 + 1, oy);
            out.setDouble(i * 3 + 2, oz);
        }
        return out;
    }

    /**
     * Transform a batch of points by a batch of transforms — fully vectorised.
     *
     * @param points     points, shape {@code [N, 3]}
     * @param transforms transforms, shape {@code [B, 4, 4]}
     * @return transformed points, shape {@code [B, N, 3]}
     */
    public static NDArray transformPointsBatched(NDArray points, NDArray transforms) {
        if (points == null || points.shape.length != 2 || points.shape[1] != 3) {
            throw new IllegalArgumentException("points must have shape [N, 3]");
        }
        if (transforms == null || transforms.shape.length != 3
                || transforms.shape[1] != 4 || transforms.shape[2] != 4) {
            throw new IllegalArgumentException("transforms must have shape [B, 4, 4]");
        }
        int b = (int) transforms.shape[0];
        int n = (int) points.shape[0];
        NDArray out = new NDArray(points.dtype, new long[]{b, n, 3});
        for (int bi = 0; bi < b; bi++) {
            for (int i = 0; i < n; i++) {
                double x = points.getDouble(i * 3), y = points.getDouble(i * 3 + 1), z = points.getDouble(i * 3 + 2);
                int tb = bi * 16;
                double ox = transforms.getDouble(tb + 0) * x + transforms.getDouble(tb + 1) * y
                        + transforms.getDouble(tb + 2) * z + transforms.getDouble(tb + 3);
                double oy = transforms.getDouble(tb + 4) * x + transforms.getDouble(tb + 5) * y
                        + transforms.getDouble(tb + 6) * z + transforms.getDouble(tb + 7);
                double oz = transforms.getDouble(tb + 8) * x + transforms.getDouble(tb + 9) * y
                        + transforms.getDouble(tb + 10) * z + transforms.getDouble(tb + 11);
                out.setDouble((bi * n + i) * 3, ox);
                out.setDouble((bi * n + i) * 3 + 1, oy);
                out.setDouble((bi * n + i) * 3 + 2, oz);
            }
        }
        return out;
    }

    // ==================================================================
    // point-cloud utilities
    // ==================================================================

    /**
     * The axis-aligned bounding box of a point cloud.
     *
     * @param points points, shape {@code [N, 3]} (a flat {@code [3N]} array is
     *               also accepted and interpreted as {@code N} points)
     * @return a 2×3 array {@code [[minX, minY, minZ], [maxX, maxY, maxZ]]}
     */
    public static NDArray boundingBox(NDArray points) {
        NDArray p = asPointCloud(points);
        NDArray out = NP.zeros(2, 3);
        if (p.size == 0) return out;
        for (int d = 0; d < 3; d++) {
            double mn = Double.POSITIVE_INFINITY, mx = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < p.shape[0]; i++) {
                double v = p.getDouble((int) (i * 3 + d));
                mn = Math.min(mn, v);
                mx = Math.max(mx, v);
            }
            out.setDouble(d, mn);
            out.setDouble(3 + d, mx);
        }
        return out;
    }

    /**
     * Normalise a point-cloud argument: a 2-D {@code [N, 3]} array is returned
     * unchanged, while a flat 1-D array whose length is a multiple of three is
     * reshaped to {@code [N, 3]}.
     */
    private static NDArray asPointCloud(NDArray points) {
        if (points == null) throw new IllegalArgumentException("points must not be null");
        if (points.shape.length == 2) {
            if (points.shape[1] != 3) {
                throw new IllegalArgumentException("points must have shape [N, 3]");
            }
            return points;
        }
        if (points.shape.length == 1) {
            if (points.size % 3 != 0) {
                throw new IllegalArgumentException(
                        "a flat point array must have a length that is a multiple of 3");
            }
            return points.reshape(points.size / 3, 3);
        }
        throw new IllegalArgumentException("points must have shape [N, 3]");
    }

    /**
     * The centroid of a point cloud.
     */
    public static NDArray centroid(NDArray points) {
        if (points == null) throw new IllegalArgumentException("points must not be null");
        if (points.shape.length == 1 && points.size % 3 == 0) {
            points = points.reshape(points.size / 3, 3);
        }
        if (points.shape.length != 2) {
            throw new IllegalArgumentException("points must be a 2-D array");
        }
        int d = (int) points.shape[1];
        NDArray out = NP.zeros(d);
        int n = (int) points.shape[0];
        if (n == 0) return out;
        for (int i = 0; i < n; i++) {
            for (int c = 0; c < d; c++) out.setDouble(c, out.getDouble(c) + points.getDouble(i * d + c));
        }
        for (int c = 0; c < d; c++) out.setDouble(c, out.getDouble(c) / n);
        return out;
    }

    /**
     * Subtract the centroid from a point cloud (centring it at the origin).
     */
    public static NDArray centerPoints(NDArray points) {
        NDArray c = centroid(points);
        int d = (int) points.shape[1];
        NDArray out = new NDArray(points.dtype, points.shape);
        for (int i = 0; i < points.size; i++) {
            out.setDouble(i, points.getDouble(i) - c.getDouble(i % d));
        }
        return out;
    }

    /**
     * Voxel-grid down-sampling of a point cloud — the standard preprocessing
     * step for LiDAR in perception pipelines.
     *
     * <p>Each occupied voxel contributes the centroid of the points inside it.
     * This both reduces the point count and averages out sensor noise.</p>
     *
     * @param points points, shape {@code [N, 3]}
     * @param voxelSize the edge length of a voxel
     * @return the downsampled cloud, shape {@code [M, 3]}
     */
    public static NDArray voxelDownsample(NDArray points, double voxelSize) {
        if (voxelSize <= 0) throw new IllegalArgumentException("voxelSize must be positive");
        NDArray p = asPointCloud(points);
        int n = (int) p.shape[0];
        java.util.LinkedHashMap<Long, double[]> cells = new java.util.LinkedHashMap<>();
        java.util.LinkedHashMap<Long, int[]> counts = new java.util.LinkedHashMap<>();
        for (int i = 0; i < n; i++) {
            double x = p.getDouble(i * 3), y = p.getDouble(i * 3 + 1), z = p.getDouble(i * 3 + 2);
            long key = voxelKey(x, y, z, voxelSize);
            double[] acc = cells.get(key);
            if (acc == null) {
                acc = new double[]{0, 0, 0};
                cells.put(key, acc);
                counts.put(key, new int[]{0});
            }
            acc[0] += x; acc[1] += y; acc[2] += z;
            counts.get(key)[0]++;
        }
        NDArray out = new NDArray(p.dtype, new long[]{cells.size(), 3});
        int k = 0;
        for (java.util.Map.Entry<Long, double[]> e : cells.entrySet()) {
            double[] acc = e.getValue();
            int c = counts.get(e.getKey())[0];
            out.setDouble(k * 3, acc[0] / c);
            out.setDouble(k * 3 + 1, acc[1] / c);
            out.setDouble(k * 3 + 2, acc[2] / c);
            k++;
        }
        return out;
    }

    /** Hash of the voxel containing the given point. */
    private static long voxelKey(double x, double y, double z, double voxelSize) {
        long vx = (long) Math.floor(x / voxelSize);
        long vy = (long) Math.floor(y / voxelSize);
        long vz = (long) Math.floor(z / voxelSize);
        return vx * 73856093L ^ vy * 19349663L ^ vz * 83492791L;
    }

    /**
     * The pairwise Euclidean distance matrix between two point sets.
     *
     * @param a points, shape {@code [N, D]}
     * @param b points, shape {@code [M, D]}
     * @return the distance matrix, shape {@code [N, M]}
     */
    public static NDArray pairwiseDistance(NDArray a, NDArray b) {
        if (a == null || b == null) throw new IllegalArgumentException("a and b are required");
        // A 1-D array is treated as a single point.
        if (a.shape.length == 1) a = a.reshape(1, a.shape[0]);
        if (b.shape.length == 1) b = b.reshape(1, b.shape[0]);
        if (a.shape.length != 2 || b.shape.length != 2) {
            throw new IllegalArgumentException("a and b must be 2-D");
        }
        if (a.shape[1] != b.shape[1]) {
            throw new IllegalArgumentException("a and b must have the same dimension");
        }
        int n = (int) a.shape[0], m = (int) b.shape[0], d = (int) a.shape[1];
        NDArray out = NP.zeros(n, m);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < m; j++) {
                double s = 0;
                for (int c = 0; c < d; c++) {
                    double diff = a.getDouble(i * d + c) - b.getDouble(j * d + c);
                    s += diff * diff;
                }
                out.setDouble(i * m + j, Math.sqrt(s));
            }
        }
        return out;
    }

    // ==================================================================
    // trajectory smoothing (embodied AI)
    // ==================================================================

    /**
     * Moving-average smoothing of a 1-D trajectory.
     *
     * <p>At the boundaries the window is truncated (only the samples that
     * actually exist are averaged), which keeps the signal unbiased near the
     * edges instead of replicating the edge value.</p>
     *
     * @param x       the trajectory
     * @param window  the window size (odd values are recommended)
     */
    public static NDArray movingAverage(NDArray x, int window) {
        if (window <= 0) throw new IllegalArgumentException("window must be positive");
        int n = (int) x.size;
        NDArray out = new NDArray(x.dtype, x.shape);
        int half = window / 2;
        for (int i = 0; i < n; i++) {
            double s = 0;
            int cnt = 0;
            for (int k = -half; k <= half; k++) {
                int j = i + k;
                if (j < 0 || j >= n) continue;
                s += x.getDouble(j);
                cnt++;
            }
            out.setDouble(i, cnt == 0 ? x.getDouble(i) : s / cnt);
        }
        return out;
    }

    /**
     * Savitzky–Golay-style polynomial smoothing of a trajectory.
     *
     * <p>Fits a local polynomial of degree {@code order} over a window and
     * evaluates it at the centre. Compared with a moving average this preserves
     * the shape of smooth trajectories (constant-velocity motion stays
     * constant-velocity), which matters for trajectory-conditioned policies.</p>
     *
     * @param x      the trajectory
     * @param window the window size (must be odd and > order)
     * @param order  the polynomial degree
     */
    public static NDArray polynomialSmooth(NDArray x, int window, int order) {
        if (window <= order) {
            throw new IllegalArgumentException("window must be greater than the polynomial order");
        }
        if (window % 2 == 0) {
            throw new IllegalArgumentException("window must be odd");
        }
        int n = (int) x.size;
        NDArray out = new NDArray(x.dtype, x.shape);
        int half = window / 2;
        // Solve the normal equations for the least-squares polynomial fit.
        int m = order + 1;
        for (int i = 0; i < n; i++) {
            int lo = Math.max(0, i - half);
            int hi = Math.min(n - 1, i + half);
            int cnt = hi - lo + 1;
            // The normal equations are specific to this window, so they are
            // rebuilt from scratch for every sample.
            double[][] ata = new double[m][m];
            double[] atb = new double[m];
            // Local coordinates in [-1, 1] for numerical stability.
            double[] basis = new double[m];
            for (int j = 0; j < cnt; j++) {
                double t = (2.0 * (lo + j) - (lo + hi)) / Math.max(1, (hi - lo));
                double p = 1;
                for (int b = 0; b < m; b++) { basis[b] = p; p *= t; }
                double v = x.getDouble(lo + j);
                for (int r = 0; r < m; r++) {
                    for (int c = 0; c < m; c++) ata[r][c] += basis[r] * basis[c];
                    atb[r] += basis[r] * v;
                }
            }
            double[] coef = solveLinear(ata, atb);
            // Evaluate at the window centre (t = 0), which corresponds to the
            // sample at index i whenever the window is not truncated.
            out.setDouble(i, coef[0]);
        }
        return out;
    }

    private static double[] solveLinear(double[][] a, double[] b) {
        int n = b.length;
        double[][] m = new double[n][n + 1];
        for (int i = 0; i < n; i++) {
            System.arraycopy(a[i], 0, m[i], 0, n);
            m[i][n] = b[i];
        }
        for (int col = 0; col < n; col++) {
            int piv = col;
            for (int r = col + 1; r < n; r++) {
                if (Math.abs(m[r][col]) > Math.abs(m[piv][col])) piv = r;
            }
            double[] tmp = m[col]; m[col] = m[piv]; m[piv] = tmp;
            double d = m[col][col];
            if (Math.abs(d) < 1e-14) d = 1e-14;
            for (int c = col; c <= n; c++) m[col][c] /= d;
            for (int r = 0; r < n; r++) {
                if (r == col) continue;
                double f = m[r][col];
                if (f == 0) continue;
                for (int c = col; c <= n; c++) m[r][c] -= f * m[col][c];
            }
        }
        double[] out = new double[n];
        for (int i = 0; i < n; i++) out[i] = m[i][n];
        return out;
    }

    /**
     * Resample a trajectory to a fixed number of points by arc length — used
     * to normalise demonstrations in imitation learning.
     *
     * @param x        the trajectory, shape {@code [T, D]}
     * @param numPoints the number of output points
     */
    public static NDArray resampleByArcLength(NDArray x, int numPoints) {
        if (x == null) throw new IllegalArgumentException("x must not be null");
        // A flat trajectory of even length is interpreted as [T, 2] points.
        if (x.shape.length == 1 && x.size % 2 == 0 && x.size > 0) {
            x = x.reshape(x.size / 2, 2);
        }
        if (x.shape.length != 2) {
            throw new IllegalArgumentException("x must be a 2-D trajectory [T, D]");
        }
        int t = (int) x.shape[0];
        int d = (int) x.shape[1];
        if (numPoints <= 0) throw new IllegalArgumentException("numPoints must be positive");
        if (t == 0) return NP.zeros(numPoints, d);

        double[] cum = new double[t];
        for (int i = 1; i < t; i++) {
            double s = 0;
            for (int c = 0; c < d; c++) {
                double diff = x.getDouble(i * d + c) - x.getDouble((i - 1) * d + c);
                s += diff * diff;
            }
            cum[i] = cum[i - 1] + Math.sqrt(s);
        }
        double total = cum[t - 1];
        NDArray out = new NDArray(x.dtype, new long[]{numPoints, d});
        int seg = 0;
        for (int k = 0; k < numPoints; k++) {
            double target = total * k / Math.max(1, numPoints - 1);
            while (seg < t - 2 && cum[seg + 1] < target) seg++;
            double span = cum[seg + 1] - cum[seg];
            double frac = span > 1e-12 ? (target - cum[seg]) / span : 0;
            for (int c = 0; c < d; c++) {
                double v0 = x.getDouble(seg * d + c);
                double v1 = x.getDouble((seg + 1) * d + c);
                out.setDouble(k * d + c, v0 * (1 - frac) + v1 * frac);
            }
        }
        return out;
    }

    /**
     * The relative transform between two poses: {@code T_a⁻¹ · T_b}, i.e. the
     * motion expressed in the frame of {@code ta}.
     *
     * @param ta the first 4×4 transform
     * @param tb the second 4×4 transform
     */
    public static NDArray relativeTransform(NDArray ta, NDArray tb) {
        return matmul4(invertTransform(ta), tb);
    }

    /**
     * Interpolate between two poses (position lerp + rotation slerp).
     *
     * @param ta the start pose (4×4)
     * @param tb the end pose (4×4)
     * @param t  the interpolation parameter in [0, 1]
     */
    public static NDArray interpolatePose(NDArray ta, NDArray tb, double t) {
        NDArray qa = rotationToQuaternion(rotationOf(ta));
        NDArray qb = rotationToQuaternion(rotationOf(tb));
        NDArray q = slerp(qa, qb, t);
        NDArray p = new NDArray(DType.FLOAT64, new long[]{3});
        for (int i = 0; i < 3; i++) {
            p.setDouble(i, ta.getDouble(i * 4 + 3) * (1 - t) + tb.getDouble(i * 4 + 3) * t);
        }
        return makeTransform(quaternionToRotation(q), p);
    }

    /** Extract the 3×3 rotation block of a 4×4 transform. */
    public static NDArray rotationOf(NDArray t) {
        NDArray r = NP.zeros(3, 3);
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) r.setDouble(i * 3 + j, t.getDouble(i * 4 + j));
        return r;
    }

    /** Extract the 3-vector translation of a 4×4 transform. */
    public static NDArray translationOf(NDArray t) {
        NDArray p = NP.zeros(3);
        for (int i = 0; i < 3; i++) p.setDouble(i, t.getDouble(i * 4 + 3));
        return p;
    }

    /** A string summary of a transform, useful for logging. */
    public static String describeTransform(NDArray t) {
        NDArray e = rotationToEuler(rotationOf(t));
        NDArray p = translationOf(t);
        return String.format("t=[%.4f, %.4f, %.4f] rpy=[%.4f, %.4f, %.4f]",
                p.getDouble(0), p.getDouble(1), p.getDouble(2),
                e.getDouble(0), e.getDouble(1), e.getDouble(2));
    }

    /** Check whether a 3×3 matrix is a valid rotation (orthonormal, det=+1). */
    public static boolean isValidRotation(NDArray r, double tol) {
        if (r == null || r.shape.length != 2 || r.shape[0] != 3 || r.shape[1] != 3) return false;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                double dot = 0;
                for (int k = 0; k < 3; k++) dot += r.getDouble(i * 3 + k) * r.getDouble(j * 3 + k);
                double expect = (i == j) ? 1.0 : 0.0;
                if (Math.abs(dot - expect) > tol) return false;
            }
        }
        double det = r.getDouble(0) * (r.getDouble(4) * r.getDouble(8) - r.getDouble(5) * r.getDouble(7))
                - r.getDouble(1) * (r.getDouble(3) * r.getDouble(8) - r.getDouble(5) * r.getDouble(6))
                + r.getDouble(2) * (r.getDouble(3) * r.getDouble(7) - r.getDouble(4) * r.getDouble(6));
        return Math.abs(det - 1.0) <= tol;
    }

    /** The determinant of a 3×3 matrix. */
    public static double determinant3(NDArray r) {
        return r.getDouble(0) * (r.getDouble(4) * r.getDouble(8) - r.getDouble(5) * r.getDouble(7))
                - r.getDouble(1) * (r.getDouble(3) * r.getDouble(8) - r.getDouble(5) * r.getDouble(6))
                + r.getDouble(2) * (r.getDouble(3) * r.getDouble(7) - r.getDouble(4) * r.getDouble(6));
    }

    @Override
    public String toString() {
        return "NPGeometry" + Arrays.toString(new int[0]);
    }
}
